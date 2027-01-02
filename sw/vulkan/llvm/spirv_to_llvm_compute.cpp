// Atomics, bitfields, integer/FP arithmetic, conversions, vectors and cooperative matrix.
// (split from the single-file SPIR-V front-end; shared declarations live in
// spirv_to_llvm_internal.hpp.)
#include "spirv_to_llvm_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace spirv_detail {

    bool Frontend::atomic_extra(const Insn& ins, std::string* error) {
        const uint16_t op = ins.op;
        if (op == OpAtomicCompareExchangeWeak) return atomic(ins, error);
        if (op == OpAtomicLoad || op == OpAtomicStore) {
            bool float_atomic = false;
            if (op == OpAtomicLoad) {
                const Type* rt = ins.args.empty()
                                     ? nullptr
                                     : type_of(ins.args[0]);
                if (rt && (rt->kind == Type::Float ||
                           (rt->kind == Type::Vector && rt->elem &&
                            type_of(rt->elem) &&
                            type_of(rt->elem)->kind == Type::Float)))
                    float_atomic = true;
            } else if (!ins.args.empty()) {
                auto pit = ptrs_.find(ins.args[0]);
                if (pit != ptrs_.end()) {
                    const Type* pt = type_of(pit->second.cur_type);
                    if (pt && (pt->kind == Type::Float ||
                               (pt->kind == Type::Vector && pt->elem &&
                                type_of(pt->elem) &&
                                type_of(pt->elem)->kind == Type::Float)))
                        float_atomic = true;
                }
            }
            if (float_atomic) return atomic_float(ins, error);
        }
        if (op == OpAtomicFlagTestAndSet || op == OpAtomicFlagClear)
            return fail(error,
                        "SPIR-V atomic flag opcode " + std::to_string(op) +
                            " is not supported (integer RMW, Load and Store "
                            "atomics are implemented)");
        auto check_order = [&](uint32_t sem, bool is_load,
                               std::string* err) -> bool {
            if ((sem & ~kSemanticsOrderMask) != 0)
                return fail(err,
                            "atomic memory semantics " +
                                std::to_string(sem) +
                                " use flags outside Acquire/Release/"
                                "AcquireRelease/SequentiallyConsistent");
            const uint32_t ord = sem & kSemanticsOrderMask;
            if (ord != 0 && (ord & (ord - 1)) != 0)
                return fail(err,
                            "atomic memory semantics " +
                                std::to_string(sem) +
                                " set more than one ordering flag");
            if (is_load && (ord == 0x4u || ord == 0x8u))
                return fail(err,
                            "atomic load semantics cannot include Release "
                            "or AcquireRelease");
            if (!is_load && (ord == 0x2u || ord == 0x8u))
                return fail(err,
                            "atomic store semantics cannot include Acquire "
                            "or AcquireRelease");
            return true;
        };
        auto check_scope = [&](uint32_t scope, std::string* err) -> bool {
            if (scope != ScopeDevice && scope != ScopeWorkgroup &&
                scope != ScopeSubgroup && scope != ScopeInvocation)
                return fail(err,
                            "atomic scope " + std::to_string(scope) +
                                " is not supported (Device, Workgroup, "
                                "Subgroup and Invocation are subsumed by the "
                                "device-scope AISA access; CrossDevice/"
                                "QueueFamily are not)");
            return true;
        };
        if (op == OpAtomicLoad) {
            if (ins.args.size() != 5)
                return fail(error, "malformed OpAtomicLoad");
            const uint32_t result_type = ins.args[0];
            const uint32_t result_id = ins.args[1];
            const uint32_t ptr_id = ins.args[2];
            const Type* rt = type_of(result_type);
            if (!rt || rt->kind != Type::Int ||
                (rt->width != 32 && rt->width != 64))
                return fail(error,
                            "OpAtomicLoad result must be a 32/64-bit "
                            "integer");
            auto pit = ptrs_.find(ptr_id);
            if (pit == ptrs_.end())
                return fail(error, "OpAtomicLoad pointer is not defined");
            Ptr p = pit->second;
            uint32_t scope = 0, sem = 0;
            if (!constant_u32(ins.args[3], &scope) ||
                !constant_u32(ins.args[4], &sem))
                return fail(error,
                            "OpAtomicLoad scope/semantics must be constants");
            if (!check_scope(scope, error) ||
                !check_order(sem, true, error))
                return false;
            if (p.space == Ptr::Space::ImageTexel) {
                const bool is_r32u =
                    p.storage_format ==
                    aurora::BindingSlot::StorageFormat::R32Uint;
                const bool is_r32s =
                    p.storage_format ==
                    aurora::BindingSlot::StorageFormat::R32Sint;
                if ((!is_r32u && !is_r32s) || rt->width != 32 ||
                    rt->is_signed != is_r32s)
                    return fail(error,
                                "OpAtomicLoad on a storage image requires an "
                                "R32_UINT/R32_SINT image matching the result "
                                "signedness");
                const std::string call =
                    p.storage_array
                        ? "call i32 @aurora.storage_image_load_u32_array(i32 " +
                              std::to_string(p.storage_desc) + ", i32 " +
                              std::to_string(p.storage_array_count) +
                              ", i32 " + p.storage_array_index + ", i32 " +
                              p.texel_x + ", i32 " + p.texel_y + ")"
                        : "call i32 @aurora.storage_image_load_u32(i32 " +
                              std::to_string(p.storage_desc) + ", i32 " +
                              p.texel_x + ", i32 " + p.texel_y + ")";
                Emitted e;
                e.ty = "i32";
                e.uniform = false;
                e.text = tmp_expr(call);
                values_[result_id] = e;
                return true;
            }
            if (p.space == Ptr::Space::Storage &&
                p.storage == StorageUniform)
                return fail(error,
                            "OpAtomicLoad on a uniform block is not allowed "
                            "(uniform blocks are read-only)");
            if (p.space == Ptr::Space::InlineUniform)
                return fail(error,
                            "OpAtomicLoad on an inline uniform block is not "
                            "allowed (uniform blocks are read-only)");
            if (p.space != Ptr::Space::Storage &&
                p.space != Ptr::Space::Shared &&
                p.space != Ptr::Space::Physical)
                return fail(error,
                            "OpAtomicLoad requires a StorageBuffer, "
                            "Workgroup or PhysicalStorageBuffer pointer");
            const Type* pt = type_of(p.cur_type);
            if (!pt || pt->kind != Type::Int || pt->width != rt->width)
                return fail(error,
                            "OpAtomicLoad pointer element width does not "
                            "match the result width");
            if (p.const_offset % static_cast<int64_t>(rt->width / 8) != 0)
                return fail(error,
                            "OpAtomicLoad address is not naturally aligned");
            if (rt->width == 64) {
                if (p.space == Ptr::Space::Shared)
                    uses_int64_shared_atomics_ = true;
                else if (p.space == Ptr::Space::Storage ||
                         p.space == Ptr::Space::Physical)
                    uses_int64_buffer_atomics_ = true;
            }
            Insn ld;
            ld.op = OpLoad;
            ld.args = {result_type, result_id, ptr_id};
            return load(ld, error);
        }
        if (op == OpAtomicStore) {
            if (ins.args.size() != 4)
                return fail(error, "malformed OpAtomicStore");
            const uint32_t ptr_id = ins.args[0];
            auto pit = ptrs_.find(ptr_id);
            if (pit == ptrs_.end())
                return fail(error, "OpAtomicStore pointer is not defined");
            Ptr p = pit->second;
            uint32_t scope = 0, sem = 0;
            if (!constant_u32(ins.args[1], &scope) ||
                !constant_u32(ins.args[2], &sem))
                return fail(error,
                            "OpAtomicStore scope/semantics must be constants");
            if (!check_scope(scope, error) ||
                !check_order(sem, false, error))
                return false;
            const uint32_t value_id = ins.args[3];
            Emitted value;
            if (!operand(value_id, &value, error)) return false;
            if (p.space == Ptr::Space::ImageTexel) {
                const bool is_r32u =
                    p.storage_format ==
                    aurora::BindingSlot::StorageFormat::R32Uint;
                const bool is_r32s =
                    p.storage_format ==
                    aurora::BindingSlot::StorageFormat::R32Sint;
                if ((!is_r32u && !is_r32s) || value.ty != "i32" ||
                    value.is_vector())
                    return fail(error,
                                "OpAtomicStore on a storage image requires "
                                "an R32_UINT/R32_SINT image and scalar i32 "
                                "value");
                emit_line(
                    p.storage_array
                        ? "call void @aurora.storage_image_store_u32_array("
                          "i32 " +
                              std::to_string(p.storage_desc) + ", i32 " +
                              std::to_string(p.storage_array_count) +
                              ", i32 " + p.storage_array_index + ", i32 " +
                              p.texel_x + ", i32 " + p.texel_y + ", i32 " +
                              value.text + ")"
                        : "call void @aurora.storage_image_store_u32(i32 " +
                              std::to_string(p.storage_desc) + ", i32 " +
                              p.texel_x + ", i32 " + p.texel_y + ", i32 " +
                              value.text + ")");
                return true;
            }
            if (p.space == Ptr::Space::Storage &&
                p.storage == StorageUniform)
                return fail(error,
                            "OpAtomicStore on a uniform block is not allowed "
                            "(uniform blocks are read-only)");
            if (p.space == Ptr::Space::InlineUniform)
                return fail(error,
                            "OpAtomicStore on an inline uniform block is not "
                            "allowed (uniform blocks are read-only)");
            if (p.space != Ptr::Space::Storage &&
                p.space != Ptr::Space::Shared &&
                p.space != Ptr::Space::Physical)
                return fail(error,
                            "OpAtomicStore requires a StorageBuffer, "
                            "Workgroup or PhysicalStorageBuffer pointer");
            const Type* pt = type_of(p.cur_type);
            if (!pt || pt->kind != Type::Int ||
                (value.ty != "i32" && value.ty != "i64") ||
                pt->width != (value.ty == "i64" ? 64u : 32u))
                return fail(error,
                            "OpAtomicStore value width does not match the "
                            "pointer element");
            if (p.const_offset %
                    static_cast<int64_t>(value.ty == "i64" ? 8 : 4) != 0)
                return fail(error,
                            "OpAtomicStore address is not naturally aligned");
            if (value.ty == "i64") {
                if (p.space == Ptr::Space::Shared)
                    uses_int64_shared_atomics_ = true;
                else if (p.space == Ptr::Space::Storage ||
                         p.space == Ptr::Space::Physical)
                    uses_int64_buffer_atomics_ = true;
            }
            Insn st;
            st.op = OpStore;
            st.args = {ptr_id, value_id};
            return store(st, error);
        }
        return atomic(ins, error);
    }

    bool Frontend::atomic(const Insn& ins, std::string* error) {
        const uint16_t op = ins.op;
        if (op == OpAtomicFAddEXT || op == OpAtomicFMinEXT ||
            op == OpAtomicFMaxEXT)
            return atomic_float(ins, error);
        if (op == OpAtomicExchange && !ins.args.empty()) {
            const Type* rt = type_of(ins.args[0]);
            if (rt && (rt->kind == Type::Float ||
                       (rt->kind == Type::Vector && rt->elem &&
                        type_of(rt->elem) &&
                        type_of(rt->elem)->kind == Type::Float)))
                return atomic_float(ins, error);
        }
        bool cas = false;
        uint32_t selector = 0;
        bool is_signed = false;
        const bool is_incdec =
            op == OpAtomicIIncrement || op == OpAtomicIDecrement;
        switch (op) {
            case OpAtomicIAdd: selector = 0; break;  // atom::ADD
            case OpAtomicISub: selector = 0; break;  // ADD of the negated value
            case OpAtomicIIncrement: selector = 0; break;
            case OpAtomicIDecrement: selector = 0; break;
            case OpAtomicSMin: selector = 1; is_signed = true; break;
            case OpAtomicUMin: selector = 1; break;
            case OpAtomicSMax: selector = 2; is_signed = true; break;
            case OpAtomicUMax: selector = 2; break;
            case OpAtomicAnd: selector = 3; break;
            case OpAtomicOr: selector = 4; break;
            case OpAtomicXor: selector = 5; break;
            case OpAtomicExchange: selector = 6; break;
            case OpAtomicCompareExchange:
            case OpAtomicCompareExchangeWeak: selector = 7; cas = true; break;
            default:
                return fail(error,
                            "SPIR-V atomic opcode " + std::to_string(op) +
                                " is not supported (integer RMW atomics: "
                                "IAdd/ISub/Increment/Decrement/SMin/UMin/"
                                "SMax/UMax/And/Or/Xor/Exchange/CompareExchange"
                                " only)");
        }
        const size_t expected = cas ? 8 : (is_incdec ? 5 : 6);
        if (ins.args.size() != expected)
            return fail(error, "malformed atomic instruction (expected " +
                                   std::to_string(expected) + " operands)");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t ptr_id = ins.args[2];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Int)
            return fail(error,
                        "atomic result type must be a 32- or 64-bit integer");
        if (rt->width != 32 && rt->width != 64)
            return fail(error,
                        std::to_string(rt->width) +
                            "-bit atomics are not supported: the AISA RTL "
                            "implements 32-bit ATOM/ATOMS and the bounded "
                            "64-bit global atomic subset (other widths are "
                            "rejected, never scalarised)");
        const uint32_t width = rt->width;
        if (width == 64 &&
            op != OpAtomicIAdd && op != OpAtomicISub &&
            op != OpAtomicIIncrement && op != OpAtomicIDecrement &&
            op != OpAtomicSMin && op != OpAtomicUMin &&
            op != OpAtomicSMax && op != OpAtomicUMax &&
            op != OpAtomicAnd && op != OpAtomicOr && op != OpAtomicXor &&
            op != OpAtomicExchange && op != OpAtomicCompareExchange &&
            op != OpAtomicCompareExchangeWeak)
            return fail(error,
                        "64-bit SPIR-V atomic opcode " + std::to_string(op) +
                            " is not supported (integer RMW atomics only)");
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end())
            return fail(error, "atomic operand is not a pointer");
        Ptr p = pit->second;
        if (p.space == Ptr::Space::ImageTexel ||
            p.space == Ptr::Space::Storage ||
            p.space == Ptr::Space::Physical)
            has_storage_side_effects_ = true;
        if (p.space == Ptr::Space::ImageTexel) {
            const bool is_r32u =
                p.storage_format ==
                aurora::BindingSlot::StorageFormat::R32Uint;
            const bool is_r32s =
                p.storage_format ==
                aurora::BindingSlot::StorageFormat::R32Sint;
            if ((!is_r32u && !is_r32s) || rt->kind != Type::Int ||
                rt->width != 32 || rt->is_signed != is_r32s)
                return fail(error,
                            "storage-image atomics are bounded to R32_UINT "
                            "uimage2D (unsigned result) and R32_SINT "
                            "iimage2D (signed result); result signedness "
                            "must match the image format");
            if (op != OpAtomicIAdd && op != OpAtomicISub &&
                op != OpAtomicIIncrement && op != OpAtomicIDecrement &&
                op != OpAtomicSMin && op != OpAtomicUMin &&
                op != OpAtomicSMax && op != OpAtomicUMax &&
                op != OpAtomicAnd && op != OpAtomicOr &&
                op != OpAtomicXor && op != OpAtomicExchange &&
                op != OpAtomicCompareExchange &&
                op != OpAtomicCompareExchangeWeak)
                return fail(error,
                            "SPIR-V atomic opcode " +
                                std::to_string(op) +
                                " is not supported on R32 integer storage "
                                "images (integer RMW atomics only)");
            if (is_r32u && (op == OpAtomicSMin || op == OpAtomicSMax))
                return fail(error,
                            "signed image atomic opcode " +
                                std::to_string(op) +
                                " requires an R32_SINT iimage2D");
            if (is_r32s && (op == OpAtomicUMin || op == OpAtomicUMax))
                return fail(error,
                            "unsigned image atomic opcode " +
                                std::to_string(op) +
                                " requires an R32_UINT uimage2D");
            uint32_t scope = 0;
            if (!constant_u32(ins.args[3], &scope))
                return fail(error, "atomic memory scope must be a constant");
            if (scope != ScopeDevice && scope != ScopeWorkgroup &&
                scope != ScopeSubgroup && scope != ScopeInvocation)
                return fail(error,
                            "atomic scope " + std::to_string(scope) +
                                " is not supported (Device, Workgroup, "
                                "Subgroup and Invocation are subsumed by the "
                                "device-scope AISA atomic; CrossDevice/"
                                "QueueFamily are not)");
            auto check_semantics = [&](uint32_t id,
                                       uint32_t* sem_out) -> bool {
                uint32_t sem = 0;
                if (!constant_u32(id, &sem))
                    return fail(error,
                                "atomic memory semantics must be a constant");
                if ((sem & ~kSemanticsOrderMask) != 0)
                    return fail(error,
                                "atomic memory semantics " +
                                    std::to_string(sem) +
                                    " use flags outside Acquire/Release/"
                                    "AcquireRelease/SequentiallyConsistent");
                *sem_out = sem;
                return true;
            };
            uint32_t semantics = 0;
            if (!check_semantics(ins.args[4], &semantics)) return false;
            if (cas) {
                uint32_t unequal = 0;
                if (!check_semantics(ins.args[5], &unequal)) return false;
            }
            std::string value_text = "1";
            if (is_incdec) {
                if (op == OpAtomicIDecrement) value_text = "-1";
            } else {
                Emitted value;
                if (!operand(ins.args[cas ? 6 : 5], &value, error))
                    return false;
                if (value.is_vector() || value.ty != "i32")
                    return fail(error,
                                "R32 integer image atomic operand must be a "
                                "scalar 32-bit integer");
                value_text = value.text;
            }
            if (op == OpAtomicISub) {
                value_text =
                    tmp_expr("sub i32 0, " + value_text);
            }
            std::string compare_text = "0";
            if (cas) {
                Emitted cmp;
                if (!operand(ins.args[7], &cmp, error)) return false;
                if (cmp.is_vector() || cmp.ty != "i32")
                    return fail(error,
                                "R32 integer image atomic compare value must "
                                "be a scalar 32-bit integer");
                compare_text = cmp.text;
            }
            const std::string ityp = is_r32s ? "5" : "4";
            const std::string call =
                p.storage_array
                    ? "call i32 @aurora.storage_image_atomic_array(i32 " +
                          std::to_string(p.storage_desc) + ", i32 " +
                          std::to_string(p.storage_array_count) + ", i32 " +
                          p.storage_array_index + ", i32 " + p.texel_x +
                          ", i32 " + p.texel_y + ", i32 " + value_text +
                          ", i32 " + compare_text + ", i32 " +
                          std::to_string(selector) + ", i32 " + ityp + ")"
                    : "call i32 @aurora.storage_image_atomic(i32 " +
                          std::to_string(p.storage_desc) + ", i32 " +
                          p.texel_x + ", i32 " + p.texel_y + ", i32 " +
                          value_text + ", i32 " + compare_text + ", i32 " +
                          std::to_string(selector) + ", i32 " + ityp + ")";
            Emitted e;
            e.ty = "i32";
            e.uniform = false;
            e.text = tmp_expr(call);
            values_[result_id] = e;
            return true;
        }
        if (p.space == Ptr::Space::Storage &&
            p.storage == StorageUniform)
            return fail(error,
                        "atomics on a uniform block are not allowed (uniform "
                        "blocks are read-only)");
        if (p.space == Ptr::Space::InlineUniform)
            return fail(error,
                        "atomics on an inline uniform block are not allowed "
                        "(uniform blocks are read-only)");
        if (p.space != Ptr::Space::Storage && p.space != Ptr::Space::Shared &&
            p.space != Ptr::Space::Physical)
            return fail(error,
                        "atomics require a StorageBuffer, Workgroup or "
                        "PhysicalStorageBuffer pointer (uniform/push-constant/"
                        "stage pointers are read-only or not addressable)");
        const Type* pt = type_of(p.cur_type);
        if (!pt || pt->kind != Type::Int)
            return fail(error,
                        "atomic pointer element must be an integer");
        if (pt->width != width)
            return fail(error,
                        "atomic pointer element width " +
                            std::to_string(pt->width) +
                            " does not match the result width " +
                            std::to_string(width));
        if (p.const_offset % static_cast<int64_t>(width / 8) != 0)
            return fail(error,
                        "atomic address is not " + std::to_string(width / 8) +
                            "-byte aligned (constant offset " +
                            std::to_string(p.const_offset) + ")");
        if (width == 64) {
            if (p.space == Ptr::Space::Shared)
                uses_int64_shared_atomics_ = true;
            else if (p.space == Ptr::Space::Storage ||
                     p.space == Ptr::Space::Physical)
                uses_int64_buffer_atomics_ = true;
        }
        uint32_t scope = 0;
        if (!constant_u32(ins.args[3], &scope))
            return fail(error, "atomic memory scope must be a constant");
        if (scope != ScopeDevice && scope != ScopeWorkgroup &&
            scope != ScopeSubgroup && scope != ScopeInvocation)
            return fail(error,
                        "atomic scope " + std::to_string(scope) +
                            " is not supported (Device, Workgroup, Subgroup "
                            "and Invocation are subsumed by the device-scope "
                            "AISA atomic; CrossDevice/QueueFamily are not)");
        auto check_semantics = [&](uint32_t id, uint32_t* sem_out) -> bool {
            uint32_t sem = 0;
            if (!constant_u32(id, &sem))
                return fail(error, "atomic memory semantics must be a "
                                   "constant");
            if ((sem & ~kSemanticsOrderMask) != 0)
                return fail(error,
                            "atomic memory semantics " + std::to_string(sem) +
                                " use flags outside Acquire/Release/"
                                "AcquireRelease/SequentiallyConsistent");
            *sem_out = sem;
            return true;
        };
        uint32_t semantics = 0;
        if (!check_semantics(ins.args[4], &semantics)) return false;
        if (cas) {
            uint32_t unequal = 0;
            if (!check_semantics(ins.args[5], &unequal)) return false;
        }
        const std::string ity = width == 64 ? "i64" : "i32";
        std::string value_text = "1";
        if (is_incdec) {
            if (op == OpAtomicIDecrement) value_text = "-1";
        } else {
            const uint32_t value_id = ins.args[cas ? 6 : 5];
            Emitted value;
            if (!operand(value_id, &value, error)) return false;
            if (value.is_vector() || value.ty != ity)
                return fail(error,
                            "atomic operand must be a scalar " +
                                std::to_string(width) + "-bit integer");
            value_text = value.text;
            if (op == OpAtomicISub) {
                // No AISA atomic subtract: ADD the two's-complement negation,
                // which is exact modulo 2^32 / 2^64.
                value_text = tmp_expr("sub " + ity + " 0, " + value_text);
            }
        }
        std::string compare_text = width == 64 ? "0" : "0";
        if (width == 64 && !cas) compare_text = "0";
        if (cas) {
            Emitted cmp;
            if (!operand(ins.args[7], &cmp, error)) return false;
            if (cmp.is_vector() || cmp.ty != ity)
                return fail(error,
                            "atomic compare value must be a scalar " +
                                std::to_string(width) + "-bit integer");
            compare_text = cmp.text;
        }
        Ptr q = p;
        ensure_base(&q);
        flush_ptr(&q);
        if (q.llvm.empty())
            return fail(error, "atomic pointer has no base");
        std::string atomic_ptr;
        std::string atomic_ok;
        if (!robust_guard_ptr(q, width / 8, true, &atomic_ptr, &atomic_ok))
            return false;
        const std::string typ = width == 64 ? "6" :
            (is_signed ? "5" : "4");  // TYP_U64 / TYP_S32 / TYP_U32
        const std::string fn = width == 64 ? "@aurora.atomic_i64"
                                           : "@aurora.atomic_i32";
        const std::string signed_arg =
            width == 64 ? ", i32 " + std::to_string(is_signed ? 1 : 0) : "";
        const std::string call =
            "call " + ity + " " + fn + "(ptr " + atomic_ptr + ", " + ity +
            " " + value_text + ", " + ity + " " + compare_text + ", i32 " +
            std::to_string(selector) + ", i32 " + typ + ", i32 " +
            std::to_string(scope) + ", i32 " + std::to_string(semantics) +
            signed_arg + ")";
        std::string result = tmp_expr(call);
        if (!atomic_ok.empty()) {
            result = tmp_expr("select i1 " + atomic_ok + ", " + ity + " " +
                              result + ", " + ity + " 0");
        }
        Emitted e;
        e.ty = ity;
        e.uniform = false;
        e.text = result;
        values_[result_id] = e;
        return true;
    }

    void Frontend::note_float32_atomic_use(uint16_t op, const Ptr& p) {
        const bool add = op == OpAtomicFAddEXT;
        const bool minmax =
            op == OpAtomicFMinEXT || op == OpAtomicFMaxEXT;
        switch (p.space) {
            case Ptr::Space::Storage:
            case Ptr::Space::Physical:
                if (add)
                    uses_float32_buffer_atomic_add_ = true;
                else if (minmax)
                    uses_float32_buffer_atomic_minmax_ = true;
                else
                    uses_float32_buffer_atomics_ = true;
                break;
            case Ptr::Space::Shared:
                if (add)
                    uses_float32_shared_atomic_add_ = true;
                else if (minmax)
                    uses_float32_shared_atomic_minmax_ = true;
                else
                    uses_float32_shared_atomics_ = true;
                break;
            case Ptr::Space::ImageTexel:
                if (add)
                    uses_float32_image_atomic_add_ = true;
                else if (minmax)
                    uses_float32_image_atomic_minmax_ = true;
                else
                    uses_float32_image_atomics_ = true;
                break;
            default:
                break;
        }
    }

    // Emit an internal alwaysinline helper containing the CAS retry loop for
    // a single R32_SFLOAT image atomic.  The descriptor selector, array
    // metadata, scope and semantics are embedded as constants; only the
    // coordinate/index/value are passed as arguments so alwaysinline can
    // substitute caller SSA values without splitting the caller's block
    // (preserving SPIR-V OpPhi predecessor labels).
    std::string Frontend::make_fatomic_image_helper(uint16_t op,
                                                    const Ptr& p) {
        const std::string fn =
            "__aurora_fatomic_img" + std::to_string(float_atomic_counter_++);
        std::ostringstream h;
        const bool arr = p.storage_array;
        if (arr) {
            h << "define internal i32 @" << fn
              << "(i32 %idx, i32 %x, i32 %y, i32 %val) alwaysinline {\n"
                 "entry:\n"
                 "  br label %loop\n"
                 "loop:\n"
                 "  %guess = phi i32 [ 0, %entry ], [ %old, %loop ]\n"
                 "  %gf = bitcast i32 %guess to float\n"
                 "  %vf = bitcast i32 %val to float\n";
        } else {
            h << "define internal i32 @" << fn
              << "(i32 %x, i32 %y, i32 %val) alwaysinline {\n"
                 "entry:\n"
                 "  br label %loop\n"
                 "loop:\n"
                 "  %guess = phi i32 [ 0, %entry ], [ %old, %loop ]\n"
                 "  %gf = bitcast i32 %guess to float\n"
                 "  %vf = bitcast i32 %val to float\n";
        }
        if (op == OpAtomicFAddEXT) {
            h << "  %res = fadd float %gf, %vf\n";
        } else if (op == OpAtomicFMinEXT) {
            h << "  %res = call float @aurora.fmin(float %gf, float %vf)\n";
        } else {
            h << "  %res = call float @aurora.fmax(float %gf, float %vf)\n";
        }
        h << "  %next = bitcast float %res to i32\n";
        if (arr) {
            h << "  %old = call i32 @aurora.storage_image_atomic_array(i32 "
              << p.storage_desc << ", i32 " << p.storage_array_count
              << ", i32 %idx, i32 %x, i32 %y, i32 %next, i32 %guess, i32 7, "
                 "i32 4)\n";
        } else {
            h << "  %old = call i32 @aurora.storage_image_atomic(i32 "
              << p.storage_desc
              << ", i32 %x, i32 %y, i32 %next, i32 %guess, i32 7, i32 4)\n";
        }
        h << "  %done = icmp eq i32 %old, %guess\n"
             "  br i1 %done, label %exit, label %loop\n"
             "exit:\n"
             "  ret i32 %old\n"
             "}\n\n";
        deferred_functions_ += h.str();
        return fn;
    }

    bool Frontend::atomic_float(const Insn& ins, std::string* error) {
        const uint16_t op = ins.op;
        const bool is_load = op == OpAtomicLoad;
        const bool is_store = op == OpAtomicStore;
        const bool is_exchange = op == OpAtomicExchange;
        const bool is_fadd = op == OpAtomicFAddEXT;
        const bool is_fmin = op == OpAtomicFMinEXT;
        const bool is_fmax = op == OpAtomicFMaxEXT;
        if (!is_load && !is_store && !is_exchange && !is_fadd && !is_fmin &&
            !is_fmax)
            return fail(error,
                        "SPIR-V opcode " + std::to_string(op) +
                            " is not a supported scalar float32 atomic "
                            "(OpAtomicExchange, OpAtomicLoad, OpAtomicStore, "
                            "OpAtomicFAddEXT, OpAtomicFMinEXT and "
                            "OpAtomicFMaxEXT only)");
        if (is_fadd && !env_.has_capability(CapAtomicFloat32AddEXT))
            return fail(error,
                        "OpAtomicFAddEXT requires SPIR-V capability "
                        "AtomicFloat32AddEXT");
        if ((is_fmin || is_fmax) &&
            !env_.has_capability(CapAtomicFloat32MinMaxEXT))
            return fail(error,
                        "OpAtomicFMinEXT/OpAtomicFMaxEXT require SPIR-V "
                        "capability AtomicFloat32MinMaxEXT");
        const size_t expected = is_load ? 5u : (is_store ? 4u : 6u);
        if (ins.args.size() != expected)
            return fail(error,
                        "malformed floating-point atomic instruction "
                        "(expected " +
                            std::to_string(expected) + " operands)");

        auto check_scope = [&](uint32_t scope) -> bool {
            if (scope != ScopeDevice && scope != ScopeWorkgroup &&
                scope != ScopeSubgroup && scope != ScopeInvocation)
                return fail(error,
                            "atomic scope " + std::to_string(scope) +
                                " is not supported (Device, Workgroup, "
                                "Subgroup and Invocation are subsumed by the "
                                "device-scope AISA atomic; CrossDevice/"
                                "QueueFamily are not)");
            return true;
        };
        // kind: 0 = read-modify-write, 1 = atomic load, 2 = atomic store.
        auto check_semantics = [&](uint32_t sem, int kind) -> bool {
            if ((sem & ~kSemanticsOrderMask) != 0)
                return fail(error,
                            "atomic memory semantics " +
                                std::to_string(sem) +
                                " use flags outside Acquire/Release/"
                                "AcquireRelease/SequentiallyConsistent");
            const uint32_t ord = sem & kSemanticsOrderMask;
            if (ord != 0 && (ord & (ord - 1)) != 0)
                return fail(error,
                            "atomic memory semantics " +
                                std::to_string(sem) +
                                " set more than one ordering flag");
            if (kind == 1 && (ord == 0x4u || ord == 0x8u))
                return fail(error,
                            "atomic load semantics cannot include Release or "
                            "AcquireRelease");
            if (kind == 2 && (ord == 0x2u || ord == 0x8u))
                return fail(error,
                            "atomic store semantics cannot include Acquire or "
                            "AcquireRelease");
            return true;
        };
        auto fail_float_type = [&](const Type* t, const char* what) -> bool {
            if (t && t->kind == Type::Vector)
                return fail(error,
                            std::string("vector floating-point atomics are "
                                        "not supported (") +
                                what +
                                " must be scalar binary32; float16/float64/"
                                "vector and sparse forms are rejected)");
            if (t && t->kind == Type::Float &&
                (t->width == 16 || t->width == 64))
                return fail(error,
                            std::string(t->width == 16 ? "float16" : "float64") +
                                " floating-point atomics are not supported (" +
                                what +
                                " must be scalar binary32; float16/float64/"
                                "vector and sparse forms are rejected)");
            return fail(error,
                        std::string(what) +
                            " must be a scalar 32-bit float (float16/"
                            "float64/vector and sparse floating-point atomics "
                            "are not supported)");
        };

        const uint32_t ptr_id = ins.args[is_store ? 0 : 2];
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end())
            return fail(error, "atomic operand is not a pointer");
        Ptr p = pit->second;
        const Type* pt = type_of(p.cur_type);
        const Type* rt = is_store ? nullptr : type_of(ins.args[0]);

        if (is_load || is_store) {
            if (is_load && (!rt || rt->kind != Type::Float || rt->width != 32))
                return fail_float_type(rt, "OpAtomicLoad result type");
            if (!pt || pt->kind != Type::Float || pt->width != 32)
                return fail_float_type(pt, "floating-point atomic pointer "
                                           "element type");
            uint32_t scope = 0, sem = 0;
            if (is_load) {
                if (!constant_u32(ins.args[3], &scope) ||
                    !constant_u32(ins.args[4], &sem))
                    return fail(error,
                                "OpAtomicLoad scope/semantics must be "
                                "constants");
                if (!check_scope(scope) ||
                    !check_semantics(sem, 1))
                    return false;
            } else {
                if (!constant_u32(ins.args[1], &scope) ||
                    !constant_u32(ins.args[2], &sem))
                    return fail(error,
                                "OpAtomicStore scope/semantics must be "
                                "constants");
                if (!check_scope(scope) ||
                    !check_semantics(sem, 2))
                    return false;
                Emitted value;
                if (!operand(ins.args[3], &value, error)) return false;
                if (value.is_vector() || value.ty != "float")
                    return fail(error,
                                "OpAtomicStore float value must be a scalar "
                                "32-bit float");
            }
            if (p.space == Ptr::Space::ImageTexel) {
                if (p.storage_format !=
                    aurora::BindingSlot::StorageFormat::R32Sfloat)
                    return fail(error,
                                "floating-point image atomics are bounded to "
                                "R32_SFLOAT `layout(r32f)` storage images/"
                                "texel buffers; other storage-image formats "
                                "are not supported");
                note_float32_atomic_use(op, p);
                if (is_load) {
                    const std::string word = tmp_expr(
                        p.storage_array
                            ? "call i32 @aurora.storage_image_load_u32_array("
                              "i32 " +
                                  std::to_string(p.storage_desc) + ", i32 " +
                                  std::to_string(p.storage_array_count) +
                                  ", i32 " + p.storage_array_index + ", i32 " +
                                  p.texel_x + ", i32 " + p.texel_y + ")"
                            : "call i32 @aurora.storage_image_load_u32(i32 " +
                                  std::to_string(p.storage_desc) + ", i32 " +
                                  p.texel_x + ", i32 " + p.texel_y + ")");
                    Emitted e;
                    e.ty = "float";
                    e.uniform = false;
                    e.text = tmp_expr("bitcast i32 " + word + " to float");
                    values_[ins.args[1]] = e;
                } else {
                    has_storage_side_effects_ = true;
                    Emitted value;
                    if (!operand(ins.args[3], &value, error)) return false;
                    const std::string bits =
                        tmp_expr("bitcast float " + value.text + " to i32");
                    emit_line(
                        p.storage_array
                            ? "call void @aurora.storage_image_store_u32_"
                              "array(i32 " +
                                  std::to_string(p.storage_desc) + ", i32 " +
                                  std::to_string(p.storage_array_count) +
                                  ", i32 " + p.storage_array_index + ", i32 " +
                                  p.texel_x + ", i32 " + p.texel_y + ", i32 " +
                                  bits + ")"
                            : "call void @aurora.storage_image_store_u32("
                              "i32 " +
                                  std::to_string(p.storage_desc) + ", i32 " +
                                  p.texel_x + ", i32 " + p.texel_y + ", i32 " +
                                  bits + ")");
                }
                return true;
            }
            if (p.space == Ptr::Space::Storage &&
                p.storage == StorageUniform)
                return fail(error,
                            "floating-point atomics on a uniform block are "
                            "not allowed (uniform blocks are read-only)");
            if (p.space == Ptr::Space::InlineUniform)
                return fail(error,
                            "floating-point atomics on an inline uniform "
                            "block are not allowed (uniform blocks are "
                            "read-only)");
            if (p.space != Ptr::Space::Storage &&
                p.space != Ptr::Space::Shared &&
                p.space != Ptr::Space::Physical)
                return fail(error,
                            "floating-point atomics require a StorageBuffer, "
                            "Workgroup or PhysicalStorageBuffer pointer");
            if (p.const_offset % 4 != 0)
                return fail(error,
                            "floating-point atomic address is not 4-byte "
                            "aligned (constant offset " +
                                std::to_string(p.const_offset) + ")");
            note_float32_atomic_use(op, p);
            if (is_load) {
                Insn ld;
                ld.op = OpLoad;
                ld.args = {ins.args[0], ins.args[1], ptr_id};
                return load(ld, error);
            }
            if (p.space == Ptr::Space::Storage ||
                p.space == Ptr::Space::Physical)
                has_storage_side_effects_ = true;
            Insn st;
            st.op = OpStore;
            st.args = {ptr_id, ins.args[3]};
            return store(st, error);
        }

        // RMW floating-point atomics: exchange / add / min / max.
        if (!rt)
            return fail(error,
                        "floating-point atomic has an unknown result type");
        if (rt->kind != Type::Float || rt->width != 32)
            return fail_float_type(rt, "floating-point atomic result type");
        if (!pt || pt->kind != Type::Float || pt->width != 32)
            return fail_float_type(pt, "floating-point atomic pointer "
                                       "element type");
        uint32_t scope = 0, sem = 0;
        if (!constant_u32(ins.args[3], &scope) ||
            !constant_u32(ins.args[4], &sem))
            return fail(error,
                        "atomic memory scope/semantics must be constants");
        if (!check_scope(scope) || !check_semantics(sem, 0))
            return false;
        Emitted value;
        if (!operand(ins.args[5], &value, error)) return false;
        if (value.is_vector() || value.ty != "float")
            return fail(error,
                        "floating-point atomic operand must be a scalar "
                        "32-bit float");

        if (p.space == Ptr::Space::ImageTexel) {
            if (p.storage_format !=
                aurora::BindingSlot::StorageFormat::R32Sfloat)
                return fail(error,
                            "floating-point image atomics are bounded to "
                            "R32_SFLOAT `layout(r32f)` storage images/texel "
                            "buffers; other storage-image formats are not "
                            "supported");
            has_storage_side_effects_ = true;
            note_float32_atomic_use(op, p);
            const std::string bits =
                tmp_expr("bitcast float " + value.text + " to i32");
            std::string old_bits;
            if (is_exchange) {
                old_bits = tmp_expr(
                    p.storage_array
                        ? "call i32 @aurora.storage_image_atomic_array(i32 " +
                              std::to_string(p.storage_desc) + ", i32 " +
                              std::to_string(p.storage_array_count) +
                              ", i32 " + p.storage_array_index + ", i32 " +
                              p.texel_x + ", i32 " + p.texel_y + ", i32 " +
                              bits + ", i32 0, i32 6, i32 4)"
                        : "call i32 @aurora.storage_image_atomic(i32 " +
                              std::to_string(p.storage_desc) + ", i32 " +
                              p.texel_x + ", i32 " + p.texel_y + ", i32 " +
                              bits + ", i32 0, i32 6, i32 4)");
            } else {
                const std::string fn = make_fatomic_image_helper(op, p);
                old_bits = tmp_expr(
                    p.storage_array
                        ? "call i32 @" + fn + "(i32 " +
                              p.storage_array_index + ", i32 " + p.texel_x +
                              ", i32 " + p.texel_y + ", i32 " + bits + ")"
                        : "call i32 @" + fn + "(i32 " + p.texel_x + ", i32 " +
                              p.texel_y + ", i32 " + bits + ")");
            }
            Emitted e;
            e.ty = "float";
            e.uniform = false;
            e.text = tmp_expr("bitcast i32 " + old_bits + " to float");
            values_[ins.args[1]] = e;
            return true;
        }
        if (p.space == Ptr::Space::Storage && p.storage == StorageUniform)
            return fail(error,
                        "floating-point atomics on a uniform block are not "
                        "allowed (uniform blocks are read-only)");
        if (p.space == Ptr::Space::InlineUniform)
            return fail(error,
                        "floating-point atomics on an inline uniform block "
                        "are not allowed (uniform blocks are read-only)");
        if (p.space != Ptr::Space::Storage &&
            p.space != Ptr::Space::Shared &&
            p.space != Ptr::Space::Physical)
            return fail(error,
                        "floating-point atomics require a StorageBuffer, "
                        "Workgroup or PhysicalStorageBuffer pointer");
        if (p.const_offset % 4 != 0)
            return fail(error,
                        "floating-point atomic address is not 4-byte aligned "
                        "(constant offset " +
                            std::to_string(p.const_offset) + ")");
        if (p.space == Ptr::Space::Storage ||
            p.space == Ptr::Space::Physical)
            has_storage_side_effects_ = true;
        note_float32_atomic_use(op, p);
        Ptr q = p;
        ensure_base(&q);
        flush_ptr(&q);
        if (q.llvm.empty())
            return fail(error, "atomic pointer has no base");
        std::string atomic_ptr;
        std::string atomic_ok;
        if (!robust_guard_ptr(q, 4, true, &atomic_ptr, &atomic_ok))
            return false;
        const std::string bits =
            tmp_expr("bitcast float " + value.text + " to i32");
        std::string old_bits;
        if (is_exchange) {
            old_bits = tmp_expr(
                "call i32 @aurora.atomic_i32(ptr " + atomic_ptr + ", i32 " +
                bits + ", i32 0, i32 6, i32 4, i32 " +
                std::to_string(scope) + ", i32 " + std::to_string(sem) +
                ")");
        } else {
            const char* fn = is_fadd  ? "@__aurora_fatomic_add"
                             : is_fmin ? "@__aurora_fatomic_min"
                                       : "@__aurora_fatomic_max";
            old_bits = tmp_expr(
                std::string("call i32 ") + fn + "(ptr " + atomic_ptr +
                ", i32 " + bits + ", i32 " + std::to_string(scope) +
                ", i32 " + std::to_string(sem) + ")");
        }
        if (!atomic_ok.empty())
            old_bits = tmp_expr("select i1 " + atomic_ok + ", i32 " +
                                old_bits + ", i32 0");
        Emitted e;
        e.ty = "float";
        e.uniform = false;
        e.text = tmp_expr("bitcast i32 " + old_bits + " to float");
        values_[ins.args[1]] = e;
        return true;
    }

    // ----- 64-bit bitfield / bit-manipulation / extended arithmetic --------
    bool Frontend::bitfield_insn(const Insn& ins, std::string* error) {
        const bool insert = ins.op == OpBitFieldInsert;
        const size_t need = insert ? 6u : 5u;
        if (ins.args.size() != need)
            return fail(error, "malformed bitfield operation");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "bitfield op has an unknown type");
        Emitted base, insval, off, cnt;
        if (!operand(ins.args[2], &base, error)) return false;
        size_t pos = 3;
        if (insert) {
            if (!operand(ins.args[pos++], &insval, error)) return false;
        }
        if (!operand(ins.args[pos++], &off, error)) return false;
        if (!operand(ins.args[pos++], &cnt, error)) return false;

        const bool is_vec = rt->kind == Type::Vector;
        const uint32_t ncomp = is_vec ? rt->count : 1;
        if (!is_vec && rt->kind != Type::Int)
            return fail(error, "bitfield op result must be scalar or vector "
                               "integer");
        const uint32_t etid = is_vec ? rt->elem : result_type;
        const Type* et = type_of(etid);
        if (!et || et->kind != Type::Int ||
            (et->width != 32 && et->width != 64))
            return fail(error, "bitfield ops support only 32/64-bit integer "
                               "components");
        const uint32_t width = et->width;
        const std::string ty = width == 64 ? "i64" : "i32";
        if (base.ty != ty)
            return fail(error, "bitfield base operand does not match the "
                               "result width");
        if (insert && insval.ty != ty)
            return fail(error, "bitfield insert operand does not match the "
                               "base width");

        auto shape_of = [&](const Emitted& v, bool require_match,
                            const char* what) -> bool {
            if (require_match) {
                if (is_vec) {
                    if (!v.is_vector() || v.count() != ncomp) {
                        fail(error, std::string("bitfield ") + what +
                                       " must match the result vector shape");
                        return false;
                    }
                } else if (v.is_vector()) {
                    fail(error, std::string("bitfield ") + what +
                                   " must be scalar");
                    return false;
                }
            } else if (v.is_vector() && (!is_vec || v.count() != ncomp)) {
                fail(error, std::string("bitfield ") + what +
                               " vector shape mismatch");
                return false;
            }
            return true;
        };
        if (!shape_of(base, true, "base")) return false;
        if (insert && !shape_of(insval, true, "insert")) return false;
        if (!shape_of(off, false, "offset")) return false;
        if (!shape_of(cnt, false, "count")) return false;

        auto scalar_op = [&](const Emitted& x, const Emitted& iv,
                             const Emitted& o_in, const Emitted& c_in,
                             Emitted* out) -> bool {
            auto to_base = [&](const Emitted& v, Emitted* res) -> bool {
                if (v.is_vector())
                    return fail(error, "bitfield offset/count must be scalar "
                                       "or match the result components");
                if (v.ty == ty) {
                    *res = v;
                    return true;
                }
                if (v.ty == "i32" && ty == "i64") {
                    res->ty = "i64";
                    res->text = tmp_expr("zext i32 " + v.text + " to i64");
                    return true;
                }
                if (v.ty == "i64" && ty == "i32") {
                    res->ty = "i32";
                    res->text = tmp_expr("trunc i64 " + v.text + " to i32");
                    return true;
                }
                return fail(error, "bitfield offset/count must be integer");
            };
            Emitted o, c;
            if (!to_base(o_in, &o) || !to_base(c_in, &c)) return false;
            const std::string one = tmp_expr("add " + ty + " 0, 1");
            const std::string cm = tmp_expr("and " + ty + " " + c.text +
                                            ", " + std::to_string(width - 1));
            const std::string one_sh = tmp_expr("shl " + ty + " " + one +
                                                ", " + cm);
            const std::string sh_m1 = tmp_expr("sub " + ty + " " + one_sh +
                                               ", 1");
            const std::string ge_w = tmp_expr(
                "icmp uge " + ty + " " + c.text + ", " +
                std::to_string(width));
            const std::string mask = tmp_expr(
                "select i1 " + ge_w + ", " + ty + " -1, " + ty + " " +
                sh_m1);
            const std::string is_zero = tmp_expr(
                "icmp eq " + ty + " " + c.text + ", 0");
            const std::string om = tmp_expr(
                "and " + ty + " " + o.text + ", " +
                std::to_string(width - 1));
            const std::string shifted = tmp_expr(
                "lshr " + ty + " " + x.text + ", " + om);
            const std::string masked = tmp_expr(
                "and " + ty + " " + shifted + ", " + mask);
            std::string res;
            if (ins.op == OpBitFieldUExtract) {
                res = tmp_expr("select i1 " + is_zero + ", " + ty + " 0, " +
                               ty + " " + masked);
            } else if (ins.op == OpBitFieldSExtract) {
                const std::string cm1_raw = tmp_expr(
                    "sub " + ty + " " + c.text + ", 1");
                const std::string cm1 = tmp_expr(
                    "and " + ty + " " + cm1_raw + ", " +
                    std::to_string(width - 1));
                const std::string bit = tmp_expr(
                    "lshr " + ty + " " + masked + ", " + cm1);
                const std::string sbit = tmp_expr(
                    "and " + ty + " " + bit + ", 1");
                const std::string sgn = tmp_expr(
                    "sub " + ty + " 0, " + sbit);
                const std::string nmask = tmp_expr(
                    "xor " + ty + " " + mask + ", -1");
                const std::string extbits = tmp_expr(
                    "and " + ty + " " + sgn + ", " + nmask);
                const std::string ext = tmp_expr(
                    "or " + ty + " " + masked + ", " + extbits);
                res = tmp_expr("select i1 " + is_zero + ", " + ty + " 0, " +
                               ty + " " + ext);
            } else {
                const std::string insm = tmp_expr(
                    "and " + ty + " " + iv.text + ", " + mask);
                const std::string shifted_ins = tmp_expr(
                    "shl " + ty + " " + insm + ", " + om);
                const std::string field = tmp_expr(
                    "shl " + ty + " " + mask + ", " + om);
                const std::string nfield = tmp_expr(
                    "xor " + ty + " " + field + ", -1");
                const std::string cleared = tmp_expr(
                    "and " + ty + " " + x.text + ", " + nfield);
                const std::string merged = tmp_expr(
                    "or " + ty + " " + cleared + ", " + shifted_ins);
                res = tmp_expr("select i1 " + is_zero + ", " + ty + " " +
                               x.text + ", " + ty + " " + merged);
            }
            out->ty = ty;
            out->text = res;
            out->uniform = x.uniform && o.uniform && c.uniform &&
                           (!insert || iv.uniform);
            return true;
        };

        auto pick = [&](const Emitted& v, uint32_t c, Emitted* dst) -> bool {
            if (!v.is_vector()) {
                *dst = v;
                return true;
            }
            if (c >= static_cast<uint32_t>(v.comps.size()))
                return fail(error, "bitfield component out of range");
            *dst = v.comp(c);
            return true;
        };
        if (!is_vec) {
            Emitted dummy;
            dummy.ty = ty;
            dummy.text = "0";
            Emitted out;
            if (!scalar_op(base, insert ? insval : dummy, off, cnt, &out))
                return false;
            values_[result_id] = out;
            return true;
        }
        Emitted out;
        out.ty = ty;
        out.uniform = base.uniform && off.uniform && cnt.uniform &&
                      (!insert || insval.uniform);
        for (uint32_t c = 0; c < ncomp; ++c) {
            Emitted bx, ix, ox, cx, ce;
            if (!pick(base, c, &bx) ||
                (insert && !pick(insval, c, &ix)) ||
                !pick(off, c, &ox) || !pick(cnt, c, &cx))
                return false;
            if (insert) {
                if (!scalar_op(bx, ix, ox, cx, &ce)) return false;
            } else {
                Emitted dummy;
                dummy.ty = ty;
                dummy.text = "0";
                if (!scalar_op(bx, dummy, ox, cx, &ce)) return false;
            }
            out.comps.push_back(ce);
            out.uniform = out.uniform && ce.uniform;
        }
        values_[result_id] = out;
        return true;
    }

    bool Frontend::bit_ops(const Insn& ins, std::string* error) {
        if (ins.args.size() != 3)
            return fail(error, "malformed bit operation");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "bit operation has an unknown type");
        Emitted a;
        if (!operand(ins.args[2], &a, error)) return false;
        const bool is_vec = rt->kind == Type::Vector;
        const uint32_t ncomp = is_vec ? rt->count : 1;
        const uint32_t etid = is_vec ? rt->elem : result_type;
        const Type* et = type_of(etid);
        if (!et || et->kind != Type::Int ||
            (et->width != 32 && et->width != 64))
            return fail(error, "bit operations support only 32/64-bit "
                               "integer components");
        const uint32_t rwidth = et->width;
        const std::string rty = rwidth == 64 ? "i64" : "i32";
        if (is_vec) {
            if (!a.is_vector() || a.count() != ncomp)
                return fail(error, "bit operation vector shape mismatch");
        } else if (a.is_vector()) {
            return fail(error, "bit operation operand must be scalar");
        }
        if (a.ty != "i32" && a.ty != "i64")
            return fail(error, "bit operations require 32/64-bit integer "
                               "operands");
        const bool awide = a.ty == "i64";

        auto scalar_op = [&](const Emitted& x, Emitted* out) -> bool {
            if (ins.op == OpBitReverse) {
                if (awide != (rwidth == 64))
                    return fail(error, "OpBitReverse operand and result widths "
                                       "must match");
                if (!awide) {
                    out->ty = "i32";
                    out->text = tmp_expr("call i32 @aurora.brev(i32 " +
                                         x.text + ")");
                } else {
                    const std::string lo = tmp_expr(
                        "trunc i64 " + x.text + " to i32");
                    const std::string hi_sh = tmp_expr(
                        "lshr i64 " + x.text + ", 32");
                    const std::string hi = tmp_expr(
                        "trunc i64 " + hi_sh + " to i32");
                    const std::string rlo = tmp_expr(
                        "call i32 @aurora.brev(i32 " + hi + ")");
                    const std::string rhi = tmp_expr(
                        "call i32 @aurora.brev(i32 " + lo + ")");
                    const std::string lo64 = tmp_expr(
                        "zext i32 " + rlo + " to i64");
                    const std::string hi64 = tmp_expr(
                        "zext i32 " + rhi + " to i64");
                    const std::string hi_shl = tmp_expr(
                        "shl i64 " + hi64 + ", 32");
                    out->ty = "i64";
                    out->text = tmp_expr("or i64 " + lo64 + ", " + hi_shl);
                }
                out->uniform = x.uniform;
                return true;
            }
            // OpBitCount: popcount across the 32-bit halves, then widen or
            // truncate to the declared result width.
            std::string count;
            if (!awide) {
                count = tmp_expr("call i32 @aurora.popc(i32 " + x.text +
                                 ")");
            } else {
                const std::string lo = tmp_expr(
                    "trunc i64 " + x.text + " to i32");
                const std::string hi_sh = tmp_expr(
                    "lshr i64 " + x.text + ", 32");
                const std::string hi = tmp_expr(
                    "trunc i64 " + hi_sh + " to i32");
                const std::string p0 = tmp_expr(
                    "call i32 @aurora.popc(i32 " + lo + ")");
                const std::string p1 = tmp_expr(
                    "call i32 @aurora.popc(i32 " + hi + ")");
                count = tmp_expr("add i32 " + p0 + ", " + p1);
            }
            out->ty = rty;
            out->uniform = x.uniform;
            if (rwidth == 64)
                out->text = tmp_expr("zext i32 " + count + " to i64");
            else
                out->text = count;
            return true;
        };

        if (!is_vec) {
            Emitted out;
            if (!scalar_op(a, &out)) return false;
            values_[result_id] = out;
            return true;
        }
        Emitted out;
        out.ty = rty;
        out.uniform = a.uniform;
        for (uint32_t c = 0; c < ncomp; ++c) {
            Emitted ce;
            if (!scalar_op(a.comp(c), &ce)) return false;
            out.comps.push_back(ce);
            out.uniform = out.uniform && ce.uniform;
        }
        values_[result_id] = out;
        return true;
    }

    bool Frontend::extended_arith(const Insn& ins, std::string* error) {
        if (ins.args.size() != 4)
            return fail(error, "malformed extended integer arithmetic op");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Struct || rt->members.size() != 2)
            return fail(error,
                        "extended integer arithmetic result must be a "
                        "two-member struct");
        auto shape = [&](uint32_t tid, uint32_t* width, uint32_t* count) -> bool {
            const Type* t = type_of(tid);
            if (!t) return false;
            if (t->kind == Type::Int) {
                *width = t->width;
                *count = 1;
                return true;
            }
            if (t->kind == Type::Vector) {
                const Type* e = type_of(t->elem);
                if (!e || e->kind != Type::Int) return false;
                *width = e->width;
                *count = t->count;
                return true;
            }
            return false;
        };
        uint32_t w0 = 0, c0 = 0, w1 = 0, c1 = 0;
        if (!shape(rt->members[0], &w0, &c0) ||
            !shape(rt->members[1], &w1, &c1) || w0 != w1 || c0 != c1 ||
            (w0 != 8 && w0 != 16 && w0 != 32 && w0 != 64))
            return fail(error,
                        "extended integer arithmetic requires matching "
                        "8/16/32/64-bit integer struct members");
        const uint32_t width = w0;
        const uint32_t ncomp = c0;
        const std::string ty = width == 64 ? "i64" : "i32";
        auto member_signed = [&](uint32_t member_type_id) -> bool {
            const Type* mt = type_of(member_type_id);
            if (mt && mt->kind == Type::Vector) mt = type_of(mt->elem);
            return mt && mt->kind == Type::Int && mt->is_signed;
        };
        const bool low_signed = member_signed(rt->members[0]);
        const bool high_signed = member_signed(rt->members[1]);
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        if (ncomp == 1) {
            if (a.is_vector() || b.is_vector() || a.ty != ty || b.ty != ty)
                return fail(error, "extended integer arithmetic operands must "
                                   "be scalar integers of the result width");
        } else {
            if (!a.is_vector() || !b.is_vector() || a.count() != ncomp ||
                b.count() != ncomp || a.ty != ty || b.ty != ty)
                return fail(error, "extended integer arithmetic vector "
                                   "operands must match the result shape");
        }

        auto narrow_member = [&](const std::string& raw, bool sign,
                                 Emitted* out) {
            out->ty = "i32";
            const std::string narrow = tmp_expr(
                "trunc i32 " + raw + " to i" + std::to_string(width));
            out->text = tmp_expr(
                std::string(sign ? "sext i" : "zext i") +
                std::to_string(width) + " " + narrow + " to i32");
        };

        auto scalar_op = [&](const Emitted& x, const Emitted& y,
                             Emitted* low_out, Emitted* high_out) -> bool {
            if (ins.op == OpIAddCarry || ins.op == OpISubBorrow) {
                const bool add = ins.op == OpIAddCarry;
                if (width < 32) {
                    const uint32_t mask = (1u << width) - 1u;
                    const std::string xr = tmp_expr(
                        "and i32 " + x.text + ", " + std::to_string(mask));
                    const std::string yr = tmp_expr(
                        "and i32 " + y.text + ", " + std::to_string(mask));
                    const std::string sum = tmp_expr(
                        std::string(add ? "add i32 " : "sub i32 ") + xr +
                        ", " + yr);
                    std::string raw_low;
                    std::string pred;
                    if (add) {
                        raw_low = tmp_expr(
                            "and i32 " + sum + ", " + std::to_string(mask));
                        pred = tmp_expr("icmp ugt i32 " + sum + ", " +
                                        std::to_string(mask));
                    } else {
                        raw_low = tmp_expr(
                            "and i32 " + sum + ", " + std::to_string(mask));
                        pred = tmp_expr("icmp ult i32 " + xr + ", " + yr);
                    }
                    const std::string flag = tmp_expr(
                        "select i1 " + pred + ", i32 1, i32 0");
                    narrow_member(raw_low, low_signed, low_out);
                    narrow_member(flag, high_signed, high_out);
                    low_out->uniform = x.uniform && y.uniform;
                    high_out->uniform = x.uniform && y.uniform;
                    return true;
                }
                const std::string first = tmp_expr(
                    std::string(add ? "add " : "sub ") + ty + " " +
                    x.text + ", " + y.text);
                const std::string pred = add
                    ? tmp_expr("icmp ult " + ty + " " + first + ", " +
                               x.text)
                    : tmp_expr("icmp ult " + ty + " " + x.text + ", " +
                               y.text);
                const std::string flag = tmp_expr(
                    "select i1 " + pred + ", " + ty + " 1, " + ty + " 0");
                low_out->ty = ty;
                low_out->text = first;
                low_out->uniform = x.uniform && y.uniform;
                high_out->ty = ty;
                high_out->text = flag;
                high_out->uniform = x.uniform && y.uniform;
                return true;
            }
            const bool is_signed = ins.op == OpSMulExtended;
            if (width < 32) {
                const uint32_t mask = (1u << width) - 1u;
                std::string ax, ay;
                if (is_signed) {
                    const std::string nx = tmp_expr(
                        "trunc i32 " + x.text + " to i" +
                        std::to_string(width));
                    const std::string ny = tmp_expr(
                        "trunc i32 " + y.text + " to i" +
                        std::to_string(width));
                    ax = tmp_expr("sext i" + std::to_string(width) + " " +
                                  nx + " to i32");
                    ay = tmp_expr("sext i" + std::to_string(width) + " " +
                                  ny + " to i32");
                } else {
                    ax = tmp_expr("and i32 " + x.text + ", " +
                                  std::to_string(mask));
                    ay = tmp_expr("and i32 " + y.text + ", " +
                                  std::to_string(mask));
                }
                const std::string prod = tmp_expr("mul i32 " + ax + ", " + ay);
                const std::string lo = tmp_expr(
                    "and i32 " + prod + ", " + std::to_string(mask));
                const std::string hi_sh =
                    tmp_expr("lshr i32 " + prod + ", " +
                             std::to_string(width));
                const std::string hi = tmp_expr(
                    "and i32 " + hi_sh + ", " + std::to_string(mask));
                narrow_member(lo, low_signed, low_out);
                narrow_member(hi, high_signed, high_out);
                low_out->uniform = x.uniform && y.uniform;
                high_out->uniform = x.uniform && y.uniform;
                return true;
            }
            if (width == 32) {
                std::string wa, wb;
                if (is_signed) {
                    wa = tmp_expr("sext i32 " + x.text + " to i64");
                    wb = tmp_expr("sext i32 " + y.text + " to i64");
                } else {
                    wa = tmp_expr("zext i32 " + x.text + " to i64");
                    wb = tmp_expr("zext i32 " + y.text + " to i64");
                }
                const std::string prod =
                    tmp_expr("mul i64 " + wa + ", " + wb);
                const std::string lo =
                    tmp_expr("trunc i64 " + prod + " to i32");
                const std::string hi_sh =
                    tmp_expr("lshr i64 " + prod + ", 32");
                const std::string hi =
                    tmp_expr("trunc i64 " + hi_sh + " to i32");
                low_out->ty = "i32";
                low_out->text = lo;
                low_out->uniform = x.uniform && y.uniform;
                high_out->ty = "i32";
                high_out->text = hi;
                high_out->uniform = x.uniform && y.uniform;
                return true;
            }
            // 64x64 -> 128 partial-product decomposition with the existing
            // 64-bit MUL64 low-product, shifts and adds.
            std::string corr;
            if (is_signed) {
                const std::string sa =
                    tmp_expr("icmp slt i64 " + x.text + ", 0");
                const std::string sb =
                    tmp_expr("icmp slt i64 " + y.text + ", 0");
                const std::string ta = tmp_expr(
                    "select i1 " + sa + ", i64 " + y.text + ", i64 0");
                const std::string tb = tmp_expr(
                    "select i1 " + sb + ", i64 " + x.text + ", i64 0");
                corr = tmp_expr("add i64 " + ta + ", " + tb);
            }
            const std::string alo32 =
                tmp_expr("trunc i64 " + x.text + " to i32");
            const std::string ahi_sh =
                tmp_expr("lshr i64 " + x.text + ", 32");
            const std::string ahi32 =
                tmp_expr("trunc i64 " + ahi_sh + " to i32");
            const std::string blo32 =
                tmp_expr("trunc i64 " + y.text + " to i32");
            const std::string bhi_sh =
                tmp_expr("lshr i64 " + y.text + ", 32");
            const std::string bhi32 =
                tmp_expr("trunc i64 " + bhi_sh + " to i32");
            const std::string alo =
                tmp_expr("zext i32 " + alo32 + " to i64");
            const std::string ahi =
                tmp_expr("zext i32 " + ahi32 + " to i64");
            const std::string blo =
                tmp_expr("zext i32 " + blo32 + " to i64");
            const std::string bhi =
                tmp_expr("zext i32 " + bhi32 + " to i64");
            const std::string p01 =
                tmp_expr("mul i64 " + alo + ", " + bhi);
            const std::string p10 =
                tmp_expr("mul i64 " + ahi + ", " + blo);
            const std::string p00 =
                tmp_expr("mul i64 " + alo + ", " + blo);
            const std::string p11 =
                tmp_expr("mul i64 " + ahi + ", " + bhi);
            const std::string mid = tmp_expr("add i64 " + p01 + ", " + p10);
            const std::string mid_carry_p =
                tmp_expr("icmp ult i64 " + mid + ", " + p01);
            const std::string mid_carry = tmp_expr(
                "select i1 " + mid_carry_p + ", i64 1, i64 0");
            const std::string mid_carry_sh =
                tmp_expr("shl i64 " + mid_carry + ", 32");
            const std::string mid_shl = tmp_expr("shl i64 " + mid + ", 32");
            const std::string lo = tmp_expr("add i64 " + p00 + ", " +
                                            mid_shl);
            const std::string lo_carry_p =
                tmp_expr("icmp ult i64 " + lo + ", " + p00);
            const std::string lo_carry = tmp_expr(
                "select i1 " + lo_carry_p + ", i64 1, i64 0");
            const std::string mid_hi = tmp_expr("lshr i64 " + mid + ", 32");
            const std::string hi_tmp = tmp_expr("add i64 " + p11 + ", " +
                                                mid_hi);
            const std::string hi_adj = tmp_expr("add i64 " + hi_tmp + ", " +
                                                mid_carry_sh);
            const std::string hi = tmp_expr("add i64 " + hi_adj + ", " +
                                            lo_carry);
            std::string hi_final = hi;
            if (is_signed)
                hi_final = tmp_expr("sub i64 " + hi + ", " + corr);
            low_out->ty = "i64";
            low_out->text = lo;
            low_out->uniform = x.uniform && y.uniform;
            high_out->ty = "i64";
            high_out->text = hi_final;
            high_out->uniform = x.uniform && y.uniform;
            return true;
        };

        if (ncomp == 1) {
            Emitted f0, f1;
            if (!scalar_op(a, b, &f0, &f1)) return false;
            Emitted tup;
            tup.tuple = true;
            tup.ty = ty;
            tup.uniform = a.uniform && b.uniform;
            tup.comps.push_back(f0);
            tup.comps.push_back(f1);
            values_[result_id] = tup;
            return true;
        }
        Emitted f0, f1;
        f0.ty = ty;
        f1.ty = ty;
        f0.uniform = f1.uniform = a.uniform && b.uniform;
        for (uint32_t c = 0; c < ncomp; ++c) {
            Emitted lo, hi;
            if (!scalar_op(a.comp(c), b.comp(c), &lo, &hi)) return false;
            f0.comps.push_back(lo);
            f1.comps.push_back(hi);
            f0.uniform = f0.uniform && lo.uniform;
            f1.uniform = f1.uniform && hi.uniform;
        }
        Emitted tup;
        tup.tuple = true;
        tup.ty = ty;
        tup.uniform = f0.uniform && f1.uniform;
        tup.comps.push_back(f0);
        tup.comps.push_back(f1);
        values_[result_id] = tup;
        return true;
    }

    // ----- arithmetic ------------------------------------------------------
    bool Frontend::binary(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed binary op");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "binary op has an unknown type");
        if (rt->kind == Type::Matrix) {
            const Type* col = type_of(rt->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "matrix arithmetic has a bad column type");
            if (!a.is_matrix() || !b.is_matrix() ||
                a.comps.size() != rt->count * col->count ||
                b.comps.size() != a.comps.size())
                return fail(error, "matrix arithmetic shape mismatch");
            Emitted out;
            out.matrix = true;
            out.rows = col->count;
            out.ty = promoted_ty(*type_of(col->elem));
            out.uniform = a.uniform && b.uniform;
            for (size_t c = 0; c < a.comps.size(); ++c) {
                Emitted ce;
                if (!binary_scalar(ins.op, col->elem, a.comps[c], b.comps[c],
                                   &ce, error))
                    return false;
                out.comps.push_back(ce);
                out.uniform = out.uniform && ce.uniform;
            }
            values_[result_id] = out;
            return true;
        }
        if (rt->kind == Type::Vector) {
            Emitted out;
            out.ty = promoted_ty(*type_of(rt->elem));
            out.uniform = a.uniform && b.uniform;
            for (uint32_t c = 0; c < rt->count; ++c) {
                Emitted ce;
                if (!binary_scalar(ins.op, rt->elem, a.comp(c), b.comp(c), &ce,
                                   error))
                    return false;
                out.comps.push_back(ce);
                out.uniform = out.uniform && ce.uniform;
            }
            values_[result_id] = out;
            return true;
        }
        Emitted out;
        if (!binary_scalar(ins.op, result_type, a, b, &out, error)) return false;
        values_[result_id] = out;
        return true;
    }

    // Resolve the d/dx or d/dy gradient text of a scalar value.  A direct
    // fragment-input load is turned into a derivative-area load (and marks the
    // location for the pipeline metadata); propagated expressions are used
    // as-is.  False means the value has no known gradient.
    bool Frontend::value_derivative(const Emitted& e, bool ddy, std::string* out,
                          std::string* error) {
        if (!e.gx.empty()) {
            *out = ddy ? e.gy : e.gx;
            return true;
        }
        if (e.deriv_loc >= 0) {
            Emitted d;
            if (!derivative_load(static_cast<uint32_t>(e.deriv_loc),
                                 e.deriv_comp, ddy, &d, error))
                return false;
            *out = d.text;
            return true;
        }
        return false;
    }

    bool Frontend::binary_scalar(uint16_t op, uint32_t type_id, const Emitted& a,
                       const Emitted& b, Emitted* out, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "binary result has an unknown type");
        if (!require_full_16bit_cap(type_id, "binary operation", error))
            return false;
        if (t->kind == Type::Bool)
            return fail(error, "logical operations on bool values are not "
                               "supported (compare and branch instead)");
        if (t->kind == Type::Float && t->width == 16) {
            const std::string fa = f16_to_f32_value(a.text);
            const std::string fb = f16_to_f32_value(b.text);
            const char* fop = nullptr;
            switch (op) {
                case OpFAdd: fop = "fadd"; break;
                case OpFSub: fop = "fsub"; break;
                case OpFMul: fop = "fmul"; break;
                case OpFDiv: fop = "fdiv"; break;
                default: break;
            }
            if (!fop)
                return fail(error, "unsupported half arithmetic opcode " +
                                       std::to_string(op));
            const std::string r =
                tmp_expr(std::string(fop) + " float " + fa + ", " + fb);
            Emitted e;
            e.ty = "i16";
            e.text = f32_to_f16_value(r);
            e.uniform = a.uniform && b.uniform;
            *out = e;
            return true;
        }
        const char* iop = nullptr;
        const bool is_float = t->kind == Type::Float;
        const bool is_i64 = !is_float && t->kind == Type::Int &&
                            t->width == 64;
        if (is_i64) {
            switch (op) {
                case OpIAdd: iop = "add"; break;
                case OpISub: iop = "sub"; break;
                case OpIMul: iop = "mul"; break;
                case OpUDiv: iop = "udiv"; break;
                case OpSDiv: iop = "sdiv"; break;
                case OpUMod: iop = "urem"; break;
                case OpSRem: iop = "srem"; break;
                case OpSMod: iop = "smod"; break;
                case OpShiftLeftLogical: iop = "shl"; break;
                case OpShiftRightLogical: iop = "lshr"; break;
                case OpShiftRightArithmetic: iop = "ashr"; break;
                case OpBitwiseAnd: iop = "and"; break;
                case OpBitwiseOr: iop = "or"; break;
                case OpBitwiseXor: iop = "xor"; break;
                default:
                    return fail(error,
                                "unsupported 64-bit integer arithmetic "
                                "opcode " + std::to_string(op) +
                                " (add/sub/mul/div/rem, bitwise and shifts "
                                "only)");
            }
        } else {
            switch (op) {
                case OpIAdd: iop = "add"; break;
                case OpISub: iop = "sub"; break;
                case OpIMul: iop = "mul"; break;
                case OpFAdd: iop = "fadd"; break;
                case OpFSub: iop = "fsub"; break;
                case OpFMul: iop = "fmul"; break;
                case OpFDiv: iop = "fdiv"; break;
                case OpShiftLeftLogical: iop = "shl"; break;
                case OpShiftRightLogical: iop = "lshr"; break;
                case OpShiftRightArithmetic: iop = "ashr"; break;
                case OpBitwiseAnd: iop = "and"; break;
                case OpBitwiseOr: iop = "or"; break;
                case OpBitwiseXor: iop = "xor"; break;
                case OpUDiv: case OpSDiv: case OpUMod: case OpSRem:
                case OpSMod: {
                    const bool signed_op =
                        op == OpSDiv || op == OpSRem || op == OpSMod;
                    const char* ext = signed_op ? "sext" : "zext";
                    const std::string a64 = tmp_expr(
                        std::string(ext) + " i32 " + a.text + " to i64");
                    const std::string b64 = tmp_expr(
                        std::string(ext) + " i32 " + b.text + " to i64");
                    const bool quotient = op == OpUDiv || op == OpSDiv;
                    const char* iop64 = quotient
                        ? (signed_op ? "sdiv" : "udiv")
                        : (signed_op ? "srem" : "urem");
                    const std::string r64 = tmp_expr(
                        std::string(iop64) + " i64 " + a64 + ", " + b64);
                    if (op == OpSMod) {
                        // AISA REM64 truncates toward zero (sign of dividend,
                        // like C OpSRem).  OpSMod has the sign of the divisor,
                        // so adjust a non-zero remainder when the operand
                        // signs differ (mirrors the 64-bit OpSMod path above).
                        const std::string sx = tmp_expr(
                            "xor i64 " + a64 + ", " + b64);
                        const std::string diff = tmp_expr(
                            "icmp slt i64 " + sx + ", 0");
                        const std::string nz = tmp_expr(
                            "icmp ne i64 " + r64 + ", 0");
                        const std::string addend = tmp_expr(
                            "select i1 " + diff + ", i64 " + b64 +
                            ", i64 0");
                        const std::string adj = tmp_expr(
                            "add i64 " + r64 + ", " + addend);
                        const std::string res = tmp_expr(
                            "select i1 " + nz + ", i64 " + adj +
                            ", i64 " + r64);
                        std::string text =
                            tmp_expr("trunc i64 " + res + " to i32");
                        if (t->kind == Type::Int && t->width < 32) {
                            const uint32_t width = t->width;
                            const std::string shift =
                                std::to_string(32 - width);
                            const std::string sh =
                                tmp_expr("shl i32 " + text + ", " + shift);
                            if (t->is_signed)
                                text = tmp_expr("ashr i32 " + sh + ", " +
                                                shift);
                            else
                                text = tmp_expr("lshr i32 " + sh + ", " +
                                                shift);
                        }
                        Emitted e;
                        e.ty = "i32";
                        e.uniform = a.uniform && b.uniform;
                        e.text = text;
                        *out = e;
                        return true;
                    }
                    const std::string r32 =
                        tmp_expr("trunc i64 " + r64 + " to i32");
                    Emitted e;
                    e.ty = "i32";
                    e.uniform = a.uniform && b.uniform;
                    e.text = r32;
                    *out = e;
                    return true;
                }
                case OpFRem:
                case OpFMod: {
                    if (t->width != 32)
                        return fail(error, "float remainder/modulo supports "
                                           "only 32-bit floats");
                    if (a.ty != "float" || b.ty != "float")
                        return fail(error, "float remainder/modulo requires "
                                           "32-bit float operands");
                    // No dedicated fmod instruction in AISA v1: lower
                    // x - y*trunc(x/y) (OpFRem) or x - y*floor(x/y)
                    // (OpFMod) through the existing FP divide/truncate/floor.
                    const std::string q =
                        tmp_expr("fdiv float " + a.text + ", " + b.text);
                    const std::string qi = tmp_expr(
                        std::string("call float @aurora.") +
                        (op == OpFRem ? "ftrunc" : "ffloor") + "(float " + q +
                        ")");
                    const std::string prod =
                        tmp_expr("fmul float " + b.text + ", " + qi);
                    out->ty = "float";
                    out->uniform = a.uniform && b.uniform;
                    out->text =
                        tmp_expr("fsub float " + a.text + ", " + prod);
                    return true;
                }
                default:
                    return fail(error, "unsupported arithmetic opcode " +
                                           std::to_string(op));
            }
        }
        if (is_float && t->width != 32)
            return fail(error, "only 32-bit float arithmetic is supported");
        const std::string ty = is_float ? "float" : (is_i64 ? "i64" : "i32");
        std::string atext = a.text;
        std::string btext = b.text;
        const bool shift = op == OpShiftLeftLogical ||
                           op == OpShiftRightLogical ||
                           op == OpShiftRightArithmetic;
        if (is_i64) {
            if (a.ty != "i64")
                return fail(error,
                            "64-bit integer opcode " + std::to_string(op) +
                            " has a non-64-bit base operand");
            if (b.ty == "i32") {
                if (!shift)
                    return fail(error,
                                "64-bit integer operands must both be 64-bit");
                btext = tmp_expr("zext i32 " + b.text + " to i64");
            } else if (b.ty != "i64") {
                return fail(error,
                            "64-bit integer opcode " + std::to_string(op) +
                            " has a non-integer shift/right operand");
            }
        } else if (shift) {
            // Shift counts may be wider than the shifted operand in SPIR-V;
            // the promoted i32 base only consumes the low 32 bits.
            if (b.ty == "i64")
                btext = tmp_expr("trunc i64 " + b.text + " to i32");
            else if (b.ty != "i32")
                return fail(error,
                            "shift count has unsupported type " + b.ty);
            if (t->kind == Type::Int && t->width < 32) {
                const uint32_t width = t->width;
                if (op == OpShiftRightLogical) {
                    atext = tmp_expr(
                        "and i32 " + a.text + ", " +
                        (width == 8 ? "255" : "65535"));
                } else if (op == OpShiftRightArithmetic) {
                    const uint32_t sh = 32 - width;
                    const std::string l = tmp_expr(
                        "shl i32 " + a.text + ", " + std::to_string(sh));
                    atext = tmp_expr(
                        "ashr i32 " + l + ", " + std::to_string(sh));
                }
            }
        }
        if (is_i64 && op == OpSMod) {
            // AISA REM64 truncates toward zero (sign of dividend, like C
            // OpSRem).  OpSMod has the sign of the divisor, so adjust a
            // non-zero remainder when the operand signs differ.
            const std::string r = tmp_expr("srem i64 " + atext + ", " + btext);
            const std::string sx = tmp_expr("xor i64 " + atext + ", " + btext);
            const std::string diff = tmp_expr("icmp slt i64 " + sx + ", 0");
            const std::string nz = tmp_expr("icmp ne i64 " + r + ", 0");
            const std::string addend =
                tmp_expr("select i1 " + diff + ", i64 " + btext + ", i64 0");
            const std::string adj = tmp_expr("add i64 " + r + ", " + addend);
            const std::string res =
                tmp_expr("select i1 " + nz + ", i64 " + adj + ", i64 " + r);
            Emitted e;
            e.ty = "i64";
            e.text = res;
            e.uniform = a.uniform && b.uniform;
            *out = e;
            return true;
        }
        if (is_float && t->width == 32 && op == OpFDiv &&
            b.float_constant && b.float_value != 0.0f &&
            b.float_value == b.float_value) {
            // The bounded AISA FPU has no FDIV unit.  Fold division by a
            // nonzero finite literal into multiplication by its pre-rounded
            // reciprocal; this keeps RTL shader paths free of unsupported
            // FDIV while staying within SPIR-V's FP division tolerance.
            uint32_t rb = 0;
            const float inv = 1.0f / b.float_value;
            std::memcpy(&rb, &inv, 4);
            Emitted e;
            e.ty = "float";
            const std::string rec = float_literal_bits(rb);
            e.text = tmp_expr("fmul float " + a.text + ", " + rec);
            e.uniform = a.uniform && b.uniform;
            e.deriv_uses_flat = a.deriv_uses_flat;
            std::string ax, ay;
            if (value_derivative(a, false, &ax, error) &&
                value_derivative(a, true, &ay, error)) {
                e.gx = tmp_expr("fmul float " + ax + ", " + rec);
                e.gy = tmp_expr("fmul float " + ay + ", " + rec);
            }
            *out = e;
            return true;
        }
        const std::string text = tmp_expr(
            std::string(iop) + " " + ty + " " + atext + ", " + btext);
        Emitted e;
        e.ty = ty;
        e.text = text;
        e.uniform = a.uniform && b.uniform;
        if (is_float && op == OpFDiv && b.uniform) {
            // Quotient rule with a uniform denominator: d(a/b) = da/b.
            std::string ax, ay;
            if (value_derivative(a, false, &ax, error) &&
                value_derivative(a, true, &ay, error)) {
                e.gx = tmp_expr("fdiv float " + ax + ", " + b.text);
                e.gy = tmp_expr("fdiv float " + ay + ", " + b.text);
            }
        }
        if (is_float && (op == OpFAdd || op == OpFSub || op == OpFMul)) {
            e.deriv_uses_flat = a.deriv_uses_flat || b.deriv_uses_flat;
            std::string ax, ay, bx, by;
            const bool da = value_derivative(a, false, &ax, error) &&
                            value_derivative(a, true, &ay, error);
            const bool db = value_derivative(b, false, &bx, error) &&
                            value_derivative(b, true, &by, error);
            // A uniform/constant operand has zero screen-space derivative;
            // fold it into the other operand's derivative so coordinate
            // expressions like v_uv + constant_offset keep their gradients.
            const bool da0 = da || a.uniform;
            const bool db0 = db || b.uniform;
            if (da0 && db0 && (da || db)) {
                if (op == OpFMul) {
                    std::string gx, gy;
                    if (da) {
                        const std::string gx0 =
                            tmp_expr("fmul float " + ax + ", " + b.text);
                        const std::string gy0 =
                            tmp_expr("fmul float " + ay + ", " + b.text);
                        gx = gx0;
                        gy = gy0;
                    }
                    if (db) {
                        const std::string gx1 =
                            tmp_expr("fmul float " + a.text + ", " + bx);
                        const std::string gy1 =
                            tmp_expr("fmul float " + a.text + ", " + by);
                        gx = gx.empty()
                                 ? gx1
                                 : tmp_expr("fadd float " + gx + ", " + gx1);
                        gy = gy.empty()
                                 ? gy1
                                 : tmp_expr("fadd float " + gy + ", " + gy1);
                    }
                    e.gx = gx;
                    e.gy = gy;
                } else {
                    const char* gop = op == OpFAdd ? "fadd" : "fsub";
                    const std::string zero = float_literal_bits(0u);
                    const std::string axv = da ? ax : zero;
                    const std::string ayv = da ? ay : zero;
                    const std::string bxv = db ? bx : zero;
                    const std::string byv = db ? by : zero;
                    if (!da && db) {
                        // d(const - b) = -db; d(const + b) = +db.
                        if (op == OpFSub) {
                            e.gx = tmp_expr("fsub float " + zero + ", " + bx);
                            e.gy = tmp_expr("fsub float " + zero + ", " + by);
                        } else {
                            e.gx = bx;
                            e.gy = by;
                        }
                    } else if (da && !db) {
                        e.gx = ax;
                        e.gy = ay;
                    } else {
                        e.gx = tmp_expr(std::string(gop) + " float " + axv +
                                        ", " + bxv);
                        e.gy = tmp_expr(std::string(gop) + " float " + ayv +
                                        ", " + byv);
                    }
                }
            }
            // Otherwise the gradient stays unknown; an implicit texture
            // sample that depends on this value fails loudly.
        }
        if (!is_float && t->kind == Type::Int && t->width < 32) {
            const uint32_t width = t->width;
            const std::string shift = std::to_string(32 - width);
            const std::string sh = tmp_expr("shl i32 " + text + ", " + shift);
            if (t->is_signed) {
                e.text = tmp_expr("ashr i32 " + sh + ", " + shift);
            } else {
                e.text = tmp_expr("lshr i32 " + sh + ", " +
                                  std::to_string(32 - width));
            }
        }
        *out = e;
        return true;
    }

    bool Frontend::comparison(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed comparison");
        const uint32_t result_id = ins.args[1];
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        const char* pred = nullptr;
        bool is_float = false;
        // Ordered/unordered IEEE predicates lowered through the ordered AISA
        // FSETP forms (plus boolean inversion) so NaN behaves per SPIR-V:
        // `ueq` = false only when strictly less or greater; `une` = !(oeq);
        // `one` = strictly less or greater; unordered <,<=,>,>= are negations
        // of the complementary ordered relation.
        bool invert = false;
        bool ordered_ne = false;
        bool unordered_eq = false;
        switch (ins.op) {
            case OpIEqual: pred = "eq"; break;
            case OpINotEqual: pred = "ne"; break;
            case OpUGreaterThan: pred = "ugt"; break;
            case OpSGreaterThan: pred = "sgt"; break;
            case OpUGreaterThanEqual: pred = "uge"; break;
            case OpSGreaterThanEqual: pred = "sge"; break;
            case OpULessThan: pred = "ult"; break;
            case OpSLessThan: pred = "slt"; break;
            case OpULessThanEqual: pred = "ule"; break;
            case OpSLessThanEqual: pred = "sle"; break;
            case OpFOrdEqual: pred = "oeq"; is_float = true; break;
            case OpFOrdNotEqual: is_float = true; ordered_ne = true; break;
            case OpFOrdLessThan: pred = "olt"; is_float = true; break;
            case OpFOrdGreaterThan: pred = "ogt"; is_float = true; break;
            case OpFOrdLessThanEqual: pred = "ole"; is_float = true; break;
            case OpFOrdGreaterThanEqual: pred = "oge"; is_float = true; break;
            case OpFUnordEqual: is_float = true; unordered_eq = true; break;
            case OpFUnordNotEqual:
                pred = "oeq"; is_float = true; invert = true; break;
            case OpFUnordLessThan:
                pred = "oge"; is_float = true; invert = true; break;
            case OpFUnordGreaterThan:
                pred = "ole"; is_float = true; invert = true; break;
            case OpFUnordLessThanEqual:
                pred = "ogt"; is_float = true; invert = true; break;
            case OpFUnordGreaterThanEqual:
                pred = "olt"; is_float = true; invert = true; break;
            default:
                return fail(error, "unsupported comparison opcode " +
                                       std::to_string(ins.op));
        }
        const Type* cmp_ty = type_of(value_type_id(ins.args[2]));
        const Type* cmp_elem =
            cmp_ty && cmp_ty->kind == Type::Vector ? type_of(cmp_ty->elem)
                                                   : cmp_ty;
        const bool narrow_int_cmp =
            !is_float && cmp_elem && cmp_elem->kind == Type::Int &&
            cmp_elem->width < 32;
        const bool signed_pred = pred && pred[0] == 's';
        auto scalar_compare = [&](const Emitted& ca, const Emitted& cb,
                                  Emitted* out) -> bool {
            if (is_float && (ca.ty == "i16" || cb.ty == "i16") &&
                !storage16_.float16_cap)
                return fail(error,
                            "comparison on 16-bit floats requires the Float16 "
                            "capability");
            if (ca.ty == "i64" || cb.ty == "i64") {
                if (ca.ty != "i64" || cb.ty != "i64" || is_float)
                    return fail(error,
                                "64-bit integer comparisons require both "
                                "operands to be 64-bit integers");
            }
            std::string at = ca.text, bt = cb.text;
            std::string aty = ca.ty;
            if (is_float && aty == "i16") {
                at = f16_to_f32_value(ca.text);
                bt = f16_to_f32_value(cb.text);
                aty = "float";
            }
            if (narrow_int_cmp && ca.ty == "i32" && cb.ty == "i32" &&
                (pred[0] == 's' || pred[0] == 'u')) {
                // The promoted i32 representation is normalized by the
                // declared type signedness, but an S/U comparison predicate
                // interprets the bit pattern by the opcode's signedness.
                // Re-extend the declared low bits accordingly (e.g. an
                // OpSGreaterThan on a uint16_t value).
                const uint32_t w = cmp_elem->width;
                const std::string mask = w == 8 ? "255" : "65535";
                auto normalize = [&](const std::string& v) {
                    const std::string raw = tmp_expr(
                        "trunc i32 " + tmp_expr("and i32 " + v + ", " +
                                                mask) +
                        " to i" + std::to_string(w));
                    return tmp_expr(
                        std::string(signed_pred ? "sext i" : "zext i") +
                        std::to_string(w) + " " + raw + " to i32");
                };
                at = normalize(ca.text);
                bt = normalize(cb.text);
            }
            std::string expr;
            if (ordered_ne) {
                const std::string lt = tmp_expr(
                    "fcmp olt " + aty + " " + at + ", " + bt);
                const std::string gt = tmp_expr(
                    "fcmp ogt " + aty + " " + at + ", " + bt);
                expr = tmp_expr("or i1 " + lt + ", " + gt);
            } else if (unordered_eq) {
                const std::string lt = tmp_expr(
                    "fcmp olt " + aty + " " + at + ", " + bt);
                const std::string gt = tmp_expr(
                    "fcmp ogt " + aty + " " + at + ", " + bt);
                const std::string any = tmp_expr("or i1 " + lt + ", " + gt);
                expr = tmp_expr("xor i1 " + any + ", true");
            } else {
                const std::string raw =
                    std::string(is_float ? "fcmp " : "icmp ") + pred + " " +
                    aty + " " + at + ", " + bt;
                const std::string r = tmp_expr(raw);
                expr = invert ? tmp_expr("xor i1 " + r + ", true") : r;
            }
            Emitted e;
            e.ty = "i1";
            e.uniform = ca.uniform && cb.uniform;
            e.text = expr;
            *out = e;
            return true;
        };
        if (a.is_vector() || b.is_vector()) {
            if (!a.is_vector() || !b.is_vector() || a.count() != b.count())
                return fail(error,
                            "vector comparison requires equal vector sizes");
            Emitted out;
            out.ty = "i1";
            out.uniform = a.uniform && b.uniform;
            for (uint32_t c = 0; c < a.count(); ++c) {
                Emitted ce;
                if (!scalar_compare(a.comp(c), b.comp(c), &ce))
                    return false;
                out.comps.push_back(ce);
                out.uniform = out.uniform && ce.uniform;
            }
            values_[result_id] = out;
            return true;
        }
        Emitted e;
        if (!scalar_compare(a, b, &e)) return false;
        values_[result_id] = e;
        return true;
    }

    bool Frontend::float_class_insn(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpIsNan/OpIsInf");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "OpIsNan/OpIsInf has an unknown type");
        Emitted v;
        if (!operand(ins.args[2], &v, error)) return false;
        if ((v.ty == "i16" || (v.is_vector() && v.comp(0).ty == "i16")) &&
            !storage16_.float16_cap)
            return fail(error, "16-bit float classification requires the "
                               "Float16 capability");
        auto scalar = [&](const Emitted& in, Emitted* out) -> bool {
            if (in.ty != "float" && in.ty != "i16")
                return fail(error, "OpIsNan/OpIsInf needs 32-bit float "
                                   "operands");
            std::string f = in.text;
            if (in.ty == "i16")
                f = f16_to_f32_value(in.text);
            // IEEE-754 binary32 classification from the exponent/mantissa
            // fields (avoids a magnitude mask that LLVM folds into FP fabs).
            const std::string bits =
                tmp_expr("bitcast float " + f + " to i32");
            const std::string exp = tmp_expr(
                "and i32 " +
                tmp_expr("lshr i32 " + bits + ", 23") + ", 255");
            const std::string mant =
                tmp_expr("and i32 " + bits + ", 8388607");
            out->ty = "i1";
            out->uniform = in.uniform;
            if (ins.op == OpIsNan) {
                const std::string ff =
                    tmp_expr("icmp eq i32 " + exp + ", 255");
                const std::string nz =
                    tmp_expr("icmp ne i32 " + mant + ", 0");
                out->text = tmp_expr("and i1 " + ff + ", " + nz);
            } else if (ins.op == OpIsInf) {
                const std::string ff =
                    tmp_expr("icmp eq i32 " + exp + ", 255");
                const std::string z =
                    tmp_expr("icmp eq i32 " + mant + ", 0");
                out->text = tmp_expr("and i1 " + ff + ", " + z);
            } else if (ins.op == OpIsFinite) {
                out->text = tmp_expr("icmp ne i32 " + exp + ", 255");
            } else if (ins.op == OpIsNormal) {
                const std::string nz =
                    tmp_expr("icmp ne i32 " + exp + ", 0");
                const std::string ni =
                    tmp_expr("icmp ne i32 " + exp + ", 255");
                out->text = tmp_expr("and i1 " + nz + ", " + ni);
            } else {
                out->text = tmp_expr("icmp slt i32 " + bits + ", 0");
            }
            return true;
        };
        if (rt->kind == Type::Vector) {
            if (!v.is_vector() || v.count() != rt->count)
                return fail(error, "OpIsNan/OpIsInf vector width mismatch");
            Emitted out;
            out.ty = "i1";
            out.uniform = v.uniform;
            for (uint32_t c = 0; c < rt->count; ++c) {
                Emitted ce;
                if (!scalar(v.comp(c), &ce)) return false;
                out.comps.push_back(ce);
                out.uniform = out.uniform && ce.uniform;
            }
            values_[result_id] = out;
            return true;
        }
        if (rt->kind != Type::Bool)
            return fail(error, "OpIsNan/OpIsInf result must be bool");
        Emitted out;
        if (!scalar(v, &out)) return false;
        values_[result_id] = out;
        return true;
    }

    bool Frontend::select(const Insn& ins, std::string* error) {
        if (ins.args.size() < 5) return fail(error, "malformed OpSelect");
        Emitted c, a, b;
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "select has an unknown type");
        if (!require_full_16bit_cap(result_type, "OpSelect", error))
            return false;
        if (!operand(ins.args[2], &c, error)) return false;
        Emitted out;
        if (rt->kind == Type::Pointer) {
            if (c.ty != "i1" || c.is_vector())
                return fail(error,
                            "pointer select condition must be a scalar bool");
            // Selecting between two StorageBuffer descriptor-array variables
            // keeps the descriptor-array identity until the descriptor index
            // in the following OpAccessChain selects a descriptor slot.
            if (rt->width == StorageStorageBuffer &&
                type_is_array_of_block_structure(rt->elem)) {
                auto ait = ptrs_.find(ins.args[3]);
                auto bit = ptrs_.find(ins.args[4]);
                if (ait != ptrs_.end() && bit != ptrs_.end() &&
                    ait->second.descriptor_array &&
                    bit->second.descriptor_array &&
                    !ait->second.descriptor_array_select &&
                    !bit->second.descriptor_array_select &&
                    ait->second.storage == StorageStorageBuffer &&
                    bit->second.storage == StorageStorageBuffer &&
                    ait->second.descriptor_count ==
                        bit->second.descriptor_count &&
                    ait->second.var_id != 0 && bit->second.var_id != 0) {
                    auto as = buffer_slots_.find(ait->second.var_id);
                    auto bs = buffer_slots_.find(bit->second.var_id);
                    if (as == buffer_slots_.end() ||
                        bs == buffer_slots_.end())
                        return fail(error,
                                    "descriptor-array pointer select has no "
                                    "descriptor slot");
                    if (!has_vp_sb_cap_)
                        return fail(error,
                                    "OpSelect pointer uses a StorageBuffer "
                                    "pointer value but OpCapability "
                                    "VariablePointersStorageBuffer or "
                                    "VariablePointers is not declared");
                    if (as->second != bs->second && !has_vp_cap_)
                        return fail(error,
                                    "OpSelect of descriptor-array pointers "
                                    "from different buffers requires "
                                    "OpCapability VariablePointers");
                    uses_vp_sb_ = true;
                    uses_logical_pointer_values_ = true;
                    if (as->second != bs->second) uses_vp_ = true;
                    Ptr np;
                    np.space = Ptr::Space::Storage;
                    np.storage = StorageStorageBuffer;
                    np.cur_type = rt->elem;
                    np.variable_pointer = true;
                    np.descriptor_array = true;
                    np.descriptor_array_select = true;
                    np.descriptor_count = ait->second.descriptor_count;
                    np.descriptor_select_cond = c.text;
                    np.descriptor_slot_a = as->second;
                    np.descriptor_slot_b = bs->second;
                    ptrs_[result_id] = np;
                    return true;
                }
            }
            if (!validate_pointer_value_type(result_type,
                                             "OpSelect pointer", error))
                return false;
            std::string a_addr, a_base, a_end, a_wg;
            std::string b_addr, b_base, b_end, b_wg;
            const uint32_t sc = rt->width;
            if (sc == StorageStorageBuffer) {
                auto oit = ptr_origin_.find(result_id);
                const uint32_t rorigin =
                    oit == ptr_origin_.end() ? 0u : oit->second;
                if (opts_.robust_buffer_access && rorigin != 0) {
                    std::string ai, bi;
                    if (!pointer_address_component(ins.args[3], result_type,
                                                   &ai, error) ||
                        !pointer_address_component(ins.args[4], result_type,
                                                   &bi, error))
                        return false;
                    const std::string addr = tmp_expr(
                        "select i1 " + c.text + ", i64 " + ai + ", i64 " + bi);
                    Ptr np;
                    np.space = Ptr::Space::Storage;
                    np.storage = StorageStorageBuffer;
                    np.cur_type = rt->elem;
                    np.pointer_value_ready = true;
                    np.variable_pointer = true;
                    np.origin_var = rorigin;
                    np.val_addr = addr;
                    ptrs_[result_id] = np;
                    return true;
                }
            }
            if (!pointer_value_components(ins.args[3], result_type, &a_addr,
                                          &a_base, &a_end, &a_wg, error) ||
                !pointer_value_components(ins.args[4], result_type, &b_addr,
                                          &b_base, &b_end, &b_wg, error))
                return false;
            if (sc == StorageStorageBuffer) {
                auto oit = ptr_origin_.find(result_id);
                const uint32_t rorigin =
                    oit == ptr_origin_.end() ? 0u : oit->second;
                const std::string addr = tmp_expr(
                    "select i1 " + c.text + ", i64 " + a_addr + ", i64 " +
                    b_addr);
                std::string base, end;
                if (opts_.robust_buffer_access) {
                    if (a_base == b_base) {
                        base = a_base;
                    } else {
                        base = tmp_expr("select i1 " + c.text + ", i64 " +
                                        a_base + ", i64 " + b_base);
                    }
                    if (a_end == b_end) {
                        end = a_end;
                    } else {
                        end = tmp_expr("select i1 " + c.text + ", i64 " +
                                       a_end + ", i64 " + b_end);
                    }
                }
                Ptr np;
                if (!pointer_from_components(result_type, addr, base, end, "",
                                             &np, error))
                    return false;
                np.origin_var = rorigin;
                ptrs_[result_id] = np;
                return true;
            }
            if (sc == StorageWorkgroup) {
                const std::string wg = tmp_expr(
                    "select i1 " + c.text + ", i32 " + a_wg + ", i32 " + b_wg);
                Ptr np;
                if (!pointer_from_components(result_type, "", "", "", wg, &np,
                                             error))
                    return false;
                ptrs_[result_id] = np;
                return true;
            }
            // PhysicalStorageBuffer: preserve the existing raw 64-bit select.
            const std::string text = tmp_expr(
                "select i1 " + c.text + ", i64 " + a_addr + ", i64 " + b_addr);
            Ptr np;
            if (!pointer_from_components(result_type, text, "", "", "", &np,
                                         error))
                return false;
            ptrs_[result_id] = np;
            Emitted iv;
            iv.ty = "i64";
            iv.text = text;
            values_[result_id] = iv;
            return true;
        }
        if (!operand(ins.args[3], &a, error) ||
            !operand(ins.args[4], &b, error))
            return false;
        if (rt->kind == Type::Matrix || rt->kind == Type::Array ||
            rt->kind == Type::Struct) {
            if (c.is_vector() || c.ty != "i1")
                return fail(error, "aggregate OpSelect condition must be a "
                                   "scalar bool");
            std::vector<uint32_t> leaves;
            if (!leaf_scalar_types(result_type, &leaves, error))
                return false;
            std::vector<Emitted> fa, fb;
            if (!flatten_emitted_scalars(a, &fa, error) ||
                !flatten_emitted_scalars(b, &fb, error))
                return false;
            if (fa.size() != leaves.size() || fb.size() != leaves.size())
                return fail(error, "aggregate OpSelect operand shape "
                                   "mismatch");
            std::vector<Emitted> selected;
            selected.reserve(leaves.size());
            for (size_t k = 0; k < leaves.size(); ++k) {
                const Type* lt = type_of(leaves[k]);
                const std::string want = lt ? promoted_ty(*lt) : "";
                if (want.empty() || fa[k].ty != want || fb[k].ty != want)
                    return fail(error, "aggregate OpSelect component type "
                                       "mismatch");
                Emitted ce;
                if (!select_scalar(c, fa[k], fb[k], &ce, error))
                    return false;
                selected.push_back(ce);
            }
            Emitted out;
            if (!build_aggregate_view(result_type, selected, 0,
                                      c.uniform && a.uniform && b.uniform,
                                      &out, error))
                return false;
            values_[result_id] = out;
            return true;
        }
        if (rt->kind == Type::Vector) {
            out.ty = promoted_ty(*type_of(rt->elem));
            for (uint32_t k = 0; k < rt->count; ++k) {
                Emitted ce;
                const Emitted& ck = c.is_vector() ? c.comp(k) : c;
                if (!select_scalar(ck, a.comp(k), b.comp(k), &ce, error))
                    return false;
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (!select_scalar(c, a, b, &out, error)) return false;
        values_[result_id] = out;
        return true;
    }

    bool Frontend::select_scalar(const Emitted& c, const Emitted& a, const Emitted& b,
                       Emitted* out, std::string* error) {
        if (c.ty != "i1") return fail(error, "select condition must be i1");
        if (a.ty == "i16" && b.ty == "i16") {
            // Raw i16 includes both int16 and binary16 values; OpSelect
            // returns one operand unchanged (no FP conversion, no NaN
            // canonicalisation).  Keeping it integer avoids the RTL-
            // unsupported F2F.F32/F2F.F16 path in compute subgroup shaders.
            out->ty = "i16";
            out->text = tmp_expr("select i1 " + c.text + ", i16 " + a.text +
                                 ", i16 " + b.text);
            return true;
        }
        Emitted e;
        e.ty = a.ty;
        e.text = tmp_expr("select i1 " + c.text + ", " + a.ty + " " + a.text +
                          ", " + b.ty + " " + b.text);
        *out = e;
        return true;
    }

    bool Frontend::bitcast_insn(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpBitcast");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        const Type* st = type_of(value_type_id(ins.args[2]));
        if (!rt)
            return fail(error, "OpBitcast has an unknown result type");
        Emitted a;
        if (!operand(ins.args[2], &a, error)) return false;
        if (!st) {
            if (rt->kind != Type::Vector && !a.is_vector()) {
                Emitted out;
                if (!convert_scalar(OpBitcast, result_type, st, a, false,
                                    &out, error))
                    return false;
                values_[result_id] = out;
                return true;
            }
            return fail(error, "OpBitcast has an unknown operand type");
        }
        if (rt->kind == Type::Bool || st->kind == Type::Bool ||
            rt->kind == Type::Pointer || st->kind == Type::Pointer)
            return fail(error, "OpBitcast requires integer/float scalar or "
                               "vector types");
        auto scalar_width = [](const Type* t) -> uint32_t {
            if (!t) return 0;
            if (t->kind == Type::Int || t->kind == Type::Float)
                return t->width;
            return 0;
        };
        auto is_supported_scalar = [](const Type* t) -> bool {
            if (!t) return false;
            if (t->kind == Type::Int)
                return t->width == 8 || t->width == 16 ||
                       t->width == 32 || t->width == 64;
            if (t->kind == Type::Float)
                return t->width == 16 || t->width == 32;
            return false;
        };
        const bool s_vec = st->kind == Type::Vector;
        const bool r_vec = rt->kind == Type::Vector;
        const Type* se = s_vec ? type_of(st->elem) : st;
        const Type* re = r_vec ? type_of(rt->elem) : rt;
        if (!is_supported_scalar(se) || !is_supported_scalar(re))
            return fail(error, "OpBitcast supports integer/float scalar and "
                               "vector of 8/16/32/64-bit integers or 16/32-bit "
                               "floats");
        const uint32_t sew = scalar_width(se);
        const uint32_t rew = scalar_width(re);
        if (!s_vec && !r_vec) {
            if (sew != rew)
                return fail(error, "OpBitcast scalar widths do not match");
            Emitted out;
            if (!convert_scalar(OpBitcast, result_type, se, a, false, &out,
                                error))
                return false;
            values_[result_id] = out;
            return true;
        }
        if (s_vec) {
            if (!a.is_vector() || a.count() != st->count)
                return fail(error, "OpBitcast vector operand width mismatch");
        } else if (a.is_vector()) {
            return fail(error, "OpBitcast scalar operand has vector shape");
        }
        const uint64_t s_total = static_cast<uint64_t>(st->count) * sew;
        const uint64_t r_total = static_cast<uint64_t>(rt->count) * rew;
        const uint64_t s_total_eff = s_vec ? s_total : sew;
        const uint64_t r_total_eff = r_vec ? r_total : rew;
        if (s_total_eff != r_total_eff)
            return fail(error, "OpBitcast operand and result bit widths do "
                               "not match");
        const uint64_t total = s_total_eff;
        if (total == 0 || total > 128 ||
            (s_vec && r_vec &&
             s_total > 64 && !(st->count == rt->count && sew == rew)))
            return fail(error, "OpBitcast vector repacking above 64 bits "
                               "requires matching component widths");
        const std::string wide_ty = total > 32 ? "i64" : "i32";

        // Raw integer bits of one source scalar component, zero-extended to
        // the packed width when total > component width.
        auto source_raw = [&](const Type* ct, const Emitted& e,
                              std::string* text) -> bool {
            const uint32_t w = scalar_width(ct);
            if (ct->kind == Type::Int) {
                if (w == 64) {
                    if (e.ty != "i64")
                        return fail(error, "OpBitcast 64-bit integer operand "
                                           "has a bad IR type");
                    *text = e.text;
                    return true;
                }
                if (e.ty != "i32" && e.ty != "i16" && e.ty != "i8")
                    return fail(error, "OpBitcast integer component has a bad "
                                       "IR type");
                std::string raw = e.text;
                if (e.ty == "i16")
                    raw = tmp_expr("zext i16 " + raw + " to i32");
                else if (e.ty == "i8")
                    raw = tmp_expr("zext i8 " + raw + " to i32");
                if (w < 32) {
                    const uint32_t mask = (1u << w) - 1u;
                    raw = tmp_expr("and i32 " + raw + ", " +
                                   std::to_string(mask));
                }
                if (total > 32)
                    raw = tmp_expr("zext i32 " + raw + " to i64");
                *text = raw;
                return true;
            }
            if (ct->kind == Type::Float && ct->width == 16) {
                if (e.ty != "i16")
                    return fail(error, "OpBitcast float16 component is not "
                                       "raw i16");
                std::string raw = tmp_expr("zext i16 " + e.text + " to i32");
                if (total > 32)
                    raw = tmp_expr("zext i32 " + raw + " to i64");
                *text = raw;
                return true;
            }
            if (ct->kind == Type::Float && ct->width == 32) {
                if (e.ty != "float")
                    return fail(error, "OpBitcast float32 component has a "
                                       "bad IR type");
                std::string raw = tmp_expr("bitcast float " + e.text +
                                           " to i32");
                if (total > 32)
                    raw = tmp_expr("zext i32 " + raw + " to i64");
                *text = raw;
                return true;
            }
            return fail(error, "OpBitcast operand component type is not "
                               "supported");
        };

        // Construct a result scalar component from raw bits already shifted
        // and masked to its width (an i32 for <=32-bit, i64 for 64-bit).
        auto build_component = [&](const Type* ct, const std::string& raw) {
            Emitted ce;
            const uint32_t w = scalar_width(ct);
            if (ct->kind == Type::Int) {
                if (w == 64) {
                    ce.ty = "i64";
                    ce.text = raw;
                } else if (w == 32) {
                    std::string in = raw;
                    if (total > 32)
                        in = tmp_expr("trunc i64 " + in + " to i32");
                    ce.ty = "i32";
                    ce.text = in;
                } else {
                    std::string in = raw;
                    if (total > 32)
                        in = tmp_expr("trunc i64 " + in + " to i32");
                    if (w < 32) {
                        const uint32_t mask = (1u << w) - 1u;
                        in = tmp_expr("and i32 " + in + ", " +
                                      std::to_string(mask));
                    }
                    const std::string narrow = tmp_expr(
                        "trunc i32 " + in + " to i" + std::to_string(w));
                    ce.ty = "i32";
                    ce.text = tmp_expr(
                        std::string(ct->is_signed ? "sext i" : "zext i") +
                        std::to_string(w) + " " + narrow + " to i32");
                }
            } else if (ct->kind == Type::Float && ct->width == 16) {
                std::string in = raw;
                if (total > 32)
                    in = tmp_expr("trunc i64 " + in + " to i32");
                in = tmp_expr("and i32 " + in + ", 65535");
                ce.ty = "i16";
                ce.text = tmp_expr("trunc i32 " + in + " to i16");
            } else if (ct->kind == Type::Float && ct->width == 32) {
                std::string in = raw;
                if (total > 32)
                    in = tmp_expr("trunc i64 " + in + " to i32");
                ce.ty = "float";
                ce.text = tmp_expr("bitcast i32 " + in + " to float");
            }
            return ce;
        };

        auto pack_vector = [&](const Type* ct, const Emitted& vec,
                               std::string* acc) -> bool {
            std::string result;
            for (uint32_t c = 0; c < ct->count; ++c) {
                std::string raw;
                if (!source_raw(type_of(ct->elem), vec.comp(c), &raw))
                    return false;
                const uint32_t w = scalar_width(type_of(ct->elem));
                const uint64_t shift = static_cast<uint64_t>(c) * w;
                if (shift != 0) {
                    if (shift >= 64)
                        return fail(error, "OpBitcast pack shift out of "
                                           "range");
                    raw = tmp_expr("shl " + wide_ty + " " + raw + ", " +
                                   std::to_string(shift));
                }
                if (c == 0) result = raw;
                else result = tmp_expr("or " + wide_ty + " " + result +
                                       ", " + raw);
            }
            if (result.empty())
                return fail(error, "OpBitcast vector has no components");
            *acc = result;
            return true;
        };

        auto unpack_vector = [&](const Type* ct, const std::string& acc,
                                 bool uniform, Emitted* out) -> bool {
            out->ty = promoted_ty(*type_of(ct->elem));
            out->uniform = uniform;
            for (uint32_t c = 0; c < ct->count; ++c) {
                const uint32_t w = scalar_width(type_of(ct->elem));
                std::string raw = acc;
                const uint64_t shift = static_cast<uint64_t>(c) * w;
                if (shift != 0) {
                    if (shift >= 64)
                        return fail(error, "OpBitcast unpack shift out of "
                                           "range");
                    raw = tmp_expr("lshr " + wide_ty + " " + raw + ", " +
                                   std::to_string(shift));
                }
                if (w <= 32) {
                    if (total > 32)
                        raw = tmp_expr("trunc i64 " + raw + " to i32");
                    if (w < 32) {
                        const uint32_t mask =
                            w == 32 ? 0xffffffffu : ((1u << w) - 1u);
                        raw = tmp_expr("and i32 " + raw + ", " +
                                       std::to_string(mask));
                    }
                } else if (total > 32 && raw.find("lshr") != std::string::npos) {
                    // raw already i64.
                }
                Emitted ce = build_component(type_of(ct->elem), raw);
                out->comps.push_back(ce);
                out->uniform = out->uniform && ce.uniform;
            }
            return true;
        };

        // scalar -> vector
        if (!s_vec && r_vec) {
            std::string acc;
            if (!source_raw(st, a, &acc)) return false;
            Emitted out;
            if (!unpack_vector(rt, acc, a.uniform, &out)) return false;
            values_[result_id] = out;
            return true;
        }
        // vector -> scalar
        if (s_vec && !r_vec) {
            std::string acc;
            if (!pack_vector(st, a, &acc)) return false;
            if (rt->kind == Type::Int && rt->width == 64) {
                Emitted out;
                out.ty = "i64";
                out.uniform = a.uniform;
                out.text = acc;
                values_[result_id] = out;
                return true;
            }
            if (rt->kind == Type::Int && rt->width <= 32) {
                if (rt->width < 32) {
                    const uint32_t mask = (1u << rt->width) - 1u;
                    acc = tmp_expr("and i32 " + acc + ", " +
                                   std::to_string(mask));
                }
                Emitted out;
                out.ty = "i32";
                out.uniform = a.uniform;
                if (rt->width == 32) {
                    out.text = acc;
                } else {
                    const std::string narrow = tmp_expr(
                        "trunc i32 " + acc + " to i" +
                        std::to_string(rt->width));
                    out.text = tmp_expr(
                        std::string(rt->is_signed ? "sext i" : "zext i") +
                        std::to_string(rt->width) + " " + narrow + " to i32");
                }
                values_[result_id] = out;
                return true;
            }
            Emitted comp = build_component(rt, acc);
            comp.uniform = a.uniform;
            values_[result_id] = comp;
            return true;
        }
        // vector -> vector
        if (st->count == rt->count && sew == rew) {
            Emitted out;
            out.ty = promoted_ty(*re);
            out.uniform = a.uniform;
            for (uint32_t c = 0; c < st->count; ++c) {
                std::string raw;
                if (!source_raw(se, a.comp(c), &raw)) return false;
                if (sew < 32) {
                    if (total > 32)
                        raw = tmp_expr("trunc i64 " + raw + " to i32");
                    const uint32_t mask = (1u << sew) - 1u;
                    raw = tmp_expr("and i32 " + raw + ", " +
                                   std::to_string(mask));
                }
                Emitted ce = build_component(re, raw);
                ce.uniform = a.comp(c).uniform;
                out.comps.push_back(ce);
                out.uniform = out.uniform && ce.uniform;
            }
            values_[result_id] = out;
            return true;
        }
        // Different vector shapes with the same total <= 64 bits.
        if (total > 64)
            return fail(error, "OpBitcast vector repacking above 64 bits "
                               "requires matching component widths");
        std::string acc;
        if (!pack_vector(st, a, &acc)) return false;
        Emitted out;
        if (!unpack_vector(rt, acc, a.uniform, &out)) return false;
        values_[result_id] = out;
        return true;
    }

    bool Frontend::convert(const Insn& ins, std::string* error) {
        if (ins.op == OpBitcast) return bitcast_insn(ins, error);
        if (ins.args.size() < 3) return fail(error, "malformed conversion");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted a;
        if (!operand(ins.args[2], &a, error)) return false;
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "conversion result has an unknown type");
        const uint32_t source_type_id = value_type_id(ins.args[2]);
        const Type* src_t = source_type_id ? type_of(source_type_id) : nullptr;
        if (!src_t)
            return fail(error, "conversion source operand %" +
                                   std::to_string(ins.args[2]) +
                                   " has an unknown type");
        const uint32_t scalar_source_type_id =
            (src_t->kind == Type::Vector && rt->kind == Type::Vector)
                ? src_t->elem
                : source_type_id;
        bool round_to_zero = false;
        auto rdit = decorations_.find(result_id);
        if (rdit != decorations_.end() && rdit->second.has_fp_rounding)
            round_to_zero = rdit->second.fp_rounding != 0;
        if (rt->kind == Type::Vector) {
            const Type* src_elem = nullptr;
            if (src_t->kind == Type::Vector)
                src_elem = type_of(src_t->elem);
            else if (src_t->kind == Type::Int || src_t->kind == Type::Float)
                src_elem = src_t;
            if (!src_elem || !a.is_vector())
                return fail(error,
                            "vector conversion source type does not match "
                            "operand shape");
            Emitted out;
            out.ty = promoted_ty(*type_of(rt->elem));
            if (!a.is_vector() || a.count() != rt->count)
                return fail(error, "conversion vector operand width "
                                   "mismatch");
            for (uint32_t k = 0; k < rt->count; ++k) {
                Emitted ce;
                if (!convert_scalar(ins.op, rt->elem, src_elem, a.comp(k),
                                    round_to_zero, &ce, error,
                                    scalar_source_type_id))
                    return false;
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (rt->kind == Type::Coop)
            return fail(error, "cannot convert to a cooperative matrix type");
        if (src_t->kind == Type::Vector)
            return fail(error,
                        "vector conversion source for a scalar result");
        Emitted out;
        if (!convert_scalar(ins.op, result_type, src_t, a, round_to_zero,
                            &out, error, source_type_id))
            return false;
        values_[result_id] = out;
        return true;
    }

    // Exact 64-bit integer <-> binary32 conversions emitted as integer
    // bit-manipulation sequences.  This keeps the operation portable across
    // the RefBackend and the RTL SimBackend without relying on the unimplemented
    // F2I64/I2F64 FP words; integer->float rounds to nearest even and
    // float->integer truncates toward zero with the same saturating bounds as
    // the 32-bit conversions (NaN -> 0).
    bool Frontend::emit_i64_to_f32(const Emitted& a, bool is_signed, Emitted* out,
                         std::string* error) {
        if (a.ty != "i64")
            return fail(error, "64-bit integer to float conversion needs an "
                               "i64 operand");
        std::string mag = a.text;
        std::string sign_pred;
        if (is_signed) {
            sign_pred =
                tmp_expr("icmp slt i64 " + a.text + ", 0");
            const std::string neg = tmp_expr("sub i64 0, " + a.text);
            mag = tmp_expr("select i1 " + sign_pred + ", i64 " + neg +
                           ", i64 " + a.text);
        }
        const std::string lo = tmp_expr("trunc i64 " + mag + " to i32");
        const std::string hi_sh = tmp_expr("lshr i64 " + mag + ", 32");
        const std::string hi = tmp_expr("trunc i64 " + hi_sh + " to i32");
        const std::string clz_lo =
            tmp_expr("call i32 @aurora.clz(i32 " + lo + ")");
        const std::string clz_hi =
            tmp_expr("call i32 @aurora.clz(i32 " + hi + ")");
        const std::string hi_zero = tmp_expr("icmp eq i32 " + hi + ", 0");
        const std::string p_hi = tmp_expr("sub i32 63, " + clz_hi);
        const std::string p_lo = tmp_expr("sub i32 31, " + clz_lo);
        const std::string p = tmp_expr("select i1 " + hi_zero + ", i32 " +
                                       p_lo + ", i32 " + p_hi);
        const std::string is_small =
            tmp_expr("icmp sle i32 " + p + ", 23");

        const std::string one64 = tmp_expr("add i64 0, 1");
        const std::string sh_i = tmp_expr("sub i32 " + p + ", 23");
        const std::string sh_m = tmp_expr("and i32 " + sh_i + ", 63");
        const std::string sh64 = tmp_expr("zext i32 " + sh_m + " to i64");
        const std::string keep = tmp_expr("lshr i64 " + mag + ", " + sh64);
        const std::string one_sh = tmp_expr("shl i64 " + one64 + ", " + sh64);
        const std::string rem_mask = tmp_expr("sub i64 " + one_sh + ", 1");
        const std::string rem = tmp_expr("and i64 " + mag + ", " + rem_mask);
        const std::string sh_m1_i = tmp_expr("sub i64 " + sh64 + ", 1");
        const std::string sh_m1 = tmp_expr("and i64 " + sh_m1_i + ", 63");
        const std::string half = tmp_expr("shl i64 " + one64 + ", " + sh_m1);
        const std::string rm_gt = tmp_expr("icmp ugt i64 " + rem + ", " +
                                           half);
        const std::string rm_eq = tmp_expr("icmp eq i64 " + rem + ", " +
                                           half);
        const std::string odd = tmp_expr("and i64 " + keep + ", 1");
        const std::string tie = tmp_expr("select i1 " + rm_eq + ", i64 " +
                                         odd + ", i64 0");
        const std::string inc = tmp_expr("select i1 " + rm_gt +
                                         ", i64 1, i64 " + tie);
        const std::string keep_r = tmp_expr("add i64 " + keep + ", " + inc);
        const std::string carry =
            tmp_expr("icmp uge i64 " + keep_r + ", 16777216");
        const std::string keep_f = tmp_expr("select i1 " + carry +
                                            ", i64 8388608, i64 " + keep_r);
        const std::string p_plus = tmp_expr("add i32 " + p + ", 1");
        const std::string p_adj = tmp_expr("select i1 " + carry + ", i32 " +
                                           p_plus + ", i32 " + p);
        const std::string exp_h_i = tmp_expr("add i32 " + p_adj + ", 127");
        const std::string exp_h = tmp_expr("shl i32 " + exp_h_i + ", 23");
        const std::string mant_h64 =
            tmp_expr("and i64 " + keep_f + ", 8388607");
        const std::string mant_h =
            tmp_expr("trunc i64 " + mant_h64 + " to i32");
        const std::string bits_h =
            tmp_expr("or i32 " + exp_h + ", " + mant_h);

        const std::string left_i = tmp_expr("sub i32 23, " + p);
        const std::string left_m = tmp_expr("and i32 " + left_i + ", 63");
        const std::string left64 = tmp_expr("zext i32 " + left_m + " to i64");
        const std::string mag_l = tmp_expr("shl i64 " + mag + ", " + left64);
        const std::string mant_l64 =
            tmp_expr("and i64 " + mag_l + ", 8388607");
        const std::string mant_l =
            tmp_expr("trunc i64 " + mant_l64 + " to i32");
        const std::string exp_l_i = tmp_expr("add i32 " + p + ", 127");
        const std::string exp_l = tmp_expr("shl i32 " + exp_l_i + ", 23");
        const std::string bits_l =
            tmp_expr("or i32 " + exp_l + ", " + mant_l);
        std::string bits = tmp_expr("select i1 " + is_small + ", i32 " +
                                    bits_l + ", i32 " + bits_h);
        if (is_signed) {
            const std::string sgn = tmp_expr("select i1 " + sign_pred +
                                             ", i32 -2147483648, i32 0");
            bits = tmp_expr("or i32 " + bits + ", " + sgn);
        }
        const std::string mag_zero =
            tmp_expr("icmp eq i64 " + mag + ", 0");
        const std::string bits_z = tmp_expr("select i1 " + mag_zero +
                                            ", i32 0, i32 " + bits);
        out->ty = "float";
        out->uniform = a.uniform;
        out->text = tmp_expr("bitcast i32 " + bits_z + " to float");
        return true;
    }

    bool Frontend::emit_f32_to_i64(const Emitted& a, bool is_signed, Emitted* out,
                         std::string* error) {
        if (a.ty != "float")
            return fail(error, "float to 64-bit integer conversion needs a "
                               "32-bit float operand");
        const std::string bits =
            tmp_expr("bitcast float " + a.text + " to i32");
        const std::string sign = tmp_expr("lshr i32 " + bits + ", 31");
        const std::string sign_neg =
            tmp_expr("icmp ne i32 " + sign + ", 0");
        const std::string absb =
            tmp_expr("and i32 " + bits + ", 2147483647");
        const std::string exp = tmp_expr("lshr i32 " + absb + ", 23");
        const std::string frac = tmp_expr("and i32 " + absb + ", 8388607");
        const std::string is_ff = tmp_expr("icmp eq i32 " + exp + ", 255");
        const std::string frac_nz = tmp_expr("icmp ne i32 " + frac + ", 0");
        const std::string e_raw = tmp_expr("sub i32 " + exp + ", 127");
        const std::string e_neg = tmp_expr("icmp slt i32 " + e_raw + ", 0");
        const std::string e_pos =
            tmp_expr("select i1 " + e_neg + ", i32 0, i32 " + e_raw);
        const std::string mant = tmp_expr("or i32 " + frac + ", 8388608");
        const std::string mant64 = tmp_expr("zext i32 " + mant + " to i64");
        const std::string e_ge23 =
            tmp_expr("icmp sge i32 " + e_pos + ", 23");
        const std::string lsh_i = tmp_expr("sub i32 " + e_pos + ", 23");
        const std::string lsh_m = tmp_expr("and i32 " + lsh_i + ", 63");
        const std::string lsh = tmp_expr("zext i32 " + lsh_m + " to i64");
        const std::string rsh_i = tmp_expr("sub i32 23, " + e_pos);
        const std::string rsh_m = tmp_expr("and i32 " + rsh_i + ", 63");
        const std::string rsh = tmp_expr("zext i32 " + rsh_m + " to i64");
        const std::string mag_l =
            tmp_expr("shl i64 " + mant64 + ", " + lsh);
        const std::string mag_r =
            tmp_expr("lshr i64 " + mant64 + ", " + rsh);
        const std::string mag = tmp_expr("select i1 " + e_ge23 + ", i64 " +
                                         mag_l + ", i64 " + mag_r);

        std::string finite;
        std::string inf_val;
        if (is_signed) {
            const std::string neg_mag = tmp_expr("sub i64 0, " + mag);
            const std::string norm =
                tmp_expr("select i1 " + sign_neg + ", i64 " + neg_mag +
                         ", i64 " + mag);
            const std::string zero =
                tmp_expr("select i1 " + e_neg + ", i64 0, i64 " + norm);
            const std::string e_big =
                tmp_expr("icmp sge i32 " + e_pos + ", 63");
            const std::string sat = tmp_expr(
                "select i1 " + sign_neg +
                ", i64 -9223372036854775808, i64 9223372036854775807");
            finite = tmp_expr("select i1 " + e_big + ", i64 " + sat +
                              ", i64 " + zero);
            inf_val = sat;
        } else {
            const std::string sat =
                tmp_expr("select i1 " + sign_neg + ", i64 0, i64 -1");
            const std::string small =
                tmp_expr("select i1 " + e_neg + ", i64 0, i64 " + mag);
            const std::string finite_neg =
                tmp_expr("select i1 " + sign_neg + ", i64 0, i64 " + small);
            const std::string e_big =
                tmp_expr("icmp sge i32 " + e_pos + ", 64");
            finite = tmp_expr("select i1 " + e_big + ", i64 " + sat +
                              ", i64 " + finite_neg);
            inf_val = sat;
        }
        const std::string ff_val =
            tmp_expr("select i1 " + frac_nz + ", i64 0, i64 " + inf_val);
        out->ty = "i64";
        out->uniform = a.uniform;
        out->text = tmp_expr("select i1 " + is_ff + ", i64 " + ff_val +
                             ", i64 " + finite);
        return true;
    }

    bool Frontend::convert_scalar(uint16_t op, uint32_t type_id,
                        const Type* src_t, const Emitted& a,
                        bool round_to_zero, Emitted* out,
                        std::string* error, uint32_t source_type_id) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "conversion result has an unknown type");
        if (a.ty == "double" || (t->kind == Type::Float && t->width == 64))
            return fail(error, "64-bit floating point (Float64) is not "
                               "supported by the Aurora shader subset");
        if (op == OpSNegate || op == OpFNegate) {
            if (!require_full_16bit_cap(type_id, "unary negation", error))
                return false;
        }
        out->uniform = a.uniform;
        switch (op) {
            case OpBitcast: {
                if ((t->kind == Type::Float && t->width == 64) ||
                    a.ty == "double")
                    return fail(error, "64-bit floating point (Float64) is "
                                       "not supported by the Aurora shader "
                                       "subset");
                // 16-bit bitcasts: integer SSA values are promoted to i32
                // (signedness normalized), float16 is carried as raw i16.
                if (t->kind == Type::Float && t->width == 16) {
                    if (a.ty == "i16") {
                        out->ty = "i16";
                        out->text = tmp_expr("add i16 " + a.text + ", 0");
                        return true;
                    }
                    if (a.ty == "i32") {
                        out->ty = "i16";
                        out->text = tmp_expr("trunc i32 " + a.text +
                                             " to i16");
                        return true;
                    }
                    return fail(error,
                                "OpBitcast to a 16-bit float requires a "
                                "16-bit integer or 16-bit float operand");
                }
                if (t->kind == Type::Int && t->width == 16) {
                    if (a.ty != "i16" && a.ty != "i32")
                        return fail(error,
                                    "OpBitcast to a 16-bit integer requires a "
                                    "16-bit integer or 16-bit float operand");
                    const std::string raw =
                        a.ty == "i16"
                            ? a.text
                            : tmp_expr("trunc i32 " + a.text + " to i16");
                    out->ty = "i32";
                    out->text = tmp_expr(
                        std::string(t->is_signed ? "sext i16 " : "zext i16 ") +
                        raw + " to i32");
                    return true;
                }
                if (t->kind == Type::Float && t->width == 32 &&
                    a.ty == "i32") {
                    out->ty = "float";
                    out->text =
                        tmp_expr("bitcast i32 " + a.text + " to float");
                    return true;
                }
                if (t->kind == Type::Int && t->width == 32 &&
                    a.ty == "float") {
                    out->ty = "i32";
                    out->text =
                        tmp_expr("bitcast float " + a.text + " to i32");
                    return true;
                }
                if ((t->kind == Type::Int && t->width == 64 &&
                     a.ty != "i64") ||
                    (t->kind == Type::Float && t->width == 32 &&
                     a.ty != "float" && a.ty != "i32"))
                    return fail(error, "OpBitcast operand and result widths "
                                       "do not match");
                out->ty = a.ty;
                out->text = tmp_expr("add " + a.ty + " " + a.text + ", 0");
                return true;
            }
            case OpSNegate:
                if (a.ty == "i64") {
                    out->ty = "i64";
                    out->text = tmp_expr("sub i64 0, " + a.text);
                    return true;
                }
                {
                    const std::string neg =
                        tmp_expr("sub i32 0, " + a.text);
                    out->ty = "i32";
                    if (t->kind == Type::Int && t->width < 32) {
                        const uint32_t w = t->width;
                        const std::string raw = tmp_expr(
                            "trunc i32 " + neg + " to i" +
                            std::to_string(w));
                        out->text = tmp_expr(
                            (t->is_signed ? "sext i" : "zext i") +
                            std::to_string(w) + " " + raw + " to i32");
                    } else {
                        out->text = neg;
                    }
                    return true;
                }
            case OpFNegate:
                if (a.ty == "i16") {
                    out->ty = "i16";
                    out->text = tmp_expr("xor i16 " + a.text + ", 32768");
                } else {
                    out->ty = "float";
                    out->text = tmp_expr("fneg float " + a.text);
                    out->deriv_uses_flat = a.deriv_uses_flat;
                    std::string ax, ay;
                    if (value_derivative(a, false, &ax, error) &&
                        value_derivative(a, true, &ay, error)) {
                        out->gx = tmp_expr("fneg float " + ax);
                        out->gy = tmp_expr("fneg float " + ay);
                    }
                }
                return true;
            case OpFConvert:
                if (a.ty == "i16" && t->kind == Type::Float &&
                    t->width == 32) {
                    out->ty = "float";
                    out->text = f16_to_f32_value(a.text);
                    return true;
                }
                if (a.ty == "float" && t->kind == Type::Float &&
                    t->width == 16) {
                    out->ty = "i16";
                    out->text = f32_to_f16_value(a.text, round_to_zero);
                    return true;
                }
                if (a.ty == "float") {
                    out->ty = "float";
                    out->text = tmp_expr("fadd float " + a.text + ", 0.0");
                    return true;
                }
                return fail(error, "OpFConvert supports only 16<->32-bit "
                                   "float conversions");
            case OpQuantizeToF16:
                if (t->kind != Type::Float || t->width != 32)
                    return fail(error,
                                "OpQuantizeToF16 result must be 32-bit float");
                if (a.ty != "float")
                    return fail(error,
                                "OpQuantizeToF16 operand must be a 32-bit "
                                "float");
                {
                    // OpQuantizeToF16 rounds to binary16 precision and flushes
                    // binary16 denormals (exponent field zero with non-zero
                    // mantissa) to +0/-0, as required by the SPIR-V spec.
                    const std::string h32 =
                        tmp_expr("zext i16 " + f32_to_f16_value(a.text) +
                                 " to i32");
                    const std::string exp_field = tmp_expr(
                        "and i32 " + tmp_expr("lshr i32 " + h32 + ", 10") +
                        ", 31");
                    const std::string is_sub = tmp_expr(
                        "icmp eq i32 " + exp_field + ", 0");
                    const std::string sign_bit =
                        tmp_expr("and i32 " + h32 + ", 32768");
                    const std::string flushed = tmp_expr(
                        "select i1 " + is_sub + ", i32 " + sign_bit +
                        ", i32 " + h32);
                    const std::string hclean = tmp_expr(
                        "trunc i32 " + flushed + " to i16");
                    out->ty = "float";
                    out->uniform = a.uniform;
                    out->text = f16_to_f32_value(hclean);
                    return true;
                }
            case OpConvertSToF:
            case OpConvertUToF:
                if (t->kind != Type::Float ||
                    (t->width != 32 && t->width != 16))
                    return fail(error, "OpConvertSToF/UToF supports only a "
                                       "16/32-bit float result");
                if (a.ty == "double")
                    return fail(error, "64-bit floating point (Float64) is "
                                       "not supported by the Aurora shader "
                                       "subset");
                {
                    const bool sgn = op == OpConvertSToF;
                    std::string f32;
                    if (a.ty == "i64") {
                        Emitted mid;
                        if (!emit_i64_to_f32(a, sgn, &mid, error))
                            return false;
                        f32 = mid.text;
                    } else {
                        f32 = tmp_expr(std::string(sgn ? "sitofp" : "uitofp") +
                                       " " + a.ty + " " + a.text +
                                       " to float");
                    }
                    if (t->width == 16) {
                        out->ty = "i16";
                        out->text = f32_to_f16_value(f32, round_to_zero);
                    } else {
                        out->ty = "float";
                        out->text = f32;
                    }
                }
                return true;
            case OpConvertFToS:
            case OpConvertFToU: {
                if (t->kind != Type::Int)
                    return fail(error, "OpConvertFToS/FToU result must be "
                                       "integer");
                if (a.ty == "double")
                    return fail(error, "64-bit floating point (Float64) is "
                                       "not supported by the Aurora shader "
                                       "subset");
                if (a.ty == "i16") {
                    // half values are carried as raw i16 bits; widen to f32
                    // before the integer conversion.
                    Emitted f;
                    f.ty = "float";
                    f.uniform = a.uniform;
                    f.text = f16_to_f32_value(a.text);
                    return convert_scalar(op, type_id, src_t, f,
                                          round_to_zero, out, error);
                }
                if (t->width == 64)
                    return emit_f32_to_i64(
                        a, op == OpConvertFToS, out, error);
                out->ty = "i32";
                const std::string converted = tmp_expr(
                    std::string(op == OpConvertFToS ? "fptosi" : "fptoui") +
                    " " + a.ty + " " + a.text + " to i32");
                if (t->width < 32) {
                    const std::string raw =
                        tmp_expr("trunc i32 " + converted + " to i" +
                                 std::to_string(t->width));
                    out->text = tmp_expr(
                        std::string(op == OpConvertFToS ? "sext i" : "zext i") +
                        std::to_string(t->width) + " " + raw + " to i32");
                } else {
                    out->text = converted;
                }
                return true;
            }
            case OpSConvert:
            case OpUConvert: {
                if (t->kind != Type::Int ||
                    (t->width != 8 && t->width != 16 && t->width != 32 &&
                     t->width != 64))
                    return fail(error, "SConvert/UConvert result must be an "
                                       "8/16/32/64-bit integer");
                const Type* st =
                    src_t ? src_t
                          : (source_type_id ? type_of(source_type_id)
                                            : nullptr);
                if (st && (st->kind != Type::Int ||
                           (st->width != 8 && st->width != 16 &&
                            st->width != 32 && st->width != 64)))
                    return fail(error, "SConvert/UConvert operand must be an "
                                       "integer");
                // Narrow integers are promoted to i32 preserving the source
                // type's signedness.  Recover the declared source width so
                // sign/zero extension follows the SPIR-V opcode semantics:
                // OpSConvert sign-extends and OpUConvert zero-extends the
                // source bit pattern before truncation/widening.
                uint32_t sw = st ? st->width : 0;
                if (sw == 0) {
                    if (a.ty == "i64") sw = 64;
                    else if (a.ty == "i32") sw = 32;
                    else if (a.ty == "i16") sw = 16;
                    else if (a.ty == "i8") sw = 8;
                    else
                        return fail(error, "SConvert/UConvert unsupported "
                                           "source type " + a.ty);
                }
                const uint32_t dw = t->width;
                const bool src_signed = op == OpSConvert;
                const uint32_t nbits = std::min(sw, dw);
                // Bit pattern of the low `nbits` source bits.
                std::string raw32;
                if (sw == 64) {
                    raw32 = tmp_expr("trunc i64 " + a.text + " to i32");
                } else {
                    if (a.ty == "i64")
                        raw32 = tmp_expr("trunc i64 " + a.text + " to i32");
                    else if (a.ty == "i32")
                        raw32 = a.text;
                    else if (a.ty == "i16")
                        raw32 = tmp_expr("zext i16 " + a.text + " to i32");
                    else if (a.ty == "i8")
                        raw32 = tmp_expr("zext i8 " + a.text + " to i32");
                    else
                        return fail(error,
                                    "SConvert/UConvert unsupported source "
                                    "type " + a.ty);
                    raw32 = raw32;
                }
                if (nbits < 32) {
                    const uint32_t mask = (1u << nbits) - 1u;
                    raw32 = tmp_expr("and i32 " + raw32 + ", " +
                                     std::to_string(mask));
                }
                // Helper to extend the nbits source pattern to `to` bits
                // (to <= 32) using the opcode's extension rule.
                auto extend_to_i32 = [&](const std::string& raw,
                                         uint32_t from, uint32_t to) {
                    if (from == to) return raw;
                    const std::string narrow = tmp_expr(
                        "trunc i32 " + raw + " to i" +
                        std::to_string(from));
                    return tmp_expr(std::string(src_signed ? "sext i"
                                                           : "zext i") +
                                    std::to_string(from) + " " + narrow +
                                    " to i" + std::to_string(to));
                };
                if (dw == 64) {
                    out->ty = "i64";
                    if (sw == 64) {
                        out->text = tmp_expr("add i64 " + a.text + ", 0");
                        return true;
                    }
                    if (sw == 32) {
                        out->text = tmp_expr(
                            std::string(src_signed ? "sext i32 " : "zext i32 ") +
                            raw32 + " to i64");
                        return true;
                    }
                    // AISA supports i8/i16 <-> i32 directly, so chain the
                    // 64-bit extension through i32.
                    const std::string w32 =
                        extend_to_i32(raw32, sw, 32);
                    out->text = tmp_expr(
                        std::string(src_signed ? "sext i32 " : "zext i32 ") +
                        w32 + " to i64");
                    return true;
                }
                if (dw == 32) {
                    out->ty = "i32";
                    if (nbits == 32) {
                        out->text = raw32;
                    } else {
                        out->text = extend_to_i32(raw32, nbits, 32);
                    }
                    return true;
                }
                // Result narrower than 32 bits.  First form the dw-bit value
                // (extending from the source width when widening), then
                // promote it to the i32 representation matching the result
                // type's declared signedness.
                out->ty = "i32";
                std::string dw_raw;
                if (dw > nbits) {
                    // Source narrower than result: extend nbits -> dw using
                    // the opcode rule, represented as i{dw}.
                    const std::string narrow = tmp_expr(
                        "trunc i32 " + raw32 + " to i" +
                        std::to_string(nbits));
                    dw_raw = tmp_expr(
                        std::string(src_signed ? "sext i" : "zext i") +
                        std::to_string(nbits) + " " + narrow + " to i" +
                        std::to_string(dw));
                } else {
                    dw_raw = tmp_expr(
                        "trunc i32 " + raw32 + " to i" +
                        std::to_string(dw));
                }
                out->text = tmp_expr(
                    std::string(t->is_signed ? "sext i" : "zext i") +
                    std::to_string(dw) + " " + dw_raw + " to i32");
                return true;
            }
            default:
                return fail(error, "unsupported conversion opcode " +
                                       std::to_string(op));
        }
    }

    // ----- composite / dot / cooperative matrix ---------------------------
    bool Frontend::composite_construct(const Insn& ins, std::string* error) {
        if (ins.args.size() < 2)
            return fail(error, "malformed CompositeConstruct");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt ||
            (rt->kind != Type::Vector && rt->kind != Type::Matrix &&
             rt->kind != Type::Array && rt->kind != Type::Struct))
            return fail(error,
                        "OpCompositeConstruct supports vectors, matrices, "
                        "arrays and structs");
        if (rt->kind != Type::Struct && ins.args.size() < 3)
            return fail(error, "malformed CompositeConstruct");
        std::vector<uint32_t> leaves;
        if (!leaf_scalar_types(result_type, &leaves, error)) return false;
        Emitted out;
        if (rt->kind == Type::Matrix) {
            const Type* col = type_of(rt->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "matrix constructor has a bad column type");
            out.matrix = true;
            out.rows = col->count;
            out.ty = promoted_ty(*type_of(col->elem));
        } else if (rt->kind == Type::Array) {
            if (rt->count == 0)
                return fail(error, "array constructor has unknown length");
            const Type* st = scalar_of(rt);
            if (!st) return fail(error, "array constructor has no scalar type");
            out.array_value = true;
            out.array_count = rt->count;
            out.ty = promoted_ty(*st);
        } else if (rt->kind == Type::Struct) {
            out.struct_value = true;
            if (!leaves.empty()) {
                const Type* ft = type_of(leaves.front());
                if (!ft)
                    return fail(error,
                                "struct constructor leaf type is unknown");
                out.ty = promoted_ty(*ft);
            }
        } else {
            const Type* et = type_of(rt->elem);
            if (!et)
                return fail(error, "vector constructor element type is "
                                   "unknown");
            out.ty = promoted_ty(*et);
        }
        for (size_t k = 2; k < ins.args.size(); ++k) {
            Emitted c;
            if (!operand(ins.args[k], &c, error)) return false;
            if (!flatten_emitted_scalars(c, &out.comps, error)) return false;
        }
        if (out.comps.size() != leaves.size())
            return fail(error, "OpCompositeConstruct component count "
                               "mismatch");
        for (size_t k = 0; k < leaves.size(); ++k) {
            const Type* lt = type_of(leaves[k]);
            const std::string want = lt ? promoted_ty(*lt) : "";
            if (want.empty() || out.comps[k].ty != want)
                return fail(error, "OpCompositeConstruct component type "
                                   "mismatch");
        }
        out.uniform = true;
        for (const Emitted& c : out.comps)
            out.uniform = out.uniform && c.uniform;
        values_[result_id] = out;
        return true;
    }

    bool Frontend::composite_construct_replicate(const Insn& ins,
                                                 std::string* error) {
        if (ins.args.size() != 3)
            return fail(error,
                        "malformed OpCompositeConstructReplicateEXT "
                        "(expected Result Type, Result and Value operands)");
        if (!env_.has_capability(CapReplicatedCompositesEXT))
            return fail(error,
                        "OpCompositeConstructReplicateEXT requires SPIR-V "
                        "capability ReplicatedCompositesEXT");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t value_id = ins.args[2];
        const uint32_t value_type = value_type_id(value_id);
        if (value_type == 0)
            return fail(error,
                        "OpCompositeConstructReplicateEXT Value <id> " +
                            std::to_string(value_id) +
                            " has no definition or unknown type");
        uint32_t constituents = 0;
        if (!replicated_composite_constituents(
                result_type, value_type, &constituents,
                "OpCompositeConstructReplicateEXT", error))
            return false;
        Insn expanded;
        expanded.op = OpCompositeConstruct;
        expanded.args.reserve(2 + constituents);
        expanded.args.push_back(result_type);
        expanded.args.push_back(result_id);
        for (uint32_t i = 0; i < constituents; ++i)
            expanded.args.push_back(value_id);
        return composite_construct(expanded, error);
    }

    bool Frontend::composite_extract(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4)
            return fail(error, "malformed OpCompositeExtract");
        const uint32_t result_id = ins.args[1];
        const uint32_t source_id = ins.args[2];
        uint32_t cur_type_id = value_type_id(source_id);
        Emitted cur;
        if (!operand(source_id, &cur, error)) return false;
        for (size_t k = 3; k < ins.args.size(); ++k) {
            const uint32_t idx = ins.args[k];
            const Type* ct = type_of(cur_type_id);
            if (!ct)
                return fail(error,
                            "OpCompositeExtract source type is unknown");
            if (cur.tuple) {
                if (idx >= 2 || idx >= ct->members.size())
                    return fail(error, "aggregate extract index out of range");
                cur = cur.comps[idx];
                cur_type_id = ct->members[idx];
                continue;
            }
            if (ct->kind == Type::Struct) {
                if (!cur.struct_value ||
                    idx >= ct->members.size())
                    return fail(error,
                                "OpCompositeExtract struct index out of "
                                "range");
                size_t off = 0;
                for (uint32_t m = 0; m < idx; ++m) {
                    const Type* mt = type_of(ct->members[m]);
                    const uint32_t n = value_scalars(mt);
                    if (n == 0) {
                        if (is_empty_aggregate_type(ct->members[m])) continue;
                        return fail(error,
                                    "OpCompositeExtract has an empty or "
                                    "unbounded struct member");
                    }
                    off += n;
                }
                const uint32_t mt_id = ct->members[idx];
                Emitted sub;
                if (!build_aggregate_view(mt_id, cur.comps, off,
                                          cur.uniform, &sub, error))
                    return false;
                cur = sub;
                cur_type_id = mt_id;
                continue;
            }
            if (ct->kind == Type::Array) {
                if (!cur.array_value || idx >= ct->count)
                    return fail(error,
                                "array extract index out of range");
                const uint32_t et = ct->elem;
                const uint32_t part = value_scalars(type_of(et));
                if (part == 0)
                    return fail(error, "array extract element has unknown "
                                       "size");
                Emitted sub;
                if (!build_aggregate_view(et, cur.comps,
                                          static_cast<size_t>(idx) * part,
                                          cur.uniform, &sub, error))
                    return false;
                cur = sub;
                cur_type_id = et;
                continue;
            }
            if (ct->kind == Type::Matrix) {
                const uint32_t rows = matrix_rows(cur_type_id);
                if (!cur.is_matrix() || idx >= ct->count || rows == 0)
                    return fail(error, "matrix extract column out of range");
                Emitted col;
                if (!build_aggregate_view(ct->elem, cur.comps,
                                          static_cast<size_t>(idx) * rows,
                                          cur.uniform, &col, error))
                    return false;
                cur = col;
                cur_type_id = ct->elem;
                continue;
            }
            if (ct->kind == Type::Vector) {
                if (!cur.is_vector() || idx >= ct->count ||
                    idx >= cur.comps.size())
                    return fail(error,
                                "composite extract index out of range");
                cur = cur.comp(idx);
                cur_type_id = ct->elem;
                continue;
            }
            return fail(error,
                        "OpCompositeExtract path is not a composite");
        }
        values_[result_id] = cur;
        return true;
    }

    bool Frontend::composite_insert(const Insn& ins, std::string* error) {
        if (ins.args.size() < 5)
            return fail(error, "malformed OpCompositeInsert");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt ||
            (rt->kind != Type::Vector && rt->kind != Type::Matrix &&
             rt->kind != Type::Array && rt->kind != Type::Struct))
            return fail(error,
                        "OpCompositeInsert result must be a vector, matrix, "
                        "array or struct");
        Emitted object, composite;
        if (!operand(ins.args[2], &object, error) ||
            !operand(ins.args[3], &composite, error))
            return false;
        // Resolve the literal index path to a target type and flat scalar
        // offset in the composite's declaration-order scalar sequence.
        uint32_t cur_type = result_type;
        size_t flat_offset = 0;
        for (size_t k = 4; k < ins.args.size(); ++k) {
            const uint32_t idx = ins.args[k];
            const Type* ct = type_of(cur_type);
            if (!ct)
                return fail(error,
                            "OpCompositeInsert path type is unknown");
            if (ct->kind == Type::Struct) {
                if (idx >= ct->members.size())
                    return fail(error,
                                "OpCompositeInsert struct index out of "
                                "range");
                for (uint32_t m = 0; m < idx; ++m) {
                    const uint32_t n =
                        value_scalars(type_of(ct->members[m]));
                    if (n == 0) {
                        if (is_empty_aggregate_type(ct->members[m])) continue;
                        return fail(error,
                                    "OpCompositeInsert has an empty or "
                                    "unbounded struct member");
                    }
                    flat_offset += n;
                }
                cur_type = ct->members[idx];
                continue;
            }
            if (ct->kind == Type::Array) {
                if (idx >= ct->count)
                    return fail(error,
                                "OpCompositeInsert array index out of "
                                "range");
                const uint32_t part = value_scalars(type_of(ct->elem));
                if (part == 0)
                    return fail(error,
                                "OpCompositeInsert array element has unknown "
                                "size");
                flat_offset += static_cast<size_t>(idx) * part;
                cur_type = ct->elem;
                continue;
            }
            if (ct->kind == Type::Matrix) {
                const uint32_t rows = matrix_rows(cur_type);
                if (idx >= ct->count || rows == 0)
                    return fail(error,
                                "OpCompositeInsert matrix index out of "
                                "range");
                flat_offset += static_cast<size_t>(idx) * rows;
                cur_type = ct->elem;
                continue;
            }
            if (ct->kind == Type::Vector) {
                if (idx >= ct->count)
                    return fail(error,
                                "OpCompositeInsert vector index out of "
                                "range");
                flat_offset += idx;
                cur_type = ct->elem;
                continue;
            }
            return fail(error,
                        "OpCompositeInsert path descends into a scalar");
        }
        const Type* target = type_of(cur_type);
        if (!target || target->kind == Type::Pointer ||
            target->kind == Type::Void)
            return fail(error, "OpCompositeInsert target type is "
                               "unsupported");
        std::vector<Emitted> flat;
        if (!flatten_emitted_scalars(composite, &flat, error)) return false;
        std::vector<uint32_t> leaves;
        if (!leaf_scalar_types(result_type, &leaves, error)) return false;
        if (flat.size() != leaves.size())
            return fail(error,
                        "OpCompositeInsert composite value is malformed");
        std::vector<uint32_t> target_leaves;
        if (!leaf_scalar_types(cur_type, &target_leaves, error))
            return false;
        std::vector<Emitted> obj_flat;
        if (!flatten_emitted_scalars(object, &obj_flat, error)) return false;
        if (obj_flat.size() != target_leaves.size() || obj_flat.empty())
            return fail(error,
                        "OpCompositeInsert object does not match the "
                        "indexed sub-composite");
        for (size_t k = 0; k < target_leaves.size(); ++k) {
            const Type* lt = type_of(target_leaves[k]);
            const std::string want = lt ? promoted_ty(*lt) : "";
            if (want.empty() || obj_flat[k].ty != want)
                return fail(error,
                            "OpCompositeInsert object component type "
                            "mismatch");
        }
        if (flat_offset > flat.size() ||
            obj_flat.size() > flat.size() - flat_offset)
            return fail(error, "OpCompositeInsert index path out of range");
        bool uniform = composite.uniform;
        for (size_t k = 0; k < obj_flat.size(); ++k) {
            flat[flat_offset + k] = obj_flat[k];
            uniform = uniform && obj_flat[k].uniform;
        }
        Emitted out;
        if (!build_aggregate_view(result_type, flat, 0, uniform, &out, error))
            return false;
        values_[result_id] = out;
        return true;
    }

    // OpVectorShuffle with constant component selectors.  glslang emits this
    // for swizzles such as `.xyz` and for vector construction from mixed
    // sources; a 0xFFFFFFFF selector is an undefined component and becomes
    // zero (the shader must not branch on it).
    // OpVectorExtractDynamic / OpVectorInsertDynamic: scalarised vectors use
    // a select chain over the components; an out-of-range index leaves the
    // original vector (SPIR-V leaves this undefined).
    bool Frontend::vector_dynamic_index(const Insn& ins, std::string* error) {
        const bool insert = ins.op == OpVectorInsertDynamic;
        if (ins.args.size() < (insert ? 5u : 4u))
            return fail(error, "malformed dynamic vector instruction");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "dynamic vector has an unknown type");
        Emitted vec, idx;
        if (!operand(ins.args[2], &vec, error) ||
            !operand(ins.args[insert ? 4 : 3], &idx, error))
            return false;
        if (!vec.is_vector())
            return fail(error, "dynamic vector operand is not a vector");
        if (idx.is_vector() || (idx.ty != "i32" && idx.ty != "i64"))
            return fail(error, "dynamic vector index must be 32/64-bit "
                               "integer");
        const std::string i32 =
            idx.ty == "i64"
                ? tmp_expr("trunc i64 " + idx.text + " to i32")
                : idx.text;
        if (!insert) {
            Emitted cur = vec.comp(0);
            for (uint32_t k = 1; k < vec.count(); ++k) {
                const std::string eq =
                    tmp_expr("icmp eq i32 " + i32 + ", " +
                             std::to_string(k));
                Emitted sel;
                sel.ty = cur.ty;
                sel.uniform = vec.uniform && idx.uniform;
                sel.text = tmp_expr(
                    "select i1 " + eq + ", " + vec.comp(k).ty + " " +
                    vec.comp(k).text + ", " + cur.ty + " " + cur.text);
                cur = sel;
            }
            values_[result_id] = cur;
            return true;
        }
        if (rt->kind != Type::Vector || rt->count != vec.count())
            return fail(error, "dynamic vector insert result width mismatch");
        Emitted comp;
        if (!operand(ins.args[3], &comp, error)) return false;
        if (comp.is_vector() || comp.ty != vec.comp(0).ty)
            return fail(error, "dynamic vector insert component type "
                               "mismatch");
        Emitted out;
        out.ty = vec.ty;
        out.uniform = vec.uniform && comp.uniform && idx.uniform;
        for (uint32_t k = 0; k < vec.count(); ++k) {
            const std::string eq =
                tmp_expr("icmp eq i32 " + i32 + ", " + std::to_string(k));
            Emitted ce;
            ce.ty = vec.comp(k).ty;
            ce.uniform = out.uniform;
            ce.text = tmp_expr(
                "select i1 " + eq + ", " + comp.ty + " " + comp.text +
                ", " + vec.comp(k).ty + " " + vec.comp(k).text);
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    bool Frontend::vector_shuffle(const Insn& ins, std::string* error) {
        if (ins.args.size() < 5)
            return fail(error, "malformed OpVectorShuffle");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Vector)
            return fail(error, "OpVectorShuffle result must be a vector");
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        if (!a.is_vector() || !b.is_vector())
            return fail(error, "OpVectorShuffle operands must be vectors");
        Emitted out;
        out.ty = promoted_ty(*type_of(rt->elem));
        out.uniform = a.uniform && b.uniform;
        for (size_t k = 4; k < ins.args.size(); ++k) {
            const uint32_t sel = ins.args[k];
            if (sel == 0xFFFFFFFFu) {
                Emitted zero;
                zero.ty = out.ty;
                zero.text = zero_literal(out.ty);
                out.comps.push_back(zero);
                continue;
            }
            const Emitted* src = nullptr;
            uint32_t idx = 0;
            if (sel < a.comps.size()) {
                src = &a;
                idx = sel;
            } else if (sel - a.comps.size() < b.comps.size()) {
                src = &b;
                idx = sel - static_cast<uint32_t>(a.comps.size());
            } else {
                return fail(error, "OpVectorShuffle selector out of range");
            }
            out.comps.push_back(src->comps[idx]);
        }
        if (out.comps.size() != rt->count)
            return fail(error, "OpVectorShuffle component count mismatch");
        values_[result_id] = out;
        return true;
    }

    bool Frontend::dot(const Insn& ins, bool signed_a, bool signed_b, bool acc,
             bool saturating, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed dot product");
        const uint32_t result_id = ins.args[1];
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        Emitted c;
        if (acc) {
            if (ins.args.size() < 5)
                return fail(error, "saturating dot is missing the "
                                   "accumulator");
            if (!operand(ins.args[4], &c, error)) return false;
        }
        const uint32_t width = a.is_vector() ? a.count() : 0;
        if (width) {
            if (b.count() != width || width < 2 || width > 4)
                return fail(error, "dot-product vector widths must match "
                                   "(2..4 components)");
            if (acc && saturating)
                return fail(error, "saturating vector dot accumulators are "
                                   "not supported");
            std::string text = "call i32 @" +
                               std::string(signed_a ? "aurora.dot_i8x4"
                                                    : "aurora.dot_u8x4") +
                               "(";
            for (uint32_t k = 0; k < 8; ++k) {
                if (k) text += ", ";
                if (k < 4) {
                    text += "i32 " + (k < width ? a.comp(k).text : "0");
                } else {
                    const uint32_t j = k - 4;
                    text += "i32 " + (j < width ? b.comp(j).text : "0");
                }
            }
            text += ")";
            Emitted out;
            out.ty = "i32";
            out.uniform = false;
            return emit_value(result_id, "i32", text, false, &out);
        }
        if (signed_a != signed_b)
            return fail(error, "mixed-signedness packed dot products are not "
                               "supported");
        const char* fn = acc ? (signed_a ? "aurora.dot_i8_sat"
                                         : "aurora.dot_u8_sat")
                             : (signed_a ? "aurora.dot_i8" : "aurora.dot_u8");
        std::string text = "call i32 @" + std::string(fn) + "(i32 " + a.text +
                           ", i32 " + b.text;
        if (acc) text += ", i32 " + c.text;
        text += ")";
        Emitted out;
        out.ty = "i32";
        out.uniform = false;
        return emit_value(result_id, "i32", text, false, &out);
    }

    bool Frontend::coop_length(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpCooperativeMatrixLengthKHR");
        const uint32_t result_id = ins.args[1];
        const Type* t = type_of(ins.args[2]);
        if (!t || t->kind != Type::Coop)
            return fail(error, "cooperative matrix length of a non-matrix");
        Emitted out;
        out.ty = "i32";
        out.integer_constant = true;
        out.integer = t->coop_rows * t->coop_cols / 32;
        out.text = std::to_string(out.integer);
        out.uniform = true;
        values_[result_id] = out;
        return true;
    }

    bool Frontend::coop_pointer(const Ptr& p, uint32_t comp_width, int64_t* base,
                      std::string* dyn, std::string* slot, uint32_t* ebytes,
                      std::string* error) {
        if (p.space != Ptr::Space::Storage)
            return fail(error, "cooperative matrix load/store must point into "
                               "a storage buffer");
        auto sit = buffer_slots_.find(p.var_id);
        if (sit == buffer_slots_.end())
            return fail(error, "cooperative matrix pointer is missing a "
                               "storage-buffer binding");
        *slot = std::to_string(sit->second);
        *base = p.const_offset;
        *dyn = p.dyn.empty() ? "0" : p.dyn;
        *ebytes = comp_width / 8;
        return true;
    }

    bool Frontend::coop_load(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4)
            return fail(error, "malformed OpCooperativeMatrixLoadKHR");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* t = type_of(result_type);
        if (!t || t->kind != Type::Coop)
            return fail(error, "OpCooperativeMatrixLoadKHR result is not a "
                               "cooperative matrix type");
        uint32_t layout = 0, stride = 0;
        if (!constant_u32(ins.args[3], &layout))
            return fail(error, "cooperative matrix MemoryLayout must be a "
                               "32-bit constant");
        if (ins.args.size() < 5 || !constant_u32(ins.args[4], &stride))
            return fail(error, "cooperative matrix load requires a constant "
                               "Stride");
        if (ins.args.size() > 5 && ins.args[5] != 0)
            return fail(error, "cooperative matrix memory operands are not "
                               "supported");
        auto pit = ptrs_.find(ins.args[2]);
        if (pit == ptrs_.end())
            return fail(error, "cooperative matrix load pointer is not a "
                               "tracked storage pointer");
        const Type* comp = type_of(t->coop_component);
        int64_t base = 0;
        std::string dyn, slot;
        uint32_t ebytes = 0;
        if (!coop_pointer(pit->second, comp->width, &base, &dyn, &slot,
                          &ebytes, error))
            return false;
        const uint32_t tile = alloc_coop_tile();
        emit_line("call void @aurora.coop_load(i32 " + std::to_string(tile) +
                  ", i32 " + slot + ", i32 " + std::to_string(base) +
                  ", i32 " + dyn + ", i32 " + std::to_string(stride) +
                  ", i32 " + std::to_string(layout) + ", i32 " +
                  std::to_string(ebytes) + ")");
        Emitted e;
        e.coop = true;
        e.coop_tile = tile;
        e.coop_type = result_type;
        values_[result_id] = e;
        return true;
    }

    bool Frontend::coop_store(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpCooperativeMatrixStoreKHR");
        uint32_t layout = 0, stride = 0;
        if (!constant_u32(ins.args[2], &layout))
            return fail(error, "cooperative matrix MemoryLayout must be a "
                               "32-bit constant");
        if (ins.args.size() < 4 || !constant_u32(ins.args[3], &stride))
            return fail(error, "cooperative matrix store requires a constant "
                               "Stride");
        if (ins.args.size() > 4 && ins.args[4] != 0)
            return fail(error, "cooperative matrix memory operands are not "
                               "supported");
        auto pit = ptrs_.find(ins.args[0]);
        if (pit == ptrs_.end())
            return fail(error, "cooperative matrix store pointer is not a "
                               "tracked storage pointer");
        Emitted obj;
        if (!operand(ins.args[1], &obj, error)) return false;
        if (!obj.coop)
            return fail(error, "cooperative matrix store object is not a "
                               "matrix value");
        const Type* t = type_of(obj.coop_type);
        if (!t) return fail(error, "cooperative matrix store has an unknown "
                                   "type");
        const Type* comp = type_of(t->coop_component);
        int64_t base = 0;
        std::string dyn, slot;
        uint32_t ebytes = 0;
        if (!coop_pointer(pit->second, comp->width, &base, &dyn, &slot,
                          &ebytes, error))
            return false;
        emit_line("call void @aurora.coop_store(i32 " + slot + ", i32 " +
                  std::to_string(base) + ", i32 " + dyn + ", i32 " +
                  std::to_string(stride) + ", i32 " + std::to_string(layout) +
                  ", i32 " + std::to_string(ebytes) + ", i32 " +
                  std::to_string(obj.coop_tile) + ")");
        return true;
    }

    bool Frontend::coop_muladd(const Insn& ins, std::string* error) {
        if (ins.args.size() < 5)
            return fail(error, "malformed OpCooperativeMatrixMulAddKHR");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted a, b, c;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error) ||
            !operand(ins.args[4], &c, error))
            return false;
        if (!a.coop || !b.coop || !c.coop)
            return fail(error, "cooperative matrix MulAdd operands must be "
                               "matrix values");
        const Type* rt = type_of(result_type);
        const Type* at = type_of(a.coop_type);
        const Type* bt = type_of(b.coop_type);
        const Type* ct = type_of(c.coop_type);
        if (!rt || !at || !bt || !ct || rt->kind != Type::Coop)
            return fail(error, "cooperative matrix MulAdd has unknown types");
        if (at->coop_rows != rt->coop_rows ||
            bt->coop_cols != rt->coop_cols ||
            ct->coop_rows != rt->coop_rows ||
            ct->coop_cols != rt->coop_cols)
            return fail(error, "cooperative matrix MulAdd shape mismatch");
        const Type* ac = type_of(at->coop_component);
        const Type* bc = type_of(bt->coop_component);
        const Type* cc = type_of(ct->coop_component);
        const bool integer = ac && ac->kind == Type::Int;
        if (!integer && (!cc || cc->width != 32))
            return fail(error, "MMA.M16N8K16.F16 requires an FP32 "
                               "accumulator");
        if (integer && (!cc || cc->width != 32))
            return fail(error, "MMA.M16N8K16 requires an INT32 accumulator");
        (void)bc;
        const uint32_t tile = alloc_coop_tile();
        emit_line("call void @aurora.coop_muladd(i32 " +
                  std::to_string(tile) + ", i32 " +
                  std::to_string(a.coop_tile) + ", i32 " +
                  std::to_string(b.coop_tile) + ", i32 " +
                  std::to_string(c.coop_tile) + ", i32 " +
                  std::to_string(integer ? 1 : 0) + ")");
        Emitted e;
        e.coop = true;
        e.coop_tile = tile;
        e.coop_type = result_type;
        values_[result_id] = e;
        return true;
    }

}  // namespace spirv_detail
}  // namespace llvm_backend
}  // namespace aurora
