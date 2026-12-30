// Arithmetic, conversion, intrinsic and memory-addressing lowering.
// (split from sw/vulkan/llvm/llvm_ir_to_aisa.cpp; see llvm_ir_to_aisa_internal.hpp.)
#include "llvm_ir_to_aisa_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace ir_detail {

// ---------------------------------------------------------------------------
// Instruction lowering
// ---------------------------------------------------------------------------

bool Backend::lower_binary(const std::string& lhs, const std::string& op,
                           const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() != 2) return fail("LLVM backend: malformed binary op");
    std::string ty;
    std::string av, bv;
    if (!parse_typed(parts[0], &ty, &av))
        return fail("LLVM backend: malformed binary operand");
    std::string bty = ty;
    std::string bval = parts[1];
    {
        std::string t2, v2;
        if (parse_typed(parts[1], &t2, &v2) && !t2.empty()) bty = t2;
    }
    (void)bty;
    Val a, b;
    if (!resolve(av, ty, &a) || !resolve(bval, ty, &b)) return false;
    if (ty == "i1") {
        if (op != "and" && op != "or" && op != "xor")
            return fail("LLVM backend: unsupported i1 operation '" + op +
                        "'");
        auto to_bits = [&](const Val& v, int reg) -> bool {
            if (v.kind == Val::Pred) {
                b_.emit(aisa::make_p2r(reg, v.reg));
                return true;
            }
            if (v.kind == Val::ImmInt) {
                materialize_int(reg, v.imm ? 1 : 0);
                return true;
            }
            if (v.kind == Val::Reg) {
                b_.emit(aisa::make_mov(reg, v.reg));
                return true;
            }
            return fail("LLVM backend: unsupported i1 operand");
        };
        if (!to_bits(a, kScratchA) || !to_bits(b, kScratchB)) return false;
        const uint8_t aop = op == "and" ? aisa::alu::AND
                          : op == "or" ? aisa::alu::OR : aisa::alu::XOR;
        int free_gprs = 0;
        for (int r = 1; r < value_limit_; ++r)
            if (reg_refs_[r] == 0) ++free_gprs;
        int pred_live = 0;
        for (int p = 0; p < kValuePredEnd; ++p)
            if (used_preds_[p]) ++pred_live;
        if (free_gprs <= 12 &&
            (pred_live < kValuePredEnd - 3 || free_gprs == 0)) {
            const int pred = alloc_pred();
            if (pred < 0) return false;
            b_.emit(aisa::make_alu(aop, kScratchA, kScratchA, kScratchB,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SETP_NE, pred, kScratchA,
                                       0, aisa::TYP_U32));
            vals_[lhs] = Val{Val::Pred, "i1", pred, 1, 0, 0, 0};
            return true;
        }
        const int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_alu(aop, rd, kScratchA, kScratchB,
                               aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, "i1", rd, 1, 0, 0, 0};
        return true;
    }
    if (ty != "i32" && ty != "float" && ty != "i8" && ty != "i16" &&
        ty != "i64")
        return fail("LLVM backend: arithmetic on " + ty +
                    " is not supported");
    if (!lhs.empty() && lhs[0] != '%')
        return fail("LLVM backend: bad result name");
    if (ty == "i64") {
        // OpSNegate is emitted as `sub i64 0, x` and OpNot as `xor i64 x, -1`
        // by the front-end; match them to the dedicated NEG64/NOT64 words.
        if (op == "sub" && a.kind == Val::ImmInt && a.imm == 0) {
            int rd = try_borrow_dying_pair(bv, b);
            if (rd < 0) rd = alloc_regs(2);
            if (rd < 0) return false;
            int ra = -1;
            if (!reg_pair_of(b, kImplScratch0, &ra)) return false;
            b_.emit(aisa::make_sys_neg64(rd, ra));
            vals_[lhs] = Val{Val::Reg, ty, rd, 2, 0, 0, 0};
            return true;
        }
        const bool not_neg1 =
            (a.kind == Val::ImmInt && a.imm == -1) ||
            (b.kind == Val::ImmInt && b.imm == -1);
        if (op == "xor" && not_neg1) {
            const bool imm_a = a.kind == Val::ImmInt && a.imm == -1;
            const Val& src = imm_a ? b : a;
            const std::string& src_name = imm_a ? bv : av;
            int rd = try_borrow_dying_pair(src_name, src);
            if (rd < 0) rd = alloc_regs(2);
            if (rd < 0) return false;
            int ra = -1;
            if (!reg_pair_of(src, kImplScratch0, &ra)) return false;
            b_.emit(aisa::make_sys_not64(rd, ra));
            vals_[lhs] = Val{Val::Reg, ty, rd, 2, 0, 0, 0};
            return true;
        }
        bool is_sys = false;
        bool is_wide = false;
        uint8_t aop = 0;
        uint8_t wkind = 0;
        uint8_t wtyp = 0;
        if (op == "add") aop = aisa::alu::IADD64;
        else if (op == "sub") aop = aisa::alu::ISUB64;
        else if (op == "and") { is_sys = true; aop = aisa::sys::AND64; }
        else if (op == "or") { is_sys = true; aop = aisa::sys::OR64; }
        else if (op == "xor") { is_sys = true; aop = aisa::sys::XOR64; }
        else if (op == "shl") { is_sys = true; aop = aisa::sys::SHL64; }
        else if (op == "lshr") { is_sys = true; aop = aisa::sys::SHR64; }
        else if (op == "ashr") { is_sys = true; aop = aisa::sys::SAR64; }
        else if (op == "mul") {
            is_wide = true;
            wkind = aisa::sys::WIDE_MUL;
            wtyp = 0;
        } else if (op == "udiv" || op == "sdiv") {
            is_wide = true;
            wkind = aisa::sys::WIDE_DIV;
            wtyp = op == "udiv" ? 1 : 0;
        } else if (op == "urem" || op == "srem") {
            is_wide = true;
            wkind = aisa::sys::WIDE_REM;
            wtyp = op == "urem" ? 1 : 0;
        } else {
            return fail("LLVM backend: unsupported 64-bit integer op '" + op +
                        "' (add/sub/mul/div/rem/and/or/xor/shift only)");
        }
        int rd = try_borrow_dying_pair(av, a);
        if (rd < 0) rd = try_borrow_dying_pair(bv, b);
        if (rd < 0) rd = alloc_regs(2);
        if (rd < 0) return false;
        int ra = -1, rb = -1;
        if (!reg_pair_of(a, kImplScratch0, &ra) ||
            !reg_pair_of(b, kScratchE, &rb))
            return false;
        if (is_wide)
            b_.emit(aisa::make_sys_wide64(wkind, rd, ra, rb, wtyp));
        else if (is_sys)
            b_.emit(aisa::make_sys(aop, rd, ra, rb));
        else
            b_.emit(aisa::make_alu(aop, rd, ra, rb, aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, ty, rd, 2, 0, 0, 0};
        return true;
    }
    if (ty == "i32" &&
        (op == "udiv" || op == "sdiv" || op == "urem" || op == "srem")) {
        const bool signed_op = op == "sdiv" || op == "srem";
        int ra = -1, rb = -1;
        if (!reg_of(a, kScratchA, &ra) ||
            !reg_of(b, kScratchB, &rb))
            return false;
        int pa = alloc_regs(2), pb = alloc_regs(2), pr = alloc_regs(2);
        int out = alloc_regs(1);
        if (pa < 0 || pb < 0 || pr < 0 || out < 0) return false;
        b_.emit(aisa::make_sys_ext64(signed_op, pa, ra));
        b_.emit(aisa::make_sys_ext64(signed_op, pb, rb));
        const bool quotient = op == "udiv" || op == "sdiv";
        const uint8_t wkind = quotient ? aisa::sys::WIDE_DIV
                                       : aisa::sys::WIDE_REM;
        b_.emit(aisa::make_sys_wide64(wkind, pr, pa, pb,
                                      signed_op ? 0 : 1));
        b_.emit(aisa::make_mov(out, pr));
        free_regs(pa, 2);
        free_regs(pb, 2);
        free_regs(pr, 2);
        vals_[lhs] = Val{Val::Reg, "i32", out, 1, 0, 0, 0};
        return true;
    }
    if ((ty == "i8" || ty == "i16") &&
        (op == "udiv" || op == "sdiv" || op == "urem" || op == "srem")) {
        const bool signed_op = op == "sdiv" || op == "srem";
        const int width = ty == "i8" ? 8 : 16;
        int ra = -1, rb = -1;
        if (!reg_of(a, kScratchA, &ra) ||
            !reg_of(b, kScratchB, &rb))
            return false;
        int pa = alloc_regs(2), pb = alloc_regs(2), pr = alloc_regs(2);
        int out = alloc_regs(1);
        if (pa < 0 || pb < 0 || pr < 0 || out < 0) return false;
        if (signed_op) {
            b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchC, ra,
                                       32 - width, aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SAR, kScratchC, kScratchC,
                                       32 - width, aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchD, rb,
                                       32 - width, aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SAR, kScratchD, kScratchD,
                                       32 - width, aisa::TYP_U32));
        } else {
            materialize_int(kScratchE, width == 8 ? 0xFF : 0xFFFF);
            b_.emit(aisa::make_alu(aisa::alu::AND, kScratchC, ra, kScratchE,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::AND, kScratchD, rb, kScratchE,
                                   aisa::TYP_U32));
        }
        b_.emit(aisa::make_sys_ext64(signed_op, pa, kScratchC));
        b_.emit(aisa::make_sys_ext64(signed_op, pb, kScratchD));
        const bool quotient = op == "udiv" || op == "sdiv";
        const uint8_t wkind = quotient ? aisa::sys::WIDE_DIV
                                       : aisa::sys::WIDE_REM;
        b_.emit(aisa::make_sys_wide64(wkind, pr, pa, pb,
                                      signed_op ? 0 : 1));
        b_.emit(aisa::make_mov(out, pr));
        materialize_int(kScratchE, width == 8 ? 0xFF : 0xFFFF);
        b_.emit(aisa::make_alu(aisa::alu::AND, out, out, kScratchE,
                               aisa::TYP_U32));
        free_regs(pa, 2);
        free_regs(pb, 2);
        free_regs(pr, 2);
        vals_[lhs] = Val{Val::Reg, ty, out, 1, 0, 0, 0};
        return true;
    }
    int rd = try_alloc_regs(1);
    if (rd < 0) {
        rd = try_borrow_dying(av, a);
        if (rd < 0) rd = try_borrow_dying(bv, b);
        if (rd < 0) rd = alloc_regs(1);
    }
    if (rd < 0) return false;
    if ((ty == "i8" || ty == "i16") && (op == "ashr" || op == "lshr")) {
        int ra = -1;
        if (!reg_of(a, kScratchA, &ra)) return false;
        const int width = ty == "i8" ? 8 : 16;
        const uint8_t sh = (op == "ashr") ? aisa::alu::SAR : aisa::alu::SHR;
        b_.emit(aisa::make_alu_imm(aisa::alu::SHL, rd, ra, 32 - width,
                                   aisa::TYP_U32));
        b_.emit(aisa::make_alu_imm(sh, rd, rd, 32 - width, aisa::TYP_U32));
        if (b.kind == Val::ImmInt && b.imm >= -(1LL << 17) &&
            b.imm <= ((1LL << 17) - 1)) {
            b_.emit(aisa::make_alu_imm(sh, rd, rd,
                                       static_cast<int32_t>(b.imm),
                                       aisa::TYP_U32));
        } else {
            int rb = -1;
            if (!reg_of(b, kScratchB, &rb)) return false;
            b_.emit(aisa::make_alu(sh, rd, rd, rb, aisa::TYP_U32));
        }
        materialize_int(kScratchA, ty == "i8" ? 0xFF : 0xFFFF);
        b_.emit(aisa::make_alu(aisa::alu::AND, rd, rd, kScratchA));
        vals_[lhs] = Val{Val::Reg, ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (op == "fadd" || op == "fsub" || op == "fmul" || op == "fdiv") {
        int ra = -1, rb = -1;
        if (!reg_of(a, kScratchA, &ra) || !reg_of(b, kScratchB, &rb))
            return false;
        uint8_t aop = aisa::fp::FADD;
        if (op == "fsub") aop = aisa::fp::FSUB;
        else if (op == "fmul") aop = aisa::fp::FMUL;
        else if (op == "fdiv") aop = aisa::fp::FDIV;
        b_.emit(aisa::make_fp(aop, rd, ra, rb));
    } else {
        uint8_t aop = aisa::alu::IADD;
        if (op == "add") aop = aisa::alu::IADD;
        else if (op == "sub") aop = aisa::alu::ISUB;
        else if (op == "mul") aop = aisa::alu::IMUL;
        else if (op == "and") aop = aisa::alu::AND;
        else if (op == "or") aop = aisa::alu::OR;
        else if (op == "xor") aop = aisa::alu::XOR;
        else if (op == "shl") aop = aisa::alu::SHL;
        else if (op == "lshr") aop = aisa::alu::SHR;
        else if (op == "ashr") aop = aisa::alu::SAR;
        else
            return fail("LLVM backend: unsupported integer op '" + op + "'");
        int ra = -1, rb = -1;
        if (!reg_of(a, kScratchA, &ra)) return false;
        if (b.kind == Val::ImmInt && b.imm >= -(1LL << 17) &&
            b.imm <= ((1LL << 17) - 1)) {
            b_.emit(aisa::make_alu_imm(aop, rd, ra,
                                       static_cast<int32_t>(b.imm),
                                       aisa::TYP_U32));
            vals_[lhs] = Val{Val::Reg, ty, rd, 1, 0, 0, 0};
            return true;
        }
        if (!reg_of(b, kScratchB, &rb)) return false;
        b_.emit(aisa::make_alu(aop, rd, ra, rb, aisa::TYP_U32));
        if (ty == "i8" || ty == "i16") {
            // LLVM instcombine narrows the front-end's promoted arithmetic
            // back to the SPIR-V bit width.  Keep the low bits canonical;
            // sext/zext recover the value's interpretation.
            materialize_int(kScratchA, ty == "i8" ? 0xFF : 0xFFFF);
            b_.emit(aisa::make_alu(aisa::alu::AND, rd, rd, kScratchA));
        }
    }
    vals_[lhs] = Val{Val::Reg, ty, rd, 1, 0, 0, 0};
    return true;
}

bool Backend::lower_icmp(const std::string& lhs, const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() != 2) return fail("LLVM backend: malformed icmp");
    const std::vector<std::string> head = words(parts[0]);
    if (head.size() < 3) return fail("LLVM backend: malformed icmp head");
    const std::string pred = head[0];
    const std::string ty = head[1];
    const std::string av = head[2];
    std::string bty, bv;
    if (!parse_typed(parts[1], &bty, &bv)) return false;
    Val a, b;
    if (!resolve(av, ty, &a) || !resolve(bv, ty, &b)) return false;
    if (ty == "ptr") {
        if (pred != "eq" && pred != "ne")
            return fail("LLVM backend: pointer icmp supports eq/ne only (got " +
                        pred + ")");
        int pred_no = alloc_pred();
        if (pred_no < 0) return false;
        int ra = -1, rb = -1;
        if (!ptr_pair_with_offset(a, kScratchA, kImplScratch0, &ra))
            return false;
        if (!ptr_pair_with_offset(b, kScratchC, kImplScratch0, &rb))
            return false;
        if (pred == "eq")
            b_.emit(aisa::make_alu(aisa::alu::SETP_EQ64, pred_no, ra, rb,
                                   aisa::TYP_U32));
        else
            b_.emit(aisa::make_sys_setp64(aisa::sys::CMP_NE, pred_no, ra, rb,
                                          0));
        Val bout;
        if (!pred_to_bool(pred_no, &bout)) return false;
        vals_[lhs] = bout;
        return true;
    }
    if (ty == "i64") {
        bool uns = pred[0] == 'u';
        uint8_t sel = 0;
        bool use_eq64 = false;
        if (pred == "eq") use_eq64 = true;
        else if (pred == "ne") sel = aisa::sys::CMP_NE;
        else if (pred == "ult" || pred == "slt") sel = aisa::sys::CMP_LT;
        else if (pred == "ule" || pred == "sle") sel = aisa::sys::CMP_LE;
        else if (pred == "ugt" || pred == "sgt") sel = aisa::sys::CMP_GT;
        else if (pred == "uge" || pred == "sge") sel = aisa::sys::CMP_GE;
        else return fail("LLVM backend: unsupported 64-bit icmp predicate " +
                         pred);
        int pred_no = alloc_pred();
        if (pred_no < 0) return false;
        int ra = -1, rb = -1;
        if (!reg_pair_of(a, kImplScratch0, &ra) ||
            !reg_pair_of(b, kScratchE, &rb))
            return false;
        if (use_eq64) {
            b_.emit(aisa::make_alu(aisa::alu::SETP_EQ64, pred_no, ra, rb,
                                   aisa::TYP_U32));
        } else {
            const uint8_t typ = (pred == "ne") ? 0 : (uns ? 1 : 0);
            b_.emit(aisa::make_sys_setp64(sel, pred_no, ra, rb, typ));
        }
        Val bout;
        if (!pred_to_bool(pred_no, &bout)) return false;
        vals_[lhs] = bout;
        return true;
    }
    bool uns = pred[0] == 'u';
    if (pred == "eq" || pred == "ne") uns = true;
    uint8_t aop = aisa::alu::SETP_EQ;
    if (pred == "eq") aop = aisa::alu::SETP_EQ;
    else if (pred == "ne") aop = aisa::alu::SETP_NE;
    else if (pred == "ult" || pred == "slt") aop = aisa::alu::SETP_LT;
    else if (pred == "ule" || pred == "sle") aop = aisa::alu::SETP_LE;
    else if (pred == "ugt" || pred == "sgt") aop = aisa::alu::SETP_GT;
    else if (pred == "uge" || pred == "sge") aop = aisa::alu::SETP_GE;
    else return fail("LLVM backend: unsupported icmp predicate " + pred);
    // For class-0 SETP/MIN/MAX the low typ bit is the unsigned selector
    // (0 signed, 1 unsigned); the memory-width enum values are not the
    // selector encoding here.
    const uint8_t typ = uns ? 1 : 0;
    int pred_no = alloc_pred();
    if (pred_no < 0) return false;
    int ra = -1, rb = -1;
    if (!reg_of(a, kScratchA, &ra) || !reg_of(b, kScratchB, &rb))
        return false;
    int narrow_a = -1, narrow_b = -1;
    if (ty == "i8" || ty == "i16") {
        narrow_a = alloc_regs(1);
        narrow_b = alloc_regs(1);
        if (narrow_a < 0 || narrow_b < 0) return false;
        const int width = ty == "i8" ? 8 : 16;
        if (uns) {
            materialize_int(kScratchC, ty == "i8" ? 0xFF : 0xFFFF);
            b_.emit(aisa::make_alu(aisa::alu::AND, narrow_a, ra, kScratchC,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::AND, narrow_b, rb, kScratchC,
                                   aisa::TYP_U32));
        } else {
            b_.emit(aisa::make_alu_imm(aisa::alu::SHL, narrow_a, ra,
                                       32 - width, aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SAR, narrow_a, narrow_a,
                                       32 - width, aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SHL, narrow_b, rb,
                                       32 - width, aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SAR, narrow_b, narrow_b,
                                       32 - width, aisa::TYP_U32));
        }
        ra = narrow_a;
        rb = narrow_b;
    }
    b_.emit(aisa::make_alu(aop, pred_no, ra, rb, typ));
    if (narrow_a >= 0) free_regs(narrow_a, 1);
    if (narrow_b >= 0) free_regs(narrow_b, 1);
    Val bout;
    if (!pred_to_bool(pred_no, &bout)) return false;
    vals_[lhs] = bout;
    return true;
}

bool Backend::lower_fcmp(const std::string& lhs, const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() != 2) return fail("LLVM backend: malformed fcmp");
    const std::vector<std::string> head = words(parts[0]);
    if (head.size() < 3) return fail("LLVM backend: malformed fcmp head");
    const std::string pred = head[0];
    const std::string ty = head[1];
    const std::string av = head[2];
    std::string bty, bv;
    parse_typed(parts[1], &bty, &bv);
    Val a, b;
    if (!resolve(av, ty, &a) || !resolve(bv, ty, &b)) return false;
    uint8_t direct = 0;
    bool has_direct = false;
    bool invert = false;
    bool or_lt_gt = false;
    if (pred == "false" || pred == "true") {
        vals_[lhs] = Val{Val::ImmInt, "i1", 0, 1,
                         pred == "true" ? 1 : 0, 0, 0};
        return true;
    }
    if (pred == "oeq") { direct = aisa::fp::FSETP_EQ; has_direct = true; }
    else if (pred == "olt") { direct = aisa::fp::FSETP_LT; has_direct = true; }
    else if (pred == "ole") { direct = aisa::fp::FSETP_LE; has_direct = true; }
    else if (pred == "ogt") { direct = aisa::fp::FSETP_GT; has_direct = true; }
    else if (pred == "oge") { direct = aisa::fp::FSETP_GE; has_direct = true; }
    else if (pred == "une") { direct = aisa::fp::FSETP_NE; has_direct = true; }
    else if (pred == "one") { or_lt_gt = true; }
    else if (pred == "ueq") { or_lt_gt = true; invert = true; }
    else if (pred == "ult") { direct = aisa::fp::FSETP_GE; has_direct = true; invert = true; }
    else if (pred == "ule") { direct = aisa::fp::FSETP_GT; has_direct = true; invert = true; }
    else if (pred == "ugt") { direct = aisa::fp::FSETP_LE; has_direct = true; invert = true; }
    else if (pred == "uge") { direct = aisa::fp::FSETP_LT; has_direct = true; invert = true; }
    else if (pred == "ord") { /* handled below */ }
    else if (pred == "uno") { invert = true; /* handled below */ }
    else return fail("LLVM backend: unsupported fcmp predicate " + pred);
    int ra = -1, rb = -1;
    if (!reg_of(a, kScratchA, &ra) || !reg_of(b, kScratchB, &rb))
        return false;
    auto cmp_reg = [&](uint8_t aop, int lhs_reg, int rhs_reg,
                       int* out_reg) -> bool {
        int p = alloc_pred();
        if (p < 0) return false;
        b_.emit(aisa::make_fsetp(aop, p, lhs_reg, rhs_reg));
        int rd = alloc_regs(1);
        if (rd < 0) {
            free_pred(p);
            return false;
        }
        b_.emit(aisa::make_p2r(rd, p));
        free_pred(p);
        *out_reg = rd;
        return true;
    };
    int result = -1;
    if (has_direct) {
        if (!cmp_reg(direct, ra, rb, &result)) return false;
    } else if (or_lt_gt) {
        int lt = -1, gt = -1;
        if (!cmp_reg(aisa::fp::FSETP_LT, ra, rb, &lt)) return false;
        if (!cmp_reg(aisa::fp::FSETP_GT, ra, rb, &gt)) {
            free_regs(lt, 1);
            return false;
        }
        b_.emit(aisa::make_alu(aisa::alu::OR, lt, lt, gt, aisa::TYP_U32));
        free_regs(gt, 1);
        result = lt;
    } else {  // ord / uno
        int ax = -1, bx = -1;
        if (!cmp_reg(aisa::fp::FSETP_EQ, ra, ra, &ax)) return false;
        if (!cmp_reg(aisa::fp::FSETP_EQ, rb, rb, &bx)) {
            free_regs(ax, 1);
            return false;
        }
        b_.emit(aisa::make_alu(aisa::alu::AND, ax, ax, bx, aisa::TYP_U32));
        free_regs(bx, 1);
        result = ax;
    }
    if (invert)
        b_.emit(aisa::make_alu_imm(aisa::alu::XOR, result, result, 1,
                                   aisa::TYP_U32));
    vals_[lhs] = Val{Val::Reg, "i1", result, 1, 0, 0, 0};
    return true;
}

bool Backend::lower_convert(const std::string& lhs, const std::string& op,
                            const std::string& rest) {
    const size_t to_pos = rest.find(" to ");
    if (to_pos == std::string::npos)
        return fail("LLVM backend: malformed " + op);
    const std::string from_part = trim(rest.substr(0, to_pos));
    const std::string to_ty = trim(rest.substr(to_pos + 4));
    std::string from_ty;
    std::string from_val;
    if (!from_part.empty() && from_part[0] == '<') {
        if (!parse_typed(from_part, &from_ty, &from_val))
            return fail("LLVM backend: malformed " + op);
    } else {
        const std::vector<std::string> fw = words(from_part);
        size_t fi = 0;
        while (fi < fw.size() && (fw[fi] == "nneg" || fw[fi] == "nuw" ||
                                  fw[fi] == "nsw"))
            ++fi;
        if (fw.size() < fi + 2)
            return fail("LLVM backend: malformed " + op);
        from_ty = fw[fi];
        from_val = fw[fi + 1];
    }
    Val v;
    if (!resolve(from_val, from_ty, &v)) return false;
    // PhysicalStorageBuffer pointers are carried as full 64-bit addresses.
    // The front-end inserts inttoptr/ptrtoint at the Vulkan BDA boundary; AISA
    // already represents a global address as an (lo,hi) GPR pair.  This is
    // deliberately independent of narrow_addresses: descriptor pointers may
    // use 32-bit address arithmetic on the RTL, while BDA pointers keep the
    // 64-bit pair, use the existing 64-bit ALU words for GEP, and are guarded.
    if (op == "inttoptr") {
        if (from_ty != "i64" || to_ty != "ptr")
            return fail("LLVM backend: inttoptr requires i64 -> ptr");
        int ra = -1;
        if (!reg_pair_of(v, kImplScratch0, &ra)) return false;
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        b_.emit(aisa::make_mov(rd, ra));
        b_.emit(aisa::make_mov(rd + 1, ra + 1));
        vals_[lhs] = Val{Val::Ptr, "ptr", rd, 2, 0, 0, 0,
                         Val::Space::Physical};
        return true;
    }
    if (op == "ptrtoint") {
        if (from_ty != "ptr" || to_ty != "i64")
            return fail("LLVM backend: ptrtoint requires ptr -> i64");
        int ra = -1;
        if (!ptr_pair_with_offset(v, kScratchA, kImplScratch0, &ra))
            return false;
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        b_.emit(aisa::make_mov(rd, ra));
        b_.emit(aisa::make_mov(rd + 1, ra + 1));
        vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
        return true;
    }
    if (op == "bitcast") {
        if (is_vec8_i16_ty(from_ty) || is_vec8_i16_ty(to_ty)) {
            const bool ok =
                (is_vec8_i16_ty(from_ty) &&
                 (is_vec4_ty(to_ty) || is_vec8_i16_ty(to_ty))) ||
                (is_vec4_ty(from_ty) && is_vec8_i16_ty(to_ty));
            if (!ok)
                return fail("LLVM backend: unsupported 16-bit packed vector "
                            "bitcast from " + from_ty + " to " + to_ty);
            if ((v.kind != Val::Reg && v.kind != Val::Ptr) || v.nregs != 4)
                return fail("LLVM backend: packed 16-bit vector bitcast "
                            "operand is not a four-register GPR window");
            int rd = alloc_vec4();
            if (rd < 0) return false;
            for (int i = 0; i < 4; ++i)
                b_.emit(aisa::make_mov(rd + i, v.reg + i));
            vals_[lhs] = Val{Val::Reg, to_ty, rd, 4, 0, 0, 0};
            return true;
        }
        if (type_size(from_ty) != type_size(to_ty))
            return fail("LLVM backend: bitcast between different sizes");
        if (is_vec4_ty(from_ty) && is_vec4_ty(to_ty)) {
            if ((v.kind != Val::Reg && v.kind != Val::Ptr) || v.nregs != 4)
                return fail("LLVM backend: vector bitcast operand is not a "
                            "four-register GPR window");
            int rd = alloc_vec4();
            if (rd < 0) return false;
            for (int i = 0; i < 4; ++i)
                b_.emit(aisa::make_mov(rd + i, v.reg + i));
            vals_[lhs] = Val{Val::Reg, to_ty, rd, 4, 0, 0, 0};
            return true;
        }
        int n = type_size(to_ty) == 8 ? 2 : 1;
        int rd = alloc_regs(n);
        if (rd < 0) return false;
        int ra = -1;
        if (!reg_of(v, kScratchA, &ra)) return false;
        b_.emit(aisa::make_mov(rd, ra));
        if (n == 2) b_.emit(aisa::make_mov(rd + 1, ra + 1));
        vals_[lhs] = Val{Val::Reg, to_ty, rd, n, 0, 0, 0};
        return true;
    }
    if (op == "sext" || op == "zext") {
        if (from_ty == to_ty) {
            const bool wide = to_ty == "i64";
            int rd = alloc_regs(wide ? 2 : 1);
            if (rd < 0) return false;
            int ra = -1;
            if (wide) {
                if (!reg_pair_of(v, kImplScratch0, &ra)) return false;
                b_.emit(aisa::make_mov(rd, ra));
                b_.emit(aisa::make_mov(rd + 1, ra + 1));
                vals_[lhs] = Val{Val::Reg, to_ty, rd, 2, 0, 0, 0};
            } else {
                if (!reg_of(v, kScratchA, &ra)) return false;
                b_.emit(aisa::make_mov(rd, ra));
                vals_[lhs] = Val{Val::Reg, to_ty, rd, 1, 0, 0, 0};
            }
            return true;
        }
        if (from_ty == "i1" &&
            (to_ty == "i8" || to_ty == "i16" || to_ty == "i32" ||
             to_ty == "i64")) {
            int r32 = alloc_regs(1);
            if (r32 < 0) return false;
            if (v.kind == Val::Pred) {
                b_.emit(aisa::make_p2r(r32, v.reg));
                if (op == "sext") {
                    materialize_int(kScratchA, 0);
                    b_.emit(aisa::make_alu(aisa::alu::ISUB, r32, kScratchA,
                                           r32, aisa::TYP_U32));
                }
            } else if (v.kind == Val::ImmInt) {
                materialize_int(r32, v.imm ? (op == "sext" ? -1 : 1) : 0);
            } else {
                int ra = -1;
                if (!reg_of(v, kScratchA, &ra)) {
                    free_regs(r32, 1);
                    return false;
                }
                b_.emit(aisa::make_mov(r32, ra));
                if (op == "sext") {
                    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, r32, r32, 31));
                    b_.emit(aisa::make_alu_imm(aisa::alu::SAR, r32, r32, 31));
                } else {
                    materialize_int(kScratchB, 1);
                    b_.emit(aisa::make_alu(aisa::alu::AND, r32, r32,
                                           kScratchB, aisa::TYP_U32));
                }
            }
            if (to_ty == "i8" || to_ty == "i16") {
                materialize_int(kScratchB, to_ty == "i8" ? 0xFF : 0xFFFF);
                b_.emit(aisa::make_alu(aisa::alu::AND, r32, r32, kScratchB,
                                       aisa::TYP_U32));
                vals_[lhs] = Val{Val::Reg, to_ty, r32, 1, 0, 0, 0};
                return true;
            }
            if (to_ty == "i32") {
                vals_[lhs] = Val{Val::Reg, "i32", r32, 1, 0, 0, 0};
                return true;
            }
            int rd = alloc_regs(2);
            if (rd < 0) {
                free_regs(r32, 1);
                return false;
            }
            b_.emit(aisa::make_sys_ext64(op == "sext", rd, r32));
            free_regs(r32, 1);
            vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
            return true;
        }
        if (from_ty == "i32" && to_ty == "i64") {
            if (gep_index_only_.count(lhs) && v.kind != Val::Ptr) {
                int rd = try_alloc_regs(1);
                if (rd < 0 && v.kind == Val::Reg)
                    rd = try_borrow_dying(from_val, v);
                if (rd < 0) rd = alloc_regs(1);
                if (rd < 0) return false;
                if (v.kind == Val::ImmInt) {
                    materialize_int(rd, v.imm);
                } else {
                    int ra = -1;
                    if (!reg_of(v, kScratchA, &ra)) return false;
                    if (rd != ra) b_.emit(aisa::make_mov(rd, ra));
                }
                vals_[lhs] = Val{Val::Reg, "i64", rd, 1, 0, 0, 0};
                return true;
            }
            int ra = -1;
            if (!reg_of(v, kScratchA, &ra)) return false;
            int rd = alloc_regs(2);
            if (rd < 0) return false;
            b_.emit(aisa::make_sys_ext64(op == "sext", rd, ra));
            vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
            return true;
        }
        if ((from_ty == "i8" || from_ty == "i16") && to_ty == "i64") {
            int ra = -1;
            if (!reg_of(v, kScratchA, &ra)) return false;
            const int width = from_ty == "i8" ? 8 : 16;
            int r32 = alloc_regs(1);
            if (r32 < 0) return false;
            if (op == "zext") {
                materialize_int(kScratchB, width == 8 ? 0xFF : 0xFFFF);
                b_.emit(aisa::make_alu(aisa::alu::AND, r32, ra, kScratchB,
                                       aisa::TYP_U32));
            } else {
                b_.emit(aisa::make_alu_imm(aisa::alu::SHL, r32, ra,
                                           32 - width, aisa::TYP_U32));
                b_.emit(aisa::make_alu_imm(aisa::alu::SAR, r32, r32,
                                           32 - width, aisa::TYP_U32));
            }
            int rd = alloc_regs(2);
            if (rd < 0) {
                free_regs(r32, 1);
                return false;
            }
            b_.emit(aisa::make_sys_ext64(op == "sext", rd, r32));
            free_regs(r32, 1);
            vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
            return true;
        }
        if ((from_ty == "i8" || from_ty == "i16") &&
            (to_ty == "i32" || to_ty == "i16" || to_ty == "i8") &&
            type_size(to_ty) >= type_size(from_ty)) {
            int ra = -1;
            if (!reg_of(v, kScratchA, &ra)) return false;
            int rd = alloc_regs(1);
            if (rd < 0) return false;
            if (op == "zext") {
                materialize_int(kScratchB, from_ty == "i8" ? 0xFF : 0xFFFF);
                b_.emit(aisa::make_alu(aisa::alu::AND, rd, ra, kScratchB));
            } else if (from_ty == "i8") {
                b_.emit(aisa::make_alu_imm(aisa::alu::SHL, rd, ra, 24));
                b_.emit(aisa::make_alu_imm(aisa::alu::SAR, rd, rd, 24));
            } else {
                b_.emit(aisa::make_alu_imm(aisa::alu::SHL, rd, ra, 16));
                b_.emit(aisa::make_alu_imm(aisa::alu::SAR, rd, rd, 16));
            }
            vals_[lhs] = Val{Val::Reg, to_ty, rd, 1, 0, 0, 0};
            return true;
        }
        if ((from_ty == "i8" || from_ty == "i16") && to_ty == "i64") {
            // LLVM instcombine can fold a chained narrow->i32->i64 extension
            // back into one i8/i16 -> i64 cast.  The AISA EXT64 word takes a
            // full 32-bit source, so widen to i32 with the same signedness
            // rule and then extend to i64.
            int ra = -1;
            if (!reg_of(v, kScratchA, &ra)) return false;
            int r32 = alloc_regs(1);
            if (r32 < 0) return false;
            if (op == "zext") {
                materialize_int(kScratchB, from_ty == "i8" ? 0xFF : 0xFFFF);
                b_.emit(aisa::make_alu(aisa::alu::AND, r32, ra, kScratchB));
            } else if (from_ty == "i8") {
                b_.emit(aisa::make_alu_imm(aisa::alu::SHL, r32, ra, 24));
                b_.emit(aisa::make_alu_imm(aisa::alu::SAR, r32, r32, 24));
            } else {
                b_.emit(aisa::make_alu_imm(aisa::alu::SHL, r32, ra, 16));
                b_.emit(aisa::make_alu_imm(aisa::alu::SAR, r32, r32, 16));
            }
            int rd = alloc_regs(2);
            if (rd < 0) {
                free_regs(r32, 1);
                return false;
            }
            b_.emit(aisa::make_sys_ext64(op == "sext", rd, r32));
            free_regs(r32, 1);
            vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
            return true;
        }
        return fail("LLVM backend: " + op + " from " + from_ty + " to " +
                    to_ty + " is not supported");
    }
    if (op == "trunc") {
        if (to_ty == "i1") {
            int ra = -1;
            if (v.kind == Val::Pred) {
                int rd = alloc_regs(1);
                if (rd < 0) return false;
                b_.emit(aisa::make_p2r(rd, v.reg));
                vals_[lhs] = Val{Val::Reg, "i1", rd, 1, 0, 0, 0};
                return true;
            }
            if (!reg_of(v, kScratchA, &ra)) return false;
            int dp = alloc_pred();
            if (dp < 0) return false;
            b_.emit(aisa::make_alu_imm(aisa::alu::SETP_NE, dp, ra, 0,
                                       aisa::TYP_U32));
            Val bout;
            if (!pred_to_bool(dp, &bout)) return false;
            vals_[lhs] = bout;
            return true;
        }
        if (from_ty == "i64" && to_ty == "i32") {
            int ra = -1;
            if (!reg_of(v, kScratchA, &ra)) return false;
            int rd = alloc_regs(1);
            if (rd < 0) return false;
            b_.emit(aisa::make_mov(rd, ra));
            vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
            return true;
        }
        if ((from_ty == "i64" || from_ty == "i32" ||
             from_ty == "i16" || from_ty == "i8") &&
            (to_ty == "i8" || to_ty == "i16") &&
            (from_ty == "i64" || type_size(to_ty) <= type_size(from_ty))) {
            int ra = -1;
            if (!reg_of(v, kScratchA, &ra)) return false;
            int rd = try_alloc_regs(1);
            if (rd < 0) rd = try_borrow_dying(from_val, v);
            if (rd < 0) rd = alloc_regs(1);
            if (rd < 0) return false;
            if (rd != ra) b_.emit(aisa::make_mov(rd, ra));
            if (to_ty == "i8") {
                materialize_int(kScratchB, 0xFF);
                b_.emit(aisa::make_alu(aisa::alu::AND, rd, rd, kScratchB,
                                       aisa::TYP_U32));
            } else {
                materialize_int(kScratchB, 0xFFFF);
                b_.emit(aisa::make_alu(aisa::alu::AND, rd, rd, kScratchB,
                                       aisa::TYP_U32));
            }
            vals_[lhs] = Val{Val::Reg, to_ty, rd, 1, 0, 0, 0};
            return true;
        }
        return fail("LLVM backend: trunc from " + from_ty + " to " + to_ty +
                    " is not supported");
    }
    if (op == "sitofp" || op == "uitofp") {
        if (from_ty != "i8" && from_ty != "i16" && from_ty != "i32")
            return fail("LLVM backend: " + op + " supports 8/16/32-bit "
                                                   "integer sources only");
        int ra = -1;
        if (!reg_of(v, kScratchA, &ra)) return false;
        int ext = -1;
        if (from_ty == "i8" || from_ty == "i16") {
            ext = alloc_regs(1);
            if (ext < 0) return false;
            const int width = from_ty == "i8" ? 8 : 16;
            if (op == "sitofp") {
                b_.emit(aisa::make_alu_imm(aisa::alu::SHL, ext, ra,
                                           32 - width, aisa::TYP_U32));
                b_.emit(aisa::make_alu_imm(aisa::alu::SAR, ext, ext,
                                           32 - width, aisa::TYP_U32));
            } else {
                materialize_int(kScratchB, width == 8 ? 0xFF : 0xFFFF);
                b_.emit(aisa::make_alu(aisa::alu::AND, ext, ra, kScratchB,
                                       aisa::TYP_U32));
            }
            ra = ext;
        }
        int rd = alloc_regs(1);
        if (rd < 0) {
            if (ext >= 0) free_regs(ext, 1);
            return false;
        }
        b_.emit(aisa::make_fp1(op == "sitofp" ? aisa::fp::I2F_S32
                                              : aisa::fp::I2F_U32,
                               rd, ra));
        if (ext >= 0) free_regs(ext, 1);
        vals_[lhs] = Val{Val::Reg, "float", rd, 1, 0, 0, 0, Val::Space::Global};
        return true;
    }
    if (op == "fptosi" || op == "fptoui") {
        if (to_ty != "i8" && to_ty != "i16" && to_ty != "i32")
            return fail("LLVM backend: " + op + " supports 8/16/32-bit "
                                                   "integer results only");
        int ra = -1;
        if (!reg_of(v, kScratchA, &ra)) return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_fp1(op == "fptosi" ? aisa::fp::F2I_S32
                                              : aisa::fp::F2I_U32,
                               rd, ra));
        const std::string rty = to_ty == "i32" ? "i32" : to_ty;
        if (to_ty == "i8" || to_ty == "i16") {
            materialize_int(kScratchB, to_ty == "i8" ? 0xFF : 0xFFFF);
            b_.emit(aisa::make_alu(aisa::alu::AND, rd, rd, kScratchB,
                                   aisa::TYP_U32));
        }
        vals_[lhs] = Val{Val::Reg, rty, rd, 1, 0, 0, 0};
        return true;
    }
    return fail("LLVM backend: conversion '" + op + "' is not supported");
}

bool Backend::add_to_pair(int pair, int reg) {
    if (opts_.narrow_addresses) {
        b_.emit(aisa::make_alu(aisa::alu::IADD, pair, reg, pair));
    } else {
        // kScratchB is free at every add_to_pair call site; kScratchA may hold
        // the byte offset being added (cooperative-matrix lane addressing).
        materialize_int(kScratchB, 1);
        b_.emit(aisa::make_imad_wide(pair, reg, kScratchB, pair));
    }
    return true;
}

bool Backend::intrinsic_dot(const std::string& name,
                            const std::string& ret_ty,
                            const std::vector<Val>& args,
                            const std::string& lhs) {
    const bool signed_bytes =
        name.find("_i8") != std::string::npos ||
        name.find("i8x4") != std::string::npos;
    const bool vector_form = name.find("x4") != std::string::npos;
    const bool sat = name.find("_sat") != std::string::npos;
    const int needed = vector_form ? 8 : (sat ? 3 : 2);
    if (static_cast<int>(args.size()) != needed)
        return fail("LLVM backend: " + name + " expects " +
                    std::to_string(needed) + " arguments");
    int rd = alloc_regs(1);
    if (rd < 0) return false;
    auto arg_reg = [&](int i, int scratch) -> bool {
        int r = -1;
        if (!reg_of(args[i], scratch, &r)) return false;
        return true;
    };
    (void)arg_reg;
    if (vector_form) {
        b_.emit(aisa::make_mov_imm(rd, 0));
        for (int k = 0; k < 4; ++k) {
            int ra = -1, rb = -1;
            if (!reg_of(args[k], kScratchA, &ra)) return false;
            if (!reg_of(args[4 + k], kScratchB, &rb)) return false;
            aisa::Instr m = aisa::make_alu(aisa::alu::IMAD, rd, ra, rb);
            m.rc = static_cast<uint8_t>(rd);
            b_.emit(m);
        }
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    int acc = -1;
    if (sat) {
        if (!reg_of(args[2], kScratchC, &acc)) return false;
    }
    int a_reg = -1, b_reg = -1;
    if (!reg_of(args[0], kScratchA, &a_reg)) return false;
    if (!reg_of(args[1], kScratchB, &b_reg)) return false;
    // Copy packed operands into dedicated scratch registers so the extraction
    // below cannot clobber a constant/materialisation scratch.
    b_.emit(aisa::make_mov(kScratchE, a_reg));
    b_.emit(aisa::make_mov(kScratchF, b_reg));
    b_.emit(aisa::make_mov_imm(rd, 0));
    for (int k = 0; k < 4; ++k) {
        if (signed_bytes) {
            materialize_int(kScratchA, 24 - 8 * k);
            b_.emit(aisa::make_alu(aisa::alu::SHL, kScratchA, kScratchE,
                                   kScratchA));
            materialize_int(kScratchB, 24);
            b_.emit(aisa::make_alu(aisa::alu::SAR, kScratchA, kScratchA,
                                   kScratchB));
            materialize_int(kScratchB, 24 - 8 * k);
            b_.emit(aisa::make_alu(aisa::alu::SHL, kScratchB, kScratchF,
                                   kScratchB));
            materialize_int(kScratchC, 24);
            b_.emit(aisa::make_alu(aisa::alu::SAR, kScratchB, kScratchB,
                                   kScratchC));
        } else {
            materialize_int(kScratchA, 8 * k);
            b_.emit(aisa::make_alu(aisa::alu::SHR, kScratchA, kScratchE,
                                   kScratchA));
            materialize_int(kScratchB, 0xFF);
            b_.emit(aisa::make_alu(aisa::alu::AND, kScratchA, kScratchA,
                                   kScratchB));
            materialize_int(kScratchB, 8 * k);
            b_.emit(aisa::make_alu(aisa::alu::SHR, kScratchB, kScratchF,
                                   kScratchB));
            materialize_int(kScratchC, 0xFF);
            b_.emit(aisa::make_alu(aisa::alu::AND, kScratchB, kScratchB,
                                   kScratchC));
        }
        aisa::Instr m =
            aisa::make_alu(aisa::alu::IMAD, rd, kScratchA, kScratchB);
        m.rc = static_cast<uint8_t>(rd);
        b_.emit(m);
    }
    if (sat) {
        b_.emit(aisa::make_mov(kScratchC, rd));       // dot
        b_.emit(aisa::make_alu(aisa::alu::IADD, rd, rd, acc));
        if (signed_bytes) {
            PredGuard p_cmp(this);
            PredGuard p_sel(this);
            if (p_cmp.p < 0 || p_sel.p < 0) return false;
            b_.emit(aisa::make_alu(aisa::alu::XOR, kScratchC, rd, kScratchC));
            b_.emit(aisa::make_alu(aisa::alu::XOR, kScratchD, rd, acc));
            b_.emit(aisa::make_alu(aisa::alu::AND, kScratchC, kScratchC,
                                   kScratchD));
            b_.emit(aisa::make_alu(aisa::alu::SETP_LT, p_cmp.p, kScratchC, 0,
                                   aisa::TYP_U32));
            materialize_int(kScratchC, 0x7FFFFFFF);
            materialize_int(kScratchD, 0x80000000);
            b_.emit(aisa::make_alu(aisa::alu::SETP_LT, p_sel.p, acc, 0,
                                   aisa::TYP_U32));
            aisa::Instr mov = aisa::make_mov(kScratchC, kScratchD);
            mov.pe = true;
            mov.pred = static_cast<uint8_t>(p_sel.p);
            b_.emit(mov);
            aisa::Instr clamp = aisa::make_mov(rd, kScratchC);
            clamp.pe = true;
            clamp.pred = static_cast<uint8_t>(p_cmp.p);
            b_.emit(clamp);
        } else {
            PredGuard p_cmp(this);
            if (p_cmp.p < 0) return false;
            b_.emit(aisa::make_alu(aisa::alu::SETP_LT, p_cmp.p, rd,
                                   kScratchC, aisa::TYP_S32));
            materialize_int(kScratchC, 0xFFFFFFFF);
            aisa::Instr clamp = aisa::make_mov(rd, kScratchC);
            clamp.pe = true;
            clamp.pred = static_cast<uint8_t>(p_cmp.p);
            b_.emit(clamp);
        }
    }
    vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
    return true;
}

bool Backend::coop_fill(int tile, uint32_t bits) {
    b_.emit(aisa::make_s2r(kScratchA, aisa::SR_LANEID));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchA, kScratchA, 2));
    materialize_int(kScratchB, bits);
    for (int e = 0; e < 8; ++e)
        b_.emit(aisa::make_sts(kScratchA, kScratchB,
                               tile + e * 128));
    return true;
}

bool Backend::coop_copy(int dst, int src) {
    b_.emit(aisa::make_s2r(kScratchA, aisa::SR_LANEID));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchA, kScratchA, 2));
    for (int e = 0; e < 8; ++e) {
        b_.emit(aisa::make_lds(kScratchB, kScratchA, src + e * 128));
        b_.emit(aisa::make_sts(kScratchA, kScratchB, dst + e * 128));
    }
    return true;
}

bool Backend::coop_load(int tile, int slot, int base, int dyn, int stride,
                        int layout, int ebytes) {
    if (layout > 1)
        return fail("LLVM backend: cooperative matrix layout " +
                    std::to_string(layout) + " is not Row/ColumnMajor");
    const int64_t stride_bytes =
        static_cast<int64_t>(stride) * static_cast<int64_t>(ebytes);
    const bool row_major = layout == 0;
    const int64_t step = row_major ? 2 * stride_bytes : 2 * ebytes;
    const int64_t last = base + 7 * step;
    if (last > ((1 << 17) - 1) || last < -(1 << 17) || step < -(1 << 17) ||
        step > ((1 << 17) - 1))
        return fail("LLVM backend: cooperative matrix load element offsets "
                    "exceed the AISA 18-bit immediate range; reduce the row "
                    "stride");
    b_.emit(aisa::make_ldc(kImplScratch0, slot, aisa::TYP_U32));
    b_.emit(aisa::make_ldc(kImplScratch1, slot + 4, aisa::TYP_U32));
    if (dyn >= 0) add_to_pair(kImplScratch0, dyn);
    b_.emit(aisa::make_s2r(kScratchD, aisa::SR_LANEID));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHR, kScratchA, kScratchD, 4));
    b_.emit(aisa::make_alu_imm(aisa::alu::AND, kScratchB, kScratchD, 15));
    const int64_t row_factor = row_major ? stride_bytes : ebytes;
    const int64_t col_factor = row_major ? ebytes : stride_bytes;
    if (row_factor > ((1 << 17) - 1))
        return fail("LLVM backend: cooperative matrix row stride exceeds the "
                    "AISA immediate range");
    if (row_factor != 1)
        b_.emit(aisa::make_alu_imm(aisa::alu::IMUL, kScratchA, kScratchA,
                                   static_cast<int32_t>(row_factor)));
    if (col_factor == 2)
        b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchB, kScratchB, 1));
    else if (col_factor == 4)
        b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchB, kScratchB, 2));
    else if (col_factor != 1) {
        if (col_factor > ((1 << 17) - 1))
            return fail("LLVM backend: cooperative matrix column stride "
                        "exceeds the AISA immediate range");
        b_.emit(aisa::make_alu_imm(aisa::alu::IMUL, kScratchB, kScratchB,
                                   static_cast<int32_t>(col_factor)));
    }
    b_.emit(aisa::make_alu(aisa::alu::IADD, kScratchA, kScratchA, kScratchB));
    add_to_pair(kImplScratch0, kScratchA);
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchA, kScratchD, 2));
    const uint8_t typ = ebytes == 1 ? aisa::TYP_U8
                                    : (ebytes == 2 ? aisa::TYP_U16
                                                   : aisa::TYP_U32);
    for (int e = 0; e < 8; ++e) {
        b_.emit(aisa::make_ldg(kScratchB, kImplScratch0,
                               static_cast<int32_t>(base + e * step), typ));
        b_.emit(aisa::make_sts(kScratchA, kScratchB, tile + e * 128));
    }
    return true;
}

bool Backend::coop_store(int slot, int base, int dyn, int stride, int layout,
                         int ebytes, int tile) {
    if (layout > 1)
        return fail("LLVM backend: cooperative matrix layout " +
                    std::to_string(layout) + " is not Row/ColumnMajor");
    if (stride == 0)
        return fail("LLVM backend: cooperative matrix store Stride must be "
                    "greater than 0");
    const int64_t stride_bytes =
        static_cast<int64_t>(stride) * static_cast<int64_t>(ebytes);
    const bool row_major = layout == 0;
    const int64_t step = row_major ? 2 * stride_bytes : 2 * ebytes;
    const int64_t last = base + 7 * step;
    if (last > ((1 << 17) - 1) || last < -(1 << 17) || step < -(1 << 17) ||
        step > ((1 << 17) - 1))
        return fail("LLVM backend: cooperative matrix store element offsets "
                    "exceed the AISA 18-bit immediate range; reduce the row "
                    "stride");
    b_.emit(aisa::make_ldc(kImplScratch0, slot, aisa::TYP_U32));
    b_.emit(aisa::make_ldc(kImplScratch1, slot + 4, aisa::TYP_U32));
    if (dyn >= 0) add_to_pair(kImplScratch0, dyn);
    b_.emit(aisa::make_s2r(kScratchD, aisa::SR_LANEID));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHR, kScratchA, kScratchD, 4));
    b_.emit(aisa::make_alu_imm(aisa::alu::AND, kScratchB, kScratchD, 15));
    const int64_t row_factor = row_major ? stride_bytes : ebytes;
    const int64_t col_factor = row_major ? ebytes : stride_bytes;
    if (row_factor > ((1 << 17) - 1))
        return fail("LLVM backend: cooperative matrix row stride exceeds the "
                    "AISA immediate range");
    if (row_factor != 1)
        b_.emit(aisa::make_alu_imm(aisa::alu::IMUL, kScratchA, kScratchA,
                                   static_cast<int32_t>(row_factor)));
    if (col_factor == 2)
        b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchB, kScratchB, 1));
    else if (col_factor == 4)
        b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchB, kScratchB, 2));
    else if (col_factor != 1) {
        if (col_factor > ((1 << 17) - 1))
            return fail("LLVM backend: cooperative matrix column stride "
                        "exceeds the AISA immediate range");
        b_.emit(aisa::make_alu_imm(aisa::alu::IMUL, kScratchB, kScratchB,
                                   static_cast<int32_t>(col_factor)));
    }
    b_.emit(aisa::make_alu(aisa::alu::IADD, kScratchA, kScratchA, kScratchB));
    add_to_pair(kImplScratch0, kScratchA);
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchA, kScratchD, 2));
    const uint8_t typ = ebytes == 1 ? aisa::TYP_U8
                                    : (ebytes == 2 ? aisa::TYP_U16
                                                   : aisa::TYP_U32);
    for (int e = 0; e < 8; ++e) {
        b_.emit(aisa::make_lds(kScratchB, kScratchA, tile + e * 128));
        b_.emit(aisa::make_stg(kImplScratch0, kScratchB,
                               static_cast<int32_t>(base + e * step), typ));
    }
    return true;
}

bool Backend::coop_muladd(int dst, int a, int b, int c, bool integer) {
    // Fragment registers: A R16..R23, B R20..R23, C/D R22..R25.
    // R27 lane; R28/R29 address scratch.
    b_.emit(aisa::make_s2r(kScratchD, aisa::SR_LANEID));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHR, kScratchE, kScratchD, 1));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchE, kScratchE, 6));
    b_.emit(aisa::make_alu_imm(aisa::alu::AND, kScratchF, kScratchD, 1));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchF, kScratchF, 5));
    b_.emit(aisa::make_alu(aisa::alu::IADD, kScratchE, kScratchE, kScratchF));
    if (integer) {
        for (int w = 0; w < 2; ++w) {
            b_.emit(aisa::make_mov_imm(16 + w, 0));
            for (int i = 0; i < 4; ++i) {
                b_.emit(aisa::make_lds(kScratchF, kScratchE,
                                       a + (w * 4 + i) * 4));
                if (i)
                    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchF,
                                               kScratchF, 8 * i));
                b_.emit(aisa::make_alu(aisa::alu::OR, 16 + w, 16 + w,
                                       kScratchF));
            }
        }
    } else {
        for (int w = 0; w < 4; ++w) {
            b_.emit(aisa::make_mov_imm(16 + w, 0));
            for (int h = 0; h < 2; ++h) {
                b_.emit(aisa::make_lds(kScratchF, kScratchE,
                                       a + (w * 2 + h) * 4));
                if (h)
                    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchF,
                                               kScratchF, 16));
                b_.emit(aisa::make_alu(aisa::alu::OR, 16 + w, 16 + w,
                                       kScratchF));
            }
        }
    }
    b_.emit(aisa::make_alu_imm(aisa::alu::SHR, kScratchE, kScratchD, 1));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchE, kScratchE, 6));
    b_.emit(aisa::make_alu_imm(aisa::alu::AND, kScratchF, kScratchD, 1));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchF, kScratchF, 4));
    b_.emit(aisa::make_alu(aisa::alu::IADD, kScratchE, kScratchE, kScratchF));
    for (int t = 0; t < 2; ++t) {
        if (integer) {
            b_.emit(aisa::make_mov_imm(20, 0));
            for (int i = 0; i < 4; ++i) {
                b_.emit(aisa::make_lds(kScratchF, kScratchE,
                                       b + t * 32 + i * 4));
                if (i)
                    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchF,
                                               kScratchF, 8 * i));
                b_.emit(aisa::make_alu(aisa::alu::OR, 20, 20, kScratchF));
            }
        } else {
            for (int w = 0; w < 2; ++w) {
                b_.emit(aisa::make_mov_imm(20 + w, 0));
                for (int h = 0; h < 2; ++h) {
                    b_.emit(aisa::make_lds(kScratchF, kScratchE,
                                           b + t * 32 + (w * 2 + h) * 4));
                    if (h)
                        b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchF,
                                                   kScratchF, 16));
                    b_.emit(aisa::make_alu(aisa::alu::OR, 20 + w, 20 + w,
                                           kScratchF));
                }
            }
        }
        // Shared 128-bit accesses are outside the bounded G2.10 contract;
        // stage the four C/D words as two little-endian 64-bit pairs.
        b_.emit(aisa::make_lds64(22, kScratchE, c + t * 32));
        b_.emit(aisa::make_lds64(24, kScratchE, c + t * 32 + 8));
        b_.emit(aisa::make_mma(integer ? aisa::mma::M16N8K16
                                       : aisa::mma::M16N8K16_F16,
                               22, 16, 20, 22));
        b_.emit(aisa::make_sts64(kScratchE, 22, dst + t * 32));
        b_.emit(aisa::make_sts64(kScratchE, 24, dst + t * 32 + 8));
    }
    return true;
}

bool Backend::lower_gep(const std::string& lhs, const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() < 3)
        return fail("LLVM backend: malformed getelementptr");
    std::string head = trim(parts[0]);
    {
        if (head.empty())
            return fail("LLVM backend: malformed getelementptr head");
        if (head[0] == '<') {
            const size_t end = head.find('>');
            if (end == std::string::npos)
                return fail("LLVM backend: malformed getelementptr vector "
                            "type");
            head = head.substr(0, end + 1);
        } else {
            const std::vector<std::string> hw = words(head);
            if (hw.size() < 2)
                return fail("LLVM backend: malformed getelementptr head");
            head = hw.back();
        }
    }
    const uint32_t stride_unit = type_size(head);
    if (stride_unit == 0)
        return fail("LLVM backend: unsupported getelementptr element type " +
                    head);
    std::string bty, bv;
    if (!parse_typed(parts[1], &bty, &bv))
        return fail("LLVM backend: malformed getelementptr base");
    Val base;
    if (!resolve(bv, bty, &base)) return false;
    if (base.kind != Val::Ptr)
        return fail("LLVM backend: getelementptr base is not a pointer");
    struct Index {
        std::string ty;
        Val v;
    };
    std::vector<Index> indices;
    int64_t const_delta = 0;
    bool any_dynamic = false;
    for (size_t i = 2; i < parts.size(); ++i) {
        std::string ty, v;
        if (!parse_typed(parts[i], &ty, &v))
            return fail("LLVM backend: malformed getelementptr index");
        Val idx;
        if (!resolve(v, ty, &idx)) return false;
        if (idx.kind == Val::ImmInt) {
            const_delta += idx.imm * static_cast<int64_t>(stride_unit);
            if (base.const_offset + const_delta > (1 << 17) - 1 ||
                base.const_offset + const_delta < -(1 << 17))
                return fail("LLVM backend: constant address offset too large");
            continue;
        }
        if (idx.kind != Val::Reg)
            return fail("LLVM backend: unsupported getelementptr index");
        if (ty == "i64" && idx.nregs != 1 && idx.nregs != 2)
            return fail("LLVM backend: i64 GEP index must be a 32-bit value "
                        "widened to i64 (or its low word)");
        any_dynamic = true;
        indices.push_back({ty, idx});
    }
    if (!any_dynamic && base.reg > 0) {
        // Constant-only GEP: alias the base address pair and carry the byte
        // offset in Val::const_offset.  Every SSA pointer owns its address
        // registers through reg_refs_, so a constant GEP no longer needs a
        // fresh MOV pair (which could exhaust the 23-GPR budget in straight
        // line matrix/buffer code).
        Val out = base;
        out.const_offset = static_cast<int>(base.const_offset + const_delta);
        for (int i = 0; i < out.nregs; ++i) {
            if (out.reg + i < 32) {
                used_regs_[out.reg + i] = true;
                reg_refs_[out.reg + i]++;
            }
        }
        vals_[lhs] = out;
        return true;
    }
    int reg = base.reg;
    int nregs = base.nregs;
    int64_t const_off = base.const_offset + const_delta;
    Val::Space space = base.space;
    // Dynamic GEPs need their own address pair (the index arithmetic updates
    // it in place).  Copy the base (R0-based shared pointers need no copy),
    // unless the base's only remaining use is this GEP and it is not
    // loop-pinned: then this instruction can overwrite the base pair in
    // place, avoiding an extra live address pair under register pressure.
    bool steal_base = false;
    if (!bv.empty() && bv[0] == '%' && base.reg > 0 &&
        !pinned_.count(bv)) {
        auto uit = uses_left_.find(bv);
        if (uit != uses_left_.end() && uit->second == 1) {
            bool exclusive = true;
            for (int i = 0; i < base.nregs; ++i)
                if (base.reg + i >= 32 || reg_refs_[base.reg + i] != 1)
                    exclusive = false;
            steal_base = exclusive;
        }
    }
    if (!steal_base) {
        if (space == Val::Space::Shared) {
            const int dst = alloc_regs(1);
            if (dst < 0) return false;
            b_.emit(aisa::make_mov(dst, reg > 0 ? reg : 0));
            reg = dst;
            nregs = 1;
        } else {
            const int dst = alloc_regs(2);
            if (dst < 0) return false;
            b_.emit(aisa::make_mov(dst, reg));
            b_.emit(aisa::make_mov(dst + 1, reg + 1));
            reg = dst;
            nregs = 2;
        }
    }
    for (const Index& index : indices) {
        const Val& idx = index.v;
        if (space == Val::Space::Shared) {
            if (stride_unit == 1) {
                b_.emit(aisa::make_alu(aisa::alu::IADD, reg, idx.reg, reg));
            } else {
                materialize_int(kScratchA,
                                static_cast<int64_t>(stride_unit));
                aisa::Instr imad = aisa::make_alu(aisa::alu::IMAD, reg,
                                                  idx.reg, kScratchA);
                imad.rc = static_cast<uint8_t>(reg);
                b_.emit(imad);
            }
        } else if (opts_.narrow_addresses &&
                   space != Val::Space::Physical) {
            if (stride_unit != 1) {
                materialize_int(kScratchA,
                                static_cast<int64_t>(stride_unit));
                b_.emit(aisa::make_alu(aisa::alu::IMUL, kScratchA, idx.reg,
                                       kScratchA));
            }
            b_.emit(aisa::make_alu(aisa::alu::IADD, reg,
                                   stride_unit == 1 ? idx.reg : kScratchA,
                                   reg));
        } else {
            // PhysicalStorageBuffer dynamic indexing keeps the full 64-bit
            // pointer pair and uses the existing AISA IMAD.WIDE word even in
            // narrow-address (RTL) mode.
            materialize_int(kScratchA, static_cast<int64_t>(stride_unit));
            b_.emit(aisa::make_imad_wide(reg, idx.reg, kScratchA, reg));
        }
    }
    Val out;
    out.kind = Val::Ptr;
    out.ty = "ptr";
    out.reg = reg;
    out.nregs = nregs;
    out.const_offset = static_cast<int>(const_off);
    out.space = space;
    vals_[lhs] = out;
    if (steal_base) {
        auto vit = vals_.find(bv);
        if (vit != vals_.end()) vit->second.kind = Val::None;
        auto uit = uses_left_.find(bv);
        if (uit != uses_left_.end()) uit->second = 0;
        deferred_release_.erase(bv);
    }
    return true;
}

int Backend::physical_trap_label() {
    if (physical_trap_label_ < 0) physical_trap_label_ = b_.label();
    physical_trap_used_ = true;
    return physical_trap_label_;
}

bool Backend::physical_guard_begin(const Val& p, uint32_t size,
                                   int64_t const_offset, int* reconv) {
    *reconv = -1;
    if (p.space != Val::Space::Physical) return true;
    if (p.reg < 0 || p.nregs < 2 || (p.reg & 1) != 0)
        return fail("LLVM backend: PhysicalStorageBuffer pointer is not an "
                    "aligned register pair");
    const uint32_t align = size ? size : 1;
    if (align > 1 &&
        (static_cast<uint64_t>(const_offset) % align) != 0)
        return fail("LLVM backend: misaligned " + std::to_string(align) +
                    "-byte PhysicalStorageBuffer access (constant offset " +
                    std::to_string(const_offset) +
                    "); BDA accesses must be naturally aligned");
    // Full 64-bit address = pointer pair + constant byte offset (R24/R25).
    b_.emit(aisa::make_mov(kScratchA, p.reg));
    b_.emit(aisa::make_mov(kScratchB, p.reg + 1));
    if (const_offset != 0) {
        materialize_i64(kImplScratch0,
                        static_cast<uint64_t>(const_offset));
        b_.emit(aisa::make_alu(aisa::alu::IADD64, kScratchA, kScratchA,
                               kImplScratch0, aisa::TYP_U32));
    }
    // Live-allocation window from the constant bank (R26/R27 base, R28/R29
    // limit).  A zero limit disables range checking but not alignment checks.
    b_.emit(aisa::make_ldc(kScratchC,
                           static_cast<int32_t>(abi::BDA_VALID_BASE),
                           aisa::TYP_U32));
    b_.emit(aisa::make_ldc(kScratchD,
                           static_cast<int32_t>(abi::BDA_VALID_BASE + 4),
                           aisa::TYP_U32));
    b_.emit(aisa::make_ldc(kScratchE,
                           static_cast<int32_t>(abi::BDA_VALID_LIMIT),
                           aisa::TYP_U32));
    b_.emit(aisa::make_ldc(kScratchF,
                           static_cast<int32_t>(abi::BDA_VALID_LIMIT + 4),
                           aisa::TYP_U32));
    int pred = alloc_pred();
    if (pred < 0) return false;
    b_.emit(aisa::make_alu(aisa::alu::OR, kImplScratch0, kScratchE,
                           kScratchF, aisa::TYP_U32));
    b_.emit(aisa::make_alu_imm(aisa::alu::SETP_EQ, pred, kImplScratch0, 0,
                               aisa::TYP_U32));
    materialize_i64(kImplScratch0, ~uint64_t{0});
    b_.emit(aisa::make_sys_sel64(kScratchE, kImplScratch0, kScratchE, pred));
    materialize_i64(kImplScratch0, 0);
    b_.emit(aisa::make_sys_sel64(kScratchC, kImplScratch0, kScratchC, pred));
    free_pred(pred);
    // Upper bound for the access is limit - size (limit is a byte count).
    materialize_i64(kImplScratch0, size);
    b_.emit(aisa::make_alu(aisa::alu::ISUB64, kScratchE, kScratchE,
                           kImplScratch0, aisa::TYP_U32));
    const int reconv_label = b_.label();
    b_.bssy(reconv_label);
    auto branch_if = [&](uint8_t cmp, int lhs, int rhs) -> bool {
        int pr = alloc_pred();
        if (pr < 0) return false;
        b_.emit(aisa::make_sys_setp64(cmp, pr, lhs, rhs, 1));
        b_.bra_pred(pr, false, physical_trap_label());
        free_pred(pr);
        return true;
    };
    if (!branch_if(aisa::sys::CMP_LT, kScratchA, kScratchC)) return false;
    if (!branch_if(aisa::sys::CMP_GT, kScratchA, kScratchE)) return false;
    if (size > 1) {
        b_.emit(aisa::make_alu_imm(aisa::alu::AND, kImplScratch0, kScratchA,
                                   static_cast<int32_t>(size - 1),
                                   aisa::TYP_U32));
        int pr = alloc_pred();
        if (pr < 0) return false;
        b_.emit(aisa::make_alu_imm(aisa::alu::SETP_NE, pr, kImplScratch0, 0,
                                   aisa::TYP_U32));
        b_.bra_pred(pr, false, physical_trap_label());
        free_pred(pr);
    }
    *reconv = reconv_label;
    return true;
}

void Backend::physical_guard_end(int reconv) {
    if (reconv < 0) return;
    b_.bind(reconv);
    b_.bsync();
}

bool Backend::lower_load(const std::string& lhs, const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() < 2) return fail("LLVM backend: malformed load");
    std::string ty;
    {
        const std::string t = trim(parts[0]);
        if (t.empty()) return fail("LLVM backend: malformed load type");
        if (t[0] == '<') {
            const size_t end = t.find('>');
            if (end == std::string::npos)
                return fail("LLVM backend: malformed vector load type");
            ty = t.substr(0, end + 1);
        } else {
            const std::vector<std::string> tw = words(t);
            if (tw.empty()) return fail("LLVM backend: malformed load type");
            ty = tw.back();
        }
    }
    std::string pty, pv;
    if (!parse_typed(parts[1], &pty, &pv))
        return fail("LLVM backend: malformed load pointer");
    Val p;
    if (!resolve(pv, pty, &p)) return false;
    if (p.kind != Val::Ptr)
        return fail("LLVM backend: load from a non-pointer value");
    if (is_vec4_ty(ty)) {
        // G2.10/G5.xb: <4 x i32>/<4 x float> storage-buffer and bounded
        // PhysicalStorageBuffer loads lower to one naturally 16-byte-aligned
        // LDG.128 into an even four-register window.
        if (p.space == Val::Space::Shared)
            return fail("LLVM backend: 128-bit shared-memory loads are not "
                        "supported (bounded global path only)");
        if (p.space != Val::Space::Global &&
            p.space != Val::Space::Physical)
            return fail("LLVM backend: 128-bit vector loads are only "
                        "supported from global storage buffers");
        if (p.const_offset % 16 != 0)
            return fail("LLVM backend: misaligned 128-bit global load "
                        "(constant offset " +
                        std::to_string(p.const_offset) +
                        " is not 16-byte aligned)");
        int guard = -1;
        if (!physical_guard_begin(p, 16, p.const_offset, &guard))
            return false;
        const int base = p.reg;
        const int coff = p.const_offset;
        // The pointer operand is read by this load and dead afterwards when
        // it has no remaining uses; release its pair so the four-register
        // destination window can reuse the registers.  The AISA read of the
        // base pair completes before the load writes its destination.
        if (uses_left_[pv] == 1) maybe_release(pv);
        const int rd = alloc_vec4();
        if (rd < 0) return false;
        b_.emit(aisa::make_ldg(rd, base, coff, aisa::TYP_128));
        physical_guard_end(guard);
        vals_[lhs] = Val{Val::Reg, ty, rd, 4, 0, 0, 0};
        return true;
    }
    const uint32_t size = type_size(ty);
    if (size == 0 || size > 8)
        return fail("LLVM backend: unsupported load type " + ty);
    int guard = -1;
    if (!physical_guard_begin(p, size, p.const_offset, &guard))
        return false;
    const int nregs = size == 8 ? 2 : 1;
    int rd = alloc_regs(nregs);
    if (rd < 0) return false;
    uint8_t typ = aisa::TYP_U32;
    if (size == 1) typ = aisa::TYP_S8;
    else if (size == 2) typ = aisa::TYP_U16;
    else if (size == 8) typ = aisa::TYP_U64;
    if (p.space == Val::Space::Shared) {
        const int ra = p.reg < 0 ? 0 : p.reg;
        if (size == 8) {
            if (p.const_offset % 8 != 0)
                return fail("LLVM backend: misaligned 64-bit shared-memory "
                            "load (constant offset " +
                            std::to_string(p.const_offset) + ")");
            b_.emit(aisa::make_lds64(rd, ra, p.const_offset));
        } else {
            b_.emit(aisa::make_lds(rd, ra, p.const_offset, typ));
        }
    } else {
        b_.emit(aisa::make_ldg(rd, p.reg, p.const_offset, typ));
    }
    physical_guard_end(guard);
    vals_[lhs] = Val{Val::Reg, ty, rd, nregs, 0, 0, 0};
    return true;
}

bool Backend::vec_source_operand(const std::string& raw,
                                 const std::string& ty, int* reg) {
    const std::string v = trim(raw);
    if (v.empty()) return fail("LLVM backend: empty 128-bit vector operand");
    if (v[0] == '%') {
        Val val;
        if (!resolve(v, ty, &val)) return false;
        if ((val.kind != Val::Reg && val.kind != Val::Ptr) ||
            val.nregs != 4)
            return fail("LLVM backend: 128-bit vector operand is not a "
                        "four-register GPR window");
        if ((val.reg & 1) != 0 || val.reg < 0 || val.reg + 3 > 28)
            return fail("LLVM backend: 128-bit vector operand is not an "
                        "aligned even four-register GPR window");
        *reg = val.reg;
        return true;
    }
    // Constant vector or zeroinitializer/undef/poison: materialise into the
    // even four-register scratch window R24..R27 (kScratchA..kScratchD).
    const int base = kScratchA;
    if (v == "zeroinitializer" || v == "undef" || v == "poison") {
        for (int i = 0; i < 4; ++i) materialize_int(base + i, 0);
        *reg = base;
        return true;
    }
    if (v.front() == '<' && v.back() == '>') {
        const std::string body = trim(v.substr(1, v.size() - 2));
        const std::vector<std::string> elems = split_top(body, ',');
        if (elems.size() != 4)
            return fail("LLVM backend: 128-bit vector constant must have "
                        "four elements");
        const std::string ety = vec4_elem_ty(ty);
        for (int i = 0; i < 4; ++i) {
            const std::string el = trim(elems[i]);
            const size_t sp = el.find(' ');
            if (sp == std::string::npos)
                return fail("LLVM backend: malformed 128-bit vector constant "
                            "element");
            const std::string cty = trim(el.substr(0, sp));
            const std::string cval = trim(el.substr(sp + 1));
            if (cty != ety)
                return fail("LLVM backend: 128-bit vector constant element "
                            "type mismatch");
            Val ev;
            if (!resolve(cval, cty, &ev)) return false;
            if (ev.kind == Val::ImmInt) {
                materialize_int(base + i, ev.imm);
            } else if (ev.kind == Val::ImmFloat) {
                materialize_float(base + i, ev.fimm);
            } else if (ev.kind == Val::Reg) {
                b_.emit(aisa::make_mov(base + i, ev.reg));
            } else {
                return fail("LLVM backend: unsupported 128-bit vector "
                            "constant element");
            }
        }
        *reg = base;
        return true;
    }
    return fail("LLVM backend: 128-bit vector source must be an SSA value "
                "or constant vector");
}

bool Backend::lower_extractelement(const std::string& lhs,
                                   const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() != 2)
        return fail("LLVM backend: malformed extractelement");
    std::string vty, vv, ity, iv;
    if (!parse_typed(parts[0], &vty, &vv) ||
        !parse_typed(parts[1], &ity, &iv))
        return fail("LLVM backend: malformed extractelement operands");
    const bool packed16 = is_vec8_i16_ty(vty);
    if (!is_vec4_ty(vty) && !packed16)
        return fail("LLVM backend: extractelement supports only <4 x i32>, "
                    "<4 x float> and <8 x i16>");
    Val v, idx;
    if (!resolve(vv, vty, &v)) return false;
    if ((v.kind != Val::Reg && v.kind != Val::Ptr) || v.nregs != 4)
        return fail("LLVM backend: extractelement vector is not a "
                    "four-register GPR window");
    const int64_t max_idx = packed16 ? 7 : 3;
    if (!resolve(iv, ity, &idx) || idx.kind != Val::ImmInt ||
        idx.imm < 0 || idx.imm > max_idx)
        return fail("LLVM backend: extractelement index must be constant "
                    "0.." + std::to_string(max_idx));
    if (packed16) {
        const int word = static_cast<int>(idx.imm / 2);
        const bool high = (idx.imm & 1) != 0;
        const int src_reg = v.reg + word;
        if (reg_refs_[src_reg] <= 0)
            return fail("LLVM backend: extractelement component register is "
                        "not live");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        if (high) {
            b_.emit(aisa::make_alu_imm(aisa::alu::SHR, rd, src_reg, 16,
                                       aisa::TYP_U32));
        } else {
            materialize_int(kScratchA, 0xFFFF);
            b_.emit(aisa::make_alu(aisa::alu::AND, rd, src_reg, kScratchA,
                                   aisa::TYP_U32));
        }
        vals_[lhs] = Val{Val::Reg, "i16", rd, 1, 0, 0, 0};
        return true;
    }
    // Alias the component inside the loaded/live vector window instead of
    // copying; the reference count keeps the physical register alive until
    // both the vector value and every extracted component are released.
    const int rd = v.reg + static_cast<int>(idx.imm);
    if (reg_refs_[rd] <= 0)
        return fail("LLVM backend: extractelement component register is "
                    "not live");
    ++reg_refs_[rd];
    used_regs_[rd] = true;
    vals_[lhs] = Val{Val::Reg, vec4_elem_ty(vty), rd, 1, 0, 0, 0};
    return true;
}

bool Backend::lower_insertelement(const std::string& lhs,
                                  const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() != 3)
        return fail("LLVM backend: malformed insertelement");
    std::string vty, vv, ety, ev, ity, iv;
    if (!parse_typed(parts[0], &vty, &vv) ||
        !parse_typed(parts[1], &ety, &ev) ||
        !parse_typed(parts[2], &ity, &iv))
        return fail("LLVM backend: malformed insertelement operands");
    if (!is_vec4_ty(vty))
        return fail("LLVM backend: insertelement supports only <4 x i32> / "
                    "<4 x float>");
    if (ety != vec4_elem_ty(vty))
        return fail("LLVM backend: insertelement element type mismatch");
    Val idx;
    if (!resolve(iv, ity, &idx) || idx.kind != Val::ImmInt ||
        idx.imm < 0 || idx.imm > 3)
        return fail("LLVM backend: insertelement index must be constant 0..3");
    Val elem;
    if (!resolve(ev, ety, &elem)) return false;
    int er = -1;
    if (!reg_of(elem, kScratchE, &er)) return false;
    const bool zero_src =
        vv == "zeroinitializer" || vv == "undef" || vv == "poison";
    const bool literal_src = vv.size() >= 2 && vv.front() == '<' &&
                             vv.back() == '>';
    Val vec;
    if (!zero_src && !literal_src) {
        if (!resolve(vv, vty, &vec)) return false;
        if ((vec.kind != Val::Reg && vec.kind != Val::Ptr) || vec.nregs != 4)
            return fail("LLVM backend: insertelement source is not a "
                        "four-register GPR window");
    }
    // An insert chain (the usual way a stored vector is assembled) can reuse
    // the source window in place when this is the source's final use and no
    // extracted/aliased component still references it.  This keeps register
    // pressure bounded on large vector/matrix shaders.
    bool reuse = false;
    if (!zero_src && !literal_src && !pinned_.count(vv) &&
        uses_left_[vv] == 1) {
        reuse = true;
        for (int i = 0; i < 4; ++i)
            if (reg_refs_[vec.reg + i] != 1) reuse = false;
    }
    int rd = -1;
    if (reuse) {
        rd = vec.reg;
        // Suppress the later release_operands() for the SSA source: the new
        // value now owns the same four-register window.
        uses_left_.erase(vv);
    } else {
        rd = alloc_vec4();
        if (rd < 0) return false;
        if (zero_src) {
            for (int i = 0; i < 4; ++i)
                b_.emit(aisa::make_mov_imm(rd + i, 0));
        } else if (literal_src) {
            const std::string body = trim(vv.substr(1, vv.size() - 2));
            const std::vector<std::string> elems = split_top(body, ',');
            if (elems.size() != 4)
                return fail("LLVM backend: 128-bit vector constant must have "
                            "four elements");
            for (int i = 0; i < 4; ++i) {
                const std::string el = trim(elems[i]);
                const size_t sp = el.find(' ');
                if (sp == std::string::npos)
                    return fail("LLVM backend: malformed 128-bit vector "
                                "constant element");
                const std::string cty = trim(el.substr(0, sp));
                const std::string cval = trim(el.substr(sp + 1));
                if (cty != ety)
                    return fail("LLVM backend: 128-bit vector constant "
                                "element type mismatch");
                Val ev;
                if (!resolve(cval, cty, &ev)) return false;
                if (ev.kind == Val::ImmInt) {
                    materialize_int(rd + i, ev.imm);
                } else if (ev.kind == Val::ImmFloat) {
                    materialize_float(rd + i, ev.fimm);
                } else if (ev.kind == Val::Reg) {
                    b_.emit(aisa::make_mov(rd + i, ev.reg));
                } else {
                    return fail("LLVM backend: unsupported 128-bit vector "
                                "constant element");
                }
            }
        } else {
            for (int i = 0; i < 4; ++i)
                b_.emit(aisa::make_mov(rd + i, vec.reg + i));
        }
    }
    b_.emit(aisa::make_mov(rd + static_cast<int>(idx.imm), er));
    vals_[lhs] = Val{Val::Reg, vty, rd, 4, 0, 0, 0};
    return true;
}

bool Backend::lower_store(const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() < 2) return fail("LLVM backend: malformed store");
    std::string ty, v;
    if (!parse_typed(parts[0], &ty, &v))
        return fail("LLVM backend: malformed store value");
    std::string pty, pv;
    if (!parse_typed(parts[1], &pty, &pv))
        return fail("LLVM backend: malformed store pointer");
    Val p;
    if (!resolve(pv, pty, &p)) return false;
    if (p.kind != Val::Ptr)
        return fail("LLVM backend: store to a non-pointer value");
    if (is_vec4_ty(ty)) {
        if (p.space == Val::Space::Shared)
            return fail("LLVM backend: 128-bit shared-memory stores are not "
                        "supported (bounded global path only)");
        if (p.space != Val::Space::Global &&
            p.space != Val::Space::Physical)
            return fail("LLVM backend: 128-bit vector stores are only "
                        "supported to global storage buffers");
        if (p.const_offset % 16 != 0)
            return fail("LLVM backend: misaligned 128-bit global store "
                        "(constant offset " +
                        std::to_string(p.const_offset) +
                        " is not 16-byte aligned)");
        int guard = -1;
        if (!physical_guard_begin(p, 16, p.const_offset, &guard))
            return false;
        int vr = -1;
        if (!vec_source_operand(v, ty, &vr)) return false;
        b_.emit(aisa::make_stg(p.reg, vr, p.const_offset, aisa::TYP_128));
        physical_guard_end(guard);
        return true;
    }
    Val val;
    if (!resolve(v, ty, &val)) return false;
    if (val.kind == Val::Ptr)
        return fail("LLVM backend: storing pointers is not supported");
    const uint32_t size = type_size(ty);
    if (size == 0 || size > 8)
        return fail("LLVM backend: unsupported store type " + ty);
    int guard = -1;
    if (!physical_guard_begin(p, size, p.const_offset, &guard))
        return false;
    int vr = -1;
    if (size == 8) {
        // A 64-bit store consumes an aligned GPR pair; use reg_pair_of so an
        // immediate/constant is materialised into both words and a stale
        // single-word constant can never be emitted as a pair source.
        if (!reg_pair_of(val, kScratchA, &vr)) return false;
    } else {
        if (!reg_of(val, kScratchA, &vr)) return false;
    }
    uint8_t typ = aisa::TYP_U32;
    if (size == 1) typ = aisa::TYP_U8;
    else if (size == 2) typ = aisa::TYP_U16;
    else if (size == 8) typ = aisa::TYP_U64;
    if (p.space == Val::Space::Shared) {
        const int ra = p.reg < 0 ? 0 : p.reg;
        if (size == 8) {
            if (p.const_offset % 8 != 0)
                return fail("LLVM backend: misaligned 64-bit shared-memory "
                            "store (constant offset " +
                            std::to_string(p.const_offset) + ")");
            b_.emit(aisa::make_sts64(ra, vr, p.const_offset));
        } else {
            b_.emit(aisa::make_sts(ra, vr, p.const_offset, typ));
        }
    } else {
        b_.emit(aisa::make_stg(p.reg, vr, p.const_offset, typ));
    }
    physical_guard_end(guard);
    return true;
}

bool Backend::prepare_phi(const std::string& lhs, const std::string& rest,
                          const std::string& block) {
    if (phis_by_result_.count(lhs)) return true;
    const size_t first_bracket = rest.find('[');
    if (first_bracket == std::string::npos)
        return fail("LLVM backend: malformed phi");
    const std::vector<std::string> head =
        words(rest.substr(0, first_bracket));
    if (head.empty()) return fail("LLVM backend: malformed phi type");
    const std::string ty = head.back();
    if (ty == "ptr") {
        // Generic BDA pointer graphs use opaque 64-bit pointer pairs in the
        // bounded PhysicalStorageBuffer subset.  The pair is carried like an
        // i64 phi; uses remain guarded by the BDA validation guard.
    } else if (ty != "i32" && ty != "i64" && ty != "float" &&
               ty != "i1" && ty != "i8" && ty != "i16") {
        return fail("LLVM backend: unsupported phi type " + ty);
    }
    Phi phi;
    phi.name = lhs;
    phi.ty = ty;
    const int nregs = (ty == "i64" || ty == "ptr") ? 2 : 1;
    phi.nregs = nregs;
    // Register allocation for a phi is lazy: eager allocation of every phi in
    // a long chained-merge shader (for example generated subgroup sweeps with
    // 32 sequential selection joins) exhausts the 23-GPR SSA pool even though
    // only a couple of phi values are live at once.  The destination register
    // is allocated on the first incoming edge copy or at block entry; phis
    // that can be re-entered from a later-emitted predecessor (loop headers
    // and other back edges) stay pinned for their whole lifetime.
    phi.reg = -1;
    size_t pos = first_bracket;
    while (pos < rest.size()) {
        const size_t open = rest.find('[', pos);
        if (open == std::string::npos) break;
        const size_t close = rest.find(']', open + 1);
        if (close == std::string::npos)
            return fail("LLVM backend: malformed phi incoming value");
        const std::string p = rest.substr(open + 1, close - open - 1);
        const std::vector<std::string> f = split_top(p, ',');
        if (f.size() != 2) return fail("LLVM backend: malformed phi edge");
        std::string pred = trim(f[1]);
        if (!pred.empty() && pred[0] == '%') pred = pred.substr(1);
        phi.incoming.push_back({trim(f[0]), pred});
        pos = close + 1;
    }
    {
        int last_pred = -1;
        for (const auto& e : phi.incoming) {
            auto pit = block_ix_.find(e.second);
            if (pit != block_ix_.end() && pit->second > last_pred)
                last_pred = pit->second;
        }
        if (last_pred >= 0) phi_last_pred_[lhs] = last_pred;
    }
    phis_by_result_[lhs] = phi;
    phi_block_[lhs] = block;
    block_phis_[block].push_back(lhs);
    // If any incoming edge comes from a block emitted after this phi block
    // (a loop back edge or an out-of-order predecessor), the phi destination
    // must stay live for the whole function.
    auto bit = block_ix_.find(block);
    for (const auto& e : phi.incoming) {
        auto pit = block_ix_.find(e.second);
        if (bit == block_ix_.end() || pit == block_ix_.end() ||
            pit->second >= bit->second)
            pinned_.insert(lhs);
    }
    return true;
}

int Backend::ensure_phi_reg(Phi& phi) {
    if (phi.reg >= 0) return phi.reg;
    auto ait = phi_alias_.find(phi.name);
    if (ait != phi_alias_.end()) {
        auto hit = phis_by_result_.find(ait->second);
        if (hit == phis_by_result_.end()) return -1;
        const int hreg = ensure_phi_reg(hit->second);
        if (hreg < 0) return -1;
        phi.reg = hreg;
        for (int i = 0; i < phi.nregs; ++i) {
            if (hreg + i < 32) reg_refs_[hreg + i]++;
        }
        if (phi.ty == "ptr") {
            vals_[phi.name] = Val{Val::Ptr, "ptr", hreg, phi.nregs, 0, 0, 0,
                                  Val::Space::Physical};
        } else {
            vals_[phi.name] = Val{Val::Reg, phi.ty, hreg, phi.nregs, 0, 0, 0};
        }
        return hreg;
    }
    int reg = try_alloc_regs(phi.nregs);
    if (reg < 0 && phi.nregs == 1 && phi.ty != "ptr" &&
        !pinned_.count(phi.name)) {
        // Pressure fallback for scalar merge phis: when an incoming SSA value
        // is consumed exclusively by this phi (no non-phi uses and no other
        // phi result), share its register as the phi destination.  On the
        // edge carrying that value the copy is a no-op; on the other edges
        // the branch-local copy overwrites a value no longer needed there.
        std::string best;
        int best_count = 0;
        for (const auto& e : phi.incoming) {
            const std::string& src = e.first;
            if (src.empty() || src[0] != '%') continue;
            auto uit = phi_operand_users_.find(src);
            if (uit == phi_operand_users_.end() ||
                uit->second.size() != 1 || !uit->second.count(phi.name))
                continue;
            auto nit = nonphi_uses_.find(src);
            if (nit != nonphi_uses_.end() && nit->second != 0) continue;
            if (phis_by_result_.count(src)) continue;
            auto vit = vals_.find(src);
            if (vit == vals_.end() || vit->second.kind != Val::Reg ||
                vit->second.nregs != 1)
                continue;
            int count = 0;
            for (const auto& in : phi.incoming)
                if (in.first == src) ++count;
            if (count > best_count) {
                best = src;
                best_count = count;
            }
        }
        if (!best.empty()) {
            reg = vals_[best].reg;
            used_regs_[reg] = true;
            reg_refs_[reg]++;
        }
    }
    if (reg < 0) reg = alloc_regs(phi.nregs);
    if (reg < 0) return -1;
    phi.reg = reg;
    if (phi.ty == "ptr") {
        vals_[phi.name] = Val{Val::Ptr, "ptr", reg, phi.nregs, 0, 0, 0,
                              Val::Space::Physical};
    } else {
        vals_[phi.name] = Val{Val::Reg, phi.ty, reg, phi.nregs, 0, 0, 0};
    }
    return reg;
}

bool Backend::lower_phi(const std::string& lhs, const std::string& rest) {
    (void)rest;
    auto pit = phis_by_result_.find(lhs);
    if (pit != phis_by_result_.end() && pit->second.reg < 0)
        return ensure_phi_reg(pit->second) >= 0;
    return true;
}


}  // namespace ir_detail
}  // namespace llvm_backend
}  // namespace aurora
