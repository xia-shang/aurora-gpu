// Minimal LLVM IR -> AISA v1 backend for the G2 bring-up path.
//
// The input is the textual IR emitted by spirv_to_llvm.cpp after LLVM `opt`
// has run mem2reg/instcombine/simplifycfg.  It implements the subset of LLVM
// IR that survives that pipeline for the supported kernels:
//
//   * i1/i32/i64 scalar values, float values
//   * add/sub/mul/and/or/xor/shl/lshr/ashr, fadd/fsub/fmul/fdiv/fneg
//   * icmp/fcmp producing predicates, br/br i1, phi, ret, select (via pred
//     moves), getelementptr, load/store
//   * the Aurora intrinsics emitted by the front-end:
//       @aurora.global_id_{x,y,z}, local_id_*, workgroup_id_*,
//       num_workgroups_*, @aurora.push_{i32,f32}, @aurora.buffer
//
// Register allocation is intentionally trivial (one AISA GPR/pair per SSA
// value, no reuse); the cap is enforced with a diagnostic.  This is the
// documented G2.4 limitation, not a hidden failure.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "aurora/aisa.hpp"
#include "aurora/backend.hpp"
#include "llvm_backend.hpp"

namespace aurora {
namespace llvm_backend {
namespace {

constexpr int kValueRegEnd = 28;   // R0..R27 for SSA values
constexpr int kConstScratch = 28;  // R28 constant materialisation
constexpr int kTempScratch = 29;   // R29 helper scratch
constexpr int kImplScratch0 = 30;  // R30/R31 global-id scratch
constexpr int kImplScratch1 = 31;

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<std::string> split_top(const std::string& s, char delim) {
    std::vector<std::string> out;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(' || c == '[' || c == '<' || c == '{') ++depth;
        else if (c == ')' || c == ']' || c == '>' || c == '}') --depth;
        else if (c == delim && depth == 0) {
            out.push_back(trim(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    out.push_back(trim(s.substr(start)));
    return out;
}

std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream is(s);
    std::string w;
    while (is >> w) out.push_back(w);
    return out;
}

uint32_t type_size(const std::string& ty) {
    if (ty == "i1" || ty == "i8") return 1;
    if (ty == "i16" || ty == "half") return 2;
    if (ty == "i32" || ty == "float") return 4;
    if (ty == "i64" || ty == "double" || ty == "ptr") return 8;
    return 0;
}

struct Val {
    enum Kind { None, Reg, Pred, ImmInt, ImmFloat, Ptr } kind = None;
    std::string ty;
    int reg = -1;
    int nregs = 1;
    int64_t imm = 0;
    double fimm = 0;
    int const_offset = 0;  // pointers only
    bool is_ptr() const { return kind == Ptr; }
};

class Backend {
public:
    Backend(const CompileOptions& options, std::string* error)
        : opts_(options), error_(error) {}

    bool run(const std::string& ir, std::vector<uint64_t>* code,
             std::string* listing);

private:
    bool collect_phis(const std::string& ir);
    bool prepare_phi(const std::string& lhs, const std::string& rest,
                     const std::string& block);
    bool parse_and_lower(const std::string& ir);
    bool lower_line(const std::string& line);
    bool lower_instr(const std::string& lhs, const std::string& text);
    bool lower_binary(const std::string& lhs, const std::string& op,
                      const std::string& rest);
    bool lower_icmp(const std::string& lhs, const std::string& rest);
    bool lower_fcmp(const std::string& lhs, const std::string& rest);
    bool lower_convert(const std::string& lhs, const std::string& op,
                       const std::string& rest);
    bool lower_call(const std::string& lhs, const std::string& rest);
    bool lower_gep(const std::string& lhs, const std::string& rest);
    bool lower_load(const std::string& lhs, const std::string& rest);
    bool lower_store(const std::string& rest);
    bool lower_phi(const std::string& lhs, const std::string& rest);
    bool lower_branch(const std::string& rest);
    bool lower_select(const std::string& lhs, const std::string& rest);
    bool lower_ret(const std::string& rest);
    bool emit_edges(const std::string& pred, const std::string& succ);
    bool parse_typed(const std::string& part, std::string* ty,
                     std::string* value) const;
    bool resolve(const std::string& value, const std::string& ty, Val* out);
    bool reg_of(const Val& v, int scratch, int* reg);
    void materialize_int(int rd, int64_t v);
    void materialize_float(int rd, double f);
    int alloc_regs(int n);
    int alloc_pred();
    int label_for(const std::string& name);
    bool fail(const std::string& msg);

    struct Phi {
        std::string name;
        std::string ty;
        int reg = -1;
        std::vector<std::pair<std::string, std::string>> incoming;  // value,pred
    };

    CompileOptions opts_;
    std::string* error_ = nullptr;
    std::map<std::string, Val> vals_;
    std::map<std::string, Phi> phis_by_result_;
    std::map<std::string, std::vector<std::string>> block_phis_;
    std::map<std::string, int> labels_;
    std::string current_block_;
    aisa::Builder b_;
    // R0 is hardwired to zero in AISA (docs/01-isa.md); start at R1.
    int next_reg_ = 1;
    int next_pred_ = 0;
    bool any_error_ = false;
};

bool Backend::fail(const std::string& msg) {
    if (!any_error_) {
        any_error_ = true;
        if (error_) *error_ = msg;
    }
    return false;
}

int Backend::alloc_regs(int n) {
    if (n == 2) next_reg_ = (next_reg_ + 1) & ~1;
    const int r = next_reg_;
    next_reg_ += n;
    if (next_reg_ > kValueRegEnd) {
        fail("LLVM backend: register pressure exceeds the bring-up limit of " +
             std::to_string(kValueRegEnd) +
             " GPRs (no register allocator yet; see docs/12-llvm-compiler.md)");
        return -1;
    }
    return r;
}

int Backend::alloc_pred() {
    if (next_pred_ >= aisa::NUM_PREDICATES) {
        fail("LLVM backend: predicate pressure exceeds 8 predicates");
        return -1;
    }
    return next_pred_++;
}

int Backend::label_for(const std::string& name) {
    auto it = labels_.find(name);
    if (it != labels_.end()) return it->second;
    const int id = b_.label();
    labels_[name] = id;
    return id;
}

bool Backend::parse_typed(const std::string& part, std::string* ty,
                          std::string* value) const {
    const std::vector<std::string> w = words(part);
    if (w.empty()) return false;
    if (w.size() == 1) {
        *ty = "";
        *value = w[0];
        return true;
    }
    *ty = w[0];
    *value = w[1];
    return true;
}

bool Backend::resolve(const std::string& value, const std::string& ty,
                      Val* out) {
    const std::string v = trim(value);
    if (v.empty()) return fail("LLVM backend: empty operand");
    if (v[0] == '%') {
        auto it = vals_.find(v);
        if (it == vals_.end())
            return fail("LLVM backend: use of undefined SSA value " + v);
        *out = it->second;
        return true;
    }
    if (v == "undef" || v == "poison" || v == "null") {
        out->kind = Val::ImmInt;
        out->ty = ty;
        out->imm = 0;
        return true;
    }
    if (v == "true" || v == "false") {
        out->kind = Val::ImmInt;
        out->ty = "i1";
        out->imm = v == "true" ? 1 : 0;
        return true;
    }
    if (ty == "float" || ty == "double" || v.find('.') != std::string::npos ||
        v.find('e') != std::string::npos || v.find('E') != std::string::npos) {
        double d = 0;
        if (v.rfind("0x", 0) == 0 || v.rfind("0X", 0) == 0) {
            uint64_t bits = std::strtoull(v.c_str() + 2, nullptr, 16);
            if (v.size() > 10) {
                std::memcpy(&d, &bits, sizeof d);
            } else {
                uint32_t bits32 = static_cast<uint32_t>(bits);
                float f;
                std::memcpy(&f, &bits32, 4);
                d = f;
            }
        } else {
            d = std::strtod(v.c_str(), nullptr);
        }
        out->kind = Val::ImmFloat;
        out->ty = ty.empty() ? "float" : ty;
        out->fimm = d;
        return true;
    }
    char* end = nullptr;
    const long long s = std::strtoll(v.c_str(), &end, 0);
    unsigned long long u = 0;
    if (end && *end == '\0') {
        u = static_cast<unsigned long long>(s);
    } else {
        u = std::strtoull(v.c_str(), &end, 0);
    }
    out->kind = Val::ImmInt;
    out->ty = ty;
    out->imm = static_cast<int64_t>(u);
    return true;
}

void Backend::materialize_int(int rd, int64_t v) {
    const int64_t lo = -(1LL << 17), hi = (1LL << 17) - 1;
    if (v >= lo && v <= hi) {
        b_.emit(aisa::make_mov_imm(rd, static_cast<int32_t>(v)));
        return;
    }
    const uint32_t u = static_cast<uint32_t>(v);
    b_.emit(aisa::make_mov_imm(rd, static_cast<int32_t>((u >> 16) & 0xFFFF)));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, rd, rd, 16));
    // R31 is not part of the value range and is only briefly used by
    // @aurora.global_id_*; it is the low-half scratch here so materialising
    // into R28/R29 cannot clobber the destination.
    b_.emit(aisa::make_mov_imm(kImplScratch1,
                               static_cast<int32_t>(u & 0xFFFF)));
    b_.emit(aisa::make_alu(aisa::alu::OR, rd, rd, kImplScratch1));
}

void Backend::materialize_float(int rd, double f) {
    const float f32 = static_cast<float>(f);
    uint32_t bits = 0;
    std::memcpy(&bits, &f32, 4);
    if (bits == 0) {
        b_.emit(aisa::make_mov_imm(rd, 0));
        return;
    }
    materialize_int(rd, static_cast<int64_t>(bits));
}

bool Backend::reg_of(const Val& v, int scratch, int* reg) {
    switch (v.kind) {
        case Val::Reg:
        case Val::Ptr:
            *reg = v.reg;
            return true;
        case Val::Pred:
            return fail("LLVM backend: predicate used as a register operand");
        case Val::ImmInt:
            if (scratch < 0) return fail("LLVM backend: no scratch register");
            materialize_int(scratch, v.imm);
            *reg = scratch;
            return true;
        case Val::ImmFloat:
            if (scratch < 0) return fail("LLVM backend: no scratch register");
            materialize_float(scratch, v.fimm);
            *reg = scratch;
            return true;
        default:
            return fail("LLVM backend: operand has no value");
    }
}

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
    // The second operand often has no type prefix.
    std::string bty = ty;
    std::string bval = parts[1];
    {
        std::string t2, v2;
        if (parse_typed(parts[1], &t2, &v2) && !t2.empty()) bty = t2;
    }
    (void)bty;
    Val a, b;
    if (!resolve(av, ty, &a) || !resolve(bval, ty, &b)) return false;
    if (ty == "i64")
        return fail("LLVM backend: 64-bit integer arithmetic is not supported "
                    "(only 32-bit values and GEP indices)");
    if (!lhs.empty()) {
        if (!(lhs[0] == '%')) return fail("LLVM backend: bad result name");
    }
    int rd = alloc_regs(1);
    if (rd < 0) return false;
    if (op == "fadd" || op == "fsub" || op == "fmul" || op == "fdiv") {
        int ra = -1, rb = -1;
        if (!reg_of(a, kConstScratch, &ra) ||
            !reg_of(b, kTempScratch, &rb))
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
        if (a.kind == Val::ImmInt && b.kind != Val::ImmInt) {
            materialize_int(kConstScratch, a.imm);
            a.kind = Val::Reg;
            a.reg = kConstScratch;
        }
        int ra = -1, rb = -1;
        if (!reg_of(a, kConstScratch, &ra)) return false;
        if (b.kind == Val::ImmInt) {
            // Immediate-form ALU only has an 18-bit signed payload.
            if (b.imm >= -(1LL << 17) && b.imm <= ((1LL << 17) - 1)) {
                b_.emit(aisa::make_alu_imm(aop, rd, ra,
                                           static_cast<int32_t>(b.imm),
                                           ty == "i64" ? aisa::TYP_U64
                                                       : aisa::TYP_U32));
                vals_[lhs] = Val{Val::Reg, ty, rd, 1, 0, 0, 0};
                return true;
            }
        }
        if (!reg_of(b, kTempScratch, &rb)) return false;
        b_.emit(aisa::make_alu(aop, rd, ra, rb,
                               ty == "i64" ? aisa::TYP_U64 : aisa::TYP_U32));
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
    if (ty == "i64")
        return fail("LLVM backend: 64-bit integer comparisons are not "
                    "supported");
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
    const uint8_t typ = uns ? aisa::TYP_U32 : aisa::TYP_S32;
    int pred_no = alloc_pred();
    if (pred_no < 0) return false;
    int ra = -1, rb = -1;
    if (!reg_of(a, kConstScratch, &ra) || !reg_of(b, kTempScratch, &rb))
        return false;
    b_.emit(aisa::make_alu(aop, pred_no, ra, rb, typ));
    vals_[lhs] = Val{Val::Pred, "i1", pred_no, 1, 0, 0, 0};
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
    uint8_t aop = aisa::fp::FSETP_EQ;
    if (pred == "oeq" || pred == "ueq") aop = aisa::fp::FSETP_EQ;
    else if (pred == "one" || pred == "une") aop = aisa::fp::FSETP_NE;
    else if (pred == "olt" || pred == "ult") aop = aisa::fp::FSETP_LT;
    else if (pred == "ole" || pred == "ule") aop = aisa::fp::FSETP_LE;
    else if (pred == "ogt" || pred == "ugt") aop = aisa::fp::FSETP_GT;
    else if (pred == "oge" || pred == "uge") aop = aisa::fp::FSETP_GE;
    else return fail("LLVM backend: unsupported fcmp predicate " + pred);
    int pred_no = alloc_pred();
    if (pred_no < 0) return false;
    int ra = -1, rb = -1;
    if (!reg_of(a, kConstScratch, &ra) || !reg_of(b, kTempScratch, &rb))
        return false;
    b_.emit(aisa::make_fsetp(aop, pred_no, ra, rb));
    vals_[lhs] = Val{Val::Pred, "i1", pred_no, 1, 0, 0, 0};
    return true;
}

bool Backend::lower_convert(const std::string& lhs, const std::string& op,
                            const std::string& rest) {
    // sext/zext/trunc i32 %v to i64
    const size_t to_pos = rest.find(" to ");
    if (to_pos == std::string::npos)
        return fail("LLVM backend: malformed " + op);
    const std::string from_part = trim(rest.substr(0, to_pos));
    const std::string to_ty = trim(rest.substr(to_pos + 4));
    const std::vector<std::string> fw = words(from_part);
    if (fw.size() < 2) return fail("LLVM backend: malformed " + op);
    const std::string from_ty = fw[0];
    Val v;
    if (!resolve(fw[1], from_ty, &v)) return false;
    if (op == "bitcast") {
        if (type_size(from_ty) != type_size(to_ty))
            return fail("LLVM backend: bitcast between different sizes");
        int rd = alloc_regs(type_size(to_ty) == 8 ? 2 : 1);
        if (rd < 0) return false;
        if (type_size(to_ty) == 8) {
            int ra = -1;
            if (!reg_of(v, kConstScratch, &ra)) return false;
            b_.emit(aisa::make_mov(rd, ra));
            b_.emit(aisa::make_mov(rd + 1, ra + 1));
        } else {
            int ra = -1;
            if (!reg_of(v, kConstScratch, &ra)) return false;
            b_.emit(aisa::make_mov(rd, ra));
        }
        vals_[lhs] = Val{Val::Reg, to_ty, rd,
                         type_size(to_ty) == 8 ? 2 : 1, 0, 0, 0};
        return true;
    }
    if (from_ty == "i32" && to_ty == "i64") {
        if (op != "sext" && op != "zext")
            return fail("LLVM backend: only sext/zext i32->i64 are supported");
        int ra = -1;
        if (!reg_of(v, kConstScratch, &ra)) return false;
        // Only the low word is materialised: the documented use of a
        // sign-extended index is a GEP, whose element index must fit in
        // signed 32 bits.  A 64-bit arithmetic consumer is rejected rather
        // than silently using a stale high word.
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_mov(rd, ra));
        vals_[lhs] = Val{Val::Reg, "i64", rd, 1, 0, 0, 0};
        return true;
    }
    if (from_ty == "i64" && to_ty == "i32") {
        if (op != "trunc")
            return fail("LLVM backend: only trunc i64->i32 is supported");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        int ra = -1;
        if (!reg_of(v, kConstScratch, &ra)) return false;
        b_.emit(aisa::make_mov(rd, ra));
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }
    return fail("LLVM backend: conversion '" + op + "' from " + from_ty +
                " to " + to_ty + " is not supported");
}

bool Backend::lower_call(const std::string& lhs, const std::string& rest) {
    // `call i32 @aurora.global_id_x()`
    const size_t lp = rest.find('(');
    const size_t rp = rest.rfind(')');
    if (lp == std::string::npos || rp == std::string::npos || rp < lp)
        return fail("LLVM backend: malformed call");
    const std::vector<std::string> head = words(rest.substr(0, lp));
    if (head.size() < 3) return fail("LLVM backend: malformed call head");
    const std::string ret_ty = head[1];
    const std::string name = head[2];
    const std::vector<std::string> args =
        split_top(rest.substr(lp + 1, rp - lp - 1), ',');

    auto int_arg = [&](size_t i, int64_t* out) -> bool {
        if (i >= args.size()) return fail("LLVM backend: missing call argument");
        std::string ty, v;
        if (!parse_typed(args[i], &ty, &v))
            return fail("LLVM backend: malformed call argument");
        Val val;
        if (!resolve(v, ty, &val)) return false;
        if (val.kind != Val::ImmInt)
            return fail("LLVM backend: intrinsic argument must be a constant");
        *out = val.imm;
        return true;
    };

    if (name == "@aurora.global_id_x" || name == "@aurora.global_id_y" ||
        name == "@aurora.global_id_z") {
        const int comp = name == "@aurora.global_id_x"   ? 0
                         : name == "@aurora.global_id_y" ? 1
                                                         : 2;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_s2r(rd, aisa::SR_TID_X + comp));
        b_.emit(aisa::make_s2r(kImplScratch0, aisa::SR_NTID_X + comp));
        b_.emit(aisa::make_s2r(kImplScratch1, aisa::SR_CTAID_X + comp));
        aisa::Instr imad = aisa::make_alu(aisa::alu::IMAD, rd, kImplScratch1,
                                          kImplScratch0);
        imad.rc = static_cast<uint8_t>(rd);
        b_.emit(imad);
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.local_id_x" || name == "@aurora.workgroup_id_x" ||
        name == "@aurora.num_workgroups_x" || name == "@aurora.local_id_y" ||
        name == "@aurora.workgroup_id_y" || name == "@aurora.num_workgroups_y" ||
        name == "@aurora.local_id_z" || name == "@aurora.workgroup_id_z" ||
        name == "@aurora.num_workgroups_z") {
        const bool local = name.find("local_id") != std::string::npos;
        const bool num = name.find("num_workgroups") != std::string::npos;
        const int comp = name.back() == 'x' ? 0 : (name.back() == 'y' ? 1 : 2);
        const uint32_t sr = local ? (aisa::SR_TID_X + comp)
                                  : (num ? (aisa::SR_NCTAID_X + comp)
                                         : (aisa::SR_CTAID_X + comp));
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_s2r(rd, sr));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.push_i32" || name == "@aurora.push_f32") {
        int64_t off = 0;
        if (!int_arg(0, &off)) return false;
        if (off < 0 || off > 0x800) {
            return fail("LLVM backend: push-constant offset out of range");
        }
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(
            rd, static_cast<int32_t>(abi::PUSH_CONSTANT + off),
            aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.buffer") {
        int64_t slot = 0;
        if (!int_arg(0, &slot)) return false;
        if (slot < 0 || slot + 8 > 0x800)
            return fail("LLVM backend: descriptor slot out of range");
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(rd, static_cast<int32_t>(slot), aisa::TYP_U32));
        b_.emit(aisa::make_ldc(rd + 1, static_cast<int32_t>(slot + 4),
                               aisa::TYP_U32));
        Val v;
        v.kind = Val::Ptr;
        v.ty = "ptr";
        v.reg = rd;
        v.nregs = 2;
        vals_[lhs] = v;
        return true;
    }
    return fail("LLVM backend: unknown intrinsic '" + name + "'");
}

bool Backend::lower_gep(const std::string& lhs, const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() < 3)
        return fail("LLVM backend: malformed getelementptr");
    std::string head = parts[0];
    {
        const std::vector<std::string> hw = words(head);
        if (hw.size() < 2)
            return fail("LLVM backend: malformed getelementptr head");
        head = hw.back();  // source element type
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
        return fail("LLVM backend: getelementptr base is not a buffer pointer");
    int reg = base.reg;
    int64_t const_off = base.const_offset;
    for (size_t i = 2; i < parts.size(); ++i) {
        std::string ty, v;
        if (!parse_typed(parts[i], &ty, &v))
            return fail("LLVM backend: malformed getelementptr index");
        Val idx;
        if (!resolve(v, ty, &idx)) return false;
        if (idx.kind == Val::ImmInt) {
            const int64_t bytes = idx.imm * static_cast<int64_t>(stride_unit);
            const_off += bytes;
            if (const_off > (1 << 17) - 1 || const_off < -(1 << 17))
                return fail("LLVM backend: constant address offset too large");
            continue;
        }
        if (idx.kind != Val::Reg)
            return fail("LLVM backend: unsupported getelementptr index");
        // instcombine canonicalises GEP indices to i64; the value is a
        // sign-extended i32 from the front-end, so the low word is the
        // 32-bit element index AISA's IMAD.WIDE consumes.  Indices are
        // documented to fit in signed 32 bits.
        if (ty == "i64" && idx.nregs != 1)
            return fail("LLVM backend: i64 GEP index must be the low word of "
                        "a sext/zext i32 value");
        if (opts_.narrow_addresses) {
            const int dst = alloc_regs(2);
            if (dst < 0) return false;
            b_.emit(aisa::make_mov(dst, reg));
            b_.emit(aisa::make_mov(dst + 1, reg + 1));
            if (stride_unit == 1) {
                b_.emit(aisa::make_alu(aisa::alu::IADD, dst, idx.reg, dst));
            } else {
                b_.emit(aisa::make_alu_imm(aisa::alu::IMUL, kTempScratch,
                                           idx.reg,
                                           static_cast<int32_t>(stride_unit)));
                b_.emit(
                    aisa::make_alu(aisa::alu::IADD, dst, kTempScratch, dst));
            }
            reg = dst;
        } else {
            // SSA address pairs are immutable: materialise a fresh pair for
            // each dynamic index so a buffer base used in a loop is not
            // advanced in place.
            const int dst = alloc_regs(2);
            if (dst < 0) return false;
            materialize_int(kConstScratch,
                            static_cast<int64_t>(stride_unit));
            b_.emit(aisa::make_imad_wide(dst, idx.reg, kConstScratch, reg));
            reg = dst;
        }
    }
    Val out;
    out.kind = Val::Ptr;
    out.ty = "ptr";
    out.reg = reg;
    out.nregs = 2;
    out.const_offset = static_cast<int>(const_off);
    vals_[lhs] = out;
    return true;
}

bool Backend::lower_load(const std::string& lhs, const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() < 2) return fail("LLVM backend: malformed load");
    const std::vector<std::string> tw = words(parts[0]);
    if (tw.empty()) return fail("LLVM backend: malformed load type");
    const std::string ty = tw.back();
    std::string pty, pv;
    if (!parse_typed(parts[1], &pty, &pv))
        return fail("LLVM backend: malformed load pointer");
    Val p;
    if (!resolve(pv, pty, &p)) return false;
    if (p.kind != Val::Ptr)
        return fail("LLVM backend: load from a non-pointer value");
    const uint32_t size = type_size(ty);
    if (size == 0 || size > 8)
        return fail("LLVM backend: unsupported load type " + ty);
    const int nregs = size == 8 ? 2 : 1;
    int rd = alloc_regs(nregs);
    if (rd < 0) return false;
    b_.emit(aisa::make_ldg(rd, p.reg, p.const_offset,
                           size == 8 ? aisa::TYP_U64 : aisa::TYP_U32));
    vals_[lhs] = Val{Val::Reg, ty, rd, nregs, 0, 0, 0};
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
    Val val, p;
    if (!resolve(v, ty, &val) || !resolve(pv, pty, &p)) return false;
    if (p.kind != Val::Ptr)
        return fail("LLVM backend: store to a non-pointer value");
    if (val.kind == Val::Ptr)
        return fail("LLVM backend: storing pointers is not supported");
    const uint32_t size = type_size(ty);
    if (size == 0 || size > 8)
        return fail("LLVM backend: unsupported store type " + ty);
    int vr = -1;
    if (!reg_of(val, kConstScratch, &vr)) return false;
    b_.emit(aisa::make_stg(p.reg, vr, p.const_offset,
                           size == 8 ? aisa::TYP_U64 : aisa::TYP_U32));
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
    Phi phi;
    phi.name = lhs;
    phi.ty = ty;
    phi.reg = alloc_regs(1);
    if (phi.reg < 0) return false;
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
    phis_by_result_[lhs] = phi;
    block_phis_[block].push_back(lhs);
    vals_[lhs] = Val{Val::Reg, ty, phi.reg, 1, 0, 0, 0};
    return true;
}

bool Backend::lower_phi(const std::string& lhs, const std::string& rest) {
    // Phi registers and incoming edges are collected in collect_phis() before
    // any block is lowered, so entry->header edges are emitted even though the
    // phi is textually after the branch.
    (void)rest;
    (void)lhs;
    return true;
}

bool Backend::collect_phis(const std::string& ir) {
    std::istringstream is(ir);
    std::string line;
    bool in_function = false;
    std::string block;
    while (std::getline(is, line)) {
        const size_t semi = line.find(';');
        if (semi != std::string::npos) line = line.substr(0, semi);
        const std::string t = trim(line);
        if (t.empty()) continue;
        if (t.rfind("define ", 0) == 0) {
            in_function = true;
            block.clear();
            continue;
        }
        if (t == "}") {
            in_function = false;
            continue;
        }
        if (!in_function) continue;
        if (t.size() > 1 && t.back() == ':' &&
            t.find('=') == std::string::npos) {
            block = trim(t.substr(0, t.size() - 1));
            if (!block.empty() && block[0] == '%') block = block.substr(1);
            continue;
        }
        const size_t eq = t.find(" = ");
        if (eq == std::string::npos) continue;
        const std::string lhs = trim(t.substr(0, eq));
        const std::string instr = trim(t.substr(eq + 3));
        if (instr.rfind("phi ", 0) == 0) {
            if (!prepare_phi(lhs, instr.substr(4), block)) return false;
        }
    }
    return true;
}

bool Backend::emit_edges(const std::string& pred, const std::string& succ) {
    auto it = block_phis_.find(succ);
    if (it == block_phis_.end()) return true;
    for (const std::string& name : it->second) {
        auto pit = phis_by_result_.find(name);
        if (pit == phis_by_result_.end())
            return fail("LLVM backend: missing phi record");
        const Phi& phi = pit->second;
        const std::pair<std::string, std::string>* edge = nullptr;
        for (const auto& e : phi.incoming) {
            if (e.second == pred) {
                edge = &e;
                break;
            }
        }
        if (!edge)
            return fail("LLVM backend: phi " + name + " has no incoming value "
                        "for predecessor " + pred);
        Val v;
        if (!resolve(edge->first, phi.ty, &v)) return false;
        int sr = -1;
        if (!reg_of(v, kTempScratch, &sr)) return false;
        if (sr != phi.reg) b_.emit(aisa::make_mov(phi.reg, sr));
    }
    return true;
}

bool Backend::lower_branch(const std::string& rest) {
    const std::string r = trim(rest);
    if (r.rfind("label ", 0) == 0) {
        std::string target = trim(r.substr(6));
        if (!target.empty() && target[0] == '%') target = target.substr(1);
        if (!emit_edges(current_block_, target)) return false;
        b_.bra(label_for(target));
        return true;
    }
    // br i1 %cond, label %t, label %f
    const std::vector<std::string> parts = split_top(r, ',');
    if (parts.size() != 3) return fail("LLVM backend: malformed br");
    const std::vector<std::string> head = words(parts[0]);
    if (head.size() < 2 || head[0] != "i1")
        return fail("LLVM backend: malformed br condition");
    Val c;
    if (!resolve(head[1], "i1", &c)) return false;
    std::string t = trim(parts[1]);
    std::string f = trim(parts[2]);
    if (t.rfind("label ", 0) == 0) t = trim(t.substr(6));
    if (f.rfind("label ", 0) == 0) f = trim(f.substr(6));
    if (!t.empty() && t[0] == '%') t = t.substr(1);
    if (!f.empty() && f[0] == '%') f = f.substr(1);
    if (!emit_edges(current_block_, t)) return false;
    if (!emit_edges(current_block_, f)) return false;
    if (c.kind == Val::Pred) {
        b_.bra_pred(c.reg, false, label_for(t));
        b_.bra(label_for(f));
        return true;
    }
    if (c.kind == Val::ImmInt) {
        b_.bra(label_for(c.imm != 0 ? t : f));
        return true;
    }
    return fail("LLVM backend: br condition is not a predicate");
}

bool Backend::lower_select(const std::string& lhs, const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() != 3) return fail("LLVM backend: malformed select");
    std::vector<std::string> head = words(parts[0]);
    if (head.size() < 3) return fail("LLVM backend: malformed select head");
    const std::string cond = head[2];
    std::string ty, av, bv;
    if (!parse_typed(parts[1], &ty, &av)) return false;
    if (!parse_typed(parts[2], &ty, &bv)) return false;
    Val c, a, b;
    if (!resolve(cond, "i1", &c) || !resolve(av, ty, &a) ||
        !resolve(bv, ty, &b))
        return false;
    if (c.kind != Val::Pred)
        return fail("LLVM backend: select condition must be a predicate");
    if (ty != "float" && ty != "i32")
        return fail("LLVM backend: select supports float/i32 only");
    int rd = alloc_regs(1);
    if (rd < 0) return false;
    int ra = -1, rb = -1;
    if (!reg_of(a, kConstScratch, &ra) || !reg_of(b, kTempScratch, &rb))
        return false;
    if (ty == "float") {
        // FSEL selects ra when the predicate is true, rb otherwise.
        aisa::Instr sel = aisa::make_fp(aisa::fp::FSEL, rd, ra, rb);
        sel.pred = static_cast<uint8_t>(c.reg);
        b_.emit(sel);
    } else {
        aisa::Instr mv = aisa::make_mov(rd, rb);
        b_.emit(mv);
        mv = aisa::make_mov(rd, ra);
        mv.pe = true;
        mv.pred = static_cast<uint8_t>(c.reg);
        b_.emit(mv);
    }
    vals_[lhs] = Val{Val::Reg, ty, rd, 1, 0, 0, 0};
    return true;
}

bool Backend::lower_ret(const std::string& rest) {
    (void)rest;
    b_.emit(aisa::make_exit());
    return true;
}

bool Backend::lower_instr(const std::string& lhs, const std::string& text) {
    std::string rest = trim(text);
    const std::vector<std::string> w = words(rest);
    if (w.empty()) return true;
    std::string op = w[0];
    if (op == "add" || op == "sub" || op == "mul" || op == "and" ||
        op == "or" || op == "xor" || op == "shl" || op == "lshr" ||
        op == "ashr" || op == "fadd" || op == "fsub" || op == "fmul" ||
        op == "fdiv") {
        // Strip flags such as nsw/nuw/exact after the opcode.
        std::string tail = rest.substr(op.size());
        while (!tail.empty() && tail[0] == ' ') tail.erase(0, 1);
        const std::vector<std::string> tw = words(tail);
        size_t skip = 0;
        while (skip < tw.size() &&
               (tw[skip] == "nsw" || tw[skip] == "nuw" || tw[skip] == "exact"))
            ++skip;
        if (skip) {
            size_t pos = 0;
            for (size_t k = 0; k < skip; ++k) {
                pos = tail.find(tw[k], pos);
                pos += tw[k].size();
            }
            tail = trim(tail.substr(pos));
        }
        return lower_binary(lhs, op, tail);
    }
    if (op == "icmp") return lower_icmp(lhs, rest.substr(4));
    if (op == "fcmp") return lower_fcmp(lhs, rest.substr(4));
    if (op == "call") return lower_call(lhs, rest);
    if (op == "getelementptr") return lower_gep(lhs, rest);
    if (op == "load") return lower_load(lhs, rest.substr(4));
    if (op == "store") return lower_store(rest.substr(5));
    if (op == "phi") return lower_phi(lhs, rest.substr(3));
    if (op == "br") return lower_branch(rest.substr(2));
    if (op == "select") return lower_select(lhs, rest.substr(6));
    if (op == "ret") return lower_ret(rest.substr(3));
    if (op == "unreachable") return lower_ret("");
    if (op == "fneg") {
        std::string tail = trim(rest.substr(4));
        const std::vector<std::string> tw = words(tail);
        if (tw.size() < 2) return fail("LLVM backend: malformed fneg");
        Val v;
        if (!resolve(tw[1], tw[0], &v)) return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        int ra = -1;
        if (!reg_of(v, kConstScratch, &ra)) return false;
        b_.emit(aisa::make_fp1(aisa::fp::FNEG, rd, ra));
        vals_[lhs] = Val{Val::Reg, tw[0], rd, 1, 0, 0, 0};
        return true;
    }
    if (op == "alloca")
        return fail("LLVM backend: alloca survived opt (mem2reg did not "
                    "eliminate it); this is outside the bring-up subset");
    if (op == "zext" || op == "sext" || op == "trunc" || op == "bitcast")
        return lower_convert(lhs, op, rest.substr(op.size()));
    if (op == "inttoptr" || op == "ptrtoint" || op == "fptosi" ||
        op == "fptoui" || op == "sitofp" || op == "uitofp")
        return fail("LLVM backend: conversion '" + op +
                    "' is not supported by the bring-up backend");
    return fail("LLVM backend: unsupported LLVM instruction '" + op + "'");
}

bool Backend::lower_line(const std::string& raw) {
    std::string line = raw;
    const size_t semi = line.find(';');
    if (semi != std::string::npos) line = line.substr(0, semi);
    line = trim(line);
    if (line.empty()) return true;
    if (line.size() > 1 && line.back() == ':' &&
        line.find('=') == std::string::npos) {
        std::string name = trim(line.substr(0, line.size() - 1));
        if (!name.empty() && name[0] == '%') name = name.substr(1);
        current_block_ = name;
        b_.bind(label_for(name));
        return true;
    }
    std::string lhs;
    std::string instr = line;
    const size_t eq = line.find(" = ");
    if (eq != std::string::npos) {
        lhs = trim(line.substr(0, eq));
        instr = trim(line.substr(eq + 3));
        if (!lhs.empty() && lhs[0] != '%')
            return fail("LLVM backend: malformed result name");
    }
    return lower_instr(lhs, instr);
}

bool Backend::parse_and_lower(const std::string& ir) {
    if (!collect_phis(ir)) return false;
    std::istringstream is(ir);
    std::string line;
    bool in_function = false;
    while (std::getline(is, line)) {
        std::string t = line;
        const size_t semi = t.find(';');
        if (semi != std::string::npos) t = t.substr(0, semi);
        t = trim(t);
        if (t.empty()) continue;
        if (t.rfind("define ", 0) == 0) {
            if (in_function) return fail("LLVM backend: nested define");
            in_function = true;
            current_block_.clear();
            continue;
        }
        if (t == "}") {
            if (!in_function) return fail("LLVM backend: stray '}'");
            in_function = false;
            continue;
        }
        if (!in_function) continue;  // declarations, target, metadata
        if (t.rfind("declare ", 0) == 0) continue;
        if (!lower_line(t)) return false;
    }
    if (in_function) return fail("LLVM backend: unterminated function");
    if (b_.num_instructions() == 0)
        return fail("LLVM backend: no AISA instructions were emitted");
    return true;
}

bool Backend::run(const std::string& ir, std::vector<uint64_t>* code,
                  std::string* listing) {
    if (!parse_and_lower(ir)) return false;
    std::string err;
    if (!b_.finish(&err)) return fail("AISA branch layout: " + err);
    *code = b_.words();
    if (listing) {
        std::ostringstream os;
        for (size_t i = 0; i < code->size(); ++i) {
            const uint64_t pc = i * 8;
            const aisa::Instr ins = aisa::Instr::decode((*code)[i]);
            char line[256];
            std::snprintf(line, sizeof line, "%04llx  %016llx  %s",
                          static_cast<unsigned long long>(pc),
                          static_cast<unsigned long long>((*code)[i]),
                          ins.disasm(pc).c_str());
            os << line << "\n";
        }
        *listing = os.str();
    }
    return true;
}

}  // namespace

BackendResult llvm_ir_to_aisa(const std::string& ir,
                              const CompileOptions& options) {
    BackendResult out;
    std::string error;
    Backend b(options, &error);
    if (!b.run(ir, &out.code, &out.listing)) {
        out.error = error.empty() ? "LLVM backend failed" : error;
        return out;
    }
    out.ok = true;
    return out;
}

}  // namespace llvm_backend
}  // namespace aurora
