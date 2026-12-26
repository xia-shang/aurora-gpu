// LLVM IR -> AISA v1 backend.
//
// Consumes the textual IR emitted by spirv_to_llvm.cpp after LLVM `opt` has
// run mem2reg/instcombine/simplifycfg.  The front-end scalarises vectors and
// sub-word integers, so this backend emits one AISA GPR (or a 64-bit address
// pair) per live scalar SSA value.
//
//   * i1/i8/i16/i32/i64 and float scalar values;
//   * add/sub/mul/and/or/xor/shl/lshr/ashr, fadd/fsub/fmul/fdiv/fneg,
//     icmp/fcmp, br/br i1, phi, select, getelementptr, load/store;
//   * conversions (sext/zext/trunc/bitcast/sitofp/uitofp/fptosi/fptoui);
//   * global (descriptor), workgroup (LDS/STS), graphics staging and
//     push-constant addressing, including the graphics invocation index;
//   * the Aurora intrinsics emitted by the front-end: builtins, barriers,
//     fp16<->fp32 conversion, packed/vector int8 dot products (including the
//     saturating forms), sampler2D/fetch (class-5 TEX/TLD) and
//     VK_KHR_cooperative_matrix tiles.
//
// Register allocation is a real liveness allocator: a value's registers are
// released at its last use, values live across blocks (and all phi operands)
// are pinned, and the R1..R23 pool (R1..R15 for cooperative-matrix kernels,
// which need R16..R29 as MMA fragment/scratch registers) is never
// over-subscribed silently.  R0 is the hardwired zero register and R24..R31
// are backend scratch.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "aurora/aisa.hpp"
#include "aurora/backend.hpp"
#include "llvm_backend.hpp"
#include "subgroup_ops.hpp"

namespace aurora {
namespace llvm_backend {
namespace {

constexpr int kNormalValueEnd = 24;  // R1..R23 for SSA values
constexpr int kCoopValueEnd = 16;    // R1..R15 (R16..R29 are MMA fragments)
constexpr int kScratchA = 24;
constexpr int kScratchB = 25;
constexpr int kScratchC = 26;
constexpr int kScratchD = 27;
constexpr int kScratchE = 28;
constexpr int kScratchF = 29;
constexpr int kImplScratch0 = 30;
constexpr int kImplScratch1 = 31;
// All eight predicates P0..P7 are allocatable; lowering helpers that need a
// short-lived predicate lease one through alloc_pred() instead of using fixed
// reserved registers.
constexpr int kValuePredEnd = 8;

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

bool is_vec4_ty(const std::string& ty) {
    return ty == "<4 x i32>" || ty == "<4 x float>";
}

std::string vec4_elem_ty(const std::string& ty) {
    if (ty == "<4 x i32>") return "i32";
    if (ty == "<4 x float>") return "float";
    return "";
}

uint32_t type_size(const std::string& ty) {
    if (ty == "i1" || ty == "i8") return 1;
    if (ty == "i16" || ty == "half") return 2;
    if (ty == "i32" || ty == "float") return 4;
    if (ty == "i64" || ty == "double" || ty == "ptr") return 8;
    if (is_vec4_ty(ty)) return 16;
    return 0;
}

// Collect the SSA operands (`%name`) referenced by an instruction text.
std::vector<std::string> ssa_operands(const std::string& text) {
    std::vector<std::string> out;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '%') continue;
        size_t j = i + 1;
        while (j < text.size() &&
               (std::isalnum(static_cast<unsigned char>(text[j])) ||
                text[j] == '_' || text[j] == '.' || text[j] == '-'))
            ++j;
        if (j > i + 1) out.push_back(text.substr(i, j - i));
        i = j - 1;
    }
    return out;
}

struct Val {
    enum Kind { None, Reg, Pred, ImmInt, ImmFloat, Ptr } kind = None;
    std::string ty;
    int reg = -1;
    int nregs = 1;
    int64_t imm = 0;
    double fimm = 0;
    int const_offset = 0;
    // Pointer address space.  Appended last so the existing aggregate
    // initialisers keep working.  Physical marks a Vulkan
    // PhysicalStorageBuffer/buffer_reference pointer carried as a full 64-bit
    // address pair; its address arithmetic and access checks use the 64-bit
    // AISA ALU/memory path even when narrow descriptor addressing is active.
    enum class Space { Global, Shared, StageIn, StageOut, Physical } space =
        Space::Global;
};

class Backend {
public:
    Backend(const CompileOptions& options, const GraphicsInfo& graphics,
            uint32_t smem_bytes, std::string* error)
        : opts_(options), graphics_(graphics), smem_bytes_(smem_bytes),
          error_(error) {
        graphics_enabled_ = graphics.stage != GraphicsInfo::None;
    }

    bool run(const std::string& ir, std::vector<uint64_t>* code,
             std::string* listing);

private:
    bool analyze_uses(const std::string& ir);
    bool collect_phis(const std::string& ir);
    bool analyze_cfg(const std::string& ir);
    struct Phi;
    bool prepare_phi(const std::string& lhs, const std::string& rest,
                     const std::string& block);
    int ensure_phi_reg(Phi& phi);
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
    // G5.xb PhysicalStorageBuffer range/alignment guard.  begin emits the
    // validation predicate and opens a local mask-stack region; the caller
    // emits the memory instruction and then end closes the region.  Any lane
    // that fails validation branches to a shared TRAP stub (fault code 6).
    bool physical_guard_begin(const Val& p, uint32_t size,
                              int64_t const_offset, int* reconv);
    void physical_guard_end(int reconv);
    int physical_trap_label();
    bool lower_extractelement(const std::string& lhs,
                              const std::string& rest);
    bool lower_insertelement(const std::string& lhs,
                             const std::string& rest);
    bool vec_source_operand(const std::string& raw, const std::string& ty,
                            int* reg);
    bool lower_phi(const std::string& lhs, const std::string& rest);
    bool lower_branch(const std::string& rest);
    bool lower_switch(const std::string& rest);
    bool lower_select(const std::string& lhs, const std::string& rest);
    bool lower_ret(const std::string& rest);
    bool emit_edges(const std::string& pred, const std::string& succ);
    bool parse_typed(const std::string& part, std::string* ty,
                     std::string* value) const;
    bool resolve(const std::string& value, const std::string& ty, Val* out);
    bool reg_of(const Val& v, int scratch, int* reg);
    bool reg_pair_of(const Val& v, int scratch_pair, int* reg);
    bool ptr_pair_with_offset(const Val& v, int scratch_pair,
                              int offset_scratch_pair, int* reg);
    void materialize_int(int rd, int64_t v);
    void materialize_u32(int rd, uint32_t v);
    void materialize_i64(int base, uint64_t v);
    void materialize_float(int rd, double f);
    int alloc_regs(int n);
    int alloc_vec4();
    void free_regs(int r, int n);
    int alloc_pred();
    void free_pred(int p);
    struct PredGuard {
        Backend* b;
        int p;
        explicit PredGuard(Backend* owner)
            : b(owner), p(owner->alloc_pred()) {}
        ~PredGuard() {
            if (p >= 0) b->free_pred(p);
        }
    };
    // Boolean SSA values (LLVM i1) are carried in GPRs as normalized 0/1
    // bits; hardware predicates are materialized only transiently at the
    // instruction that consumes the boolean (branch, select, intrinsic).
    // This avoids holding many live predicate-register slots.
    bool pred_to_bool(int pred, Val* out);
    bool bool_to_pred(const Val& v, int scratch, int* pred_out,
                      int* temp_pred);
    int label_for(const std::string& name);
    bool fail(const std::string& msg);

    bool intrinsic_dot(const std::string& name, const std::string& ret_ty,
                       const std::vector<Val>& args, const std::string& lhs);
    bool intrinsic_coop(const std::string& name,
                        const std::vector<Val>& args);
    bool emit_tex_alias_swap(int out, int rd_base, int64_t comp,
                             const Val& desc);
    void emit_rb_word_swap(int reg, int pred);
    bool coop_fill(int tile, uint32_t bits);
    bool coop_copy(int dst, int src);
    bool coop_load(int tile, int slot, int base, int dyn, int stride,
                   int layout, int ebytes);
    bool coop_store(int slot, int base, int dyn, int stride, int layout,
                    int ebytes, int tile);
    bool coop_muladd(int dst, int a, int b, int c, bool integer);
    bool add_to_pair(int pair, int reg);
    void scratch_int(int rd, int64_t v) { materialize_int(rd, v); }
    void release_operands(const std::vector<std::string>& names);
    void maybe_release(const std::string& name);
    void release_if_unused(const std::string& name);
    bool can_release_pinned(const std::string& name) const;
    void free_val(const std::string& name);

    struct Phi {
        std::string name;
        std::string ty;
        int reg = -1;
        int nregs = 1;
        std::vector<std::pair<std::string, std::string>> incoming;
    };

    struct Term {
        enum Kind { None, Branch, CondBranch, Switch, Return } kind = None;
        std::string t, f;
        std::string cond;
        std::vector<std::pair<int64_t, std::string>> cases;
    };

    struct Def {
        std::string text;
        std::string block;
    };

    struct LoopInfo {
        std::string header;
        std::string preheader;
        std::string exit;
        std::set<std::string> body;
        bool needs_region = false;
        bool open_region = true;
        std::string unsupported;
    };

    struct BranchPlan {
        enum Mode { Fast, Selection, PBreakTrue, PBreakFalse } mode = Fast;
        std::string join;
        bool open_region = false;
    };

    CompileOptions opts_;
    uint32_t cache_policy_ = 0;
    GraphicsInfo graphics_;
    bool graphics_enabled_ = false;
    uint32_t smem_bytes_ = 0;
    std::string* error_ = nullptr;
    std::map<std::string, Val> vals_;
    std::map<std::string, Phi> phis_by_result_;
    std::map<std::string, std::vector<std::string>> block_phis_;
    // Pred/successor phi-edge copies are emitted once; switch cases (or a
    // degenerate conditional branch) may name the same successor repeatedly.
    std::set<std::pair<std::string, std::string>> emitted_phi_edges_;
    std::map<std::string, int> labels_;
    std::string current_block_;
    aisa::Builder b_;
    int physical_trap_label_ = -1;
    bool physical_trap_used_ = false;

    // Structured-control-flow facts computed once over the optimized IR.
    // They drive BSSY/BSYNC/PBREAK emission without changing the uniform path.
    std::vector<std::string> blocks_;
    std::map<std::string, int> block_ix_;
    std::string entry_block_;
    std::map<std::string, Term> terms_;
    std::map<std::string, Def> defs_;
    std::map<std::string, bool> uniform_;
    std::map<std::string, std::set<std::string>> succ_;
    std::map<std::string, std::set<std::string>> pred_;
    std::map<std::string, std::set<std::string>> dom_;
    std::map<std::string, std::set<std::string>> pdom_;
    std::set<std::string> reachable_;
    std::map<std::string, LoopInfo> loops_;
    std::map<std::string, std::string> block_loop_;
    std::map<std::string, BranchPlan> branch_plans_;
    std::map<std::string, std::vector<std::string>> bssy_opens_;
    std::set<std::string> bsync_blocks_;

    int next_pred_ = 0;
    int value_limit_ = kNormalValueEnd;
    bool used_regs_[32] = {};
    // Reference counts let extractelement alias a component of a 128-bit
    // vector window without copying it; alloc_regs/free_regs manage the
    // underlying physical registers through these counts.
    int reg_refs_[32] = {};
    bool used_preds_[8] = {};
    std::map<std::string, int> uses_left_;
    std::set<std::string> pinned_;
    // Latest-emitted predecessor block index for each phi result.  Once the
    // linear emitter has moved past that block, no incoming edge will copy
    // into the phi destination again, so the register can be released after
    // its last use (including loop-header phis after their latch).
    std::map<std::string, int> phi_last_pred_;
    std::set<std::string> deferred_release_;
    // Join phi results coalesced onto the loop-header phi register they feed
    // (if-converted loop-carried update: J = phi [H, pred], [new, body] used
    // only as H's backedge value).  J shares H's register instead of holding
    // a separate copy live across the whole loop body.
    std::map<std::string, std::string> phi_alias_;
    std::map<std::string, std::string> phi_block_;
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
    if (n <= 0) return -1;
    auto take = [&](int r) {
        for (int i = 0; i < n; ++i) {
            used_regs_[r + i] = true;
            reg_refs_[r + i] = 1;
        }
    };
    if (n == 1) {
        for (int r = 1; r < value_limit_; ++r) {
            if (reg_refs_[r] == 0) {
                take(r);
                return r;
            }
        }
    } else if (n == 2) {
        for (int r = 2; r + 1 < value_limit_; r += 2) {
            if (reg_refs_[r] == 0 && reg_refs_[r + 1] == 0) {
                take(r);
                return r;
            }
        }
    } else {
        // TEX destination tuples (4) and TEX.GRAD source blocks (6/7) need a
        // contiguous GPR run.
        for (int r = 1; r + n - 1 < value_limit_; ++r) {
            bool free = true;
            for (int i = 0; i < n && free; ++i)
                free = reg_refs_[r + i] == 0;
            if (free) {
                take(r);
                return r;
            }
        }
    }
    int live_gprs = 0;
    for (int r = 1; r < value_limit_; ++r)
        if (reg_refs_[r] > 0) ++live_gprs;
    fail("LLVM backend: register pressure exceeds the " +
         std::to_string(value_limit_ - 1) +
         " GPR SSA budget (liveness allocation failed at block '" +
         current_block_ + "' with " + std::to_string(live_gprs) +
         " GPRs live; see docs/12-llvm-compiler.md)");
    return -1;
}

int Backend::alloc_vec4() {
    // G2.10: 128-bit vector values live in an aligned even four-register GPR
    // window (base 2, 4, ...; window must end before the scratch registers).
    for (int r = 2; r + 3 < value_limit_; r += 2) {
        bool free = true;
        for (int i = 0; i < 4 && free; ++i)
            free = reg_refs_[r + i] == 0;
        if (free) {
            for (int i = 0; i < 4; ++i) {
                used_regs_[r + i] = true;
                reg_refs_[r + i] = 1;
            }
            return r;
        }
    }
    fail("LLVM backend: no free aligned even four-register GPR window for a "
         "128-bit vector value (liveness allocation failed)");
    return -1;
}

void Backend::free_regs(int r, int n) {
    if (r < 0) return;
    for (int i = 0; i < n && r + i < 32; ++i) {
        if (reg_refs_[r + i] > 0) --reg_refs_[r + i];
        if (reg_refs_[r + i] == 0) used_regs_[r + i] = false;
    }
}

int Backend::alloc_pred() {
    for (int p = 0; p < kValuePredEnd; ++p) {
        if (!used_preds_[p]) {
            used_preds_[p] = true;
            return p;
        }
    }
    fail("LLVM backend: predicate pressure exceeds the 6-value predicate "
         "budget");
    return -1;
}

void Backend::free_pred(int p) {
    if (p >= 0 && p < 8) used_preds_[p] = false;
}

bool Backend::emit_tex_alias_swap(int out, int rd_base, int64_t comp,
                                  const Val& desc) {
    // Mutable-format BGRA8/RGBA8 views swap the R and B component registers of
    // a sampled/fetched RGBA tuple.  Only static single-descriptor offsets are
    // handled here; the ICD rejects alias-mismatched descriptor arrays.
    if (comp != 0 && comp != 2) return true;
    if (desc.kind != Val::ImmInt) return true;
    const int64_t d = desc.imm;
    const int64_t table = static_cast<int64_t>(abi::TEXTURE_DESCRIPTOR_TABLE);
    const int64_t stride =
        static_cast<int64_t>(abi::TEXTURE_DESCRIPTOR_BYTES);
    if (d < table ||
        d >= table + static_cast<int64_t>(abi::TEXTURE_DESCRIPTOR_MAX) *
                         stride ||
        ((d - table) % stride) != 0)
        return true;
    const uint32_t slot = static_cast<uint32_t>((d - table) / stride);
    const int32_t flag_off = static_cast<int32_t>(
        abi::TEXTURE_ALIAS_FLAGS_TABLE + slot * sizeof(uint32_t));
    b_.emit(aisa::make_ldc(kScratchA, flag_off, aisa::TYP_U32));
    b_.emit(aisa::make_alu_imm(aisa::alu::AND, kScratchA, kScratchA, 1,
                               aisa::TYP_U32));
    PredGuard p(this);
    if (p.p < 0) return false;
    b_.emit(aisa::make_alu_imm(aisa::alu::SETP_NE, p.p, kScratchA, 0,
                               aisa::TYP_U32));
    aisa::Instr mv = aisa::make_mov(out, rd_base + (comp == 0 ? 2 : 0));
    mv.pe = true;
    mv.pred = static_cast<uint8_t>(p.p);
    b_.emit(mv);
    return true;
}

void Backend::emit_rb_word_swap(int reg, int pred) {
    // Swap bytes 0 and 2 of a 32-bit RGBA8/BGRA8 alias word when `pred` is
    // true: t = ((v >> 16) ^ v) & 0xff; v ^= t; v ^= t << 16.
    b_.emit(aisa::make_alu_imm(aisa::alu::SHR, kScratchA, reg, 16,
                               aisa::TYP_U32));
    b_.emit(aisa::make_alu(aisa::alu::XOR, kScratchA, kScratchA, reg,
                           aisa::TYP_U32));
    b_.emit(aisa::make_alu_imm(aisa::alu::AND, kScratchA, kScratchA, 0xFF,
                               aisa::TYP_U32));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchB, kScratchA, 16,
                               aisa::TYP_U32));
    aisa::Instr x1 =
        aisa::make_alu(aisa::alu::XOR, reg, reg, kScratchA, aisa::TYP_U32);
    x1.pe = true;
    x1.pred = static_cast<uint8_t>(pred);
    b_.emit(x1);
    aisa::Instr x2 =
        aisa::make_alu(aisa::alu::XOR, reg, reg, kScratchB, aisa::TYP_U32);
    x2.pe = true;
    x2.pred = static_cast<uint8_t>(pred);
    b_.emit(x2);
}

bool Backend::pred_to_bool(int pred, Val* out) {
    // Carry booleans in GPRs when the value-register file is mostly free;
    // under high GPR pressure (e.g. vector-heavy shaders with long-lived
    // scalar values), keep the comparison in its predicate instead so short
    // lived booleans do not fragment the even four-register vector windows.
    int free_gprs = 0;
    for (int r = 1; r < value_limit_; ++r)
        if (reg_refs_[r] == 0) ++free_gprs;
    if (free_gprs <= 12) {
        *out = Val{Val::Pred, "i1", pred, 1, 0, 0, 0};
        return true;
    }
    const int rd = alloc_regs(1);
    if (rd < 0) {
        free_pred(pred);
        return false;
    }
    b_.emit(aisa::make_p2r(rd, pred));
    free_pred(pred);
    *out = Val{Val::Reg, "i1", rd, 1, 0, 0, 0};
    return true;
}

bool Backend::bool_to_pred(const Val& v, int scratch, int* pred_out,
                           int* temp_pred) {
    *temp_pred = -1;
    if (v.kind == Val::Pred) {
        *pred_out = v.reg;
        return true;
    }
    if (v.kind == Val::Reg || v.kind == Val::ImmInt) {
        int ra = -1;
        if (!reg_of(v, scratch, &ra)) return false;
        const int p = alloc_pred();
        if (p < 0) return false;
        b_.emit(aisa::make_alu_imm(aisa::alu::SETP_NE, p, ra, 0,
                                   aisa::TYP_U32));
        *pred_out = p;
        *temp_pred = p;
        return true;
    }
    return fail("LLVM backend: boolean operand is not a predicate or i1 "
                "value");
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
    const std::string p = trim(part);
    if (p.empty()) return false;
    if (p[0] == '<') {
        const size_t end = p.find('>');
        if (end == std::string::npos) return false;
        *ty = p.substr(0, end + 1);
        *value = trim(p.substr(end + 1));
        return !value->empty();
    }
    const std::vector<std::string> w = words(p);
    if (w.empty()) return false;
    if (w.size() == 1) {
        *ty = "";
        *value = w[0];
        return true;
    }
    *ty = w[0];
    // LLVM opt annotates call arguments with parameter attributes such as
    // `ptr nonnull %p`, `i32 noundef 1` or `ptr align 4 %p`.  Skip those
    // attribute tokens before taking the actual operand value; otherwise an
    // attribute like `nonnull` is mistaken for an integer literal.
    auto is_param_attr = [](const std::string& tok) {
        return tok == "nonnull" || tok == "noundef" || tok == "signext" ||
               tok == "zeroext" || tok == "inreg" || tok == "noalias" ||
               tok == "nocapture" || tok == "nofree" || tok == "nosync" ||
               tok == "readonly" || tok == "readnone" || tok == "writeonly" ||
               tok == "returned" || tok == "immarg" || tok == "swiftself" ||
               tok == "swiftasync" || tok == "nest" ||
               tok == "dead_on_unwind" || tok == "writable" ||
               tok == "noundef" || tok == "nonnull" ||
               tok.rfind("dereferenceable(", 0) == 0 ||
               tok.rfind("dereferenceable_or_null(", 0) == 0 ||
               tok.rfind("align(", 0) == 0;
    };
    size_t i = 1;
    while (i < w.size()) {
        if (is_param_attr(w[i])) {
            ++i;
            continue;
        }
        if (w[i] == "align" || w[i] == "alignstack") {
            i += 2;
            continue;
        }
        break;
    }
    if (i >= w.size()) return false;
    *value = w[i];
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
        if (it->second.kind == Val::None)
            return fail("LLVM backend: use of a released SSA value " + v);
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
    // The v1 MOV immediate is a raw 18-bit pattern (docs/16-aisa-v2.md
    // §9.1): only non-negative values up to 2^17-1 are representable with a
    // single MOV that all three models (emulator, RTL, RefBackend) agree on.
    if (v >= 0 && v <= (1LL << 17) - 1) {
        b_.emit(aisa::make_mov_imm(rd, static_cast<int32_t>(v)));
        return;
    }
    if (v < 0) {
        materialize_u32(rd, static_cast<uint32_t>(static_cast<int64_t>(v)));
        return;
    }
    const uint32_t u = static_cast<uint32_t>(v);
    b_.emit(aisa::make_mov_imm(rd, static_cast<int32_t>((u >> 16) & 0xFFFF)));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, rd, rd, 16));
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
            if (v.reg < 0)
                return fail("LLVM backend: pointer has no address register");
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

// Materialise a 32-bit integer using only positive immediate fields that all
// three implementations (emulator, RTL, RefBackend) agree on.  The v1 MOV
// immediate is a raw 18-bit pattern, while IADD/ISUB sign-extend imm18; both
// are non-negative here (<= 65535).
void Backend::materialize_u32(int rd, uint32_t v) {
    if (v <= 0x1FFFFu) {
        b_.emit(aisa::make_mov_imm(rd, static_cast<int32_t>(v)));
        return;
    }
    b_.emit(aisa::make_mov_imm(rd, static_cast<int32_t>((v >> 16) & 0xFFFFu)));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, rd, rd, 16));
    if ((v & 0xFFFFu) != 0)
        b_.emit(aisa::make_alu_imm(aisa::alu::IADD, rd, rd,
                                   static_cast<int32_t>(v & 0xFFFFu)));
}

void Backend::materialize_i64(int base, uint64_t v) {
    materialize_u32(base, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    materialize_u32(base + 1, static_cast<uint32_t>(v >> 32));
}

bool Backend::reg_pair_of(const Val& v, int scratch_pair, int* reg) {
    switch (v.kind) {
        case Val::Reg:
        case Val::Ptr:
            if (v.reg < 0 || v.nregs < 2 || (v.reg & 1) != 0)
                return fail("LLVM backend: 64-bit value is not in an aligned "
                            "register pair");
            *reg = v.reg;
            return true;
        case Val::ImmInt:
            if (scratch_pair < 0 || (scratch_pair & 1) != 0)
                return fail("LLVM backend: no scratch pair for a 64-bit "
                            "constant");
            materialize_i64(scratch_pair, static_cast<uint64_t>(v.imm));
            *reg = scratch_pair;
            return true;
        case Val::Pred:
            return fail("LLVM backend: predicate used as a 64-bit operand");
        case Val::ImmFloat:
            return fail("LLVM backend: float used as a 64-bit integer operand");
        default:
            return fail("LLVM backend: 64-bit operand has no value");
    }
}

bool Backend::ptr_pair_with_offset(const Val& v, int scratch_pair,
                                   int offset_scratch_pair, int* reg) {
    if (offset_scratch_pair < 0 || (offset_scratch_pair & 1) != 0)
        return fail("LLVM backend: no aligned offset scratch pair");
    int ra = -1;
    if (!reg_pair_of(v, scratch_pair, &ra)) return false;
    if (v.const_offset != 0) {
        if (ra != scratch_pair) {
            if (scratch_pair < 0 || (scratch_pair & 1) != 0)
                return fail("LLVM backend: no aligned pointer scratch pair");
            b_.emit(aisa::make_mov(scratch_pair, ra));
            b_.emit(aisa::make_mov(scratch_pair + 1, ra + 1));
            ra = scratch_pair;
        }
        materialize_i64(offset_scratch_pair,
                        static_cast<uint64_t>(
                            static_cast<int64_t>(v.const_offset)));
        b_.emit(aisa::make_alu(aisa::alu::IADD64, ra, ra,
                               offset_scratch_pair, aisa::TYP_U32));
    }
    *reg = ra;
    return true;
}

void Backend::release_operands(const std::vector<std::string>& names) {
    for (const std::string& n : names) maybe_release(n);
}

bool Backend::can_release_pinned(const std::string& name) const {
    auto pit = phi_last_pred_.find(name);
    if (pit == phi_last_pred_.end()) return false;
    auto cit = block_ix_.find(current_block_);
    if (cit == block_ix_.end()) return false;
    return cit->second > pit->second;
}

void Backend::free_val(const std::string& name) {
    auto vit = vals_.find(name);
    if (vit == vals_.end()) return;
    Val& v = vit->second;
    if (v.kind == Val::Pred)
        free_pred(v.reg);
    else if (v.kind == Val::Reg || v.kind == Val::Ptr)
        free_regs(v.reg, v.nregs);
    vit->second.kind = Val::None;
}

void Backend::maybe_release(const std::string& name) {
    auto it = uses_left_.find(name);
    if (it == uses_left_.end() || it->second <= 0) return;
    if (--it->second > 0) return;
    if (pinned_.count(name)) {
        if (!can_release_pinned(name)) {
            deferred_release_.insert(name);
            return;
        }
    }
    deferred_release_.erase(name);
    free_val(name);
}

void Backend::release_if_unused(const std::string& name) {
    auto it = uses_left_.find(name);
    if (it == uses_left_.end() || it->second > 0) return;
    if (pinned_.count(name)) {
        if (!can_release_pinned(name)) {
            deferred_release_.insert(name);
            return;
        }
    }
    deferred_release_.erase(name);
    free_val(name);
}

// ---------------------------------------------------------------------------
// Liveness analysis
// ---------------------------------------------------------------------------

bool Backend::analyze_uses(const std::string& ir) {
    struct Line {
        std::string text;
        std::string lhs;
        std::string block;
    };
    std::vector<Line> lines;
    std::map<std::string, std::string> def_block;
    std::istringstream is(ir);
    std::string raw;
    std::string block;
    bool in_function = false;
    while (std::getline(is, raw)) {
        const size_t semi = raw.find(';');
        if (semi != std::string::npos) raw = raw.substr(0, semi);
        std::string t = trim(raw);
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
        Line ln;
        ln.block = block;
        const size_t eq = t.find(" = ");
        if (eq != std::string::npos) {
            ln.lhs = trim(t.substr(0, eq));
            ln.text = trim(t.substr(eq + 3));
            if (ln.lhs.rfind("%", 0) == 0) def_block[ln.lhs] = block;
        } else {
            ln.text = t;
        }
        lines.push_back(ln);
    }
    // Loop-header phi values stay pinned across iterations because their
    // register is updated on the backedge.  Acyclic branch phis are released
    // after their last use like ordinary values.
    for (const Line& ln : lines) {
        if (ln.lhs.empty()) continue;
        if (ln.text.rfind("phi ", 0) == 0 && loops_.count(ln.block))
            pinned_.insert(ln.lhs);
    }
    // A value defined earlier in the emitted order can be released at its
    // last textual use even when crossing blocks.  Pin only values whose use
    // appears before their definition textually (loop backedge/out-of-order
    // blocks) or whose definition is outside a loop that consumes it (live
    // across loop iterations).
    for (const Line& ln : lines) {
        const bool is_phi = ln.text.rfind("phi ", 0) == 0;
        for (const std::string& op : ssa_operands(ln.text)) {
            auto dit = def_block.find(op);
            if (dit == def_block.end()) continue;
            ++uses_left_[op];
            if (is_phi || dit->second == ln.block) continue;
            auto dbi = block_ix_.find(dit->second);
            auto ubi = block_ix_.find(ln.block);
            bool keep = dbi == block_ix_.end() || ubi == block_ix_.end() ||
                        dbi->second > ubi->second;
            if (!keep) {
                for (const auto& lp : loops_) {
                    if (lp.second.body.count(ln.block) &&
                        !lp.second.body.count(dit->second)) {
                        keep = true;
                        break;
                    }
                }
            }
            if (keep) pinned_.insert(op);
        }
    }
    for (const auto& kv : def_block) {
        if (!uses_left_.count(kv.first)) uses_left_[kv.first] = 0;
    }
    return true;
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
        if (free_gprs <= 12) {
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
            int rd = alloc_regs(2);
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
            const Val& src = (a.kind == Val::ImmInt && a.imm == -1) ? b : a;
            int rd = alloc_regs(2);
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
        int rd = alloc_regs(2);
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
    int rd = alloc_regs(1);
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
    if (!reg_of(a, kScratchA, &ra) || !reg_of(b, kScratchB, &rb))
        return false;
    b_.emit(aisa::make_fsetp(aop, pred_no, ra, rb));
    Val bout;
    if (!pred_to_bool(pred_no, &bout)) return false;
    vals_[lhs] = bout;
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
        if (from_ty == "i1" && (to_ty == "i32" || to_ty == "i64")) {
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
            int ra = -1;
            if (!reg_of(v, kScratchA, &ra)) return false;
            int rd = alloc_regs(2);
            if (rd < 0) return false;
            b_.emit(aisa::make_sys_ext64(op == "sext", rd, ra));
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
            int rd = alloc_regs(1);
            if (rd < 0) return false;
            b_.emit(aisa::make_mov(rd, ra));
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

bool Backend::lower_call(const std::string& lhs, const std::string& rest) {
    const size_t lp = rest.find('(');
    const size_t rp = rest.rfind(')');
    if (lp == std::string::npos || rp == std::string::npos || rp < lp)
        return fail("LLVM backend: malformed call");
    const std::vector<std::string> head = words(rest.substr(0, lp));
    if (head.size() < 3) return fail("LLVM backend: malformed call head");
    const std::string ret_ty = head[1];
    const std::string name = head[2];
    // LLVM's inliner may surround an inlined helper containing allocas with
    // stacksave/stackrestore (and lifetime markers).  AISA values live in
    // registers, so these stack-management intrinsics are complete no-ops.
    if (name == "@llvm.stacksave.p0" || name == "@llvm.stackrestore.p0" ||
        name.rfind("@llvm.lifetime.", 0) == 0 ||
        name.rfind("@llvm.stacksave.", 0) == 0 ||
        name.rfind("@llvm.stackrestore.", 0) == 0)
        return true;
    const std::vector<std::string> arg_text =
        split_top(rest.substr(lp + 1, rp - lp - 1), ',');
    std::vector<Val> args;
    for (const std::string& at : arg_text) {
        if (trim(at).empty()) continue;
        std::string ty, v;
        if (!parse_typed(at, &ty, &v))
            return fail("LLVM backend: malformed call argument");
        Val val;
        if (!resolve(v, ty, &val)) return false;
        args.push_back(val);
    }
    auto int_arg = [&](size_t i, int64_t* out) -> bool {
        if (i >= args.size()) return fail("LLVM backend: missing call argument");
        if (args[i].kind != Val::ImmInt)
            return fail("LLVM backend: intrinsic argument must be a constant");
        *out = args[i].imm;
        return true;
    };
    auto reg_arg = [&](size_t i, int scratch, int* out) -> bool {
        if (i >= args.size()) return fail("LLVM backend: missing call argument");
        return reg_of(args[i], scratch, out);
    };
    // Convert a boolean/predicate or integer SSA operand to a 32-bit register.
    auto bits_arg = [&](size_t i, int scratch, int* out) -> bool {
        if (i >= args.size())
            return fail("LLVM backend: missing call argument");
        if (args[i].kind == Val::Pred) {
            b_.emit(aisa::make_p2r(scratch, args[i].reg));
            *out = scratch;
            return true;
        }
        return reg_of(args[i], scratch, out);
    };
    auto to_pred = [&](const Val& v, int scratch, int* pred_out,
                       int* temp_pred) -> bool {
        *temp_pred = -1;
        if (v.kind == Val::Pred) {
            *pred_out = v.reg;
            return true;
        }
        int ra = -1;
        if (!reg_of(v, scratch, &ra)) return false;
        int p = alloc_pred();
        if (p < 0) return false;
        b_.emit(aisa::make_alu_imm(aisa::alu::SETP_NE, p, ra, 0,
                                   aisa::TYP_U32));
        *pred_out = p;
        *temp_pred = p;
        return true;
    };

    if (name == "@aurora.cache_policy") {
        int64_t v = 0;
        if (args.size() != 1 || !int_arg(0, &v))
            return fail("LLVM backend: @aurora.cache_policy expects one "
                        "constant i32 policy");
        if (v < 0 || v >= 4)
            return fail("LLVM backend: reserved cache-policy value " +
                        std::to_string(v) + " (supported 0..3)");
        if (v != cache_policy_)
            return fail("LLVM backend: conflicting cache-policy metadata");
        cache_policy_ = static_cast<uint32_t>(v);
        return true;
    }

    // ----- subgroup / warp primitives (SPIR-V GroupNonUniform) ------------
    if (opts_.wave64 &&
        (name == "@aurora.subgroup_elect" ||
         name == "@aurora.subgroup_all_equal" ||
         name == "@aurora.subgroup_all_equal64" ||
         name == "@aurora.subgroup_ballot" ||
         name == "@aurora.subgroup_broadcast_first" ||
         name == "@aurora.subgroup_reduce" ||
         name == "@aurora.subgroup_reduce64")) {
        return fail("LLVM backend: " + name +
                    " is unsupported in the bounded wave64 target (requires "
                    "a 64-bit lane mask; use wave32 or vote/shuffle/local_id)");
    }
    if (name == "@aurora.subgroup_all" || name == "@aurora.subgroup_any") {
        if (args.size() != 1)
            return fail("LLVM backend: subgroup_all/any expects 1 argument");
        int sp = -1, tmp = -1;
        if (!to_pred(args[0], kScratchA, &sp, &tmp)) return false;
        int dp = alloc_pred();
        if (dp < 0) {
            if (tmp >= 0) free_pred(tmp);
            return false;
        }
        if (name == "@aurora.subgroup_all")
            b_.emit(aisa::make_vote_all(dp, sp));
        else
            b_.emit(aisa::make_vote_any(dp, sp));
        if (tmp >= 0) free_pred(tmp);
        Val bout;
        if (!pred_to_bool(dp, &bout)) return false;
        vals_[lhs] = bout;
        return true;
    }
    if (name == "@aurora.subgroup_elect") {
        if (!args.empty())
            return fail("LLVM backend: subgroup_elect expects no arguments");
        int dp = alloc_pred();
        if (dp < 0) return false;
        b_.emit(aisa::make_s2r(kScratchA, aisa::SR_LANEID));
        b_.emit(aisa::make_s2r(kScratchB, aisa::SR_LANEMASK));
        b_.emit(aisa::make_alu(aisa::alu::BREV, kScratchC, kScratchB, 0,
                               aisa::TYP_U32));
        b_.emit(aisa::make_alu(aisa::alu::CLZ, kScratchC, kScratchC, 0,
                               aisa::TYP_U32));
        b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, dp, kScratchA,
                               kScratchC, aisa::TYP_U32));
        Val bout;
        if (!pred_to_bool(dp, &bout)) return false;
        vals_[lhs] = bout;
        return true;
    }
    if (name == "@aurora.subgroup_all_equal") {
        if (args.size() != 2)
            return fail("LLVM backend: subgroup_all_equal expects 2 "
                        "arguments");
        int64_t is_float = 0;
        if (!int_arg(1, &is_float)) return false;
        int ra = -1;
        if (!bits_arg(0, kScratchA, &ra)) return false;
        int dp = alloc_pred();
        if (dp < 0) return false;
        if (is_float) {
            b_.emit(aisa::make_s2r(kScratchB, aisa::SR_LANEMASK));
            b_.emit(aisa::make_alu(aisa::alu::BREV, kScratchC, kScratchB,
                                   0, aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::CLZ, kScratchC, kScratchC,
                                   0, aisa::TYP_U32));
            b_.emit(aisa::make_shfl(aisa::misc::SHFL_IDX, kScratchD, ra,
                                    kScratchC));
            int cp = alloc_pred();
            if (cp < 0) {
                free_pred(dp);
                return false;
            }
            b_.emit(aisa::make_fsetp(aisa::fp::FSETP_EQ, cp, ra,
                                     kScratchD));
            b_.emit(aisa::make_vote_all(dp, cp));
            free_pred(cp);
        } else {
            b_.emit(aisa::make_s2r(kScratchB, aisa::SR_LANEMASK));
            b_.emit(aisa::make_match_any(kScratchC, ra));
            b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, dp, kScratchC,
                                   kScratchB, aisa::TYP_U32));
        }
        Val bout;
        if (!pred_to_bool(dp, &bout)) return false;
        vals_[lhs] = bout;
        return true;
    }
    if (name == "@aurora.subgroup_all_equal64") {
        if (args.size() != 1)
            return fail("LLVM backend: subgroup_all_equal64 expects 1 "
                        "argument");
        int ra = -1;
        if (!reg_pair_of(args[0], kScratchA, &ra)) return false;
        // Both 32-bit halves of every active lane must match the low/high
        // words of every other active lane.
        b_.emit(aisa::make_s2r(kScratchC, aisa::SR_LANEMASK));
        b_.emit(aisa::make_match_any(kScratchD, ra));
        b_.emit(aisa::make_match_any(kScratchE, ra + 1));
        b_.emit(aisa::make_alu(aisa::alu::AND, kScratchD, kScratchD,
                               kScratchE, aisa::TYP_U32));
        int dp = alloc_pred();
        if (dp < 0) return false;
        b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, dp, kScratchD,
                               kScratchC, aisa::TYP_U32));
        Val bout;
        if (!pred_to_bool(dp, &bout)) return false;
        vals_[lhs] = bout;
        return true;
    }
    if (name == "@aurora.subgroup_ballot") {
        if (args.size() != 1)
            return fail("LLVM backend: subgroup_ballot expects 1 argument");
        int sp = -1, tmp = -1;
        if (!to_pred(args[0], kScratchA, &sp, &tmp)) return false;
        int rd = alloc_regs(1);
        if (rd < 0) {
            if (tmp >= 0) free_pred(tmp);
            return false;
        }
        b_.emit(aisa::make_vote_ballot(rd, sp));
        if (tmp >= 0) free_pred(tmp);
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.subgroup_shfl") {
        if (args.size() != 3)
            return fail("LLVM backend: subgroup_shfl expects 3 arguments");
        int64_t mode = 0;
        if (!int_arg(2, &mode)) return false;
        if (mode < 0 || mode > 3)
            return fail("LLVM backend: subgroup_shfl mode out of range");
        uint8_t sop = aisa::misc::SHFL_IDX;
        if (mode == 1) sop = aisa::misc::SHFL_XOR;
        else if (mode == 2) sop = aisa::misc::SHFL_UP;
        else if (mode == 3) sop = aisa::misc::SHFL_DOWN;
        int ra = -1, rb = -1;
        if (!bits_arg(0, kScratchA, &ra) ||
            !bits_arg(1, kScratchB, &rb))
            return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_shfl(sop, rd, ra, rb));
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.subgroup_broadcast_first") {
        if (args.size() != 1)
            return fail("LLVM backend: subgroup_broadcast_first expects 1 "
                        "argument");
        int ra = -1;
        if (!bits_arg(0, kScratchA, &ra)) return false;
        b_.emit(aisa::make_s2r(kScratchB, aisa::SR_LANEMASK));
        b_.emit(aisa::make_alu(aisa::alu::BREV, kScratchC, kScratchB, 0,
                               aisa::TYP_U32));
        b_.emit(aisa::make_alu(aisa::alu::CLZ, kScratchC, kScratchC, 0,
                               aisa::TYP_U32));
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_shfl(aisa::misc::SHFL_IDX, rd, ra, kScratchC));
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.subgroup_reduce") {
        if (args.size() != 3)
            return fail("LLVM backend: subgroup_reduce expects 3 arguments");
        int64_t op = 0, group = 0;
        if (!int_arg(1, &op) || !int_arg(2, &group)) return false;
        if (op < 0 || op > 16)
            return fail("LLVM backend: subgroup_reduce op out of range");
        if (group < 0 || group > 2)
            return fail("LLVM backend: subgroup_reduce group operation is "
                        "not supported (Reduce/InclusiveScan/ExclusiveScan "
                        "only)");
        int ra = -1;
        if (!bits_arg(0, kScratchA, &ra)) return false;
        const bool fast_redux = group == 0 && op <= 7;
        if (fast_redux) {
            int rd = alloc_regs(1);
            if (rd < 0) return false;
            int valreg = ra;
            const bool unsigned_mm = op == 6 || op == 7;
            if (unsigned_mm) {
                materialize_u32(kScratchB, 0x80000000u);
                b_.emit(aisa::make_alu(aisa::alu::XOR, kScratchA, ra,
                                       kScratchB, aisa::TYP_U32));
                valreg = kScratchA;
            }
            uint8_t sel = aisa::redux::ADD;
            if (op == 1 || op == 6) sel = aisa::redux::MIN;
            else if (op == 2 || op == 7) sel = aisa::redux::MAX;
            else if (op == 3) sel = aisa::redux::AND;
            else if (op == 4) sel = aisa::redux::OR;
            else if (op == 5) sel = aisa::redux::XOR;
            b_.emit(aisa::make_redux(15, valreg, sel));
            b_.emit(aisa::make_mov_ur(rd, 15));
            if (unsigned_mm) {
                materialize_u32(kScratchB, 0x80000000u);
                b_.emit(aisa::make_alu(aisa::alu::XOR, rd, rd, kScratchB,
                                       aisa::TYP_U32));
            }
            vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
            return true;
        }
        // Multiplicative and floating-point reductions (and all scans) are
        // lowered to an exact per-lane walk over the 32 subgroup slots using
        // the current active mask (and a lane prefix mask for scans).  Inactive
        // lanes are identity/ignored, so no inactive value enters the result.
        uint32_t identity = 0;
        switch (op) {
            case 0: identity = 0; break;
            case 1: identity = 0x7FFFFFFFu; break;
            case 2: identity = 0x80000000u; break;
            case 3: identity = 0xFFFFFFFFu; break;
            case 4: identity = 0; break;
            case 5: identity = 0; break;
            case 6: identity = 0xFFFFFFFFu; break;
            case 7: identity = 0; break;
            case 8: identity = 1; break;
            case 9: identity = 0; break;
            case 10: identity = 0x7F800000u; break;   // +inf
            case 11: identity = 0xFF800000u; break;   // -inf
            case 12: identity = 0x3F800000u; break;   // 1.0f
            case subgroup_ops::kSMin8: identity = 0x0000007Fu; break;
            case subgroup_ops::kSMax8: identity = 0xFFFFFF80u; break;
            case subgroup_ops::kSMin16: identity = 0x00007FFFu; break;
            case subgroup_ops::kSMax16: identity = 0xFFFF8000u; break;
        }
        b_.emit(aisa::make_s2r(kImplScratch0, aisa::SR_LANEMASK));
        int condp = alloc_pred();
        if (condp < 0) return false;
        if (group != 0) {
            b_.emit(aisa::make_s2r(kScratchF, aisa::SR_LANEID));
            if (group == 1) {
                b_.emit(aisa::make_alu_imm(aisa::alu::IADD, kScratchE,
                                           kScratchF, 1, aisa::TYP_U32));
                b_.emit(aisa::make_alu(aisa::alu::BMSK, kScratchD,
                                       kScratchE, 0, aisa::TYP_U32));
                b_.emit(aisa::make_alu_imm(aisa::alu::SETP_EQ, condp,
                                           kScratchF, 31, aisa::TYP_U32));
                materialize_u32(kImplScratch1, 0xFFFFFFFFu);
                aisa::Instr ones = aisa::make_mov(kScratchD, kImplScratch1);
                ones.pe = true;
                ones.pred = static_cast<uint8_t>(condp);
                b_.emit(ones);
            } else {
                b_.emit(aisa::make_alu(aisa::alu::BMSK, kScratchD,
                                       kScratchF, 0, aisa::TYP_U32));
            }
            b_.emit(aisa::make_alu(aisa::alu::AND, kImplScratch0,
                                   kImplScratch0, kScratchD,
                                   aisa::TYP_U32));
        }
        int rd = alloc_regs(1);
        if (rd < 0) {
            free_pred(condp);
            return false;
        }
        materialize_u32(rd, identity);
        for (int s = 0; s < 32; ++s) {
            materialize_u32(kScratchB, 1u << s);
            b_.emit(aisa::make_alu(aisa::alu::AND, kScratchD,
                                   kImplScratch0, kScratchB,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SETP_NE, condp,
                                       kScratchD, 0, aisa::TYP_U32));
            materialize_u32(kScratchB, static_cast<uint32_t>(s));
            b_.emit(aisa::make_shfl(aisa::misc::SHFL_IDX, kScratchC, ra,
                                    kScratchB));
            if (op <= 8 ||
                (op >= subgroup_ops::kSMin8 &&
                 op <= subgroup_ops::kSMax16)) {
                uint8_t aop = aisa::alu::IADD;
                uint8_t typ = aisa::TYP_U32;
                // AISA's ALU signedness selector is typ[0]: 0 = signed
                // (TYP_U32 = 4 in the width table) and 1 = unsigned
                // (TYP_S32 = 5); this matches the existing clamp lowering.
                if (op == 1 || op == subgroup_ops::kSMin8 ||
                    op == subgroup_ops::kSMin16) {
                    aop = aisa::alu::MIN;
                    typ = aisa::TYP_U32;
                } else if (op == 2 || op == subgroup_ops::kSMax8 ||
                           op == subgroup_ops::kSMax16) {
                    aop = aisa::alu::MAX;
                    typ = aisa::TYP_U32;
                }
                else if (op == 3) aop = aisa::alu::AND;
                else if (op == 4) aop = aisa::alu::OR;
                else if (op == 5) aop = aisa::alu::XOR;
                else if (op == 6) { aop = aisa::alu::MIN; typ = aisa::TYP_S32; }
                else if (op == 7) { aop = aisa::alu::MAX; typ = aisa::TYP_S32; }
                else if (op == 8) aop = aisa::alu::IMUL;
                aisa::Instr ci = aisa::make_alu(aop, rd, rd, kScratchC, typ);
                ci.pe = true;
                ci.pred = static_cast<uint8_t>(condp);
                b_.emit(ci);
            } else {
                uint8_t aop = aisa::fp::FADD;
                if (op == 10) aop = aisa::fp::FMIN;
                else if (op == 11) aop = aisa::fp::FMAX;
                else if (op == 12) aop = aisa::fp::FMUL;
                aisa::Instr ci = aisa::make_fp(aop, rd, rd, kScratchC);
                ci.pe = true;
                ci.pred = static_cast<uint8_t>(condp);
                b_.emit(ci);
            }
        }
        free_pred(condp);
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.subgroup_reduce64") {
        if (args.size() != 3)
            return fail("LLVM backend: subgroup_reduce64 expects 3 "
                        "arguments");
        int64_t op = 0, group = 0;
        if (!int_arg(1, &op) || !int_arg(2, &group)) return false;
        if (!subgroup_ops::is_integer_op(static_cast<int>(op)))
            return fail("LLVM backend: subgroup_reduce64 op out of range");
        if (group < 0 || group > 2)
            return fail("LLVM backend: subgroup_reduce64 group operation is "
                        "not supported (Reduce/InclusiveScan/ExclusiveScan "
                        "only)");
        int ra = -1;
        if (!reg_pair_of(args[0], kScratchA, &ra)) return false;
        b_.emit(aisa::make_s2r(kImplScratch0, aisa::SR_LANEMASK));
        int condp = alloc_pred();
        if (condp < 0) return false;
        if (group != 0) {
            b_.emit(aisa::make_s2r(kScratchF, aisa::SR_LANEID));
            if (group == 1) {
                b_.emit(aisa::make_alu_imm(aisa::alu::IADD, kScratchE,
                                           kScratchF, 1, aisa::TYP_U32));
                b_.emit(aisa::make_alu(aisa::alu::BMSK, kScratchC,
                                       kScratchE, 0, aisa::TYP_U32));
                b_.emit(aisa::make_alu_imm(aisa::alu::SETP_EQ, condp,
                                           kScratchF, 31, aisa::TYP_U32));
                materialize_u32(kScratchD, 0xFFFFFFFFu);
                aisa::Instr ones = aisa::make_mov(kScratchC, kScratchD);
                ones.pe = true;
                ones.pred = static_cast<uint8_t>(condp);
                b_.emit(ones);
            } else {
                b_.emit(aisa::make_alu(aisa::alu::BMSK, kScratchC,
                                       kScratchF, 0, aisa::TYP_U32));
            }
            b_.emit(aisa::make_alu(aisa::alu::AND, kImplScratch0,
                                   kImplScratch0, kScratchC,
                                   aisa::TYP_U32));
        }
        int acc = alloc_regs(2);
        if (acc < 0) {
            free_pred(condp);
            return false;
        }
        materialize_i64(
            acc, subgroup_ops::identity_bits64(static_cast<int>(op)));
        // Source pair uses the reserved scratch pair R28/R29; C/D and
        // impl-scratch are 32-bit loop temporaries so only the accumulator
        // (and multiply's select candidate) consumes SSA GPR pairs.
        for (int s = 0; s < 32; ++s) {
            materialize_u32(kImplScratch1, 1u << s);
            b_.emit(aisa::make_alu(aisa::alu::AND, kScratchC,
                                   kImplScratch0, kImplScratch1,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SETP_NE, condp,
                                       kScratchC, 0, aisa::TYP_U32));
            materialize_u32(kImplScratch1, static_cast<uint32_t>(s));
            b_.emit(aisa::make_shfl(aisa::misc::SHFL_IDX, kScratchE, ra,
                                    kImplScratch1));
            b_.emit(aisa::make_shfl(aisa::misc::SHFL_IDX, kScratchF, ra + 1,
                                    kImplScratch1));
            aisa::Instr ci;
            switch (op) {
                case subgroup_ops::kAdd:
                    ci = aisa::make_alu(aisa::alu::IADD64, acc, acc,
                                        kScratchE, aisa::TYP_U32);
                    break;
                case subgroup_ops::kSMin:
                    ci = aisa::make_sys_wide64(aisa::sys::WIDE_MIN, acc, acc,
                                               kScratchE, 0);
                    break;
                case subgroup_ops::kSMax:
                    ci = aisa::make_sys_wide64(aisa::sys::WIDE_MAX, acc, acc,
                                               kScratchE, 0);
                    break;
                case subgroup_ops::kBitwiseAnd:
                    ci = aisa::make_sys(aisa::sys::AND64, acc, acc,
                                        kScratchE);
                    break;
                case subgroup_ops::kBitwiseOr:
                    ci = aisa::make_sys(aisa::sys::OR64, acc, acc,
                                        kScratchE);
                    break;
                case subgroup_ops::kBitwiseXor:
                    ci = aisa::make_sys(aisa::sys::XOR64, acc, acc,
                                        kScratchE);
                    break;
                case subgroup_ops::kUMin:
                    ci = aisa::make_sys_wide64(aisa::sys::WIDE_MIN, acc, acc,
                                               kScratchE, 1);
                    break;
                case subgroup_ops::kUMax:
                    ci = aisa::make_sys_wide64(aisa::sys::WIDE_MAX, acc, acc,
                                               kScratchE, 1);
                    break;
                case subgroup_ops::kMul:
                    ci = aisa::make_sys_wide64(aisa::sys::WIDE_MUL, acc, acc,
                                               kScratchE, 0);
                    break;
                default:
                    return fail("LLVM backend: subgroup_reduce64 op out of "
                                "range");
            }
            ci.pe = true;
            ci.pred = static_cast<uint8_t>(condp);
            b_.emit(ci);
        }
        free_pred(condp);
        vals_[lhs] = Val{Val::Reg, "i64", acc, 2, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.subgroup_local_id") {
        if (!args.empty())
            return fail("LLVM backend: subgroup_local_id expects no args");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_s2r(rd, aisa::SR_LANEID));
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.subgroup_id") {
        if (!args.empty())
            return fail("LLVM backend: subgroup_id expects no args");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_s2r(rd, aisa::SR_WARPGID));
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.num_subgroups") {
        if (!args.empty())
            return fail("LLVM backend: num_subgroups expects no args");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_s2r(kScratchA, aisa::SR_NTID_X));
        b_.emit(aisa::make_s2r(kScratchB, aisa::SR_NTID_Y));
        b_.emit(aisa::make_alu(aisa::alu::IMUL, rd, kScratchA, kScratchB,
                               aisa::TYP_U32));
        b_.emit(aisa::make_s2r(kScratchA, aisa::SR_NTID_Z));
        b_.emit(aisa::make_alu(aisa::alu::IMUL, rd, rd, kScratchA,
                               aisa::TYP_U32));
        const int32_t bias = opts_.wave64 ? 63 : 31;
        const uint8_t shift = opts_.wave64 ? 6 : 5;
        b_.emit(aisa::make_alu_imm(aisa::alu::IADD, rd, rd, bias,
                                   aisa::TYP_U32));
        b_.emit(aisa::make_alu_imm(aisa::alu::SHR, rd, rd, shift,
                                   aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.popc" || name == "@aurora.clz" ||
        name == "@aurora.brev" || name == "@aurora.ctz") {
        if (args.size() != 1)
            return fail("LLVM backend: " + name + " expects 1 argument");
        int ra = -1;
        if (!bits_arg(0, kScratchA, &ra)) return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        if (name == "@aurora.popc")
            b_.emit(aisa::make_alu(aisa::alu::POPC, rd, ra, 0,
                                   aisa::TYP_U32));
        else if (name == "@aurora.clz")
            b_.emit(aisa::make_alu(aisa::alu::CLZ, rd, ra, 0,
                                   aisa::TYP_U32));
        else if (name == "@aurora.brev")
            b_.emit(aisa::make_alu(aisa::alu::BREV, rd, ra, 0,
                                   aisa::TYP_U32));
        else {
            b_.emit(aisa::make_alu(aisa::alu::BREV, rd, ra, 0,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::CLZ, rd, rd, 0,
                                   aisa::TYP_U32));
        }
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }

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
        if (opts_.dispatch_base) {
            // vkCmdDispatchBase offsets the workgroup ID: gl_GlobalInvocationID
            // = (dispatchWorkgroup + baseGroup) * workgroupSize + localID.
            // kImplScratch0 still holds NTID from the IMAD above.
            b_.emit(aisa::make_ldc(
                kImplScratch1,
                static_cast<int32_t>(abi::HEADER_BASE_GROUP + comp * 4),
                aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::IMUL, kImplScratch1,
                                   kImplScratch1, kImplScratch0));
            b_.emit(aisa::make_alu(aisa::alu::IADD, rd, rd, kImplScratch1));
        }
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
        if (!local && !num && opts_.dispatch_base) {
            b_.emit(aisa::make_ldc(
                kImplScratch0,
                static_cast<int32_t>(abi::HEADER_BASE_GROUP + comp * 4),
                aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::IADD, rd, rd, kImplScratch0));
        }
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.local_index") {
        // gl_LocalInvocationIndex is the linear thread index inside the
        // workgroup. AISA maps threads to (warp, lane) with lane fastest, so
        // this is warp * 32 + lane for both 1-D and multi-dimensional blocks.
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_s2r(rd, aisa::SR_WARPGID));
        b_.emit(aisa::make_alu_imm(aisa::alu::SHL, rd, rd,
                                   opts_.wave64 ? 6 : 5));
        b_.emit(aisa::make_s2r(kImplScratch0, aisa::SR_LANEID));
        b_.emit(aisa::make_alu(aisa::alu::IADD, rd, rd, kImplScratch0));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.graphics_invocation_index") {
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        if (!graphics_enabled_)
            return fail("LLVM backend: graphics invocation index used outside "
                        "a graphics stage");
        b_.emit(aisa::make_s2r(rd, aisa::SR_TID_X));
        b_.emit(aisa::make_s2r(kImplScratch0, aisa::SR_NTID_X));
        b_.emit(aisa::make_s2r(kImplScratch1, aisa::SR_CTAID_X));
        aisa::Instr imad = aisa::make_alu(aisa::alu::IMAD, rd, kImplScratch1,
                                          kImplScratch0);
        imad.rc = static_cast<uint8_t>(rd);
        b_.emit(imad);
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.graphics_invocation_count") {
        if (!graphics_enabled_)
            return fail("LLVM backend: graphics invocation count used outside "
                        "a graphics stage");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(rd, static_cast<int32_t>(
                                       abi::GRAPHICS_INVOCATION_COUNT),
                               aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.vertex_index") {
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        if (!graphics_enabled_) return fail("LLVM backend: vertex_index used "
                                            "outside a graphics stage");
        b_.emit(aisa::make_s2r(rd, aisa::SR_TID_X));
        b_.emit(aisa::make_s2r(kImplScratch0, aisa::SR_NTID_X));
        b_.emit(aisa::make_s2r(kImplScratch1, aisa::SR_CTAID_X));
        aisa::Instr imad = aisa::make_alu(aisa::alu::IMAD, rd, kImplScratch1,
                                          kImplScratch0);
        imad.rc = static_cast<uint8_t>(rd);
        b_.emit(imad);
        // VertexIndex = staged record index + firstVertex (or the minimum
        // effective index of an indexed draw).  The staging ABI publishes
        // the base in GRAPHICS_VERTEX_INDEX_BASE.
        int rb = alloc_regs(1);
        if (rb < 0) return false;
        b_.emit(aisa::make_ldc(rb,
                               static_cast<int32_t>(
                                   abi::GRAPHICS_VERTEX_INDEX_BASE),
                               aisa::TYP_U32));
        b_.emit(aisa::make_alu(aisa::alu::IADD, rd, rd, rb, aisa::TYP_U32));
        free_regs(rb, 1);
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.instance_index") {
        if (!graphics_enabled_)
            return fail("LLVM backend: instance_index used outside a graphics "
                        "stage");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(rd,
                               static_cast<int32_t>(
                                   abi::GRAPHICS_INSTANCE_INDEX),
                               aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.base_vertex" || name == "@aurora.base_instance" ||
        name == "@aurora.draw_index") {
        if (!graphics_enabled_)
            return fail("LLVM backend: shader draw-parameter builtin used "
                        "outside a graphics stage");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        const uint32_t off =
            name == "@aurora.base_vertex" ? abi::GRAPHICS_BASE_VERTEX
            : name == "@aurora.base_instance" ? abi::GRAPHICS_BASE_INSTANCE
                                              : abi::GRAPHICS_DRAW_INDEX;
        b_.emit(aisa::make_ldc(rd, static_cast<int32_t>(off), aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.view_index") {
        if (!graphics_enabled_)
            return fail("LLVM backend: view_index used outside a graphics "
                        "stage");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(rd,
                               static_cast<int32_t>(
                                   abi::GRAPHICS_VIEW_INDEX),
                               aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.push_i32" || name == "@aurora.push_f32") {
        int64_t off = 0;
        if (!int_arg(0, &off)) return false;
        if (off < 0 || off > 0x800)
            return fail("LLVM backend: push-constant offset out of range");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(rd, static_cast<int32_t>(abi::PUSH_CONSTANT + off),
                               aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.inline_i32" || name == "@aurora.inline_f32") {
        // Vulkan 1.3 inline uniform block data is copied into the constant
        // bank; constant-indexed shader reads lower to LDC at the absolute
        // byte offset assigned in the ABI's inline table.
        int64_t off = 0;
        if (!int_arg(0, &off)) return false;
        if (off < static_cast<int64_t>(abi::INLINE_UNIFORM_TABLE) ||
            off + 4 > static_cast<int64_t>(abi::INLINE_UNIFORM_TABLE) +
                           static_cast<int64_t>(abi::INLINE_UNIFORM_CAPACITY))
            return fail("LLVM backend: inline uniform block constant offset "
                        "out of range");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(rd, static_cast<int32_t>(off),
                               aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.atomic_i32") {
        if (args.size() != 7)
            return fail("LLVM backend: @aurora.atomic_i32 expects 7 arguments");
        if (args[0].kind != Val::Ptr)
            return fail("LLVM backend: atomic address is not a pointer");
        const Val& p = args[0];
        const bool physical32 = p.space == Val::Space::Physical;
        if (p.space != Val::Space::Global && p.space != Val::Space::Shared &&
            !physical32)
            return fail("LLVM backend: atomics require a global (storage "
                        "buffer), shared or PhysicalStorageBuffer pointer");
        if (p.const_offset % 4 != 0)
            return fail("LLVM backend: atomic address is not 4-byte aligned "
                        "(constant offset " +
                        std::to_string(p.const_offset) + ")");
        int physical_guard32 = -1;
        if (physical32 &&
            !physical_guard_begin(p, 4, p.const_offset, &physical_guard32))
            return false;
        int64_t selector = 0, typ = 0, scope = 0, semantics = 0;
        if (!int_arg(3, &selector) || !int_arg(4, &typ) ||
            !int_arg(5, &scope) || !int_arg(6, &semantics))
            return false;
        if (selector < 0 || selector > 7)
            return fail("LLVM backend: unsupported atomic selector " +
                        std::to_string(selector));
        if (typ != aisa::TYP_U32 && typ != aisa::TYP_S32)
            return fail("LLVM backend: @aurora.atomic_i32 only supports "
                        "32-bit atomics (TYP_U32/TYP_S32); use "
                        "@aurora.atomic_i64 for the bounded 64-bit "
                        "ADD/EXCH/CAS subset");
        if (scope < 1 || scope > 4)
            return fail("LLVM backend: unsupported SPIR-V atomic scope " +
                        std::to_string(scope) +
                        " (Device/Workgroup/Subgroup/Invocation only)");
        if ((semantics & ~0x1E) != 0)
            return fail("LLVM backend: unsupported SPIR-V atomic semantics 0x" +
                        std::to_string(semantics) +
                        " (Acquire/Release/AcquireRelease/"
                        "SequentiallyConsistent only)");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        // AISA v1 atomics have no byte offset in imm18 (the RTL requires
        // imm18[17:3] = 0), so fold a constant pointer offset into a private
        // address register/pair instead.
        int ra = p.reg;
        int addr_temp = -1, addr_temp_n = 0;
        if (p.space == Val::Space::Global ||
            p.space == Val::Space::Physical) {
            if (ra < 0 || (ra & 1) != 0)
                return fail("LLVM backend: global/physical atomic address "
                            "pair must be an aligned register pair");
            if (p.const_offset != 0) {
                const int tmp = alloc_regs(2);
                if (tmp < 0) return false;
                b_.emit(aisa::make_mov(tmp, ra));
                b_.emit(aisa::make_mov(tmp + 1, ra + 1));
                materialize_int(kScratchC, p.const_offset);
                add_to_pair(tmp, kScratchC);
                ra = tmp;
                addr_temp = tmp;
                addr_temp_n = 2;
            }
        } else {
            if (ra < 0) ra = 0;
            if (p.const_offset != 0) {
                const int tmp = alloc_regs(1);
                if (tmp < 0) return false;
                if (ra > 0)
                    b_.emit(aisa::make_mov(tmp, ra));
                else
                    b_.emit(aisa::make_mov_imm(tmp, 0));
                b_.emit(aisa::make_alu_imm(aisa::alu::IADD, tmp, tmp,
                                           static_cast<int32_t>(
                                               p.const_offset)));
                ra = tmp;
                addr_temp = tmp;
                addr_temp_n = 1;
            }
        }
        int rv = -1, rcmp = 0;
        if (reg_of(args[1], kScratchA, &rv)) {
            if (selector == aisa::atom::CAS &&
                !reg_of(args[2], kScratchB, &rcmp))
                return false;
        } else {
            return false;
        }
        const uint8_t atyp = static_cast<uint8_t>(typ);
        const uint8_t asel = static_cast<uint8_t>(selector);
        b_.emit(p.space == Val::Space::Shared
                    ? aisa::make_atoms(rd, ra, rv, rcmp, atyp, asel)
                    : aisa::make_atom(rd, ra, rv, rcmp, atyp, asel));
        if (addr_temp >= 0) free_regs(addr_temp, addr_temp_n);
        physical_guard_end(physical_guard32);
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.atomic_i64") {
        if (args.size() != 7 && args.size() != 8)
            return fail("LLVM backend: @aurora.atomic_i64 expects 7 or 8 "
                        "arguments");
        if (args[0].kind != Val::Ptr)
            return fail("LLVM backend: atomic address is not a pointer");
        const Val& p = args[0];
        const bool physical64 = p.space == Val::Space::Physical;
        if (p.space != Val::Space::Global && p.space != Val::Space::Shared &&
            !physical64)
            return fail("LLVM backend: 64-bit atomics require a global "
                        "(storage buffer), shared or PhysicalStorageBuffer "
                        "pointer");
        if (p.const_offset % 8 != 0)
            return fail("LLVM backend: 64-bit atomic address is not 8-byte "
                        "aligned (constant offset " +
                        std::to_string(p.const_offset) + ")");
        int physical_guard64 = -1;
        if (physical64 &&
            !physical_guard_begin(p, 8, p.const_offset, &physical_guard64))
            return false;
        int64_t selector = 0, typ = 0, scope = 0, semantics = 0;
        if (!int_arg(3, &selector) || !int_arg(4, &typ) ||
            !int_arg(5, &scope) || !int_arg(6, &semantics))
            return false;
        if (selector < 0 || selector > 7)
            return fail("LLVM backend: unsupported 64-bit atomic selector " +
                        std::to_string(selector));
        bool signed_arg = false;
        if (args.size() == 8) {
            int64_t sgn = 0;
            if (!int_arg(7, &sgn) || (sgn != 0 && sgn != 1))
                return fail("LLVM backend: @aurora.atomic_i64 signed flag "
                            "must be 0 or 1");
            signed_arg = sgn != 0;
        }
        if (signed_arg && selector != aisa::atom::MIN &&
            selector != aisa::atom::MAX)
            return fail("LLVM backend: 64-bit atomic signed modifier is "
                        "defined only for MIN/MAX");
        if (typ != aisa::TYP_U64)
            return fail("LLVM backend: @aurora.atomic_i64 requires TYP_U64 "
                        "(signed 64-bit MIN/MAX use the signed flag)");
        if (scope < 1 || scope > 4)
            return fail("LLVM backend: unsupported SPIR-V atomic scope " +
                        std::to_string(scope) +
                        " (Device/Workgroup/Subgroup/Invocation only)");
        if ((semantics & ~0x1E) != 0)
            return fail("LLVM backend: unsupported SPIR-V atomic semantics 0x" +
                        std::to_string(semantics) +
                        " (Acquire/Release/AcquireRelease/"
                        "SequentiallyConsistent only)");
        const bool shared = p.space == Val::Space::Shared;
        if (!shared && (p.reg < 0 || (p.reg & 1) != 0))
            return fail("LLVM backend: global/BDA atomic address pair must be "
                        "an aligned register pair");
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        int ra = p.reg;
        int addr_temp = -1, addr_temp_n = 0;
        if (shared) {
            if (ra < 0) ra = 0;
            if (p.const_offset != 0) {
                const int tmp = alloc_regs(1);
                if (tmp < 0) return false;
                if (ra > 0)
                    b_.emit(aisa::make_mov(tmp, ra));
                else
                    b_.emit(aisa::make_mov_imm(tmp, 0));
                if (p.const_offset >= -(1LL << 17) &&
                    p.const_offset <= ((1LL << 17) - 1)) {
                    b_.emit(aisa::make_alu_imm(
                        aisa::alu::IADD, tmp, tmp,
                        static_cast<int32_t>(p.const_offset),
                        aisa::TYP_U32));
                } else {
                    materialize_int(kScratchC, p.const_offset);
                    b_.emit(aisa::make_alu(aisa::alu::IADD, tmp, tmp,
                                           kScratchC, aisa::TYP_U32));
                }
                ra = tmp;
                addr_temp = tmp;
                addr_temp_n = 1;
            }
        } else if (p.const_offset != 0) {
            const int tmp = alloc_regs(2);
            if (tmp < 0) return false;
            b_.emit(aisa::make_mov(tmp, ra));
            b_.emit(aisa::make_mov(tmp + 1, ra + 1));
            materialize_int(kScratchC, p.const_offset);
            add_to_pair(tmp, kScratchC);
            ra = tmp;
            addr_temp = tmp;
            addr_temp_n = 2;
        }
        int rv = -1, rcmp = 0;
        if (!reg_pair_of(args[1], kImplScratch0, &rv)) return false;
        if (selector == aisa::atom::CAS &&
            !reg_pair_of(args[2], kScratchE, &rcmp))
            return false;
        const uint8_t atsel = static_cast<uint8_t>(selector);
        if (shared)
            b_.emit(aisa::make_atoms(rd, ra, rv, rcmp, aisa::TYP_U64, atsel,
                                     signed_arg));
        else
            b_.emit(aisa::make_atom(rd, ra, rv, rcmp, aisa::TYP_U64, atsel,
                                    signed_arg));
        if (addr_temp >= 0) free_regs(addr_temp, addr_temp_n);
        physical_guard_end(physical_guard64);
        vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.buffer_range") {
        int64_t slot = 0;
        if (!int_arg(0, &slot)) return false;
        if (slot < 0 || slot + 16 > 0x800)
            return fail("LLVM backend: descriptor range slot out of range");
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(rd, static_cast<int32_t>(slot + 8),
                               aisa::TYP_U32));
        b_.emit(aisa::make_ldc(rd + 1, static_cast<int32_t>(slot + 12),
                               aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.buffer_array_range") {
        int64_t slot = 0, count = 0;
        if (!int_arg(0, &slot) || !int_arg(2, &count)) return false;
        if (count < 1 || count > 32)
            return fail("LLVM backend: descriptor array count " +
                        std::to_string(count) + " is outside 1..32");
        if (slot < 0 || slot + 16 * count > 0x800)
            return fail("LLVM backend: descriptor array slot out of range");
        int idx = -1;
        if (!reg_arg(1, kScratchA, &idx)) return false;
        const int rd = alloc_regs(2);
        if (rd < 0) return false;
        b_.emit(aisa::make_mov_imm(rd, 0));
        b_.emit(aisa::make_mov_imm(rd + 1, 0));
        const int pred = alloc_pred();
        if (pred < 0) return false;
        for (int64_t i = 0; i < count; ++i) {
            const int64_t off = slot + 16 * i + 8;
            b_.emit(aisa::make_ldc(kScratchB,
                                   static_cast<int32_t>(off), aisa::TYP_U32));
            b_.emit(aisa::make_ldc(kScratchC,
                                   static_cast<int32_t>(off + 4),
                                   aisa::TYP_U32));
            materialize_int(kScratchD, i);
            b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, pred, idx, kScratchD,
                                   aisa::TYP_U32));
            aisa::Instr lo = aisa::make_mov(rd, kScratchB);
            lo.pe = true;
            lo.pred = static_cast<uint8_t>(pred);
            b_.emit(lo);
            aisa::Instr hi = aisa::make_mov(rd + 1, kScratchC);
            hi.pe = true;
            hi.pred = static_cast<uint8_t>(pred);
            b_.emit(hi);
        }
        free_pred(pred);
        vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.null_load_ptr" || name == "@aurora.null_store_ptr") {
        if (!args.empty())
            return fail("LLVM backend: " + name + " expects no arguments");
        const uint32_t off = name == "@aurora.null_load_ptr"
                                 ? abi::ROBUST_NULL_LOAD_ADDR
                                 : abi::ROBUST_NULL_STORE_ADDR;
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(rd, static_cast<int32_t>(off), aisa::TYP_U32));
        b_.emit(aisa::make_ldc(rd + 1, static_cast<int32_t>(off + 4),
                               aisa::TYP_U32));
        vals_[lhs] = Val{Val::Ptr, "ptr", rd, 2, 0, 0, 0,
                         Val::Space::Global};
        return true;
    }
    if (name == "@aurora.buffer" || name == "@aurora.uniform_buffer") {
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
        v.space = Val::Space::Global;
        vals_[lhs] = v;
        return true;
    }
    if (name == "@aurora.buffer_array" || name == "@aurora.uniform_buffer_array") {
        // Dynamic descriptor-array selection.  AISA LDC has an immediate
        // offset, so the compiler selects the pair for `index` from the
        // compile-time-known descriptorCount slots.  This works on both the
        // RefBackend and the RTL (SETP + predicated MOV are in the RTL
        // subset).  Unwritten slots stay zero and fault on first use.
        int64_t slot = 0, count = 0;
        if (!int_arg(0, &slot) || !int_arg(2, &count)) return false;
        if (count < 1 || count > 32)
            return fail("LLVM backend: descriptor array count " +
                        std::to_string(count) + " is outside 1..32");
        if (slot < 0 || slot + 16 * count > 0x800)
            return fail("LLVM backend: descriptor array slot out of range");
        int idx = -1;
        if (!reg_arg(1, kScratchA, &idx)) return false;
        const int rd = alloc_regs(2);
        if (rd < 0) return false;
        b_.emit(aisa::make_mov_imm(rd, 0));
        b_.emit(aisa::make_mov_imm(rd + 1, 0));
        const int pred = alloc_pred();
        if (pred < 0) return false;
        for (int64_t i = 0; i < count; ++i) {
            const int64_t off = slot + 16 * i;
            b_.emit(aisa::make_ldc(kScratchB,
                                   static_cast<int32_t>(off), aisa::TYP_U32));
            b_.emit(aisa::make_ldc(kScratchC,
                                   static_cast<int32_t>(off + 4),
                                   aisa::TYP_U32));
            materialize_int(kScratchD, i);
            b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, pred, idx, kScratchD,
                                   aisa::TYP_U32));
            aisa::Instr lo = aisa::make_mov(rd, kScratchB);
            lo.pe = true;
            lo.pred = static_cast<uint8_t>(pred);
            b_.emit(lo);
            aisa::Instr hi = aisa::make_mov(rd + 1, kScratchC);
            hi.pe = true;
            hi.pred = static_cast<uint8_t>(pred);
            b_.emit(hi);
        }
        free_pred(pred);
        Val v;
        v.kind = Val::Ptr;
        v.ty = "ptr";
        v.reg = rd;
        v.nregs = 2;
        v.space = Val::Space::Global;
        vals_[lhs] = v;
        return true;
    }
    if (name == "@aurora.shared") {
        int64_t off = 0;
        if (!int_arg(0, &off)) return false;
        Val v;
        v.kind = Val::Ptr;
        v.ty = "ptr";
        v.reg = 0;  // R0 is the hardwired zero base for LDS/STS
        v.nregs = 0;
        v.const_offset = static_cast<int>(off);
        v.space = Val::Space::Shared;
        vals_[lhs] = v;
        return true;
    }
    if (name == "@aurora.shared_ptr") {
        if (args.size() != 1)
            return fail("LLVM backend: @aurora.shared_ptr expects 1 argument");
        int off = -1;
        if (!reg_arg(0, kScratchA, &off)) return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_mov(rd, off));
        Val v;
        v.kind = Val::Ptr;
        v.ty = "ptr";
        v.reg = rd;
        v.nregs = 1;
        v.const_offset = 0;
        v.space = Val::Space::Shared;
        vals_[lhs] = v;
        return true;
    }
    if (name == "@aurora.shared_offset") {
        if (args.size() != 1)
            return fail("LLVM backend: @aurora.shared_offset expects 1 "
                        "argument");
        if (args[0].kind != Val::Ptr || args[0].space != Val::Space::Shared)
            return fail("LLVM backend: @aurora.shared_offset requires a "
                        "Workgroup pointer");
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        if (args[0].reg > 0) {
            b_.emit(aisa::make_mov(rd, args[0].reg));
            if (args[0].const_offset != 0)
                b_.emit(aisa::make_alu_imm(
                    aisa::alu::IADD, rd, rd,
                    static_cast<int32_t>(args[0].const_offset),
                    aisa::TYP_U32));
        } else if (args[0].const_offset != 0) {
            materialize_int(rd, args[0].const_offset);
        } else {
            b_.emit(aisa::make_mov_imm(rd, 0));
        }
        vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.buffer_ptr") {
        if (args.size() != 1)
            return fail("LLVM backend: @aurora.buffer_ptr expects 1 argument");
        if (args[0].ty != "i64" ||
            (args[0].kind != Val::Reg && args[0].kind != Val::ImmInt))
            return fail("LLVM backend: @aurora.buffer_ptr requires an i64 "
                        "address");
        int ra = -1;
        if (!reg_pair_of(args[0], kImplScratch0, &ra)) return false;
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        b_.emit(aisa::make_mov(rd, ra));
        b_.emit(aisa::make_mov(rd + 1, ra + 1));
        Val v;
        v.kind = Val::Ptr;
        v.ty = "ptr";
        v.reg = rd;
        v.nregs = 2;
        v.const_offset = 0;
        v.space = Val::Space::Global;
        vals_[lhs] = v;
        return true;
    }
    if (name == "@aurora.stage_in" || name == "@aurora.stage_out") {
        const bool in = name == "@aurora.stage_in";
        int64_t base = 0;
        if (!int_arg(0, &base)) return false;
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        const uint32_t slot = in ? abi::GRAPHICS_IN_BASE : abi::GRAPHICS_OUT_BASE;
        const uint32_t stride = in ? graphics_.input_stride
                                   : graphics_.output_stride;
        b_.emit(aisa::make_ldc(rd, static_cast<int32_t>(slot), aisa::TYP_U32));
        b_.emit(aisa::make_ldc(rd + 1, static_cast<int32_t>(slot + 4),
                               aisa::TYP_U32));
        b_.emit(aisa::make_s2r(kScratchA, aisa::SR_TID_X));
        b_.emit(aisa::make_s2r(kScratchB, aisa::SR_NTID_X));
        b_.emit(aisa::make_s2r(kScratchC, aisa::SR_CTAID_X));
        // invocation = tid + ctaid * ntid
        aisa::Instr imad =
            aisa::make_alu(aisa::alu::IMAD, kScratchB, kScratchC, kScratchB);
        imad.rc = static_cast<uint8_t>(kScratchA);
        b_.emit(imad);
        materialize_int(kScratchA, stride);
        if (opts_.narrow_addresses) {
            // The RTL has no IMAD.WIDE; the graphics staging aperture is
            // 32-bit, so add the byte offset into the low word.
            b_.emit(aisa::make_alu(aisa::alu::IMUL, kScratchA, kScratchB,
                                   kScratchA));
            b_.emit(aisa::make_alu(aisa::alu::IADD, rd, kScratchA, rd));
        } else {
            b_.emit(aisa::make_imad_wide(rd, kScratchB, kScratchA, rd));
        }
        Val v;
        v.kind = Val::Ptr;
        v.ty = "ptr";
        v.reg = rd;
        v.nregs = 2;
        v.const_offset = static_cast<int>(base);
        v.space = in ? Val::Space::StageIn : Val::Space::StageOut;
        vals_[lhs] = v;
        return true;
    }
    if (name == "@aurora.barrier") {
        b_.emit(aisa::make_bar_sync());
        return true;
    }
    if (name == "@aurora.barrier_scoped") {
        int64_t scope = 0, order = 0;
        if (!int_arg(0, &scope) || !int_arg(1, &order))
            return false;
        if (scope < 0 || scope > 2 || order < 0 || order > 3)
            return fail("LLVM backend: invalid scoped barrier scope/order");
        if (order != 1)
            b_.emit(aisa::make_membar(static_cast<uint32_t>(scope),
                                      static_cast<uint32_t>(order)));
        b_.emit(aisa::make_bar_sync());
        return true;
    }
    if (name == "@aurora.memory_barrier") {
        int64_t scope = 0, order = 0;
        if (!int_arg(0, &scope) || !int_arg(1, &order))
            return false;
        if (scope < 0 || scope > 2 || order < 0 || order > 3)
            return fail("LLVM backend: invalid memory_barrier scope/order");
        if (order != 1)
            b_.emit(aisa::make_membar(static_cast<uint32_t>(scope),
                                      static_cast<uint32_t>(order)));
        return true;
    }
    if (name == "@aurora.f16_to_f32") {
        int ra = -1;
        if (!reg_arg(0, kScratchA, &ra)) return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_fp1(aisa::fp::F2F_F32, rd, ra));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.f32_to_f16") {
        int ra = -1;
        if (!reg_arg(0, kScratchA, &ra)) return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_fp1(aisa::fp::F2F_F16, rd, ra));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.dot_i8" || name == "@aurora.dot_u8" ||
        name == "@aurora.dot_i8_sat" || name == "@aurora.dot_u8_sat" ||
        name == "@aurora.dot_i8x4" || name == "@aurora.dot_u8x4")
        return intrinsic_dot(name, ret_ty, args, lhs);
    if (name == "@aurora.coop_fill") {
        int64_t tile = 0, bits = 0;
        if (!int_arg(0, &tile) || !int_arg(1, &bits)) return false;
        return coop_fill(static_cast<int>(tile), static_cast<uint32_t>(bits));
    }
    if (name == "@aurora.coop_copy") {
        int64_t dst = 0, src = 0;
        if (!int_arg(0, &dst) || !int_arg(1, &src)) return false;
        return coop_copy(static_cast<int>(dst), static_cast<int>(src));
    }
    if (name == "@aurora.coop_load") {
        int64_t tile = 0, slot = 0, base = 0, stride = 0, layout = 0,
                ebytes = 0;
        if (!int_arg(0, &tile) || !int_arg(1, &slot) || !int_arg(2, &base) ||
            !int_arg(4, &stride) || !int_arg(5, &layout) ||
            !int_arg(6, &ebytes))
            return false;
        int dyn = -1;
        if (args.size() > 3 && args[3].kind != Val::ImmInt) {
            if (!reg_arg(3, kScratchA, &dyn)) return false;
        } else if (args.size() > 3 && args[3].imm != 0) {
            materialize_int(kScratchA, args[3].imm);
            dyn = kScratchA;
        }
        return coop_load(static_cast<int>(tile), static_cast<int>(slot),
                         static_cast<int>(base), dyn, static_cast<int>(stride),
                         static_cast<int>(layout), static_cast<int>(ebytes));
    }
    if (name == "@aurora.coop_store") {
        int64_t slot = 0, base = 0, stride = 0, layout = 0, ebytes = 0,
                tile = 0;
        if (!int_arg(0, &slot) || !int_arg(1, &base) || !int_arg(3, &stride) ||
            !int_arg(4, &layout) || !int_arg(5, &ebytes) || !int_arg(6, &tile))
            return false;
        int dyn = -1;
        if (args.size() > 2 && args[2].kind != Val::ImmInt) {
            if (!reg_arg(2, kScratchA, &dyn)) return false;
        } else if (args.size() > 2 && args[2].imm != 0) {
            materialize_int(kScratchA, args[2].imm);
            dyn = kScratchA;
        }
        return coop_store(static_cast<int>(slot), static_cast<int>(base), dyn,
                          static_cast<int>(stride), static_cast<int>(layout),
                          static_cast<int>(ebytes), static_cast<int>(tile));
    }
    if (name == "@aurora.coop_muladd") {
        int64_t dst = 0, a = 0, b = 0, c = 0, integer = 0;
        if (!int_arg(0, &dst) || !int_arg(1, &a) || !int_arg(2, &b) ||
            !int_arg(3, &c) || !int_arg(4, &integer))
            return false;
        return coop_muladd(static_cast<int>(dst), static_cast<int>(a),
                           static_cast<int>(b), static_cast<int>(c),
                           integer != 0);
    }
    if (name == "@aurora.storage_image_load" ||
        name == "@aurora.storage_image_store" ||
        name == "@aurora.storage_image_dim" ||
        name == "@aurora.storage_image_format" ||
        name == "@aurora.storage_image_meta" ||
        name == "@aurora.storage_image_load_array" ||
        name == "@aurora.storage_image_store_array" ||
        name == "@aurora.storage_image_dim_array" ||
        name == "@aurora.storage_image_load_u32" ||
        name == "@aurora.storage_image_store_u32" ||
        name == "@aurora.storage_image_load_u32_array" ||
        name == "@aurora.storage_image_store_u32_array" ||
        name == "@aurora.storage_image_load_b8" ||
        name == "@aurora.storage_image_store_b8" ||
        name == "@aurora.storage_image_load_b8_array" ||
        name == "@aurora.storage_image_store_b8_array" ||
        name == "@aurora.storage_image_load_b16" ||
        name == "@aurora.storage_image_store_b16" ||
        name == "@aurora.storage_image_load_b16_array" ||
        name == "@aurora.storage_image_store_b16_array" ||
        name == "@aurora.storage_image_load_rgba16f" ||
        name == "@aurora.storage_image_store_rgba16f" ||
        name == "@aurora.storage_image_load_rgba16f_array" ||
        name == "@aurora.storage_image_store_rgba16f_array" ||
        name == "@aurora.storage_image_load_pair" ||
        name == "@aurora.storage_image_store_pair" ||
        name == "@aurora.storage_image_load_pair_array" ||
        name == "@aurora.storage_image_store_pair_array" ||
        name == "@aurora.storage_image_load_quad_w0" ||
        name == "@aurora.storage_image_load_quad_w1" ||
        name == "@aurora.storage_image_load_quad_w2" ||
        name == "@aurora.storage_image_load_quad_w3" ||
        name == "@aurora.storage_image_load_quad_w0_array" ||
        name == "@aurora.storage_image_load_quad_w1_array" ||
        name == "@aurora.storage_image_load_quad_w2_array" ||
        name == "@aurora.storage_image_load_quad_w3_array" ||
        name == "@aurora.storage_image_store_quad_lo" ||
        name == "@aurora.storage_image_store_quad_hi" ||
        name == "@aurora.storage_image_store_quad_lo_array" ||
        name == "@aurora.storage_image_store_quad_hi_array" ||
        name == "@aurora.storage_image_atomic" ||
        name == "@aurora.storage_image_atomic_array" ||
        name == "@aurora.storage_image_atomic_s32" ||
        name == "@aurora.storage_image_atomic_s32_array") {
        const bool is_array =
            name == "@aurora.storage_image_load_array" ||
            name == "@aurora.storage_image_store_array" ||
            name == "@aurora.storage_image_dim_array" ||
            name == "@aurora.storage_image_format_array" ||
            name == "@aurora.storage_image_meta_array" ||
            name == "@aurora.storage_image_load_u32_array" ||
            name == "@aurora.storage_image_store_u32_array" ||
            name == "@aurora.storage_image_load_b8_array" ||
            name == "@aurora.storage_image_store_b8_array" ||
            name == "@aurora.storage_image_load_b16_array" ||
            name == "@aurora.storage_image_store_b16_array" ||
            name == "@aurora.storage_image_load_rgba16f_array" ||
            name == "@aurora.storage_image_store_rgba16f_array" ||
            name == "@aurora.storage_image_load_pair_array" ||
            name == "@aurora.storage_image_store_pair_array" ||
            name == "@aurora.storage_image_load_quad_w0_array" ||
            name == "@aurora.storage_image_load_quad_w1_array" ||
            name == "@aurora.storage_image_load_quad_w2_array" ||
            name == "@aurora.storage_image_load_quad_w3_array" ||
            name == "@aurora.storage_image_store_quad_lo_array" ||
            name == "@aurora.storage_image_store_quad_hi_array" ||
            name == "@aurora.storage_image_atomic_array" ||
            name == "@aurora.storage_image_atomic_s32_array";
        const bool is_atomic = name == "@aurora.storage_image_atomic" ||
                               name == "@aurora.storage_image_atomic_array" ||
                               name == "@aurora.storage_image_atomic_s32" ||
                               name == "@aurora.storage_image_atomic_s32_array";
        const bool is_atomic_s32 =
            name == "@aurora.storage_image_atomic_s32" ||
            name == "@aurora.storage_image_atomic_s32_array";
        const bool is_rgba16f =
            name == "@aurora.storage_image_load_rgba16f" ||
            name == "@aurora.storage_image_store_rgba16f" ||
            name == "@aurora.storage_image_load_rgba16f_array" ||
            name == "@aurora.storage_image_store_rgba16f_array" ||
            name == "@aurora.storage_image_load_pair" ||
            name == "@aurora.storage_image_store_pair" ||
            name == "@aurora.storage_image_load_pair_array" ||
            name == "@aurora.storage_image_store_pair_array";
        const bool is_quad_load_w =
            name.find("storage_image_load_quad_w") != std::string::npos;
        const bool is_quad_store =
            name.find("storage_image_store_quad_") != std::string::npos;
        const bool is_quad = is_quad_load_w || is_quad_store;
        const bool is_quad_hi = name.find("quad_hi") != std::string::npos;
        const bool is_quad_lo = is_quad_store && !is_quad_hi;
        int quad_word = 0;
        if (is_quad_load_w)
            quad_word = name[name.find("quad_w") + 6] - '0';
        else if (is_quad_hi)
            quad_word = 2;
        const bool is_b8 =
            name == "@aurora.storage_image_load_b8" ||
            name == "@aurora.storage_image_store_b8" ||
            name == "@aurora.storage_image_load_b8_array" ||
            name == "@aurora.storage_image_store_b8_array";
        const bool is_b16 =
            name == "@aurora.storage_image_load_b16" ||
            name == "@aurora.storage_image_store_b16" ||
            name == "@aurora.storage_image_load_b16_array" ||
            name == "@aurora.storage_image_store_b16_array";
        const bool is_dim = name == "@aurora.storage_image_dim" ||
                            name == "@aurora.storage_image_dim_array";
        int64_t desc = 0, count = 1;
        if (!int_arg(0, &desc)) return false;
        if (is_array && !int_arg(1, &count)) return false;
        if (count < 1 || count > 32)
            return fail("LLVM backend: storage-image descriptor array count " +
                        std::to_string(count) + " is outside 1..32");
        if (desc < 0 ||
            desc + count * static_cast<int64_t>(
                              abi::STORAGE_IMAGE_DESCRIPTOR_BYTES) >
                0x10000)
            return fail(
                "LLVM backend: storage-image descriptor offset out of range");
        const bool is_format = name == "@aurora.storage_image_format" ||
                               name == "@aurora.storage_image_format_array";
        const bool is_meta = name == "@aurora.storage_image_meta" ||
                             name == "@aurora.storage_image_meta_array";
        const bool is_desc_word = is_format || is_meta;
        const uint32_t desc_word_off =
            is_meta ? abi::STORAGE_IMAGE_FLAGS : abi::STORAGE_IMAGE_FORMAT;
        const bool is_store = name == "@aurora.storage_image_store" ||
                              name == "@aurora.storage_image_store_array" ||
                              name == "@aurora.storage_image_store_u32" ||
                              name == "@aurora.storage_image_store_u32_array" ||
                              name == "@aurora.storage_image_store_b8" ||
                              name == "@aurora.storage_image_store_b8_array" ||
                              name == "@aurora.storage_image_store_b16" ||
                              name == "@aurora.storage_image_store_b16_array" ||
                              name == "@aurora.storage_image_store_rgba16f" ||
                              name == "@aurora.storage_image_store_pair" ||
                              name == "@aurora.storage_image_store_pair_array" ||
                              name == "@aurora.storage_image_store_quad_lo" ||
                              name == "@aurora.storage_image_store_quad_hi" ||
                              name == "@aurora.storage_image_store_quad_lo_array" ||
                              name == "@aurora.storage_image_store_quad_hi_array" ||
                              name ==
                                  "@aurora.storage_image_store_rgba16f_array";
        if (is_desc_word && !is_array) {
            int rd = alloc_regs(1);
            if (rd < 0) return false;
            b_.emit(aisa::make_ldc(
                rd,
                static_cast<int32_t>(desc + desc_word_off),
                aisa::TYP_U32));
            vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
            return true;
        }
        if (is_dim) {
            int64_t dim = 0;
            if (!int_arg(is_array ? 3 : 1, &dim)) return false;
            if (dim < 0 || dim > 1)
                return fail("LLVM backend: storage-image dimension index must "
                            "be 0 (width) or 1 (height)");
            if (!is_array) {
                int rd = alloc_regs(1);
                if (rd < 0) return false;
                b_.emit(aisa::make_ldc(
                    rd,
                    static_cast<int32_t>(desc + abi::STORAGE_IMAGE_WIDTH +
                                         4 * dim),
                    aisa::TYP_U32));
                vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
                return true;
            }
        }
        int idxr = -1;
        if (is_array && !reg_arg(2, kScratchA, &idxr)) return false;
        if (is_desc_word && is_array) {
            int rd = alloc_regs(1);
            if (rd < 0) return false;
            b_.emit(aisa::make_mov_imm(rd, 0));
            const int pred = alloc_pred();
            if (pred < 0) {
                free_regs(rd, 1);
                return false;
            }
            for (int64_t i = 0; i < count; ++i) {
                const int64_t off = desc +
                    i * static_cast<int64_t>(
                            abi::STORAGE_IMAGE_DESCRIPTOR_BYTES);
                materialize_int(kScratchE, i);
                b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, pred, idxr,
                                       kScratchE, aisa::TYP_U32));
                b_.emit(aisa::make_ldc(kScratchB,
                                       static_cast<int32_t>(
                                           off + desc_word_off),
                                       aisa::TYP_U32));
                aisa::Instr mv = aisa::make_mov(rd, kScratchB);
                mv.pe = true;
                mv.pred = static_cast<uint8_t>(pred);
                b_.emit(mv);
            }
            free_pred(pred);
            vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
            return true;
        }

        // Select the five descriptor fields used by the store/load lowering:
        // base (64-bit), width, height and row pitch.  A dynamic array index
        // selects one element with LDC + SETP + predicated MOV, matching the
        // buffer-array ABI; an out-of-range index leaves all fields zero,
        // which is the conservative null storage image (reads zero, writes
        // discarded, size zero).
        const int rbase = alloc_regs(2);
        const int rw = alloc_regs(1);
        const int rh = alloc_regs(1);
        const int rp = alloc_regs(1);
        // Mutable-format BGRA8/RGBA8 storage views carry a per-descriptor R/B
        // byte-swap flag.  Only 4-byte load/store paths can observe it.
        const bool need_alias = !is_b8 && !is_b16 && !is_rgba16f &&
                                !is_atomic && !is_dim;
        int rflag = -1;
        auto free_fields = [&](bool keep_flag = false) {
            if (!keep_flag && rflag >= 0) {
                free_regs(rflag, 1);
                rflag = -1;
            }
            if (rp >= 0) free_regs(rp, 1);
            if (rh >= 0) free_regs(rh, 1);
            if (rw >= 0) free_regs(rw, 1);
            if (rbase >= 0) free_regs(rbase, 2);
        };
        auto free_rflag = [&]() {
            if (rflag >= 0) {
                free_regs(rflag, 1);
                rflag = -1;
            }
        };
        if (need_alias && is_array) rflag = alloc_regs(1);
        if (rbase < 0 || rw < 0 || rh < 0 || rp < 0 ||
            (need_alias && is_array && rflag < 0)) {
            free_fields();
            return false;
        }
        if (is_array) {
            b_.emit(aisa::make_mov_imm(rbase, 0));
            b_.emit(aisa::make_mov_imm(rbase + 1, 0));
            b_.emit(aisa::make_mov_imm(rw, 0));
            b_.emit(aisa::make_mov_imm(rh, 0));
            b_.emit(aisa::make_mov_imm(rp, 0));
            if (rflag >= 0) b_.emit(aisa::make_mov_imm(rflag, 0));
            const int pred = alloc_pred();
            if (pred < 0) {
                free_fields();
                return false;
            }
            for (int64_t i = 0; i < count; ++i) {
                const int64_t off = desc +
                    i * static_cast<int64_t>(
                            abi::STORAGE_IMAGE_DESCRIPTOR_BYTES);
                materialize_int(kScratchE, i);
                b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, pred, idxr,
                                       kScratchE, aisa::TYP_U32));
                auto select_field = [&](int dst, uint32_t field_off) {
                    b_.emit(aisa::make_ldc(kScratchB,
                                           static_cast<int32_t>(off +
                                                                field_off),
                                           aisa::TYP_U32));
                    aisa::Instr mv = aisa::make_mov(dst, kScratchB);
                    mv.pe = true;
                    mv.pred = static_cast<uint8_t>(pred);
                    b_.emit(mv);
                };
                select_field(rbase, abi::STORAGE_IMAGE_BASE);
                select_field(rbase + 1, abi::STORAGE_IMAGE_BASE + 4);
                select_field(rw, abi::STORAGE_IMAGE_WIDTH);
                select_field(rh, abi::STORAGE_IMAGE_HEIGHT);
                select_field(rp, abi::STORAGE_IMAGE_ROW_PITCH);
                if (rflag >= 0)
                    select_field(rflag, abi::STORAGE_IMAGE_FLAGS);
            }
            free_pred(pred);
        } else {
            b_.emit(aisa::make_ldc(rbase,
                                   static_cast<int32_t>(desc +
                                                        abi::STORAGE_IMAGE_BASE),
                                   aisa::TYP_U32));
            b_.emit(aisa::make_ldc(rbase + 1,
                                   static_cast<int32_t>(desc +
                                                        abi::STORAGE_IMAGE_BASE +
                                                        4),
                                   aisa::TYP_U32));
            b_.emit(aisa::make_ldc(rw,
                                   static_cast<int32_t>(desc +
                                                        abi::STORAGE_IMAGE_WIDTH),
                                   aisa::TYP_U32));
            b_.emit(aisa::make_ldc(rh,
                                   static_cast<int32_t>(desc +
                                                        abi::STORAGE_IMAGE_HEIGHT),
                                   aisa::TYP_U32));
            b_.emit(aisa::make_ldc(rp,
                                   static_cast<int32_t>(desc +
                                                        abi::STORAGE_IMAGE_ROW_PITCH),
                                   aisa::TYP_U32));
        }
        if (is_dim) {
            int64_t dim = 0;
            int_arg(is_array ? 3 : 1, &dim);
            const int rd = alloc_regs(1);
            if (rd < 0) {
                free_fields();
                return false;
            }
            b_.emit(aisa::make_mov(rd, dim == 0 ? rw : rh));
            free_fields();
            vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
            return true;
        }
        const size_t xarg = is_array ? 3 : 1;
        const size_t yarg = xarg + 1;
        int xr = -1, yr = -1;
        if (!reg_arg(xarg, kScratchA, &xr) ||
            !reg_arg(yarg, kScratchB, &yr)) {
            free_fields();
            return false;
        }
        int xo = alloc_regs(1), yo = alloc_regs(1);
        int xc = alloc_regs(1), yc = alloc_regs(1);
        auto free_coords = [&]() {
            if (yc >= 0) free_regs(yc, 1);
            if (xc >= 0) free_regs(xc, 1);
            if (yo >= 0) free_regs(yo, 1);
            if (xo >= 0) free_regs(xo, 1);
        };
        if (xo < 0 || yo < 0 || xc < 0 || yc < 0) {
            free_coords();
            free_fields();
            return false;
        }
        b_.emit(aisa::make_mov(xo, xr));
        b_.emit(aisa::make_mov(yo, yr));
        b_.emit(aisa::make_mov(xc, xo));
        b_.emit(aisa::make_mov(yc, yo));
        auto clamp_axis = [&](int reg, int extent) {
            materialize_int(kScratchD, 0);
            b_.emit(aisa::make_alu(aisa::alu::MAX, reg, reg, kScratchD,
                                   aisa::TYP_U32));
            materialize_int(kScratchD, 1);
            b_.emit(aisa::make_alu(aisa::alu::ISUB, kScratchD, extent,
                                   kScratchD));
            b_.emit(aisa::make_alu(aisa::alu::MIN, reg, reg, kScratchD,
                                   aisa::TYP_U32));
        };
        clamp_axis(xc, rw);
        clamp_axis(yc, rh);
        PredGuard in_range(this);
        if (in_range.p < 0) {
            free_coords();
            free_fields();
            return false;
        }
        // In-range predicate: (xo - xc) | (yo - yc) | (width == 0) |
        // (height == 0) == 0.  The explicit zero-extent terms make a null
        // descriptor (all fields zero) always out of range even when the
        // requested coordinate is -1 (which clamps to -1).
        b_.emit(aisa::make_alu(aisa::alu::ISUB, kScratchF, xo, xc));
        b_.emit(aisa::make_alu(aisa::alu::ISUB, kScratchD, yo, yc));
        b_.emit(aisa::make_alu(aisa::alu::OR, kScratchF, kScratchF,
                               kScratchD));
        b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, static_cast<uint8_t>(in_range.p), rw, 0,
                               aisa::TYP_U32));
        b_.emit(aisa::make_p2r(kScratchD, static_cast<uint8_t>(in_range.p)));
        b_.emit(aisa::make_alu(aisa::alu::OR, kScratchF, kScratchF,
                               kScratchD));
        b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, static_cast<uint8_t>(in_range.p), rh, 0,
                               aisa::TYP_U32));
        b_.emit(aisa::make_p2r(kScratchD, static_cast<uint8_t>(in_range.p)));
        b_.emit(aisa::make_alu(aisa::alu::OR, kScratchF, kScratchF,
                               kScratchD));
        // Also require the accessed bytes to fit in one descriptor row
        // (rowPitch).  For regular storage images rowPitch always covers the
        // full texel; for texel buffers rowPitch is the format texel stride,
        // so speculative width loads used by the branchless uniform texel
        // dispatch are skipped safely for narrower formats.
        int mem_end = 4;
        if (is_b8) mem_end = 1;
        else if (is_b16) mem_end = 2;
        else if (is_quad_load_w) mem_end = (quad_word + 1) * 4;
        else if (is_quad_store) mem_end = is_quad_hi ? 16 : 8;
        else if (is_rgba16f) mem_end = 8;
        PredGuard pitch_guard(this);
        if (pitch_guard.p < 0) {
            free_coords();
            return false;
        }
        materialize_u32(kScratchD, static_cast<uint32_t>(mem_end));
        b_.emit(aisa::make_alu(aisa::alu::SETP_LT,
                               static_cast<uint8_t>(pitch_guard.p), rp,
                               kScratchD, aisa::TYP_U32));
        b_.emit(aisa::make_p2r(kScratchD,
                               static_cast<uint8_t>(pitch_guard.p)));
        b_.emit(aisa::make_alu(aisa::alu::OR, kScratchF, kScratchF,
                               kScratchD));
        b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, static_cast<uint8_t>(in_range.p), kScratchF, 0,
                               aisa::TYP_U32));
        // byte offset = yc * rowPitch + xc * texelBytes (1, 2, 4 or 8)
        b_.emit(aisa::make_alu(aisa::alu::IMUL, kScratchF, yc, rp));
        const int texel_bytes =
            is_b8 ? 1
                  : (is_b16 ? 2 : (is_quad ? 16 : (is_rgba16f ? 8 : 4)));
        materialize_int(kScratchD, texel_bytes);
        b_.emit(aisa::make_alu(aisa::alu::IMUL, kScratchD, xc, kScratchD));
        b_.emit(aisa::make_alu(aisa::alu::IADD, kScratchF, kScratchF,
                               kScratchD));
        b_.emit(aisa::make_mov(kImplScratch0, rbase));
        b_.emit(aisa::make_mov(kImplScratch1, rbase + 1));
        const bool addr_ok = add_to_pair(kImplScratch0, kScratchF);
        free_fields(true);
        if (!addr_ok) {
            free_coords();
            free_rflag();
            return false;
        }
        // The address pair is live in kImplScratch0/1 from this point on, so
        // immediate operands must be materialised without materialize_int's
        // kImplScratch1 scratch (which would clobber the address high word).
        // materialize_u32 uses only its target register.
        auto safe_reg_arg = [&](size_t i, int scratch, int* out) -> bool {
            if (i >= args.size())
                return fail("LLVM backend: missing call argument");
            const Val& v = args[i];
            if (v.kind == Val::ImmInt) {
                materialize_u32(scratch, static_cast<uint32_t>(v.imm));
                *out = scratch;
                return true;
            }
            if (v.kind == Val::ImmFloat) {
                const float f32 = static_cast<float>(v.fimm);
                uint32_t bits = 0;
                std::memcpy(&bits, &f32, 4);
                materialize_u32(scratch, bits);
                *out = scratch;
                return true;
            }
            return reg_of(v, scratch, out);
        };
        auto apply_alias_swap = [&](int reg) -> bool {
            if (!need_alias) return true;
            PredGuard p(this);
            if (p.p < 0) return false;
            if (rflag >= 0) {
                b_.emit(aisa::make_mov(kScratchF, rflag));
            } else {
                b_.emit(aisa::make_ldc(
                    kScratchF,
                    static_cast<int32_t>(desc +
                                         abi::STORAGE_IMAGE_FLAGS),
                    aisa::TYP_U32));
            }
            // Bit 29 is outside the signed 18-bit ALU immediate field;
            // shift it to bit 0 before testing.
            b_.emit(aisa::make_alu_imm(aisa::alu::SHR, kScratchF, kScratchF,
                                       29, aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::AND, kScratchF, kScratchF,
                                       1, aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SETP_NE, p.p, kScratchF,
                                       0, aisa::TYP_U32));
            emit_rb_word_swap(reg, p.p);
            return true;
        };
        if (is_atomic) {
            const bool modern_arity = args.size() == (is_array ? 9u : 7u);
            const bool legacy_arity = args.size() == (is_array ? 8u : 6u);
            if (!modern_arity && !legacy_arity) {
                free_coords();
                return fail("LLVM backend: malformed storage-image atomic "
                            "intrinsic");
            }
            int64_t selector = 0, atyp_arg = is_atomic_s32
                ? aisa::TYP_S32 : aisa::TYP_U32;
            if (!int_arg(yarg + 3, &selector) || selector < 0 ||
                selector > 7) {
                free_coords();
                return fail("LLVM backend: unsupported storage-image atomic "
                            "selector " +
                            std::to_string(selector));
            }
            if (modern_arity &&
                (!int_arg(yarg + 4, &atyp_arg) ||
                 (atyp_arg != aisa::TYP_U32 && atyp_arg != aisa::TYP_S32))) {
                free_coords();
                return fail("LLVM backend: unsupported storage-image atomic "
                            "type " +
                            std::to_string(atyp_arg) +
                            " (TYP_U32/TYP_S32 only)");
            }
            int rd = alloc_regs(1);
            if (rd < 0) {
                free_coords();
                return false;
            }
            int rv = -1, rcmp = 0;
            if (!safe_reg_arg(yarg + 1, kScratchC, &rv)) {
                free_coords();
                return false;
            }
            if (selector == aisa::atom::CAS &&
                !safe_reg_arg(yarg + 2, kScratchD, &rcmp)) {
                free_coords();
                return false;
            }
            b_.emit(aisa::make_mov_imm(rd, 0));
            aisa::Instr at = aisa::make_atom(
                rd, kImplScratch0, rv, rcmp,
                static_cast<uint8_t>(atyp_arg),
                static_cast<uint8_t>(selector));
            at.pe = true;
            at.pred = static_cast<uint8_t>(in_range.p);
            b_.emit(at);
            free_coords();
            vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
            return true;
        }
        if (!is_store) {
            if (is_b8 || is_b16) {
                int64_t signed_flag = 0;
                if (!int_arg(yarg + 1, &signed_flag)) {
                    free_coords();
                    return false;
                }
                int rd = alloc_regs(1);
                if (rd < 0) {
                    free_coords();
                    return false;
                }
                b_.emit(aisa::make_mov_imm(rd, 0));
                const uint8_t typ =
                    is_b8 ? (signed_flag ? aisa::TYP_S8 : aisa::TYP_U8)
                          : (signed_flag ? aisa::TYP_S16 : aisa::TYP_U16);
                aisa::Instr ld = aisa::make_ldg(rd, kImplScratch0, 0, typ);
                ld.pe = true;
                ld.pred = static_cast<uint8_t>(in_range.p);
                b_.emit(ld);
                free_coords();
                vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
                return true;
            }
            if (is_quad_load_w) {
                int rd = alloc_regs(1);
                if (rd < 0) {
                    free_coords();
                    return false;
                }
                b_.emit(aisa::make_mov_imm(rd, 0));
                aisa::Instr ld = aisa::make_ldg(rd, kImplScratch0,
                                                quad_word * 4,
                                                aisa::TYP_U32);
                ld.pe = true;
                ld.pred = static_cast<uint8_t>(in_range.p);
                b_.emit(ld);
                free_coords();
                vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
                return true;
            }
            if (is_rgba16f) {
                // Two guarded 32-bit loads returned as an i64 pair.
                const int byte_off = 0;
                int rd = alloc_regs(2);
                if (rd < 0) {
                    free_coords();
                    return false;
                }
                b_.emit(aisa::make_mov_imm(rd, 0));
                b_.emit(aisa::make_mov_imm(rd + 1, 0));
                aisa::Instr ld0 = aisa::make_ldg(rd, kImplScratch0,
                                                 byte_off, aisa::TYP_U32);
                ld0.pe = true;
                ld0.pred = static_cast<uint8_t>(in_range.p);
                b_.emit(ld0);
                aisa::Instr ld1 = aisa::make_ldg(rd + 1, kImplScratch0,
                                                 byte_off + 4, aisa::TYP_U32);
                ld1.pe = true;
                ld1.pred = static_cast<uint8_t>(in_range.p);
                b_.emit(ld1);
                free_coords();
                vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
                return true;
            }
            int rd = alloc_regs(1);
            if (rd < 0) {
                free_coords();
                free_rflag();
                return false;
            }
            b_.emit(aisa::make_mov_imm(rd, 0));
            aisa::Instr ld =
                aisa::make_ldg(rd, kImplScratch0, 0, aisa::TYP_U32);
            ld.pe = true;
            ld.pred = static_cast<uint8_t>(in_range.p);
            b_.emit(ld);
            free_coords();
            if (!apply_alias_swap(rd)) {
                free_rflag();
                return false;
            }
            free_rflag();
            vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
            return true;
        }
        const size_t varg = yarg + 1;
        if (is_b8 || is_b16) {
            // R2 narrow storage-image stores update one byte/halfword of the
            // containing aligned 32-bit word with two bounded 32-bit atomics
            // (AND with the inverted byte mask, then OR with the shifted
            // value).  Distinct lanes writing neighbouring bytes touch
            // disjoint bits, so the two operations commute across lanes and
            // warps; the RTL path uses only its existing 32-bit global ATOM
            // selectors and no narrow global STG.
            int vr = -1;
            if (!safe_reg_arg(varg, kScratchC, &vr)) {
                free_coords();
                return false;
            }
            const uint32_t low_mask = is_b8 ? 0xFFu : 0xFFFFu;
            // kScratchE = (address & 3) * 8: shift to the byte lane.
            materialize_u32(kScratchA, 3u);
            b_.emit(aisa::make_alu(aisa::alu::AND, kScratchE,
                                   kImplScratch0, kScratchA,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchE,
                                       kScratchE, 3, aisa::TYP_U32));
            // Align the 32-bit address pair down to the containing word.
            materialize_u32(kScratchA, 0xFFFFFFFCu);
            b_.emit(aisa::make_alu(aisa::alu::AND, kImplScratch0,
                                   kImplScratch0, kScratchA,
                                   aisa::TYP_U32));
            // kScratchB = shifted component mask; kScratchD = shifted value;
            // kScratchA = inverted mask for the clearing AND.
            materialize_u32(kScratchB, low_mask);
            b_.emit(aisa::make_alu(aisa::alu::AND, kScratchD, vr, kScratchB,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::SHL, kScratchD, kScratchD,
                                   kScratchE, aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::SHL, kScratchB, kScratchB,
                                   kScratchE, aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::NOT, kScratchA, kScratchB, 0,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_mov_imm(kScratchF, 0));
            aisa::Instr clr = aisa::make_atom(
                kScratchF, kImplScratch0, kScratchA, 0, aisa::TYP_U32,
                static_cast<uint8_t>(aisa::atom::AND));
            clr.pe = true;
            clr.pred = static_cast<uint8_t>(in_range.p);
            b_.emit(clr);
            b_.emit(aisa::make_mov_imm(kScratchF, 0));
            aisa::Instr set = aisa::make_atom(
                kScratchF, kImplScratch0, kScratchD, 0, aisa::TYP_U32,
                static_cast<uint8_t>(aisa::atom::OR));
            set.pe = true;
            set.pred = static_cast<uint8_t>(in_range.p);
            b_.emit(set);
            free_coords();
            return true;
        }
        if (is_rgba16f || is_quad_store) {
            const int byte_off = is_quad_hi ? 8 : 0;
            int vlo = -1, vhi = -1;
            if (!safe_reg_arg(varg, kScratchC, &vlo) ||
                !safe_reg_arg(varg + 1, kScratchD, &vhi)) {
                free_coords();
                return false;
            }
            aisa::Instr st0 = aisa::make_stg(kImplScratch0, vlo, byte_off,
                                             aisa::TYP_U32);
            st0.pe = true;
            st0.pred = static_cast<uint8_t>(in_range.p);
            b_.emit(st0);
            aisa::Instr st1 = aisa::make_stg(kImplScratch0, vhi,
                                             byte_off + 4, aisa::TYP_U32);
            st1.pe = true;
            st1.pred = static_cast<uint8_t>(in_range.p);
            b_.emit(st1);
            free_coords();
            return true;
        }
        int vr = -1;
        if (!safe_reg_arg(varg, kScratchD, &vr)) {
            free_coords();
            free_rflag();
            return false;
        }
        b_.emit(aisa::make_mov(kScratchC, vr));
        if (!apply_alias_swap(kScratchC)) {
            free_coords();
            free_rflag();
            return false;
        }
        aisa::Instr st =
            aisa::make_stg(kImplScratch0, kScratchC, 0, aisa::TYP_U32);
        st.pe = true;
        st.pred = static_cast<uint8_t>(in_range.p);
        b_.emit(st);
        free_coords();
        free_rflag();
        return true;
    }
    // G6.6j: 2D array sampled-image intrinsics.  The layer coordinate is
    // passed in the additive AISA operand slot ra+7; slots ra..ra+6 keep the
    // existing TEX/TLD/TEX.GRAD meanings.  The 8-register contiguous operand
    // block uses the reserved backend scratch window R24..R31 (ra = R24,
    // rd = R28..R31 overlaps source slots captured before writeback) and the
    // single live result is moved into an allocated SSA register.  That keeps
    // array sampling within the 23-GPR SSA budget; non-array encodings are
    // unchanged.
    auto put_arg = [&](int dst, size_t i) -> bool {
        if (i >= args.size())
            return fail("LLVM backend: missing array TEX operand");
        const Val& v = args[i];
        if (v.kind == Val::Reg || v.kind == Val::Ptr) {
            if (v.reg < 0)
                return fail("LLVM backend: array TEX operand has no register");
            b_.emit(aisa::make_mov(dst, v.reg));
            return true;
        }
        if (v.kind == Val::ImmInt) {
            materialize_u32(dst, static_cast<uint32_t>(v.imm));
            return true;
        }
        if (v.kind == Val::ImmFloat) {
            const float f = static_cast<float>(v.fimm);
            uint32_t bits = 0;
            std::memcpy(&bits, &f, 4);
            materialize_u32(dst, bits);
            return true;
        }
        return fail("LLVM backend: array TEX operand has no value");
    };
    auto put_desc = [&](int dst, size_t i) -> bool {
        if (i >= args.size())
            return fail("LLVM backend: missing TEX descriptor argument");
        const Val& v = args[i];
        if (v.kind == Val::ImmInt) {
            if (v.imm < 0 ||
                v.imm + abi::TEXTURE_DESCRIPTOR_BYTES > 0x10000)
                return fail("LLVM backend: TEX descriptor offset out of "
                            "range");
            materialize_u32(dst, static_cast<uint32_t>(v.imm));
            return true;
        }
        int r = -1;
        if (!reg_arg(i, kScratchF, &r)) return false;
        b_.emit(aisa::make_mov(dst, r));
        return true;
    };
    const int kArrBlock = 24;  // R24..R31 contiguous operand block
    const int kArrRd = 28;     // destination tuple R28..R31
    // G6.6k: cube / cube-array intrinsics.  Direction x/y/z live in
    // ra+0/ra+1/ra+6 (layer/cube-index in ra+7 when arrayed); the descriptor
    // offset uses a free ra+2 (plain TEX), ra+3 (dref TEX) or a separately
    // allocated register (TEX.GRAD, whose ra block is fully occupied by the
    // four gradients plus z/layer).
    if (name == "@aurora.texture_sample_cube" ||
        name == "@aurora.texture_sample_cube_array" ||
        name == "@aurora.texture_sample_i32_cube" ||
        name == "@aurora.texture_sample_i32_cube_array") {
        const bool arr = name == "@aurora.texture_sample_cube_array" ||
                         name == "@aurora.texture_sample_i32_cube_array";
        int64_t comp = 0;
        if (!int_arg(arr ? 5 : 4, &comp)) return false;
        if (comp < 0 || comp > 3)
            return fail("LLVM backend: cube TEX component out of range");
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 6, 3))
            return false;
        if (arr && !put_arg(kArrBlock + 7, 4)) return false;
        if (!put_desc(kArrBlock + 2, 0)) return false;
        b_.emit(aisa::make_tex(aisa::tex::TEX, kArrRd, kArrBlock,
                               kArrBlock + 2, aisa::TYP_F32));
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) return false;
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_dref_cube" ||
        name == "@aurora.texture_sample_dref_cube_array") {
        const bool arr = name == "@aurora.texture_sample_dref_cube_array";
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 6, 3) || !put_arg(kArrBlock + 2, arr ? 5 : 4))
            return false;
        if (arr && !put_arg(kArrBlock + 7, 4)) return false;
        if (!put_desc(kArrBlock + 3, 0)) return false;
        b_.emit(aisa::make_tex(aisa::tex::TEX, kArrRd, kArrBlock,
                               kArrBlock + 3, aisa::TYP_F32));
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd));
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_dref_grad_cube" ||
        name == "@aurora.texture_sample_dref_grad_cube_array") {
        const bool arr = name == "@aurora.texture_sample_dref_grad_cube_array";
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 6, 3) ||
            !put_arg(kArrBlock + 2, arr ? 5 : 4) ||
            !put_arg(kArrBlock + 3, arr ? 6 : 5) ||
            !put_arg(kArrBlock + 4, arr ? 7 : 6) ||
            !put_arg(kArrBlock + 5, arr ? 8 : 7))
            return false;
        if (arr && !put_arg(kArrBlock + 7, 4)) return false;
        const int desc_reg = alloc_regs(1);
        if (desc_reg < 0) return false;
        if (!put_desc(desc_reg, 0)) {
            free_regs(desc_reg, 1);
            return false;
        }
        const int ref_reg = alloc_regs(1);
        if (ref_reg < 0) {
            free_regs(desc_reg, 1);
            return false;
        }
        if (!put_arg(ref_reg, arr ? 9 : 8)) {
            free_regs(ref_reg, 1);
            free_regs(desc_reg, 1);
            return false;
        }
        aisa::Instr tex = aisa::make_tex(aisa::tex::TEX_CUBE, kArrRd,
                                         kArrBlock, desc_reg, aisa::TYP_F32);
        tex.rc = static_cast<uint8_t>(ref_reg);
        b_.emit(tex);
        free_regs(ref_reg, 1);
        free_regs(desc_reg, 1);
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd));
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_grad_cube" ||
        name == "@aurora.texture_sample_grad_cube_array") {
        const bool arr = name == "@aurora.texture_sample_grad_cube_array";
        int64_t comp = 0;
        if (!int_arg(arr ? 9 : 8, &comp)) return false;
        if (comp < 0 || comp > 3)
            return fail("LLVM backend: cube TEX.GRAD component out of range");
        const int base = arr ? 1 : 0;  // array layer shifts gradient args
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 6, 3) ||
            !put_arg(kArrBlock + 2, static_cast<size_t>(4 + base)) ||
            !put_arg(kArrBlock + 3, static_cast<size_t>(5 + base)) ||
            !put_arg(kArrBlock + 4, static_cast<size_t>(6 + base)) ||
            !put_arg(kArrBlock + 5, static_cast<size_t>(7 + base)))
            return false;
        if (arr && !put_arg(kArrBlock + 7, 4)) return false;
        const int desc_reg = alloc_regs(1);
        if (desc_reg < 0) return false;
        if (!put_desc(desc_reg, 0)) {
            free_regs(desc_reg, 1);
            return false;
        }
        b_.emit(aisa::make_tex(aisa::tex::TEX_GRAD, kArrRd, kArrBlock,
                               desc_reg, aisa::TYP_F32));
        free_regs(desc_reg, 1);
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) return false;
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_array" ||
        name == "@aurora.texture_fetch_array" ||
        name == "@aurora.texture_sample_i32_array" ||
        name == "@aurora.texture_fetch_i32_array" ||
        name == "@aurora.texture_sample_3d" ||
        name == "@aurora.texture_fetch_3d" ||
        name == "@aurora.texture_sample_i32_3d" ||
        name == "@aurora.texture_fetch_i32_3d") {
        const bool sample = name == "@aurora.texture_sample_array" ||
                            name == "@aurora.texture_sample_i32_array" ||
                            name == "@aurora.texture_sample_3d" ||
                            name == "@aurora.texture_sample_i32_3d";
        int64_t comp = 0;
        if (!int_arg(4, &comp)) return false;
        if (comp < 0 || comp > 3)
            return fail("LLVM backend: TEX array component out of range");
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 7, 3))
            return false;
        if (!put_desc(kArrBlock + 2, 0)) return false;
        b_.emit(sample
                    ? aisa::make_tex(aisa::tex::TEX, kArrRd, kArrBlock,
                                     kArrBlock + 2, aisa::TYP_F32)
                    : aisa::make_tld(kArrRd, kArrBlock, kArrBlock + 2));
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) return false;
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_grad_array" ||
        name == "@aurora.texture_sample_dref_grad_array") {
        // ra+0=u, +1=v, +2..+5=gradients, +6=reference (dref), +7=layer.
        const bool dref = name == "@aurora.texture_sample_dref_grad_array";
        int64_t comp = 0;
        if (!dref && !int_arg(8, &comp)) return false;
        if (!dref && (comp < 0 || comp > 3))
            return fail("LLVM backend: TEX.GRAD array component out of range");
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 7, 3) || !put_arg(kArrBlock + 2, 4) ||
            !put_arg(kArrBlock + 3, 5) || !put_arg(kArrBlock + 4, 6) ||
            !put_arg(kArrBlock + 5, 7))
            return false;
        int desc_reg = kArrBlock + 6;
        if (dref) {
            if (!put_arg(kArrBlock + 6, 8)) return false;
            desc_reg = alloc_regs(1);
            if (desc_reg < 0) return false;
            if (!put_desc(desc_reg, 0)) {
                free_regs(desc_reg, 1);
                return false;
            }
        } else {
            if (!put_desc(desc_reg, 0)) return false;
        }
        b_.emit(aisa::make_tex(aisa::tex::TEX_GRAD, kArrRd, kArrBlock,
                               desc_reg, aisa::TYP_F32));
        if (dref) free_regs(desc_reg, 1);
        const int out = alloc_regs(1);
        if (out < 0) return false;
        const int src = dref ? kArrRd : kArrRd + static_cast<int>(comp);
        b_.emit(aisa::make_mov(out, src));
        if (!dref && !emit_tex_alias_swap(out, kArrRd, comp, args[0]))
            return false;
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_grad_3d" ||
        name == "@aurora.texture_sample_dref_grad_3d") {
        // G6.6p volume gradient form: ra+0=u, +1=v, +2..+5=UV gradients,
        // +6=reference (dref), +7=W; rc names a two-register pair holding the
        // raw (ddx_w, ddy_w) F32 derivatives.  The intrinsic signature places
        // the W derivatives before the component/reference argument.
        const bool dref = name == "@aurora.texture_sample_dref_grad_3d";
        int64_t comp = 0;
        if (!dref && !int_arg(10, &comp)) return false;
        if (!dref && (comp < 0 || comp > 3))
            return fail("LLVM backend: TEX.GRAD 3D component out of range");
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 2, 4) || !put_arg(kArrBlock + 3, 5) ||
            !put_arg(kArrBlock + 4, 6) || !put_arg(kArrBlock + 5, 7) ||
            !put_arg(kArrBlock + 7, 3))
            return false;
        const int wreg = alloc_regs(2);
        if (wreg < 0) return false;
        if (!put_arg(wreg, 8) || !put_arg(wreg + 1, 9)) {
            free_regs(wreg, 2);
            return false;
        }
        int desc_reg = kArrBlock + 6;
        if (dref) {
            if (!put_arg(kArrBlock + 6, 10)) {
                free_regs(wreg, 2);
                return false;
            }
            desc_reg = alloc_regs(1);
            if (desc_reg < 0) {
                free_regs(wreg, 2);
                return false;
            }
            if (!put_desc(desc_reg, 0)) {
                free_regs(desc_reg, 1);
                free_regs(wreg, 2);
                return false;
            }
        } else {
            if (!put_desc(desc_reg, 0)) {
                free_regs(wreg, 2);
                return false;
            }
        }
        aisa::Instr tex = aisa::make_tex(aisa::tex::TEX_GRAD, kArrRd,
                                         kArrBlock, desc_reg, aisa::TYP_F32);
        tex.rc = static_cast<uint8_t>(wreg);
        b_.emit(tex);
        if (dref) free_regs(desc_reg, 1);
        free_regs(wreg, 2);
        const int out = alloc_regs(1);
        if (out < 0) return false;
        const int src = dref ? kArrRd : kArrRd + static_cast<int>(comp);
        b_.emit(aisa::make_mov(out, src));
        if (!dref && !emit_tex_alias_swap(out, kArrRd, comp, args[0]))
            return false;
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_lod" ||
        name == "@aurora.texture_sample_lod_array" ||
        name == "@aurora.texture_sample_lod_3d" ||
        name == "@aurora.texture_sample_lod_cube" ||
        name == "@aurora.texture_sample_lod_cube_array") {
        // G6.6r explicit-LOD (TXL) sampling: ra+0/1=(u,v) or (x,y), ra+2=LOD,
        // ra+6=cube direction z, ra+7=array layer or volume W.  The descriptor
        // offset uses the free ra+3 slot.
        const bool arr = name == "@aurora.texture_sample_lod_array";
        const bool vol = name == "@aurora.texture_sample_lod_3d";
        const bool cube = name == "@aurora.texture_sample_lod_cube" ||
                          name == "@aurora.texture_sample_lod_cube_array";
        const bool cube_arr = name == "@aurora.texture_sample_lod_cube_array";
        const bool plain2d = !arr && !vol && !cube;
        // Intrinsic arguments: (desc, u, v, [layer|z], [lod], component).
        // Plain 2D has no layer/z slot, so Lod/component shift down by one.
        const size_t comp_idx = cube_arr ? 6 : (plain2d ? 4 : 5);
        const size_t lod_idx = cube_arr ? 5 : (plain2d ? 3 : 4);
        int64_t comp = 0;
        if (!int_arg(comp_idx, &comp)) return false;
        if (comp < 0 || comp > 3)
            return fail("LLVM backend: TXL component out of range");
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 2, lod_idx))
            return false;
        if (arr || vol) {
            if (!put_arg(kArrBlock + 7, 3)) return false;
        } else if (cube) {
            if (!put_arg(kArrBlock + 6, 3)) return false;
            if (cube_arr && !put_arg(kArrBlock + 7, 4)) return false;
        }
        if (!put_desc(kArrBlock + 3, 0)) return false;
        b_.emit(aisa::make_tex(aisa::tex::TXL, kArrRd, kArrBlock,
                               kArrBlock + 3, aisa::TYP_F32));
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) return false;
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_dref_array" ||
        name == "@aurora.texture_sample_dref_3d") {
        // ra+0=u, +1=v, +2=reference, +7=layer/W; ra+3 holds descriptor offset.
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 2, 4) || !put_arg(kArrBlock + 7, 3))
            return false;
        if (!put_desc(kArrBlock + 3, 0)) return false;
        b_.emit(aisa::make_tex(aisa::tex::TEX, kArrRd, kArrBlock,
                               kArrBlock + 3, aisa::TYP_F32));
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd));
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_width" ||
        name == "@aurora.texture_height" ||
        name == "@aurora.texture_mip_count") {
        int64_t desc = 0;
        if (!int_arg(0, &desc)) return false;
        if (desc < 0 ||
            desc + static_cast<int64_t>(abi::TEXTURE_DESCRIPTOR_BYTES) >
                0x10000)
            return fail("LLVM backend: texture query descriptor offset out of "
                        "range");
        const uint32_t field =
            name == "@aurora.texture_width"
                ? abi::TEXTURE_WIDTH
                : (name == "@aurora.texture_height"
                       ? abi::TEXTURE_HEIGHT
                       : abi::TEXTURE_MIP_COUNT);
        const int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(rd, static_cast<int32_t>(desc + field),
                               aisa::TYP_U32));
        if (name == "@aurora.texture_mip_count") {
            materialize_int(kScratchC, 0xffff);
            b_.emit(aisa::make_alu(aisa::alu::AND, rd, rd, kScratchC,
                                   aisa::TYP_U32));
            materialize_int(kScratchC, 1);
            b_.emit(aisa::make_alu(aisa::alu::MAX, rd, rd, kScratchC,
                                   aisa::TYP_U32));
        }
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample" ||
        name == "@aurora.texture_fetch" ||
        name == "@aurora.texture_sample_i32" ||
        name == "@aurora.texture_fetch_i32") {
        const bool sample = name == "@aurora.texture_sample" ||
                            name == "@aurora.texture_sample_i32";
        int64_t comp = 0;
        if (!int_arg(3, &comp)) return false;
        if (comp < 0 || comp > 3)
            return fail("LLVM backend: TEX component out of range");
        int a = -1, b = -1;
        if (!reg_arg(1, kScratchA, &a) || !reg_arg(2, kScratchB, &b))
            return false;
        // ra/ra+1 hold (u,v) or (x,y); rd..rd+3 receive RGBA as F32 bits.
        const int uv = alloc_regs(2);
        if (uv < 0) return false;
        b_.emit(aisa::make_mov(uv, a));
        b_.emit(aisa::make_mov(uv + 1, b));
        const int desc_reg = alloc_regs(1);
        if (desc_reg < 0) {
            free_regs(uv, 2);
            return false;
        }
        if (!put_desc(desc_reg, 0)) {
            free_regs(desc_reg, 1);
            free_regs(uv, 2);
            return false;
        }
        const int rd = alloc_regs(4);
        if (rd < 0) {
            free_regs(desc_reg, 1);
            free_regs(uv, 2);
            return false;
        }
        b_.emit(sample
                    ? aisa::make_tex(aisa::tex::TEX, rd, uv, desc_reg,
                                     aisa::TYP_F32)
                    : aisa::make_tld(rd, uv, desc_reg));
        const int out = alloc_regs(1);
        if (out < 0) {
            free_regs(rd, 4);
            free_regs(desc_reg, 1);
            free_regs(uv, 2);
            return false;
        }
        b_.emit(aisa::make_mov(out, rd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, rd, comp, args[0])) {
            free_regs(rd, 4);
            free_regs(desc_reg, 1);
            free_regs(uv, 2);
            return false;
        }
        free_regs(rd, 4);
        free_regs(desc_reg, 1);
        free_regs(uv, 2);
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_grad" ||
        name == "@aurora.texture_sample_dref_grad") {
        // G6.6f implicit LOD: ra..ra+5 = u, v, ddx_u, ddx_v, ddy_u, ddy_v
        // (F32 bits); a Dref form carries the reference at ra+6.  The RTL TMU
        // computes rho/LOD from the gradients.
        const bool dref = name == "@aurora.texture_sample_dref_grad";
        int64_t comp = 0;
        if (!dref && !int_arg(7, &comp)) return false;
        if (!dref && (comp < 0 || comp > 3))
            return fail("LLVM backend: TEX.GRAD component out of range");
        const int nreg = dref ? 7 : 6;
        const int uv = alloc_regs(nreg);
        if (uv < 0) return false;
        for (int i = 0; i < nreg; ++i) {
            int r = -1;
            if (!reg_arg(i + 1, kScratchA, &r)) {
                free_regs(uv, nreg);
                return false;
            }
            b_.emit(aisa::make_mov(uv + i, r));
        }
        const int desc_reg = alloc_regs(1);
        if (desc_reg < 0) {
            free_regs(uv, nreg);
            return false;
        }
        if (!put_desc(desc_reg, 0)) {
            free_regs(desc_reg, 1);
            free_regs(uv, nreg);
            return false;
        }
        const int rd = alloc_regs(4);
        if (rd < 0) {
            free_regs(desc_reg, 1);
            free_regs(uv, nreg);
            return false;
        }
        b_.emit(aisa::make_tex(aisa::tex::TEX_GRAD, rd, uv, desc_reg,
                               aisa::TYP_F32));
        if (dref) {
            // The scalar compare result is rd; rd+1..rd+3 are dead.
            free_regs(rd + 1, 3);
            vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        } else {
            const int out = alloc_regs(1);
            if (out < 0) {
                free_regs(rd, 4);
                free_regs(desc_reg, 1);
                free_regs(uv, nreg);
                return false;
            }
            b_.emit(aisa::make_mov(out, rd + static_cast<int>(comp)));
            if (!emit_tex_alias_swap(out, rd, comp, args[0])) {
                free_regs(rd, 4);
                free_regs(desc_reg, 1);
                free_regs(uv, nreg);
                return false;
            }
            free_regs(rd, 4);
            vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        }
        free_regs(desc_reg, 1);
        free_regs(uv, nreg);
        return true;
    }
    if (name == "@aurora.texture_sample_dref") {
        // Compare sampling: ra/ra+1 = (u,v), ra+2 = reference, rd..rd+3 =
        // result (the RTL/emulator compare contract).

        int a = -1, b = -1, r = -1;
        if (!reg_arg(1, kScratchA, &a) || !reg_arg(2, kScratchB, &b) ||
            !reg_arg(3, kScratchC, &r))
            return false;
        // alloc_regs only supports 1/2/4-register blocks; the fourth slot is
        // unused (the TEX operand reads ra..ra+2).
        const int uv = alloc_regs(4);
        if (uv < 0) return false;
        b_.emit(aisa::make_mov(uv, a));
        b_.emit(aisa::make_mov(uv + 1, b));
        b_.emit(aisa::make_mov(uv + 2, r));
        const int desc_reg = alloc_regs(1);
        if (desc_reg < 0) {
            free_regs(uv, 4);
            return false;
        }
        if (!put_desc(desc_reg, 0)) {
            free_regs(desc_reg, 1);
            free_regs(uv, 4);
            return false;
        }
        const int rd = alloc_regs(4);
        if (rd < 0) {
            free_regs(desc_reg, 1);
            free_regs(uv, 4);
            return false;
        }
        b_.emit(aisa::make_tex(aisa::tex::TEX, rd, uv, desc_reg, aisa::TYP_F32));
        // The scalar result is rd; only rd is live afterwards.
        free_regs(rd + 1, 3);
        free_regs(desc_reg, 1);
        free_regs(uv, 4);
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.discard") {
        b_.kill();
        return true;
    }
    if (name == "@aurora.fabs" || name == "@aurora.fsqrt" ||
        name == "@aurora.ftrunc" || name == "@aurora.ffloor" ||
        name == "@aurora.fceil" || name == "@aurora.ffract") {
        int ra = -1;
        if (!reg_arg(0, kScratchA, &ra)) return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        if (name == "@aurora.fabs") {
            // FABS consumes the abs source modifier: setting abs_a makes the
            // documented |ra| result explicit on the bounded FPU as well.
            aisa::Instr f = aisa::make_fp1(aisa::fp::FABS, rd, ra);
            f.abs_a = true;
            b_.emit(f);
        } else if (name == "@aurora.fsqrt") {
            b_.emit(aisa::make_fp1(aisa::fp::FSQRT, rd, ra));
        } else if (name == "@aurora.ftrunc") {
            b_.emit(aisa::make_fp1(aisa::fp::F2I_S32, rd, ra));
            b_.emit(aisa::make_fp1(aisa::fp::I2F_S32, rd, rd));
        } else {
            // trunc(x) -> rd, then adjust toward -inf (floor) or +inf (ceil)
            // when x lies beyond the truncated value.
            b_.emit(aisa::make_fp1(aisa::fp::F2I_S32, kScratchC, ra));
            b_.emit(aisa::make_fp1(aisa::fp::I2F_S32, kScratchC, kScratchC));
            PredGuard p_cmp(this);
            if (p_cmp.p < 0) return false;
            b_.emit(aisa::make_fsetp(name == "@aurora.fceil"
                                         ? aisa::fp::FSETP_GT
                                         : aisa::fp::FSETP_LT,
                                     p_cmp.p, ra, kScratchC));
            materialize_float(kScratchD, 1.0);
            if (name == "@aurora.ffract") {
                b_.emit(aisa::make_fp(aisa::fp::FSUB, kScratchD, kScratchC,
                                      kScratchD));
                aisa::Instr sel = aisa::make_fp(aisa::fp::FSEL, kScratchD,
                                                kScratchD, kScratchC);
                sel.pred = static_cast<uint8_t>(p_cmp.p);
                b_.emit(sel);
                b_.emit(aisa::make_fp(aisa::fp::FSUB, rd, ra, kScratchD));
            } else {
                if (name == "@aurora.ffloor")
                    b_.emit(aisa::make_fp(aisa::fp::FSUB, kScratchD,
                                          kScratchC, kScratchD));
                else
                    b_.emit(aisa::make_fp(aisa::fp::FADD, kScratchD,
                                          kScratchC, kScratchD));
                b_.emit(aisa::make_mov(rd, kScratchC));
                aisa::Instr sel = aisa::make_mov(rd, kScratchD);
                sel.pe = true;
                sel.pred = static_cast<uint8_t>(p_cmp.p);
                b_.emit(sel);
            }
        }
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@llvm.ssub.sat.i8" || name == "@llvm.ssub.sat.i16" ||
        name == "@llvm.ssub.sat.i32") {
        if (args.size() != 2)
            return fail("LLVM backend: ssub.sat expects 2 operands");
        const bool narrow8 = name == "@llvm.ssub.sat.i8";
        const bool narrow16 = name == "@llvm.ssub.sat.i16";
        int ra = -1, rb = -1;
        if (!reg_of(args[0], kScratchA, &ra) ||
            !reg_of(args[1], kScratchB, &rb))
            return false;
        b_.emit(aisa::make_mov(kScratchA, ra));
        b_.emit(aisa::make_mov(kScratchB, rb));
        if (narrow8 || narrow16) {
            const int32_t shift = narrow8 ? 24 : 16;
            b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchA, kScratchA,
                                       shift));
            b_.emit(aisa::make_alu_imm(aisa::alu::SAR, kScratchA, kScratchA,
                                       shift));
            b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchB, kScratchB,
                                       shift));
            b_.emit(aisa::make_alu_imm(aisa::alu::SAR, kScratchB, kScratchB,
                                       shift));
        }
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_alu(aisa::alu::ISUB, rd, kScratchA, kScratchB,
                               aisa::TYP_S32));
        const int64_t hi = narrow8 ? 127 : (narrow16 ? 32767 : 2147483647LL);
        const int64_t lo = narrow8 ? -128 : (narrow16 ? -32768 : -2147483648LL);
        materialize_int(kScratchC, hi);
        b_.emit(aisa::make_alu(aisa::alu::MIN, rd, rd, kScratchC, 0));
        materialize_int(kScratchD, lo);
        b_.emit(aisa::make_alu(aisa::alu::MAX, rd, rd, kScratchD, 0));
        vals_[lhs] = Val{Val::Reg,
                         narrow8 ? "i8" : (narrow16 ? "i16" : "i32"),
                         rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@llvm.usub.sat.i32" || name == "@llvm.usub.sat.i64") {
        if (args.size() != 2)
            return fail("LLVM backend: usub.sat expects 2 operands");
        if (name == "@llvm.usub.sat.i32") {
            int ra = -1, rb = -1;
            if (!reg_of(args[0], kScratchA, &ra) ||
                !reg_of(args[1], kScratchB, &rb))
                return false;
            b_.emit(aisa::make_mov(kScratchA, ra));
            b_.emit(aisa::make_mov(kScratchB, rb));
            int rd = alloc_regs(1);
            if (rd < 0) return false;
            b_.emit(aisa::make_alu(aisa::alu::ISUB, rd, kScratchA,
                                   kScratchB, aisa::TYP_U32));
            int pred = alloc_pred();
            if (pred < 0) return false;
            b_.emit(aisa::make_alu(aisa::alu::SETP_LT, pred, kScratchA,
                                   kScratchB, 1));
            aisa::Instr zero_i = aisa::make_mov_imm(rd, 0);
            zero_i.pe = true;
            zero_i.pred = static_cast<uint8_t>(pred);
            b_.emit(zero_i);
            free_pred(pred);
            vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
            return true;
        }
        int ra = -1, rb = -1;
        if (!reg_pair_of(args[0], kScratchA, &ra) ||
            !reg_pair_of(args[1], kScratchC, &rb))
            return false;
        if (ra != kScratchA)
            b_.emit(aisa::make_sys_mov64(kScratchA, ra));
        if (rb != kScratchC)
            b_.emit(aisa::make_sys_mov64(kScratchC, rb));
        materialize_i64(kImplScratch0, 0);
        int pred = alloc_pred();
        if (pred < 0) return false;
        int rd = alloc_regs(2);
        if (rd < 0) {
            free_pred(pred);
            return false;
        }
        b_.emit(aisa::make_alu(aisa::alu::ISUB64, rd, kScratchA, kScratchC,
                               aisa::TYP_U32));
        b_.emit(aisa::make_sys_setp64(aisa::sys::CMP_LT, pred, kScratchA,
                                      kScratchC, 1));
        b_.emit(aisa::make_sys_sel64(rd, kImplScratch0, rd, pred));
        free_pred(pred);
        vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
        return true;
    }
    if (name == "@llvm.fabs.f32") {
        if (args.size() != 1)
            return fail("LLVM backend: llvm.fabs expects 1 argument");
        int ra = -1;
        if (!reg_arg(0, kScratchA, &ra)) return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        aisa::Instr f = aisa::make_fp1(aisa::fp::FABS, rd, ra);
        f.abs_a = true;
        b_.emit(f);
        vals_[lhs] = Val{Val::Reg, "float", rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.fmin" || name == "@aurora.fmax") {
        int ra = -1, rb = -1;
        if (!reg_arg(0, kScratchA, &ra) || !reg_arg(1, kScratchB, &rb))
            return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_fp(name == "@aurora.fmin" ? aisa::fp::FMIN
                                                     : aisa::fp::FMAX,
                             rd, ra, rb));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.ffma") {
        if (args.size() != 3)
            return fail("LLVM backend: aurora.ffma expects 3 arguments");
        int ra = -1, rb = -1, rc = -1;
        if (!reg_arg(0, kScratchA, &ra) ||
            !reg_arg(1, kScratchB, &rb) ||
            !reg_arg(2, kScratchC, &rc))
            return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        aisa::Instr f = aisa::make_fp(aisa::fp::FFMA, rd, ra, rb);
        f.rc = static_cast<uint8_t>(rc);
        b_.emit(f);
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.iabs") {
        int ra = -1;
        if (!reg_arg(0, kScratchA, &ra)) return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_alu(aisa::alu::IABS, rd, ra, 0, aisa::TYP_S32));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.imin" || name == "@aurora.imax" ||
        name == "@aurora.umin" || name == "@aurora.umax") {
        int ra = -1, rb = -1;
        if (!reg_arg(0, kScratchA, &ra) || !reg_arg(1, kScratchB, &rb))
            return false;
        int rd = alloc_regs(1);
        if (rd < 0) return false;
        const bool is_min =
            name == "@aurora.imin" || name == "@aurora.umin";
        const bool is_signed =
            name == "@aurora.imin" || name == "@aurora.imax";
        // MIN/MAX encode signedness in typ[0] (0 signed, 1 unsigned), not
        // with the memory width code.
        b_.emit(aisa::make_alu(is_min ? aisa::alu::MIN : aisa::alu::MAX, rd,
                               ra, rb, is_signed ? 0 : 1));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    // LLVM integer intrinsics produced by instcombine from canonical
    // min/max/abs/rotate idioms.  They lower to the existing 32-bit ALU
    // operations or class-7 64-bit compare/select/shift primitives.
    if (name == "@llvm.abs.i32" || name == "@llvm.abs.i64") {
        if (args.empty())
            return fail("LLVM backend: llvm.abs expects an operand");
        if (name == "@llvm.abs.i32") {
            int ra = -1;
            if (!reg_of(args[0], kScratchA, &ra)) return false;
            int rd = alloc_regs(1);
            if (rd < 0) return false;
            b_.emit(aisa::make_alu(aisa::alu::IABS, rd, ra, 0,
                                   aisa::TYP_S32));
            vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
            return true;
        }
        int ra = -1;
        if (!reg_pair_of(args[0], kScratchA, &ra)) return false;
        if (ra != kScratchA)
            b_.emit(aisa::make_sys_mov64(kScratchA, ra));
        materialize_i64(kImplScratch0, 0);
        int pred = alloc_pred();
        if (pred < 0) return false;
        int rd = alloc_regs(2);
        if (rd < 0) {
            free_pred(pred);
            return false;
        }
        b_.emit(aisa::make_sys_setp64(aisa::sys::CMP_LT, pred, kScratchA,
                                      kImplScratch0, 0));
        b_.emit(aisa::make_sys_neg64(kScratchC, kScratchA));
        b_.emit(aisa::make_sys_sel64(rd, kScratchC, kScratchA, pred));
        free_pred(pred);
        vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
        return true;
    }
    if (name == "@llvm.smin.i32" || name == "@llvm.smax.i32" ||
        name == "@llvm.umin.i32" || name == "@llvm.umax.i32" ||
        name == "@llvm.smin.i64" || name == "@llvm.smax.i64" ||
        name == "@llvm.umin.i64" || name == "@llvm.umax.i64") {
        if (args.size() != 2)
            return fail("LLVM backend: min/max intrinsic expects 2 operands");
        const bool wide = name.find(".i64") != std::string::npos;
        const bool is_min =
            name.find("min") != std::string::npos;
        const bool is_signed =
            name.find(".s") != std::string::npos;
        if (!wide) {
            int ra = -1, rb = -1;
            if (!reg_of(args[0], kScratchA, &ra) ||
                !reg_of(args[1], kScratchB, &rb))
                return false;
            int rd = alloc_regs(1);
            if (rd < 0) return false;
            b_.emit(aisa::make_alu(is_min ? aisa::alu::MIN : aisa::alu::MAX,
                                   rd, ra, rb, is_signed ? 0 : 1));
            vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
            return true;
        }
        int ra = -1, rb = -1;
        if (!reg_pair_of(args[0], kScratchA, &ra) ||
            !reg_pair_of(args[1], kScratchC, &rb))
            return false;
        if (ra != kScratchA)
            b_.emit(aisa::make_sys_mov64(kScratchA, ra));
        if (rb != kScratchC)
            b_.emit(aisa::make_sys_mov64(kScratchC, rb));
        int pred = alloc_pred();
        if (pred < 0) return false;
        int rd = alloc_regs(2);
        if (rd < 0) {
            free_pred(pred);
            return false;
        }
        b_.emit(aisa::make_sys_setp64(
            is_min ? aisa::sys::CMP_LT : aisa::sys::CMP_GT, pred,
            kScratchA, kScratchC, is_signed ? 0 : 1));
        b_.emit(aisa::make_sys_sel64(rd, kScratchA, kScratchC, pred));
        free_pred(pred);
        vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
        return true;
    }
    if (name == "@llvm.fshl.i32" || name == "@llvm.fshr.i32" ||
        name == "@llvm.fshl.i64" || name == "@llvm.fshr.i64") {
        if (args.size() != 3)
            return fail("LLVM backend: funnel shift expects 3 operands");
        const bool wide = name.find(".i64") != std::string::npos;
        const bool left = name.find("fshl") != std::string::npos;
        if (!wide) {
            int ra = -1, rb = -1, rc = -1;
            if (!reg_of(args[0], kScratchA, &ra) ||
                !reg_of(args[1], kScratchB, &rb) ||
                !reg_of(args[2], kScratchC, &rc))
                return false;
            b_.emit(aisa::make_mov(kScratchA, ra));
            b_.emit(aisa::make_mov(kScratchB, rb));
            b_.emit(aisa::make_mov(kScratchC, rc));
            materialize_int(kScratchD, 31);
            b_.emit(aisa::make_alu(aisa::alu::AND, kScratchD, kScratchC,
                                   kScratchD, aisa::TYP_U32));
            int rd = alloc_regs(1);
            if (rd < 0) return false;
            if (left)
                b_.emit(aisa::make_alu(aisa::alu::SHL, rd, kScratchA,
                                       kScratchC, aisa::TYP_U32));
            else
                b_.emit(aisa::make_alu(aisa::alu::SHR, rd, kScratchA,
                                       kScratchC, aisa::TYP_U32));
            materialize_int(kScratchE, 0);
            b_.emit(aisa::make_alu(aisa::alu::ISUB, kScratchE, kScratchE,
                                   kScratchC, aisa::TYP_U32));
            if (left)
                b_.emit(aisa::make_alu(aisa::alu::SHR, kScratchB, kScratchB,
                                       kScratchE, aisa::TYP_U32));
            else
                b_.emit(aisa::make_alu(aisa::alu::SHL, kScratchB, kScratchB,
                                       kScratchE, aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::OR, rd, rd, kScratchB,
                                   aisa::TYP_U32));
            int pred = alloc_pred();
            if (pred < 0) return false;
            b_.emit(aisa::make_alu_imm(aisa::alu::SETP_EQ, pred,
                                       kScratchD, 0, aisa::TYP_U32));
            aisa::Instr keep = aisa::make_mov(rd, kScratchA);
            keep.pe = true;
            keep.pred = static_cast<uint8_t>(pred);
            b_.emit(keep);
            free_pred(pred);
            vals_[lhs] = Val{Val::Reg, "i32", rd, 1, 0, 0, 0};
            return true;
        }
        int ra = -1, rb = -1, rc = -1;
        if (!reg_pair_of(args[0], kScratchA, &ra) ||
            !reg_pair_of(args[1], kScratchC, &rb) ||
            !reg_pair_of(args[2], kScratchE, &rc))
            return false;
        if (ra != kScratchA)
            b_.emit(aisa::make_sys_mov64(kScratchA, ra));
        if (rb != kScratchC)
            b_.emit(aisa::make_sys_mov64(kScratchC, rb));
        if (rc != kScratchE)
            b_.emit(aisa::make_sys_mov64(kScratchE, rc));
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        materialize_int(kImplScratch0, 63);
        b_.emit(aisa::make_alu(aisa::alu::AND, kImplScratch0,
                               kScratchE, kImplScratch0, aisa::TYP_U32));
        if (left)
            b_.emit(aisa::make_sys(aisa::sys::SHL64, rd, kScratchA,
                                   kScratchE));
        else
            b_.emit(aisa::make_sys(aisa::sys::SHR64, rd, kScratchA,
                                   kScratchE));
        b_.emit(aisa::make_sys_neg64(kScratchE, kScratchE));
        if (left)
            b_.emit(aisa::make_sys(aisa::sys::SHR64, kScratchC,
                                   kScratchC, kScratchE));
        else
            b_.emit(aisa::make_sys(aisa::sys::SHL64, kScratchC,
                                   kScratchC, kScratchE));
        b_.emit(aisa::make_sys(aisa::sys::OR64, rd, rd, kScratchC));
        int pred = alloc_pred();
        if (pred < 0) return false;
        b_.emit(aisa::make_alu_imm(aisa::alu::SETP_EQ, pred,
                                   kImplScratch0, 0, aisa::TYP_U32));
        b_.emit(aisa::make_sys_sel64(rd, kScratchA, rd, pred));
        free_pred(pred);
        vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
        return true;
    }
    return fail("LLVM backend: unknown intrinsic '" + name + "'");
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
    int reg = base.reg;
    int nregs = base.nregs;
    int64_t const_off = base.const_offset;
    Val::Space space = base.space;
    // Every SSA pointer owns its address registers.  Constant-only GEPs would
    // otherwise alias the base pointer's pair; the liveness allocator would
    // then free that pair at the base's last use while the alias is still
    // live.  Copy the base (R0-based shared pointers need no copy), unless the
    // base's only remaining use is this GEP and it is not loop-pinned: then
    // this instruction can overwrite the base pair in place, avoiding an
    // extra live address pair under register pressure.
    bool steal_base = false;
    if (!bv.empty() && bv[0] == '%' && base.reg > 0 &&
        !pinned_.count(bv)) {
        auto uit = uses_left_.find(bv);
        if (uit != uses_left_.end() && uit->second == 1) steal_base = true;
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
    for (size_t i = 2; i < parts.size(); ++i) {
        std::string ty, v;
        if (!parse_typed(parts[i], &ty, &v))
            return fail("LLVM backend: malformed getelementptr index");
        Val idx;
        if (!resolve(v, ty, &idx)) return false;
        if (idx.kind == Val::ImmInt) {
            const_off += idx.imm * static_cast<int64_t>(stride_unit);
            if (const_off > (1 << 17) - 1 || const_off < -(1 << 17))
                return fail("LLVM backend: constant address offset too large");
            continue;
        }
        if (idx.kind != Val::Reg)
            return fail("LLVM backend: unsupported getelementptr index");
        if (ty == "i64" && idx.nregs != 1 && idx.nregs != 2)
            return fail("LLVM backend: i64 GEP index must be a 32-bit value "
                        "widened to i64 (or its low word)");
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
    if (!is_vec4_ty(vty))
        return fail("LLVM backend: extractelement supports only <4 x i32> / "
                    "<4 x float>");
    Val v, idx;
    if (!resolve(vv, vty, &v)) return false;
    if ((v.kind != Val::Reg && v.kind != Val::Ptr) || v.nregs != 4)
        return fail("LLVM backend: extractelement vector is not a "
                    "four-register GPR window");
    if (!resolve(iv, ity, &idx) || idx.kind != Val::ImmInt ||
        idx.imm < 0 || idx.imm > 3)
        return fail("LLVM backend: extractelement index must be constant "
                    "0..3");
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
    const int reg = alloc_regs(phi.nregs);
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

// Uniformity + structured-CFG analysis over the optimized IR.  A value is
// uniform when it is the same in every lane of a warp: constants, push
// constants, workgroup/grid builtins and arithmetic/phis over those values.
// Per-thread builtins, memory loads and texture/MMA results are lane-varying.
// Branch conditions proven uniform keep the original BRA/BRA.P sequence; all
// other structured branches lower to mask-stack regions.
bool Backend::analyze_cfg(const std::string& ir) {
    std::istringstream is(ir);
    std::string line;
    std::string block;
    bool in_function = false;
    bool have_entry = false;

    auto strip_label = [](std::string v) {
        v = trim(v);
        if (v.rfind("label ", 0) == 0) v = trim(v.substr(6));
        if (!v.empty() && v[0] == '%') v = v.substr(1);
        return v;
    };

    while (std::getline(is, line)) {
        const size_t semi = line.find(';');
        if (semi != std::string::npos) line = line.substr(0, semi);
        std::string t = trim(line);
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
        if (!in_function || t.rfind("declare ", 0) == 0) continue;
        if (t.size() > 1 && t.back() == ':' &&
            t.find('=') == std::string::npos) {
            block = trim(t.substr(0, t.size() - 1));
            if (!block.empty() && block[0] == '%') block = block.substr(1);
            if (!have_entry) {
                entry_block_ = block;
                have_entry = true;
            }
            block_ix_[block] = static_cast<int>(blocks_.size());
            blocks_.push_back(block);
            continue;
        }
        if (block.empty()) continue;

        std::string lhs;
        std::string instr = t;
        const size_t eq = t.find(" = ");
        if (eq != std::string::npos) {
            lhs = trim(t.substr(0, eq));
            instr = trim(t.substr(eq + 3));
        }
        if (!lhs.empty()) defs_[lhs] = Def{instr, block};

        Term term;
        if (instr.rfind("br ", 0) == 0) {
            const std::string rest = trim(instr.substr(3));
            if (rest.rfind("label ", 0) == 0) {
                term.kind = Term::Branch;
                term.t = strip_label(rest);
            } else {
                const std::vector<std::string> parts = split_top(rest, ',');
                if (parts.size() == 3) {
                    const std::vector<std::string> head = words(parts[0]);
                    if (head.size() >= 2) term.cond = head.back();
                    term.kind = Term::CondBranch;
                    term.t = strip_label(parts[1]);
                    term.f = strip_label(parts[2]);
                }
            }
        } else if (instr.rfind("switch ", 0) == 0) {
            // switch i32 %sel, label %default [
            //   i32 0, label %bb0
            //   ...
            // ]
            const std::string rest = trim(instr.substr(7));
            const size_t comma = rest.find(',');
            if (comma != std::string::npos) {
                const std::vector<std::string> head =
                    words(rest.substr(0, comma));
                if (head.size() >= 2) term.cond = head.back();
                const size_t lb = rest.find("label ", comma);
                if (lb != std::string::npos) {
                    std::string d = trim(rest.substr(lb + 6));
                    const size_t stop = d.find_first_of(" \n[");
                    if (stop != std::string::npos) d = trim(d.substr(0, stop));
                    term.t = strip_label(d);
                }
                const size_t open = rest.find('[', comma);
                const size_t close = rest.rfind(']');
                if (open != std::string::npos && close != std::string::npos &&
                    close > open) {
                    const std::string body =
                        rest.substr(open + 1, close - open - 1);
                    size_t pos = 0;
                    while (pos < body.size()) {
                        const size_t c2 = body.find(',', pos);
                        if (c2 == std::string::npos) break;
                        const std::string val =
                            trim(body.substr(pos, c2 - pos));
                        const size_t lb2 = body.find("label ", c2);
                        if (lb2 == std::string::npos) break;
                        const size_t end2 = body.find_first_of(" \n", lb2 + 6);
                        std::string lbl = body.substr(
                            lb2 + 6, end2 == std::string::npos
                                         ? std::string::npos
                                         : end2 - (lb2 + 6));
                        char* e = nullptr;
                        const std::vector<std::string> vw = words(val);
                        const std::string num =
                            vw.empty() ? val : vw.back();
                        const long long v = std::strtoll(num.c_str(), &e, 0);
                        term.cases.push_back({v, strip_label(lbl)});
                        pos = end2 == std::string::npos ? body.size() : end2;
                    }
                }
                term.kind = Term::Switch;
            }
        } else if (instr == "ret" || instr.rfind("ret ", 0) == 0 ||
                   instr == "unreachable") {
            term.kind = Term::Return;
        }
        if (term.kind != Term::None) terms_[block] = term;
    }
    if (!have_entry) return fail("LLVM backend: no function blocks");

    // CFG edges.
    for (const std::string& b : blocks_) {
        auto it = terms_.find(b);
        if (it == terms_.end()) continue;
        const Term& term = it->second;
        if (term.kind == Term::Branch) {
            succ_[b].insert(term.t);
            pred_[term.t].insert(b);
        } else if (term.kind == Term::CondBranch) {
            succ_[b].insert(term.t);
            succ_[b].insert(term.f);
            pred_[term.t].insert(b);
            pred_[term.f].insert(b);
        } else if (term.kind == Term::Switch) {
            if (!term.t.empty()) {
                succ_[b].insert(term.t);
                pred_[term.t].insert(b);
            }
            for (const auto& c : term.cases) {
                succ_[b].insert(c.second);
                pred_[c.second].insert(b);
            }
        }
    }

    // Reachability.
    std::vector<std::string> work{entry_block_};
    reachable_.insert(entry_block_);
    while (!work.empty()) {
        const std::string b = work.back();
        work.pop_back();
        auto sit = succ_.find(b);
        if (sit == succ_.end()) continue;
        for (const std::string& s : sit->second) {
            if (reachable_.count(s)) continue;
            reachable_.insert(s);
            work.push_back(s);
        }
    }

    // Dominators.
    const std::set<std::string> all(reachable_.begin(), reachable_.end());
    auto intersect = [](const std::set<std::string>& a,
                        const std::set<std::string>& b) {
        std::set<std::string> out;
        for (const std::string& v : a)
            if (b.count(v)) out.insert(v);
        return out;
    };
    for (const std::string& b : reachable_) dom_[b] = all;
    dom_[entry_block_] = {entry_block_};
    bool changed = true;
    while (changed) {
        changed = false;
        for (const std::string& b : reachable_) {
            if (b == entry_block_) continue;
            std::set<std::string> d;
            bool first = true;
            auto pit = pred_.find(b);
            if (pit != pred_.end()) {
                for (const std::string& p : pit->second) {
                    if (!reachable_.count(p)) continue;
                    if (first) {
                        d = dom_[p];
                        first = false;
                    } else {
                        d = intersect(d, dom_[p]);
                    }
                }
            }
            d.insert(b);
            if (d != dom_[b]) {
                dom_[b] = d;
                changed = true;
            }
        }
    }

    // Post-dominators.  A function with several independent exits has no
    // common post-dominator, which shows up as an empty intersection below.
    for (const std::string& b : reachable_) {
        auto sit = succ_.find(b);
        const bool exit = sit == succ_.end() || sit->second.empty();
        pdom_[b] = exit ? std::set<std::string>{b} : all;
    }
    changed = true;
    while (changed) {
        changed = false;
        for (const std::string& b : reachable_) {
            auto sit = succ_.find(b);
            std::set<std::string> d;
            if (sit == succ_.end() || sit->second.empty()) {
                d.insert(b);
            } else {
                bool first = true;
                for (const std::string& s : sit->second) {
                    if (!reachable_.count(s)) continue;
                    if (first) {
                        d = pdom_[s];
                        first = false;
                    } else {
                        d = intersect(d, pdom_[s]);
                    }
                }
                d.insert(b);
            }
            if (d != pdom_[b]) {
                pdom_[b] = d;
                changed = true;
            }
        }
    }
    auto ipdom = [&](const std::string& b) -> std::string {
        auto it = pdom_.find(b);
        if (it == pdom_.end()) return "";
        std::string best;
        for (const std::string& p : it->second) {
            if (p == b) continue;
            // The closest strict post-dominator has the largest
            // post-dominator set (it contains itself plus every ancestor up
            // to the exit); picking the smallest would choose the farthest
            // exit and delay BSYNC past an inner merge/barrier.
            if (best.empty() || pdom_[p].size() > pdom_[best].size())
                best = p;
        }
        return best;
    };

    // Natural loops (back edges) and their single preheader/exit.
    std::map<std::string, std::set<std::string>> latches;
    for (const std::string& u : reachable_) {
        auto sit = succ_.find(u);
        if (sit == succ_.end()) continue;
        for (const std::string& v : sit->second) {
            if (reachable_.count(v) && dom_[u].count(v))
                latches[v].insert(u);
        }
    }
    for (const auto& entry : latches) {
        LoopInfo li;
        li.header = entry.first;
        li.body.insert(li.header);
        std::vector<std::string> frontier;
        for (const std::string& l : entry.second) {
            li.body.insert(l);
            // A self-loop latch is the header itself; walking its
            // predecessors would incorrectly pull the preheader (and the
            // rest of the function) into the loop body.
            if (l != li.header) frontier.push_back(l);
        }
        while (!frontier.empty()) {
            const std::string b = frontier.back();
            frontier.pop_back();
            auto pit = pred_.find(b);
            if (pit == pred_.end()) continue;
            for (const std::string& p : pit->second) {
                if (!reachable_.count(p) || li.body.count(p)) continue;
                li.body.insert(p);
                frontier.push_back(p);
            }
        }
        std::set<std::string> outside;
        auto hp = pred_.find(li.header);
        if (hp != pred_.end()) {
            for (const std::string& p : hp->second)
                if (reachable_.count(p) && !li.body.count(p))
                    outside.insert(p);
        }
        if (outside.size() == 1) {
            li.preheader = *outside.begin();
        } else {
            li.unsupported = "loop header has " +
                             std::to_string(outside.size()) +
                             " external predecessors";
        }
        std::set<std::string> exits;
        for (const std::string& b : li.body) {
            auto sit = succ_.find(b);
            if (sit == succ_.end()) continue;
            for (const std::string& s : sit->second)
                if (reachable_.count(s) && !li.body.count(s)) exits.insert(s);
        }
        if (exits.size() == 1) {
            li.exit = *exits.begin();
        } else if (!exits.empty()) {
            li.unsupported = "loop has " + std::to_string(exits.size()) +
                             " exit blocks";
        }
        loops_[li.header] = li;
    }
    for (const std::string& b : reachable_) {
        std::string best;
        for (const auto& lp : loops_) {
            if (!lp.second.body.count(b)) continue;
            if (best.empty() || lp.second.body.size() <
                                     loops_[best].body.size())
                best = lp.first;
        }
        if (!best.empty()) block_loop_[b] = best;
    }

    // Reject irreducible control flow before it can be mistaken for a
    // structured selection.  In a reducible CFG every cycle is covered by a
    // natural loop (header dominates every node in the body).  An SCC with
    // more than one block that leaves any node outside all natural loops is
    // irreducible; supporting it would require per-thread PCs.
    {
        std::map<std::string, int> index;
        std::map<std::string, int> low;
        std::set<std::string> on_stack;
        std::vector<std::string> work;
        std::vector<std::vector<std::string>> sccs;
        int next_index = 0;
        std::function<void(const std::string&)> strong =
            [&](const std::string& v) {
                index[v] = low[v] = next_index++;
                work.push_back(v);
                on_stack.insert(v);
                auto sit = succ_.find(v);
                if (sit != succ_.end()) {
                    for (const std::string& w : sit->second) {
                        if (!reachable_.count(w)) continue;
                        if (!index.count(w)) {
                            strong(w);
                            low[v] = std::min(low[v], low[w]);
                        } else if (on_stack.count(w)) {
                            low[v] = std::min(low[v], index[w]);
                        }
                    }
                }
                if (low[v] != index[v]) return;
                std::vector<std::string> scc;
                while (!work.empty()) {
                    const std::string w = work.back();
                    work.pop_back();
                    on_stack.erase(w);
                    scc.push_back(w);
                    if (w == v) break;
                }
                sccs.push_back(std::move(scc));
            };
        for (const std::string& b : reachable_)
            if (!index.count(b)) strong(b);
        for (const auto& scc : sccs) {
            if (scc.size() < 2) continue;
            for (const std::string& b : scc) {
                bool covered = false;
                for (const auto& lp : loops_) {
                    if (lp.second.body.count(b)) {
                        covered = true;
                        break;
                    }
                }
                if (!covered)
                    return fail("LLVM backend: unsupported irreducible control "
                                "flow (cycle block '" + b +
                                "' is not a natural loop); per-thread PCs are "
                                "not implemented");
            }
        }
    }

    // A value is uniform when every active lane of the warp holds the same
    // value.  Constants, push constants and workgroup/grid builtins are
    // uniform; per-thread builtins, memory loads and texture/MMA results are
    // lane-varying.  Arithmetic/selects/conversions depend on their operands.
    //
    // Phi nodes need extra care: their incoming operands can all be uniform
    // while lanes take *different CFG edges* into the merge.  The operand list
    // alone is therefore not a sound uniformity test.  We keep a merge phi
    // uniform only when its incoming predecessor is not control-dependent on a
    // non-uniform branch.  Loop-header phis are the exception: the mask-stack
    // model executes the remaining active lanes of a loop in lockstep, so a
    // uniform loop phi stays uniform even when the loop is entered under a
    // divergent guard.
    std::set<std::string> loop_headers;
    for (const auto& lp : loops_) loop_headers.insert(lp.second.header);
    std::set<std::string> control_dependent;  // blocks, see compute_cd below

    // Where each SSA value is used.  A loop-header phi is uniform while the
    // remaining active lanes iterate in lockstep, but lanes that exit at
    // different iterations can observe different values at/after the loop.
    std::map<std::string, std::set<std::string>> use_blocks;
    for (const auto& d : defs_) {
        for (const std::string& op : ssa_operands(d.second.text))
            if (op != d.first) use_blocks[op].insert(d.second.block);
    }
    for (const auto& t : terms_) {
        if (t.second.kind != Term::CondBranch) continue;
        for (const std::string& op : ssa_operands(t.second.cond))
            use_blocks[op].insert(t.first);
    }

    for (const auto& d : defs_) uniform_[d.first] = true;
    auto operand_uniform = [&](const std::string& raw) -> bool {
        const std::string v = trim(raw);
        if (v.empty()) return true;
        if (v[0] != '%') return true;  // literal / true / false / undef
        auto it = uniform_.find(v);
        return it != uniform_.end() && it->second;
    };
    auto normalize_block = [](std::string v) {
        v = trim(v);
        if (v.rfind("label ", 0) == 0) v = trim(v.substr(6));
        if (!v.empty() && v[0] == '%') v = v.substr(1);
        return v;
    };
    auto uniform_buffer_ptr = [&](const std::string& raw) -> bool {
        std::string v = trim(raw);
        for (int depth = 0; depth < 64 && !v.empty() && v[0] == '%'; ++depth) {
            auto dit = defs_.find(v);
            if (dit == defs_.end()) return false;
            const std::string t = trim(dit->second.text);
            if (t.rfind("call ptr @aurora.uniform_buffer(", 0) == 0 ||
                t.rfind("call ptr @aurora.uniform_buffer_array(", 0) == 0)
                return true;
            if (t.rfind("getelementptr ", 0) == 0 ||
                t.rfind("bitcast ", 0) == 0 ||
                t.rfind("addrspacecast ", 0) == 0) {
                const size_t p = t.find("ptr %");
                if (p == std::string::npos) return false;
                size_t s = p + 4;
                size_t e = s + 1;
                while (e < t.size() &&
                       (std::isalnum(static_cast<unsigned char>(t[e])) ||
                        t[e] == '_' || t[e] == '.'))
                    ++e;
                v = t.substr(s, e - s);
                continue;
            }
            return false;
        }
        return false;
    };
    auto expr_uniform = [&](const std::string& text, const std::string& block,
                            const std::string& name) -> bool {
        const std::string s = trim(text);
        const std::vector<std::string> w = words(s);
        if (w.empty()) return true;
        const std::string& op = w[0];
        if (op == "phi") {
            const bool loop_header = loop_headers.count(block) != 0;
            // A loop-header phi value is only guaranteed warp-uniform while
            // executing that loop.  If any use escapes the loop, per-lane exit
            // iterations can leave different values in the lanes, so the SSA
            // value is lane-varying at those uses.
            if (loop_header) {
                auto uit = use_blocks.find(name);
                if (uit != use_blocks.end()) {
                    const std::set<std::string>& body = loops_[block].body;
                    for (const std::string& ub : uit->second)
                        if (!body.count(ub)) return false;
                }
            }
            size_t pos = 0;
            while (true) {
                const size_t open = s.find('[', pos);
                if (open == std::string::npos) break;
                const size_t close = s.find(']', open + 1);
                if (close == std::string::npos) return false;
                const std::vector<std::string> f =
                    split_top(s.substr(open + 1, close - open - 1), ',');
                if (f.empty() || !operand_uniform(f[0])) return false;
                if (!loop_header) {
                    const std::string pred =
                        f.size() > 1 ? normalize_block(f[1]) : std::string();
                    if (!pred.empty() && control_dependent.count(pred))
                        return false;
                }
                pos = close + 1;
            }
            return true;
        }
        if (op == "alloca") return false;
        if (op == "load") {
            // A load from a lane-uniform address in a uniform buffer is
            // immutable for the whole draw/dispatch, so it is warp-uniform.
            const size_t p = s.find(", ptr %");
            if (p == std::string::npos) return false;
            const size_t st = p + 6;
            size_t e = st + 1;
            while (e < s.size() &&
                   (std::isalnum(static_cast<unsigned char>(s[e])) ||
                    s[e] == '_' || s[e] == '.'))
                ++e;
            const std::string ptr = s.substr(st, e - st);
            return operand_uniform(ptr) && uniform_buffer_ptr(ptr);
        }
        if (op == "call") {
            const size_t at = s.find('@');
            if (at == std::string::npos) return false;
            size_t end = at + 1;
            while (end < s.size() &&
                   (std::isalnum(static_cast<unsigned char>(s[end])) ||
                    s[end] == '_' || s[end] == '.'))
                ++end;
            const std::string fn = s.substr(at + 1, end - at - 1);
            if (fn == "aurora.push_i32" || fn == "aurora.push_f32" ||
                fn == "aurora.inline_i32" || fn == "aurora.inline_f32" ||
                fn.rfind("aurora.workgroup_id_", 0) == 0 ||
                fn.rfind("aurora.num_workgroups_", 0) == 0 ||
                fn.rfind("aurora.storage_image_format", 0) == 0 ||
                fn.rfind("aurora.storage_image_meta", 0) == 0)
                return true;
            if (fn == "aurora.uniform_buffer") return true;
            if (fn == "aurora.uniform_buffer_array") {
                for (const std::string& v : ssa_operands(s))
                    if (!operand_uniform(v)) return false;
                return true;
            }
            return false;
        }
        // Arithmetic, compares, selects, conversions and GEP depend only on
        // their SSA operands.
        for (const std::string& v : ssa_operands(s))
            if (!operand_uniform(v)) return false;
        return true;
    };
    auto cond_uniform = [&](const std::string& b) -> bool {
        auto it = terms_.find(b);
        if (it == terms_.end() ||
            (it->second.kind != Term::CondBranch &&
             it->second.kind != Term::Switch))
            return true;
        return operand_uniform(it->second.cond);
    };

    // Blocks reachable only along one edge of a non-uniform branch are
    // control-dependent on that branch.  Walk the post-dominator tree from
    // each successor up to the branch's immediate post-dominator.
    auto compute_control_dependence = [&]() {
        std::set<std::string> cd;
        for (const auto& bt : terms_) {
            const std::string& b = bt.first;
            if (!reachable_.count(b) ||
                bt.second.kind != Term::CondBranch || cond_uniform(b))
                continue;
            const std::string pd = ipdom(b);
            for (const std::string& s : {bt.second.t, bt.second.f}) {
                if (s == pd) continue;
                std::string cur = s;
                std::set<std::string> visited;
                while (!cur.empty() && cur != pd && reachable_.count(cur) &&
                       visited.insert(cur).second) {
                    cd.insert(cur);
                    cur = ipdom(cur);
                }
            }
        }
        return cd;
    };

    // Monotone fixed point: refining phis to non-uniform can make more branch
    // conditions non-uniform, which expands the control-dependence set.  Both
    // sets only grow, so the iteration terminates.
    while (true) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& d : defs_) {
                const bool u =
                    expr_uniform(d.second.text, d.second.block, d.first);
                if (u != uniform_[d.first]) {
                    uniform_[d.first] = u;
                    changed = true;
                }
            }
        }
        std::set<std::string> next_cd = compute_control_dependence();
        if (next_cd == control_dependent) break;
        control_dependent.swap(next_cd);
    }

    // First pass: a loop needs a region when a non-uniform condition can leave
    // it.  Both-inside branches are ordinary nested selections.
    for (const std::string& b : blocks_) {
        if (!reachable_.count(b)) continue;
        auto tit = terms_.find(b);
        if (tit == terms_.end() || tit->second.kind != Term::CondBranch)
            continue;
        if (cond_uniform(b)) continue;
        auto lit = block_loop_.find(b);
        if (lit == block_loop_.end()) continue;
        LoopInfo& li = loops_[lit->second];
        const bool tin = li.body.count(tit->second.t) != 0;
        const bool fin = li.body.count(tit->second.f) != 0;
        if (tin == fin) {
            if (!tin) {
                li.needs_region = true;
                li.unsupported =
                    "non-uniform branch leaves the loop through two targets";
            }
            continue;
        }
        const std::string out = tin ? tit->second.f : tit->second.t;
        li.needs_region = true;
        if (li.exit.empty() || out != li.exit)
            li.unsupported =
                "non-uniform branch leaves the loop through a non-merge exit";
    }

    for (auto& lp : loops_) {
        LoopInfo& li = lp.second;
        if (!li.needs_region) continue;
        if (!li.unsupported.empty())
            return fail("LLVM backend: unsupported divergent control flow: " +
                        li.unsupported);
        if (li.preheader.empty()) {
            return fail("LLVM backend: unsupported divergent loop: no unique "
                        "preheader");
        }
        // The loop region is opened at the preheader, before its terminator.
        // If the unique external predecessor ends in a conditional branch
        // (the reported `if (c) { while (...) ... }` shape, where the guard
        // block is also the loop preheader), that BSSY would be nested before
        // the guard's own region and PBREAK would park in the wrong mask-stack
        // entry.  Require a plain unconditional edge into the header and fail
        // loudly rather than silently skipping the loop-exit block.
        auto phit = terms_.find(li.preheader);
        if (phit == terms_.end() || phit->second.kind != Term::Branch ||
            phit->second.t != li.header) {
            return fail("LLVM backend: unsupported divergent loop: preheader '" +
                        li.preheader + "' does not end in an unconditional "
                        "branch to header '" + li.header +
                        "' (a conditional guard block cannot be a loop "
                        "preheader); restructure the loop so it has a distinct "
                        "preheader block");
        }
        if (!dom_[li.exit].count(li.preheader)) {
            return fail("LLVM backend: unsupported divergent loop: preheader "
                        "does not dominate the exit block");
        }
        if (block_ix_[li.preheader] >= block_ix_[li.exit]) {
            return fail("LLVM backend: unsupported divergent loop: exit block "
                        "is not after the preheader in the emitted order");
        }
        // Coalesce a nested loop that shares an exit with an enclosing region:
        // breaking the inner loop leaves both, so the outer region suffices.
        for (const auto& other : loops_) {
            if (other.first == lp.first || !other.second.needs_region ||
                other.second.exit != li.exit)
                continue;
            if (dom_[li.preheader].count(other.second.preheader) &&
                !dom_[li.preheader].count(li.exit)) {
                li.open_region = false;
                break;
            }
        }
        if (li.open_region) {
            auto& ops = bssy_opens_[li.preheader];
            if (std::find(ops.begin(), ops.end(), li.exit) == ops.end())
                ops.push_back(li.exit);
            bsync_blocks_.insert(li.exit);
        }
    }

    // OpSwitch is supported on the uniform fast path.  A lane-varying
    // selector would need one mask-stack region per case edge, which is not
    // implemented; reject it loudly rather than miscompile.
    for (const auto& bt : terms_) {
        if (bt.second.kind != Term::Switch) continue;
        if (!reachable_.count(bt.first)) continue;
        if (!cond_uniform(bt.first))
            return fail("LLVM backend: non-uniform OpSwitch selectors are not "
                        "supported (branch on a uniform value or use if/else)");
    }

    // Branch plans.
    for (const std::string& b : blocks_) {
        auto tit = terms_.find(b);
        if (tit == terms_.end() || tit->second.kind != Term::CondBranch)
            continue;
        if (!reachable_.count(b)) continue;
        BranchPlan plan;
        const Term& term = tit->second;
        if (!cond_uniform(b)) {
            auto lit = block_loop_.find(b);
            if (lit != block_loop_.end()) {
                LoopInfo& li = loops_[lit->second];
                const bool tin = li.body.count(term.t) != 0;
                const bool fin = li.body.count(term.f) != 0;
                if (tin != fin) {
                    const std::string out = tin ? term.f : term.t;
                    if (li.exit.empty() || out != li.exit)
                        return fail(
                            "LLVM backend: unsupported divergent branch "
                            "leaving a loop through a non-merge block");
                    plan.mode = term.t == out ? BranchPlan::PBreakTrue
                                              : BranchPlan::PBreakFalse;
                } else if (!tin) {
                    return fail(
                        "LLVM backend: unsupported divergent branch with two "
                        "loop-exit targets (unstructured CFG)");
                } else {
                    const std::string join = ipdom(b);
                    if (join.empty() || join == b || !li.body.count(join))
                        return fail(
                            "LLVM backend: unsupported divergent branch "
                            "inside a loop without a local reconvergence "
                            "block (unstructured CFG)");
                    plan.mode = BranchPlan::Selection;
                    plan.join = join;
                }
            } else {
                const std::string join = ipdom(b);
                if (join.empty() || join == b)
                    return fail(
                        "LLVM backend: unsupported non-uniform branch with no "
                        "structured reconvergence block (unstructured CFG)");
                plan.mode = BranchPlan::Selection;
                plan.join = join;
            }
        }
        branch_plans_[b] = plan;
    }

    // Group selection branches by reconvergence block and open one mask-stack
    // region at a block that dominates both the branch(es) and the join.
    // Normally that anchor is the branch block itself.  If a divergent branch
    // sits inside a loop after another (possibly uniform) branch, the join can
    // be the loop latch: some paths reach the latch without passing the inner
    // branch, so hoisting BSSY to the deepest common dominator (inside the
    // same loop iteration) keeps every BSYNC paired with an executed BSSY.
    // Nested branches that share a join then reuse that single open region.
    std::map<std::string, std::vector<std::string>> join_branches;
    for (const auto& bp : branch_plans_) {
        if (bp.second.mode != BranchPlan::Selection) continue;
        join_branches[bp.second.join].push_back(bp.first);
    }
    for (const auto& jg : join_branches) {
        const std::string& join = jg.first;
        auto jdit = dom_.find(join);
        if (jdit == dom_.end())
            return fail("LLVM backend: internal error: unknown join block '" +
                        join + "'");
        std::set<std::string> common = jdit->second;
        for (const std::string& b : jg.second) {
            auto bdit = dom_.find(b);
            if (bdit == dom_.end())
                return fail("LLVM backend: internal error: unknown branch "
                            "block '" + b + "'");
            std::set<std::string> inter;
            for (const std::string& x : common)
                if (bdit->second.count(x)) inter.insert(x);
            common.swap(inter);
        }
        common.erase(join);
        std::string anchor;
        for (const std::string& a : common) {
            if (anchor.empty() || dom_[a].size() > dom_[anchor].size())
                anchor = a;
        }
        if (anchor.empty())
            return fail("LLVM backend: unsupported non-uniform branch with no "
                        "common dominator for its reconvergence block");
        const std::string join_loop =
            block_loop_.count(join) ? block_loop_.at(join) : std::string();
        const std::string anchor_loop =
            block_loop_.count(anchor) ? block_loop_.at(anchor) : std::string();
        if (join_loop != anchor_loop)
            return fail("LLVM backend: unsupported non-uniform branch whose "
                        "merge crosses a loop iteration boundary");
        if (block_ix_[anchor] >= block_ix_[join])
            return fail("LLVM backend: unsupported non-uniform branch whose "
                        "merge does not follow its region in the emitted "
                        "order");
        for (const std::string& b : jg.second) {
            if (block_ix_[anchor] > block_ix_[b])
                return fail("LLVM backend: internal error: region anchor '" +
                            anchor + "' is emitted after branch '" + b + "'");
            branch_plans_[b].open_region = false;
        }
        bssy_opens_[anchor].push_back(join);
        bsync_blocks_.insert(join);
    }

    // Outer regions open first when several share a preheader; their joins are
    // later in the emitted block order.
    for (auto& op : bssy_opens_) {
        std::sort(op.second.begin(), op.second.end(),
                  [&](const std::string& a, const std::string& c) {
                      return block_ix_[a] > block_ix_[c];
                  });
    }

    // Compile-time mask-stack validation.  Walk the emitted block order and
    // model the BSSY/BSYNC nesting exactly as lower_line will emit it.  This
    // rejects a program that would overflow the architectural depth of 8 (or
    // would emit a region-less divergent branch) before any code runs.
    {
        std::vector<std::string> stack;
        auto open_region = [&](const std::string& join) -> bool {
            for (const std::string& open : stack)
                if (open == join)
                    return fail("LLVM backend: internal error: two open mask "
                                "regions share BSYNC target '" + join + "'");
            stack.push_back(join);
            if (stack.size() > 8)
                return fail("LLVM backend: mask-stack depth 8 exceeded at "
                            "region '" + join +
                            "' (AISA v2 supports at most 8 nested regions)");
            return true;
        };
        for (const std::string& b : blocks_) {
            if (!reachable_.count(b)) continue;
            if (bsync_blocks_.count(b)) {
                if (stack.empty())
                    return fail("LLVM backend: internal error: BSYNC block '" +
                                b + "' has no open region");
                if (stack.back() != b)
                    return fail("LLVM backend: internal error: region '" +
                                stack.back() + "' does not close at BSYNC '" +
                                b + "'");
                stack.pop_back();
            }
            auto oit = bssy_opens_.find(b);
            if (oit != bssy_opens_.end())
                for (const std::string& join : oit->second)
                    if (!open_region(join)) return false;
            auto bit = branch_plans_.find(b);
            if (bit == branch_plans_.end()) continue;
            const BranchPlan& plan = bit->second;
            if (plan.mode == BranchPlan::PBreakTrue ||
                plan.mode == BranchPlan::PBreakFalse) {
                if (stack.empty())
                    return fail("LLVM backend: internal error: per-lane loop "
                                "exit in '" + b + "' has no open region");
            } else if (plan.mode == BranchPlan::Selection) {
                if (plan.open_region) {
                    if (!open_region(plan.join)) return false;
                } else if (std::find(stack.begin(), stack.end(), plan.join) ==
                           stack.end()) {
                    return fail("LLVM backend: internal error: divergent "
                                "branch in '" + b +
                                "' would be emitted without an enclosing "
                                "region for join '" + plan.join + "'");
                }
            }
        }
        if (!stack.empty())
            return fail("LLVM backend: internal error: region '" +
                        stack.back() + "' was never closed by a BSYNC");
    }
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
    // Coalesce loop-carried join phis onto their pinned loop-header phi when
    // the join phi only feeds that header on the backedge and carries the
    // header value on another edge.  This is the canonical if-updated loop
    // variable shape and avoids holding a second vector of live registers
    // across the entire loop body.
    std::set<std::string> alias_targets;
    for (const auto& jkv : phis_by_result_) {
        const std::string& jname = jkv.first;
        const Phi& jphi = jkv.second;
        auto uit = uses_left_.find(jname);
        if (uit == uses_left_.end() || uit->second != 1) continue;
        auto jbit = phi_block_.find(jname);
        if (jbit == phi_block_.end()) continue;
        const std::string& jblock = jbit->second;
        auto jix = block_ix_.find(jblock);
        if (jix == block_ix_.end()) continue;
        for (const auto& hkv : phis_by_result_) {
            const std::string& hname = hkv.first;
            const Phi& hphi = hkv.second;
            if (hname == jname || hphi.ty != jphi.ty) continue;
            if (alias_targets.count(hname)) continue;
            if (!pinned_.count(hname)) continue;
            auto hbit = phi_block_.find(hname);
            if (hbit == phi_block_.end()) continue;
            const std::string& hblock = hbit->second;
            auto hix = block_ix_.find(hblock);
            if (hix == block_ix_.end() || hix->second >= jix->second)
                continue;
            bool h_from_j = false;
            for (const auto& e : hphi.incoming)
                if (e.first == jname && e.second == jblock)
                    h_from_j = true;
            bool j_from_h = false;
            for (const auto& e : jphi.incoming)
                if (e.first == hname) j_from_h = true;
            if (h_from_j && j_from_h) {
                phi_alias_[jname] = hname;
                alias_targets.insert(hname);
                break;
            }
        }
    }
    return true;
}

bool Backend::emit_edges(const std::string& pred, const std::string& succ) {
    auto it = block_phis_.find(succ);
    if (it == block_phis_.end()) return true;
    if (!emitted_phi_edges_.insert({pred, succ}).second) return true;
    for (const std::string& name : it->second) {
        auto pit = phis_by_result_.find(name);
        if (pit == phis_by_result_.end())
            return fail("LLVM backend: missing phi record");
        Phi& phi = pit->second;
        if (ensure_phi_reg(phi) < 0) return false;
        const std::pair<std::string, std::string>* edge = nullptr;
        for (const auto& e : phi.incoming)
            if (e.second == pred) {
                edge = &e;
                break;
            }
        if (!edge)
            return fail("LLVM backend: phi " + name + " has no incoming value "
                        "for predecessor " + pred);
        Val v;
        if (!resolve(edge->first, phi.ty, &v)) return false;
        if (phi.ty == "i64" || phi.ty == "ptr") {
            int sr = -1;
            if (!reg_pair_of(v, kImplScratch0, &sr)) return false;
            if (sr != phi.reg) b_.emit(aisa::make_sys_mov64(phi.reg, sr));
            // A GEP pointer may carry a constant byte offset separately from
            // its register pair; fold it into the carried pointer value so
            // the phi result (used as a pointer on the next edge) includes it.
            if (phi.ty == "ptr" && v.kind == Val::Ptr &&
                v.const_offset != 0) {
                materialize_i64(kImplScratch0,
                                static_cast<uint64_t>(v.const_offset));
                b_.emit(aisa::make_alu(aisa::alu::IADD64, phi.reg, phi.reg,
                                       kImplScratch0, aisa::TYP_U32));
            }
        } else if (phi.ty == "i1") {
            if (v.kind == Val::Pred) {
                b_.emit(aisa::make_p2r(phi.reg, v.reg));
            } else if (v.kind == Val::ImmInt) {
                materialize_int(phi.reg, v.imm != 0 ? 1 : 0);
            } else if (v.kind == Val::Reg) {
                if (v.reg != phi.reg)
                    b_.emit(aisa::make_mov(phi.reg, v.reg));
            } else {
                return fail("LLVM backend: unsupported i1 phi operand");
            }
        } else {
            int sr = -1;
            if (!reg_of(v, kScratchA, &sr)) return false;
            if (sr != phi.reg) b_.emit(aisa::make_mov(phi.reg, sr));
        }
        maybe_release(edge->first);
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
    if (c.kind == Val::ImmInt) {
        b_.bra(label_for(c.imm != 0 ? t : f));
        return true;
    }
    int cond_pred = -1, cond_tmp = -1;
    if (!bool_to_pred(c, kScratchA, &cond_pred, &cond_tmp)) return false;
    const auto plan_it = branch_plans_.find(current_block_);
    const BranchPlan* plan =
        plan_it == branch_plans_.end() ? nullptr : &plan_it->second;
    {
        // Safety net: never lower a lane-varying condition to a bare BRA.P.
        // analyze_cfg must have assigned a mask-stack plan; unreachable blocks
        // are not planned, so reject them rather than emit an illegal branch.
        auto tit = terms_.find(current_block_);
        bool cond_uniform = true;
        if (tit != terms_.end() && tit->second.kind == Term::CondBranch) {
            const std::string& cond = tit->second.cond;
            if (!cond.empty() && cond[0] == '%') {
                auto uit = uniform_.find(cond);
                cond_uniform = uit != uniform_.end() && uit->second;
            }
        }
        if (!cond_uniform &&
            (!plan || plan->mode == BranchPlan::Fast)) {
            if (cond_tmp >= 0) free_pred(cond_tmp);
            return fail("LLVM backend: internal error: a lane-varying branch "
                        "condition in block '" + current_block_ +
                        "' has no structured BSSY region plan");
        }
    }
    if (plan) {
        if (plan->mode == BranchPlan::PBreakTrue ||
            plan->mode == BranchPlan::PBreakFalse) {
            const bool exit_on_true = plan->mode == BranchPlan::PBreakTrue;
            b_.pbreak(cond_pred, !exit_on_true);
            b_.bra(label_for(exit_on_true ? f : t));
            if (cond_tmp >= 0) free_pred(cond_tmp);
            return true;
        }
        if (plan->mode == BranchPlan::Selection && plan->open_region)
            b_.bssy(label_for(plan->join));
    }
    b_.bra_pred(cond_pred, false, label_for(t));
    b_.bra(label_for(f));
    if (cond_tmp >= 0) free_pred(cond_tmp);
    return true;
}

bool Backend::lower_switch(const std::string& rest) {
    (void)rest;
    auto tit = terms_.find(current_block_);
    if (tit == terms_.end() || tit->second.kind != Term::Switch)
        return fail("LLVM backend: internal error: switch terminator not "
                    "planned");
    const Term& term = tit->second;
    Val sel;
    if (!resolve(term.cond, "i32", &sel))
        return fail("LLVM backend: cannot resolve the switch selector");
    int ra = -1;
    if (!reg_of(sel, kScratchA, &ra)) return false;
    const int pred = alloc_pred();
    if (pred < 0) return false;
    for (const auto& c : term.cases) {
        if (!emit_edges(current_block_, c.second)) return false;
        materialize_int(kScratchB, c.first);
        b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, pred, ra, kScratchB,
                               aisa::TYP_U32));
        b_.bra_pred(pred, false, label_for(c.second));
    }
    free_pred(pred);
    if (term.t.empty())
        return fail("LLVM backend: switch has no default label");
    if (!emit_edges(current_block_, term.t)) return false;
    b_.bra(label_for(term.t));
    return true;
}

bool Backend::lower_select(const std::string& lhs, const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() != 3) return fail("LLVM backend: malformed select");
    std::vector<std::string> head = words(parts[0]);
    if (head.size() < 2) return fail("LLVM backend: malformed select head");
    const std::string cond = head.back();
    std::string ty, av, bv;
    if (!parse_typed(parts[1], &ty, &av)) return false;
    if (!parse_typed(parts[2], &ty, &bv)) return false;
    Val c, a, b;
    if (!resolve(cond, "i1", &c) || !resolve(av, ty, &a) ||
        !resolve(bv, ty, &b))
        return false;
    if (ty == "i1") {
        // Boolean select: materialise the three predicates as 0/1 lane bits,
        // combine with integer logic, and turn the result back into a
        // predicate.  simplifycfg uses this form for merged guards/breaks.
        auto bits = [&](const Val& v, int reg) -> bool {
            if (v.kind == Val::Pred) {
                aisa::Instr p2r;
                p2r.cls = aisa::CLS_MISC;
                p2r.op = aisa::misc::P2R;
                p2r.rd = static_cast<uint8_t>(reg);
                p2r.pred = static_cast<uint8_t>(v.reg);
                b_.emit(p2r);
                return true;
            }
            if (v.kind == Val::ImmInt) {
                materialize_int(reg, v.imm != 0 ? 1 : 0);
                return true;
            }
            if (v.kind == Val::Reg) {
                b_.emit(aisa::make_mov(reg, v.reg));
                return true;
            }
            return fail("LLVM backend: unsupported i1 select operand");
        };
        if (!bits(c, kScratchA) || !bits(a, kScratchB) ||
            !bits(b, kScratchC))
            return false;
        materialize_int(kScratchD, -1);
        b_.emit(aisa::make_alu(aisa::alu::XOR, kScratchD, kScratchA,
                               kScratchD));
        b_.emit(aisa::make_alu(aisa::alu::AND, kScratchD, kScratchD,
                               kScratchC));
        b_.emit(aisa::make_alu(aisa::alu::AND, kScratchA, kScratchA,
                               kScratchB));
        b_.emit(aisa::make_alu(aisa::alu::OR, kScratchD, kScratchA,
                               kScratchD));
        const int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_mov(rd, kScratchD));
        vals_[lhs] = Val{Val::Reg, "i1", rd, 1, 0, 0, 0};
        return true;
    }
    int cond_pred = -1, cond_tmp = -1;
    if (!bool_to_pred(c, kScratchA, &cond_pred, &cond_tmp)) return false;
    if (ty == "i64") {
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        int ra = -1, rb = -1;
        if (!reg_pair_of(a, kImplScratch0, &ra) ||
            !reg_pair_of(b, kScratchE, &rb))
            return false;
        b_.emit(aisa::make_sys_sel64(rd, ra, rb, cond_pred));
        if (cond_tmp >= 0) free_pred(cond_tmp);
        vals_[lhs] = Val{Val::Reg, ty, rd, 2, 0, 0, 0};
        return true;
    }
    if (ty == "ptr") {
        if ((a.kind != Val::Ptr && a.kind != Val::Reg) ||
            (b.kind != Val::Ptr && b.kind != Val::Reg))
            return fail("LLVM backend: pointer select requires two pointer "
                        "operands");
        if (a.reg < 0 || b.reg < 0 || a.nregs < 2 || b.nregs < 2)
            return fail("LLVM backend: pointer select operand has no address");
        const bool physical = a.space == Val::Space::Physical ||
                              b.space == Val::Space::Physical;
        if (physical &&
            (a.space != Val::Space::Physical ||
             b.space != Val::Space::Physical))
            return fail("LLVM backend: pointer select across address spaces "
                        "is not supported");
        // A pointer Val may carry a constant byte offset separately from its
        // register pair (from getelementptr).  Fold each offset into a temporary
        // address pair before selecting so the result includes it.
        auto fold_offset = [&](const Val& v, int* out_reg, int* temp_reg,
                               int* temp_n) -> bool {
            *temp_reg = -1;
            *temp_n = 0;
            if (v.const_offset == 0) {
                *out_reg = v.reg;
                return true;
            }
            const int tmp = alloc_regs(2);
            if (tmp < 0) return false;
            *temp_reg = tmp;
            *temp_n = 2;
            b_.emit(aisa::make_mov(tmp, v.reg));
            b_.emit(aisa::make_mov(tmp + 1, v.reg + 1));
            const int64_t off = v.const_offset;
            if (physical) {
                materialize_i64(kImplScratch0,
                                static_cast<uint64_t>(off));
                b_.emit(aisa::make_alu(aisa::alu::IADD64, tmp, tmp,
                                       kImplScratch0, aisa::TYP_U32));
            } else if (off >= -(1LL << 17) && off <= ((1LL << 17) - 1)) {
                b_.emit(aisa::make_alu_imm(aisa::alu::IADD, tmp, tmp,
                                           static_cast<int32_t>(off),
                                           aisa::TYP_U32));
            } else {
                materialize_int(kScratchC, off);
                if (!add_to_pair(tmp, kScratchC)) {
                    free_regs(tmp, 2);
                    *temp_reg = -1;
                    *temp_n = 0;
                    return false;
                }
            }
            *out_reg = tmp;
            return true;
        };
        int ar = -1, br = -1, atmp = -1, btmp = -1, an = 0, bn = 0;
        if (!fold_offset(a, &ar, &atmp, &an) ||
            !fold_offset(b, &br, &btmp, &bn)) {
            if (atmp >= 0) free_regs(atmp, an);
            if (btmp >= 0) free_regs(btmp, bn);
            return false;
        }
        int rd = alloc_regs(2);
        if (rd < 0) {
            if (atmp >= 0) free_regs(atmp, an);
            if (btmp >= 0) free_regs(btmp, bn);
            return false;
        }
        b_.emit(aisa::make_mov(rd, br));
        b_.emit(aisa::make_mov(rd + 1, br + 1));
        aisa::Instr lo = aisa::make_mov(rd, ar);
        lo.pe = true;
        lo.pred = static_cast<uint8_t>(cond_pred);
        b_.emit(lo);
        aisa::Instr hi = aisa::make_mov(rd + 1, ar + 1);
        hi.pe = true;
        hi.pred = static_cast<uint8_t>(cond_pred);
        b_.emit(hi);
        if (atmp >= 0) free_regs(atmp, an);
        if (btmp >= 0) free_regs(btmp, bn);
        if (cond_tmp >= 0) free_pred(cond_tmp);
        vals_[lhs] = Val{Val::Ptr, "ptr", rd, 2, 0, 0, 0,
                         physical ? Val::Space::Physical
                                  : Val::Space::Global};
        return true;
    }
    if (ty != "float" && ty != "i32" && ty != "i8" && ty != "i16")
        return fail("LLVM backend: select supports float/i8/i16/i32/i64/i1/ptr "
                    "only");
    int rd = alloc_regs(1);
    if (rd < 0) return false;
    int ra = -1, rb = -1;
    if (!reg_of(a, kScratchA, &ra) || !reg_of(b, kScratchB, &rb))
        return false;
    if (ty == "float") {
        aisa::Instr sel = aisa::make_fp(aisa::fp::FSEL, rd, ra, rb);
        sel.pred = static_cast<uint8_t>(cond_pred);
        b_.emit(sel);
    } else {
        b_.emit(aisa::make_mov(rd, rb));
        aisa::Instr mv = aisa::make_mov(rd, ra);
        mv.pe = true;
        mv.pred = static_cast<uint8_t>(cond_pred);
        b_.emit(mv);
    }
    if (cond_tmp >= 0) free_pred(cond_tmp);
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
    if (op == "add" || op == "sub" || op == "mul" || op == "udiv" ||
        op == "sdiv" || op == "urem" || op == "srem" || op == "and" ||
        op == "or" || op == "xor" || op == "shl" || op == "lshr" ||
        op == "ashr" || op == "fadd" || op == "fsub" || op == "fmul" ||
        op == "fdiv") {
        std::string tail = rest.substr(op.size());
        while (!tail.empty() && tail[0] == ' ') tail.erase(0, 1);
        const std::vector<std::string> tw = words(tail);
        size_t skip = 0;
        while (skip < tw.size() &&
               (tw[skip] == "nsw" || tw[skip] == "nuw" || tw[skip] == "exact" ||
                tw[skip] == "disjoint" || tw[skip] == "nneg" ||
                tw[skip] == "samesign"))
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
    if (op == "extractelement")
        return lower_extractelement(lhs, rest.substr(op.size()));
    if (op == "insertelement")
        return lower_insertelement(lhs, rest.substr(op.size()));
    if (op == "phi") return lower_phi(lhs, rest.substr(3));
    if (op == "br") return lower_branch(rest.substr(2));
    if (op == "switch") return lower_switch(rest.substr(6));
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
        if (!reg_of(v, kScratchA, &ra)) return false;
        b_.emit(aisa::make_fp1(aisa::fp::FNEG, rd, ra));
        vals_[lhs] = Val{Val::Reg, tw[0], rd, 1, 0, 0, 0};
        return true;
    }
    if (op == "alloca")
        return fail("LLVM backend: alloca survived opt (mem2reg did not "
                    "eliminate it); this is outside the supported subset");
    if (op == "zext" || op == "sext" || op == "trunc" || op == "bitcast" ||
        op == "sitofp" || op == "uitofp" || op == "fptosi" || op == "fptoui" ||
        op == "inttoptr" || op == "ptrtoint")
        return lower_convert(lhs, op, rest.substr(op.size()));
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
        if (bsync_blocks_.count(name)) b_.bsync();
        auto oit = bssy_opens_.find(name);
        if (oit != bssy_opens_.end()) {
            for (const std::string& join : oit->second)
                b_.bssy(label_for(join));
        }
        auto phit = block_phis_.find(name);
        if (phit != block_phis_.end()) {
            for (const std::string& pname : phit->second) {
                auto pit = phis_by_result_.find(pname);
                if (pit == phis_by_result_.end())
                    return fail("LLVM backend: missing phi record");
                if (ensure_phi_reg(pit->second) < 0) return false;
            }
        }
        for (auto dit = deferred_release_.begin();
             dit != deferred_release_.end();) {
            auto uit = uses_left_.find(*dit);
            if (uit != uses_left_.end() && uit->second == 0 &&
                can_release_pinned(*dit)) {
                free_val(*dit);
                dit = deferred_release_.erase(dit);
            } else {
                ++dit;
            }
        }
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
    // Release the operands after the instruction consumes them.  A value is
    // freed when its last textual use has been lowered; cross-block values
    // are pinned by analyze_uses().  Phi operands are consumed on CFG edges by
    // emit_edges(), not at the textual phi line, so leave their use counts
    // intact here (releasing them early would free a loop-carried producer at
    // its definition before the backedge copy).
    const bool is_phi = instr.rfind("phi ", 0) == 0;
    const std::vector<std::string> operands = ssa_operands(instr);
    if (!lower_instr(lhs, instr)) return false;
    if (!is_phi) release_operands(operands);
    if (!lhs.empty()) release_if_unused(lhs);
    return true;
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
        if (!in_function) continue;
        if (t.rfind("declare ", 0) == 0) continue;
        if (!lower_line(t)) return false;
    }
    if (in_function) return fail("LLVM backend: unterminated function");
    if (physical_trap_used_) {
        b_.bind(physical_trap_label_);
        aisa::Instr trap;
        trap.cls = aisa::CLS_CTRL;
        trap.op = aisa::ctrl::TRAP;
        b_.emit(trap);
    }
    if (b_.num_instructions() == 0)
        return fail("LLVM backend: no AISA instructions were emitted");
    return true;
}

// LLVM prints basic blocks in creation order, which need not place an early
// return block after the blocks that branch to it (for example `common.ret`
// can be printed between the entry branch and the following body block).
// The structured divergence lowering emits the closing BSYNC at the join
// block, so a terminal/return block must follow its branch blocks.  Move only
// terminal blocks to the end; keeping every other block in textual order
// preserves the backend's liveness/release order for cross-block values.
std::string reorder_terminal_blocks(const std::string& ir) {
    std::istringstream is(ir);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(is, line)) lines.push_back(line);
    std::string out;
    size_t i = 0;
    while (i < lines.size()) {
        const std::string t = trim(lines[i]);
        if (t.rfind("define ", 0) != 0) {
            out += lines[i] + "\n";
            ++i;
            continue;
        }
        const std::string header = lines[i++];
        std::vector<std::string> prefix;
        std::vector<std::string> order;
        std::map<std::string, std::vector<std::string>> chunks;
        std::string cur;
        while (i < lines.size()) {
            std::string code = lines[i];
            const size_t semi = code.find(';');
            if (semi != std::string::npos) code = code.substr(0, semi);
            const std::string lt = trim(code);
            if (lt == "}") {
                ++i;
                break;
            }
            const bool is_label = lt.size() > 1 && lt.back() == ':' &&
                                  lt.find('=') == std::string::npos;
            if (is_label) {
                std::string name = trim(lt.substr(0, lt.size() - 1));
                if (!name.empty() && name[0] == '%') name = name.substr(1);
                cur = name;
                order.push_back(name);
                chunks[name].push_back(lines[i]);
            } else if (cur.empty()) {
                prefix.push_back(lines[i]);
            } else {
                chunks[cur].push_back(lines[i]);
            }
            ++i;
        }
        std::vector<std::string> emit;
        std::vector<std::string> terminal;
        for (const auto& name : order) {
            bool is_terminal = false;
            for (const auto& l : chunks[name]) {
                std::string code = l;
                const size_t semi = code.find(';');
                if (semi != std::string::npos) code = code.substr(0, semi);
                const std::string lt = trim(code);
                if (lt == "ret" || lt.rfind("ret ", 0) == 0 ||
                    lt == "unreachable" || lt.rfind("unreachable ", 0) == 0) {
                    is_terminal = true;
                }
            }
            if (is_terminal) terminal.push_back(name);
            else emit.push_back(name);
        }
        for (const auto& name : terminal) emit.push_back(name);
        out += header + "\n";
        for (const auto& l : prefix) out += l + "\n";
        for (const auto& name : emit)
            for (const auto& l : chunks[name]) out += l + "\n";
        out += "}\n";
    }
    return out;
}

bool Backend::run(const std::string& ir, std::vector<uint64_t>* code,
                  std::string* listing) {
    // LLVM prints a switch with case list on continuation lines.  Collapse
    // those lines so the single-line terminator parser sees one instruction.
    std::string joined;
    {
        std::istringstream is(ir);
        std::string line;
        std::string pending;
        bool in_switch = false;
        while (std::getline(is, line)) {
            if (in_switch) {
                pending += " " + trim(line);
                if (line.find(']') != std::string::npos) {
                    joined += pending + "\n";
                    in_switch = false;
                }
                continue;
            }
            const std::string t = trim(line);
            if (t.rfind("switch ", 0) == 0 &&
                t.find(']') == std::string::npos) {
                pending = t;
                in_switch = true;
                continue;
            }
            joined += line + "\n";
        }
        if (in_switch) joined += pending + "\n";
    }
    if (ir.find("call void @aurora.coop_") != std::string::npos)
        value_limit_ = kCoopValueEnd;
    // S5.3 prescan module-level cache-policy metadata before lowering any
    // helper/entry instruction so loads/stores/textures in helper functions
    // see the same policy. Reserved values reject loudly.
    {
        const std::string key = "call void @aurora.cache_policy(i32 ";
        size_t pos = 0;
        bool seen = false;
        while ((pos = joined.find(key, pos)) != std::string::npos) {
            const size_t a = pos + key.size();
            const size_t b = joined.find(')', a);
            if (b == std::string::npos)
                return fail("LLVM backend: malformed cache_policy call");
            const std::string num = trim(joined.substr(a, b - a));
            if (num.empty() ||
                num.find_first_not_of("0123456789") != std::string::npos)
                return fail("LLVM backend: malformed cache_policy value");
            const long v = std::strtol(num.c_str(), nullptr, 10);
            if (v < 0 || v >= 4)
                return fail("LLVM backend: reserved cache-policy value " +
                            num + " (supported 0..3)");
            if (seen && cache_policy_ != static_cast<uint32_t>(v))
                return fail("LLVM backend: conflicting cache-policy metadata");
            cache_policy_ = static_cast<uint32_t>(v);
            seen = true;
            pos = b;
        }
    }
    joined = reorder_terminal_blocks(joined);
    if (!analyze_cfg(joined)) return false;
    if (!analyze_uses(joined)) return false;
    if (!parse_and_lower(joined)) return false;
    std::string err;
    if (!b_.finish(&err)) return fail("AISA branch layout: " + err);
    *code = b_.words();
    // S5.3 encode the module cache policy into the in-instruction sideband:
    // class-2 non-atomic global LDG/STG/LD/ST -> rc[2:0] (rc[4:3]=0);
    // class-5 TEX/TLD/TXL/TEX.GRAD/TEX.CUBE -> {sat,absA,negA} with
    // {absB,negB}=0. Policy 0 (inherit) leaves every word unchanged.
    if (cache_policy_ != 0) {
        for (uint64_t &w : *code) {
            aisa::Instr ins = aisa::Instr::decode(w);
            bool changed = false;
            if (ins.cls == aisa::CLS_MEM) {
                const uint8_t op = ins.op_base();
                if (op == aisa::mem::LDG || op == aisa::mem::STG ||
                    op == aisa::mem::LD || op == aisa::mem::ST ||
                    op == aisa::mem::LDG_128 || op == aisa::mem::STG_128) {
                    ins.rc = static_cast<uint8_t>(cache_policy_ & 7u);
                    changed = true;
                }
            } else if (ins.cls == aisa::CLS_TEX) {
                const uint8_t op = ins.op_base();
                if (op == aisa::tex::TEX || op == aisa::tex::TXL ||
                    op == aisa::tex::TLD || op == aisa::tex::TEX_GRAD ||
                    op == aisa::tex::TEX_CUBE) {
                    ins.sat = (cache_policy_ >> 2) & 1u;
                    ins.abs_a = (cache_policy_ >> 1) & 1u;
                    ins.neg_a = cache_policy_ & 1u;
                    ins.abs_b = false;
                    ins.neg_b = false;
                    changed = true;
                }
            }
            if (changed) w = ins.encode();
        }
    }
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
                              const CompileOptions& options,
                              const GraphicsInfo& graphics,
                              uint32_t smem_bytes) {
    BackendResult out;
    std::string error;
    Backend b(options, graphics, smem_bytes, &error);
    if (!b.run(ir, &out.code, &out.listing)) {
        out.error = error.empty() ? "LLVM backend failed" : error;
        return out;
    }
    out.ok = true;
    return out;
}

}  // namespace llvm_backend
}  // namespace aurora
