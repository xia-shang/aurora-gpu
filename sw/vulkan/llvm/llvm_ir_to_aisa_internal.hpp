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
#pragma once

// ---------------------------------------------------------------------------
// Internal LLVM IR -> AISA backend module declarations.
// Split from llvm_ir_to_aisa.cpp; see that file for the lowering entry point.
// ---------------------------------------------------------------------------
namespace aurora {
namespace llvm_backend {
namespace ir_detail {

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

inline std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

inline std::vector<std::string> split_top(const std::string& s, char delim) {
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

inline std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream is(s);
    std::string w;
    while (is >> w) out.push_back(w);
    return out;
}

inline bool is_vec4_ty(const std::string& ty) {
    return ty == "<4 x i32>" || ty == "<4 x float>";
}

// Packed 16-bit vector produced by LLVM InstCombine when 32-bit vector loads
// or values are narrowed to 16-bit lanes (e.g. 16-bit storage conversion):
// the four 32-bit GPRs of a <4 x i32> window hold the eight i16 halves in
// little-endian order (element 2k in the low half of register k).
inline bool is_vec8_i16_ty(const std::string& ty) {
    return ty == "<8 x i16>";
}

inline std::string vec4_elem_ty(const std::string& ty) {
    if (ty == "<4 x i32>") return "i32";
    if (ty == "<4 x float>") return "float";
    return "";
}

inline uint32_t type_size(const std::string& ty) {
    if (ty == "i1" || ty == "i8") return 1;
    if (ty == "i16" || ty == "half") return 2;
    if (ty == "i32" || ty == "float") return 4;
    if (ty == "i64" || ty == "double" || ty == "ptr") return 8;
    if (is_vec4_ty(ty)) return 16;
    return 0;
}

// Collect the SSA operands (`%name`) referenced by an instruction text.
inline std::vector<std::string> ssa_operands(const std::string& text) {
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
            uint32_t smem_bytes, std::string* error,
            bool pressure_relief = false)
        : opts_(options), graphics_(graphics), smem_bytes_(smem_bytes),
          error_(error), pressure_relief_(pressure_relief) {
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
    // Exact binary16 <-> binary32 bit conversion through AISA integer ALU
    // ops.  Live temporaries use R24..R29; R30 may hold an immediate operand
    // and R31 is only clobbered inside materialize_int().  `rd` is an
    // allocated value register (R1..R23); `arg` is the i16/float operand Val.
    bool lower_f16_to_f32_alu(int rd, const Val& arg,
                              int subword_shift = 0);
    bool lower_f32_to_f16_alu(int rd, const Val& arg, bool round_to_zero);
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
    // Emit edge-trampoline phi copies for forward targets just before the
    // target block is lowered, so target phi destination registers are not
    // reserved across unrelated earlier blocks.
    bool flush_deferred_edges_for(const std::string& block);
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
    int try_alloc_regs(int n);
    int try_borrow_dying(const std::string& name, const Val& v);
    int try_borrow_dying_pair(const std::string& name, const Val& v);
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
    bool pressure_relief_ = false;
    std::map<std::string, Val> vals_;
    std::map<std::string, Phi> phis_by_result_;
    std::map<std::string, std::vector<std::string>> block_phis_;
    // Pred/successor phi-edge copies are emitted once; switch cases (or a
    // degenerate conditional branch) may name the same successor repeatedly.
    std::set<std::pair<std::string, std::string>> emitted_phi_edges_;
    std::map<std::string,
             std::vector<std::pair<std::string, std::string>>>
        deferred_edges_;
    // Loops whose back edges can re-enter a textual use of a pinned value.
    // A value pinned for a loop body use (for example a value produced by an
    // earlier loop and read inside a later loop) must stay allocated until
    // execution leaves every such loop, not merely until its last textual use.
    std::map<std::string, std::set<std::string>> pinned_loops_;
    // Per-block textual operand use counts (non-phi instructions) and values
    // consumed as phi incoming operands on some edge.  Used by select
    // coalescing to prove a phi update is the last use in its body block.
    std::map<std::string, std::map<std::string, int>> block_uses_;
    std::map<std::string, int> current_block_uses_;
    std::set<std::string> phi_operand_uses_;
    // Value -> set of phi results that consume it as an incoming operand,
    // and non-phi textual use counts.  Used to coalesce merge-phi
    // destinations onto dead-only-incoming SSA registers under pressure.
    std::map<std::string, std::set<std::string>> phi_operand_users_;
    std::map<std::string, int> nonphi_uses_;
    // SSA values whose every use is a getelementptr operand (so an
    // i32->i64 extension can keep only the low 32-bit word live).
    std::map<std::string, int> gep_uses_;
    std::set<std::string> gep_index_only_;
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

}  // namespace ir_detail
}  // namespace llvm_backend
}  // namespace aurora
