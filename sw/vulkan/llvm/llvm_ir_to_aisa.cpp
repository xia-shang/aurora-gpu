// LLVM IR -> AISA v1 backend (alloc/liveness, call/intrinsic lowering, entry).
// (split from the single-file backend; shared declarations live in
// llvm_ir_to_aisa_internal.hpp, arithmetic lowering in llvm_ir_to_aisa_arith.cpp
// and structured control flow in llvm_ir_to_aisa_control.cpp.)
#include "llvm_ir_to_aisa_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace ir_detail {

bool Backend::fail(const std::string& msg) {
    if (!any_error_) {
        any_error_ = true;
        if (error_) *error_ = msg;
    }
    return false;
}

int Backend::try_alloc_regs(int n) {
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
    return -1;
}

int Backend::try_borrow_dying(const std::string& name, const Val& v) {
    if (v.kind != Val::Reg || v.reg < 1 || v.reg >= value_limit_ ||
        v.nregs != 1)
        return -1;
    if (pinned_.count(name)) return -1;
    auto uit = uses_left_.find(name);
    if (uit == uses_left_.end() || uit->second != 1) return -1;
    if (reg_refs_[v.reg] != 1) return -1;
    used_regs_[v.reg] = true;
    reg_refs_[v.reg]++;
    return v.reg;
}

int Backend::try_borrow_dying_pair(const std::string& name, const Val& v) {
    if (v.kind != Val::Reg || v.reg < 2 || (v.reg & 1) != 0 ||
        v.nregs != 2 || v.reg + 1 >= value_limit_)
        return -1;
    if (pinned_.count(name)) return -1;
    auto uit = uses_left_.find(name);
    if (uit == uses_left_.end() || uit->second != 1) return -1;
    if (reg_refs_[v.reg] != 1 || reg_refs_[v.reg + 1] != 1) return -1;
    for (int i = 0; i < 2; ++i) {
        used_regs_[v.reg + i] = true;
        reg_refs_[v.reg + i]++;
    }
    return v.reg;
}

int Backend::alloc_regs(int n) {
    const int r = try_alloc_regs(n);
    if (r >= 0) return r;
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
    int pred_live = 0;
    for (int p = 0; p < kValuePredEnd; ++p)
        if (used_preds_[p]) ++pred_live;
    // Prefer the predicate file under GPR pressure, but cap how many live
    // boolean values we keep there: long straight-line expressions (glsl
    // atan/atan2) accumulate many comparisons before their selects, and
    // converting some to GPRs avoids exhausting the 8-predicate file.
    if (free_gprs <= 12 && (pred_live < 5 || free_gprs == 0)) {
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
    // A pinned value used inside a loop body (or a loop-header phi) must stay
    // allocated while execution is inside any loop that can re-enter that
    // use, even after its last textual use has been lowered.
    auto li = pinned_loops_.find(name);
    if (li != pinned_loops_.end()) {
        auto cit = block_ix_.find(current_block_);
        if (cit == block_ix_.end()) return false;
        for (const std::string& header : li->second) {
            auto lp = loops_.find(header);
            if (lp != loops_.end() && lp->second.body.count(current_block_))
                return false;
        }
        // A non-phi cross-loop value becomes dead once execution leaves all
        // loops that re-enter its uses.
        if (!phi_last_pred_.count(name)) return true;
    }
    auto pit = phi_last_pred_.find(name);
    if (pit == phi_last_pred_.end()) return false;
    auto cit = block_ix_.find(current_block_);
    if (cit == block_ix_.end()) return false;
    if (cit->second <= pit->second) return false;
    // A loop-body block or block reachable from it can appear textually after
    // the header phi's last predecessor when opt emits an out-of-order
    // default/handler block (for example LLVM lowerswitch's default leaf).
    // The phi is still live on the path back to the latch, so keep it pinned
    // until execution reaches a block outside the natural loop.
    auto pb = phi_block_.find(name);
    if (pb != phi_block_.end()) {
        auto lp = loops_.find(pb->second);
        if (lp != loops_.end() && lp->second.body.count(current_block_))
            return false;
    }
    return true;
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
    block_uses_.clear();
    phi_operand_uses_.clear();
    phi_operand_users_.clear();
    nonphi_uses_.clear();
    gep_uses_.clear();
    gep_index_only_.clear();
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
        if (ln.text.rfind("phi ", 0) == 0 && loops_.count(ln.block)) {
            pinned_.insert(ln.lhs);
            pinned_loops_[ln.lhs].insert(ln.block);
        }
    }
    // A value defined earlier in the emitted order can be released at its
    // last textual use even when crossing blocks.  Pin only values whose use
    // appears before their definition textually (loop backedge/out-of-order
    // blocks) or whose definition is outside a loop that consumes it (live
    // across loop iterations).
    for (const Line& ln : lines) {
        const bool is_phi = ln.text.rfind("phi ", 0) == 0;
        for (const std::string& op : ssa_operands(ln.text)) {
            if (is_phi) {
                phi_operand_uses_.insert(op);
                phi_operand_users_[op].insert(ln.lhs);
            } else {
                block_uses_[ln.block][op]++;
                nonphi_uses_[op]++;
                if (ln.text.rfind("getelementptr ", 0) == 0)
                    gep_uses_[op]++;
            }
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
                        pinned_.insert(op);
                        pinned_loops_[op].insert(lp.first);
                    }
                }
            }
            if (keep) pinned_.insert(op);
        }
    }
    for (const auto& kv : def_block) {
        if (!uses_left_.count(kv.first)) uses_left_[kv.first] = 0;
    }
    for (const auto& kv : gep_uses_) {
        auto uit = uses_left_.find(kv.first);
        if (uit != uses_left_.end() && kv.second > 0 &&
            uit->second == kv.second)
            gep_index_only_.insert(kv.first);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Integer-ALU binary16 <-> binary32 conversion intrinsics.
//
// The RTL FPU has no F2F.F16/F2F.F32 unit, so @aurora.f16_to_f32,
// @aurora.f32_to_f16 and @aurora.f32_to_f16_rtz are lowered here to the
// existing AISA integer ALU words.  All live temporaries stay in the backend
// scratch file R24..R29 (`s0..s5`); R30 (`kImplScratch0`) may hold an
// immediate operand, and R31 (`kImplScratch1`) is only touched inside
// materialize_int(), never held live.  `rd` is a value-pool GPR (R1..R23) and
// is also usable as temporary storage before the final result write.  At most
// two predicates are leased here (one for the f32 path), independent of the
// caller's live SSA predicates.
// ---------------------------------------------------------------------------

namespace {

// Select-like update helper shared by the two lowering routines: write `src`
// to `dst` only on lanes where `pred` is true, leaving other lanes intact
// (the caller first initialises `dst` with the false-path value).
inline void emit_pred_mov(aisa::Builder& b, int pred, int dst, int src) {
    aisa::Instr i = aisa::make_mov(dst, src);
    i.pe = true;
    i.pred = static_cast<uint8_t>(pred);
    b.emit(i);
}

inline void emit_pred_iadd_imm(aisa::Builder& b, int pred, int dst, int src,
                               int32_t imm) {
    aisa::Instr i = aisa::make_alu_imm(aisa::alu::IADD, dst, src, imm,
                                       aisa::TYP_U32);
    i.pe = true;
    i.pred = static_cast<uint8_t>(pred);
    b.emit(i);
}

}  // namespace

bool Backend::lower_f16_to_f32_alu(int rd, const Val& arg,
                                   int subword_shift) {
    int in = -1;
    if (arg.kind == Val::Reg) {
        if (arg.reg < 1 || arg.reg >= 32 || arg.nregs != 1)
            return fail("LLVM backend: @aurora.f16_to_f32 operand is not a "
                        "scalar register");
        in = arg.reg;
    } else if (arg.kind == Val::ImmInt) {
        materialize_int(kImplScratch0, arg.imm);
        in = kImplScratch0;
    } else {
        return fail("LLVM backend: @aurora.f16_to_f32 operand has no integer "
                    "value");
    }

    const int s0 = kScratchA;  // R24
    const int s1 = kScratchB;  // R25
    const int s2 = kScratchC;  // R26
    const int s3 = kScratchD;  // R27
    const int s4 = kScratchE;  // R28
    (void)kScratchF;           // R29 stays untouched in this routine

    PredGuard p_zero(this);    // exp == 0, kept for exp/mant/signed-zero
    PredGuard p_tmp(this);     // exp == 31, then mant == 0
    if (p_zero.p < 0 || p_tmp.p < 0) return false;

    auto alu = [&](uint8_t op, int d, int a, int b) {
        b_.emit(aisa::make_alu(op, d, a, b, aisa::TYP_U32));
    };
    auto alu_imm = [&](uint8_t op, int d, int a, int32_t imm) {
        b_.emit(aisa::make_alu_imm(op, d, a, imm, aisa::TYP_U32));
    };
    auto setp_imm = [&](int p, uint8_t op, int a, int32_t imm,
                        bool is_unsigned) {
        b_.emit(aisa::make_alu_imm(op, p, a, imm,
                                   static_cast<uint8_t>(is_unsigned ? 1 : 0)));
    };
    auto mov = [&](int d, int a) { b_.emit(aisa::make_mov(d, a)); };
    auto movi = [&](int d, int32_t imm) { b_.emit(aisa::make_mov_imm(d, imm)); };
    auto mov_if = [&](int p, int d, int a) { emit_pred_mov(b_, p, d, a); };

    // Extract the selected 16-bit subword into rd; all later uses read rd, so
    // in-place rd == in borrowing is safe for both low and high halves.
    if (subword_shift == 16) {
        alu_imm(aisa::alu::SHR, rd, in, 16);
        alu_imm(aisa::alu::AND, rd, rd, 0xFFFF);
    } else {
        alu_imm(aisa::alu::AND, rd, in, 0xFFFF);
    }
    alu_imm(aisa::alu::AND, s0, rd, 1023);          // mant = h & 1023
    b_.emit(aisa::make_alu(aisa::alu::CLZ, s1, s0, 0, aisa::TYP_U32));
    movi(s3, 134);
    alu(aisa::alu::ISUB, s2, s3, s1);               // sub_exp = 134 - lz
    alu_imm(aisa::alu::ISUB, s1, s1, 8);            // sub_shift = lz - 8
    alu(aisa::alu::SHL, s1, s0, s1);                // sub_shifted
    materialize_int(s3, 8380416);                   // clobbers R31 only
    alu(aisa::alu::AND, s1, s1, s3);                // sub_mant
    alu_imm(aisa::alu::SHL, s0, s0, 13);            // norm_mant
    alu_imm(aisa::alu::SHR, s3, rd, 10);            // exp_shift
    alu_imm(aisa::alu::AND, s3, s3, 31);            // exp
    setp_imm(p_zero.p, aisa::alu::SETP_EQ, s3, 0, false);
    setp_imm(p_tmp.p, aisa::alu::SETP_EQ, s3, 31, false);
    alu_imm(aisa::alu::IADD, s3, s3, 112);          // norm_exp
    mov_if(p_zero.p, s3, s2);                       // exp_field0
    movi(s4, 255);
    mov_if(p_tmp.p, s3, s4);                        // exp_field
    mov_if(p_zero.p, s0, s1);                       // mant_field
    alu_imm(aisa::alu::SHL, s3, s3, 23);            // exp_bits
    alu(aisa::alu::OR, s3, s3, s0);                 // body
    mov(s1, s3);                                    // tmp = body
    alu_imm(aisa::alu::AND, s4, rd, 1023);          // recompute mant
    setp_imm(p_tmp.p, aisa::alu::SETP_EQ, s4, 0, false);  // mant_zero
    movi(s2, 0);
    mov_if(p_tmp.p, s1, s2);                        // tmp = 0 if mant_zero
    mov_if(p_zero.p, s3, s1);                       // signed zero -> 0 body
    alu_imm(aisa::alu::AND, rd, rd, 32768);
    alu_imm(aisa::alu::SHL, rd, rd, 16);            // sign
    alu(aisa::alu::OR, rd, rd, s3);                 // sign | mag
    return true;
}

bool Backend::lower_f32_to_f16_alu(int rd, const Val& arg,
                                   bool round_to_zero) {
    int in = -1;
    if (arg.kind == Val::Reg) {
        if (arg.reg < 1 || arg.reg >= 32 || arg.nregs != 1)
            return fail("LLVM backend: @aurora.f32_to_f16 operand is not a "
                        "scalar register");
        in = arg.reg;
    } else if (arg.kind == Val::ImmFloat) {
        materialize_float(kImplScratch0, arg.fimm);
        in = kImplScratch0;
    } else if (arg.kind == Val::ImmInt) {
        materialize_int(kImplScratch0, arg.imm);
        in = kImplScratch0;
    } else {
        return fail("LLVM backend: @aurora.f32_to_f16 operand has no float "
                    "value");
    }

    const int s0 = kScratchA;  // R24: sign16
    const int s1 = kScratchB;  // R25: exp/e/sh/scratch
    const int s2 = kScratchC;  // R26: mant/mant_s/rem/inf_bits
    const int s3 = kScratchD;  // R27: half_norm/finite/overflow/special
    const int s4 = kScratchE;  // R28: scratch/constants
    const int s5 = kScratchF;  // R29: half_sub/etc.
    // When the argument lives in a value register (and may be coalesced with
    // rd), R30 is free for the subnormal halfway value; with an immediate
    // argument R30 holds the input and rd is still a safe temporary.
    const int half_tmp = (arg.kind == Val::Reg) ? kImplScratch0 : rd;

    PredGuard pt(this);        // one reusable predicate; at most 1 live
    if (pt.p < 0) return false;

    auto alu = [&](uint8_t op, int d, int a, int b) {
        b_.emit(aisa::make_alu(op, d, a, b, aisa::TYP_U32));
    };
    auto alu_imm = [&](uint8_t op, int d, int a, int32_t imm) {
        b_.emit(aisa::make_alu_imm(op, d, a, imm, aisa::TYP_U32));
    };
    auto setp_imm = [&](uint8_t op, int a, int32_t imm, bool is_unsigned) {
        b_.emit(aisa::make_alu_imm(op, pt.p, a, imm,
                                   static_cast<uint8_t>(is_unsigned ? 1 : 0)));
    };
    auto setp_reg = [&](uint8_t op, int a, int b, bool is_unsigned) {
        b_.emit(aisa::make_alu(op, pt.p, a, b,
                               static_cast<uint8_t>(is_unsigned ? 1 : 0)));
    };
    auto mov = [&](int d, int a) { b_.emit(aisa::make_mov(d, a)); };
    auto movi = [&](int d, int32_t imm) { b_.emit(aisa::make_mov_imm(d, imm)); };
    auto mov_if = [&](int d, int a) { emit_pred_mov(b_, pt.p, d, a); };
    auto iadd_if = [&](int d, int a, int32_t imm) {
        emit_pred_iadd_imm(b_, pt.p, d, a, imm);
    };

    // sign16 = (fbits >> 16) & 0x8000.
    alu_imm(aisa::alu::SHR, s0, in, 16);
    alu_imm(aisa::alu::AND, s0, s0, 32768);
    // mant = fbits & 0x7FFFFF (mask materialised in s2; R31 clobbered).
    materialize_int(s2, 8388607);
    alu(aisa::alu::AND, s2, in, s2);
    // e = ((fbits >> 23) & 0xFF) - 112.
    alu_imm(aisa::alu::SHR, s1, in, 23);
    alu_imm(aisa::alu::AND, s1, s1, 255);
    alu_imm(aisa::alu::ISUB, s1, s1, 112);

    // Normal path: half_norm0 = (e << 10) | (mant >> 13).
    alu_imm(aisa::alu::SHL, s3, s1, 10);
    alu_imm(aisa::alu::SHR, s4, s2, 13);
    alu(aisa::alu::OR, s3, s3, s4);
    if (!round_to_zero) {
        // RNE: inc = (norm_rem > 4096) || (norm_rem == 4096 && lsb).
        alu_imm(aisa::alu::AND, s4, s2, 8191);      // norm_rem
        movi(s5, 0);
        setp_imm(aisa::alu::SETP_GT, s4, 4096, true);
        iadd_if(s5, s5, 1);
        setp_imm(aisa::alu::SETP_EQ, s4, 4096, false);
        alu_imm(aisa::alu::AND, s4, s3, 1);         // lsb
        mov_if(s5, s4);
        alu(aisa::alu::IADD, s3, s3, s5);           // half_norm
    }

    // Subnormal/underflow path.
    movi(s4, 14);
    alu(aisa::alu::ISUB, s1, s4, s1);               // sh_raw = 14 - e
    setp_imm(aisa::alu::SETP_LT, s1, 4, false);
    movi(s4, 4);
    mov_if(s1, s4);                                 // sh_lo
    setp_imm(aisa::alu::SETP_GT, s1, 24, false);
    movi(s4, 24);
    mov_if(s1, s4);                                 // sh
    materialize_int(s4, 8388608);                   // clobbers R31 only
    alu(aisa::alu::OR, s2, s2, s4);                 // mant_s = mant | 1<<23
    alu(aisa::alu::SHR, s5, s2, s1);                // half_sub
    if (!round_to_zero) {
        movi(s4, 1);
        alu(aisa::alu::SHL, s4, s4, s1);            // mask_shift = 1 << sh
        alu_imm(aisa::alu::SHR, half_tmp, s4, 1);   // halfway
        alu_imm(aisa::alu::ISUB, s4, s4, 1);        // mask
        alu(aisa::alu::AND, s2, s2, s4);            // rem
        movi(s4, 0);
        setp_reg(aisa::alu::SETP_GT, s2, half_tmp, true);
        iadd_if(s4, s4, 1);                         // inc if rem > halfway
        setp_reg(aisa::alu::SETP_EQ, s2, half_tmp, false);
        alu_imm(aisa::alu::AND, s2, s5, 1);         // lsb
        mov_if(s4, s2);                             // inc = lsb on equal
        alu(aisa::alu::IADD, s5, s5, s4);           // half_sub_r
    }

    // Recompute e from `in` (kept intact; never overwritten) so no long-lived
    // predicates are needed: sub_bits / finite_bits / overflow.
    alu_imm(aisa::alu::SHR, s1, in, 23);
    alu_imm(aisa::alu::AND, s1, s1, 255);
    alu_imm(aisa::alu::ISUB, s1, s1, 112);          // e
    movi(s2, 0);
    setp_imm(aisa::alu::SETP_LT, s1, -10, false);
    mov_if(s5, s2);                                 // sub_bits
    setp_imm(aisa::alu::SETP_LE, s1, 0, false);
    mov_if(s3, s5);                                 // finite_bits
    alu(aisa::alu::OR, s3, s0, s3);                 // finite = sign | bits
    movi(s2, 31744);
    alu(aisa::alu::OR, s2, s0, s2);                 // inf_bits
    int overflow_bits = s2;
    if (round_to_zero) {
        movi(s4, 31743);
        alu(aisa::alu::OR, s4, s0, s4);             // sign | max finite
        overflow_bits = s4;
    }
    setp_imm(aisa::alu::SETP_GE, s1, 31, false);
    mov_if(s3, overflow_bits);                      // overflow

    // special NaN/Inf path: recompute mant_nz and exp_ff from `in`.
    materialize_int(s4, 8388607);
    alu(aisa::alu::AND, s1, in, s4);                // mant
    setp_imm(aisa::alu::SETP_NE, s1, 0, false);
    movi(s1, 512);
    movi(s4, 0);
    mov_if(s4, s1);                                 // nan_bit
    alu(aisa::alu::OR, s2, s2, s4);                 // spec_body
    alu_imm(aisa::alu::SHR, s1, in, 23);
    alu_imm(aisa::alu::AND, s1, s1, 255);           // exp2
    setp_imm(aisa::alu::SETP_EQ, s1, 255, false);
    mov_if(s3, s2);                                 // special
    alu_imm(aisa::alu::AND, rd, s3, 0xFFFF);        // low 16 bits in rd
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
    std::vector<std::string> arg_names;
    for (const std::string& at : arg_text) {
        if (trim(at).empty()) continue;
        std::string ty, v;
        if (!parse_typed(at, &ty, &v))
            return fail("LLVM backend: malformed call argument");
        Val val;
        if (!resolve(v, ty, &val)) return false;
        args.push_back(val);
        arg_names.push_back(v);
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
    // Optional implicit-LOD Bias argument appended to TEX.GRAD intrinsic
    // calls.  A literal +0 bias leaves instruction imm18 zero (the legacy
    // encoding); a dynamic bias register is carried in imm18 bits [5]=present
    // and [4:0]=GPR index, consumed by RefBackend/RTL as an additive Q16 LOD
    // offset.  The temp register (when materialized) is freed by the caller
    // after the TEX instruction is emitted.
    auto attach_bias = [&](size_t bi, aisa::Instr* tex, int* tmp) -> bool {
        *tmp = -1;
        if (bi >= args.size())
            return fail("LLVM backend: missing texture bias argument");
        if (args[bi].kind == Val::ImmFloat && args[bi].fimm == 0.0)
            return true;
        int r = -1;
        if (args[bi].kind == Val::Reg || args[bi].kind == Val::Ptr) {
            r = args[bi].reg;
        } else {
            r = alloc_regs(1);
            if (r < 0)
                return fail("LLVM backend: no register for texture bias");
            int mr = -1;
            if (!reg_of(args[bi], r, &mr)) {
                free_regs(r, 1);
                return false;
            }
            r = mr;
            if (r != *tmp) {
                // reg_of may have used the just-allocated register directly;
                // it is owned by this call in either case.
            }
            *tmp = r;
        }
        if (r < 0 || r >= 32) {
            if (*tmp >= 0) free_regs(*tmp, 1);
            return fail("LLVM backend: texture bias register out of range");
        }
        tex->imm18 = 0x20u | static_cast<uint32_t>(r);
        return true;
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
    if (name == "@aurora.subgroup_shfl64") {
        if (args.size() != 3)
            return fail("LLVM backend: subgroup_shfl64 expects 3 arguments");
        int64_t mode = 0;
        if (!int_arg(2, &mode)) return false;
        if (mode < 0 || mode > 3)
            return fail("LLVM backend: subgroup_shfl64 mode out of range");
        uint8_t sop = aisa::misc::SHFL_IDX;
        if (mode == 1) sop = aisa::misc::SHFL_XOR;
        else if (mode == 2) sop = aisa::misc::SHFL_UP;
        else if (mode == 3) sop = aisa::misc::SHFL_DOWN;
        int ra = -1, rb = -1;
        if (!reg_pair_of(args[0], kScratchA, &ra) ||
            !bits_arg(1, kScratchC, &rb))
            return false;
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        b_.emit(aisa::make_shfl(sop, rd, ra, rb));
        b_.emit(aisa::make_shfl(sop, rd + 1, ra + 1, rb));
        vals_[lhs] = Val{Val::Reg, "i64", rd, 2, 0, 0, 0};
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
    if (name == "@aurora.f16_to_f32" ||
        name == "@aurora.f16_to_f32_lo" ||
        name == "@aurora.f16_to_f32_hi") {
        if (args.size() != 1)
            return fail("LLVM backend: " + name + " expects 1 argument");
        int rd = try_alloc_regs(1);
        if (rd < 0 && !arg_names.empty())
            rd = try_borrow_dying(arg_names[0], args[0]);
        if (rd < 0) rd = alloc_regs(1);
        if (rd < 0) return false;
        const int shift = name == "@aurora.f16_to_f32_hi" ? 16 : 0;
        if (!lower_f16_to_f32_alu(rd, args[0], shift)) return false;
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.f32_to_f16" || name == "@aurora.f32_to_f16_rtz") {
        if (args.size() != 1)
            return fail("LLVM backend: " + name + " expects 1 argument");
        const bool rtz = name == "@aurora.f32_to_f16_rtz";
        int rd = try_alloc_regs(1);
        if (rd < 0 && !arg_names.empty())
            rd = try_borrow_dying(arg_names[0], args[0]);
        if (rd < 0) rd = alloc_regs(1);
        if (rd < 0) return false;
        if (!lower_f32_to_f16_alu(rd, args[0], rtz)) return false;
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
        name == "@aurora.storage_image_format_array" ||
        name == "@aurora.storage_image_meta" ||
        name == "@aurora.storage_image_meta_array" ||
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
        // Bounded 3D storage images append a trailing z coordinate to the
        // non-array load/store intrinsics.  The base arity identifies whether
        // the optional trailing coordinate is present; 1D/2D/array calls keep
        // their exact existing argument counts and AISA expansion.
        bool is_3d = false;
        size_t zarg = 0;
        if (!is_array) {
            size_t base_arity = 0;
            if (name == "@aurora.storage_image_load" ||
                name == "@aurora.storage_image_load_u32" ||
                name == "@aurora.storage_image_load_pair" ||
                name == "@aurora.storage_image_load_rgba16f" ||
                is_quad_load_w)
                base_arity = 3;
            else if (name == "@aurora.storage_image_store" ||
                     name == "@aurora.storage_image_store_u32" ||
                     name == "@aurora.storage_image_load_b8" ||
                     name == "@aurora.storage_image_store_b8" ||
                     name == "@aurora.storage_image_load_b16" ||
                     name == "@aurora.storage_image_store_b16")
                base_arity = 4;
            else if (name == "@aurora.storage_image_store_pair" ||
                     name == "@aurora.storage_image_store_rgba16f" ||
                     is_quad_store)
                base_arity = 5;
            if (base_arity != 0 && args.size() == base_arity + 1) {
                is_3d = true;
                zarg = base_arity;
            }
        }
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
            if (dim < 0 || dim > (is_array ? 1 : 2))
                return fail("LLVM backend: storage-image dimension index must "
                            "be 0 (width), 1 (height) or 2 (depth)");
            if (!is_array) {
                int rd = alloc_regs(1);
                if (rd < 0) return false;
                const uint32_t dim_off =
                    dim == 2 ? abi::STORAGE_IMAGE_DEPTH
                             : abi::STORAGE_IMAGE_WIDTH + 4u * dim;
                b_.emit(aisa::make_ldc(
                    rd, static_cast<int32_t>(desc + dim_off), aisa::TYP_U32));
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
        const int rz = is_3d ? alloc_regs(1) : -1;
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
            if (rz >= 0) free_regs(rz, 1);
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
            (is_3d && rz < 0) ||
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
            if (is_3d)
                b_.emit(aisa::make_ldc(
                    rz,
                    static_cast<int32_t>(desc + abi::STORAGE_IMAGE_DEPTH),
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
        int xr = -1, yr = -1, zr = -1;
        if (!reg_arg(xarg, kScratchA, &xr) ||
            !reg_arg(yarg, kScratchB, &yr) ||
            (is_3d && !reg_arg(zarg, kScratchC, &zr))) {
            free_fields();
            return false;
        }
        int xo = alloc_regs(1), yo = alloc_regs(1);
        int xc = alloc_regs(1), yc = alloc_regs(1);
        int zo = -1, zc = -1;
        if (is_3d) {
            zo = alloc_regs(1);
            zc = alloc_regs(1);
        }
        auto free_coords = [&]() {
            if (is_3d) {
                if (zc >= 0) free_regs(zc, 1);
                if (zo >= 0) free_regs(zo, 1);
            }
            if (yc >= 0) free_regs(yc, 1);
            if (xc >= 0) free_regs(xc, 1);
            if (yo >= 0) free_regs(yo, 1);
            if (xo >= 0) free_regs(xo, 1);
        };
        if (xo < 0 || yo < 0 || xc < 0 || yc < 0 ||
            (is_3d && (zo < 0 || zc < 0))) {
            free_coords();
            free_fields();
            return false;
        }
        b_.emit(aisa::make_mov(xo, xr));
        b_.emit(aisa::make_mov(yo, yr));
        b_.emit(aisa::make_mov(xc, xo));
        b_.emit(aisa::make_mov(yc, yo));
        if (is_3d) {
            b_.emit(aisa::make_mov(zo, zr));
            b_.emit(aisa::make_mov(zc, zo));
        }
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
        if (is_3d) clamp_axis(zc, rz);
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
        if (is_3d) {
            b_.emit(aisa::make_alu(aisa::alu::ISUB, kScratchD, zo, zc));
            b_.emit(aisa::make_alu(aisa::alu::OR, kScratchF, kScratchF,
                                   kScratchD));
        }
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
        if (is_3d) {
            b_.emit(aisa::make_alu(aisa::alu::SETP_EQ,
                                   static_cast<uint8_t>(in_range.p), rz, 0,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_p2r(kScratchD,
                                   static_cast<uint8_t>(in_range.p)));
            b_.emit(aisa::make_alu(aisa::alu::OR, kScratchF, kScratchF,
                                   kScratchD));
        }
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
        // byte offset = yc * rowPitch + [zc * (rowPitch * height)] +
        // xc * texelBytes (1, 2, 4 or 8)
        b_.emit(aisa::make_alu(aisa::alu::IMUL, kScratchF, yc, rp));
        if (is_3d) {
            b_.emit(aisa::make_alu(aisa::alu::IMUL, kScratchD, rp, rh,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::IMUL, kScratchD, zc, kScratchD,
                                   aisa::TYP_U32));
            b_.emit(aisa::make_alu(aisa::alu::IADD, kScratchF, kScratchF,
                                   kScratchD, aisa::TYP_U32));
        }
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
        int bias_tmp = -1;
        if (!attach_bias(arr ? 10 : 9, &tex, &bias_tmp)) {
            free_regs(ref_reg, 1);
            free_regs(desc_reg, 1);
            return false;
        }
        b_.emit(tex);
        if (bias_tmp >= 0) free_regs(bias_tmp, 1);
        free_regs(ref_reg, 1);
        free_regs(desc_reg, 1);
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd));
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_grad_cube" ||
        name == "@aurora.texture_sample_grad_cube_array" ||
        name == "@aurora.texture_sample_grad_i32_cube" ||
        name == "@aurora.texture_sample_grad_i32_cube_array") {
        const bool arr = name == "@aurora.texture_sample_grad_cube_array" ||
                         name == "@aurora.texture_sample_grad_i32_cube_array";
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
        aisa::Instr tex = aisa::make_tex(aisa::tex::TEX_GRAD, kArrRd,
                                         kArrBlock, desc_reg, aisa::TYP_F32);
        int bias_tmp = -1;
        if (!attach_bias(arr ? 10 : 9, &tex, &bias_tmp)) {
            free_regs(desc_reg, 1);
            return false;
        }
        b_.emit(tex);
        if (bias_tmp >= 0) free_regs(bias_tmp, 1);
        free_regs(desc_reg, 1);
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) return false;
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_fetch_lod" ||
        name == "@aurora.texture_fetch_lod_array" ||
        name == "@aurora.texture_fetch_lod_3d" ||
        name == "@aurora.texture_fetch_lod_i32" ||
        name == "@aurora.texture_fetch_lod_i32_array" ||
        name == "@aurora.texture_fetch_lod_i32_3d") {
        // Explicit integer-Lod texel fetch (OpImageFetch Lod): ra+0/1=x/y,
        // ra+7=layer/z, rb=ra+2=descriptor offset, and imm18 bit 5 + GPR index
        // names the per-lane signed i32 Lod operand.  The legacy Lod-0 TLD
        // encoding (imm18 == 0) is unchanged.
        const bool arr = name == "@aurora.texture_fetch_lod_array" ||
                         name == "@aurora.texture_fetch_lod_i32_array";
        const bool vol = name == "@aurora.texture_fetch_lod_3d" ||
                         name == "@aurora.texture_fetch_lod_i32_3d";
        int64_t comp = 0;
        if (!int_arg(arr || vol ? 5 : 4, &comp)) return false;
        if (comp < 0 || comp > 3)
            return fail("LLVM backend: TLD component out of range");
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2))
            return false;
        if (arr || vol)
            if (!put_arg(kArrBlock + 7, 3)) return false;
        if (!put_arg(kArrBlock + 3, arr || vol ? 4 : 3)) return false;
        if (!put_desc(kArrBlock + 2, 0)) return false;
        aisa::Instr tex = aisa::make_tld(kArrRd, kArrBlock, kArrBlock + 2);
        tex.imm18 = 0x20u | static_cast<uint32_t>(kArrBlock + 3);
        b_.emit(tex);
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) {
            free_regs(out, 1);
            return false;
        }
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
    if (name == "@aurora.texture_fetch_cube_texel" ||
        name == "@aurora.texture_fetch_cube_texel_lod" ||
        name == "@aurora.texture_fetch_cube_texel_i32" ||
        name == "@aurora.texture_fetch_cube_texel_lod_i32") {
        // Bounded cube/cube-array integer texel fetch (OpImageFetch): the
        // additive TLD selector 4 in ra+2 distinguishes it from the cube
        // gather tap selector 0..3.  ra+0/1 carry signed i32 (u,v), ra+6 the
        // signed i32 flattened face/layer index (0..5 single cube, 0..6*N-1
        // cube array), ra+3 the descriptor offset (rb = ra+3), and the
        // optional _lod form places the signed i32 Lod in ra+4 while imm18
        // bit 5 + GPR names that same per-lane operand.  No new AISA opcode,
        // descriptor word or MMIO/ABI change.
        const bool with_lod =
            name == "@aurora.texture_fetch_cube_texel_lod" ||
            name == "@aurora.texture_fetch_cube_texel_lod_i32";
        int64_t comp = 0;
        if (!int_arg(with_lod ? 5 : 4, &comp)) return false;
        if (comp < 0 || comp > 3)
            return fail("LLVM backend: cube TEXEL TLD component out of range");
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 6, 3))
            return false;
        materialize_u32(kArrBlock + 2, 4u);
        if (!put_desc(kArrBlock + 3, 0)) return false;
        aisa::Instr tex = aisa::make_tld(kArrRd, kArrBlock, kArrBlock + 3);
        if (with_lod) {
            if (!put_arg(kArrBlock + 4, 4)) return false;
            tex.imm18 = 0x20u | static_cast<uint32_t>(kArrBlock + 4);
        }
        b_.emit(tex);
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) {
            free_regs(out, 1);
            return false;
        }
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_fetch_cube" ||
        name == "@aurora.texture_fetch_cube_array" ||
        name == "@aurora.texture_fetch_i32_cube" ||
        name == "@aurora.texture_fetch_i32_cube_array") {
        // Bounded cube TLD fetch (OpImageGather cube/cube-array): ra+0/1/6
        // carry the F32 direction x/y/z, ra+2 carries the tap selector 0..3,
        // ra+7 carries the signed cube-array index, and ra+3 holds the
        // 48-byte descriptor offset (rb = ra+3).  The TMU maps the direction
        // to the face-local linear-gather footprint and seamlessly maps each
        // requested tap across cube faces.  No new AISA opcode/encoding.
        const bool arr = name == "@aurora.texture_fetch_cube_array" ||
                         name == "@aurora.texture_fetch_i32_cube_array";
        int64_t comp = 0;
        if (!int_arg(arr ? 6 : 5, &comp)) return false;
        if (comp < 0 || comp > 3)
            return fail("LLVM backend: cube TLD component out of range");
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 6, 3) ||
            !put_arg(kArrBlock + 2, arr ? 5 : 4))
            return false;
        if (arr && !put_arg(kArrBlock + 7, 4)) return false;
        if (!put_desc(kArrBlock + 3, 0)) return false;
        b_.emit(aisa::make_tld(kArrRd, kArrBlock, kArrBlock + 3));
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) {
            free_regs(out, 1);
            return false;
        }
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_fetch_ms" ||
        name == "@aurora.texture_fetch_i32_ms") {
        // Multisampled 2D texel fetch: arguments (desc, x, y, sample,
        // component).  ra+0=x, ra+1=y, ra+7=sample (the existing signed
        // integer layer operand slot, unused by non-arrayed descriptors) and
        // rb=ra+2 holds the TEX descriptor offset.  The descriptor MIP_COUNT
        // high 16 bits carry the sample count (4/8).
        int64_t comp = 0;
        if (!int_arg(4, &comp)) return false;
        if (comp < 0 || comp > 3)
            return fail("LLVM backend: MS TEX component out of range");
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2) ||
            !put_arg(kArrBlock + 7, 3))
            return false;
        if (!put_desc(kArrBlock + 2, 0)) return false;
        b_.emit(aisa::make_tld(kArrRd, kArrBlock, kArrBlock + 2));
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) return false;
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_grad_array" ||
        name == "@aurora.texture_sample_grad_i32_array" ||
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
        aisa::Instr tex = aisa::make_tex(aisa::tex::TEX_GRAD, kArrRd,
                                         kArrBlock, desc_reg, aisa::TYP_F32);
        int bias_tmp = -1;
        if (!attach_bias(9, &tex, &bias_tmp)) {
            if (dref) free_regs(desc_reg, 1);
            return false;
        }
        b_.emit(tex);
        if (bias_tmp >= 0) free_regs(bias_tmp, 1);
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
        name == "@aurora.texture_sample_grad_i32_3d" ||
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
        int bias_tmp = -1;
        if (!attach_bias(11, &tex, &bias_tmp)) {
            if (dref) free_regs(desc_reg, 1);
            free_regs(wreg, 2);
            return false;
        }
        b_.emit(tex);
        if (bias_tmp >= 0) free_regs(bias_tmp, 1);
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
    if (name == "@aurora.texture_sample_dref_lod" ||
        name == "@aurora.texture_sample_dref_lod_array" ||
        name == "@aurora.texture_sample_dref_lod_3d") {
        // Bounded compare TXL: ra+0/1=(u,v), ra+2=explicit Lod, ra+3=compare
        // reference, ra+7=array layer or volume W; rb names a separately
        // allocated descriptor-offset register (ra+3 is the reference, not
        // the descriptor offset).  No new ISA opcode or descriptor field.
        const bool arr = name == "@aurora.texture_sample_dref_lod_array";
        const bool vol = name == "@aurora.texture_sample_dref_lod_3d";
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2))
            return false;
        if (arr || vol) {
            if (!put_arg(kArrBlock + 7, 3)) return false;
            if (!put_arg(kArrBlock + 2, 4) ||
                !put_arg(kArrBlock + 3, 5))
                return false;
        } else {
            if (!put_arg(kArrBlock + 2, 3) ||
                !put_arg(kArrBlock + 3, 4))
                return false;
        }
        const int desc_reg = alloc_regs(1);
        if (desc_reg < 0) return false;
        if (!put_desc(desc_reg, 0)) {
            free_regs(desc_reg, 1);
            return false;
        }
        b_.emit(aisa::make_tex(aisa::tex::TXL, kArrRd, kArrBlock,
                               desc_reg, aisa::TYP_F32));
        free_regs(desc_reg, 1);
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd));
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_lod" ||
        name == "@aurora.texture_sample_lod_array" ||
        name == "@aurora.texture_sample_lod_3d" ||
        name == "@aurora.texture_sample_lod_cube" ||
        name == "@aurora.texture_sample_lod_cube_array" ||
        name == "@aurora.texture_sample_lod_i32" ||
        name == "@aurora.texture_sample_lod_i32_array" ||
        name == "@aurora.texture_sample_lod_i32_3d" ||
        name == "@aurora.texture_sample_lod_i32_cube" ||
        name == "@aurora.texture_sample_lod_i32_cube_array") {
        // G6.6r explicit-LOD (TXL) sampling: ra+0/1=(u,v) or (x,y), ra+2=LOD,
        // ra+6=cube direction z, ra+7=array layer or volume W.  The descriptor
        // offset uses the free ra+3 slot.
        const bool arr = name == "@aurora.texture_sample_lod_array" ||
                         name == "@aurora.texture_sample_lod_i32_array";
        const bool vol = name == "@aurora.texture_sample_lod_3d" ||
                         name == "@aurora.texture_sample_lod_i32_3d";
        const bool cube = name == "@aurora.texture_sample_lod_cube" ||
                          name == "@aurora.texture_sample_lod_cube_array" ||
                          name == "@aurora.texture_sample_lod_i32_cube" ||
                          name == "@aurora.texture_sample_lod_i32_cube_array";
        const bool cube_arr =
            name == "@aurora.texture_sample_lod_cube_array" ||
            name == "@aurora.texture_sample_lod_i32_cube_array";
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
    if (name == "@aurora.texture_sample_count") {
        int64_t desc = 0;
        if (!int_arg(0, &desc)) return false;
        if (desc < 0 ||
            desc + static_cast<int64_t>(abi::TEXTURE_DESCRIPTOR_BYTES) >
                0x10000)
            return fail("LLVM backend: texture sample-count descriptor offset "
                        "out of range");
        const int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(
            rd,
            static_cast<int32_t>(desc + abi::TEXTURE_MIP_COUNT),
            aisa::TYP_U32));
        materialize_int(kScratchC, 16);
        b_.emit(aisa::make_alu(aisa::alu::SHR, rd, rd, kScratchC,
                               aisa::TYP_U32));
        vals_[lhs] = Val{Val::Reg, ret_ty, rd, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_width" ||
        name == "@aurora.texture_height" ||
        name == "@aurora.texture_mip_count" ||
        name == "@aurora.texture_layers" ||
        name == "@aurora.texture_depth" ||
        name == "@aurora.texture_flags" ||
        name == "@aurora.texture_format" ||
        name == "@aurora.texture_address_u" ||
        name == "@aurora.texture_address_v") {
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
                : name == "@aurora.texture_height"
                      ? abi::TEXTURE_HEIGHT
                      : name == "@aurora.texture_flags"
                            ? abi::TEXTURE_FLAGS
                            : name == "@aurora.texture_format"
                                  ? abi::TEXTURE_FORMAT
                                  : name == "@aurora.texture_address_u"
                                  ? abi::TEXTURE_ADDRESS_U
                                  : name == "@aurora.texture_address_v"
                                        ? abi::TEXTURE_ADDRESS_V
                                        : abi::TEXTURE_MIP_COUNT;
        const int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_ldc(rd, static_cast<int32_t>(desc + field),
                               aisa::TYP_U32));
        if (name == "@aurora.texture_mip_count") {
            materialize_int(kScratchC, abi::TEXTURE_MIP_COUNT_VALUE_MASK);
            b_.emit(aisa::make_alu(aisa::alu::AND, rd, rd, kScratchC,
                                   aisa::TYP_U32));
            materialize_int(kScratchC, 1);
            b_.emit(aisa::make_alu(aisa::alu::MAX, rd, rd, kScratchC,
                                   aisa::TYP_U32));
        } else if (name == "@aurora.texture_layers" ||
                   name == "@aurora.texture_depth") {
            // High 16 bits of TEXTURE_MIP_COUNT carry layer count (2D/cube
            // arrays) or base depth (3D volumes).
            materialize_int(kScratchC, 16);
            b_.emit(aisa::make_alu(aisa::alu::SHR, rd, rd, kScratchC,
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
        // ra/ra+1 hold (u,v) or (x,y) in the reserved R24..R31 scratch
        // window; rd..rd+3 receive RGBA as F32 bits.  Using the reserved
        // window keeps the four-register TEX tuple and operand slots out of
        // the 23-GPR SSA pool, so vector-heavy fragment shaders (for example
        // two-sample verify shaders) do not exhaust the live-register budget.
        if (!put_arg(kArrBlock + 0, 1) || !put_arg(kArrBlock + 1, 2))
            return false;
        if (!put_desc(kArrBlock + 2, 0)) return false;
        b_.emit(sample
                    ? aisa::make_tex(aisa::tex::TEX, kArrRd, kArrBlock,
                                     kArrBlock + 2, aisa::TYP_F32)
                    : aisa::make_tld(kArrRd, kArrBlock, kArrBlock + 2));
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
        if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) {
            free_regs(out, 1);
            return false;
        }
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
        return true;
    }
    if (name == "@aurora.texture_sample_grad" ||
        name == "@aurora.texture_sample_grad_i32" ||
        name == "@aurora.texture_sample_dref_grad") {
        // G6.6f implicit LOD: ra..ra+5 = u, v, ddx_u, ddx_v, ddy_u, ddy_v
        // (F32 bits); a Dref form carries the reference at ra+6.  The RTL TMU
        // computes rho/LOD from the gradients.
        const bool dref = name == "@aurora.texture_sample_dref_grad";
        int64_t comp = 0;
        if (!dref && !int_arg(7, &comp)) return false;
        if (!dref && (comp < 0 || comp > 3))
            return fail("LLVM backend: TEX.GRAD component out of range");
        if (!dref) {
            for (size_t i = 0; i < 6; ++i) {
                if (!put_arg(kArrBlock + static_cast<int>(i),
                             static_cast<size_t>(i + 1)))
                    return false;
            }
            if (!put_desc(kArrBlock + 6, 0)) return false;
            aisa::Instr tex = aisa::make_tex(aisa::tex::TEX_GRAD, kArrRd,
                                             kArrBlock, kArrBlock + 6,
                                             aisa::TYP_F32);
            int bias_tmp = -1;
            if (!attach_bias(8, &tex, &bias_tmp)) return false;
            b_.emit(tex);
            if (bias_tmp >= 0) free_regs(bias_tmp, 1);
            const int out = alloc_regs(1);
            if (out < 0) return false;
            b_.emit(aisa::make_mov(out, kArrRd + static_cast<int>(comp)));
            if (!emit_tex_alias_swap(out, kArrRd, comp, args[0])) {
                free_regs(out, 1);
                return false;
            }
            vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
            return true;
        }
        // The compare form uses the same reserved R24..R31 TEX scratch
        // window as the colour form (ra+6 is the reference and R31 carries
        // the descriptor offset) so graph-heavy offset/derivative lowering
        // does not require an extra seven-register contiguous allocation.
        for (size_t i = 0; i < 7; ++i) {
            if (!put_arg(kArrBlock + static_cast<int>(i),
                         static_cast<size_t>(i + 1)))
                return false;
        }
        if (!put_desc(kArrBlock + 7, 0)) return false;
        aisa::Instr tex = aisa::make_tex(aisa::tex::TEX_GRAD, kArrRd,
                                         kArrBlock, kArrBlock + 7,
                                         aisa::TYP_F32);
        int bias_tmp = -1;
        if (!attach_bias(8, &tex, &bias_tmp)) return false;
        b_.emit(tex);
        if (bias_tmp >= 0) free_regs(bias_tmp, 1);
        const int out = alloc_regs(1);
        if (out < 0) return false;
        b_.emit(aisa::make_mov(out, kArrRd));
        vals_[lhs] = Val{Val::Reg, ret_ty, out, 1, 0, 0, 0};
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
    if (name == "@llvm.copysign.f32") {
        if (args.size() != 2)
            return fail("LLVM backend: llvm.copysign expects 2 arguments");
        int ra = -1, rb = -1;
        if (!reg_arg(0, kScratchA, &ra) || !reg_arg(1, kScratchB, &rb))
            return false;
        int t = alloc_regs(1);
        if (t < 0) return false;
        int m = alloc_regs(1);
        if (m < 0) {
            free_regs(t, 1);
            return false;
        }
        int rd = alloc_regs(1);
        if (rd < 0) {
            free_regs(t, 1);
            free_regs(m, 1);
            return false;
        }
        materialize_int(t, 0x7fffffffu);
        b_.emit(aisa::make_alu(aisa::alu::AND, t, ra, t, aisa::TYP_U32));
        materialize_int(m, 0x80000000u);
        b_.emit(aisa::make_alu(aisa::alu::AND, rd, rb, m, aisa::TYP_U32));
        b_.emit(aisa::make_alu(aisa::alu::OR, rd, rd, t, aisa::TYP_U32));
        free_regs(t, 1);
        free_regs(m, 1);
        vals_[lhs] = Val{Val::Reg, "float", rd, 1, 0, 0, 0};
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
    if (name == "@llvm.smin.i8" || name == "@llvm.smax.i8" ||
        name == "@llvm.umin.i8" || name == "@llvm.umax.i8" ||
        name == "@llvm.smin.i16" || name == "@llvm.smax.i16" ||
        name == "@llvm.umin.i16" || name == "@llvm.umax.i16" ||
        name == "@llvm.smin.i32" || name == "@llvm.smax.i32" ||
        name == "@llvm.umin.i32" || name == "@llvm.umax.i32" ||
        name == "@llvm.smin.i64" || name == "@llvm.smax.i64" ||
        name == "@llvm.umin.i64" || name == "@llvm.umax.i64") {
        if (args.size() != 2)
            return fail("LLVM backend: min/max intrinsic expects 2 operands");
        const bool wide = name.find(".i64") != std::string::npos;
        const bool narrow8 = name.find(".i8") != std::string::npos;
        const bool narrow16 = name.find(".i16") != std::string::npos;
        const bool is_min =
            name.find("min") != std::string::npos;
        const bool is_signed =
            name.find(".s") != std::string::npos;
        if (!wide) {
            int ra = -1, rb = -1;
            if (!reg_of(args[0], kScratchA, &ra) ||
                !reg_of(args[1], kScratchB, &rb))
                return false;
            if (narrow8 || narrow16) {
                const int width = narrow8 ? 8 : 16;
                if (is_signed) {
                    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchC, ra,
                                               32 - width, aisa::TYP_U32));
                    b_.emit(aisa::make_alu_imm(aisa::alu::SAR, kScratchC,
                                               kScratchC, 32 - width,
                                               aisa::TYP_U32));
                    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, kScratchD, rb,
                                               32 - width, aisa::TYP_U32));
                    b_.emit(aisa::make_alu_imm(aisa::alu::SAR, kScratchD,
                                               kScratchD, 32 - width,
                                               aisa::TYP_U32));
                } else {
                    materialize_int(kScratchE, narrow8 ? 0xFF : 0xFFFF);
                    b_.emit(aisa::make_alu(aisa::alu::AND, kScratchC, ra,
                                           kScratchE, aisa::TYP_U32));
                    b_.emit(aisa::make_alu(aisa::alu::AND, kScratchD, rb,
                                           kScratchE, aisa::TYP_U32));
                }
                int rd = alloc_regs(1);
                if (rd < 0) return false;
                b_.emit(aisa::make_alu(is_min ? aisa::alu::MIN
                                              : aisa::alu::MAX,
                                       rd, kScratchC, kScratchD,
                                       is_signed ? 0 : 1));
                materialize_int(kScratchE, narrow8 ? 0xFF : 0xFFFF);
                b_.emit(aisa::make_alu(aisa::alu::AND, rd, rd, kScratchE,
                                       aisa::TYP_U32));
                vals_[lhs] = Val{Val::Reg, narrow8 ? "i8" : "i16", rd, 1, 0,
                                 0, 0};
                return true;
            }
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
        {
            auto bit = block_uses_.find(name);
            if (bit != block_uses_.end())
                current_block_uses_ = bit->second;
            else
                current_block_uses_.clear();
        }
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
    if (!is_phi) {
        release_operands(operands);
        for (const std::string& op : operands) {
            auto it = current_block_uses_.find(op);
            if (it != current_block_uses_.end() && it->second > 0)
                --it->second;
        }
    }
    if (!lhs.empty()) release_if_unused(lhs);
    return true;
}

bool Backend::parse_and_lower(const std::string& ir) {
    deferred_edges_.clear();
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
            // Flush any deferred edge trampolines whose target block was not
            // emitted (for example a block removed by simplification).
            std::vector<std::string> pending_targets;
            for (const auto& kv : deferred_edges_)
                pending_targets.push_back(kv.first);
            for (const std::string& target : pending_targets)
                if (!flush_deferred_edges_for(target)) return false;
            deferred_edges_.clear();
            in_function = false;
            continue;
        }
        if (!in_function) continue;
        if (t.rfind("declare ", 0) == 0) continue;
        if (t.size() > 1 && t.back() == ':' &&
            t.find('=') == std::string::npos) {
            std::string name = trim(t.substr(0, t.size() - 1));
            if (!name.empty() && name[0] == '%') name = name.substr(1);
            if (!flush_deferred_edges_for(name)) return false;
        }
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

namespace {

// ---------------------------------------------------------------------------
// Conservative straight-line basic-block pressure scheduler.
//
// The post-opt half-matrix kernels spend most of their live GPRs on widened
// f32 dot products, packed i16 results, and address temporaries.  Reordering
// only pure, non-trapping value producers inside one basic block lets each
// temporary die close to its use without changing memory/side-effect order,
// CFG edges, or phi placement.
//
// Safety model:
//   * Phi instructions stay at the top of the block in original order.
//   * The block terminator stays last.
//   * All non-whitelisted instructions -- loads, stores, atomics, fences,
//     barriers, helper calls, trapping division/remainder, pointer casts,
//     guards, and unknown intrinsics -- are "fixed" and retain their exact
//     relative order.  They are never split or reordered against each other.
//   * Only pure arithmetic/conversion/packing/address instructions may move;
//     they have no memory effects, no side effects and no trapping behaviour,
//     so moving them across fixed instructions cannot change observable state
//     or move a guard/trap relative to its use.
//   * Def-use dependencies among all instructions in the block are preserved
//     (a definition stays before every in-block use, and after every in-block
//     operand definition).  Cross-block values are treated as live external
//     inputs and are never reordered across block boundaries.
//   * A block is scheduled only when it contains @aurora.f16_to_f32 /
//     @aurora.f32_to_f16 conversion intrinsics (the target pattern); all
//     other shaders keep their existing instruction order and contracts.
//     The pass is also skipped for cooperative-matrix kernels (R1..R15).
//   * If parsing or scheduling is ambiguous, the block is emitted unchanged.
// ---------------------------------------------------------------------------
struct SchedInsn {
    std::string line;
    std::string lhs;
    std::vector<std::string> operands;
    bool movable = false;
    bool terminator = false;
    bool pack_result = false;  // zext/shl/or result (output packing chain)
    bool out_conv = false;     // f32_to_f16 / f32_to_f16_rtz call
    bool store = false;        // fixed store instruction
    bool wide_load = false;    // fixed 128-bit vector load
    int orig = 0;
    int regs = 1;
};

std::string sched_strip(const std::string& raw) {
    std::string s = raw;
    const size_t semi = s.find(';');
    if (semi != std::string::npos) s = s.substr(0, semi);
    return trim(s);
}

bool sched_is_terminator(const std::string& instr) {
    if (instr == "ret" || instr.rfind("ret ", 0) == 0) return true;
    if (instr == "unreachable" || instr.rfind("unreachable ", 0) == 0)
        return true;
    if (instr == "br" || instr.rfind("br ", 0) == 0) return true;
    if (instr.rfind("switch ", 0) == 0) return true;
    return false;
}

bool sched_is_pure(const std::string& lhs, const std::string& instr,
                   bool* ptr_result) {
    *ptr_result = false;
    if (lhs.empty() || lhs[0] != '%') return false;
    const std::vector<std::string> w = words(instr);
    if (w.empty()) return false;
    const std::string& op = w[0];
    static const std::set<std::string> kPureOps = {
        "add", "sub", "mul", "shl", "lshr", "ashr", "and", "or", "xor",
        "fadd", "fsub", "fmul", "fneg", "select", "icmp", "fcmp",
        "trunc", "zext", "sext", "bitcast", "sitofp", "uitofp",
        "fptosi", "fptoui", "extractelement", "insertelement"};
    if (kPureOps.count(op)) return true;
    if (op == "getelementptr") {
        // Pure address arithmetic; lower_gep has no memory side effect and
        // only materialises pointer/index ALU / stealable address pairs.
        *ptr_result = true;
        return true;
    }
    if (op == "call") {
        // Only the half-conversion bits and descriptor base materialisation
        // are pure here.  @aurora.buffer is readnone nounwind in the front-end
        // IR and lowers to constant-bank LDC reads; all other calls (barriers,
        // atomics, textures, guards, helpers) stay fixed.
        if (instr.rfind("call float @aurora.f16_to_f32(", 0) == 0 ||
            instr.rfind("call float @aurora.f16_to_f32_lo(", 0) == 0 ||
            instr.rfind("call float @aurora.f16_to_f32_hi(", 0) == 0 ||
            instr.rfind("call i16 @aurora.f32_to_f16(", 0) == 0 ||
            instr.rfind("call i16 @aurora.f32_to_f16_rtz(", 0) == 0)
            return true;
        if (instr.rfind("call ptr @aurora.buffer(", 0) == 0) {
            *ptr_result = true;
            return true;
        }
    }
    return false;
}

int sched_result_regs(const std::string& op, const std::string& instr,
                      bool ptr_result) {
    if (ptr_result || op == "getelementptr") return 2;
    if (op == "icmp" || op == "fcmp" || op == "extractelement") return 1;
    if (op == "insertelement") return 4;
    if (op == "select") {
        const std::vector<std::string> parts =
            split_top(trim(instr.substr(7)), ',');
        if (parts.size() >= 2) {
            const std::string tp = trim(parts[1]);
            const size_t sp = tp.rfind(' ');
            if (sp != std::string::npos)
                return trim(tp.substr(0, sp)).rfind("<4 x", 0) == 0 ? 4 : 1;
        }
        return 1;
    }
    if (op == "load") {
        const std::string rest = trim(instr.substr(4));
        if (rest.rfind("<4 x", 0) == 0) return 4;
        if (rest.rfind("i64", 0) == 0) return 2;
        return 1;
    }
    if (op == "call") {
        const std::vector<std::string> w = words(instr);
        if (w.size() >= 2 && (w[1] == "ptr" || w[1] == "i64")) return 2;
        if (w.size() >= 2 && w[1].rfind("<4 x", 0) == 0) return 4;
        return 1;
    }
    if (op == "trunc" || op == "zext" || op == "sext" ||
        op == "bitcast" || op == "sitofp" || op == "uitofp" ||
        op == "fptosi" || op == "fptoui") {
        const size_t pos = instr.rfind(" to ");
        if (pos != std::string::npos) {
            const std::string ty = trim(instr.substr(pos + 4));
            if (ty.rfind("<4 x", 0) == 0) return 4;
            if (ty.rfind("i64", 0) == 0 || ty.rfind("double", 0) == 0)
                return 2;
        }
        return 1;
    }
    const std::vector<std::string> w = words(instr);
    for (size_t i = 1; i < w.size(); ++i) {
        const std::string& t = w[i];
        if (t == "nuw" || t == "nsw" || t == "exact" || t == "disjoint" ||
            t == "fast" || t == "nnan" || t == "ninf" || t == "nsz" ||
            t == "arcp" || t == "contract" || t == "afn" ||
            t == "reassoc")
            continue;
        if (t == "i64" || t == "double" || t == "ptr") return 2;
        if (t == "<4" || t.rfind("<4 x", 0) == 0) return 4;
        return 1;
    }
    return 1;
}

bool sched_is_i64_shift(const std::string& op, const std::string& instr) {
    if (op != "shl" && op != "lshr" && op != "ashr") return false;
    const std::vector<std::string> w = words(instr);
    for (size_t i = 1; i < w.size(); ++i) {
        const std::string& t = w[i];
        if (t == "nuw" || t == "nsw" || t == "exact") continue;
        return t == "i64";
    }
    return false;
}

// Rewrite one function body using per-block backward pressure scheduling.
// Returns the input unchanged for any block that cannot be scheduled safely.
std::string schedule_straight_line_function(
    const std::string& header,
    const std::vector<std::string>& prefix,
    const std::vector<std::string>& block_order,
    const std::map<std::string, std::vector<std::string>>& chunks) {
    // Collect every SSA definition in the function so block-label operands
    // (branch targets) and undefined externals are not counted as live GPRs.
    std::set<std::string> function_defs;
    for (const auto& name : block_order) {
        auto cit = chunks.find(name);
        if (cit == chunks.end()) continue;
        for (const std::string& raw : cit->second) {
            const std::string code = sched_strip(raw);
            if (code.empty()) continue;
            const size_t eq = code.find(" = ");
            if (eq == std::string::npos) continue;
            const std::string lhs = trim(code.substr(0, eq));
            if (!lhs.empty() && lhs[0] == '%') function_defs.insert(lhs);
        }
    }

    std::ostringstream out;
    out << header << "\n";
    for (const std::string& l : prefix) out << l << "\n";

    for (const std::string& name : block_order) {
        auto cit = chunks.find(name);
        if (cit == chunks.end()) continue;
        const std::vector<std::string>& chunk = cit->second;
        if (chunk.empty()) continue;
        const std::string& label = chunk[0];

        // Parse the block.  Phi lines must be a leading run, and the block
        // must have exactly one terminator at its end; otherwise leave the
        // whole block untouched.
        bool parse_ok = true;
        bool seen_body = false;
        bool seen_term = false;
        bool has_term = false;
        std::vector<std::string> phis;
        std::vector<SchedInsn> body;
        std::vector<std::string> term_lines;
        int half_conv_calls = 0;
        int i64_loads = 0;
        bool has_i64_shift = false;

        for (size_t ci = 1; ci < chunk.size(); ++ci) {
            const std::string& raw = chunk[ci];
            const std::string code = sched_strip(raw);
            if (code.empty()) continue;
            std::string lhs;
            std::string instr = code;
            const size_t eq = code.find(" = ");
            if (eq != std::string::npos) {
                lhs = trim(code.substr(0, eq));
                instr = trim(code.substr(eq + 3));
                if (lhs.empty() || lhs[0] != '%') {
                    parse_ok = false;
                    break;
                }
            }
            const std::vector<std::string> w = words(instr);
            if (w.empty()) continue;
            const std::string& op = w[0];
            if (op == "phi") {
                if (!lhs.empty() && !seen_body && !seen_term) {
                    phis.push_back(raw);
                    continue;
                }
                parse_ok = false;
                break;
            }
            seen_body = true;
            if (sched_is_terminator(instr)) {
                if (seen_term) {
                    parse_ok = false;
                    break;
                }
                seen_term = true;
                has_term = true;
                term_lines.push_back(raw);
                if (instr.find("%") == std::string::npos) {
                    // no operands; still fixed terminator
                }
                continue;
            }
            if (seen_term) {
                // Anything after the terminator means an unexpected layout.
                parse_ok = false;
                break;
            }
            SchedInsn si;
            si.line = raw;
            si.lhs = lhs;
            bool ptr_result = false;
            const bool pure = sched_is_pure(lhs, instr, &ptr_result);
            si.movable = pure;
            si.orig = static_cast<int>(body.size());
            si.regs = sched_result_regs(op, instr, ptr_result);
            si.pack_result = (op == "zext");
            if (op == "shl" || op == "or") {
                std::string rty;
                for (size_t wi = 1; wi < w.size(); ++wi) {
                    const std::string& t = w[wi];
                    if (t == "nuw" || t == "nsw" || t == "exact" ||
                        t == "disjoint")
                        continue;
                    rty = t;
                    break;
                }
                if (rty == "i32") si.pack_result = true;
            }
            si.out_conv = (op == "call" &&
                           (instr.find("@aurora.f32_to_f16(") !=
                                std::string::npos ||
                            instr.find("@aurora.f32_to_f16_rtz(") !=
                                std::string::npos));
            si.store = (op == "store");
            si.wide_load = (op == "load" &&
                            instr.rfind("load <4 x", 0) == 0);
            if (op == "load" &&
                (instr.rfind("load i64", 0) == 0 ||
                 instr.rfind("load double", 0) == 0))
                ++i64_loads;
            if (sched_is_i64_shift(op, instr)) has_i64_shift = true;
            if (si.out_conv) ++half_conv_calls;
            for (const std::string& opname : ssa_operands(instr)) {
                if (function_defs.count(opname)) si.operands.push_back(opname);
            }
            body.push_back(std::move(si));
        }

        if (!parse_ok || !has_term || seen_term == false) {
            for (const std::string& raw : chunk) out << raw << "\n";
            continue;
        }

        size_t movable_count = 0;
        for (const SchedInsn& si : body)
            if (si.movable) ++movable_count;
        const bool wide_shift_pressure =
            i64_loads >= 4 && has_i64_shift;
        if ((half_conv_calls < 8 && !wide_shift_pressure) ||
            movable_count < 2) {
            for (const std::string& raw : chunk) out << raw << "\n";
            continue;
        }

        // Build SSA dependency metadata for this block.
        std::map<std::string, int> defs;
        for (size_t i = 0; i < body.size(); ++i) {
            if (!body[i].lhs.empty()) {
                if (defs.count(body[i].lhs)) {
                    parse_ok = false;
                    break;
                }
                defs[body[i].lhs] = static_cast<int>(i);
            }
        }
        if (!parse_ok) {
            for (const std::string& raw : chunk) out << raw << "\n";
            continue;
        }

        std::vector<SchedInsn> all = body;
        SchedInsn term;
        term.line = term_lines.empty() ? "" : term_lines[0];
        term.terminator = true;
        term.movable = false;
        term.orig = static_cast<int>(body.size());
        term.regs = 0;
        {
            const std::string tcode = sched_strip(term.line);
            std::string tinstr = tcode;
            const size_t eq = tcode.find(" = ");
            if (eq != std::string::npos)
                tinstr = trim(tcode.substr(eq + 3));
            for (const std::string& opname : ssa_operands(tinstr)) {
                if (function_defs.count(opname)) term.operands.push_back(opname);
            }
        }
        all.push_back(term);
        const int n = static_cast<int>(all.size());

        // lhs -> consumer instruction indices within this block.
        std::map<std::string, std::vector<int>> users;
        for (int i = 0; i < n; ++i) {
            for (const std::string& opname : all[i].operands) {
                auto dit = defs.find(opname);
                if (dit != defs.end()) users[opname].push_back(i);
            }
        }
        // A dead pure result would otherwise float freely; treat it as fixed
        // so scheduling never manufactures dead-code motion.
        for (int i = 0; i < n; ++i) {
            if (all[i].terminator) continue;
            if (all[i].movable && all[i].lhs.size() &&
                users.find(all[i].lhs) == users.end())
                all[i].movable = false;
        }

        std::set<int> unplaced_fixed;
        std::map<std::string, int> weight;
        for (int i = 0; i < n; ++i) {
            if (!all[i].movable) unplaced_fixed.insert(i);
            if (!all[i].lhs.empty()) {
                int w = all[i].regs;
                // Output pack chains combine two i16 halves into one i32 word;
                // weight their live results so the scheduler prefers closing
                // the pack/store chain before accumulating more f32 outputs.
                if (all[i].pack_result) w *= 2;
                weight[all[i].lhs] = w;
            }
        }
        // For each instruction, record the latest original position of any
        // wide (128-bit) load ancestor.  Keeping a pure chain from hoisting
        // across later wide loads lets it consume one four-register window
        // before the next vector load needs another aligned window.
        std::vector<int> fixed_anchor(static_cast<size_t>(n), -1);
        for (int i = 0; i < n; ++i) {
            if (!all[i].movable) {
                fixed_anchor[static_cast<size_t>(i)] =
                    all[i].wide_load ? i : -1;
                continue;
            }
            int anchor = -1;
            for (const std::string& opname : all[i].operands) {
                auto dit = defs.find(opname);
                if (dit == defs.end()) continue;
                const int d = dit->second;
                if (d < i)
                    anchor = std::max(
                        anchor, fixed_anchor[static_cast<size_t>(d)]);
            }
            fixed_anchor[static_cast<size_t>(i)] = anchor;
        }

        // Backward pressure schedule.  A definition is eligible only after
        // every in-block consumer has been placed (so it stays earlier in the
        // forward block), and it may not be placed after an operand definition
        // that is already placed (which would invert def/use order).
        std::vector<char> placed(static_cast<size_t>(n), 0);
        std::vector<int> order_back;
        order_back.reserve(static_cast<size_t>(n));
        std::set<std::string> live;
        bool deadlock = false;

        auto cost_of = [&](const std::string& v) -> int {
            auto wit = weight.find(v);
            return wit == weight.end() ? 1 : wit->second;
        };

        while (static_cast<int>(order_back.size()) < n) {
            int best = -1;
            int best_score = 0;
            int best_orig = -1;
            for (int i = 0; i < n; ++i) {
                if (placed[static_cast<size_t>(i)]) continue;
                const SchedInsn& si = all[static_cast<size_t>(i)];
                if (!si.lhs.empty()) {
                    auto uit = users.find(si.lhs);
                    if (uit != users.end()) {
                        bool all_placed = true;
                        for (int u : uit->second)
                            if (!placed[static_cast<size_t>(u)]) {
                                all_placed = false;
                                break;
                            }
                        if (!all_placed) continue;
                    }
                }
                bool def_placed = false;
                for (const std::string& opname : si.operands) {
                    auto dit = defs.find(opname);
                    if (dit != defs.end() &&
                        placed[static_cast<size_t>(dit->second)]) {
                        def_placed = true;
                        break;
                    }
                }
                if (def_placed) continue;
                if (!si.movable) {
                    if (unplaced_fixed.empty() ||
                        *unplaced_fixed.rbegin() != i)
                        continue;
                } else {
                    const int anchor = fixed_anchor[static_cast<size_t>(i)];
                    if (anchor >= 0 && !unplaced_fixed.empty() &&
                        *unplaced_fixed.rbegin() > anchor)
                        continue;
                }

                int freed = 0;
                if (!si.lhs.empty() && live.count(si.lhs))
                    freed = cost_of(si.lhs);
                int added = 0;
                std::set<std::string> seen;
                for (const std::string& opname : si.operands) {
                    if (!seen.insert(opname).second) continue;
                    if (!live.count(opname)) added += cost_of(opname);
                }
                const int delta = added - freed;
                // Prefer closing output conversion/pack/store chains: an
                // output f32->f16 call and a store get a small selection bonus
                // while a pack-chain live result carries doubled weight above.
                const int score = delta
                    - (si.out_conv ? 1 : 0)
                    - (si.store ? 2 : 0);
                if (best < 0 || score < best_score ||
                    (score == best_score && si.orig > best_orig)) {
                    best = i;
                    best_score = score;
                    best_orig = si.orig;
                }
            }
            if (best < 0) {
                deadlock = true;
                break;
            }
            const SchedInsn& si = all[static_cast<size_t>(best)];
            if (!si.lhs.empty()) live.erase(si.lhs);
            for (const std::string& opname : si.operands) live.insert(opname);
            if (!si.movable) unplaced_fixed.erase(best);
            placed[static_cast<size_t>(best)] = 1;
            order_back.push_back(best);
        }

        if (deadlock) {
            for (const std::string& raw : chunk) out << raw << "\n";
            continue;
        }

        out << label << "\n";
        for (const std::string& p : phis) out << p << "\n";
        for (auto rit = order_back.rbegin(); rit != order_back.rend(); ++rit) {
            const SchedInsn& si = all[static_cast<size_t>(*rit)];
            if (si.terminator) continue;
            out << si.line << "\n";
        }
        for (const std::string& tl : term_lines) out << tl << "\n";
    }
    return out.str();
}

std::string schedule_straight_line_blocks(const std::string& ir) {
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
        out += schedule_straight_line_function(header, prefix, order, chunks);
        out += "}\n";
    }
    return out;
}

// Fold i32->i16 truncation/extraction results whose only consumers are
// @aurora.f16_to_f32 calls into direct low/high-subword half-conversion calls.
// This lets the backend extract and convert a packed half word without an
// intermediate i16 SSA value while keeping the packed word itself live.
std::string fold_packed_half_extracts(const std::string& ir) {
    std::istringstream is(ir);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(is, line)) lines.push_back(line);

    auto strip_code = [](const std::string& raw) {
        std::string s = raw;
        const size_t semi = s.find(';');
        if (semi != std::string::npos) s = s.substr(0, semi);
        return trim(s);
    };
    auto split_lhs = [&](const std::string& code, std::string* lhs,
                         std::string* instr) -> bool {
        const size_t eq = code.find(" = ");
        if (eq == std::string::npos) {
            *lhs = "";
            *instr = code;
            return false;
        }
        *lhs = trim(code.substr(0, eq));
        *instr = trim(code.substr(eq + 3));
        return !lhs->empty() && (*lhs)[0] == '%';
    };
    auto parse_trunc_i32_to_i16 = [&](const std::string& instr,
                                      std::string* src) -> bool {
        const std::vector<std::string> w = words(instr);
        if (w.size() != 5 || w[0] != "trunc" || w[1] != "i32" ||
            w[3] != "to" || w[4] != "i16")
            return false;
        if (w[2].empty() || w[2][0] != '%') return false;
        *src = w[2];
        return true;
    };
    auto parse_lshr16 = [&](const std::string& instr,
                            std::string* src) -> bool {
        const std::vector<std::string> w = words(instr);
        size_t i = 0;
        if (w.empty() || w[0] != "lshr") return false;
        ++i;
        if (i < w.size() && w[i] == "exact") ++i;
        if (i + 2 >= w.size() || w[i] != "i32" || w[i + 2] != "16")
            return false;
        std::string operand = w[i + 1];
        if (operand.empty() || operand[0] != '%') return false;
        if (operand.back() != ',') return false;
        operand.pop_back();
        if (operand.empty()) return false;
        *src = operand;
        return true;
    };
    auto is_half_conv_call = [&](const std::string& instr,
                                 const std::string& t) -> bool {
        return instr ==
               "call float @aurora.f16_to_f32(i16 " + t + ")";
    };

    std::vector<std::string> out;
    size_t i = 0;
    while (i < lines.size()) {
        if (strip_code(lines[i]).rfind("define ", 0) != 0) {
            out.push_back(lines[i]);
            ++i;
            continue;
        }
        const std::string header = lines[i++];
        std::vector<std::string> body;
        std::string close;
        while (i < lines.size()) {
            const std::string t = strip_code(lines[i]);
            if (t == "}") {
                close = lines[i++];
                break;
            }
            body.push_back(lines[i++]);
        }
        // Per-function SSA maps.
        std::map<std::string, int> def_line;
        std::map<std::string, std::string> def_instr;
        std::vector<std::vector<std::string>> operands(body.size());
        bool duplicate_def = false;
        for (size_t j = 0; j < body.size(); ++j) {
            const std::string code = strip_code(body[j]);
            if (code.empty()) continue;
            std::string lhs, instr;
            if (split_lhs(code, &lhs, &instr)) {
                if (def_line.count(lhs)) duplicate_def = true;
                def_line[lhs] = static_cast<int>(j);
                def_instr[lhs] = instr;
            }
            operands[j] = ssa_operands(instr);
        }
        std::map<std::string, std::vector<int>> uses;
        for (size_t j = 0; j < body.size(); ++j) {
            for (const std::string& op : operands[j])
                if (def_line.count(op)) uses[op].push_back(static_cast<int>(j));
        }

        struct Fold {
            std::string word;
            int shift;
        };
        std::map<std::string, Fold> folds;
        std::set<int> remove_lines;
        if (!duplicate_def) {
            for (const auto& kv : def_line) {
                const std::string& t = kv.first;
                const int j = kv.second;
                std::string src;
                if (!parse_trunc_i32_to_i16(def_instr[t], &src)) continue;
                auto uit = uses.find(t);
                if (uit == uses.end() || uit->second.empty()) continue;
                bool all_calls = true;
                for (int uj : uit->second) {
                    const std::string ucode = strip_code(body[uj]);
                    std::string ulhs, uinstr;
                    if (!split_lhs(ucode, &ulhs, &uinstr) ||
                        !is_half_conv_call(uinstr, t)) {
                        all_calls = false;
                        break;
                    }
                }
                if (!all_calls) continue;
                std::string word = src;
                int shift = 0;
                auto sit = def_line.find(src);
                if (sit == def_line.end()) continue;
                std::string lsrc;
                if (parse_lshr16(def_instr[src], &lsrc)) {
                    auto huit = uses.find(src);
                    if (huit != uses.end() && huit->second.size() == 1 &&
                        huit->second[0] == j) {
                        word = lsrc;
                        shift = 16;
                        remove_lines.insert(sit->second);
                    }
                }
                folds[t] = Fold{word, shift};
                remove_lines.insert(j);
            }
        }

        std::vector<std::string> new_body = body;
        if (!folds.empty()) {
            for (size_t j = 0; j < new_body.size(); ++j) {
                if (remove_lines.count(static_cast<int>(j))) continue;
                std::string raw = new_body[j];
                for (const auto& kv : folds) {
                    const std::string& t = kv.first;
                    const Fold& f = kv.second;
                    const std::string old_lo =
                        "call float @aurora.f16_to_f32(i16 " + t + ")";
                    const std::string new_lo =
                        std::string("call float @aurora.") +
                        (f.shift == 16 ? "f16_to_f32_hi" : "f16_to_f32_lo") +
                        "(i32 " + f.word + ")";
                    const size_t pos = raw.find(old_lo);
                    if (pos != std::string::npos)
                        raw.replace(pos, old_lo.size(), new_lo);
                }
                new_body[j] = raw;
            }
        }
        out.push_back(header);
        for (size_t j = 0; j < new_body.size(); ++j)
            if (!remove_lines.count(static_cast<int>(j)))
                out.push_back(new_body[j]);
        if (!close.empty()) out.push_back(close);
    }
    std::ostringstream os;
    for (const std::string& l : out) os << l << "\n";
    return os.str();
}

// Straight-line high-pressure blocks built from many fixed call results can
// exhaust the aligned four-register windows required by 128-bit vector
// stores.  When an insertelement chain constructed solely for a <4 x T> store
// lives in such a block, fold the chain into four scalar stores so the four
// component registers are consumed directly without an extra aligned window.
// Low-pressure vector stores are left untouched to retain STG.128.
std::string scalarize_pressure_vector_stores(const std::string& ir) {
    std::istringstream is(ir);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(is, line)) lines.push_back(line);

    auto strip_code = [](const std::string& raw) {
        std::string s = raw;
        const size_t semi = s.find(';');
        if (semi != std::string::npos) s = s.substr(0, semi);
        return trim(s);
    };
    auto starts_with = [](const std::string& s, const std::string& p) {
        return s.rfind(p, 0) == 0;
    };

    std::vector<std::string> out;
    size_t i = 0;
    while (i < lines.size()) {
        if (!starts_with(strip_code(lines[i]), "define ")) {
            out.push_back(lines[i++]);
            continue;
        }
        const std::string header = lines[i++];
        std::vector<std::string> body;
        std::string close;
        while (i < lines.size()) {
            if (strip_code(lines[i]) == "}") {
                close = lines[i++];
                break;
            }
            body.push_back(lines[i++]);
        }

        int labels = 0;
        bool duplicate_def = false;
        std::map<std::string, int> def_line;
        std::map<std::string, std::string> def_instr;
        std::map<std::string, int> def_weight;
        std::map<std::string, std::vector<int>> uses;
        std::vector<std::string> code(body.size());
        for (size_t j = 0; j < body.size(); ++j) {
            code[j] = strip_code(body[j]);
            if (code[j].empty()) continue;
            if (code[j].back() == ':' &&
                code[j].find('=') == std::string::npos) {
                ++labels;
                continue;
            }
            std::string lhs, instr = code[j];
            const size_t eq = code[j].find(" = ");
            if (eq != std::string::npos) {
                lhs = trim(code[j].substr(0, eq));
                instr = trim(code[j].substr(eq + 3));
                if (lhs.empty() || lhs[0] != '%' || def_line.count(lhs))
                    duplicate_def = true;
                else {
                    int weight = 1;
                    if (starts_with(instr, "insertelement <4 x") ||
                        starts_with(instr, "load <4 x"))
                        weight = 4;
                    else if (starts_with(instr, "call ptr ") ||
                             starts_with(instr, "getelementptr ") ||
                             starts_with(instr, "inttoptr ") ||
                             starts_with(instr, "ptrtoint "))
                        weight = 2;
                    else if (instr.find(" to i64") != std::string::npos ||
                             starts_with(instr, "load i64") ||
                             starts_with(instr, "load double"))
                        weight = 2;
                    def_line[lhs] = static_cast<int>(j);
                    def_instr[lhs] = instr;
                    def_weight[lhs] = weight;
                }
            }
            for (const std::string& op : ssa_operands(instr))
                uses[op].push_back(static_cast<int>(j));
        }
        if (labels != 1 || duplicate_def) {
            out.push_back(header);
            for (const std::string& b : body) out.push_back(b);
            if (!close.empty()) out.push_back(close);
            continue;
        }

        std::map<std::string, int> last_use;
        for (const auto& kv : uses)
            if (!kv.second.empty())
                last_use[kv.first] = *std::max_element(kv.second.begin(),
                                                       kv.second.end());

        struct VecStore {
            int line = 0;
            std::string elem_ty;
            std::string ptr;
            std::string elems[4];
            std::vector<int> chain;
            int pressure = 0;
        };
        std::vector<VecStore> stores;
        for (size_t j = 0; j < body.size(); ++j) {
            const std::string& c = code[j];
            const bool is_float = starts_with(c, "store <4 x float>");
            const bool is_i32 = starts_with(c, "store <4 x i32>");
            if ((!is_float && !is_i32) ||
                c.find("volatile") != std::string::npos ||
                c.find("align 16") == std::string::npos)
                continue;
            const std::string vty = is_float ? "<4 x float>" : "<4 x i32>";
            const std::string elem_ty = is_float ? "float" : "i32";
            const std::vector<std::string> parts =
                split_top(c.substr(6), ',');
            if (parts.size() < 2) continue;
            const std::string vpart = trim(parts[0]);
            const size_t sp = vpart.rfind(' ');
            if (sp == std::string::npos ||
                trim(vpart.substr(0, sp)) != vty)
                continue;
            std::string cur = trim(vpart.substr(sp + 1));
            if (cur.empty() || cur[0] != '%') continue;
            const std::string pfield = trim(parts[1]);
            if (!starts_with(pfield, "ptr ")) continue;
            const std::string pv = trim(pfield.substr(4));
            if (pv.empty() || pv[0] != '%') continue;
            // Only scalarize plain descriptor-backed global stores.  Robust
            // null-store selects, PhysicalStorageBuffer inttoptr addresses and
            // other guarded pointer forms must keep their 128-bit access.
            bool plain_global = false;
            std::string pp = pv;
            for (int depth = 0; depth < 8; ++depth) {
                auto pit = def_line.find(pp);
                if (pit == def_line.end()) break;
                const std::string& pins = def_instr[pp];
                if (starts_with(pins, "call ptr @aurora.buffer(") ||
                    starts_with(pins, "call ptr @aurora.uniform_buffer(")) {
                    plain_global = true;
                    break;
                }
                if (!starts_with(pins, "getelementptr ")) break;
                const size_t ppos = pins.find(" ptr ");
                if (ppos == std::string::npos) break;
                std::string base = trim(pins.substr(ppos + 5));
                const size_t comma = base.find(',');
                if (comma != std::string::npos)
                    base = trim(base.substr(0, comma));
                else {
                    const size_t sp2 = base.find(' ');
                    if (sp2 != std::string::npos)
                        base = trim(base.substr(0, sp2));
                }
                if (base.empty() || base[0] != '%') break;
                pp = base;
            }
            if (!plain_global) continue;

            VecStore st;
            st.line = static_cast<int>(j);
            st.elem_ty = elem_ty;
            st.ptr = pv;
            int seen_mask = 0;
            bool ok = true;
            bool got_base = false;
            for (int depth = 0; depth < 7 && ok; ++depth) {
                auto dit = def_line.find(cur);
                if (dit == def_line.end()) {
                    ok = false;
                    break;
                }
                const int dl = dit->second;
                if (dl >= st.line) {
                    ok = false;
                    break;
                }
                const std::string ins = def_instr[cur];
                const std::string prefix = "insertelement " + vty + " ";
                if (!starts_with(ins, prefix)) {
                    ok = false;
                    break;
                }
                const std::vector<std::string> ip =
                    split_top(ins.substr(prefix.size()), ',');
                if (ip.size() != 3) {
                    ok = false;
                    break;
                }
                const std::string src = trim(ip[0]);
                const std::string epart = trim(ip[1]);
                const std::string ipart = trim(ip[2]);
                const size_t esp = epart.rfind(' ');
                const size_t isp = ipart.rfind(' ');
                if (esp == std::string::npos ||
                    isp == std::string::npos) {
                    ok = false;
                    break;
                }
                const std::string ev = trim(epart.substr(esp + 1));
                const std::string ity = trim(ipart.substr(0, isp));
                const std::string ival = trim(ipart.substr(isp + 1));
                if (ev.empty() || ev[0] != '%' || ity != "i64" ||
                    trim(epart.substr(0, esp)) != elem_ty) {
                    ok = false;
                    break;
                }
                int idx = -1;
                try {
                    size_t pos = 0;
                    idx = std::stoi(ival, &pos);
                    if (pos != ival.size()) idx = -1;
                } catch (...) {
                    idx = -1;
                }
                if (idx < 0 || idx > 3 || (seen_mask & (1 << idx))) {
                    ok = false;
                    break;
                }
                seen_mask |= 1 << idx;
                st.elems[idx] = ev;
                st.chain.push_back(dl);
                if (src == "poison" || src == "undef" ||
                    src == "zeroinitializer") {
                    got_base = true;
                    break;
                }
                if (src.empty() || src[0] != '%') {
                    ok = false;
                    break;
                }
                cur = src;
            }
            if (!ok || !got_base || seen_mask != 0xF) continue;
            bool single_use = true;
            for (int dl : st.chain) {
                const std::string* name = nullptr;
                for (const auto& kv : def_line)
                    if (kv.second == dl) {
                        name = &kv.first;
                        break;
                    }
                if (!name) {
                    single_use = false;
                    break;
                }
                auto uit = uses.find(*name);
                if (uit == uses.end() || uit->second.size() != 1) {
                    single_use = false;
                    break;
                }
            }
            if (!single_use) continue;
            int pressure = 0;
            for (const auto& kv : def_line) {
                auto lu = last_use.find(kv.first);
                if (lu == last_use.end()) continue;
                if (kv.second < st.line && lu->second >= st.line)
                    pressure += def_weight[kv.first];
            }
            st.pressure = pressure;
            stores.push_back(st);
        }
        int max_pressure = 0;
        for (const VecStore& st : stores)
            max_pressure = std::max(max_pressure, st.pressure);
        if (max_pressure < 12) {
            out.push_back(header);
            for (const std::string& b : body) out.push_back(b);
            if (!close.empty()) out.push_back(close);
            continue;
        }

        std::set<int> removed;
        std::map<int, std::vector<std::string>> repl;
        int serial = 0;
        for (const VecStore& st : stores) {
            for (int dl : st.chain) removed.insert(dl);
            std::vector<std::string> nl;
            std::string ptr[4];
            ptr[0] = st.ptr;
            for (int k = 1; k < 4; ++k) {
                std::string name;
                do {
                    name = "%__aurora_sv" + std::to_string(serial++) + "_g" +
                           std::to_string(k);
                } while (def_line.count(name));
                nl.push_back("  " + name + " = getelementptr i8, ptr " +
                             st.ptr + ", i64 " + std::to_string(4 * k));
                ptr[k] = name;
            }
            for (int k = 0; k < 4; ++k)
                nl.push_back("  store " + st.elem_ty + " " + st.elems[k] +
                             ", ptr " + ptr[k] + ", align 4");
            repl[st.line] = nl;
        }
        out.push_back(header);
        for (size_t j = 0; j < body.size(); ++j) {
            if (removed.count(static_cast<int>(j))) continue;
            auto rit = repl.find(static_cast<int>(j));
            if (rit != repl.end()) {
                for (const std::string& l : rit->second) out.push_back(l);
            } else {
                out.push_back(body[j]);
            }
        }
        if (!close.empty()) out.push_back(close);
    }
    std::ostringstream os;
    for (const std::string& l : out) os << l << "\n";
    return os.str();
}

// Sink read-only graphics stage-input load chains into the block that consumes
// them.  A vertex/fragment shader commonly loads a pass-through varying in the
// entry block and only stores it again after a long compute loop.  Those four
// float values then occupy GPRs for the entire loop and push otherwise
// self-contained kernels over the 23-GPR SSA budget.  @aurora.stage_in is a
// read-only staging address (a base register plus invocation*stride); a plain
// scalar load from a constant offset of it cannot alias storage-buffer stores,
// so moving the private address chain + load to the first dominating use block
// preserves exact values and memory semantics while shortening the live range.
// Conservative: only private constant-GEP chains anchored at @aurora.stage_in
// with a plain scalar load, all uses in one later block, no phi/terminator use.
std::string sink_stage_in_loads(const std::string& ir) {
    std::istringstream is(ir);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(is, line)) lines.push_back(line);

    auto strip_code = [](const std::string& raw) {
        std::string s = raw;
        const size_t semi = s.find(';');
        if (semi != std::string::npos) s = s.substr(0, semi);
        return trim(s);
    };
    auto is_scalar_ty = [](const std::string& ty) {
        return ty == "i8" || ty == "i16" || ty == "i32" || ty == "i64" ||
               ty == "float" || ty == "double";
    };
    struct Def {
        int line = -1;
        std::string block;
        std::string rhs;
    };

    std::vector<std::string> out;
    size_t i = 0;
    while (i < lines.size()) {
        if (strip_code(lines[i]).rfind("define ", 0) != 0) {
            out.push_back(lines[i++]);
            continue;
        }
        const std::string header = lines[i++];
        std::vector<std::string> body;
        std::string close;
        while (i < lines.size()) {
            if (strip_code(lines[i]) == "}") {
                close = lines[i++];
                break;
            }
            body.push_back(lines[i++]);
        }

        std::vector<std::string> block_of(body.size());
        std::vector<std::string> block_order;
        std::string cur_block;
        std::map<std::string, int> block_ix;
        std::map<std::string, Def> defs;
        std::map<int, std::string> line_lhs;
        std::map<std::string, std::vector<int>> uses;
        bool bad = false;
        for (size_t j = 0; j < body.size(); ++j) {
            const std::string code = strip_code(body[j]);
            if (code.empty()) {
                block_of[j] = cur_block;
                continue;
            }
            if (code.size() > 1 && code.back() == ':' &&
                code.find('=') == std::string::npos) {
                cur_block = trim(code.substr(0, code.size() - 1));
                if (!cur_block.empty() && cur_block[0] == '%')
                    cur_block = cur_block.substr(1);
                if (!block_ix.count(cur_block)) {
                    block_ix[cur_block] = static_cast<int>(block_order.size());
                    block_order.push_back(cur_block);
                }
                block_of[j] = cur_block;
                continue;
            }
            block_of[j] = cur_block;
            std::string lhs, rhs = code;
            const size_t eq = code.find(" = ");
            if (eq != std::string::npos) {
                lhs = trim(code.substr(0, eq));
                rhs = trim(code.substr(eq + 3));
                if (lhs.empty() || lhs[0] != '%') {
                    bad = true;
                    break;
                }
                if (defs.count(lhs)) {
                    bad = true;
                    break;
                }
                defs[lhs] = Def{static_cast<int>(j), cur_block, rhs};
                line_lhs[static_cast<int>(j)] = lhs;
            }
            for (const std::string& op : ssa_operands(rhs))
                uses[op].push_back(static_cast<int>(j));
        }
        if (bad) {
            out.push_back(header);
            for (const std::string& b : body) out.push_back(b);
            if (!close.empty()) out.push_back(close);
            continue;
        }

        struct Move {
            std::vector<int> src_lines;
            int insert_before = -1;
        };
        std::vector<Move> moves;
        std::set<int> removed;

        for (const auto& kv : defs) {
            const std::string& load_name = kv.first;
            const Def& ld = kv.second;
            if (ld.rhs.rfind("load ", 0) != 0 ||
                ld.rhs.find("volatile") != std::string::npos ||
                ld.rhs.find("atomic") != std::string::npos)
                continue;
            std::string lty = trim(ld.rhs.substr(5));
            const size_t lty_end = lty.find_first_of(", ");
            if (lty_end != std::string::npos)
                lty = trim(lty.substr(0, lty_end));
            if (!is_scalar_ty(lty)) continue;
            const size_t ptr_pos = ld.rhs.find(" ptr ");
            if (ptr_pos == std::string::npos) continue;
            std::string start = trim(ld.rhs.substr(ptr_pos + 5));
            const size_t comma = start.find(',');
            if (comma != std::string::npos) start = trim(start.substr(0, comma));
            if (start.empty() || start[0] != '%' ||
                start.find(' ') != std::string::npos)
                continue;
            std::string p = start;
            std::vector<int> chain_lines;
            std::set<std::string> chain_names;
            bool ok = true;
            bool anchored = false;
            while (ok) {
                if (p.empty() || p[0] != '%' || chain_names.count(p)) {
                    ok = false;
                    break;
                }
                auto dit = defs.find(p);
                if (dit == defs.end() || dit->second.block != ld.block ||
                    dit->second.line >= ld.line) {
                    ok = false;
                    break;
                }
                chain_names.insert(p);
                chain_lines.push_back(dit->second.line);
                const std::string& prhs = dit->second.rhs;
                if (prhs.rfind("call ptr @aurora.stage_in(", 0) == 0) {
                    if (!ssa_operands(prhs).empty()) ok = false;
                    anchored = true;
                    break;
                }
                if (prhs.rfind("getelementptr", 0) == 0) {
                    const size_t pp = prhs.find(" ptr ");
                    if (pp == std::string::npos) {
                        ok = false;
                        break;
                    }
                    std::string base = trim(prhs.substr(pp + 5));
                    const size_t bc = base.find(',');
                    if (bc != std::string::npos)
                        base = trim(base.substr(0, bc));
                    if (base.empty() || base[0] != '%') {
                        ok = false;
                        break;
                    }
                    const std::vector<std::string> pops = ssa_operands(prhs);
                    if (pops.size() != 1 || pops[0] != base) {
                        ok = false;
                        break;
                    }
                    p = base;
                    continue;
                }
                ok = false;
            }
            if (!ok || !anchored) continue;

            std::set<int> move_set(chain_lines.begin(), chain_lines.end());
            move_set.insert(ld.line);
            bool private_chain = true;
            for (const std::string& n : chain_names) {
                auto uit = uses.find(n);
                if (uit == uses.end()) {
                    private_chain = false;
                    break;
                }
                for (int ul : uit->second)
                    if (!move_set.count(ul)) {
                        private_chain = false;
                        break;
                    }
                if (!private_chain) break;
            }
            if (!private_chain) continue;

            auto luit = uses.find(load_name);
            if (luit == uses.end() || luit->second.empty()) continue;
            std::set<std::string> use_blocks;
            bool use_ok = true;
            for (int ul : luit->second) {
                if (ul < 0 || ul >= static_cast<int>(body.size())) {
                    use_ok = false;
                    break;
                }
                const std::string uc = strip_code(body[ul]);
                if (uc.find(" = phi ") != std::string::npos ||
                    uc.rfind("phi ", 0) == 0 ||
                    uc.rfind("br ", 0) == 0 || uc.rfind("switch ", 0) == 0 ||
                    uc.rfind("ret", 0) == 0) {
                    use_ok = false;
                    break;
                }
                use_blocks.insert(block_of[ul]);
            }
            if (!use_ok || use_blocks.size() != 1) continue;
            const std::string ublk = *use_blocks.begin();
            if (ublk == ld.block || !block_ix.count(ublk) ||
                !block_ix.count(ld.block) ||
                block_ix[ublk] <= block_ix[ld.block])
                continue;
            // Check the moved chain is still private/removal-compatible with
            // earlier candidate moves (avoid overlapping chains).
            bool disjoint = true;
            for (int sl : move_set)
                if (removed.count(sl)) {
                    disjoint = false;
                    break;
                }
            if (!disjoint) continue;
            int insert_before = -1;
            for (int ul : luit->second)
                if (insert_before < 0 || ul < insert_before)
                    insert_before = ul;
            if (insert_before < 0) continue;
            Move mv;
            mv.src_lines.assign(move_set.begin(), move_set.end());
            mv.insert_before = insert_before;
            for (int sl : mv.src_lines) removed.insert(sl);
            moves.push_back(std::move(mv));
        }

        std::vector<std::string> new_body;
        for (size_t j = 0; j < body.size(); ++j) {
            for (const Move& mv : moves) {
                if (mv.insert_before != static_cast<int>(j)) continue;
                for (int sl : mv.src_lines) new_body.push_back(body[sl]);
            }
            if (removed.count(static_cast<int>(j))) continue;
            new_body.push_back(body[j]);
        }
        out.push_back(header);
        for (const std::string& b : new_body) out.push_back(b);
        if (!close.empty()) out.push_back(close);
    }
    std::ostringstream os;
    for (const std::string& l : out) os << l << "\n";
    return os.str();
}


// ---------------------------------------------------------------------------
// Pressure-relief rematerialization of cross-block read-only loads.
//
// The liveness allocator has no spills and linear-emission liveness treats a
// load in a dominating block as live across every dominated branch even when
// the use blocks are mutually exclusive.  A branch tree that consumes several
// widened values then holds the loaded words and all branch results at once.
// When a first lowering attempt exceeds the R1..R23 SSA budget, retry after
// cloning self-contained, side-effect-free load address chains directly to
// the first use in each dominated use block.  This is only attempted after a
// budget failure and only when the path from the load to every use contains
// no memory clobber, so ordinary shaders and genuine over-pressure rejects
// keep their existing code and diagnostics.
// ---------------------------------------------------------------------------
std::string remat_strip(const std::string& raw) {
    std::string s = raw;
    const size_t semi = s.find(';');
    if (semi != std::string::npos) s = s.substr(0, semi);
    return trim(s);
}

std::string remat_strip_pct(const std::string& s) {
    if (!s.empty() && s[0] == '%') return s.substr(1);
    return s;
}

std::string remat_replace_token(const std::string& s, const std::string& oldn,
                                const std::string& newn) {
    std::string out;
    out.reserve(s.size() + 8);
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] != '%') {
            out.push_back(s[i++]);
            continue;
        }
        size_t j = i + 1;
        while (j < s.size() &&
               (std::isalnum(static_cast<unsigned char>(s[j])) ||
                s[j] == '_' || s[j] == '.' || s[j] == '-' || s[j] == '$'))
            ++j;
        const std::string tok = s.substr(i + 1, j - i - 1);
        if (tok == oldn)
            out += "%" + newn;
        else
            out += s.substr(i, j - i);
        i = j;
    }
    return out;
}

std::string remat_call_target(const std::string& instr) {
    const size_t at = instr.find('@');
    if (at == std::string::npos) return "";
    size_t end = at + 1;
    while (end < instr.size() &&
           (std::isalnum(static_cast<unsigned char>(instr[end])) ||
            instr[end] == '_' || instr[end] == '.' || instr[end] == '$'))
        ++end;
    return instr.substr(at, end - at);
}

bool remat_pure_call(const std::string& target) {
    static const std::set<std::string> kPure = {
        "@aurora.buffer", "@aurora.uniform_buffer", "@aurora.buffer_array",
        "@aurora.uniform_buffer_array", "@aurora.buffer_ptr",
        "@aurora.global_id_x", "@aurora.global_id_y", "@aurora.global_id_z",
        "@aurora.local_id_x", "@aurora.local_id_y", "@aurora.local_id_z",
        "@aurora.workgroup_id_x", "@aurora.workgroup_id_y",
        "@aurora.workgroup_id_z", "@aurora.num_workgroups_x",
        "@aurora.num_workgroups_y", "@aurora.num_workgroups_z",
        "@aurora.local_index", "@aurora.subgroup_local_id",
        "@aurora.subgroup_shfl", "@aurora.subgroup_shfl64",
        "@aurora.subgroup_broadcast_first",
        "@aurora.subgroup_broadcast_first64", "@aurora.subgroup_ballot",
        "@aurora.subgroup_all", "@aurora.subgroup_any",
        "@aurora.subgroup_all_equal", "@aurora.subgroup_all_equal64",
        "@aurora.subgroup_elect", "@aurora.subgroup_reduce",
        "@aurora.f16_to_f32", "@aurora.f16_to_f32_lo",
        "@aurora.f16_to_f32_hi", "@aurora.f32_to_f16",
        "@aurora.f32_to_f16_rtz", "@aurora.fmin", "@aurora.fmax",
        "@aurora.ffma", "@aurora.iabs", "@aurora.imin", "@aurora.imax",
        "@aurora.umin", "@aurora.umax", "@llvm.abs.i32", "@llvm.abs.i64",
        "@llvm.fshl.i32", "@llvm.fshl.i64", "@llvm.fshr.i32",
        "@llvm.fshr.i64", "@llvm.smin.i8", "@llvm.smax.i8",
        "@llvm.umin.i8", "@llvm.umax.i8", "@llvm.smin.i16",
        "@llvm.smax.i16", "@llvm.umin.i16", "@llvm.umax.i16",
        "@llvm.smin.i32", "@llvm.smax.i32", "@llvm.umin.i32",
        "@llvm.umax.i32", "@llvm.smin.i64", "@llvm.smax.i64",
        "@llvm.umin.i64", "@llvm.umax.i64", "@llvm.usub.sat.i32",
        "@llvm.usub.sat.i64", "@llvm.ssub.sat.i32", "@llvm.ssub.sat.i64",
        "@llvm.copysign.f32", "@llvm.fabs.f32"};
    if (kPure.count(target)) return true;
    // Subgroup shuffles/votes/broadcasts are pure with respect to memory.
    if (target.rfind("@aurora.subgroup_", 0) == 0 &&
        target.find("barrier") == std::string::npos)
        return true;
    return false;
}

bool remat_cloneable_call(const std::string& target) {
    // Lane-collective subgroup operations depend on the active mask / other
    // lanes and must not be duplicated across control flow; only the stable
    // lane-id builtin and memory-independent per-lane helpers are safe.
    if (target == "@aurora.subgroup_local_id") return true;
    if (target.rfind("@aurora.subgroup_", 0) == 0) return false;
    return remat_pure_call(target);
}

bool remat_is_clobber(const std::string& code) {
    if (code.empty()) return false;
    std::string instr = code;
    const size_t eq = code.find(" = ");
    if (eq != std::string::npos) instr = trim(code.substr(eq + 3));
    const std::vector<std::string> w = words(instr);
    if (w.empty()) return false;
    const std::string& op = w[0];
    if (op == "store" || op == "atomicrmw" || op == "cmpxchg" ||
        op == "fence" || op == "va_arg")
        return true;
    if (op == "load") {
        if (instr.find("volatile") != std::string::npos ||
            instr.find("atomic") != std::string::npos)
            return true;
    }
    if (op == "call") {
        const std::string target = remat_call_target(instr);
        if (target.empty() || !remat_pure_call(target)) return true;
    }
    return false;
}

bool remat_cloneable(const std::string& instr) {
    const std::vector<std::string> w = words(instr);
    if (w.empty()) return false;
    const std::string& op = w[0];
    static const std::set<std::string> kPureOps = {
        "add", "sub", "mul", "udiv", "sdiv", "urem", "srem", "and", "or",
        "xor", "shl", "lshr", "ashr", "fadd", "fsub", "fmul", "fdiv",
        "frem", "fneg", "select", "icmp", "fcmp", "trunc", "zext", "sext",
        "bitcast", "sitofp", "uitofp", "fptosi", "fptoui", "inttoptr",
        "ptrtoint", "getelementptr", "extractelement", "insertelement",
        "shufflevector", "extractvalue", "insertvalue", "freeze"};
    if (kPureOps.count(op)) return true;
    if (op == "call") {
        const std::string target = remat_call_target(instr);
        return !target.empty() && remat_cloneable_call(target);
    }
    return false;
}

bool remat_parse_assign(const std::string& code, std::string* lhs,
                        std::string* instr) {
    const size_t eq = code.find(" = ");
    if (eq == std::string::npos) {
        lhs->clear();
        *instr = code;
        return false;
    }
    *lhs = trim(code.substr(0, eq));
    *instr = trim(code.substr(eq + 3));
    return !lhs->empty() && (*lhs)[0] == '%';
}

bool remat_is_label(const std::string& code) {
    return code.size() > 1 && code.back() == ':' &&
           code.find('=') == std::string::npos;
}

bool remat_is_terminator(const std::string& instr) {
    return instr.rfind("br ", 0) == 0 || instr == "br" ||
           instr.rfind("switch ", 0) == 0 || instr.rfind("ret", 0) == 0 ||
           instr.rfind("unreachable", 0) == 0;
}

std::vector<std::string> remat_label_targets(const std::string& code) {
    std::vector<std::string> out;
    size_t pos = 0;
    while ((pos = code.find("label", pos)) != std::string::npos) {
        size_t i = pos + 5;
        while (i < code.size() && code[i] == ' ') ++i;
        if (i < code.size() && code[i] == '%') {
            size_t j = i + 1;
            while (j < code.size() &&
                   (std::isalnum(static_cast<unsigned char>(code[j])) ||
                    code[j] == '_' || code[j] == '.' || code[j] == '-'))
                ++j;
            if (j > i + 1) out.push_back(code.substr(i + 1, j - i - 1));
            pos = j;
        } else {
            pos += 5;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Pressure-relief load sinking to single store consumers.
//
// A large straight-line initialization/copy block (for example 64+ values
// copied from a storage buffer into workgroup memory) as emitted by LLVM can
// contain every load before every store.  Without a machine scheduler the
// backend's linear-emission liveness then keeps every loaded value live until
// the store region and exceeds the 23-GPR budget even though each loaded value
// has exactly one store consumer.  When a first lowering attempt exceeds the
// budget, retry after sinking each such plain load (and its private constant
// GEP address chain) to immediately before its consuming store, but only when
// the load and store pointers are provably in disjoint address spaces
// (descriptor/global vs workgroup/shared) and no intervening instruction can
// clobber the loaded space or observe the reordering.  Relative order of all
// stores, atomics, barriers, calls and same-space memory operations is kept.
// Ordinary successful shaders are untouched and a retry that still exceeds
// the budget preserves the original loud 23-GPR reject.
// ---------------------------------------------------------------------------
std::string sink_store_consumed_loads(const std::string& ir) {
    enum class MemSpace { Unknown, Global, Shared };

    auto ptr_operand_after = [](const std::string& instr,
                                const std::string& kw) -> std::string {
        const std::string needle = " " + kw + " ";
        const size_t pos = instr.find(needle);
        if (pos == std::string::npos) return "";
        std::string tail = trim(instr.substr(pos + needle.size()));
        const size_t comma = tail.find(',');
        if (comma != std::string::npos) tail = trim(tail.substr(0, comma));
        if (tail.empty() || tail[0] != '%') return "";
        if (tail.find_first_of(" ()[]{}<>") != std::string::npos) return "";
        return tail;
    };

    std::istringstream is(ir);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(is, line)) lines.push_back(line);

    struct SDef {
        int line = -1;
        std::string block;
        std::string rhs;
    };

    std::vector<std::string> out;
    size_t i = 0;
    while (i < lines.size()) {
        if (remat_strip(lines[i]).rfind("define ", 0) != 0) {
            out.push_back(lines[i++]);
            continue;
        }
        const std::string header = lines[i++];
        std::vector<std::string> body;
        std::string close;
        while (i < lines.size()) {
            if (remat_strip(lines[i]) == "}") {
                close = lines[i++];
                break;
            }
            body.push_back(lines[i++]);
        }

        const int n = static_cast<int>(body.size());
        std::vector<std::string> code(n);
        std::vector<std::string> block_of(n);
        std::map<std::string, SDef> defs;
        std::map<std::string, std::vector<int>> uses;
        std::string cur_block;
        bool bad = false;
        for (int j = 0; j < n; ++j) {
            code[j] = remat_strip(body[j]);
            if (code[j].empty()) {
                block_of[j] = cur_block;
                continue;
            }
            if (remat_is_label(code[j])) {
                cur_block = remat_strip_pct(
                    trim(code[j].substr(0, code[j].size() - 1)));
                block_of[j] = cur_block;
                continue;
            }
            block_of[j] = cur_block;
            std::string lhs, instr;
            if (remat_parse_assign(code[j], &lhs, &instr)) {
                if (defs.count(lhs)) {
                    bad = true;
                    break;
                }
                defs[lhs] =
                    SDef{j, cur_block, instr};
            } else {
                instr = code[j];
            }
            for (const std::string& op : ssa_operands(instr))
                uses[op].push_back(j);
        }
        if (bad) {
            out.push_back(header);
            for (const std::string& b : body) out.push_back(b);
            if (!close.empty()) out.push_back(close);
            continue;
        }

        std::function<MemSpace(const std::string&, int)> infer_space =
            [&](const std::string& ptr, int depth) -> MemSpace {
            if (depth <= 0 || ptr.empty() || ptr[0] != '%')
                return MemSpace::Unknown;
            auto dit = defs.find(ptr);
            if (dit == defs.end()) return MemSpace::Unknown;
            const std::string& r = dit->second.rhs;
            if (r.rfind("call ptr @aurora.shared(", 0) == 0 ||
                r.rfind("call ptr @aurora.shared_ptr(", 0) == 0)
                return MemSpace::Shared;
            if (r.rfind("call ptr @aurora.buffer(", 0) == 0 ||
                r.rfind("call ptr @aurora.uniform_buffer(", 0) == 0 ||
                r.rfind("call ptr @aurora.buffer_array(", 0) == 0 ||
                r.rfind("call ptr @aurora.uniform_buffer_array(", 0) == 0)
                return MemSpace::Global;
            if (r.rfind("getelementptr", 0) == 0 ||
                r.rfind("bitcast", 0) == 0) {
                const std::string base = ptr_operand_after(r, "ptr");
                if (base.empty()) return MemSpace::Unknown;
                return infer_space(base, depth - 1);
            }
            return MemSpace::Unknown;
        };

        auto clobbers_space = [&](const std::string& c,
                                  MemSpace space) -> bool {
            if (c.empty() || remat_is_label(c)) return true;
            std::string lhs, instr;
            remat_parse_assign(c, &lhs, &instr);
            const std::vector<std::string> w = words(instr);
            if (w.empty()) return false;
            const std::string& op = w[0];
            if (op == "store") {
                if (instr.find("volatile") != std::string::npos ||
                    instr.find("atomic") != std::string::npos)
                    return true;
                const std::string p = ptr_operand_after(instr, "ptr");
                const MemSpace ss = infer_space(p, 12);
                return !(ss != MemSpace::Unknown && ss != space);
            }
            if (op == "load") {
                return instr.find("volatile") != std::string::npos ||
                       instr.find("atomic") != std::string::npos;
            }
            if (op == "atomicrmw" || op == "cmpxchg" || op == "fence" ||
                op == "va_arg")
                return true;
            if (op == "call") {
                const std::string target = remat_call_target(instr);
                if (target.empty()) return true;
                if (target == "@aurora.shared" ||
                    target == "@aurora.stage_in" ||
                    target == "@aurora.stage_out")
                    return false;
                return !(remat_pure_call(target) ||
                         remat_cloneable_call(target));
            }
            return !remat_cloneable(instr);
        };

        struct Move {
            std::vector<int> src_lines;
            int insert_before = -1;
        };
        std::vector<Move> moves;
        std::set<int> removed;

        for (const auto& kv : defs) {
            const std::string& load_name = kv.first;
            const SDef& ld = kv.second;
            if (ld.rhs.rfind("load ", 0) != 0 ||
                ld.rhs.find("volatile") != std::string::npos ||
                ld.rhs.find("atomic") != std::string::npos)
                continue;
            const std::string load_ptr = ptr_operand_after(ld.rhs, "ptr");
            if (load_ptr.empty()) continue;
            const MemSpace lspace = infer_space(load_ptr, 12);
            if (lspace == MemSpace::Unknown) continue;

            auto luit = uses.find(load_name);
            if (luit == uses.end() || luit->second.size() != 1) continue;
            const int ul = luit->second[0];
            if (ul <= ld.line || ul >= n) continue;
            if (block_of[ul] != ld.block) continue;
            const std::string& ucode = code[ul];
            if (ucode.rfind("store ", 0) != 0 ||
                ucode.find("volatile") != std::string::npos ||
                ucode.find("atomic") != std::string::npos)
                continue;
            const std::vector<std::string> uparts =
                split_top(trim(ucode.substr(6)), ',');
            if (uparts.size() < 2) continue;
            const std::string& vpart = uparts[0];
            const size_t vsp = vpart.rfind(' ');
            if (vsp == std::string::npos) continue;
            if (trim(vpart.substr(vsp + 1)) != load_name) continue;
            const std::string& ppart = uparts[1];
            if (ppart.rfind("ptr ", 0) != 0) continue;
            const std::string store_ptr = trim(ppart.substr(4));
            if (store_ptr.empty() || store_ptr[0] != '%' ||
                store_ptr.find_first_of(" ()[]{}<>") != std::string::npos)
                continue;
            const MemSpace sspace = infer_space(store_ptr, 12);
            if (sspace == MemSpace::Unknown || sspace == lspace) continue;

            bool safe = true;
            for (int li = ld.line + 1; li < ul; ++li) {
                if (block_of[li] != ld.block) {
                    safe = false;
                    break;
                }
                if (clobbers_space(code[li], lspace)) {
                    safe = false;
                    break;
                }
            }
            if (!safe) continue;

            // Collect the private constant-offset GEP chain feeding the load
            // so the address computations die with the sunk load.
            std::vector<int> chain_lines;
            std::set<int> move_set;
            std::set<std::string> chain_names;
            move_set.insert(ld.line);
            std::string p = load_ptr;
            bool chain_ok = true;
            for (int depth = 0; depth < 8; ++depth) {
                if (p.empty() || p[0] != '%') {
                    chain_ok = false;
                    break;
                }
                if (chain_names.count(p)) {
                    chain_ok = false;
                    break;
                }
                auto dit = defs.find(p);
                if (dit == defs.end()) break;
                const SDef& d = dit->second;
                if (d.block != ld.block || d.line >= ld.line) break;
                if (d.rhs.rfind("getelementptr", 0) != 0) break;
                chain_names.insert(p);
                chain_lines.push_back(d.line);
                move_set.insert(d.line);
                const std::string base = ptr_operand_after(d.rhs, "ptr");
                if (base.empty()) {
                    chain_ok = false;
                    break;
                }
                p = base;
            }
            if (!chain_ok) continue;

            bool private_ok = true;
            for (const std::string& n : chain_names) {
                auto nu = uses.find(n);
                if (nu == uses.end() || nu->second.empty()) {
                    private_ok = false;
                    break;
                }
                for (int uline : nu->second) {
                    if (!move_set.count(uline)) {
                        private_ok = false;
                        break;
                    }
                }
                if (!private_ok) break;
            }
            if (!private_ok) continue;

            bool disjoint = true;
            for (int sl : move_set) {
                if (removed.count(sl)) {
                    disjoint = false;
                    break;
                }
            }
            if (!disjoint) continue;

            Move mv;
            mv.src_lines.assign(chain_lines.begin(), chain_lines.end());
            mv.src_lines.push_back(ld.line);
            std::sort(mv.src_lines.begin(), mv.src_lines.end());
            mv.insert_before = ul;
            for (int sl : mv.src_lines) removed.insert(sl);
            moves.push_back(std::move(mv));
        }

        std::vector<std::string> new_body;
        for (int j = 0; j < n; ++j) {
            for (const Move& mv : moves) {
                if (mv.insert_before != j) continue;
                for (int sl : mv.src_lines) new_body.push_back(body[sl]);
            }
            if (removed.count(j)) continue;
            new_body.push_back(body[j]);
        }
        out.push_back(header);
        for (const std::string& b : new_body) out.push_back(b);
        if (!close.empty()) out.push_back(close);
    }

    std::ostringstream os;
    for (const std::string& l : out) os << l << "\n";
    return os.str();
}

std::string rematerialize_cross_block_loads(const std::string& ir) {
    std::istringstream is(ir);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(is, line)) lines.push_back(line);

    std::vector<std::string> out;
    bool changed_any = false;
    size_t i = 0;
    while (i < lines.size()) {
        if (remat_strip(lines[i]).rfind("define ", 0) != 0) {
            out.push_back(lines[i++]);
            continue;
        }
        const std::string header = lines[i++];
        std::vector<std::string> body;
        std::string close;
        while (i < lines.size()) {
            if (remat_strip(lines[i]) == "}") {
                close = lines[i++];
                break;
            }
            body.push_back(lines[i++]);
        }

        const size_t n = body.size();
        std::vector<std::string> code(n);
        std::vector<std::string> block_of(n);
        std::vector<std::string> lhs_of(n);
        std::vector<std::string> instr_of(n);
        std::vector<std::string> lhs_no_pct(n);
        std::vector<std::string> block_order;
        std::map<std::string, std::vector<int>> block_lines;
        bool bad = false;
        std::string cur_block;
        for (size_t j = 0; j < n; ++j) {
            code[j] = remat_strip(body[j]);
            if (code[j].empty()) {
                block_of[j] = cur_block;
                continue;
            }
            if (remat_is_label(code[j])) {
                cur_block = remat_strip_pct(
                    trim(code[j].substr(0, code[j].size() - 1)));
                if (!block_lines.count(cur_block)) {
                    block_order.push_back(cur_block);
                }
                block_of[j] = cur_block;
                block_lines[cur_block].push_back(static_cast<int>(j));
                continue;
            }
            block_of[j] = cur_block;
            block_lines[cur_block].push_back(static_cast<int>(j));
            std::string lhs, instr;
            if (remat_parse_assign(code[j], &lhs, &instr)) {
                lhs_of[j] = lhs;
                lhs_no_pct[j] = remat_strip_pct(lhs);
                instr_of[j] = instr;
            } else {
                instr_of[j] = code[j];
            }
        }
        if (bad || block_order.empty()) {
            out.push_back(header);
            for (const auto& b : body) out.push_back(b);
            if (!close.empty()) out.push_back(close);
            continue;
        }

        std::map<std::string, int> def_line;
        std::map<std::string, std::vector<int>> uses;
        for (size_t j = 0; j < n; ++j) {
            if (!lhs_no_pct[j].empty()) {
                if (def_line.count(lhs_no_pct[j])) {
                    bad = true;
                    break;
                }
                def_line[lhs_no_pct[j]] = static_cast<int>(j);
            }
            for (const std::string& op : ssa_operands(instr_of[j])) {
                // terminator target labels are not SSA values, but keeping
                // them in `uses` is harmless because only definition names
                // are queried.
                uses[remat_strip_pct(op)].push_back(static_cast<int>(j));
            }
        }
        if (bad) {
            out.push_back(header);
            for (const auto& b : body) out.push_back(b);
            if (!close.empty()) out.push_back(close);
            continue;
        }

        // CFG edges.
        std::map<std::string, std::set<std::string>> succ, pred;
        for (const std::string& b : block_order) {
            auto bit = block_lines.find(b);
            if (bit == block_lines.end()) continue;
            for (auto rit = bit->second.rbegin(); rit != bit->second.rend();
                 ++rit) {
                const int li = *rit;
                if (li < 0 || li >= static_cast<int>(n)) continue;
                if (remat_is_terminator(instr_of[li])) {
                    for (const std::string& t :
                         remat_label_targets(code[li])) {
                        if (!block_lines.count(t)) continue;
                        succ[b].insert(t);
                        pred[t].insert(b);
                    }
                    break;
                }
            }
        }
        std::map<std::string, bool> reachable;
        for (const std::string& b : block_order) reachable[b] = false;
        {
            std::vector<std::string> work{block_order.front()};
            reachable[block_order.front()] = true;
            while (!work.empty()) {
                const std::string b = work.back();
                work.pop_back();
                auto sit = succ.find(b);
                if (sit == succ.end()) continue;
                for (const std::string& s : sit->second) {
                    if (reachable[s]) continue;
                    reachable[s] = true;
                    work.push_back(s);
                }
            }
        }
        std::map<std::string, std::set<std::string>> dom;
        {
            std::set<std::string> all;
            for (const std::string& b : block_order)
                if (reachable[b]) all.insert(b);
            for (const std::string& b : block_order)
                if (reachable[b]) dom[b] = all;
            dom[block_order.front()] = {block_order.front()};
            bool changed = true;
            while (changed) {
                changed = false;
                for (const std::string& b : block_order) {
                    if (!reachable[b] || b == block_order.front()) continue;
                    std::set<std::string> d;
                    bool first = true;
                    auto pit = pred.find(b);
                    if (pit != pred.end()) {
                        for (const std::string& p : pit->second) {
                            if (!reachable[p]) continue;
                            if (first) {
                                d = dom[p];
                                first = false;
                            } else {
                                std::set<std::string> inter;
                                for (const std::string& x : d)
                                    if (dom[p].count(x)) inter.insert(x);
                                d.swap(inter);
                            }
                        }
                    }
                    if (first) d.clear();
                    d.insert(b);
                    if (d != dom[b]) {
                        dom[b] = d;
                        changed = true;
                    }
                }
            }
        }
        auto fwd_reach = [&](const std::string& start) {
            std::set<std::string> seen;
            std::vector<std::string> work{start};
            seen.insert(start);
            while (!work.empty()) {
                const std::string b = work.back();
                work.pop_back();
                auto sit = succ.find(b);
                if (sit == succ.end()) continue;
                for (const std::string& s : sit->second) {
                    if (seen.insert(s).second) work.push_back(s);
                }
            }
            return seen;
        };
        auto rev_reach = [&](const std::string& start) {
            std::set<std::string> seen;
            std::vector<std::string> work{start};
            seen.insert(start);
            while (!work.empty()) {
                const std::string b = work.back();
                work.pop_back();
                auto pit = pred.find(b);
                if (pit == pred.end()) continue;
                for (const std::string& p : pit->second) {
                    if (seen.insert(p).second) work.push_back(p);
                }
            }
            return seen;
        };
        std::vector<bool> line_clobber(n, false);
        for (size_t j = 0; j < n; ++j)
            if (!code[j].empty() && !remat_is_label(code[j]))
                line_clobber[j] = remat_is_clobber(code[j]);

        struct Cand {
            int load_line = -1;
            std::string root;
            std::set<int> chain;
            std::vector<int> use_lines;
            std::set<int> use_blocks;  // block indices via block_order index
            std::map<int, std::vector<int>> block_uses;
        };
        std::vector<Cand> cands;

        for (const auto& kv : def_line) {
            const int li = kv.second;
            if (li < 0 || li >= static_cast<int>(n)) continue;
            const std::string& lhs = lhs_no_pct[li];
            const std::string& instr = instr_of[li];
            const std::vector<std::string> w = words(instr);
            if (w.empty() || w[0] != "load") continue;
            if (instr.find("volatile") != std::string::npos ||
                instr.find("atomic") != std::string::npos ||
                instr.find('<') != std::string::npos)
                continue;
            const std::string def_block = block_of[li];
            if (!reachable[def_block]) continue;
            auto uit = uses.find(lhs);
            if (uit == uses.end() || uit->second.empty()) continue;

            Cand cand;
            cand.load_line = li;
            cand.root = lhs;
            bool ok = true;
            for (int ul : uit->second) {
                if (ul < 0 || ul >= static_cast<int>(n)) {
                    ok = false;
                    break;
                }
                std::string ulhs, uinstr;
                const bool has_lhs = remat_parse_assign(code[ul], &ulhs, &uinstr);
                if (!has_lhs) uinstr = code[ul];
                const std::vector<std::string> uw = words(uinstr);
                if (uw.empty() || uw[0] == "phi" ||
                    remat_is_terminator(uinstr)) {
                    ok = false;
                    break;
                }
                const std::string ub = block_of[ul];
                if (ub == def_block || !reachable[ub] ||
                    !dom[ub].count(def_block)) {
                    ok = false;
                    break;
                }
                cand.use_lines.push_back(ul);
                cand.block_uses[static_cast<int>(
                    std::find(block_order.begin(), block_order.end(), ub) -
                    block_order.begin())]
                    .push_back(ul);
            }
            if (!ok || cand.use_lines.empty()) continue;

            // No memory clobber on any path from the load to a use block.
            const auto fwd = fwd_reach(def_block);
            for (const auto& bu : cand.block_uses) {
                const int bi = bu.first;
                if (bi < 0 || bi >= static_cast<int>(block_order.size())) {
                    ok = false;
                    break;
                }
                const std::string& ub = block_order[static_cast<size_t>(bi)];
                const auto rev = rev_reach(ub);
                for (const std::string& b : block_order) {
                    if (!fwd.count(b) || !rev.count(b)) continue;
                    auto blit = block_lines.find(b);
                    if (blit == block_lines.end()) continue;
                    for (int bl : blit->second) {
                        if (bl >= 0 && bl < static_cast<int>(n) &&
                            line_clobber[static_cast<size_t>(bl)]) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;
                }
                if (!ok) break;
            }
            if (!ok) continue;

            // Collect the self-contained address/value chain feeding the load.
            // All SSA operands must be defined inside the cloned chain so
            // replaying it at a dominated use block needs no external state.
            cand.chain.insert(li);
            std::function<bool(int)> include_line = [&](int dl) -> bool {
                if (cand.chain.count(dl)) return true;
                if (dl < 0 || dl >= static_cast<int>(n)) return false;
                if (lhs_no_pct[dl].empty()) return false;
                const std::string& dinst = instr_of[dl];
                if (dinst.rfind("load ", 0) == 0) return false;
                if (!remat_cloneable(dinst)) return false;
                if (cand.chain.size() >= 40) return false;
                cand.chain.insert(dl);
                for (const std::string& op : ssa_operands(dinst)) {
                    const std::string name = remat_strip_pct(op);
                    auto dit = def_line.find(name);
                    if (dit == def_line.end()) return false;
                    if (dit->second == dl) return false;
                    if (!include_line(dit->second)) return false;
                }
                return true;
            };
            for (const std::string& op : ssa_operands(instr)) {
                const std::string name = remat_strip_pct(op);
                auto dit = def_line.find(name);
                if (dit == def_line.end()) {
                    ok = false;
                    break;
                }
                if (!include_line(dit->second)) {
                    ok = false;
                    break;
                }
            }
            if (!ok || cand.chain.size() > 40) continue;
            // Topological order of the chain definitions (stable by line).
            const std::vector<int> nodes(cand.chain.begin(), cand.chain.end());
            std::map<int, std::set<int>> deps, rdeps;
            for (int node : nodes) {
                for (const std::string& op : ssa_operands(instr_of[node])) {
                    auto dit = def_line.find(remat_strip_pct(op));
                    if (dit == def_line.end() ||
                        !cand.chain.count(dit->second))
                        continue;
                    if (dit->second == node) {
                        ok = false;
                        break;
                    }
                    deps[node].insert(dit->second);
                    rdeps[dit->second].insert(node);
                }
                if (!ok) break;
            }
            if (!ok) continue;
            std::set<int> ready;
            for (int node : nodes)
                if (deps[node].empty()) ready.insert(node);
            std::vector<int> order;
            while (!ready.empty()) {
                const int node = *ready.begin();
                ready.erase(ready.begin());
                order.push_back(node);
                for (int dep : rdeps[node]) {
                    deps[dep].erase(node);
                    if (deps[dep].empty()) ready.insert(dep);
                }
            }
            if (order.size() != nodes.size()) continue;
            cands.push_back(std::move(cand));
        }
        // Stable candidate order.
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) {
                      return a.load_line < b.load_line;
                  });

        if (cands.empty()) {
            out.push_back(header);
            for (const auto& b : body) out.push_back(b);
            if (!close.empty()) out.push_back(close);
            continue;
        }

        changed_any = true;
        std::vector<std::string> body_work = body;
        std::map<int, std::vector<std::string>> insert_before;
        std::set<int> removable;
        std::set<int> protected_lines;
        std::set<std::string> all_names;
        for (const auto& kv : def_line) all_names.insert(kv.first);
        int clone_serial = 0;

        for (const Cand& cand : cands) {
            // Rebuild topological order (same as validation pass).
            const std::vector<int> all_nodes(cand.chain.begin(),
                                             cand.chain.end());
            std::map<int, std::set<int>> deps, rdeps;
            for (int node : all_nodes) {
                for (const std::string& op : ssa_operands(instr_of[node])) {
                    auto dit = def_line.find(remat_strip_pct(op));
                    if (dit == def_line.end() ||
                        !cand.chain.count(dit->second))
                        continue;
                    if (dit->second != node) {
                        deps[node].insert(dit->second);
                        rdeps[dit->second].insert(node);
                    }
                }
            }
            std::set<int> ready;
            for (int node : all_nodes)
                if (deps[node].empty()) ready.insert(node);
            std::vector<int> order;
            while (!ready.empty()) {
                const int node = *ready.begin();
                ready.erase(ready.begin());
                order.push_back(node);
                for (int dep : rdeps[node]) {
                    deps[dep].erase(node);
                    if (deps[dep].empty()) ready.insert(dep);
                }
            }
            for (int node : order) removable.insert(node);
            for (int ul : cand.use_lines) protected_lines.insert(ul);

            for (const auto& bu : cand.block_uses) {
                std::string prefix;
                while (true) {
                    prefix = "__aurora_remat" +
                             std::to_string(clone_serial++) + "_";
                    bool clash = false;
                    for (int node : order) {
                        if (all_names.count(prefix + lhs_no_pct[node])) {
                            clash = true;
                            break;
                        }
                    }
                    if (!clash) break;
                }
                std::map<std::string, std::string> rename;
                for (int node : order) {
                    const std::string oldn = lhs_no_pct[node];
                    const std::string newn = prefix + oldn;
                    rename[oldn] = newn;
                    all_names.insert(newn);
                }
                std::vector<std::string> cloned;
                for (int node : order) {
                    std::string nl = body[node];
                    for (const auto& r : rename)
                        nl = remat_replace_token(nl, r.first, r.second);
                    cloned.push_back(nl);
                }
                int earliest = -1;
                for (int ul : bu.second)
                    if (earliest < 0 || ul < earliest) earliest = ul;
                if (earliest >= 0) {
                    auto& dest = insert_before[earliest];
                    dest.insert(dest.end(), cloned.begin(), cloned.end());
                }
                const std::string new_root = rename[cand.root];
                for (int ul : bu.second)
                    body_work[ul] = remat_replace_token(
                        body_work[ul], cand.root, new_root);
            }
        }
        for (int pl : protected_lines) removable.erase(pl);

        // Dead-code-eliminate the original cloned-from chain once all uses
        // have been redirected to the cloned copies.
        std::vector<bool> removed(n, false);
        std::vector<std::vector<std::string>> line_ops(n);
        for (size_t j = 0; j < n; ++j) {
            if (code[j].empty() || remat_is_label(code[j])) continue;
            std::string lhs, instr;
            if (!remat_parse_assign(remat_strip(body_work[j]), &lhs, &instr))
                instr = remat_strip(body_work[j]);
            for (const std::string& op : ssa_operands(instr))
                line_ops[j].push_back(remat_strip_pct(op));
        }
        bool dce_changed = true;
        while (dce_changed) {
            dce_changed = false;
            for (int li : removable) {
                if (li < 0 || li >= static_cast<int>(n) || removed[li])
                    continue;
                if (lhs_no_pct[li].empty()) continue;
                bool used = false;
                for (size_t j = 0; j < n && !used; ++j) {
                    if (removed[j] || static_cast<int>(j) == li) continue;
                    for (const std::string& op : line_ops[j]) {
                        if (op == lhs_no_pct[li]) {
                            used = true;
                            break;
                        }
                    }
                }
                if (!used) {
                    removed[li] = true;
                    dce_changed = true;
                }
            }
        }

        out.push_back(header);
        for (size_t j = 0; j < n; ++j) {
            auto iit = insert_before.find(static_cast<int>(j));
            if (iit != insert_before.end()) {
                for (const std::string& cl : iit->second)
                    out.push_back(cl);
            }
            if (!removed[j]) out.push_back(body_work[j]);
        }
        if (!close.empty()) out.push_back(close);
    }
    if (!changed_any) return ir;
    std::ostringstream os;
    for (const std::string& l : out) os << l << "\n";
    return os.str();
}

}  // namespace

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
    if (value_limit_ == kNormalValueEnd && pressure_relief_) {
        joined = sink_store_consumed_loads(joined);
        joined = rematerialize_cross_block_loads(joined);
    }
    if (value_limit_ == kNormalValueEnd) {
        joined = sink_stage_in_loads(joined);
        joined = fold_packed_half_extracts(joined);
        joined = schedule_straight_line_blocks(joined);
        joined = scalarize_pressure_vector_stores(joined);
    }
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

}  // namespace ir_detail
}  // namespace llvm_backend
}  // namespace aurora

namespace aurora {
namespace llvm_backend {

BackendResult llvm_ir_to_aisa(const std::string& ir,
                              const CompileOptions& options,
                              const GraphicsInfo& graphics,
                              uint32_t smem_bytes) {
    BackendResult out;
    std::string error;
    ir_detail::Backend b(options, graphics, smem_bytes, &error);
    if (!b.run(ir, &out.code, &out.listing)) {
        const std::string first_error =
            error.empty() ? "LLVM backend failed" : error;
        // Only the normal 23-GPR pool gets a pressure-relief retry; genuinely
        // over-budget shaders still reject loudly with the original diagnostic.
        if (first_error.find("23 GPR SSA budget") != std::string::npos) {
            std::string retry_error;
            std::vector<uint64_t> retry_code;
            std::string retry_listing;
            ir_detail::Backend b2(options, graphics, smem_bytes, &retry_error,
                                  /*pressure_relief=*/true);
            if (b2.run(ir, &retry_code, &retry_listing)) {
                out.code = std::move(retry_code);
                out.listing = std::move(retry_listing);
                out.ok = true;
                return out;
            }
        }
        out.error = first_error;
        return out;
    }
    out.ok = true;
    return out;
}

}  // namespace llvm_backend
}  // namespace aurora
