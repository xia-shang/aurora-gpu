// AISA v1 encoding/decoding for the Aurora Vulkan software stack.
//
// This is a C++17 port of the field layout and opcode numbering defined by
// `sw/aurora_asm/isa.py` (the single source of truth).  It implements the
// instruction classes the Vulkan compiler emits and the RefBackend executes:
// ALU, FP, MEM, CTRL, MISC, class-5 TEX/TLD and class-6 MMA.  The remaining
// class-5/class-6 encodings and SYS decode/disassemble but fault.
//
// The encoder is used by the SPIR-V compiler; the decoder is used by the
// reference backend.  `tests/test_aisa.cpp` cross-checks words against the
// Python assembler so the two cannot drift silently (class-5 TEX/TLD, which
// the Python assembler cannot emit, are round-tripped in C++ instead).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace aurora {
namespace aisa {

constexpr int NUM_LANES = 32;
constexpr int NUM_GPRS = 32;
constexpr int NUM_UNIFORM_REGS = 16;
constexpr int NUM_PREDICATES = 8;

// Instruction classes (`cls`, bits 63:60).
enum Class : uint8_t {
    CLS_ALU = 0,
    CLS_FP = 1,
    CLS_MEM = 2,
    CLS_CTRL = 3,
    CLS_MISC = 4,
    CLS_TEX = 5,
    CLS_MMA = 6,
    CLS_SYS = 7,
};

// `typ` field encodings.
enum Typ : uint8_t {
    TYP_U8 = 0,
    TYP_S8 = 1,
    TYP_U16 = 2,
    TYP_S16 = 3,
    TYP_U32 = 4,
    TYP_S32 = 5,
    TYP_U64 = 6,
    TYP_128 = 7,
    TYP_F32 = 0,
    TYP_F16 = 1,
};

// Opcodes.  Names match `sw/aurora_asm/isa.py`.
namespace alu {
enum : uint8_t {
    IADD = 0,
    ISUB = 1,
    IMUL = 2,
    IMAD = 3,
    AND = 4,
    OR = 5,
    XOR = 6,
    SHL = 7,
    SHR = 8,
    SAR = 9,
    SETP_EQ = 10,
    SETP_LT = 11,
    SETP_LE = 12,
    SETP_GT = 13,
    SETP_NE = 14,
    SETP_GE = 15,
    MIN = 16,
    MAX = 17,
    IABS = 18,
    POPC = 19,
    CLZ = 20,
    BREV = 21,
    SEXT = 22,
    SHF = 23,
    LOP3 = 24,
    IMAD_WIDE = 25,
    IADD64 = 26,
    ISUB64 = 27,
    SETP_EQ64 = 28,
    NOT = 29,
    BMSK = 30,
    NOP = 31,
};
}  // namespace alu

namespace fp {
enum : uint8_t {
    FADD = 0,
    FSUB = 1,
    FMUL = 2,
    FFMA = 3,
    FMIN = 4,
    FMAX = 5,
    FDIV = 6,
    FSQRT = 7,
    F2I_S32 = 8,
    F2I_U32 = 9,
    I2F_S32 = 10,
    I2F_U32 = 11,
    F2F_F16 = 12,
    F2F_F32 = 13,
    FSETP_LT = 14,
    FSETP_LE = 15,
    FSETP_GT = 16,
    FSETP_EQ = 17,
    FSETP_NE = 18,
    FSETP_GE = 19,
    FRCP = 20,
    FRSQ = 21,
    FSEL = 22,
    FABS = 23,
    FNEG = 24,
    F2F_BF16 = 25,
    F2I64 = 26,
    I2F64 = 27,
    FCHK = 28,
    FLO = 29,
    FADD_F16 = 30,
    FMUL_F16 = 31,
};
}  // namespace fp

namespace mem {
enum : uint8_t {
    LDG = 0,
    STG = 1,
    LD = 2,
    ST = 3,
    LDS = 4,
    STS = 5,
    LDC = 6,
    LDGSTS = 7,
    PREFETCH = 8,
    CCTL = 9,
    RED = 10,
    ATOM = 11,
    ATOMS = 12,
    LDG_128 = 13,
    LDSM = 14,
    STG_128 = 15,
    LDL = 16,
    STL = 17,
    LDS64 = 18,
    STS64 = 19,
};
}  // namespace mem

// Atomic RMW selector (imm18[2:0] of ATOM/ATOMS/RED), shared with the
// assembler, reference emulator and RTL.
namespace atom {
enum : uint8_t {
    ADD = 0,
    MIN = 1,
    MAX = 2,
    AND = 3,
    OR = 4,
    XOR = 5,
    EXCH = 6,
    CAS = 7,
};
}  // namespace atom

namespace ctrl {
enum : uint8_t {
    BRA = 0,
    BRA_P = 1,
    JMP = 2,
    EXIT = 3,
    BAR_SYNC = 4,
    BAR_ARRIVE = 5,
    MEMBAR = 6,
    TRAP = 7,
    YIELD = 8,
    KILL = 9,
    BSSY = 10,
    BSYNC = 11,
    BREAK = 12,
    NOP = 13,
    JMP_IND = 14,
    CALL = 15,
    PBREAK = 16,
};
}  // namespace ctrl

namespace misc {
enum : uint8_t {
    MOV = 0,
    S2R = 1,
    S2UR = 2,
    VOTE_ALL = 3,
    VOTE_ANY = 4,
    VOTE_BALLOT = 5,
    SHFL_IDX = 6,
    SHFL_UP = 7,
    SHFL_DOWN = 8,
    SHFL_XOR = 9,
    PRMT = 10,
    R2P = 11,
    P2R = 12,
    CS2R = 13,
    MOV_U = 14,
    S2R64 = 15,
    // AISA v2 subgroup/warp ops (docs/16-aisa-v2.md §4.5/§9.8).
    BALLOT_SYNC = 18,
    MATCH_ANY = 19,
    REDUX = 22,
};
}  // namespace misc

// REDUX selector values (imm18[2:0], docs/16-aisa-v2.md §4.5).
namespace redux {
enum : uint8_t {
    ADD = 0,
    MIN = 1,
    MAX = 2,
    AND = 3,
    OR = 4,
    XOR = 5,
};
}

// Class-6 MMA ops.  The M16N8K16 fragment ABI and semantics are defined by
// docs/mma.md and sw/aurora_asm/mma.py (the golden model).
namespace mma {
enum : uint8_t {
    M16N8K16 = 0,      // INT8 A/B -> INT32 C/D
    M16N8K16_F16 = 1,  // FP16 A/B -> FP32 C/D
};
}  // namespace mma

// Class-7 (SYS) AISA v2-C 64-bit integer ALU slice (docs/16 §9.9).
// Opcodes match sw/aurora_asm/isa.py and hw/src/main/scala/aurora/ISA.scala.
namespace sys {
enum : uint8_t {
    LEA64 = 4,
    AND64 = 21,
    OR64 = 22,
    XOR64 = 23,
    SHL64 = 24,
    SHR64 = 25,
    SAR64 = 26,
    SETP64 = 27,
    SEL64 = 28,
    EXT64 = 29,
    MOV64 = 30,
    // Class-7 op 31: wide-binary group selected by rc[3:0]; rc[4] selects
    // the signed-18-bit immediate form (Register form imm18 must be zero).
    WIDE64 = 31,
};
// SETP64 imm18[2:0] relation selector.
enum : uint8_t {
    CMP_NE = 0,
    CMP_LT = 1,
    CMP_LE = 2,
    CMP_GT = 3,
    CMP_GE = 4,
};
// EXT64 imm18[2:0] conversion/unary selector.
enum : uint8_t {
    EXT_SEXT = 0,
    EXT_ZEXT = 1,
    EXT_NEG = 2,
    EXT_NOT = 3,
};
// WIDE64 rc[3:0] sub-operation selector and rc[4] immediate flag.
enum : uint8_t {
    WIDE_MUL = 0,
    WIDE_DIV = 1,
    WIDE_REM = 2,
    WIDE_MIN = 3,
    WIDE_MAX = 4,
    WIDE_IMM_BIT = 0x10,
};
}  // namespace sys

// Class-5 texture ops (`docs/01-isa.md` §9).  Only TEX (filtered 2D sample)
// and TLD (unfiltered 2D texel fetch) are executable by the RefBackend; the
// remaining encodings decode and disassemble but fault.  Register convention:
//   ra/ra+1 = (u,v) as F32 bits (TEX) or integer x/y (TLD)
//   ra+7    = additive coordinate operand (array layer, volume W/z or
//             signed multisampled sample index for sampler2DMS TLD)
//   cube TLD uses additive ra+6 (direction z / signed flattened face layer)
//   and ra+2 selector 0..3 (direction gather) or 4 (integer (u,v,layer) fetch)
//   rb      = 32-bit descriptor offset in the constant bank
//   rd..rd+3 = RGBA as F32 bits (or raw integer words for integer formats)
namespace tex {
enum : uint8_t {
    TEX = 0,       // filtered 2D sample (nearest/linear per descriptor)
    TXL = 1,       // sample with explicit LOD
    TXB = 2,       // sample with bias
    TLD = 3,       // texel fetch (integer coords, no filter); optional imm18
                   // bit5+reg names a per-lane signed i32 mip Lod
    TXQ = 4,       // query size/levels
    TEX_1D = 5,    // 1-D sample
    TEX_GRAD = 6,  // sample with gradients
    SUQ = 7,       // surface query
    TXG = 8,       // gather 4 texels
    TEX_CUBE = 9,  // cube-map sample
};
}  // namespace tex

// Special register numbers (`S2R` immediate).
enum SpecialReg : uint32_t {
    SR_LANEID = 0,
    SR_WARPGID = 1,
    SR_TID_X = 2,
    SR_TID_Y = 3,
    SR_TID_Z = 4,
    SR_CTAID_X = 5,
    SR_CTAID_Y = 6,
    SR_CTAID_Z = 7,
    SR_NTID_X = 8,
    SR_NTID_Y = 9,
    SR_NTID_Z = 10,
    SR_NCTAID_X = 11,
    SR_NCTAID_Y = 12,
    SR_NCTAID_Z = 13,
    SR_CLOCK_LO = 14,
    SR_CLOCK_HI = 15,
    SR_GRIDID = 16,
    SR_LANEMASK = 24,
    SR_VMCNT = 25,
};

constexpr uint32_t OP_IMM_FORM = 0x20;

struct Instr {
    uint8_t cls = 0;
    uint8_t op = 0;  // includes the immediate-form bit where applicable
    bool pe = false;
    bool pi = false;
    uint8_t pred = 0;
    bool rd_uni = false;
    uint8_t rd = 0;
    bool ra_uni = false;
    uint8_t ra = 0;
    bool rb_uni = false;
    uint8_t rb = 0;
    uint8_t rc = 0;
    uint32_t imm18 = 0;  // raw 18-bit payload
    uint8_t typ = 0;
    bool sat = false;
    bool abs_a = false;
    bool neg_a = false;
    bool abs_b = false;
    bool neg_b = false;

    uint64_t encode() const;
    static Instr decode(uint64_t word);

    bool imm_form() const { return (op & OP_IMM_FORM) != 0; }
    int32_t simm18() const { return sign_extend(imm18, 18); }
    uint8_t op_base() const { return op & 0x1F; }

    static int32_t sign_extend(uint32_t value, int bits);
    std::string disasm(uint64_t pc = 0) const;
};

// Convenience builders shared by the compiler and tests.  They set exactly the
// documented fields and nothing else (default typ is documented per helper).
Instr make_alu(uint8_t op, int rd, int ra, int rb, uint8_t typ = TYP_U32);
Instr make_alu_imm(uint8_t op, int rd, int ra, int32_t imm, uint8_t typ = TYP_U32);
Instr make_alu3(uint8_t op, int rd, int ra, int rb, int rc, uint8_t typ = TYP_U32);
Instr make_fp(uint8_t op, int rd, int ra, int rb);
Instr make_fp_uni(uint8_t op, int rd, int ra, int rb);
Instr make_fp1(uint8_t op, int rd, int ra);
Instr make_ldg(int rd, int ra, int32_t offset, uint8_t typ = TYP_U32);
Instr make_stg(int ra, int rb, int32_t offset, uint8_t typ = TYP_U32);
Instr make_lds(int rd, int ra, int32_t offset, uint8_t typ = TYP_U32);
Instr make_sts(int ra, int rb, int32_t offset, uint8_t typ = TYP_U32);
// Dedicated 64-bit shared-memory forms (opcodes 18/19).
Instr make_lds64(int rd, int ra, int32_t offset);
Instr make_sts64(int ra, int rb, int32_t offset);
Instr make_ldc(int rd, int32_t offset, uint8_t typ = TYP_U32);
Instr make_mov(int rd, int ra);
Instr make_mov_ur(int rd, int ur);
Instr make_mov_imm(int rd, int32_t imm);
Instr make_s2r(int rd, uint32_t sr);
Instr make_vote_all(int pred_dst, int pred_src);
Instr make_vote_any(int pred_dst, int pred_src);
Instr make_vote_ballot(int rd, int pred_src);
Instr make_shfl(uint8_t op, int rd, int ra, int rb);
Instr make_p2r(int rd, int pred_src);
Instr make_ballot_sync(int rd, int pred_src);
Instr make_match_any(int rd, int ra);
Instr make_redux(int ur_rd, int ra, uint8_t selector);
Instr make_branch(int delta_words);
Instr make_branch_pred(int pred, bool invert, int delta_words);
// AISA v2 structured divergence (docs/16-aisa-v2.md §4).  BSSY's target is the
// BSYNC that closes the region; PBREAK parks the lanes selected by the guard
// at that boundary.
Instr make_bssy(int delta_words);
Instr make_bsync();
Instr make_pbreak(int pred, bool invert);
Instr make_pbreak_all();
Instr make_exit();
Instr make_exit(int rd);
Instr make_kill();
Instr make_bar_sync();
Instr make_membar(uint32_t scope, uint32_t order = 0);
// Atomic RMW (`docs/01-isa.md` §6).  `selector` is an `aisa::atom` value.
// `typ` carries the width/signedness: 32-bit TYP_U32/TYP_S32 or 64-bit
// TYP_U64.  All eight selectors are supported for global ATOM/RED and shared
// ATOMS; for 64-bit MIN/MAX the memory `sat` bit selects signed `.S64`
// semantics (unsigned otherwise).  `rb` is the operand, `rc` the CAS compare
// value; ATOM/ATOMS return the pre-update word/pair in `rd`, RED writes no
// destination.
Instr make_red(int ra, int rb, int rc, uint8_t typ, uint8_t selector,
               bool sat = false);
Instr make_atom(int rd, int ra, int rb, int rc, uint8_t typ, uint8_t selector,
                bool sat = false);
Instr make_atoms(int rd, int ra, int rb, int rc, uint8_t typ, uint8_t selector,
                 bool sat = false);
Instr make_imad_wide(int rd, int ra, int rb, int rc);
Instr make_mma(uint8_t op, int rd, int ra, int rb, int rc);
Instr make_fsetp(uint8_t op, int pred, int ra, int rb);
// Class-7 AISA v2-C 64-bit integer ALU words.  Pair operands are aligned even
// GPR pairs (low word first); `make_sys_setp64` writes a predicate (`pred`
// names P0..P7, `typ` is 0 signed / 1 unsigned) and `make_sys_ext64` selects
// sign-extension when `sext` is true (imm18 selector 0/1).
Instr make_sys(uint8_t op, int rd, int ra, int rb, uint8_t typ = 0,
               uint32_t imm18 = 0);
Instr make_sys_setp64(uint8_t cmp_sel, int pred, int ra, int rb,
                      uint8_t typ = 0);
Instr make_sys_sel64(int rd, int ra, int rb, int pred);
Instr make_sys_ext64(bool sext, int rd, int ra);
Instr make_sys_mov64(int rd, int ra);
Instr make_sys_lea64(int rd, int ra, int rb);
// Class-7 op 31 wide-binary operations.  `kind` is aisa::sys::WIDE_*;
// `typ[0]` is 0 signed / 1 unsigned.  The _imm builders require a signed
// 18-bit immediate and encode rc[4]=1 with rb=0.
Instr make_sys_wide64(uint8_t kind, int rd, int ra, int rb,
                      uint8_t typ = 0);
Instr make_sys_wide64_imm(uint8_t kind, int rd, int ra, int32_t imm,
                          uint8_t typ = 0);
Instr make_sys_mul64(int rd, int ra, int rb, uint8_t typ = 0);
Instr make_sys_div64(int rd, int ra, int rb, uint8_t typ = 0);
Instr make_sys_rem64(int rd, int ra, int rb, uint8_t typ = 0);
Instr make_sys_min64(int rd, int ra, int rb, uint8_t typ = 0);
Instr make_sys_max64(int rd, int ra, int rb, uint8_t typ = 0);
Instr make_sys_neg64(int rd, int ra);
Instr make_sys_not64(int rd, int ra);
// Class-7 AND64/OR64/XOR64/SHL64/SHR64/SAR64 immediate forms (op bit 5).
Instr make_sys_imm(uint8_t op, int rd, int ra, int32_t imm);
// Class-5 texture instruction (TEX/TLD subset).  `make_tex` is the general
// builder; `make_tld` is the unfiltered texel-fetch convenience form.
Instr make_tex(uint8_t op, int rd, int ra, int rb, uint8_t typ = TYP_F32);
Instr make_tld(int rd, int ra, int rb);

// A tiny assembly emitter with labels and BRA patching, used by the SPIR-V
// compiler.  Instructions are 8 bytes so every instruction index is a legal
// branch target.
class Builder {
public:
    int label();
    void bind(int label_id);
    void emit(const Instr& instr);

    // Branch helpers resolve label ids at finish() time.
    void bra(int label_id);
    void bra_pred(int pred, bool invert, int label_id);
    void bssy(int label_id);
    void bsync();
    void pbreak(int pred, bool invert);
    void pbreak_all();
    void kill();
    const std::vector<uint64_t>& words() const { return words_; }
    // Resolves all pending label branches; returns false and sets error for
    // out-of-range branches or unbound labels.
    bool finish(std::string* error);
    int num_instructions() const { return static_cast<int>(words_.size()); }
    int label_pc(int label_id) const { return labels_.at(label_id); }

private:
    struct Patch {
        size_t index;
        int label_id;
    };
    std::vector<uint64_t> words_;
    std::vector<int> labels_;  // -1 until bound
    std::vector<Patch> patches_;
};

}  // namespace aisa
}  // namespace aurora
