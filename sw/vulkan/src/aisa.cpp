// AISA v1 encode/decode/builder implementation.  See include/aurora/aisa.hpp.
#include "aurora/aisa.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace aurora {
namespace aisa {

namespace {
constexpr int SHIFT_CLASS = 60;
constexpr int SHIFT_OP = 54;
constexpr int SHIFT_PE = 53;
constexpr int SHIFT_PI = 52;
constexpr int SHIFT_PRED = 49;
constexpr int SHIFT_RD_UNI = 48;
constexpr int SHIFT_RD = 43;
constexpr int SHIFT_RA_UNI = 42;
constexpr int SHIFT_RA = 37;
constexpr int SHIFT_RB_UNI = 36;
constexpr int SHIFT_RB = 31;
constexpr int SHIFT_RC = 26;
constexpr int SHIFT_IMM18 = 8;
constexpr int SHIFT_TYP = 5;
constexpr int SHIFT_SAT = 4;
constexpr int SHIFT_ABS_A = 3;
constexpr int SHIFT_NEG_A = 2;
constexpr int SHIFT_ABS_B = 1;
constexpr int SHIFT_NEG_B = 0;
}  // namespace

int32_t Instr::sign_extend(uint32_t value, int bits) {
    const uint32_t m = 1u << (bits - 1);
    value &= (1u << bits) - 1;
    return static_cast<int32_t>((value ^ m) - m);
}

uint64_t Instr::encode() const {
    uint64_t w = 0;
    w |= static_cast<uint64_t>(cls & 0xF) << SHIFT_CLASS;
    w |= static_cast<uint64_t>(op & 0x3F) << SHIFT_OP;
    if (pe) w |= 1ull << SHIFT_PE;
    if (pi) w |= 1ull << SHIFT_PI;
    w |= static_cast<uint64_t>(pred & 0x7) << SHIFT_PRED;
    if (rd_uni) w |= 1ull << SHIFT_RD_UNI;
    w |= static_cast<uint64_t>(rd & 0x1F) << SHIFT_RD;
    if (ra_uni) w |= 1ull << SHIFT_RA_UNI;
    w |= static_cast<uint64_t>(ra & 0x1F) << SHIFT_RA;
    if (rb_uni) w |= 1ull << SHIFT_RB_UNI;
    w |= static_cast<uint64_t>(rb & 0x1F) << SHIFT_RB;
    w |= static_cast<uint64_t>(rc & 0x1F) << SHIFT_RC;
    w |= static_cast<uint64_t>(imm18 & 0x3FFFF) << SHIFT_IMM18;
    w |= static_cast<uint64_t>(typ & 0x7) << SHIFT_TYP;
    if (sat) w |= 1ull << SHIFT_SAT;
    if (abs_a) w |= 1ull << SHIFT_ABS_A;
    if (neg_a) w |= 1ull << SHIFT_NEG_A;
    if (abs_b) w |= 1ull << SHIFT_ABS_B;
    if (neg_b) w |= 1ull << SHIFT_NEG_B;
    return w;
}

Instr Instr::decode(uint64_t w) {
    Instr i;
    i.cls = static_cast<uint8_t>((w >> SHIFT_CLASS) & 0xF);
    i.op = static_cast<uint8_t>((w >> SHIFT_OP) & 0x3F);
    i.pe = (w >> SHIFT_PE) & 1;
    i.pi = (w >> SHIFT_PI) & 1;
    i.pred = static_cast<uint8_t>((w >> SHIFT_PRED) & 0x7);
    i.rd_uni = (w >> SHIFT_RD_UNI) & 1;
    i.rd = static_cast<uint8_t>((w >> SHIFT_RD) & 0x1F);
    i.ra_uni = (w >> SHIFT_RA_UNI) & 1;
    i.ra = static_cast<uint8_t>((w >> SHIFT_RA) & 0x1F);
    i.rb_uni = (w >> SHIFT_RB_UNI) & 1;
    i.rb = static_cast<uint8_t>((w >> SHIFT_RB) & 0x1F);
    i.rc = static_cast<uint8_t>((w >> SHIFT_RC) & 0x1F);
    i.imm18 = static_cast<uint32_t>((w >> SHIFT_IMM18) & 0x3FFFF);
    i.typ = static_cast<uint8_t>((w >> SHIFT_TYP) & 0x7);
    i.sat = (w >> SHIFT_SAT) & 1;
    i.abs_a = (w >> SHIFT_ABS_A) & 1;
    i.neg_a = (w >> SHIFT_NEG_A) & 1;
    i.abs_b = (w >> SHIFT_ABS_B) & 1;
    i.neg_b = (w >> SHIFT_NEG_B) & 1;
    return i;
}

// ---------------------------------------------------------------------------
// Disassembly (diagnostics + tests; covers the emitted subset, falls back to
// .dword for the rest).
// ---------------------------------------------------------------------------

namespace {

const char* alu_name(uint8_t op) {
    static const char* n[] = {"IADD", "ISUB", "IMUL", "IMAD", "AND", "OR",
                              "XOR",  "SHL",  "SHR",  "SAR",  "SETP.EQ",
                              "SETP.LT", "SETP.LE", "SETP.GT", "SETP.NE",
                              "SETP.GE", "MIN", "MAX", "IABS", "POPC", "CLZ",
                              "BREV", "SEXT", "SHF", "LOP3", "IMAD.WIDE",
                              "IADD64", "ISUB64", "SETP.EQ64", "NOT", "BMSK",
                              "NOP"};
    return op < 32 ? n[op] : "?";
}

const char* fp_name(uint8_t op) {
    static const char* n[] = {"FADD", "FSUB", "FMUL", "FFMA", "FMIN", "FMAX",
                              "FDIV", "FSQRT", "F2I.S32", "F2I.U32", "I2F.S32",
                              "I2F.U32", "F2F.F16", "F2F.F32", "FSETP.LT",
                              "FSETP.LE", "FSETP.GT", "FSETP.EQ", "FSETP.NE",
                              "FSETP.GE", "FRCP", "FRSQ", "FSEL", "FABS",
                              "FNEG", "F2F.BF16", "F2I64", "I2F64", "FCHK",
                              "FLO", "FADD.F16", "FMUL.F16"};
    return op < 32 ? n[op] : "?";
}

const char* mem_name(uint8_t op) {
    static const char* n[] = {"LDG", "STG", "LD", "ST", "LDS", "STS", "LDC",
                              "LDGSTS", "PREFETCH", "CCTL", "RED", "ATOM",
                              "ATOMS", "LDG.128", "LDSM", "STG.128", "LDL",
                              "STL", "LDS.64", "STS.64"};
    return op < 20 ? n[op] : "?";
}

const char* mma_name(uint8_t op) {
    static const char* n[] = {"MMA.M16N8K16", "MMA.M16N8K16.F16",
                              "MMA.M16N8K8.TF32", "MMA.SYNC", "WMMA.LOAD",
                              "WMMA.STORE"};
    return op < 6 ? n[op] : "MMA.?";
}

const char* tex_name(uint8_t op) {
    static const char* n[] = {"TEX",   "TXL",     "TXB",    "TLD",
                              "TXQ",   "TEX.1D",  "TEX.GRAD", "SUQ",
                              "TXG",   "TEX.CUBE"};
    return op < 10 ? n[op] : "TEX.?";
}

const char* typ_suffix_mem(uint8_t typ) {
    static const char* n[] = {".U8", ".S8", ".U16", ".S16", ".U32", ".S32",
                              ".U64", ".128"};
    return n[typ & 7];
}

const char* atom_name(uint8_t selector) {
    static const char* n[] = {"ADD", "MIN", "MAX", "AND",
                              "OR",  "XOR", "EXCH", "CAS"};
    return selector < 8 ? n[selector] : "?";
}

const char* sys_cmp_name(uint8_t sel) {
    static const char* n[] = {"SETP.NE64", "SETP.LT64", "SETP.LE64",
                              "SETP.GT64", "SETP.GE64"};
    return sel < 5 ? n[sel] : "SETP.?64";
}

const char* sys_bin_name(uint8_t op) {
    switch (op) {
        case sys::LEA64: return "LEA.64";
        case sys::AND64: return "AND64";
        case sys::OR64: return "OR64";
        case sys::XOR64: return "XOR64";
        case sys::SHL64: return "SHL64";
        case sys::SHR64: return "SHR64";
        case sys::SAR64: return "SAR64";
        case sys::MOV64: return "MOV64";
        default: return "SYS.?";
    }
}

const char* sys_wide_name(uint8_t kind) {
    switch (kind) {
        case sys::WIDE_MUL: return "MUL64";
        case sys::WIDE_DIV: return "DIV64";
        case sys::WIDE_REM: return "REM64";
        case sys::WIDE_MIN: return "MIN64";
        case sys::WIDE_MAX: return "MAX64";
        default: return nullptr;
    }
}

}  // namespace

std::string Instr::disasm(uint64_t pc) const {
    char buf[256];
    std::string out;
    const uint8_t base = op_base();

    switch (cls) {
        case CLS_ALU: {
            if (base == alu::IMAD_WIDE) {
                std::snprintf(buf, sizeof buf, "IMAD.WIDE R%u, R%u, R%u, R%u",
                              rd, ra, rb, rc);
                out = buf;
                break;
            }
            if (base == alu::IADD64 || base == alu::ISUB64) {
                std::snprintf(buf, sizeof buf, "%s R%u, R%u, R%u",
                              alu_name(base), rd, ra, rb);
                out = buf;
                break;
            }
            if (base == alu::SETP_EQ64) {
                std::snprintf(buf, sizeof buf, "SETP.EQ64 P%u, R%u, R%u", rd,
                              ra, rb);
                out = buf;
                break;
            }
            out = alu_name(base);
            if (base >= alu::SETP_EQ && base <= alu::SETP_GE) {
                std::snprintf(buf, sizeof buf, " P%u, R%u, ", rd, ra);
                out += buf;
            } else if (base == alu::IMAD) {
                std::snprintf(buf, sizeof buf, " R%u, R%u, ", rd, ra);
                out += buf;
            } else if (base == alu::NOP) {
                break;
            } else {
                std::snprintf(buf, sizeof buf, " R%u, R%u, ", rd, ra);
                out += buf;
            }
            if (imm_form()) {
                std::snprintf(buf, sizeof buf, "%d", simm18());
                out += buf;
            } else {
                std::snprintf(buf, sizeof buf, "R%u", rb);
                out += buf;
            }
            if (base == alu::IMAD) {
                std::snprintf(buf, sizeof buf, ", R%u", rc);
                out += buf;
            }
            break;
        }
        case CLS_FP: {
            out = fp_name(base);
            if (base >= fp::FSETP_LT && base <= fp::FSETP_GE) {
                std::snprintf(buf, sizeof buf, " P%u, R%u, R%u", rd, ra, rb);
                out += buf;
            } else {
                std::snprintf(buf, sizeof buf, " R%u, R%u, R%u", rd, ra, rb);
                out += buf;
            }
            break;
        }
        case CLS_MEM: {
            out = mem_name(base);
            if (base == mem::LDC) {
                std::snprintf(buf, sizeof buf, " R%u, [%d]", rd, simm18());
                out += buf;
            } else if (base == mem::LDS64) {
                std::snprintf(buf, sizeof buf, " R%u, [R%u+%d]", rd, ra,
                              simm18());
                out += buf;
            } else if (base == mem::STS64) {
                std::snprintf(buf, sizeof buf, " [R%u+%d], R%u", ra, simm18(),
                              rb);
                out += buf;
            } else if (base == mem::LDG || base == mem::LD || base == mem::LDS ||
                       base == mem::LDL) {
                out += typ_suffix_mem(typ);
                std::snprintf(buf, sizeof buf, " R%u, [R%u%+d]", rd, ra,
                              simm18());
                out += buf;
            } else if (base == mem::STG || base == mem::ST ||
                       base == mem::STS || base == mem::STL) {
                out += typ_suffix_mem(typ);
                std::snprintf(buf, sizeof buf, " [R%u%+d], R%u", ra, simm18(),
                              rb);
                out += buf;
            } else if (base == mem::ATOM || base == mem::ATOMS ||
                       base == mem::RED) {
                out += std::string(".") + atom_name(imm18 & 7);
                if (typ == TYP_U64 && sat)
                    out += ".S64";
                else
                    out += typ_suffix_mem(typ);
                if (base == mem::RED) {
                    std::snprintf(buf, sizeof buf, " [R%u], R%u", ra, rb);
                } else {
                    std::snprintf(buf, sizeof buf, " R%u, [R%u], R%u", rd, ra,
                                  rb);
                }
                out += buf;
                if ((imm18 & 7) == atom::CAS) {
                    std::snprintf(buf, sizeof buf, ", R%u", rc);
                    out += buf;
                }
            } else {
                std::snprintf(buf, sizeof buf, " R%u, [R%u+%d]", rd, ra,
                              simm18());
                out += buf;
            }
            break;
        }
        case CLS_CTRL: {
            switch (base) {
                case ctrl::BRA:
                    std::snprintf(buf, sizeof buf, "BRA 0x%llx",
                                  static_cast<unsigned long long>(
                                      pc + 8 + 8ll * simm18()));
                    out = buf;
                    break;
                case ctrl::BRA_P:
                    std::snprintf(buf, sizeof buf, "BRA.P %sP%u, 0x%llx",
                                  pi ? "!" : "", pred,
                                  static_cast<unsigned long long>(
                                      pc + 8 + 8ll * simm18()));
                    out = buf;
                    break;
                case ctrl::EXIT:
                    out = "EXIT";
                    break;
                case ctrl::KILL:
                    out = "KILL";
                    break;
                case ctrl::BAR_SYNC:
                    out = "BAR.SYNC";
                    break;
                case ctrl::MEMBAR:
                    out = "MEMBAR";
                    break;
                case ctrl::NOP:
                    out = "NOP";
                    break;
                case ctrl::BSSY:
                    std::snprintf(buf, sizeof buf, "BSSY 0x%llx",
                                  static_cast<unsigned long long>(
                                      pc + 8 + 8ll * simm18()));
                    out = buf;
                    break;
                case ctrl::BSYNC:
                    out = "BSYNC";
                    break;
                case ctrl::PBREAK:
                    out = "PBREAK";
                    break;
                default:
                    out = "CTRL." + std::to_string(base);
                    break;
            }
            break;
        }
        case CLS_MISC: {
            auto redux_name = [&](uint8_t sel) -> const char* {
                static const char* n[] = {"REDUX.ADD", "REDUX.MIN",
                                          "REDUX.MAX", "REDUX.AND",
                                          "REDUX.OR", "REDUX.XOR"};
                return sel < 6 ? n[sel] : "REDUX.?";
            };
            switch (base) {
                case misc::MOV:
                    if (imm_form()) {
                        std::snprintf(buf, sizeof buf, "MOV R%u, %d", rd,
                                      static_cast<uint32_t>(imm18));
                    } else if (ra_uni) {
                        std::snprintf(buf, sizeof buf, "MOV R%u, UR%u", rd,
                                      ra);
                    } else {
                        std::snprintf(buf, sizeof buf, "MOV R%u, R%u", rd, ra);
                    }
                    out = buf;
                    break;
                case misc::S2R:
                    std::snprintf(buf, sizeof buf, "S2R R%u, SR%u", rd, imm18);
                    out = buf;
                    break;
                case misc::S2R64:
                    std::snprintf(buf, sizeof buf, "S2R.64 R%u, SR%u", rd,
                                  imm18);
                    out = buf;
                    break;
                case misc::VOTE_ALL:
                case misc::VOTE_ANY:
                    std::snprintf(buf, sizeof buf, "%s P%u, P%u",
                                  base == misc::VOTE_ALL ? "VOTE.ALL"
                                                         : "VOTE.ANY",
                                  rd, pred);
                    out = buf;
                    break;
                case misc::VOTE_BALLOT:
                    std::snprintf(buf, sizeof buf, "VOTE.BALLOT R%u, P%u", rd,
                                  pred);
                    out = buf;
                    break;
                case misc::SHFL_IDX:
                case misc::SHFL_UP:
                case misc::SHFL_DOWN:
                case misc::SHFL_XOR: {
                    const char* nm = base == misc::SHFL_IDX ? "SHFL.IDX"
                                     : base == misc::SHFL_UP ? "SHFL.UP"
                                     : base == misc::SHFL_DOWN ? "SHFL.DOWN"
                                                               : "SHFL.XOR";
                    std::snprintf(buf, sizeof buf, "%s R%u, R%u, R%u", nm, rd,
                                  ra, rb);
                    out = buf;
                    break;
                }
                case misc::P2R:
                    std::snprintf(buf, sizeof buf, "P2R R%u, P%u", rd, pred);
                    out = buf;
                    break;
                case misc::R2P:
                    std::snprintf(buf, sizeof buf, "R2P P%u, R%u", rd, ra);
                    out = buf;
                    break;
                case misc::BALLOT_SYNC:
                    std::snprintf(buf, sizeof buf, "BALLOT.SYNC R%u, P%u", rd,
                                  pred);
                    out = buf;
                    break;
                case misc::MATCH_ANY:
                    std::snprintf(buf, sizeof buf, "MATCH.ANY R%u, R%u", rd,
                                  ra);
                    out = buf;
                    break;
                case misc::REDUX:
                    std::snprintf(buf, sizeof buf, "%s UR%u, R%u",
                                  redux_name(imm18 & 7), rd, ra);
                    out = buf;
                    break;
                default:
                    out = "MISC." + std::to_string(base);
                    break;
            }
            break;
        }
        case CLS_MMA: {
            std::snprintf(buf, sizeof buf, "%s R%u, R%u, R%u, R%u",
                          mma_name(base), rd, ra, rb, rc);
            out = buf;
            break;
        }
        case CLS_TEX: {
            // rd..rd+3 is implicit in the encoding, so disassemble the whole
            // destination tuple to keep listings unambiguous.
            if (base == tex::TEX_CUBE) {
                std::snprintf(buf, sizeof buf, "%s R%u..R%u, [R%u], R%u, R%u",
                              tex_name(base), rd, (rd + 3) & 31, ra, rb,
                              rc);
            } else if (base == tex::TEX_GRAD && rc != 0) {
                std::snprintf(buf, sizeof buf, "%s R%u..R%u, [R%u], R%u, R%u",
                              tex_name(base), rd, (rd + 3) & 31, ra, rb,
                              rc);
            } else {
                std::snprintf(buf, sizeof buf, "%s R%u..R%u, [R%u], R%u",
                              tex_name(base), rd, (rd + 3) & 31, ra, rb);
            }
            out = buf;
            break;
        }
        case CLS_SYS: {
            if (base == sys::SETP64) {
                const uint8_t sel = static_cast<uint8_t>(imm18 & 7);
                std::snprintf(buf, sizeof buf, "%s%s P%u, R%u, R%u",
                              sys_cmp_name(sel), (typ & 1) ? ".U64" : "",
                              rd, ra, rb);
                out = buf;
            } else if (base == sys::SEL64) {
                std::snprintf(buf, sizeof buf,
                              "SEL64 R%u, R%u, R%u, P%u", rd, ra, rb, pred);
                out = buf;
            } else if (base == sys::EXT64) {
                const uint8_t xsel = static_cast<uint8_t>(imm18 & 7);
                const char* xname = xsel == sys::EXT_SEXT ? "SEXT64"
                                   : xsel == sys::EXT_ZEXT ? "ZEXT64"
                                   : xsel == sys::EXT_NEG ? "NEG64"
                                   : xsel == sys::EXT_NOT ? "NOT64"
                                                          : "EXT?";
                std::snprintf(buf, sizeof buf, "%s R%u, R%u", xname, rd, ra);
                out = buf;
            } else if (base == sys::WIDE64) {
                const uint8_t kind = static_cast<uint8_t>(rc & 0x0F);
                const bool imm = (rc & sys::WIDE_IMM_BIT) != 0;
                const char* wn = sys_wide_name(kind);
                if (!wn) {
                    out = "SYS.31";
                } else if (imm) {
                    std::snprintf(buf, sizeof buf, "%s%s R%u, R%u, %d", wn,
                                  (typ & 1) ? ".U64" : "", rd, ra, simm18());
                    out = buf;
                } else {
                    std::snprintf(buf, sizeof buf, "%s%s R%u, R%u, R%u", wn,
                                  (typ & 1) ? ".U64" : "", rd, ra, rb);
                    out = buf;
                }
            } else if (base == sys::LEA64) {
                std::snprintf(buf, sizeof buf, "LEA.64 R%u, R%u, R%u", rd,
                              ra, rb);
                out = buf;
            } else if (base >= sys::AND64 && base <= sys::MOV64) {
                if (imm_form()) {
                    std::snprintf(buf, sizeof buf, "%s R%u, R%u, %d",
                                  sys_bin_name(base), rd, ra, simm18());
                } else {
                    std::snprintf(buf, sizeof buf, "%s R%u, R%u, R%u",
                                  sys_bin_name(base), rd, ra, rb);
                }
                out = buf;
            } else {
                std::snprintf(buf, sizeof buf, "SYS.%u", base);
                out = buf;
            }
            break;
        }
        default:
            out = "UNKNOWN";
            break;
    }

    if (pe) {
        std::string p = "@" + std::string(pi ? "!" : "") + "P" +
                        std::to_string(pred) + " ";
        out = p + out;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

Instr make_alu(uint8_t op, int rd, int ra, int rb, uint8_t typ) {
    Instr i;
    i.cls = CLS_ALU;
    i.op = op;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.typ = typ;
    return i;
}

Instr make_alu_imm(uint8_t op, int rd, int ra, int32_t imm, uint8_t typ) {
    Instr i = make_alu(op, rd, ra, 0, typ);
    i.op = static_cast<uint8_t>(op | OP_IMM_FORM);
    i.imm18 = static_cast<uint32_t>(imm) & 0x3FFFF;
    return i;
}

Instr make_alu3(uint8_t op, int rd, int ra, int rb, int rc, uint8_t typ) {
    Instr i = make_alu(op, rd, ra, rb, typ);
    i.rc = static_cast<uint8_t>(rc);
    return i;
}

Instr make_fp(uint8_t op, int rd, int ra, int rb) {
    Instr i;
    i.cls = CLS_FP;
    i.op = op;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.typ = TYP_F32;
    return i;
}

Instr make_fp1(uint8_t op, int rd, int ra) {
    return make_fp(op, rd, ra, 0);
}

Instr make_ldg(int rd, int ra, int32_t offset, uint8_t typ) {
    Instr i;
    i.cls = CLS_MEM;
    i.op = mem::LDG;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.imm18 = static_cast<uint32_t>(offset) & 0x3FFFF;
    i.typ = typ;
    return i;
}

Instr make_stg(int ra, int rb, int32_t offset, uint8_t typ) {
    Instr i;
    i.cls = CLS_MEM;
    i.op = mem::STG;
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.imm18 = static_cast<uint32_t>(offset) & 0x3FFFF;
    i.typ = typ;
    return i;
}

Instr make_lds(int rd, int ra, int32_t offset, uint8_t typ) {
    Instr i;
    i.cls = CLS_MEM;
    i.op = mem::LDS;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.imm18 = static_cast<uint32_t>(offset) & 0x3FFFF;
    i.typ = typ;
    return i;
}

Instr make_sts(int ra, int rb, int32_t offset, uint8_t typ) {
    Instr i;
    i.cls = CLS_MEM;
    i.op = mem::STS;
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.imm18 = static_cast<uint32_t>(offset) & 0x3FFFF;
    i.typ = typ;
    return i;
}

Instr make_lds64(int rd, int ra, int32_t offset) {
    Instr i;
    i.cls = CLS_MEM;
    i.op = mem::LDS64;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.imm18 = static_cast<uint32_t>(offset) & 0x3FFFF;
    i.typ = TYP_U64;
    return i;
}

Instr make_sts64(int ra, int rb, int32_t offset) {
    Instr i;
    i.cls = CLS_MEM;
    i.op = mem::STS64;
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.imm18 = static_cast<uint32_t>(offset) & 0x3FFFF;
    i.typ = TYP_U64;
    return i;
}

Instr make_ldc(int rd, int32_t offset, uint8_t typ) {
    Instr i;
    i.cls = CLS_MEM;
    i.op = mem::LDC;
    i.rd = static_cast<uint8_t>(rd);
    i.imm18 = static_cast<uint32_t>(offset) & 0x3FFFF;
    i.typ = typ;
    return i;
}

Instr make_mov(int rd, int ra) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = misc::MOV;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    return i;
}

Instr make_mov_imm(int rd, int32_t imm) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = static_cast<uint8_t>(misc::MOV | OP_IMM_FORM);
    i.rd = static_cast<uint8_t>(rd);
    i.imm18 = static_cast<uint32_t>(imm) & 0x3FFFF;
    return i;
}

Instr make_s2r(int rd, uint32_t sr) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = misc::S2R;
    i.rd = static_cast<uint8_t>(rd);
    i.imm18 = sr & 0x3FFFF;
    return i;
}

Instr make_mov_ur(int rd, int ur) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = misc::MOV;
    i.rd = static_cast<uint8_t>(rd);
    i.ra_uni = true;
    i.ra = static_cast<uint8_t>(ur);
    return i;
}

Instr make_vote_all(int pred_dst, int pred_src) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = misc::VOTE_ALL;
    i.rd = static_cast<uint8_t>(pred_dst);
    i.pred = static_cast<uint8_t>(pred_src);
    return i;
}

Instr make_vote_any(int pred_dst, int pred_src) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = misc::VOTE_ANY;
    i.rd = static_cast<uint8_t>(pred_dst);
    i.pred = static_cast<uint8_t>(pred_src);
    return i;
}

Instr make_vote_ballot(int rd, int pred_src) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = misc::VOTE_BALLOT;
    i.rd = static_cast<uint8_t>(rd);
    i.pred = static_cast<uint8_t>(pred_src);
    return i;
}

Instr make_shfl(uint8_t op, int rd, int ra, int rb) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = op;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    return i;
}

Instr make_p2r(int rd, int pred_src) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = misc::P2R;
    i.rd = static_cast<uint8_t>(rd);
    i.pred = static_cast<uint8_t>(pred_src);
    return i;
}

Instr make_ballot_sync(int rd, int pred_src) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = misc::BALLOT_SYNC;
    i.rd = static_cast<uint8_t>(rd);
    i.pred = static_cast<uint8_t>(pred_src);
    return i;
}

Instr make_match_any(int rd, int ra) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = misc::MATCH_ANY;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    return i;
}

Instr make_redux(int ur_rd, int ra, uint8_t selector) {
    Instr i;
    i.cls = CLS_MISC;
    i.op = misc::REDUX;
    i.rd_uni = true;
    i.rd = static_cast<uint8_t>(ur_rd);
    i.ra = static_cast<uint8_t>(ra);
    i.imm18 = selector & 7u;
    return i;
}

Instr make_branch(int delta_words) {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::BRA;
    i.imm18 = static_cast<uint32_t>(delta_words) & 0x3FFFF;
    return i;
}

Instr make_branch_pred(int pred, bool invert, int delta_words) {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::BRA_P;
    i.pe = true;
    i.pred = static_cast<uint8_t>(pred);
    i.pi = invert;
    i.imm18 = static_cast<uint32_t>(delta_words) & 0x3FFFF;
    return i;
}

Instr make_bssy(int delta_words) {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::BSSY;
    i.imm18 = static_cast<uint32_t>(delta_words) & 0x3FFFF;
    return i;
}

Instr make_bsync() {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::BSYNC;
    return i;
}

Instr make_pbreak(int pred, bool invert) {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::PBREAK;
    i.pe = true;
    i.pred = static_cast<uint8_t>(pred);
    i.pi = invert;
    return i;
}

Instr make_pbreak_all() {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::PBREAK;
    return i;
}

Instr make_exit() {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::EXIT;
    return i;
}

Instr make_exit(int rd) {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::EXIT;
    i.rd = static_cast<uint8_t>(rd);
    return i;
}

Instr make_kill() {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::KILL;
    return i;
}

Instr make_bar_sync() {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::BAR_SYNC;
    return i;
}

Instr make_membar(uint32_t scope, uint32_t order) {
    Instr i;
    i.cls = CLS_CTRL;
    i.op = ctrl::MEMBAR;
    // imm18[2:0] scope, imm18[4:3] order, imm18[17:5] reserved (zero).
    // Scope 0=CTA, 1=GPU, 2=SYS.  Order 0=ACQ_REL, 1=RELAXED, 2=ACQ, 3=REL.
    i.imm18 = (scope & 7u) | ((order & 3u) << 3);
    return i;
}

Instr make_red(int ra, int rb, int rc, uint8_t typ, uint8_t selector,
               bool sat) {
    Instr i;
    i.cls = CLS_MEM;
    i.op = mem::RED;
    i.rd = 0;
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.rc = static_cast<uint8_t>(rc);
    i.imm18 = selector & 7;
    i.typ = typ;
    i.sat = sat;
    return i;
}

Instr make_atom(int rd, int ra, int rb, int rc, uint8_t typ,
                uint8_t selector, bool sat) {
    Instr i;
    i.cls = CLS_MEM;
    i.op = mem::ATOM;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.rc = static_cast<uint8_t>(rc);
    i.imm18 = selector & 7;
    i.typ = typ;
    i.sat = sat;
    return i;
}

Instr make_atoms(int rd, int ra, int rb, int rc, uint8_t typ,
                 uint8_t selector, bool sat) {
    Instr i;
    i.cls = CLS_MEM;
    i.op = mem::ATOMS;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.rc = static_cast<uint8_t>(rc);
    i.imm18 = selector & 7;
    i.typ = typ;
    i.sat = sat;
    return i;
}

Instr make_mma(uint8_t op, int rd, int ra, int rb, int rc) {
    Instr i;
    i.cls = CLS_MMA;
    i.op = op;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.rc = static_cast<uint8_t>(rc);
    return i;
}

Instr make_tex(uint8_t op, int rd, int ra, int rb, uint8_t typ) {
    Instr i;
    i.cls = CLS_TEX;
    i.op = op;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.typ = typ;
    return i;
}

Instr make_tld(int rd, int ra, int rb) {
    return make_tex(tex::TLD, rd, ra, rb, TYP_U32);
}

Instr make_imad_wide(int rd, int ra, int rb, int rc) {
    Instr i = make_alu(alu::IMAD_WIDE, rd, ra, rb, TYP_U32);
    i.rc = static_cast<uint8_t>(rc);
    return i;
}

Instr make_fsetp(uint8_t op, int pred, int ra, int rb) {
    Instr i = make_fp(op, 0, ra, rb);
    i.rd = static_cast<uint8_t>(pred);
    return i;
}

Instr make_sys(uint8_t op, int rd, int ra, int rb, uint8_t typ,
               uint32_t imm18) {
    Instr i;
    i.cls = CLS_SYS;
    i.op = op;
    i.rd = static_cast<uint8_t>(rd);
    i.ra = static_cast<uint8_t>(ra);
    i.rb = static_cast<uint8_t>(rb);
    i.typ = typ;
    i.imm18 = imm18;
    return i;
}

Instr make_sys_setp64(uint8_t cmp_sel, int pred, int ra, int rb,
                      uint8_t typ) {
    return make_sys(sys::SETP64, pred, ra, rb, typ, cmp_sel & 7);
}

Instr make_sys_sel64(int rd, int ra, int rb, int pred) {
    Instr i = make_sys(sys::SEL64, rd, ra, rb);
    i.pred = static_cast<uint8_t>(pred);
    return i;
}

Instr make_sys_ext64(bool sext, int rd, int ra) {
    return make_sys(sys::EXT64, rd, ra, 0, 0,
                    sext ? sys::EXT_SEXT : sys::EXT_ZEXT);
}

Instr make_sys_mov64(int rd, int ra) {
    return make_sys(sys::MOV64, rd, ra, 0);
}

Instr make_sys_lea64(int rd, int ra, int rb) {
    return make_sys(sys::LEA64, rd, ra, rb);
}

Instr make_sys_wide64(uint8_t kind, int rd, int ra, int rb, uint8_t typ) {
    Instr i = make_sys(sys::WIDE64, rd, ra, rb, typ, 0);
    i.rc = static_cast<uint8_t>(kind & 0x0F);
    return i;
}

Instr make_sys_wide64_imm(uint8_t kind, int rd, int ra, int32_t imm,
                          uint8_t typ) {
    Instr i = make_sys(sys::WIDE64, rd, ra, 0, typ,
                       static_cast<uint32_t>(imm) & 0x3FFFF);
    i.rc = static_cast<uint8_t>((kind & 0x0F) | sys::WIDE_IMM_BIT);
    return i;
}

Instr make_sys_mul64(int rd, int ra, int rb, uint8_t typ) {
    return make_sys_wide64(sys::WIDE_MUL, rd, ra, rb, typ);
}

Instr make_sys_div64(int rd, int ra, int rb, uint8_t typ) {
    return make_sys_wide64(sys::WIDE_DIV, rd, ra, rb, typ);
}

Instr make_sys_rem64(int rd, int ra, int rb, uint8_t typ) {
    return make_sys_wide64(sys::WIDE_REM, rd, ra, rb, typ);
}

Instr make_sys_min64(int rd, int ra, int rb, uint8_t typ) {
    return make_sys_wide64(sys::WIDE_MIN, rd, ra, rb, typ);
}

Instr make_sys_max64(int rd, int ra, int rb, uint8_t typ) {
    return make_sys_wide64(sys::WIDE_MAX, rd, ra, rb, typ);
}

Instr make_sys_neg64(int rd, int ra) {
    return make_sys(sys::EXT64, rd, ra, 0, 0, sys::EXT_NEG);
}

Instr make_sys_not64(int rd, int ra) {
    return make_sys(sys::EXT64, rd, ra, 0, 0, sys::EXT_NOT);
}

Instr make_sys_imm(uint8_t op, int rd, int ra, int32_t imm) {
    Instr i = make_sys(op, rd, ra, 0, 0, static_cast<uint32_t>(imm) & 0x3FFFF);
    i.op = static_cast<uint8_t>(op | OP_IMM_FORM);
    return i;
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

int Builder::label() {
    labels_.push_back(-1);
    return static_cast<int>(labels_.size()) - 1;
}

void Builder::bind(int label_id) {
    if (label_id < 0 || label_id >= static_cast<int>(labels_.size()))
        throw std::out_of_range("Builder::bind: bad label id");
    labels_[label_id] = static_cast<int>(words_.size());
}

void Builder::emit(const Instr& instr) { words_.push_back(instr.encode()); }

void Builder::bra(int label_id) {
    patches_.push_back({words_.size(), label_id});
    emit(make_branch(0));
}

void Builder::bra_pred(int pred, bool invert, int label_id) {
    patches_.push_back({words_.size(), label_id});
    emit(make_branch_pred(pred, invert, 0));
}

void Builder::bssy(int label_id) {
    patches_.push_back({words_.size(), label_id});
    emit(make_bssy(0));
}

void Builder::bsync() { emit(make_bsync()); }

void Builder::pbreak(int pred, bool invert) {
    emit(make_pbreak(pred, invert));
}

void Builder::pbreak_all() { emit(make_pbreak_all()); }

void Builder::kill() { emit(make_kill()); }

bool Builder::finish(std::string* error) {
    for (const auto& p : patches_) {
        if (p.label_id < 0 || p.label_id >= static_cast<int>(labels_.size()) ||
            labels_[p.label_id] < 0) {
            if (error) *error = "unbound label " + std::to_string(p.label_id);
            return false;
        }
        const long long target = labels_[p.label_id];
        const long long delta = target - (static_cast<long long>(p.index) + 1);
        if (delta < -(1 << 17) || delta > ((1 << 17) - 1)) {
            if (error) *error = "branch out of range";
            return false;
        }
        Instr i = Instr::decode(words_[p.index]);
        i.imm18 = static_cast<uint32_t>(delta) & 0x3FFFF;
        words_[p.index] = i.encode();
    }
    patches_.clear();
    return true;
}

}  // namespace aisa
}  // namespace aurora
