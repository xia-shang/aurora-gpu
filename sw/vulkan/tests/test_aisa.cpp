// AISA encoder/decoder tests.  The reference words were produced by
// sw/aurora_asm/isa.py (the single source of truth); if this test fails the
// C++ encoder has drifted from the Python assembler.
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "aurora/aisa.hpp"

namespace {

int g_failures = 0;

void check_eq(uint64_t got, uint64_t want, const std::string& what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s: got 0x%016llx want 0x%016llx\n",
                     what.c_str(), static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(want));
        ++g_failures;
    }
}

void check(std::string got, const std::string& want, const std::string& what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s: got '%s' want '%s'\n", what.c_str(),
                     got.c_str(), want.c_str());
        ++g_failures;
    }
}

}  // namespace

int main() {
    using namespace aurora::aisa;

    struct Ref {
        const char* name;
        Instr ins;
        uint64_t word;
    };
    std::vector<Ref> refs = {
        {"IADD R1,R2,R3", make_alu(alu::IADD, 1, 2, 3), 0x0000084180000080ull},
        {"IADD Rd,Ra,-7", make_alu_imm(alu::IADD, 1, 2, -7),
         0x0800084003fff980ull},
        {"IMAD R1,R2,5,R4", [] {
             Instr i = make_alu_imm(alu::IMAD, 1, 2, 5);
             i.rc = 4;
             return i;
         }(), 0x08c0084010000580ull},
        {"LDG R1,[R2+16]", make_ldg(1, 2, 16), 0x2000084000001080ull},
        {"STG [R2+16],R1", make_stg(2, 1, 16), 0x2040004080001080ull},
        {"LDS R1,[R2+8]", make_lds(1, 2, 8), 0x2100084000000880ull},
        {"LDC R1,[2048]", make_ldc(1, 2048), 0x2180080000080080ull},
        {"S2R R1,ctaid.x", make_s2r(1, SR_CTAID_X), 0x4040080000000500ull},
        {"MOV R1,42", make_mov_imm(1, 42), 0x4800080000002a00ull},
        {"MOV R1,R2", make_mov(1, 2), 0x4000084000000000ull},
        {"EXIT", make_exit(), 0x30c0000000000000ull},
        {"BAR.SYNC", make_bar_sync(), 0x3100000000000000ull},
        {"MEMBAR.GPU", make_membar(1), 0x3180000000000100ull},
        {"FADD R1,R2,R3", make_fp(fp::FADD, 1, 2, 3),
         0x1000084180000000ull},
        {"FMUL R1,R2,R3", make_fp(fp::FMUL, 1, 2, 3),
         0x1080084180000000ull},
        {"FSETP.LT P2,R2,R3", make_fsetp(fp::FSETP_LT, 2, 2, 3),
         0x1380104180000000ull},
        {"SETP.LT P2,R2,R3",
         make_alu(alu::SETP_LT, 2, 2, 3, TYP_S32), 0x02c01041800000a0ull},
        {"IMAD.WIDE R2,R4,R6,R8", make_imad_wide(2, 4, 6, 8),
         0x0640108320000080ull},
        {"@P0 IADD R1,R2,R3", [] {
             Instr i = make_alu(alu::IADD, 1, 2, 3);
             i.pe = true;
             i.pred = 0;
             return i;
         }(), 0x0020084180000080ull},
        {"BRA +3", make_branch(3), 0x3000000000000300ull},
        {"BRA.P !P1,+4", make_branch_pred(1, true, 4),
         0x3072000000000400ull},
        {"BSSY +1", make_bssy(1), 0x3280000000000100ull},
        {"BSYNC", make_bsync(), 0x32c0000000000000ull},
        {"@P3 PBREAK", make_pbreak(3, false), 0x3426000000000000ull},
        // Class-6 MMA references come from sw/aurora_asm/isa.py (op 0 =
        // INT8, op 1 = FP16); the fragment ABI is docs/mma.md.
        {"MMA.M16N8K16 R22,R16,R20,R22",
         make_mma(mma::M16N8K16, 22, 16, 20, 22),
         0x6000b20a58000000ull},
        {"MMA.M16N8K16.F16 R22,R16,R20,R22",
         make_mma(mma::M16N8K16_F16, 22, 16, 20, 22),
         0x6040b20a58000000ull},
        // Class-7 64-bit wide-ALU / immediate / unary reference words from
        // sw/aurora_asm/isa.py (docs/16-aisa-v2.md §9.9).
        {"MUL64 R2,R4,R6", make_sys_mul64(2, 4, 6),
         0x77c0108300000000ull},
        {"DIV64.U64 R2,R4,R6", make_sys_div64(2, 4, 6, 1),
         0x77c0108304000020ull},
        {"NEG64 R2,R4", make_sys_neg64(2, 4), 0x7740108000000200ull},
        {"NOT64 R2,R4", make_sys_not64(2, 4), 0x7740108000000300ull},
        {"AND64 R2,R4,-1", make_sys_imm(sys::AND64, 2, 4, -1),
         0x7d40108003ffff00ull},
        {"MIN64 R2,R4,-5", make_sys_wide64_imm(sys::WIDE_MIN, 2, 4, -5),
         0x77c010804ffffb00ull},
    };

    for (const Ref& r : refs) {
        check_eq(r.ins.encode(), r.word, std::string("encode ") + r.name);
        const Instr decoded = Instr::decode(r.word);
        check_eq(decoded.encode(), r.word, std::string("roundtrip ") + r.name);
    }

    // Field decoding.
    {
        Instr i = Instr::decode(0x3072000000000400ull);
        if (i.cls != CLS_CTRL || i.op_base() != ctrl::BRA_P || !i.pe ||
            !i.pi || i.pred != 1 || i.simm18() != 4) {
            std::fprintf(stderr, "FAIL: BRA.P field decode\n");
            ++g_failures;
        }
    }
    {
        Instr i = make_alu_imm(alu::IADD, 1, 2, -131072);
        i.imm18 = static_cast<uint32_t>(-131072) & 0x3FFFF;
        if (i.simm18() != -131072) {
            std::fprintf(stderr, "FAIL: imm18 sign extension\n");
            ++g_failures;
        }
    }

    // Class-5 TEX/TLD: the Python assembler is decode-only for class 5, so
    // check the C++ encoder round-trip and the register convention directly
    // (ra/ra+1 = coordinates, rb = descriptor offset, rd..rd+3 = RGBA).
    {
        const Instr t = make_tex(tex::TEX, 8, 6, 5);
        const Instr d = Instr::decode(t.encode());
        if (d.cls != CLS_TEX || d.op_base() != tex::TEX || d.rd != 8 ||
            d.ra != 6 || d.rb != 5) {
            std::fprintf(stderr, "FAIL: TEX encode/decode\n");
            ++g_failures;
        }
        check(d.disasm(), "TEX R8..R11, [R6], R5", "disasm TEX");
        const Instr f = Instr::decode(make_tld(3, 20, 21).encode());
        if (f.cls != CLS_TEX || f.op_base() != tex::TLD || f.rd != 3 ||
            f.ra != 20 || f.rb != 21) {
            std::fprintf(stderr, "FAIL: TLD encode/decode\n");
            ++g_failures;
        }
        check(f.disasm(), "TLD R3..R6, [R20], R21", "disasm TLD");
    }

    // Builder label patching: BRA at word 1 targeting word 2 => delta 0
    {
        Builder b;
        const int target = b.label();
        b.emit(make_alu(alu::IADD, 1, 2, 3));
        b.bra(target);
        b.bind(target);
        b.emit(make_exit());
        std::string err;
        if (!b.finish(&err)) {
            std::fprintf(stderr, "FAIL: builder finish: %s\n", err.c_str());
            ++g_failures;
        } else {
            const Instr i = Instr::decode(b.words()[1]);
            check_eq(static_cast<uint64_t>(i.simm18()), 0, "builder branch");
        }
    }

    // Builder BSSY patching to a later BSYNC: word 0 -> word 2 => delta 1.
    {
        Builder b;
        const int target = b.label();
        b.bssy(target);
        b.emit(make_mov_imm(1, 0));
        b.bind(target);
        b.bsync();
        std::string err;
        if (!b.finish(&err)) {
            std::fprintf(stderr, "FAIL: builder bssy finish: %s\n",
                         err.c_str());
            ++g_failures;
        } else {
            const Instr i = Instr::decode(b.words()[0]);
            check_eq(static_cast<uint64_t>(i.op_base()),
                     static_cast<uint64_t>(ctrl::BSSY), "builder BSSY op");
            check_eq(static_cast<uint64_t>(i.simm18()), 1, "builder BSSY");
        }
    }

    // Disassembly smoke test (used in pipeline diagnostics).
    check(Instr::decode(refs[0].word).disasm(), "IADD R1, R2, R3",
          "disasm IADD");
    check(Instr::decode(refs[3].word).disasm(), "LDG.U32 R1, [R2+16]",
          "disasm LDG");
    check(Instr::decode(0x77c0108304000020ull).disasm(),
          "DIV64.U64 R2, R4, R6", "disasm DIV64.U64");
    check(Instr::decode(0x7740108000000300ull).disasm(),
          "NOT64 R2, R4", "disasm NOT64");
    check(Instr::decode(0x7d40108003ffff00ull).disasm(),
          "AND64 R2, R4, -1", "disasm AND64 imm");
    check(Instr::decode(0x77c010804ffffb00ull).disasm(),
          "MIN64 R2, R4, -5", "disasm MIN64 imm");

    if (g_failures) {
        std::fprintf(stderr, "test_aisa: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_aisa: PASS (%zu reference encodings)\n", refs.size());
    return 0;
}
