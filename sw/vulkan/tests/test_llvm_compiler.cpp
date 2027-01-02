// LLVM pipeline tests.
//
// Proves that every shader category the Vulkan stack ships compiles through
// SPIR-V -> LLVM IR -> opt -> AISA, that the pipeline artifacts are what the
// backend expects, and that vecadd/SAXPY execute with the CPU reference result.
// Category execution is also covered by test_compiler, test_coopmat and
// test_graphics.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

#include "aurora/backend.hpp"
#include "aurora/compiler.hpp"
#include "aurora/compiler_llvm.hpp"
#include "aurora/aisa.hpp"
#include "../llvm/llvm_backend.hpp"
#include "int64_reference.hpp"
#include "spirv_patch.hpp"
#include "spirv13_modules.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,        \
                         __LINE__);                                         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

std::string shader(const std::string& name) {
    return std::string(AURORA_SPV_DIR) + "/" + name;
}

void put_u32(std::vector<uint8_t>& v, uint32_t off, uint32_t value) {
    std::memcpy(v.data() + off, &value, 4);
}
void put_u64(std::vector<uint8_t>& v, uint32_t off, uint64_t value) {
    std::memcpy(v.data() + off, &value, 8);
}
void put_f32(std::vector<uint8_t>& v, uint32_t off, float value) {
    std::memcpy(v.data() + off, &value, 4);
}
float get_f32(const std::vector<uint8_t>& v, uint32_t off) {
    float x = 0;
    std::memcpy(&x, v.data() + off, 4);
    return x;
}

aurora::Kernel make_kernel(
    const aurora::CompileResult& cr, uint32_t grid_x,
    const std::map<std::pair<uint32_t, uint32_t>, uint64_t>& addresses,
    const std::vector<uint8_t>& push) {
    aurora::Kernel k;
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    k.launch.grid[0] = grid_x;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = cr.local_size[0];
    k.launch.block[1] = cr.local_size[1];
    k.launch.block[2] = cr.local_size[2];
    for (const auto& b : cr.bindings) {
        auto it = addresses.find({b.set, b.binding});
        CHECK(it != addresses.end(), "missing descriptor address");
        if (it == addresses.end()) continue;
        put_u64(k.constants, b.const_bank_offset, it->second);
        put_u64(k.constants, b.const_bank_offset + 8, 4096);
    }
    if (!push.empty()) {
        std::memcpy(k.constants.data() + aurora::abi::PUSH_CONSTANT,
                    push.data(), push.size());
    }
    return k;
}

void maybe_dump(const char* name, const std::string& text) {
    const char* dir = std::getenv("AURORA_LLVM_DUMP_DIR");
    if (!dir || !dir[0]) return;
    std::ofstream f(std::string(dir) + "/" + name, std::ios::binary);
    f << text;
}

bool run_vecadd(const aurora::CompileResult& cr, std::vector<uint8_t>* result,
                uint64_t* instructions) {
    aurora::Memory mem;
    std::string err;
    const uint64_t a = mem.allocate(4096, 16, &err);
    const uint64_t b = mem.allocate(4096, 16, &err);
    const uint64_t c = mem.allocate(4096, 16, &err);
    if (!a || !b || !c) return false;
    std::vector<uint8_t> ha(4096), hb(4096);
    for (uint32_t i = 0; i < 1024; ++i) {
        const float fa = static_cast<float>(i);
        const float fb = 1000.0f + static_cast<float>(i);
        std::memcpy(ha.data() + 4 * i, &fa, 4);
        std::memcpy(hb.data() + 4 * i, &fb, 4);
    }
    if (!mem.write(a, ha.data(), ha.size(), &err) ||
        !mem.write(b, hb.data(), hb.size(), &err))
        return false;
    std::vector<uint8_t> push(8);
    put_u32(push, 0, 1024);
    const float scale = 2.0f;
    std::memcpy(push.data() + 4, &scale, 4);
    aurora::Kernel k = make_kernel(cr, 16, {{{0, 0}, a}, {{0, 1}, b},
                                            {{0, 2}, c}}, push);
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "LLVM vecadd dispatch: %s\n",
                     r.fault.message.c_str());
        return false;
    }
    *instructions = r.instructions;
    result->assign(4096, 0);
    return mem.read(c, result->data(), result->size(), &err);
}

bool run_saxpy(const aurora::CompileResult& cr, std::vector<uint8_t>* result,
               uint64_t* instructions) {
    aurora::Memory mem;
    std::string err;
    const uint64_t x = mem.allocate(4096, 16, &err);
    const uint64_t y = mem.allocate(4096, 16, &err);
    if (!x || !y) return false;
    std::vector<uint8_t> hx(4096), hy(4096, 0);
    for (uint32_t i = 0; i < 1024; ++i) {
        const float v = static_cast<float>(i);
        std::memcpy(hx.data() + 4 * i, &v, 4);
    }
    if (!mem.write(x, hx.data(), hx.size(), &err) ||
        !mem.write(y, hy.data(), hy.size(), &err))
        return false;
    std::vector<uint8_t> push(8);
    put_u32(push, 0, 1024);
    const float alpha = 2.0f;
    std::memcpy(push.data() + 4, &alpha, 4);
    aurora::Kernel k = make_kernel(cr, 16, {{{0, 0}, x}, {{0, 1}, y}}, push);
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "LLVM saxpy dispatch: %s\n",
                     r.fault.message.c_str());
        return false;
    }
    *instructions = r.instructions;
    result->assign(4096, 0);
    return mem.read(y, result->data(), result->size(), &err);
}

// Run one compiled (or hand-written) AISA kernel over a single 8 KiB output
// buffer.  The binding descriptors are written at their constant-bank slots
// exactly like the ICD does.
bool run_single_buffer(const std::vector<uint64_t>& code,
                       const std::vector<uint32_t>& binding_offsets,
                       uint32_t local_size, std::vector<uint32_t>* out) {
    aurora::Memory mem;
    std::string err;
    const uint64_t dst = mem.allocate(8192, 16, &err);
    if (!dst) return false;
    std::vector<uint8_t> zero(8192, 0);
    if (!mem.write(dst, zero.data(), zero.size(), &err)) return false;

    aurora::Kernel k;
    k.code = code;
    k.entry_pc = 0;
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = 0;
    k.num_gprs = 32;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = local_size;
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    for (uint32_t off : binding_offsets) {
        put_u64(k.constants, off, dst);
        put_u64(k.constants, off + 8, 8192);
    }
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "divergence dispatch: %s\n",
                     r.fault.message.c_str());
        return false;
    }
    out->assign(2048, 0);
    return mem.read(dst, out->data(), out->size() * 4, &err);
}

bool run_buffer_kernel(const aurora::CompileResult& cr,
                       const std::vector<uint8_t>& input,
                       std::vector<uint8_t>* out, uint64_t* instructions,
                       uint32_t grid_override = 0) {
    aurora::Memory mem;
    std::string err;
    const uint64_t src = mem.allocate(input.size(), 16, &err);
    if (!src) return false;
    if (!mem.write(src, input.data(), input.size(), &err)) return false;
    aurora::Kernel k;
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    const uint32_t n = static_cast<uint32_t>(input.size() / 4);
    const uint32_t block = cr.local_size[0] ? cr.local_size[0] : 32;
    k.launch.grid[0] = grid_override ? grid_override
                                     : (n + block - 1) / block;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = block;
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    for (const auto& b : cr.bindings) {
        put_u64(k.constants, b.const_bank_offset, src);
        put_u64(k.constants, b.const_bank_offset + 8, input.size());
    }
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "buffer kernel dispatch: %s\n",
                     r.fault.message.c_str());
        return false;
    }
    if (instructions) *instructions = r.instructions;
    out->assign(input.size(), 0);
    return mem.read(src, out->data(), out->size(), &err);
}

// Static mask-stack structure check for an emitted AISA program.  This mirrors
// the rules of the reference `assembler.validate_divergence`: every BSSY targets
// a later BSYNC, regions nest, a BSYNC closes the innermost region, PBREAK is
// inside a region, and at most 8 regions are open at once.
bool check_region_structure(const std::vector<uint64_t>& code,
                            std::string* error) {
    using namespace aurora::aisa;
    std::vector<size_t> stack;
    for (size_t i = 0; i < code.size(); ++i) {
        const Instr in = Instr::decode(code[i]);
        if (in.cls != CLS_CTRL) continue;
        const uint8_t op = in.op_base();
        if (op == ctrl::BSSY) {
            const int64_t target =
                static_cast<int64_t>(i) + 1 + in.simm18();
            if (target <= static_cast<int64_t>(i) ||
                target >= static_cast<int64_t>(code.size())) {
                *error = "BSSY target out of range at word " +
                         std::to_string(i);
                return false;
            }
            const Instr t = Instr::decode(code[static_cast<size_t>(target)]);
            if (t.cls != CLS_CTRL || t.op_base() != ctrl::BSYNC) {
                *error = "BSSY target is not a BSYNC at word " +
                         std::to_string(i);
                return false;
            }
            stack.push_back(static_cast<size_t>(target));
            if (stack.size() > 8) {
                *error = "region depth exceeds 8 at word " +
                         std::to_string(i);
                return false;
            }
        } else if (op == ctrl::BSYNC) {
            if (stack.empty() || stack.back() != i) {
                *error = "BSYNC does not close the innermost region at word " +
                         std::to_string(i);
                return false;
            }
            stack.pop_back();
        } else if (op == ctrl::PBREAK) {
            if (stack.empty()) {
                *error = "PBREAK outside a region at word " +
                         std::to_string(i);
                return false;
            }
        }
    }
    if (!stack.empty()) {
        *error = "BSSY without a closing BSYNC (target word " +
                 std::to_string(stack.back()) + ")";
        return false;
    }
    return true;
}

void check_regions(const std::vector<uint64_t>& code, const char* label) {
    std::string error;
    if (!check_region_structure(code, &error)) {
        CHECK(false, (std::string(label) + ": " + error).c_str());
    }
}

std::vector<uint64_t> handwritten_nested_aisa() {
    using namespace aurora::aisa;
    Builder b;
    const int outer_join = b.label();
    const int odd_b0 = b.label();
    const int odd_store = b.label();
    const int even_path = b.label();
    const int even_b0 = b.label();
    const int even_store = b.label();

    auto store = [&](int value_reg) {
        b.emit(make_ldc(6, 0x100));
        b.emit(make_ldc(7, 0x104));
        b.emit(make_mov(8, 5));
        b.emit(make_mov_imm(24, 1));
        b.emit(make_imad_wide(6, 8, 24, 6));
        b.emit(make_stg(6, value_reg, 0, TYP_U32));
    };

    b.emit(make_s2r(1, SR_LANEID));
    b.emit(make_alu_imm(alu::SHL, 5, 1, 2));       // byte offset
    b.emit(make_alu_imm(alu::AND, 2, 1, 1));
    b.emit(make_alu_imm(alu::SETP_EQ, 0, 2, 0));
    b.bssy(outer_join);
    b.bra_pred(0, false, even_path);               // P0 = lane even
    // odd lane: bit1 clear -> 0x12, else 0x11
    b.emit(make_alu_imm(alu::AND, 2, 1, 2));
    b.emit(make_alu_imm(alu::SETP_EQ, 0, 2, 0));
    b.bra_pred(0, false, odd_b0);
    b.emit(make_mov_imm(4, 0x11));
    b.bra(odd_store);
    b.bind(odd_b0);
    b.emit(make_mov_imm(4, 0x12));
    b.bind(odd_store);
    store(4);
    b.bra(outer_join);

    b.bind(even_path);
    // even lane: bit1 clear -> 0x22, else 0x21
    b.emit(make_alu_imm(alu::AND, 2, 1, 2));
    b.emit(make_alu_imm(alu::SETP_EQ, 0, 2, 0));
    b.bra_pred(0, false, even_b0);
    b.emit(make_mov_imm(4, 0x21));
    b.bra(even_store);
    b.bind(even_b0);
    b.emit(make_mov_imm(4, 0x22));
    b.bind(even_store);
    store(4);
    b.bra(outer_join);

    b.bind(outer_join);
    b.bsync();
    b.emit(make_exit());
    std::string err;
    if (!b.finish(&err)) std::fprintf(stderr, "handwritten nested: %s\n",
                                      err.c_str());
    return b.words();
}

std::vector<uint64_t> handwritten_loop_aisa() {
    using namespace aurora::aisa;
    Builder b;
    const int loop = b.label();
    const int done = b.label();

    auto store_at = [&](int index_reg, int value_reg) {
        b.emit(make_ldc(6, 0x100));
        b.emit(make_ldc(7, 0x104));
        b.emit(make_mov(8, index_reg));
        b.emit(make_mov_imm(24, 1));
        b.emit(make_imad_wide(6, 8, 24, 6));
        b.emit(make_stg(6, value_reg, 0, TYP_U32));
    };

    b.emit(make_s2r(1, SR_LANEID));
    b.emit(make_alu_imm(alu::SHL, 5, 1, 2));       // byte offset
    b.emit(make_alu_imm(alu::AND, 2, 1, 3));
    b.emit(make_alu_imm(alu::IADD, 6, 2, 2));      // limit = 2 + (lane & 3)
    b.emit(make_mov_imm(7, 0));                    // j
    b.emit(make_mov_imm(8, 0));                    // s
    b.bssy(done);
    b.bind(loop);
    b.emit(make_alu(alu::SETP_GE, 2, 7, 6, TYP_U32));
    b.pbreak(2, false);                            // j >= limit
    b.emit(make_alu(alu::IADD, 9, 8, 7));
    b.emit(make_mov_imm(10, 5));
    b.emit(make_alu(alu::SETP_GT, 3, 9, 10, TYP_U32));
    b.pbreak(3, false);                            // s + j > 5
    b.emit(make_alu(alu::IADD, 8, 8, 7));
    b.emit(make_alu_imm(alu::IADD, 7, 7, 1));
    b.bra(loop);
    b.bind(done);
    b.bsync();
    b.emit(make_mov(11, 7));                       // final counter
    b.emit(make_mov(12, 8));                       // final sum
    store_at(5, 11);
    b.emit(make_alu_imm(alu::IADD, 13, 5, 4096));
    store_at(13, 12);
    b.emit(make_exit());
    std::string err;
    if (!b.finish(&err)) std::fprintf(stderr, "handwritten loop: %s\n",
                                      err.c_str());
    return b.words();
}

void test_divergence() {
    struct Case {
        const char* name;
        bool loop;
    } cases[] = {{"divergent_nested.spv", false},
                 {"divergent_loop.spv", true}};

    for (const Case& c : cases) {
        const std::string spv = shader(c.name);
        const std::vector<uint8_t> blob = read_file(spv);
        CHECK(!blob.empty(), (std::string(c.name) + " read").c_str());
        if (blob.empty()) continue;

        aurora::CompileOptions strict;
        strict.reject_non_uniform_branches = true;
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), strict);
        CHECK(lr.result.ok, (std::string(c.name) + ": " +
                             lr.result.error).c_str());
        if (!lr.result.ok) continue;
        maybe_dump(c.loop ? "divergent_loop.after.ll"
                          : "divergent_nested.after.ll",
                   lr.optimized_ir);
        CHECK(lr.result.listing.find("BSSY") != std::string::npos,
              "divergence lowering emits BSSY");
        CHECK(lr.result.listing.find("BSYNC") != std::string::npos,
              "divergence lowering emits BSYNC");
        check_regions(lr.result.code, c.name);
        if (c.loop)
            CHECK(lr.result.listing.find("PBREAK") != std::string::npos,
                  "per-lane loop break emits PBREAK");

        std::vector<uint32_t> compiled, handwritten;
        std::vector<uint32_t> offsets;
        for (const auto& slot : lr.result.bindings)
            offsets.push_back(slot.const_bank_offset);
        CHECK(run_single_buffer(lr.result.code, offsets,
                                lr.result.local_size[0], &compiled),
              "compiled divergence kernel dispatch");
        CHECK(run_single_buffer(c.loop ? handwritten_loop_aisa()
                                       : handwritten_nested_aisa(),
                                {0x100}, 32, &handwritten),
              "hand-written AISA divergence kernel dispatch");
        CHECK(compiled.size() == handwritten.size(),
              (std::string(c.name) +
               ": compiled/hand-written output size mismatch").c_str());
        if (compiled.size() != handwritten.size()) continue;

        int mismatches = 0;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            uint32_t expected = 0;
            if (!c.loop) {
                if (lane & 1u)
                    expected = (lane & 2u) ? 0x11u : 0x12u;
                else
                    expected = (lane & 2u) ? 0x21u : 0x22u;
                if (compiled[lane] != expected) ++mismatches;
            } else {
                const uint32_t limit = 2u + (lane & 3u);
                uint32_t j = 0, s = 0;
                while (j < limit) {
                    if (s + j > 5u) break;
                    s += j;
                    ++j;
                }
                if (compiled[lane] != j) ++mismatches;
                if (compiled[1024 + lane] != s) ++mismatches;
            }
            if (compiled[lane] != handwritten[lane])
                ++mismatches;
            if (c.loop && compiled[1024 + lane] != handwritten[1024 + lane])
                ++mismatches;
        }
        CHECK(mismatches == 0,
              (std::string(c.name) + ": compiled/hand-written/CPU mismatch (" +
               std::to_string(mismatches) + ")").c_str());
        std::printf("  %s: %zu AISA words, %s/%s/%s all 32 lanes\n",
                    c.name, lr.result.code.size(),
                    c.loop ? "PBREAK loop" : "nested if/else",
                    "compiled", "hand-written");
    }
}

aurora::LlvmCompileResult llvm_compile(const std::string& path);

// H1 reproducer: a divergent if/else merges two uniform constants into a phi,
// then branches on the phi.  The phi must be treated as lane-varying and the
// second branch must run inside a mask-stack region, not a bare BRA.P.
void test_divergent_phi() {
    const std::string spv = shader("divergent_phi.spv");
    const std::vector<uint8_t> blob = read_file(spv);
    CHECK(!blob.empty(), "divergent_phi.spv read");
    if (blob.empty()) return;

    aurora::CompileOptions strict;
    strict.reject_non_uniform_branches = true;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), strict);
    maybe_dump("divergent_phi.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("divergent_phi: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.listing.find("BSSY") != std::string::npos,
          "divergent phi branch emits BSSY");
    CHECK(lr.result.listing.find("BSYNC") != std::string::npos,
          "divergent phi branch emits BSYNC");
    check_regions(lr.result.code, "divergent_phi.spv");

    std::vector<uint32_t> compiled;
    std::vector<uint32_t> offsets;
    for (const auto& slot : lr.result.bindings)
        offsets.push_back(slot.const_bank_offset);
    CHECK(run_single_buffer(lr.result.code, offsets, lr.result.local_size[0],
                            &compiled),
          "divergent phi kernel dispatch");

    int mismatches = 0;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const bool odd = (lane & 1u) != 0u;
        const uint32_t want = odd ? 0xAAu : 0xBBu;
        const uint32_t want_tag = odd ? 1u : 2u;
        if (compiled[lane] != want) ++mismatches;
        if (compiled[1024 + lane] != want_tag) ++mismatches;
    }
    CHECK(mismatches == 0,
          ("divergent_phi: CPU mismatch (" + std::to_string(mismatches) +
           ")").c_str());
    std::printf("  divergent_phi.spv: %zu AISA words, phi branch %s, "
                "all 32 lanes\n",
                lr.result.code.size(),
                lr.optimized_ir.find("phi ") != std::string::npos
                    ? "kept a phi"
                    : "optimised to the guard predicate");
}

void test_divergent_early_return() {
    const std::string spv = shader("divergent_early_return.spv");
    const std::vector<uint8_t> blob = read_file(spv);
    CHECK(!blob.empty(), "divergent_early_return.spv read");
    if (blob.empty()) return;

    aurora::CompileOptions strict;
    strict.reject_non_uniform_branches = true;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), strict);
    maybe_dump("divergent_early_return.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok,
          ("divergent_early_return: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.listing.find("BSSY") != std::string::npos &&
              lr.result.listing.find("BSYNC") != std::string::npos,
          "early-return divergence emits BSSY/BSYNC");
    check_regions(lr.result.code, "divergent_early_return.spv");

    std::vector<uint32_t> compiled;
    std::vector<uint32_t> offsets;
    for (const auto& slot : lr.result.bindings)
        offsets.push_back(slot.const_bank_offset);
    CHECK(run_single_buffer(lr.result.code, offsets, lr.result.local_size[0],
                            &compiled),
          "early-return divergence kernel dispatch");

    int mismatches = 0;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const bool odd = (lane & 1u) != 0u;
        const uint32_t want_value = odd ? 0u : lane + 1u;
        const uint32_t want_tag = odd ? 1u : 2u;
        if (compiled[lane] != want_value) ++mismatches;
        if (compiled[1024 + lane] != want_tag) ++mismatches;
    }
    CHECK(mismatches == 0,
          ("divergent_early_return: CPU mismatch (" +
           std::to_string(mismatches) + ")").c_str());
    std::printf("  divergent_early_return.spv: %zu AISA words, all 32 lanes\n",
                lr.result.code.size());
}

// H2: a loop whose preheader is a conditional guard block must be rejected
// loudly.  The restructured source (guard becomes the loop bound) is accepted
// and executes the same per-lane trip counts.
void test_guard_loop() {
    aurora::LlvmCompileResult bad = llvm_compile(shader("guard_loop.spv"));
    CHECK(!bad.result.ok, "guard-as-preheader loop rejected");
    CHECK(bad.result.error.find("preheader") != std::string::npos ||
              bad.result.error.find("unconditional") != std::string::npos,
          "guard-loop diagnostic names the preheader restriction");

    aurora::LlvmCompileResult ok =
        llvm_compile(shader("guard_loop_restructured.spv"));
    CHECK(ok.result.ok, ("restructured guard+loop: " + ok.result.error).c_str());
    if (!ok.result.ok) return;
    check_regions(ok.result.code, "guard_loop_restructured.spv");
    std::vector<uint32_t> got;
    std::vector<uint32_t> offsets;
    for (const auto& slot : ok.result.bindings)
        offsets.push_back(slot.const_bank_offset);
    CHECK(run_single_buffer(ok.result.code, offsets, ok.result.local_size[0],
                            &got),
          "restructured guard+loop dispatch");
    int mismatches = 0;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t want = (lane & 1u) ? (lane & 3u) : 0u;
        if (got[lane] != want) ++mismatches;
    }
    CHECK(mismatches == 0,
          ("restructured guard+loop CPU mismatch (" +
           std::to_string(mismatches) + ")").c_str());
    std::printf("  guard_loop.spv rejected; restructured %zu words, "
                "all 32 lanes\n",
                ok.result.code.size());
}

aurora::LlvmCompileResult llvm_compile(const std::string& path) {
    const std::vector<uint8_t> blob = read_file(path);
    if (blob.empty()) {
        aurora::LlvmCompileResult r;
        r.result.error = "cannot read " + path;
        return r;
    }
    return aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
}

void check_llvm_ok(const std::string& path, const char* label) {
    const aurora::LlvmCompileResult lr = llvm_compile(path);
    CHECK(lr.result.ok, (std::string(label) + ": " +
                         lr.result.error).c_str());
}

void test_vecadd() {
    const std::string spv = shader("vecadd.spv");
    const std::vector<uint8_t> blob = read_file(spv);
    CHECK(!blob.empty(), "vecadd.spv read");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("vecadd.before.ll", lr.spirv_ir);
    maybe_dump("vecadd.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, lr.result.error.c_str());
    if (!lr.result.ok) return;
    CHECK(lr.spirv_ir.find("@aurora.buffer") != std::string::npos,
          "front-end emits @aurora.buffer");
    CHECK(lr.spirv_ir.find("alloca i32") != std::string::npos,
          "front-end emits promotable alloca");
    CHECK(lr.optimized_ir.find("alloca") == std::string::npos,
          "mem2reg removed allocas");
    CHECK(lr.optimized_ir.find("icmp ult") != std::string::npos,
          "guard comparison survives opt");
    CHECK(!lr.opt_path.empty(), "opt path recorded");
    CHECK(lr.opt_passes.find("mem2reg") != std::string::npos,
          "optimization pipeline recorded");
    CHECK(lr.result.local_size[0] == 64, "vecadd local size");
    CHECK(lr.result.bindings.size() == 3, "vecadd binding count");
    if (lr.result.bindings.size() == 3) {
        CHECK(lr.result.bindings[0].const_bank_offset == 0x100, "slot 0");
        CHECK(lr.result.bindings[1].const_bank_offset == 0x110, "slot 1");
        CHECK(lr.result.bindings[2].const_bank_offset == 0x120, "slot 2");
    }
    CHECK(!lr.result.code.empty(), "vecadd produced code");
    CHECK(!lr.result.warnings.empty(), "LLVM path records a warning");
    check_llvm_ok(spv, "vecadd");

    std::vector<uint8_t> out;
    uint64_t insns = 0;
    CHECK(run_vecadd(lr.result, &out, &insns), "vecadd dispatch");
    int bad = 0;
    for (uint32_t i = 0; i < 1024; ++i) {
        const float expect =
            2.0f * static_cast<float>(i) + (1000.0f + static_cast<float>(i));
        if (get_f32(out, 4 * i) != expect) ++bad;
    }
    CHECK(bad == 0, ("vecadd mismatches: " + std::to_string(bad)).c_str());
    std::printf("  vecadd/LLVM: %zu AISA words, %llu warp instructions, "
                "1024/1024 ok\n",
                lr.result.code.size(),
                static_cast<unsigned long long>(insns));
}

void test_saxpy() {
    const std::string spv = shader("saxpy.spv");
    const std::vector<uint8_t> blob = read_file(spv);
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("saxpy.before.ll", lr.spirv_ir);
    maybe_dump("saxpy.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, lr.result.error.c_str());
    if (!lr.result.ok) return;
    CHECK(lr.optimized_ir.find("phi") != std::string::npos,
          "mem2reg produced loop phis");
    check_llvm_ok(spv, "saxpy");
    std::vector<uint8_t> out;
    uint64_t insns = 0;
    CHECK(run_saxpy(lr.result, &out, &insns), "saxpy dispatch");
    int bad = 0;
    for (uint32_t i = 0; i < 1024; ++i) {
        const float expect = 2.0f * static_cast<float>(i);
        if (get_f32(out, 4 * i) != expect) ++bad;
    }
    CHECK(bad == 0, ("saxpy mismatches: " + std::to_string(bad)).c_str());
    std::printf("  saxpy/LLVM: %zu AISA words, %llu warp instructions, "
                "1024/1024 ok\n",
                lr.result.code.size(),
                static_cast<unsigned long long>(insns));
}

void test_shared_memory() {
    aurora::LlvmCompileResult lr = llvm_compile(shader("shared_rotate.spv"));
    CHECK(lr.result.ok, lr.result.error.c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.smem_bytes == 256, "shared_rotate smem size");
    CHECK(lr.result.bindings.size() == 2, "shared_rotate bindings");
    CHECK(lr.spirv_ir.find("@aurora.shared") != std::string::npos,
          "workgroup memory uses @aurora.shared");
    CHECK(lr.spirv_ir.find("@aurora.barrier") != std::string::npos,
          "OpControlBarrier becomes @aurora.barrier");
    check_llvm_ok(shader("shared_rotate.spv"), "shared_rotate");
    std::printf("  shared_rotate/LLVM: LDS/STS + BAR.SYNC, %u smem bytes\n",
                lr.result.smem_bytes);
}

void test_llm() {
    const char* names[] = {"gemv_int8.spv", "gemv_fp16.spv",
                           "llm_features.spv"};
    for (const char* name : names) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(name));
        CHECK(lr.result.ok, (std::string(name) + ": " +
                             lr.result.error).c_str());
        check_llvm_ok(shader(name), name);
    }
    aurora::LlvmCompileResult dot = llvm_compile(shader("llm_features.spv"));
    if (dot.result.ok) {
        CHECK(dot.spirv_ir.find("@aurora.dot_i8") != std::string::npos,
              "packed int8 dot intrinsic emitted");
        CHECK(dot.spirv_ir.find("@aurora.f16_to_f32") != std::string::npos,
              "fp16 conversion intrinsic emitted");
    }
}

void test_glsl_std450() {
    // Float sweep: clamp/min/max/sqrt/abs/floor/ceil/trunc/fract.
    aurora::LlvmCompileResult fm = llvm_compile(shader("glsl_math.spv"));
    CHECK(fm.result.ok, ("glsl_math: " + fm.result.error).c_str());
    if (fm.result.ok) {
        CHECK(fm.result.bindings.size() == 1, "glsl_math one binding");
        const char* needed[] = {"FMIN", "FMAX", "FSQRT", "FABS",
                                "F2I.S32", "I2F.S32", "FSEL"};
        for (const char* op : needed)
            CHECK(fm.result.listing.find(op) != std::string::npos,
                  (std::string("glsl_math emits ") + op).c_str());
        const float values[16] = {-3.75f, -2.0f, -1.5f, -0.75f, -0.5f,
                                  -0.25f, 0.0f,  0.25f,  0.5f,   1.5f,
                                  2.0f,   2.75f, 3.0f,  4.5f,   7.25f,
                                  10.0f};
        std::vector<uint8_t> in(32 * 4), out;
        for (uint32_t i = 0; i < 32; ++i)
            std::memcpy(in.data() + 4 * i, &values[i % 16], 4);
        uint64_t insns = 0;
        CHECK(run_buffer_kernel(fm.result, in, &out, &insns),
              "glsl_math dispatch");
        int bad = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            const float x = values[i % 16];
            const float clamped = std::fmax(-2.0f, std::fmin(x, 3.0f));
            const float rooted = std::fmin(
                clamped, std::sqrt(std::fabs(clamped)));
            const float y = std::fmax(rooted, std::floor(clamped));
            const float expect = y + (x - std::floor(x)) +
                                 std::ceil(x * 0.5f) + std::trunc(x * 0.5f);
            float got = 0.0f;
            std::memcpy(&got, out.data() + 4 * i, 4);
            if (got != expect) ++bad;
        }
        CHECK(bad == 0,
              ("glsl_math mismatches: " + std::to_string(bad)).c_str());
        std::printf("  glsl_math/LLVM: %zu AISA words, %llu warp "
                    "instructions, 32/32 ok\n",
                    fm.result.code.size(),
                    static_cast<unsigned long long>(insns));
    }

    // Integer sweep: SAbs + signed min/max/clamp.
    aurora::LlvmCompileResult im = llvm_compile(shader("glsl_int.spv"));
    CHECK(im.result.ok, ("glsl_int: " + im.result.error).c_str());
    if (im.result.ok) {
        for (const char* op : {"IABS", "MIN", "MAX"})
            CHECK(im.result.listing.find(op) != std::string::npos,
                  (std::string("glsl_int emits ") + op).c_str());
        const int32_t values[13] = {-1500, -1000, -999, -64, -7, -1, 0,
                                    1,     7,     64,   999, 1000, 1500};
        std::vector<uint8_t> in(32 * 4), out;
        for (uint32_t i = 0; i < 32; ++i)
            std::memcpy(in.data() + 4 * i, &values[i % 13], 4);
        uint64_t insns = 0;
        CHECK(run_buffer_kernel(im.result, in, &out, &insns),
              "glsl_int dispatch");
        int bad = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            const int32_t x = values[i % 13];
            const int32_t expect = std::min(std::abs(x), 1000);
            int32_t got = 0;
            std::memcpy(&got, out.data() + 4 * i, 4);
            if (got != expect) ++bad;
        }
        CHECK(bad == 0,
              ("glsl_int mismatches: " + std::to_string(bad)).c_str());
        std::printf("  glsl_int/LLVM: %zu AISA words, %llu warp "
                    "instructions, 32/32 ok\n",
                    im.result.code.size(),
                    static_cast<unsigned long long>(insns));
    }
}

void test_switch() {
    aurora::LlvmCompileResult sw = llvm_compile(shader("switch.spv"));
    CHECK(sw.result.ok, ("switch: " + sw.result.error).c_str());
    if (!sw.result.ok) return;
    CHECK(sw.result.listing.find("SETP.EQ") != std::string::npos,
          "OpSwitch lowers to equality tests");
    std::vector<uint8_t> in(6 * 32 * 4, 0), out;
    uint64_t insns = 0;
    CHECK(run_buffer_kernel(sw.result, in, &out, &insns, 6),
          "switch dispatch");
    int bad = 0;
    for (uint32_t i = 0; i < 6 * 32; ++i) {
        const int32_t group = static_cast<int32_t>(i / 32);
        const int32_t expect = group < 5 ? 10 + group : 99;
        int32_t got = 0;
        std::memcpy(&got, out.data() + 4 * i, 4);
        if (got != expect) ++bad;
    }
    CHECK(bad == 0, ("switch mismatches: " + std::to_string(bad)).c_str());
    std::printf("  switch/LLVM: %zu AISA words, %llu warp instructions, "
                "6/6 workgroups ok\n",
                sw.result.code.size(),
                static_cast<unsigned long long>(insns));
}


// ---------------------------------------------------------------------------
// Matrix / helper-function / specialization-constant breadth (G2)
// ---------------------------------------------------------------------------

static float read_f32(const std::vector<uint8_t>& v, size_t off) {
    float f = 0.0f;
    std::memcpy(&f, v.data() + off, 4);
    return f;
}

static void write_f32(std::vector<uint8_t>* v, size_t off, float f) {
    std::memcpy(v->data() + off, &f, 4);
}

// Run a compute shader with three storage buffers (the matrix kernel).
static bool run_three_buffer_kernel(const aurora::CompileResult& cr,
                                    const std::vector<uint8_t>& in0,
                                    const std::vector<uint8_t>& in1,
                                    size_t out_bytes,
                                    std::vector<uint8_t>* out,
                                    uint64_t* instructions) {
    aurora::Memory mem;
    std::string err;
    const uint64_t a = mem.allocate(in0.size(), 16, &err);
    const uint64_t b = mem.allocate(in1.size(), 16, &err);
    const uint64_t c = mem.allocate(std::max<size_t>(out_bytes, 16), 16,
                                    &err);
    if (!a || !b || !c) return false;
    if (!mem.write(a, in0.data(), in0.size(), &err) ||
        !mem.write(b, in1.data(), in1.size(), &err))
        return false;
    std::vector<uint8_t> zero(std::max<size_t>(out_bytes, 16), 0);
    if (!mem.write(c, zero.data(), zero.size(), &err)) return false;
    aurora::Kernel k;
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = cr.local_size[0];
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    const uint64_t addrs[3] = {a, b, c};
    for (size_t i = 0; i < cr.bindings.size() && i < 3; ++i) {
        put_u64(k.constants, cr.bindings[i].const_bank_offset, addrs[i]);
        put_u64(k.constants, cr.bindings[i].const_bank_offset + 8,
                in0.size());
    }
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "matrix dispatch: %s\n",
                     r.fault.message.c_str());
        return false;
    }
    if (instructions) *instructions = r.instructions;
    out->assign(out_bytes, 0);
    return mem.read(c, out->data(), out->size(), &err);
}

void test_nonuniform_switch() {
    aurora::LlvmCompileResult ns =
        llvm_compile(shader("nonuniform_switch.spv"));
    CHECK(ns.result.ok,
          ("nonuniform_switch: " + ns.result.error).c_str());
    if (!ns.result.ok) return;
    std::string err;
    CHECK(check_region_structure(ns.result.code, &err),
          ("nonuniform switch region structure: " + err).c_str());
    const uint32_t lanes = 128;
    std::vector<uint8_t> in(lanes * 4, 0), out;
    uint64_t insns = 0;
    CHECK(run_buffer_kernel(ns.result, in, &out, &insns, lanes / 32),
          "non-uniform switch dispatch");
    int bad = 0;
    for (uint32_t i = 0; i < lanes; ++i) {
        const uint32_t s = (i % 32u) & 3u;
        const int32_t expect =
            s == 0 ? 10 : (s == 1 ? 30 : (s == 2 ? -20 : 99));
        int32_t got = 0;
        std::memcpy(&got, out.data() + 4 * i, 4);
        if (got != expect) ++bad;
    }
    CHECK(bad == 0,
          ("non-uniform switch mismatches: " + std::to_string(bad)).c_str());
    std::printf("  nonuniform_switch/LLVM: %zu AISA words, %llu warp "
                "instructions, 128/128 lanes ok\n",
                ns.result.code.size(),
                static_cast<unsigned long long>(insns));
}

void test_matrices() {
    aurora::LlvmCompileResult lr = llvm_compile(shader("matrix_ops.spv"));
    maybe_dump("matrix_ops.before.ll", lr.spirv_ir);
    maybe_dump("matrix_ops.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("matrix_ops: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.bindings.size() == 3, "matrix_ops binding count");
    CHECK(lr.spirv_ir.find("fmul float") != std::string::npos,
          "matrix lowering scalarises to fmul");
    CHECK(lr.optimized_ir.find("alloca") == std::string::npos,
          "SROA/mem2reg removed matrix function variables");
    CHECK(lr.spirv_ir.find("load float") != std::string::npos,
          "matrix loads are scalar");
    check_llvm_ok(shader("matrix_ops.spv"), "matrix_ops");

    // std430 layouts from the SPIR-V member offsets:
    //   Inputs0: A@0 (mat4, stride 16), B@64, v@128
    //   Inputs1: N@0 (mat3, stride 16), M@48, w@96
    //   Outputs: tm@0, nn@64, mv@112, vm@128, nw@144, ntw@160,
    //            scale@176, diag@192
    std::vector<uint8_t> in0(4096, 0), in1(4096, 0), out;
    auto put_mat = [](std::vector<uint8_t>* buf, size_t base, int cols,
                      int rows, int stride, auto value) {
        for (int c = 0; c < cols; ++c)
            for (int r = 0; r < rows; ++r)
                write_f32(buf, base + static_cast<size_t>(c) * stride +
                                    static_cast<size_t>(r) * 4,
                          value(c, r));
    };
    auto A = [](int c, int r) {
        return static_cast<float>(0.5 + c * 1.0 + r * 0.25);
    };
    auto B = [](int c, int r) {
        return static_cast<float>(-0.25 + c * 0.5 - r * 0.75);
    };
    auto N = [](int c, int r) {
        return static_cast<float>(0.1 + c * 0.3 + r * 0.2);
    };
    auto Mm = [](int c, int r) {
        return static_cast<float>(0.7 - c * 0.15 + r * 0.05);
    };
    put_mat(&in0, 0, 4, 4, 16, A);
    put_mat(&in0, 64, 4, 4, 16, B);
    const float v[4] = {0.25f, -1.5f, 2.0f, 0.75f};
    for (int c = 0; c < 4; ++c) write_f32(&in0, 128 + 4 * c, v[c]);
    put_mat(&in1, 0, 3, 3, 16, N);
    put_mat(&in1, 48, 3, 3, 16, Mm);
    const float w[3] = {1.5f, -0.5f, 2.5f};
    for (int c = 0; c < 3; ++c) write_f32(&in1, 96 + 4 * c, w[c]);

    uint64_t insns = 0;
    CHECK(run_three_buffer_kernel(lr.result, in0, in1, 4096, &out, &insns),
          "matrix_ops dispatch");

    auto out_at = [&](size_t word) { return read_f32(out, word * 4); };
    int bad = 0;
    // transpose(A): tm(col r, row c) = A(col c, row r)
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            const float want = A(c, r);
            const float got = out_at(static_cast<size_t>(r) * 4 + c);
            if (got != want) ++bad;
        }
    // N * M
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r) {
            float want = 0.0f;
            for (int k = 0; k < 3; ++k)
                want = (k == 0) ? N(k, r) * Mm(c, k)
                                : want + N(k, r) * Mm(c, k);
            const float got = out_at(16 + static_cast<size_t>(c) * 4 + r);
            if (got != want) ++bad;
        }
    // A * v
    for (int r = 0; r < 4; ++r) {
        float want = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const float term = A(c, r) * v[c];
            want = (c == 0) ? term : want + term;
        }
        if (out_at(28 + r) != want) ++bad;
    }
    // v * A
    for (int c = 0; c < 4; ++c) {
        float want = 0.0f;
        for (int r = 0; r < 4; ++r) {
            const float term = v[r] * A(c, r);
            want = (r == 0) ? term : want + term;
        }
        if (out_at(32 + c) != want) ++bad;
    }
    // N * w
    for (int r = 0; r < 3; ++r) {
        float want = 0.0f;
        for (int c = 0; c < 3; ++c) {
            const float term = N(c, r) * w[c];
            want = (c == 0) ? term : want + term;
        }
        if (out_at(36 + r) != want) ++bad;
    }
    // transpose(N) * w
    for (int r = 0; r < 3; ++r) {
        float want = 0.0f;
        for (int c = 0; c < 3; ++c) {
            const float term = N(r, c) * w[c];
            want = (c == 0) ? term : want + term;
        }
        if (out_at(40 + r) != want) ++bad;
    }
    // (A * 2) * v
    for (int r = 0; r < 4; ++r) {
        float want = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const float term = (A(c, r) * 2.0f) * v[c];
            want = (c == 0) ? term : want + term;
        }
        if (out_at(44 + r) != want) ++bad;
    }
    // diag(N)
    const float diag = N(0, 0) + N(1, 1) + N(2, 2);
    if (out_at(48) != diag) ++bad;
    CHECK(bad == 0, ("matrix_ops differential mismatches: " +
                     std::to_string(bad)).c_str());
    std::printf("  matrix_ops/LLVM: %zu AISA words, %llu warp instructions, "
                "mat4/mat3 differential\n",
                lr.result.code.size(),
                static_cast<unsigned long long>(insns));
}

void test_helper_functions() {
    aurora::LlvmCompileResult lr = llvm_compile(shader("helper_functions.spv"));
    CHECK(lr.result.ok, ("helper_functions: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    maybe_dump("helper_functions.before.ll", lr.spirv_ir);
    maybe_dump("helper_functions.after.ll", lr.optimized_ir);
    CHECK(lr.spirv_ir.find("call ") != std::string::npos,
          "front-end emits LLVM helper calls");
    CHECK(lr.spirv_ir.find("define internal") != std::string::npos,
          "helper functions are emitted as internal definitions");
    CHECK(lr.optimized_ir.find("@fn") == std::string::npos,
          "always-inline expanded every helper call");
    CHECK(lr.optimized_ir.find("define void @main") != std::string::npos &&
              lr.optimized_ir.find("define internal") == std::string::npos,
          "globaldce removed helper definitions");
    CHECK(lr.optimized_ir.find("alloca") == std::string::npos,
          "SROA removed helper argument/alloca traffic");
    check_llvm_ok(shader("helper_functions.spv"), "helper_functions");

    const float values[8] = {-2.0f, -1.5f, -0.75f, 0.0f,
                             0.25f, 0.5f,  1.0f,   2.0f};
    std::vector<uint8_t> in(32 * 4, 0), out;
    for (uint32_t i = 0; i < 32; ++i)
        write_f32(&in, 4 * i, values[i % 8]);
    uint64_t insns = 0;
    CHECK(run_buffer_kernel(lr.result, in, &out, &insns),
          "helper_functions dispatch");
    auto sat = [](float x) { return std::fmin(1.0f, std::fmax(0.0f, x)); };
    int bad = 0;
    for (uint32_t i = 0; i < 32; ++i) {
        const float x = values[i % 8];
        const float s = sat(x);
        // q = transpose(m) * p, m columns are (1,0,0,0), (0,2,0,0),
        // (0,0,3,0), (0.1,0.2,0.3,1); p = (x,0.5,-1,1).
        const float q0 = x;
        const float q1 = 1.0f;
        const float q2 = -3.0f;
        const float c0 = q0 * s + s;
        const float c1 = q1 * s + s;
        const float c2 = q2 * s + s;
        const float want = sat(c0) + c1 * 0.5f + c2 * 0.25f;
        const float got = read_f32(out, 4 * i);
        if (got != want) ++bad;
    }
    CHECK(bad == 0, ("helper_functions mismatches: " +
                     std::to_string(bad)).c_str());
    std::printf("  helper_functions/LLVM: %zu AISA words, %llu warp "
                "instructions, 32/32 ok (scalar/vector/matrix helpers)\n",
                lr.result.code.size(),
                static_cast<unsigned long long>(insns));
}

void test_spec_constants() {
    aurora::LlvmCompileResult lr = llvm_compile(shader("spec_const.spv"));
    CHECK(lr.result.ok, ("spec_const: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    const float values[8] = {-2.0f, -1.0f, 0.0f, 0.5f,
                             1.0f,  2.0f,  3.5f, 10.0f};
    std::vector<uint8_t> in(32 * 4, 0), out;
    for (uint32_t i = 0; i < 32; ++i)
        write_f32(&in, 4 * i, values[i % 8]);
    uint64_t insns = 0;
    CHECK(run_buffer_kernel(lr.result, in, &out, &insns),
          "spec_const dispatch");
    int bad = 0;
    for (uint32_t i = 0; i < 32; ++i) {
        const float want = values[i % 8] * 3.0f + 1.25f;
        if (read_f32(out, 4 * i) != want) ++bad;
    }
    CHECK(bad == 0,
          ("spec_const mismatches: " + std::to_string(bad)).c_str());
    std::printf("  spec_const/LLVM: %zu AISA words, %llu warp instructions, "
                "default specialization values\n",
                lr.result.code.size(),
                static_cast<unsigned long long>(insns));
}

void test_fragment_builtins_compiler() {
    // Interface block with a matrix member: member locations and matrix
    // columns occupy consecutive 16-byte location slots.
    {
        const std::vector<uint8_t> vb =
            read_file(shader("core_interface.vert.spv"));
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(vb.data(), vb.size(), {});
        CHECK(lr.result.ok,
              ("core_interface.vert: " + lr.result.error).c_str());
        if (lr.result.ok) {
            std::vector<uint32_t> locs =
                lr.result.graphics.output_locations;
            std::sort(locs.begin(), locs.end());
            CHECK(locs == std::vector<uint32_t>({0, 1, 2, 3}),
                  "interface block/matrix vertex outputs map to locations "
                  "0,1,2,3");
        }
        const std::vector<uint8_t> fb =
            read_file(shader("core_interface.frag.spv"));
        aurora::LlvmCompileResult fr =
            aurora::compile_spirv_llvm(fb.data(), fb.size(), {});
        CHECK(fr.result.ok,
              ("core_interface.frag: " + fr.result.error).c_str());
        if (fr.result.ok) {
            std::vector<uint32_t> locs =
                fr.result.graphics.input_locations;
            std::sort(locs.begin(), locs.end());
            CHECK(locs == std::vector<uint32_t>({0, 1, 2, 3}),
                  "interface block/matrix fragment inputs map to locations "
                  "0,1,2,3");
        }
    }
    // Output variable initializer compiles on both stages.
    {
        const std::vector<uint8_t> vb =
            read_file(shader("core_output_init.vert.spv"));
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(vb.data(), vb.size(), {});
        CHECK(lr.result.ok,
              ("core_output_init.vert: " + lr.result.error).c_str());
        const std::vector<uint8_t> fb =
            read_file(shader("core_output_init.frag.spv"));
        aurora::LlvmCompileResult fr =
            aurora::compile_spirv_llvm(fb.data(), fb.size(), {});
        CHECK(fr.result.ok,
              ("core_output_init.frag: " + fr.result.error).c_str());
    }
    // gl_PointCoord metadata and fragment staging block.
    {
        const std::vector<uint8_t> blob =
            read_file(shader("core_point_coord.frag.spv"));
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok,
              ("core_point_coord.frag: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.graphics.has_point_coord &&
                      lr.result.graphics.point_coord_offset >= 32,
                  "gl_PointCoord reserves its fragment staging block");
        }
    }
    // InterpolateAtOffset/Sample compile at 4x; InterpolateAtCentroid is
    // rejected loudly.
    {
        const std::vector<uint8_t> blob =
            read_file(shader("fragment_interp_offset.frag.spv"));
        aurora::CompileOptions opts;
        opts.fragment_samples = 4;
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), opts);
        CHECK(lr.result.ok,
              ("fragment_interp_offset.frag: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.graphics.has_sample_builtins &&
                      lr.result.graphics.has_derivatives,
                  "InterpolateAtOffset/Sample reserve derivative and "
                  "sample-anchor staging");
        }
        const std::vector<uint8_t> bad =
            read_file(shader("fragment_interp_centroid_bad.frag.spv"));
        aurora::LlvmCompileResult br =
            aurora::compile_spirv_llvm(bad.data(), bad.size(), opts);
        CHECK(!br.result.ok &&
                  br.result.error.find("InterpolateAtCentroid") !=
                      std::string::npos,
              "InterpolateAtCentroid rejected loudly");
    }
    // Private scalar initializer + OpCopyMemory execute with the initialized
    // value (the graphics variable_init.private.float regression).
    {
        const std::vector<uint8_t> blob =
            read_file(shader("fragment_private_init.spv"));
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok,
              ("fragment_private_init.spv: " + lr.result.error).c_str());
        if (lr.result.ok) {
            std::vector<uint32_t> offsets;
            for (const auto& slot : lr.result.bindings)
                offsets.push_back(slot.const_bank_offset);
            std::vector<uint32_t> out;
            CHECK(run_single_buffer(lr.result.code, offsets,
                                    lr.result.local_size[0], &out),
                  "private initializer/OpCopyMemory dispatch");
            CHECK(!out.empty() && out[0] == 1,
                  "Private scalar initializer and OpCopyMemory produce 1");
        }
    }
    // Decoration group expands DescriptorSet/Binding onto the target.
    {
        const std::vector<uint8_t> blob =
            read_file(shader("fragment_decoration_group.spv"));
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok,
              ("fragment_decoration_group.spv: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.bindings.size() == 1 &&
                      lr.result.bindings[0].set == 0 &&
                      lr.result.bindings[0].binding == 0,
                  "decoration group applies DescriptorSet 0/Binding 0");
        }
    }
    // A module with both vertex and fragment entry points selects by
    // execution model and rejects ambiguous selection.
    {
        const std::vector<uint8_t> blob =
            read_file(shader("fragment_two_entries.spv"));
        aurora::LlvmCompileResult amb =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!amb.result.ok &&
                  amb.result.error.find("multiple OpEntryPoint") !=
                      std::string::npos,
              "two-entry module requires stage/entry selection");
        aurora::CompileOptions vo;
        vo.execution_model = 0;  // Vertex
        aurora::LlvmCompileResult vr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), vo);
        CHECK(vr.result.ok &&
                  static_cast<uint32_t>(vr.result.graphics.stage) ==
                      aurora::GraphicsInfo::Vertex,
              ("two-entry module selects vertex: " + vr.result.error).c_str());
        aurora::CompileOptions fo;
        fo.execution_model = 4;  // Fragment
        aurora::LlvmCompileResult fr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), fo);
        CHECK(fr.result.ok &&
                  static_cast<uint32_t>(fr.result.graphics.stage) ==
                      aurora::GraphicsInfo::Fragment,
              ("two-entry module selects fragment: " + fr.result.error).c_str());
    }
    std::printf("  fragment builtins: interface matrix, output init, "
                "PointCoord, InterpolateAt, decoration groups, multi-entry "
                "ok\n");
}

void test_matrix_graphics() {
    aurora::LlvmCompileResult lr =
        llvm_compile(shader("mat_transform.vert.spv"));
    CHECK(lr.result.ok,
          ("mat_transform.vert: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(static_cast<uint32_t>(lr.result.graphics.stage) ==
              aurora::GraphicsInfo::Vertex,
          "mat_transform is a vertex stage");
    CHECK(lr.result.graphics.has_position, "mat_transform writes gl_Position");
    CHECK(lr.result.graphics.push_constant_bytes == 48,
          "mat3 push constant is 48 bytes with std430 stride");
    CHECK(lr.result.graphics.input_stride == 32,
          "mat_transform vertex input stride");
    CHECK(lr.spirv_ir.find("@aurora.push_f32") != std::string::npos,
          "push-constant matrix loads use the scalar push path");
    CHECK(lr.spirv_ir.find("fmul float") != std::string::npos,
          "push-constant matrix*vector scalarised");
    check_llvm_ok(shader("mat_transform.vert.spv"), "mat_transform.vert");
    std::printf("  mat_transform.vert: vertex-stage mat3 * vec3, 92-word "
                "staging path\n");

    // Execute the vertex stage directly through the graphics staging ABI.
    constexpr uint32_t kThreads = 64;
    constexpr uint32_t kRecord = 32;
    aurora::Memory mem;
    std::string err;
    const uint64_t in_base = mem.allocate(kThreads * kRecord, 16, &err);
    const uint64_t out_base = mem.allocate(kThreads * kRecord, 16, &err);
    CHECK(in_base && out_base, "mat_transform staging allocations");
    if (!in_base || !out_base) return;
    std::vector<uint8_t> staged(kThreads * kRecord, 0);
    for (uint32_t tid = 0; tid < kThreads; ++tid) {
        const float pos[3] = {static_cast<float>(tid % 5) - 2.0f,
                              static_cast<float>(tid % 7) - 3.0f, 0.5f};
        const float col[3] = {0.25f * static_cast<float>(tid % 3),
                              0.5f * static_cast<float>(tid % 4),
                              1.0f - 0.125f * static_cast<float>(tid % 5)};
        for (int i = 0; i < 3; ++i) {
            write_f32(&staged, tid * kRecord + 4 * i, pos[i]);
            write_f32(&staged, tid * kRecord + 16 + 4 * i, col[i]);
        }
    }
    CHECK(mem.write(in_base, staged.data(), staged.size(), &err),
          "mat_transform input staging");
    std::fill(staged.begin(), staged.end(), 0);
    CHECK(mem.write(out_base, staged.data(), staged.size(), &err),
          "mat_transform output staging");

    aurora::Kernel vk;
    vk.code = lr.result.code;
    vk.entry_pc = lr.result.entry_pc[0];
    vk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    vk.smem_bytes = lr.result.smem_bytes;
    vk.num_gprs = lr.result.num_gprs;
    vk.launch.grid[0] = 1;
    vk.launch.grid[1] = 1;
    vk.launch.grid[2] = 1;
    vk.launch.block[0] = kThreads;
    vk.launch.block[1] = 1;
    vk.launch.block[2] = 1;
    put_u64(vk.constants, aurora::abi::GRAPHICS_IN_BASE, in_base);
    put_u32(vk.constants, aurora::abi::GRAPHICS_IN_STRIDE, kRecord);
    put_u64(vk.constants, aurora::abi::GRAPHICS_OUT_BASE, out_base);
    put_u32(vk.constants, aurora::abi::GRAPHICS_OUT_STRIDE, kRecord);
    put_u32(vk.constants, aurora::abi::GRAPHICS_INVOCATION_COUNT, kThreads);
    put_u32(vk.constants, aurora::abi::GRAPHICS_VERTEX_INDEX_BASE, 0);
    put_u32(vk.constants, aurora::abi::HEADER_GRID, 1);
    put_u32(vk.constants, aurora::abi::HEADER_GRID + 4, 1);
    put_u32(vk.constants, aurora::abi::HEADER_GRID + 8, 1);
    put_u32(vk.constants, aurora::abi::HEADER_BLOCK, kThreads);
    put_u32(vk.constants, aurora::abi::HEADER_BLOCK + 4, 1);
    put_u32(vk.constants, aurora::abi::HEADER_BLOCK + 8, 1);
    put_u32(vk.constants, aurora::abi::HEADER_SMEM, 0);
    auto M = [](int c, int r) {
        return static_cast<float>(0.5 + c * 0.1 + r * 0.25);
    };
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r)
            put_f32(vk.constants, aurora::abi::PUSH_CONSTANT + c * 16 + r * 4,
                    M(c, r));
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult vr = backend->dispatch(vk, mem);
    CHECK(vr.ok, ("mat_transform vertex dispatch: " +
                  vr.fault.message).c_str());
    if (vr.ok) {
        std::vector<uint8_t> out(kThreads * kRecord, 0);
        CHECK(mem.read(out_base, out.data(), out.size(), &err),
              "mat_transform output readback");
        int bad = 0;
        for (uint32_t tid = 0; tid < kThreads; ++tid) {
            const float pos[3] = {static_cast<float>(tid % 5) - 2.0f,
                                  static_cast<float>(tid % 7) - 3.0f, 0.5f};
            for (int r = 0; r < 3; ++r) {
                float want = 0.0f;
                for (int c = 0; c < 3; ++c) {
                    const float term = M(c, r) * pos[c];
                    want = c == 0 ? term : want + term;
                }
                if (read_f32(out, tid * kRecord + 4 * r) != want) ++bad;
            }
            if (read_f32(out, tid * kRecord + 12) != 1.0f) ++bad;
            // vColor passes through at output location 0 (byte 16).
            const float c0 = 0.25f * static_cast<float>(tid % 3);
            const float c1 = 0.5f * static_cast<float>(tid % 4);
            const float c2 = 1.0f - 0.125f * static_cast<float>(tid % 5);
            if (read_f32(out, tid * kRecord + 16) != c0) ++bad;
            if (read_f32(out, tid * kRecord + 20) != c1) ++bad;
            if (read_f32(out, tid * kRecord + 24) != c2) ++bad;
        }
        CHECK(bad == 0, ("mat_transform vertex mismatches: " +
                         std::to_string(bad)).c_str());
    }
    std::printf("  mat_transform.vert: %llu warp instructions, 64/64 vertex "
                "records match\n",
                static_cast<unsigned long long>(vr.instructions));
}

// User-defined ClipDistance/CullDistance vertex outputs: staging metadata,
// layout preservation when absent, combined limit and fragment-read rejects.
void test_clip_cull_distances() {
    auto basic = llvm_compile(shader("clip_basic.vert.spv"));
    CHECK(basic.result.ok,
          ("clip_basic.vert: " + basic.result.error).c_str());
    if (basic.result.ok) {
        const auto& g = basic.result.graphics;
        CHECK(g.has_clip_distance && g.clip_distance_count == 1 &&
                  g.clip_distance_offset == 32 && !g.has_cull_distance,
              "clip_basic: clip block after varyings at 32");
        CHECK(g.output_stride == 64,
              "clip_basic: stride includes the 32-byte clip region");
        CHECK(basic.result.uses_shader_clip_distance &&
                  !basic.result.uses_shader_cull_distance,
              "clip_basic: shaderClipDistance feature metadata");
        CHECK(!basic.result.code.empty(), "clip_basic emits AISA");
    }
    auto multi = llvm_compile(shader("clip_multi.vert.spv"));
    CHECK(multi.result.ok,
          ("clip_multi.vert: " + multi.result.error).c_str());
    if (multi.result.ok) {
        const auto& g = multi.result.graphics;
        CHECK(g.has_clip_distance && g.clip_distance_count == 2 &&
                  g.clip_distance_offset == 32 && g.output_stride == 64,
              "clip_multi: two clip planes share the 32-byte block");
    }
    auto both = llvm_compile(shader("clip_cull.vert.spv"));
    CHECK(both.result.ok,
          ("clip_cull.vert: " + both.result.error).c_str());
    if (both.result.ok) {
        const auto& g = both.result.graphics;
        CHECK(g.has_clip_distance && g.clip_distance_count == 1 &&
                  g.clip_distance_offset == 32 && g.has_cull_distance &&
                  g.cull_distance_count == 1 && g.cull_distance_offset == 64 &&
                  g.output_stride == 96,
              "clip_cull: clip then cull blocks after varyings");
        CHECK(both.result.uses_shader_clip_distance &&
                  both.result.uses_shader_cull_distance,
              "clip_cull: both feature flags recorded");
    }
    auto cull = llvm_compile(shader("clip_cull_discard.vert.spv"));
    CHECK(cull.result.ok,
          ("clip_cull_discard.vert: " + cull.result.error).c_str());
    if (cull.result.ok) {
        const auto& g = cull.result.graphics;
        CHECK(!g.has_clip_distance && g.has_cull_distance &&
                  g.cull_distance_count == 1 &&
                  g.cull_distance_offset == 32 && g.output_stride == 64,
              "cull-only: cull block starts after varyings");
        CHECK(cull.result.uses_shader_cull_distance &&
                  !cull.result.uses_shader_clip_distance,
              "cull-only: shaderCullDistance metadata");
    }
    auto plain = llvm_compile(shader("core_rast.vert.spv"));
    CHECK(plain.result.ok,
          ("core_rast.vert: " + plain.result.error).c_str());
    if (plain.result.ok) {
        const auto& g = plain.result.graphics;
        CHECK(!g.has_clip_distance && !g.has_cull_distance &&
                  g.output_stride == 32,
              "clip/cull-disabled vertex layout stays unchanged");
        CHECK(!plain.result.uses_shader_clip_distance &&
                  !plain.result.uses_shader_cull_distance,
              "clip/cull-disabled feature metadata stays clear");
    }
    auto combined = llvm_compile(shader("clip_bad_combined.vert.spv"));
    CHECK(!combined.result.ok &&
              combined.result.error.find("maxCombinedClipAndCullDistances") !=
                  std::string::npos,
          "combined clip/cull array size >8 rejected loudly");
    auto frag = llvm_compile(shader("clip_bad_frag.frag.spv"));
    CHECK(!frag.result.ok &&
              frag.result.error.find("fragment input reads are not supported") !=
                  std::string::npos,
          "fragment gl_ClipDistance input rejected loudly");
    const std::vector<uint8_t> bad_size =
        read_file(shader("clip_bad_size.vert.spv"));
    if (!bad_size.empty()) {
        aurora::LlvmCompileResult bad =
            aurora::compile_spirv_llvm(bad_size.data(), bad_size.size(), {});
        CHECK(!bad.result.ok &&
                  bad.result.error.find("array of 1..8 32-bit floats") !=
                      std::string::npos,
              "ClipDistance array size 9 rejected loudly");
    }
    std::printf("  clip/cull distances: metadata/layout, combined/fragment "
                "negatives ok\n");
}

void test_graphics() {
    struct Case {
        const char* name;
        uint32_t stage;
        uint32_t in_stride;
        uint32_t out_stride;
        bool has_position;
    } cases[] = {
        {"triangle.vert.spv", aurora::GraphicsInfo::Vertex, 32, 32, true},
        {"triangle.frag.spv", aurora::GraphicsInfo::Fragment, 48, 16, false},
        {"cube.vert.spv", aurora::GraphicsInfo::Vertex, 32, 32, true},
        {"cube.frag.spv", aurora::GraphicsInfo::Fragment, 48, 16, false},
        {"depth_tri.vert.spv", aurora::GraphicsInfo::Vertex, 32, 32, true},
        {"depth_tri.frag.spv", aurora::GraphicsInfo::Fragment, 48, 16, false},
    };
    for (const Case& c : cases) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(c.name));
        CHECK(lr.result.ok, (std::string(c.name) + ": " +
                             lr.result.error).c_str());
        if (!lr.result.ok) continue;
        CHECK(static_cast<uint32_t>(lr.result.graphics.stage) == c.stage,
              "graphics stage");
        CHECK(lr.result.graphics.input_stride == c.in_stride,
              "graphics input stride");
        CHECK(lr.result.graphics.output_stride == c.out_stride,
              "graphics output stride");
        CHECK(lr.result.graphics.has_position == c.has_position,
              "gl_Position metadata");
        CHECK(lr.result.local_size[0] == 64, "graphics block size");
        check_llvm_ok(shader(c.name), c.name);
    }
    aurora::LlvmCompileResult vs = llvm_compile(shader("triangle.vert.spv"));
    if (vs.result.ok) {
        CHECK(vs.spirv_ir.find("@aurora.stage_in") != std::string::npos,
              "vertex input uses @aurora.stage_in");
        CHECK(vs.spirv_ir.find("@aurora.stage_out") != std::string::npos,
              "vertex output uses @aurora.stage_out");
        CHECK(vs.result.graphics.push_constant_bytes == 0,
              "triangle has no push constants");
    }
    aurora::LlvmCompileResult cube = llvm_compile(shader("cube.vert.spv"));
    if (cube.result.ok)
        CHECK(cube.result.graphics.push_constant_bytes == 64,
              "cube push-constant block size");

    {
        // Graphics-stage storage side-effect metadata and EarlyFragmentTests
        // execution mode flags are reported from the SPIR-V front-end.
        auto gs_v = llvm_compile(shader("gfx_storage.vert.spv"));
        CHECK(gs_v.result.ok,
              ("gfx_storage.vert: " + gs_v.result.error).c_str());
        if (gs_v.result.ok) {
            CHECK(gs_v.result.graphics.has_storage_side_effects,
                  "vertex storage writes/atomics set side-effect metadata");
            CHECK(gs_v.spirv_ir.find("@aurora.graphics_invocation_count") !=
                      std::string::npos,
                  "graphics prologue reads the live invocation count");
        }
        auto gs_f = llvm_compile(shader("gfx_storage.frag.spv"));
        CHECK(gs_f.result.ok,
              ("gfx_storage.frag: " + gs_f.result.error).c_str());
        if (gs_f.result.ok) {
            CHECK(gs_f.result.graphics.has_storage_side_effects,
                  "fragment storage writes/atomics set side-effect metadata");
        }
        auto early = llvm_compile(shader("gfx_early.frag.spv"));
        CHECK(early.result.ok,
              ("gfx_early.frag: " + early.result.error).c_str());
        if (early.result.ok) {
            CHECK(early.result.graphics.early_fragment_tests,
                  "EarlyFragmentTests execution mode recorded");
            CHECK(early.result.graphics.has_storage_side_effects,
                  "early fragment atomic sets side-effect metadata");
        }
        auto late = llvm_compile(shader("gfx_late.frag.spv"));
        CHECK(late.result.ok,
              ("gfx_late.frag: " + late.result.error).c_str());
        if (late.result.ok) {
            CHECK(!late.result.graphics.early_fragment_tests,
                  "late fragment shader has no EarlyFragmentTests mode");
            CHECK(late.result.graphics.has_storage_side_effects,
                  "late fragment atomic sets side-effect metadata");
        }
        auto bad_vert = llvm_compile(shader("gfx_bad_early_vert.spv"));
        CHECK(!bad_vert.result.ok &&
                  bad_vert.result.error.find("EarlyFragmentTests") !=
                      std::string::npos,
              "EarlyFragmentTests rejected in a vertex shader");
        auto bad_rel = llvm_compile(shader("gfx_bad_depth_modes.spv"));
        CHECK(!bad_rel.result.ok &&
                  bad_rel.result.error.find("conflicting") !=
                      std::string::npos,
              "conflicting fragment depth relation modes rejected");
    }
    aurora::LlvmCompileResult disc = llvm_compile(shader("discard.frag.spv"));
    CHECK(disc.result.ok, ("discard.frag: " + disc.result.error).c_str());
    if (disc.result.ok) {
        CHECK(disc.result.graphics.has_discard, "discard metadata");
        CHECK(disc.result.graphics.output_stride == 32,
              "discard fragment output carries a status word");
        CHECK(disc.result.listing.find("KILL") != std::string::npos,
              "discard lowers to KILL");
        CHECK(disc.result.listing.find("FSETP.LT") != std::string::npos,
              "FragCoord comparison emitted");
    }
    aurora::LlvmCompileResult front =
        llvm_compile(shader("frontfacing.frag.spv"));
    CHECK(front.result.ok, ("frontfacing.frag: " + front.result.error).c_str());
    if (front.result.ok) {
        CHECK(!front.result.graphics.has_discard,
              "front-facing has no discard status");
        CHECK(front.result.graphics.input_stride == 32,
              "front-facing-only fragment record is one header");
        CHECK(front.spirv_ir.find("@aurora.stage_in") !=
                  std::string::npos,
              "FrontFacing reads the staging record");
    }
    aurora::LlvmCompileResult flat =
        llvm_compile(shader("flat_varying.frag.spv"));
    CHECK(flat.result.ok, ("flat_varying.frag: " + flat.result.error).c_str());
    if (flat.result.ok) {
        CHECK(flat.result.graphics.flat_input_locations.size() == 1 &&
                  flat.result.graphics.flat_input_locations[0] == 0,
              "flat integer input metadata");
        CHECK(flat.result.graphics.input_stride == 48,
              "flat integer input record stride");
    }
    aurora::LlvmCompileResult deriv =
        llvm_compile(shader("deriv.frag.spv"));
    CHECK(deriv.result.ok, ("deriv.frag: " + deriv.result.error).c_str());
    if (deriv.result.ok) {
        CHECK(deriv.result.graphics.has_derivatives,
              "dFdx/dFdy/fwidth set the derivative metadata");
        CHECK(deriv.result.graphics.derivative_input_locations.size() == 2 &&
                  deriv.result.graphics.derivative_input_locations[0] == 0 &&
                  deriv.result.graphics.derivative_input_locations[1] == 1,
              "derivative locations are the two interpolated inputs");
        // 32-byte header + 2 vec4 inputs + a 32-byte ddx/ddy area per input.
        CHECK(deriv.result.graphics.input_stride == 128,
              "derivative staging extends the fragment input record");
        CHECK(deriv.spirv_ir.find("@aurora.stage_in") != std::string::npos,
              "derivative loads read the staging record");
    }
    aurora::LlvmCompileResult badderiv =
        llvm_compile(shader("deriv_bad.frag.spv"));
    CHECK(!badderiv.result.ok,
          "a derivative of a non-input expression is rejected");
    CHECK(badderiv.result.error.find("not a direct fragment input") !=
              std::string::npos,
          "the derivative rejection names the unsupported expression");

    // G6.6f: an implicit texture sample must reserve the derivative area and
    // lower to TEX.GRAD; a coordinate with no gradient is rejected loudly.
    aurora::LlvmCompileResult lod =
        llvm_compile(shader("texture_sample.frag.spv"));
    CHECK(lod.result.ok, ("texture_sample.frag: " + lod.result.error).c_str());
    if (lod.result.ok) {
        CHECK(lod.result.graphics.has_derivatives,
              "implicit texture LOD sets the derivative metadata");
        CHECK(lod.result.graphics.derivative_input_locations.size() == 1 &&
                  lod.result.graphics.derivative_input_locations[0] == 0,
              "implicit texture LOD reserves the sampled varying's location");
        CHECK(lod.result.graphics.input_stride == 80,
              "implicit texture LOD extends the fragment record by 32 bytes");
        CHECK(lod.spirv_ir.find("@aurora.texture_sample_grad") !=
                  std::string::npos,
              "implicit texture LOD passes four UV gradients");
        CHECK(lod.result.listing.find("TEX.GRAD") != std::string::npos,
              "implicit texture LOD lowers to TEX.GRAD");
    }
    // gl_FragCoord has zero screen-space derivatives (matches the TMU/
    // Lavapipe contract for the max_sampler_lod_bias shader-bias case), so
    // an implicit sample from gl_FragCoord is accepted with a zero gradient.
    aurora::LlvmCompileResult fragilelod =
        llvm_compile(shader("texture_lod_bad.frag.spv"));
    CHECK(fragilelod.result.ok,
          ("gl_FragCoord implicit-LOD sample: " +
           fragilelod.result.error)
              .c_str());
    if (fragilelod.result.ok) {
        CHECK(fragilelod.result.graphics.has_derivatives,
              "gl_FragCoord implicit LOD marks zero derivative metadata");
    }
    // G6.6r/compare-TXL: nonzero Dref explicit Lod lowers through the native
    // compare TXL path for non-cube forms (explicit Lod in ra+2, reference in
    // ra+3); cube/cube-array and Offset/MinLod forms keep the bounded
    // synthesized TEX.CUBE/TEX.GRAD compare path.
    aurora::LlvmCompileResult shadowlod =
        llvm_compile(shader("shadow_lod_bad.frag.spv"));
    CHECK(shadowlod.result.ok,
          ("nonzero Dref explicit Lod: " + shadowlod.result.error).c_str());
    if (shadowlod.result.ok) {
        CHECK(shadowlod.spirv_ir.find(
                  "@aurora.texture_sample_dref_lod") != std::string::npos,
              "nonzero Dref explicit Lod emits native compare TXL");
        CHECK(shadowlod.result.listing.find("TXL") != std::string::npos,
              "nonzero Dref explicit Lod lowers to TXL");
    }
    // G6.5 sample-rate shading builtins: the optional 16-byte sample block
    // follows the varying/derivative area; shaders that do not use it keep
    // their existing input stride.
    aurora::LlvmCompileResult sshade =
        llvm_compile(shader("sample_shade.frag.spv"));
    CHECK(sshade.result.ok,
          ("sample_shade.frag: " + sshade.result.error).c_str());
    if (sshade.result.ok) {
        CHECK(sshade.result.graphics.has_sample_builtins,
              "SampleID/SamplePosition set the sample builtins metadata");
        CHECK(sshade.result.graphics.uses_sample_id &&
                  sshade.result.graphics.uses_sample_position,
              "sample id/position flags recorded");
        CHECK(sshade.result.graphics.sample_builtins_offset == 48 &&
                  sshade.result.graphics.input_stride == 64,
              "sample builtins append a 16-byte block after the varying");
        CHECK(sshade.result.graphics.output_stride == 16,
              "sample_shade has no extra output slot");
    }
    aurora::LlvmCompileResult smask =
        llvm_compile(shader("sample_mask.frag.spv"));
    CHECK(smask.result.ok,
          ("sample_mask.frag: " + smask.result.error).c_str());
    if (smask.result.ok) {
        CHECK(smask.result.graphics.uses_sample_mask_in,
              "gl_SampleMaskIn metadata recorded");
        CHECK(smask.result.graphics.has_sample_mask &&
                  smask.result.graphics.sample_mask_offset == 16 &&
                  smask.result.graphics.output_stride == 32,
              "gl_SampleMask gets a 16-byte output slot after colour");
        CHECK(smask.result.listing.find("STG") != std::string::npos,
              "gl_SampleMask store lowers to STG");
    }
    // G6.5 centroid interpolation metadata and Sample input qualifiers.
    aurora::LlvmCompileResult cent =
        llvm_compile(shader("centroid.frag.spv"));
    CHECK(cent.result.ok,
          ("centroid.frag: " + cent.result.error).c_str());
    if (cent.result.ok) {
        CHECK(cent.result.graphics.centroid_input_locations.size() == 3 &&
                  cent.result.graphics.centroid_input_locations[0] == 0 &&
                  cent.result.graphics.centroid_input_locations[1] == 1 &&
                  cent.result.graphics.centroid_input_locations[2] == 3,
              "centroid smooth/noperspective/host locations recorded");
        CHECK(cent.result.graphics.noperspective_input_locations.size() == 1 &&
                  cent.result.graphics.noperspective_input_locations[0] == 1,
              "centroid+noperspective retains noperspective metadata");
        CHECK(cent.result.graphics.flat_input_locations.size() == 1 &&
                  cent.result.graphics.flat_input_locations[0] == 4,
              "flat location metadata recorded beside centroid");
        CHECK(cent.result.graphics.input_stride == 112,
              "centroid shader input stride covers locations 0..4");
    }
    aurora::LlvmCompileResult qualify =
        llvm_compile(shader("sample_qual.frag.spv"));
    CHECK(qualify.result.ok,
          ("sample_qual.frag: " + qualify.result.error).c_str());
    if (qualify.result.ok) {
        CHECK(qualify.result.graphics.sample_input_locations.size() == 1 &&
                  qualify.result.graphics.sample_input_locations[0] == 0,
              "Sample input decoration location recorded");
        CHECK(qualify.result.graphics.has_sample_builtins &&
                  qualify.result.graphics.sample_builtins_offset == 48 &&
                  qualify.result.graphics.input_stride == 64,
              "Sample-qualified shader keeps builtin staging layout");
    }
    aurora::LlvmCompileResult centderiv =
        llvm_compile(shader("centroid_deriv_bad.frag.spv"));
    CHECK(centderiv.result.ok,
          ("centroid derivative: " + centderiv.result.error).c_str());
    if (centderiv.result.ok) {
        CHECK(centderiv.result.graphics.has_derivatives,
              "centroid derivative sets the derivative metadata");
        CHECK(centderiv.result.graphics.centroid_input_locations.size() == 1 &&
                  centderiv.result.graphics.centroid_input_locations[0] == 0,
              "centroid metadata retained beside derivatives");
        CHECK(centderiv.result.graphics.derivative_input_locations.size() == 1 &&
                  centderiv.result.graphics.derivative_input_locations[0] == 0,
              "centroid derivative location recorded");
        CHECK(centderiv.result.graphics.input_stride == 80,
              "centroid derivative reserves the 32-byte derivative area");
    }
    aurora::LlvmCompileResult flatderiv =
        llvm_compile(shader("msaa_deriv_flat_bad.frag.spv"));
    CHECK(!flatderiv.result.ok,
          "derivatives of a flat input are rejected loudly");
    CHECK(flatderiv.result.error.find("flat-qualified") != std::string::npos,
          "flat derivative rejection names the qualifier");
    std::printf("  graphics/LLVM: 8 vertex/fragment stages, staging ABI, "
                "sample builtins, centroid metadata\n");
}

// Bounded fragment gl_PrimitiveID (BuiltIn PrimitiveId): staging metadata,
// @aurora.stage_in offset lowering, preserved sample-builtin layout and the
// stage/declaration negative matrix through the LLVM compiler pipeline.
void test_primitive_id() {
    aurora::LlvmCompileResult pid =
        llvm_compile(shader("primitive_id.frag.spv"));
    CHECK(pid.result.ok,
          ("primitive_id.frag: " + pid.result.error).c_str());
    if (pid.result.ok) {
        CHECK(pid.result.graphics.stage == aurora::GraphicsInfo::Fragment,
              "primitive_id.frag stage");
        CHECK(pid.result.graphics.has_primitive_id &&
                  pid.result.graphics.primitive_id_offset == 32 &&
                  pid.result.graphics.input_stride == 48,
              "primitive_id.frag appends a 16-byte PrimitiveId slot at 32");
        CHECK(pid.spirv_ir.find("@aurora.stage_in(i32 32)") !=
                  std::string::npos,
              "primitive_id reads the fragment record block via stage_in(32)");
        CHECK(!pid.result.code.empty(), "primitive_id emits AISA");
    }
    aurora::LlvmCompileResult layout =
        llvm_compile(shader("primitive_id_layout.frag.spv"));
    CHECK(layout.result.ok,
          ("primitive_id_layout.frag: " + layout.result.error).c_str());
    if (layout.result.ok) {
        CHECK(layout.result.graphics.has_sample_builtins &&
                  layout.result.graphics.sample_builtins_offset == 48,
              "layout keeps sample block at 48");
        CHECK(layout.result.graphics.has_primitive_id &&
                  layout.result.graphics.primitive_id_offset == 64 &&
                  layout.result.graphics.input_stride == 80,
              "layout appends PrimitiveId block after sample builtins");
        CHECK(layout.spirv_ir.find("@aurora.stage_in(i32 64)") !=
                  std::string::npos,
              "layout reads PrimitiveId from stage_in(64)");
    }
    aurora::LlvmCompileResult sample =
        llvm_compile(shader("sample_shade.frag.spv"));
    CHECK(sample.result.ok,
          ("sample_shade.frag: " + sample.result.error).c_str());
    if (sample.result.ok) {
        CHECK(!sample.result.graphics.has_primitive_id &&
                  sample.result.graphics.primitive_id_offset == 0 &&
                  sample.result.graphics.sample_builtins_offset == 48 &&
                  sample.result.graphics.input_stride == 64,
              "shaders without PrimitiveId keep the existing sample layout");
    }
    struct Negative {
        const char* file;
        const char* needle;
        const char* label;
    };
    const Negative kNeg[] = {
        {"primitive_id_bad_vert.spv", "fragment-stage",
         "vertex PrimitiveId rejected"},
        {"primitive_id_bad_compute.spv", "fragment-stage",
         "compute PrimitiveId rejected"},
        {"primitive_id_bad_frag_out.spv", "Input",
         "fragment PrimitiveId output rejected"},
        {"primitive_id_bad_dup_var.spv", "multiple fragment PrimitiveId",
         "duplicate PrimitiveId declarations rejected"},
        {"primitive_id_bad_dup_deco.spv", "duplicate BuiltIn decoration",
         "duplicate BuiltIn decoration rejected"},
        {"primitive_id_bad_alias.spv", "Location/Index",
         "PrimitiveId/Location alias rejected"},
        {"primitive_id_bad_uint.spv", "signed 32-bit",
         "unsigned PrimitiveId type rejected"},
        {"primitive_id_bad_store.spv", "read-only",
         "store to PrimitiveId input rejected"},
        {"primitive_id_bad_geom.spv", "execution model 3",
         "geometry stage PrimitiveId rejected"},
    };
    for (const Negative& n : kNeg) {
        aurora::LlvmCompileResult bad =
            llvm_compile(shader(n.file));
        CHECK(!bad.result.ok, n.label);
        CHECK(bad.result.error.find(n.needle) != std::string::npos,
              (std::string(n.label) + ": " + bad.result.error).c_str());
    }
    std::printf("  primitive_id/LLVM: stage_in offset lowering, preserved "
                "sample layout, 9 negatives rejected\n");
}

void test_textures() {
    struct Case {
        const char* name;
        uint32_t stage;
        const char* intrinsic;
        const char* opcode;
    } cases[] = {
        {"texture.vert.spv", aurora::GraphicsInfo::Vertex, nullptr, nullptr},
        {"texture_sample.frag.spv", aurora::GraphicsInfo::Fragment,
         "@aurora.texture_sample", "TEX"},
        {"texture_fetch.frag.spv", aurora::GraphicsInfo::Fragment,
         "@aurora.texture_fetch", "TLD"},
    };
    for (const Case& c : cases) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(c.name));
        CHECK(lr.result.ok, (std::string(c.name) + ": " +
                             lr.result.error).c_str());
        if (!lr.result.ok) continue;
        CHECK(static_cast<uint32_t>(lr.result.graphics.stage) == c.stage,
              "texture stage metadata");
        if (!c.intrinsic) continue;
        CHECK(lr.result.bindings.size() == 1, "texture has one binding");
        if (lr.result.bindings.size() == 1) {
            CHECK(lr.result.bindings[0].set == 0 &&
                      lr.result.bindings[0].binding == 0,
                  "texture binding is set 0 binding 0");
            CHECK(lr.result.bindings[0].const_bank_offset == 0x100,
                  "texture descriptor slot is 0x100");
        }
        CHECK(lr.spirv_ir.find(c.intrinsic) != std::string::npos,
              "texture intrinsic emitted");
        CHECK(lr.result.listing.find(c.opcode) != std::string::npos,
              "texture opcode emitted");
    }
    std::printf("  textures/LLVM: sampler2D sample + texelFetch -> TEX/TLD\n");
}

void test_array_textures() {
    // G6.6j: SPIR-V OpTypeImage arrayed dimension, vec3/ivec3/vec4
    // coordinates, and additive arrayed intrinsics (layer in ra+7).
    struct Case {
        const char* spv;
        bool comp;
        bool arrayed;
        const char* intrinsic;
        const char* opcode;
        aurora::BindingSlot::SampledType sampled;
    } cases[] = {
        {"array_sample.frag.spv", false, true,
         "@aurora.texture_sample_grad_array", "TEX.GRAD",
         aurora::BindingSlot::SampledType::Float},
        {"array_shadow.frag.spv", false, true,
         "@aurora.texture_sample_dref_grad_array", "TEX.GRAD",
         aurora::BindingSlot::SampledType::Float},
        {"array_fetch.spv", true, true,
         "@aurora.texture_fetch_i32_array", "TLD",
         aurora::BindingSlot::SampledType::Uint},
        {"array_fetch_i.spv", true, true,
         "@aurora.texture_fetch_i32_array", "TLD",
         aurora::BindingSlot::SampledType::Sint},
        {"texture_sample.frag.spv", false, false,
         "@aurora.texture_sample_grad", "TEX.GRAD",
         aurora::BindingSlot::SampledType::Float},
    };
    for (const Case& c : cases) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(c.spv));
        CHECK(lr.result.ok, (std::string(c.spv) + ": " +
                             lr.result.error).c_str());
        if (!lr.result.ok) continue;
        CHECK(lr.spirv_ir.find(c.intrinsic) != std::string::npos,
              "array texture intrinsic selected");
        CHECK(lr.result.listing.find(c.opcode) != std::string::npos,
              "array texture lowers to TEX/TLD/TEX.GRAD");
        bool found = false;
        for (const auto& b : lr.result.bindings) {
            if (b.binding != 0) continue;
            found = true;
            CHECK(b.kind == aurora::BindingSlot::Kind::SampledImage,
                  "array texture binding kind");
            CHECK(b.sampled_arrayed == c.arrayed,
                  "sampler2DArray metadata matches SPIR-V arrayed bit");
            CHECK(b.sampled == c.sampled,
                  "sampler2DArray sampled type recorded");
        }
        CHECK(found, "array texture binding 0 present");
        if (std::string(c.spv) == "array_sample.frag.spv") {
            CHECK(lr.result.graphics.has_derivatives,
                  "array implicit LOD reserves the derivative area");
            CHECK(lr.result.graphics.input_stride == 80,
                  "array implicit LOD fragment record stride");
        }
    }

    // G6.6l: 3D volume sampled images lower to the volume intrinsics with
    // the ra+7 W operand and binding metadata sampled_volume=true.
    {
        struct VolCase {
            const char* spv;
            const char* intrinsic;
            const char* opcode;
        } vcases[] = {
            {"array_bad_3d.frag.spv", "@aurora.texture_sample_grad_3d",
             "TEX.GRAD"},
            {"volume_aniso.frag.spv", "@aurora.texture_sample_grad_3d",
             "TEX.GRAD"},
            {"volume_grad.frag.spv", "@aurora.texture_sample_grad_3d",
             "TEX.GRAD"},
            {"volume_lod.frag.spv", "@aurora.texture_sample_3d", "TEX"},
            {"volume_lod_nz.frag.spv", "@aurora.texture_sample_lod_3d",
             "TXL"},
            {"volume_fetch_u.spv", "@aurora.texture_fetch_i32_3d", "TLD"},
            {"volume_sample_u.spv", "@aurora.texture_sample_i32_3d", "TEX"},
        };
        for (const VolCase& c : vcases) {
            aurora::LlvmCompileResult lr = llvm_compile(shader(c.spv));
            CHECK(lr.result.ok, (std::string(c.spv) + ": " +
                                 lr.result.error).c_str());
            if (!lr.result.ok) continue;
            CHECK(lr.spirv_ir.find(c.intrinsic) != std::string::npos,
                  "3D volume intrinsic selected");
            CHECK(lr.result.listing.find(c.opcode) != std::string::npos,
                  "3D volume lowers to TEX/TLD/TEX.GRAD");
            bool found = false;
            for (const auto& b : lr.result.bindings) {
                if (b.binding != 0) continue;
                found = true;
                CHECK(b.sampled_volume, "3D volume metadata recorded");
                CHECK(!b.sampled_arrayed && !b.sampled_cube,
                      "3D volume is non-arrayed and non-cube");
            }
            CHECK(found, "3D volume binding 0 present");
        }
        // G6.6r: patched 3D shadow compare SPIR-V (implicit LOD -> TEX.GRAD
        // and explicit Lod 0 -> TEX) with volume metadata.
        struct ShadowCase {
            const char* spv;
            const char* intrinsic;
            const char* opcode;
        } scases[] = {
            {"volume_shadow_src.frag.spv",
             "@aurora.texture_sample_dref_grad_3d", "TEX.GRAD"},
            {"volume_shadow_lod_src.frag.spv",
             "@aurora.texture_sample_dref_3d", "TEX"},
        };
        for (const ShadowCase& c : scases) {
            const std::vector<uint8_t> blob = patch_shadow_2d_to_3d(
                read_file(shader(c.spv)));
            CHECK(!blob.empty(), "3D shadow SPIR-V patch");
            if (blob.empty()) continue;
            aurora::LlvmCompileResult lr =
                aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
            CHECK(lr.result.ok, (std::string(c.spv) + " 3D shadow: " +
                                 lr.result.error).c_str());
            if (!lr.result.ok) continue;
            CHECK(lr.spirv_ir.find(c.intrinsic) != std::string::npos,
                  "3D shadow intrinsic selected");
            CHECK(lr.result.listing.find(c.opcode) != std::string::npos,
                  "3D shadow lowers to TEX/TEX.GRAD");
            bool sfound = false;
            for (const auto& b : lr.result.bindings) {
                if (b.binding != 0) continue;
                sfound = true;
                CHECK(b.sampled_volume, "3D shadow volume metadata recorded");
            }
            CHECK(sfound, "3D shadow binding 0 present");
        }
    }
    // G6.6k cube / cube-array sampled image metadata and intrinsics.
    {
        struct CubeCase {
            const char* spv;
            bool arrayed;
            const char* intrinsic;
            const char* opcode;
        } ccases[] = {
            {"cube_sample.frag.spv", false,
             "@aurora.texture_sample_grad_cube", "TEX.GRAD"},
            {"cube_array_sample.frag.spv", true,
             "@aurora.texture_sample_grad_cube_array", "TEX.GRAD"},
            {"cube_lod.frag.spv", false,
             "@aurora.texture_sample_cube", "TEX"},
            {"cube_shadow.frag.spv", false,
             "@aurora.texture_sample_dref_cube", "TEX"},
            {"cube_array_shadow.frag.spv", true,
             "@aurora.texture_sample_dref_cube_array", "TEX"},
            {"cube_shadow_implicit.frag.spv", false,
             "@aurora.texture_sample_dref_grad_cube", "TEX.CUBE"},
            {"cube_array_shadow_implicit.frag.spv", true,
             "@aurora.texture_sample_dref_grad_cube_array", "TEX.CUBE"},
            {"cube_integer_lod.frag.spv", false,
             "@aurora.texture_sample_i32_cube", "TEX"},
        };
        for (const CubeCase& c : ccases) {
            aurora::LlvmCompileResult lr = llvm_compile(shader(c.spv));
            CHECK(lr.result.ok, (std::string(c.spv) + ": " +
                                 lr.result.error).c_str());
            if (!lr.result.ok) continue;
            CHECK(lr.spirv_ir.find(c.intrinsic) != std::string::npos,
                  "cube texture intrinsic selected");
            CHECK(lr.result.listing.find(c.opcode) != std::string::npos,
                  "cube texture lowers to TEX/TEX.GRAD");
            bool found = false;
            for (const auto& b : lr.result.bindings) {
                if (b.binding != 0) continue;
                found = true;
                CHECK(b.kind == aurora::BindingSlot::Kind::SampledImage,
                      "cube texture binding kind");
                CHECK(b.sampled_arrayed == c.arrayed,
                      "cube sampler metadata matches SPIR-V arrayed bit");
                CHECK(b.sampled_cube,
                      "cube sampler metadata records SPIR-V Cube dimension");
            }
            CHECK(lr.result.uses_image_cube_array == c.arrayed,
                  "cube-array SPIR-V feature metadata matches arrayed bit");
            CHECK(found, "cube texture binding 0 present");
        }
        aurora::LlvmCompileResult bad =
            llvm_compile(shader("cube_bad_implicit_shadow.frag.spv"));
        CHECK(!bad.result.ok, "implicit-LOD cube shadow without gradient rejected");
        CHECK(bad.result.error.find("needs the fragment UV derivatives") !=
                  std::string::npos,
              "cube shadow gradient rejection is explicit");
        if (g_failures == 0)
            std::printf("  cube textures/LLVM: samplerCube/samplerCubeArray/"
                        "usamplerCube + explicit/implicit cube/cube-array "
                        "shadow -> grad/sample/i32/dref/TEX.CUBE intrinsics\n");
    }
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("array_bad_storage.spv"));
        CHECK(!lr.result.ok, "arrayed storage image rejected");
        CHECK(lr.result.error.find("non-arrayed") != std::string::npos &&
                  lr.result.error.find("storage image") != std::string::npos,
              "arrayed storage image rejection is explicit");
    }
    std::printf("  array textures/LLVM: sampler2DArray/usampler2DArray/"
                "isampler2DArray + shadow -> TEX/TLD/TEX.GRAD array "
                "intrinsics; 3D volume sampler3D/usampler3D -> _3d "
                "intrinsics; storage arrays rejected\n");
}

void test_1d_textures() {
    // Bounded core 1D sampled images: scalar 1D coordinates, 1D_ARRAY
    // vec2/ivec2 coordinates, scalar 1D gradients and the height-1 2D TEX/TLD
    // lowering (V operand fixed to zero by the compiler).
    struct Case {
        const char* spv;
        const char* intrinsic;
        const char* opcode;
        bool arrayed;
        aurora::BindingSlot::SampledType sampled;
    } cases[] = {
        {"image1d_sample.frag.spv", "@aurora.texture_sample_grad",
         "TEX.GRAD", false, aurora::BindingSlot::SampledType::Float},
        {"image1d_grad.frag.spv", "@aurora.texture_sample_grad", "TEX.GRAD",
         false, aurora::BindingSlot::SampledType::Float},
        {"image1d_array_sample.frag.spv",
         "@aurora.texture_sample_grad_array", "TEX.GRAD", true,
         aurora::BindingSlot::SampledType::Float},
        {"image1d_lod_array.frag.spv",
         "@aurora.texture_sample_lod_array", "TXL", true,
         aurora::BindingSlot::SampledType::Float},
        {"image1d_shadow.frag.spv", "@aurora.texture_sample_dref_grad",
         "TEX.GRAD", false, aurora::BindingSlot::SampledType::Float},
        {"image1d_array_shadow.frag.spv",
         "@aurora.texture_sample_dref_grad_array", "TEX.GRAD", true,
         aurora::BindingSlot::SampledType::Float},
        {"image1d_fetch_u.spv", "@aurora.texture_fetch_i32", "TLD", false,
         aurora::BindingSlot::SampledType::Uint},
        {"image1d_array_fetch_i.spv", "@aurora.texture_fetch_i32_array",
         "TLD", true, aurora::BindingSlot::SampledType::Sint},
    };
    for (const Case& c : cases) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(c.spv));
        CHECK(lr.result.ok, (std::string(c.spv) + ": " +
                             lr.result.error).c_str());
        if (!lr.result.ok) continue;
        CHECK(lr.spirv_ir.find(c.intrinsic) != std::string::npos,
              "1D texture intrinsic selected");
        CHECK(lr.result.listing.find(c.opcode) != std::string::npos,
              "1D texture lowers to TEX/TLD/TEX.GRAD/TXL");
        bool found = false;
        for (const auto& b : lr.result.bindings) {
            if (b.binding != 0) continue;
            found = true;
            CHECK(b.kind == aurora::BindingSlot::Kind::SampledImage,
                  "1D texture binding kind");
            CHECK(b.sampled_1d, "1D sampled metadata recorded");
            CHECK(b.sampled_arrayed == c.arrayed,
                  "1D arrayed metadata matches SPIR-V arrayed bit");
            CHECK(!b.sampled_cube && !b.sampled_volume,
                  "1D image is neither cube nor volume");
            CHECK(b.sampled == c.sampled,
                  "1D sampled type recorded");
        }
        CHECK(found, "1D texture binding 0 present");
    }
    std::printf("  1D textures/LLVM: sampler1D/sampler1DArray + shadow + "
                "integer fetch -> scalar/array TEX/TLD/TEX.GRAD/TXL "
                "with height-1 V=0 lowering\n");
}

void test_1d_storage_images() {
    // Bounded 1D/1D_ARRAY storage images: scalar/ivec2 coordinates, scalar
    // imageSize (1D) and ivec2 imageSize (1D_ARRAY), metadata and lowering.
    struct Case {
        const char* file;
        size_t bindings;
        bool arrayed;
        aurora::BindingSlot::StorageFormat fmt[3];
    };
    const Case cases[] = {
        {"storage_image_1d_unorm.spv", 3, false,
         {aurora::BindingSlot::StorageFormat::Rgba8Unorm,
          aurora::BindingSlot::StorageFormat::Rgba8Unorm}},
        {"storage_image_1d_u32.spv", 4, false,
         {aurora::BindingSlot::StorageFormat::R32Uint,
          aurora::BindingSlot::StorageFormat::R32Uint,
          aurora::BindingSlot::StorageFormat::R32Uint}},
        {"storage_image_1d_array_r32i.spv", 4, true,
         {aurora::BindingSlot::StorageFormat::R32Sint,
          aurora::BindingSlot::StorageFormat::R32Sint,
          aurora::BindingSlot::StorageFormat::R32Sint}},
    };
    for (const Case& c : cases) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(c.file));
        CHECK(lr.result.ok, (std::string(c.file) + ": " +
                             lr.result.error).c_str());
        if (!lr.result.ok) continue;
        CHECK(lr.result.bindings.size() == c.bindings,
              "1D storage binding count");
        const size_t imgs = c.bindings - 1;
        for (size_t i = 0; i < imgs && i < lr.result.bindings.size(); ++i) {
            const aurora::BindingSlot& b = lr.result.bindings[i];
            CHECK(b.kind == aurora::BindingSlot::Kind::StorageImage &&
                      b.storage_format == c.fmt[i] && b.storage_1d &&
                      b.storage_arrayed == c.arrayed,
                  "1D storage binding metadata");
        }
        if (lr.result.bindings.size() == c.bindings)
            CHECK(lr.result.bindings.back().kind ==
                      aurora::BindingSlot::Kind::Buffer,
                  "1D storage scratch buffer binding");
        CHECK(lr.spirv_ir.find("@aurora.storage_image_load_u32") !=
                      std::string::npos ||
                  lr.spirv_ir.find("@aurora.storage_image_load") !=
                      std::string::npos,
              "1D storage load intrinsic emitted");
        CHECK(lr.spirv_ir.find("@aurora.storage_image_store") !=
                  std::string::npos,
              "1D storage store intrinsic emitted");
        CHECK(lr.result.listing.find("LDG.U32") != std::string::npos &&
                  lr.result.listing.find("STG.U32") != std::string::npos,
              "1D storage lowers to guarded LDG/STG");
    }
    {
        aurora::LlvmCompileResult f = llvm_compile(
            shader("storage_image_1d_formats.spv"));
        CHECK(f.result.ok, ("storage_image_1d_formats.spv: " +
                            f.result.error).c_str());
        if (f.result.ok) {
            CHECK(f.result.bindings.size() == 8,
                  "1D storage format matrix binding count");
            const aurora::BindingSlot::StorageFormat want[7] = {
                aurora::BindingSlot::StorageFormat::Rgba16f,
                aurora::BindingSlot::StorageFormat::R32Sfloat,
                aurora::BindingSlot::StorageFormat::Rgba8Uint,
                aurora::BindingSlot::StorageFormat::Rgba8Sint,
                aurora::BindingSlot::StorageFormat::R16Uint,
                aurora::BindingSlot::StorageFormat::Rg16Sint,
                aurora::BindingSlot::StorageFormat::R8Uint,
            };
            for (size_t i = 0; i < 7 && i < f.result.bindings.size(); ++i) {
                const aurora::BindingSlot& b = f.result.bindings[i];
                CHECK(b.kind == aurora::BindingSlot::Kind::StorageImage &&
                          b.storage_format == want[i] && b.storage_1d &&
                          !b.storage_arrayed,
                      "1D storage format matrix metadata");
            }
            CHECK(f.result.bindings.size() == 8 &&
                      f.result.bindings[7].kind ==
                          aurora::BindingSlot::Kind::Buffer,
                  "1D storage format matrix output buffer");
            CHECK(f.result.listing.find("LDG.U32") != std::string::npos &&
                      f.result.listing.find("STG.U32") != std::string::npos &&
                      f.result.listing.find("ATOM.AND.U32") !=
                          std::string::npos &&
                      f.result.listing.find("ATOM.OR.U32") !=
                          std::string::npos,
                  "1D format matrix lowers to guarded LDG/STG + narrow-word "
                  "ATOM AND/OR");
        }
    }
    // Negative: a 3D storage image and a scalar coordinate on 1D_ARRAY are
    // rejected loudly by the dimension/coordinate validation.
    auto patch_image = [](std::vector<uint8_t> blob, uint32_t word,
                          uint32_t value) -> std::vector<uint8_t> {
        if (blob.size() < 20 || (blob.size() % 4) != 0) return {};
        std::vector<uint32_t> w(blob.size() / 4);
        std::memcpy(w.data(), blob.data(), blob.size());
        for (size_t i = 5; i < w.size();) {
            const uint32_t wc = w[i] >> 16;
            if (wc == 0 || i + wc > w.size()) return {};
            if ((w[i] & 0xffffu) == 25 && wc >= 9) {
                w[i + word] = value;
                std::vector<uint8_t> out(w.size() * 4);
                std::memcpy(out.data(), w.data(), out.size());
                return out;
            }
            i += wc;
        }
        return {};
    };
    const std::vector<uint8_t> base =
        read_file(shader("storage_image_1d_unorm.spv"));
    if (!base.empty()) {
        std::vector<uint8_t> dim3 = patch_image(base, 3, 2);
        aurora::LlvmCompileResult bad =
            aurora::compile_spirv_llvm(dim3.data(), dim3.size(), {});
        CHECK(!bad.result.ok &&
                  bad.result.error.find("storage 3D image coordinate must be "
                                        "an ivec3") != std::string::npos,
              "scalar 3D storage image coordinate rejected loudly");
        std::vector<uint8_t> arr = patch_image(base, 5, 1);
        aurora::LlvmCompileResult bad2 =
            aurora::compile_spirv_llvm(arr.data(), arr.size(), {});
        CHECK(!bad2.result.ok &&
                  bad2.result.error.find("storage 1D array image coordinate "
                                         "must be an ivec2 (x, layer)") !=
                      std::string::npos,
              "scalar coordinate on 1D_ARRAY rejected loudly");
    } else {
        CHECK(false, "storage_image_1d_unorm.spv missing");
    }
    std::printf("  1D storage/LLVM: 1D/1D_ARRAY metadata, scalar/ivec2 "
                "coordinates, format matrix + negatives ok\n");
}

void test_integer_textures() {
    constexpr uint32_t kW = 8, kH = 8;
    constexpr size_t kImgBytes = kW * kH * 4;
    constexpr size_t kOutBytes = kW * kH * 16;
    std::vector<uint8_t> texels(kImgBytes);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t off = (y * kW + x) * 4;
            for (uint32_t c = 0; c < 4; ++c)
                texels[off + c] = static_cast<uint8_t>(
                    (x * 37u + y * 53u + c * 97u + 11u) & 0xFFu);
        }
    }
    // Directed edge values: 0, 255, +127 and negative -128/-2/-1.
    const uint8_t edge[4][4] = {
        {0, 255, 127, 128},
        {255, 128, 127, 254},
        {1, 2, 253, 254},
        {0, 128, 129, 255},
    };
    for (uint32_t t = 0; t < 4; ++t)
        for (uint32_t c = 0; c < 4; ++c)
            texels[t * 4 + c] = edge[t][c];

    struct Case {
        const char* spv;
        bool use_fetch;
        bool is_signed;
    } cases[] = {
        {"integer_fetch_u.spv", true, false},
        {"integer_fetch_i.spv", true, true},
        {"integer_sample_u.spv", false, false},
        {"integer_sample_i.spv", false, true},
    };
    auto backend = aurora::make_ref_backend();
    for (const Case& c : cases) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(c.spv));
        CHECK(lr.result.ok, (std::string(c.spv) + ": " +
                             lr.result.error).c_str());
        if (!lr.result.ok) continue;
        CHECK(lr.result.bindings.size() == 2, "integer texture has 2 bindings");
        if (lr.result.bindings.size() != 2) continue;
        const char* want_intr = c.use_fetch ? "@aurora.texture_fetch_i32"
                                            : "@aurora.texture_sample_i32";
        CHECK(lr.spirv_ir.find(want_intr) != std::string::npos,
              "integer texture intrinsic is i32 (no float conversion)");
        CHECK(lr.spirv_ir.find("uvec4") != std::string::npos ||
                  lr.spirv_ir.find("i32") != std::string::npos,
              "integer texture IR carries 32-bit lanes");
        CHECK(lr.result.listing.find(c.use_fetch ? "TLD" : "TEX") !=
                  std::string::npos,
              "integer texture lowers to TEX/TLD");
        CHECK(lr.result.bindings[0].kind ==
                  aurora::BindingSlot::Kind::SampledImage,
              "integer texture binding 0 is sampled image");
        CHECK(lr.result.bindings[0].sampled ==
                  (c.is_signed
                       ? aurora::BindingSlot::SampledType::Sint
                       : aurora::BindingSlot::SampledType::Uint),
              "compiler records the integer sampled type");

        aurora::Memory mem;
        std::string err;
        const uint64_t img = mem.allocate(kImgBytes, 16, &err);
        const uint64_t out = mem.allocate(kOutBytes, 16, &err);
        CHECK(img && out, "integer texture allocations");
        if (!img || !out) continue;
        CHECK(mem.write(img, texels.data(), kImgBytes, &err),
              "integer texture upload");
        std::vector<uint8_t> zero(kOutBytes, 0);
        CHECK(mem.write(out, zero.data(), kOutBytes, &err), "out init");

        aurora::Kernel k;
        k.code = lr.result.code;
        k.entry_pc = lr.result.entry_pc[0];
        k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
        k.smem_bytes = lr.result.smem_bytes;
        k.num_gprs = lr.result.num_gprs;
        k.launch.grid[0] = 1;
        k.launch.grid[1] = 1;
        k.launch.grid[2] = 1;
        k.launch.block[0] = lr.result.local_size[0];
        k.launch.block[1] = 1;
        k.launch.block[2] = 1;
        const aurora::BindingSlot& ib = lr.result.bindings[0];
        put_u64(k.constants, ib.const_bank_offset, img);
        put_u64(k.constants, ib.const_bank_offset + 8, kImgBytes);
        const uint32_t td =
            aurora::abi::texture_descriptor_offset(ib.const_bank_offset);
        put_u64(k.constants, td + aurora::abi::TEXTURE_TEXEL_BASE, img);
        put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH, kW);
        put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT, kH);
        put_u32(k.constants, td + aurora::abi::TEXTURE_ROW_PITCH, kW * 4);
        put_u32(k.constants, td + aurora::abi::TEXTURE_FILTER, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_U, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_V, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT,
                c.is_signed ? aurora::abi::TEXTURE_FORMAT_RGBA8_SINT
                            : aurora::abi::TEXTURE_FORMAT_RGBA8_UINT);
        put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_COUNT, 1);
        put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_STRIDE, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS, 0);
        const aurora::BindingSlot& ob = lr.result.bindings[1];
        put_u64(k.constants, ob.const_bank_offset, out);
        put_u64(k.constants, ob.const_bank_offset + 8, kOutBytes);

        const aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, (std::string(c.spv) + ": " +
                     r.fault.message).c_str());
        if (!r.ok) continue;
        std::vector<uint8_t> got(kOutBytes);
        CHECK(mem.read(out, got.data(), kOutBytes, &err), "out readback");
        uint32_t mismatches = 0;
        for (uint32_t lane = 0; lane < kW * kH; ++lane) {
            for (uint32_t ch = 0; ch < 4; ++ch) {
                const uint8_t b = texels[lane * 4 + ch];
                const uint32_t want =
                    c.is_signed
                        ? static_cast<uint32_t>(static_cast<int32_t>(
                              static_cast<int8_t>(b)))
                        : static_cast<uint32_t>(b);
                uint32_t gotw = 0;
                std::memcpy(&gotw, got.data() + lane * 16 + ch * 4, 4);
                if (gotw != want) ++mismatches;
            }
        }
        CHECK(mismatches == 0,
              (std::string(c.spv) + ": integer texel words exact (sign/zero "
               "extension)").c_str());
        std::printf("  %s: %zu words, %s, exact\n", c.spv,
                    lr.result.code.size(),
                    c.use_fetch ? "TLD" : "TEX");
    }
    aurora::LlvmCompileResult imp = llvm_compile(shader("integer_implicit.frag.spv"));
    CHECK(imp.result.ok, "integer implicit-LOD sampling compiles");
    CHECK(imp.spirv_ir.find("@aurora.texture_sample_grad_i32") !=
              std::string::npos,
          "integer implicit-LOD uses the i32 TEX.GRAD intrinsic");
    CHECK(imp.result.listing.find("TEX.GRAD") != std::string::npos,
          "integer implicit-LOD lowers to TEX.GRAD nearest mip selection");

    // Multi-mip integer sampled images: dynamic explicit-Lod texelFetch
    // (TLD imm18 Lod) and explicit constant/dynamic Lod textureLod (TXL i32) compile
    // without a float conversion.
    for (const char* name : {"integer_mip_u.spv", "integer_mip_i.spv"}) {
        aurora::LlvmCompileResult mr = llvm_compile(shader(name));
        CHECK(mr.result.ok, (std::string(name) + ": " +
                             mr.result.error).c_str());
        if (!mr.result.ok) continue;
        CHECK(mr.spirv_ir.find("@aurora.texture_fetch_lod_i32") !=
                  std::string::npos,
              (std::string(name) + ": fetch Lod lowers to i32 TLD Lod").c_str());
        CHECK(mr.spirv_ir.find("@aurora.texture_sample_lod_i32") !=
                  std::string::npos,
              (std::string(name) + ": textureLod lowers to i32 TXL").c_str());
        CHECK(mr.result.listing.find("TLD") != std::string::npos &&
                  mr.result.listing.find("TXL") != std::string::npos,
              (std::string(name) + ": emits TLD and TXL").c_str());
    }
    std::printf("  integer textures/LLVM: uvec4/ivec4 fetch + Lod-0/implicit "
                "sample + multi-mip TLD/TXL/TEX.GRAD\n");
}

void test_coopmat() {
    for (const char* name : {"coopmat_gemm_int8.spv",
                             "coopmat_gemm_fp16.spv"}) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(name));
        CHECK(lr.result.ok, (std::string(name) + ": " +
                             lr.result.error).c_str());
        if (!lr.result.ok) continue;
        CHECK(lr.result.local_size[0] == 32, "coopmat local size");
        CHECK(lr.result.smem_bytes > 0 && lr.result.smem_bytes <= 32 * 1024,
              "coopmat smem budget");
        CHECK(lr.spirv_ir.find("@aurora.coop_load") != std::string::npos,
              "coop load intrinsic emitted");
        CHECK(lr.spirv_ir.find("@aurora.coop_muladd") != std::string::npos,
              "coop muladd intrinsic emitted");
        check_llvm_ok(shader(name), name);
    }
}

void test_half_matrix_pack_pressure() {
    // Four 128-bit input loads feeding sixteen f32->f16 conversions and
    // eight packed i32 half-pair stores, with four cross-block-like pinned
    // values: exercises the wide-load pressure scheduler and half packing
    // path that keeps 16-bit matrix stage code inside the 23-GPR budget.
    std::string ir = "define void @main() {\nentry:\n";
    ir += "  %pin_base = call ptr @aurora.buffer(i32 3)\n";
    for (int k = 0; k < 4; ++k) {
        if (k == 0) {
            ir += "  %pin" + std::to_string(k) +
                  " = load i32, ptr %pin_base, align 4\n";
        } else {
            ir += "  %pinp" + std::to_string(k) +
                  " = getelementptr i8, ptr %pin_base, i64 " +
                  std::to_string(4 * k) + "\n";
            ir += "  %pin" + std::to_string(k) + " = load i32, ptr %pinp" +
                  std::to_string(k) + ", align 4\n";
        }
    }
    ir += "  %in_base = call ptr @aurora.buffer(i32 0)\n";
    for (int v = 0; v < 4; ++v) {
        if (v != 0) {
            ir += "  %vp" + std::to_string(v) +
                  " = getelementptr i8, ptr %in_base, i64 " +
                  std::to_string(16 * v) + "\n";
        }
        ir += "  %vec" + std::to_string(v) + " = load <4 x float>, ptr %" +
              (v == 0 ? std::string("in_base") : "vp" + std::to_string(v)) +
              ", align 16\n";
    }
    for (int v = 0; v < 4; ++v)
        for (int c = 0; c < 4; ++c) {
            const int e = v * 4 + c;
            ir += "  %e" + std::to_string(e) +
                  " = extractelement <4 x float> %vec" + std::to_string(v) +
                  ", i64 " + std::to_string(c) + "\n";
        }
    for (int e = 0; e < 16; ++e)
        ir += "  %h" + std::to_string(e) +
              " = call i16 @aurora.f32_to_f16(float %e" + std::to_string(e) +
              ")\n";
    ir += "  %out_base = call ptr @aurora.buffer(i32 1)\n";
    for (int p = 0; p < 8; ++p) {
        const int a = 2 * p, b = 2 * p + 1;
        ir += "  %lo" + std::to_string(p) + " = zext i16 %h" +
              std::to_string(a) + " to i32\n";
        ir += "  %hi" + std::to_string(p) + " = zext i16 %h" +
              std::to_string(b) + " to i32\n";
        ir += "  %sh" + std::to_string(p) + " = shl i32 %hi" +
              std::to_string(p) + ", 16\n";
        ir += "  %pk" + std::to_string(p) + " = or i32 %lo" +
              std::to_string(p) + ", %sh" + std::to_string(p) + "\n";
        if (p != 0)
            ir += "  %op" + std::to_string(p) +
                  " = getelementptr i8, ptr %out_base, i64 " +
                  std::to_string(4 * p) + "\n";
        ir += "  store i32 %pk" + std::to_string(p) + ", ptr %" +
              (p == 0 ? std::string("out_base") : "op" + std::to_string(p)) +
              ", align 4\n";
    }
    for (int k = 0; k < 4; ++k) {
        if (k != 0)
            ir += "  %pinw" + std::to_string(k) +
                  " = getelementptr i8, ptr %pin_base, i64 " +
                  std::to_string(32 + 4 * k) + "\n";
        ir += "  store i32 %pin" + std::to_string(k) + ", ptr %" +
              (k == 0 ? std::string("pin_base")
                      : "pinw" + std::to_string(k)) +
              ", align 4\n";
    }
    ir += "  ret void\n}\n";
    aurora::llvm_backend::BackendResult be =
        aurora::llvm_backend::llvm_ir_to_aisa(ir, {}, {}, 0);
    CHECK(be.ok, ("half matrix pack pressure: " + be.error).c_str());
}

void test_pressure_vector_store_scalarize() {
    // A straight-line block with sixteen live scalar call results and four
    // insertelement-built <4 x i32> stores exceeds the aligned four-register
    // window pressure point.  The backend must fold the chains into scalar
    // stores instead of rejecting the vector window.
    std::string ir = "define void @main() {\nentry:\n";
    for (int k = 0; k < 16; ++k)
        ir += "  %s" + std::to_string(k) +
              " = call i32 @aurora.global_id_x()\n";
    ir += "  %out = call ptr @aurora.buffer(i32 0)\n";
    for (int g = 0; g < 4; ++g) {
        if (g != 0)
            ir += "  %op" + std::to_string(g) +
                  " = getelementptr i8, ptr %out, i64 " +
                  std::to_string(16 * g) + "\n";
        const std::string ptr = g == 0 ? "%out" : "%op" + std::to_string(g);
        for (int c = 0; c < 4; ++c) {
            const int e = g * 4 + c;
            const std::string src = c == 0 ? "poison" : "%v" +
                                                  std::to_string(e - 1);
            ir += "  %v" + std::to_string(e) +
                  " = insertelement <4 x i32> " + src + ", i32 %s" +
                  std::to_string(e) + ", i64 " + std::to_string(c) + "\n";
        }
        ir += "  store <4 x i32> %v" + std::to_string(g * 4 + 3) + ", ptr " +
              ptr + ", align 16\n";
    }
    ir += "  ret void\n}\n";
    aurora::llvm_backend::BackendResult be =
        aurora::llvm_backend::llvm_ir_to_aisa(ir, {}, {}, 0);
    CHECK(be.ok, ("pressure vector store scalarize: " + be.error).c_str());
    if (!be.ok) return;
    uint32_t stg128 = 0, stg32 = 0;
    for (uint64_t word : be.code) {
        const aurora::aisa::Instr in = aurora::aisa::Instr::decode(word);
        if (in.cls != aurora::aisa::CLS_MEM) continue;
        if (in.op_base() == aurora::aisa::mem::STG) {
            if (in.typ == aurora::aisa::TYP_128) ++stg128;
            if (in.typ == aurora::aisa::TYP_U32) ++stg32;
        }
    }
    CHECK(stg128 == 0, "pressure block scalarizes vector stores");
    CHECK(stg32 == 16, "pressure block emits 16 scalar STG.U32 stores");
}

void test_separate_samplers() {
    // Bounded separate image+sampler support: OpTypeImage loaded directly
    // (SAMPLED_IMAGE) combined with OpTypeSampler (SAMPLER) through
    // OpSampledImage emits pair metadata with a compiler-allocated merged
    // TEX descriptor slot while preserving the existing sampled-image
    // metadata fields for every supported shape.
    {
        aurora::LlvmCompileResult lr = llvm_compile(shader("sep_sampler.frag.spv"));
        CHECK(lr.result.ok, ("sep_sampler.frag: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.bindings.size() == 2,
                  "separate 2D shader reports image+sampler bindings");
            if (lr.result.bindings.size() == 2) {
                const auto& ib = lr.result.bindings[0];
                const auto& sb = lr.result.bindings[1];
                CHECK(ib.kind == aurora::BindingSlot::Kind::SampledImage &&
                          ib.separate_image && ib.set == 0 && ib.binding == 0,
                      "separate image binding metadata");
                CHECK(!ib.sampled_arrayed && !ib.sampled_cube &&
                          !ib.sampled_volume && !ib.sampled_depth &&
                          ib.sampled ==
                              aurora::BindingSlot::SampledType::Float,
                      "separate 2D image shape/sampled-type metadata");
                CHECK(sb.kind == aurora::BindingSlot::Kind::Sampler &&
                          sb.set == 0 && sb.binding == 1 && sb.count == 1 &&
                          !sb.runtime_array,
                      "separate sampler binding metadata");
            }
            CHECK(lr.result.sampled_image_pairs.size() == 1,
                  "separate 2D shader reports one image/sampler pairing");
            if (lr.result.sampled_image_pairs.size() == 1) {
                const auto& pair = lr.result.sampled_image_pairs[0];
                const uint32_t base = aurora::abi::TEXTURE_DESCRIPTOR_TABLE;
                CHECK(pair.image_set == 0 && pair.image_binding == 0 &&
                          pair.sampler_set == 0 && pair.sampler_binding == 1,
                      "separate pair binding identity");
                CHECK(pair.tex_descriptor_offset >= base &&
                          pair.tex_descriptor_offset <
                              base + aurora::abi::TEXTURE_DESCRIPTOR_MAX *
                                         aurora::abi::TEXTURE_DESCRIPTOR_BYTES &&
                          (pair.tex_descriptor_offset - base) %
                                  aurora::abi::TEXTURE_DESCRIPTOR_BYTES == 0,
                      "merged TEX descriptor offset inside the TEX table");
                CHECK(lr.spirv_ir.find(std::to_string(
                          pair.tex_descriptor_offset)) != std::string::npos,
                      "shader sampling intrinsic uses the merged TEX offset");
            }
        }
    }
    {
        aurora::LlvmCompileResult lr = llvm_compile(shader("sep_multi.frag.spv"));
        CHECK(lr.result.ok, ("sep_multi.frag: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.bindings.size() == 3,
                  "multi-sampler shader reports image + two sampler bindings");
            CHECK(lr.result.sampled_image_pairs.size() == 2,
                  "same texture with two samplers yields two pairings");
            if (lr.result.sampled_image_pairs.size() == 2) {
                const auto& p0 = lr.result.sampled_image_pairs[0];
                const auto& p1 = lr.result.sampled_image_pairs[1];
                CHECK(p0.image_binding == 0 && p1.image_binding == 0 &&
                          p0.sampler_binding == 1 && p1.sampler_binding == 2,
                      "two samplers pair with the same image binding");
                CHECK(p0.tex_descriptor_offset != p1.tex_descriptor_offset,
                      "distinct samplers get distinct merged TEX slots");
            }
        }
    }
    struct ShapeCase {
        const char* spv;
        bool arrayed;
        bool cube;
        bool volume;
        bool depth;
        aurora::BindingSlot::SampledType sampled;
        const char* opcode;
    } shapes[] = {
        {"sep_array.frag.spv", true, false, false, false,
         aurora::BindingSlot::SampledType::Float, "TEX"},
        {"sep_cube.frag.spv", false, true, false, false,
         aurora::BindingSlot::SampledType::Float, "TEX"},
        {"sep_volume.frag.spv", false, false, true, false,
         aurora::BindingSlot::SampledType::Float, "TEX.GRAD"},
        {"sep_shadow.frag.spv", false, false, false, true,
         aurora::BindingSlot::SampledType::Float, "TEX.GRAD"},
        {"sep_query.frag.spv", false, false, false, false,
         aurora::BindingSlot::SampledType::Float, ""},
        {"sep_integer.spv", false, false, false, false,
         aurora::BindingSlot::SampledType::Uint, "TEX"},
        {"sep_minlod.spv", false, false, false, false,
         aurora::BindingSlot::SampledType::Float, "TXL"},
        {"sep_fetch.frag.spv", false, false, false, false,
         aurora::BindingSlot::SampledType::Float, "TLD"},
    };
    for (const ShapeCase& c : shapes) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(c.spv));
        CHECK(lr.result.ok, (std::string(c.spv) + ": " +
                             lr.result.error).c_str());
        if (!lr.result.ok) continue;
        CHECK(lr.result.sampled_image_pairs.size() == 1,
              "separate shape yields one image/sampler pairing");
        bool have_image = false, have_sampler = false;
        for (const auto& b : lr.result.bindings) {
            if (b.binding == 0 && b.kind ==
                                      aurora::BindingSlot::Kind::SampledImage) {
                have_image = true;
                CHECK(b.separate_image, "shape image is separate");
                CHECK(b.sampled_arrayed == c.arrayed &&
                          b.sampled_cube == c.cube &&
                          b.sampled_volume == c.volume &&
                          b.sampled_depth == c.depth &&
                          b.sampled == c.sampled,
                      "separate shape metadata matches SPIR-V");
            }
            if (b.binding == 1 &&
                b.kind == aurora::BindingSlot::Kind::Sampler)
                have_sampler = true;
        }
        CHECK(have_image && have_sampler,
              "separate shape reports image and sampler bindings");
        if (c.opcode[0])
            CHECK(lr.result.listing.find(c.opcode) != std::string::npos,
                  "separate shape lowers to expected TEX/TLD opcode");
    }
    // Negative: dynamic/fixed separate-sampler descriptor arrays reject
    // loudly instead of silently lowering to a single sampler.
    {
        const std::vector<uint8_t> blob =
            read_file(shader("sep_sampler_array.frag.spv"));
        CHECK(!blob.empty(), "sep_sampler_array.frag.spv read");
        if (!blob.empty()) {
            aurora::LlvmCompileResult lr =
                aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
            CHECK(!lr.result.ok, "separate sampler arrays rejected");
            CHECK(lr.result.error.find("sampler descriptor arrays") !=
                      std::string::npos,
                  "separate sampler array diagnostic");
        }
    }
    // Layout-aware slot allocation: a reserved sampled-image slot forces the
    // merged pair descriptor into another free TEX slot; exhausting all 32
    // slots rejects loudly.
    {
        const std::vector<uint8_t> blob =
            read_file(shader("sep_sampler.frag.spv"));
        CHECK(!blob.empty(), "sep_sampler.frag.spv read for layout test");
        if (!blob.empty()) {
            aurora::CompileOptions opts;
            opts.binding_offsets[{0, 0}] = 0x100;
            opts.binding_offsets[{0, 1}] = 0x110;
            opts.reserved_tex_slots = 0x1u;  // slot 0 reserved by image
            aurora::LlvmCompileResult lr =
                aurora::compile_spirv_llvm(blob.data(), blob.size(), opts);
            CHECK(lr.result.ok, ("layout sep_sampler: " +
                                 lr.result.error).c_str());
            if (lr.result.ok &&
                lr.result.sampled_image_pairs.size() == 1) {
                CHECK(lr.result.sampled_image_pairs[0].tex_descriptor_offset ==
                          aurora::abi::TEXTURE_DESCRIPTOR_TABLE +
                              aurora::abi::TEXTURE_DESCRIPTOR_BYTES,
                      "merged pair uses first free TEX slot");
            }
            opts.reserved_tex_slots = 0xffffffffu;
            aurora::LlvmCompileResult exhausted =
                aurora::compile_spirv_llvm(blob.data(), blob.size(), opts);
            CHECK(!exhausted.result.ok,
                  "exhausted TEX descriptor slots reject separate pair");
            CHECK(exhausted.result.error.find("unused TEX descriptor slot") !=
                      std::string::npos,
                  "TEX slot exhaustion diagnostic");
        }
    }
    std::printf("  separate samplers/LLVM: OpSampledImage pair metadata, "
                "multiple samplers, shape breadth, array/slot negatives\n");
}

void test_sampler_array_pressure() {
    // The YCbCr conversion CTS sampler-array compute shader shape: four
    // combined-sampler descriptors in one array, sixteen TEX samples (four
    // per 16-byte output vector), and four dynamic-offset 128-bit stores.
    // All sixteen TEX results are live across the store region, so the
    // aligned four-register STG.128 windows exceed the 23-GPR SSA budget.
    // High-pressure vector-store scalarization must compile it to scalar
    // STG.U32 stores without changing the TEX count.
    std::string ir = "define void @main() {\nentry:\n";
    ir += "  %idx = call i32 @aurora.workgroup_id_x()\n";
    ir += "  %uv_off = shl i32 %idx, 3\n";
    ir += "  %uv_off64 = sext i32 %uv_off to i64\n";
    ir += "  %in = call ptr @aurora.buffer(i32 0)\n";
    ir += "  %inp = getelementptr i8, ptr %in, i64 %uv_off64\n";
    ir += "  %u = load float, ptr %inp, align 4\n";
    ir += "  %vp = getelementptr i8, ptr %inp, i64 4\n";
    ir += "  %v = load float, ptr %vp, align 4\n";
    for (int s = 0; s < 4; ++s)
        for (int c = 0; c < 4; ++c)
            ir += "  %t" + std::to_string(s) + "_" + std::to_string(c) +
                  " = call float @aurora.texture_sample(i32 " +
                  std::to_string(2400 + 48 * s) + ", float %u, float %v, i32 " +
                  std::to_string(c) + ")\n";
    ir += "  %out_off = shl i32 %idx, 6\n";
    ir += "  %out_off64 = sext i32 %out_off to i64\n";
    ir += "  %out = call ptr @aurora.buffer(i32 1)\n";
    ir += "  %outp = getelementptr i8, ptr %out, i64 %out_off64\n";
    for (int s = 0; s < 4; ++s) {
        if (s != 0)
            ir += "  %outp" + std::to_string(s) +
                  " = getelementptr i8, ptr %outp, i64 " +
                  std::to_string(16 * s) + "\n";
        const std::string ptr =
            s == 0 ? "%outp" : "%outp" + std::to_string(s);
        for (int c = 0; c < 4; ++c) {
            const std::string src =
                c == 0 ? "poison"
                       : "%v" + std::to_string(s) + "_" + std::to_string(c - 1);
            ir += "  %v" + std::to_string(s) + "_" + std::to_string(c) +
                  " = insertelement <4 x float> " + src + ", float %t" +
                  std::to_string(s) + "_" + std::to_string(c) + ", i64 " +
                  std::to_string(c) + "\n";
        }
        ir += "  store <4 x float> %v" + std::to_string(s) + "_3, ptr " +
              ptr + ", align 16\n";
    }
    ir += "  ret void\n}\n";
    aurora::llvm_backend::BackendResult be =
        aurora::llvm_backend::llvm_ir_to_aisa(ir, {}, {}, 0);
    CHECK(be.ok, ("sampler array pressure: " + be.error).c_str());
    if (!be.ok) return;
    uint32_t tex = 0, stg128 = 0, stg32 = 0;
    for (uint64_t word : be.code) {
        const aurora::aisa::Instr in = aurora::aisa::Instr::decode(word);
        if (in.cls == aurora::aisa::CLS_TEX &&
            in.op_base() == aurora::aisa::tex::TEX)
            ++tex;
        if (in.cls != aurora::aisa::CLS_MEM) continue;
        if (in.op_base() == aurora::aisa::mem::STG) {
            if (in.typ == aurora::aisa::TYP_128) ++stg128;
            if (in.typ == aurora::aisa::TYP_U32) ++stg32;
        }
    }
    CHECK(tex == 16, "sampler array pressure emits 16 TEX samples");
    CHECK(stg128 == 0, "sampler array pressure scalarizes vector stores");
    CHECK(stg32 == 16,
          "sampler array pressure emits 16 scalar STG.U32 stores");
}

void test_store_consumed_load_pressure() {
    // A straight-line copy of 32 values from a storage buffer into workgroup
    // memory (the scalar float32 shared-atomic initialization shape) keeps
    // every load live until the store region in LLVM IR, exceeding the
    // 23-GPR budget unless each single-use load (and private GEP chain) is
    // sunk to its disjoint-space store in the pressure-relief retry.
    std::string ir =
        "declare ptr @aurora.buffer(i32)\n"
        "declare ptr @aurora.shared(i32)\n"
        "define void @main() {\nentry:\n"
        "  %dst = call ptr @aurora.shared(i32 0)\n"
        "  %src = call ptr @aurora.buffer(i32 0)\n";
    for (int k = 0; k < 32; ++k) {
        if (k != 0)
            ir += "  %lp" + std::to_string(k) +
                  " = getelementptr i8, ptr %src, i64 " +
                  std::to_string(4 * k) + "\n";
        ir += "  %v" + std::to_string(k) + " = load float, ptr " +
              (k == 0 ? std::string("%src") : "%lp" + std::to_string(k)) +
              ", align 4\n";
    }
    for (int k = 0; k < 32; ++k) {
        if (k != 0)
            ir += "  %dp" + std::to_string(k) +
                  " = getelementptr i8, ptr %dst, i64 " +
                  std::to_string(4 * k) + "\n";
        ir += "  store float %v" + std::to_string(k) + ", ptr " +
              (k == 0 ? std::string("%dst") : "%dp" + std::to_string(k)) +
              ", align 4\n";
    }
    ir += "  ret void\n}\n";
    aurora::llvm_backend::BackendResult be =
        aurora::llvm_backend::llvm_ir_to_aisa(ir, {}, {}, 0);
    CHECK(be.ok, ("store-consumed load pressure: " + be.error).c_str());
    if (be.ok) {
        uint32_t ldg = 0, sts = 0;
        for (uint64_t word : be.code) {
            const aurora::aisa::Instr in = aurora::aisa::Instr::decode(word);
            if (in.cls != aurora::aisa::CLS_MEM) continue;
            if (in.op_base() == aurora::aisa::mem::LDG &&
                in.typ == aurora::aisa::TYP_U32)
                ++ldg;
            if (in.op_base() == aurora::aisa::mem::STS) ++sts;
        }
        CHECK(ldg == 32 && sts == 32,
              "store-consumed load pressure preserves 32 LDG/32 STS");
    }

    // Same-space copies are not sunk across potentially-aliasing stores; a
    // genuinely over-budget same-space block still rejects loudly.
    std::string same =
        "declare ptr @aurora.buffer(i32)\n"
        "define void @main() {\nentry:\n"
        "  %src = call ptr @aurora.buffer(i32 0)\n"
        "  %dst = call ptr @aurora.buffer(i32 1)\n";
    for (int k = 0; k < 32; ++k) {
        if (k != 0)
            same += "  %lp" + std::to_string(k) +
                    " = getelementptr i8, ptr %src, i64 " +
                    std::to_string(4 * k) + "\n";
        same += "  %v" + std::to_string(k) + " = load float, ptr " +
                (k == 0 ? std::string("%src") : "%lp" + std::to_string(k)) +
                ", align 4\n";
    }
    for (int k = 0; k < 32; ++k) {
        if (k != 0)
            same += "  %dp" + std::to_string(k) +
                    " = getelementptr i8, ptr %dst, i64 " +
                    std::to_string(4 * k) + "\n";
        same += "  store float %v" + std::to_string(k) + ", ptr " +
                (k == 0 ? std::string("%dst") : "%dp" + std::to_string(k)) +
                ", align 4\n";
    }
    same += "  ret void\n}\n";
    aurora::llvm_backend::BackendResult over =
        aurora::llvm_backend::llvm_ir_to_aisa(same, {}, {}, 0);
    CHECK(!over.ok, "same-space copy pressure rejected");
    CHECK(over.error.find("23 GPR SSA budget") != std::string::npos,
          "same-space copy pressure diagnostic names the 23-GPR budget");
}

void test_stage_input_load_sink() {
    // Graphics pass-through varyings are loaded in the entry block and stored
    // after a compute region.  With twenty live values crossing the branch the
    // four early stage-input loads exceed the 23-GPR budget unless the backend
    // sinks their private address chains/loads to the later use block.
    std::string ir =
        "declare ptr @aurora.stage_in(i32)\n"
        "declare ptr @aurora.stage_out(i32)\n"
        "define void @main() {\nentry:\n";
    for (int k = 0; k < 4; ++k) {
        ir += "  %sp" + std::to_string(k) + " = call ptr @aurora.stage_in(i32 " +
              std::to_string(4 * k) + ")\n";
        ir += "  %sv" + std::to_string(k) + " = load float, ptr %sp" +
              std::to_string(k) + ", align 4\n";
    }
    ir += "  %in = call ptr @aurora.buffer(i32 0)\n";
    for (int k = 0; k < 20; ++k) {
        if (k == 0) {
            ir += "  %x0 = load i32, ptr %in, align 4\n";
        } else {
            ir += "  %ip" + std::to_string(k) +
                  " = getelementptr i8, ptr %in, i64 " +
                  std::to_string(4 * k) + "\n";
            ir += "  %x" + std::to_string(k) + " = load i32, ptr %ip" +
                  std::to_string(k) + ", align 4\n";
        }
    }
    ir += "  br label %body\nbody:\n";
    ir += "  %a1 = add i32 %x0, %x1\n";
    for (int k = 2; k < 20; ++k)
        ir += "  %a" + std::to_string(k) + " = add i32 %a" +
              std::to_string(k - 1) + ", %x" + std::to_string(k) + "\n";
    ir += "  %out = call ptr @aurora.buffer(i32 1)\n";
    ir += "  store i32 %a19, ptr %out, align 4\n";
    for (int k = 0; k < 4; ++k) {
        ir += "  %op" + std::to_string(k) + " = call ptr @aurora.stage_out(i32 " +
              std::to_string(4 * k) + ")\n";
        ir += "  store float %sv" + std::to_string(k) + ", ptr %op" +
              std::to_string(k) + ", align 4\n";
    }
    ir += "  ret void\n}\n";
    aurora::llvm_backend::BackendResult be =
        aurora::llvm_backend::llvm_ir_to_aisa(ir, {}, {}, 0);
    CHECK(be.ok, ("stage input load sink pressure: " + be.error).c_str());
}

void test_i64_shift_pressure() {
    // Four 64-bit vector shifts with all eight i64 loads ahead of the stores
    // exercise pair-borrow coalescing and the wide-shift pressure scheduler
    // (the pattern used by vec4 i64/u64 shift SPIR-V tests).
    std::string ir = "define void @main() {\nentry:\n";
    ir += "  %in = call ptr @aurora.buffer(i32 0)\n";
    ir += "  %sh_in = call ptr @aurora.buffer(i32 1)\n";
    for (int k = 0; k < 4; ++k) {
        if (k == 0) {
            ir += "  %x0 = load i64, ptr %in, align 8\n";
            ir += "  %c0 = load i64, ptr %sh_in, align 8\n";
        } else {
            ir += "  %xp" + std::to_string(k) +
                  " = getelementptr i8, ptr %in, i64 " +
                  std::to_string(8 * k) + "\n";
            ir += "  %x" + std::to_string(k) + " = load i64, ptr %xp" +
                  std::to_string(k) + ", align 8\n";
            ir += "  %cp" + std::to_string(k) +
                  " = getelementptr i8, ptr %sh_in, i64 " +
                  std::to_string(8 * k) + "\n";
            ir += "  %c" + std::to_string(k) + " = load i64, ptr %cp" +
                  std::to_string(k) + ", align 8\n";
        }
    }
    for (int k = 0; k < 4; ++k)
        ir += "  %r" + std::to_string(k) + " = shl i64 %x" +
              std::to_string(k) + ", %c" + std::to_string(k) + "\n";
    ir += "  %out = call ptr @aurora.buffer(i32 2)\n";
    for (int k = 0; k < 4; ++k) {
        if (k == 0) {
            ir += "  store i64 %r0, ptr %out, align 8\n";
        } else {
            ir += "  %op" + std::to_string(k) +
                  " = getelementptr i8, ptr %out, i64 " +
                  std::to_string(8 * k) + "\n";
            ir += "  store i64 %r" + std::to_string(k) + ", ptr %op" +
                  std::to_string(k) + ", align 8\n";
        }
    }
    ir += "  ret void\n}\n";
    aurora::llvm_backend::BackendResult be =
        aurora::llvm_backend::llvm_ir_to_aisa(ir, {}, {}, 0);
    CHECK(be.ok, ("i64 shift pressure: " + be.error).c_str());
    if (!be.ok) return;
    uint32_t shl64 = 0;
    for (uint64_t word : be.code) {
        const aurora::aisa::Instr in = aurora::aisa::Instr::decode(word);
        if (in.cls == aurora::aisa::CLS_SYS &&
            in.op_base() == aurora::aisa::sys::SHL64)
            ++shl64;
    }
    CHECK(shl64 == 4, "i64 shift pressure emits four SHL64 words");
}

void test_subgroup_rotate_pressure() {
    // Loop-carried i64vec4 merged through a branch tree whose leaf issues four
    // clustered SHFL64 calls.  The headered 64-bit phis plus ballot stay live
    // across the loop, the dominating block holds four i64 input loads, and
    // the merge block feeds a latch before returning to the header (the shape
    // of the CTS subgroupclusteredrotate i64vec4/uniform cases).  Without
    // pressure-relief load rematerialization and loop-header/merge phi
    // aliasing this exceeds the 23-GPR SSA budget at the second shuffle.
    const std::string ir =
        "declare i32 @aurora.subgroup_ballot(i32)\n"
        "declare i32 @aurora.subgroup_local_id()\n"
        "declare ptr @aurora.buffer(i32)\n"
        "declare i64 @aurora.subgroup_shfl64(i64, i32, i32)\n"
        "define void @main() {\n"
        "entry:\n"
        "  %ballot = call i32 @aurora.subgroup_ballot(i32 1)\n"
        "  br label %loop\n"
        "loop:\n"
        "  %acc = phi i32 [ 1, %entry ], [ %next_acc, %latch ]\n"
        "  %it = phi i32 [ 1, %entry ], [ %next_it, %latch ]\n"
        "  %a0 = phi i64 [ 0, %entry ], [ %m0, %latch ]\n"
        "  %a1 = phi i64 [ 0, %entry ], [ %m1, %latch ]\n"
        "  %a2 = phi i64 [ 0, %entry ], [ %m2, %latch ]\n"
        "  %a3 = phi i64 [ 0, %entry ], [ %m3, %latch ]\n"
        "  %cond = icmp ult i32 %it, 33\n"
        "  br i1 %cond, label %tree, label %done\n"
        "tree:\n"
        "  %lid = call i32 @aurora.subgroup_local_id()\n"
        "  %base = call ptr @aurora.buffer(i32 272)\n"
        "  %off = shl i32 %lid, 5\n"
        "  %mask = and i32 %off, 992\n"
        "  %off64 = zext i32 %mask to i64\n"
        "  %p0 = getelementptr i8, ptr %base, i64 %off64\n"
        "  %in0 = load i64, ptr %p0, align 8\n"
        "  %p1 = getelementptr i8, ptr %p0, i64 8\n"
        "  %in1 = load i64, ptr %p1, align 8\n"
        "  %p2 = getelementptr i8, ptr %p0, i64 16\n"
        "  %in2 = load i64, ptr %p2, align 8\n"
        "  %p3 = getelementptr i8, ptr %p0, i64 24\n"
        "  %in3 = load i64, ptr %p3, align 8\n"
        "  %pivot = icmp ult i32 %it, 8\n"
        "  br i1 %pivot, label %leaf, label %merge\n"
        "leaf:\n"
        "  %l2 = call i32 @aurora.subgroup_local_id()\n"
        "  %idx = and i32 %l2, 31\n"
        "  %r0 = call i64 @aurora.subgroup_shfl64(i64 %in0, i32 %idx, i32 0)\n"
        "  %r1 = call i64 @aurora.subgroup_shfl64(i64 %in1, i32 %idx, i32 0)\n"
        "  %r2 = call i64 @aurora.subgroup_shfl64(i64 %in2, i32 %idx, i32 0)\n"
        "  %r3 = call i64 @aurora.subgroup_shfl64(i64 %in3, i32 %idx, i32 0)\n"
        "  br label %merge\n"
        "merge:\n"
        "  %m0 = phi i64 [ %r0, %leaf ], [ %a0, %tree ]\n"
        "  %m1 = phi i64 [ %r1, %leaf ], [ %a1, %tree ]\n"
        "  %m2 = phi i64 [ %r2, %leaf ], [ %a2, %tree ]\n"
        "  %m3 = phi i64 [ %r3, %leaf ], [ %a3, %tree ]\n"
        "  %x0 = xor i64 %m0, %m1\n"
        "  %x1 = xor i64 %m2, %m3\n"
        "  %x2 = xor i64 %x0, %x1\n"
        "  %low = trunc i64 %x2 to i32\n"
        "  br label %latch\n"
        "latch:\n"
        "  %next_acc = and i32 %ballot, %low\n"
        "  %next_it = shl i32 %it, 1\n"
        "  br label %loop\n"
        "done:\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult be =
        aurora::llvm_backend::llvm_ir_to_aisa(ir, {}, {}, 0);
    CHECK(be.ok, ("subgroup rotate i64vec4 pressure: " + be.error).c_str());
    if (be.ok) {
        uint32_t shfl = 0;
        for (uint64_t word : be.code) {
            const aurora::aisa::Instr in = aurora::aisa::Instr::decode(word);
            if (in.cls == aurora::aisa::CLS_MISC &&
                in.op_base() == aurora::aisa::misc::SHFL_IDX)
                ++shfl;
        }
        CHECK(shfl == 8,
              "subgroup rotate i64vec4 pressure emits eight SHFL words");
    }

    // Genuine same-block pressure still rejects loudly; the pressure-relief
    // retry must not silently spill or accept over-budget shaders.
    std::string neg = "declare ptr @aurora.buffer(i32)\n"
                      "define void @main() {\nentry:\n"
                      "  %base = call ptr @aurora.buffer(i32 0)\n";
    for (int k = 0; k < 24; ++k) {
        neg += "  %p" + std::to_string(k) +
               " = getelementptr i8, ptr %base, i64 " +
               std::to_string(4 * k) + "\n";
        neg += "  %v" + std::to_string(k) + " = load i32, ptr %p" +
               std::to_string(k) + ", align 4\n";
    }
    neg += "  %s0 = add i32 %v0, %v1\n";
    for (int k = 2; k < 24; ++k)
        neg += "  %s" + std::to_string(k - 1) + " = add i32 %s" +
               std::to_string(k - 2) + ", %v" + std::to_string(k) + "\n";
    neg += "  %out = call ptr @aurora.buffer(i32 1)\n"
           "  store i32 %s22, ptr %out, align 4\n"
           "  ret void\n}\n";
    aurora::llvm_backend::BackendResult over =
        aurora::llvm_backend::llvm_ir_to_aisa(neg, {}, {}, 0);
    CHECK(!over.ok, "genuine 24-value pressure rejected");
    CHECK(over.error.find("23 GPR SSA budget") != std::string::npos,
          "genuine pressure diagnostic names the 23-GPR budget");
}

void test_diagnostics() {
    std::vector<uint8_t> garbage(64, 0xAB);
    aurora::LlvmCompileResult bad =
        aurora::compile_spirv_llvm(garbage.data(), garbage.size(), {});
    CHECK(!bad.result.ok, "garbage SPIR-V rejected");
    CHECK(bad.result.error.find("SPIR-V") != std::string::npos,
          "garbage diagnostic mentions SPIR-V");

    // Structured non-uniform branches are lowered now; the legacy strict
    // option is accepted but must not reject the supported path.
    const std::vector<uint8_t> vecadd = read_file(shader("vecadd.spv"));
    aurora::CompileOptions opts;
    opts.reject_non_uniform_branches = true;
    aurora::LlvmCompileResult un =
        aurora::compile_spirv_llvm(vecadd.data(), vecadd.size(), opts);
    CHECK(un.result.ok, un.result.error.c_str());
    CHECK(un.result.listing.find("BSSY") != std::string::npos,
          "vecadd guard is lowered through a mask-stack region");

    // A genuinely unstructured divergent CFG still fails loudly instead of
    // emitting a branch that the mask stack cannot reconverge.
    const std::string bad_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %v = call i32 @aurora.global_id_x()\n"
        "  %c = icmp eq i32 %v, 0\n"
        "  br i1 %c, label %a, label %b\n"
        "a:\n"
        "  ret void\n"
        "b:\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult be =
        aurora::llvm_backend::llvm_ir_to_aisa(bad_ir, {}, {}, 0);
    CHECK(!be.ok, "unstructured divergent CFG rejected");
    CHECK(be.error.find("unstructured") != std::string::npos,
          "unstructured diagnostic mentions CFG");

    // H1 direct LLVM IR reproducer: the phi operands are both uniform
    // constants but they arrive on different edges of a divergent branch.
    const std::string phi_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %i = call i32 @aurora.global_id_x()\n"
        "  %odd = and i32 %i, 1\n"
        "  %c = icmp ne i32 %odd, 0\n"
        "  br i1 %c, label %then, label %else\n"
        "then:\n"
        "  br label %merge\n"
        "else:\n"
        "  br label %merge\n"
        "merge:\n"
        "  %x = phi i32 [ 3, %then ], [ 4, %else ]\n"
        "  %is3 = icmp eq i32 %x, 3\n"
        "  br i1 %is3, label %a, label %b\n"
        "a:\n"
        "  br label %join\n"
        "b:\n"
        "  br label %join\n"
        "join:\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult phi =
        aurora::llvm_backend::llvm_ir_to_aisa(phi_ir, {}, {}, 0);
    CHECK(phi.ok, ("phi reproducer: " + phi.error).c_str());
    if (phi.ok) {
        check_regions(phi.code, "phi reproducer");
        const bool has_bssy = std::any_of(
            phi.code.begin(), phi.code.end(), [](uint64_t w) {
                const aurora::aisa::Instr i =
                    aurora::aisa::Instr::decode(w);
                return i.cls == aurora::aisa::CLS_CTRL &&
                       i.op_base() == aurora::aisa::ctrl::BSSY;
            });
        CHECK(has_bssy, "control-sensitive phi branch gets BSSY");
    }

    // H1 loop-exit variant: a loop-header phi with uniform constants is
    // uniform while the loop runs, but lanes that exit after different trip
    // counts observe different values.  A branch on it after the loop needs a
    // fresh region (the loop's region already closed at the exit BSYNC).
    const std::string loop_phi_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %i = call i32 @aurora.global_id_x()\n"
        "  %lim = and i32 %i, 3\n"
        "  br label %header\n"
        "header:\n"
        "  %k = phi i32 [ 0, %entry ], [ %kn, %latch ]\n"
        "  %x = phi i32 [ 3, %entry ], [ 4, %latch ]\n"
        "  %lc = icmp ult i32 %k, %lim\n"
        "  br i1 %lc, label %latch, label %exit\n"
        "latch:\n"
        "  %kn = add i32 %k, 1\n"
        "  br label %header\n"
        "exit:\n"
        "  %is3 = icmp eq i32 %x, 3\n"
        "  br i1 %is3, label %a, label %b\n"
        "a:\n"
        "  br label %join\n"
        "b:\n"
        "  br label %join\n"
        "join:\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult lp =
        aurora::llvm_backend::llvm_ir_to_aisa(loop_phi_ir, {}, {}, 0);
    CHECK(lp.ok, ("loop-exit phi reproducer: " + lp.error).c_str());
    if (lp.ok) {
        check_regions(lp.code, "loop-exit phi reproducer");
        int bssy_count = 0;
        for (uint64_t w : lp.code) {
            const aurora::aisa::Instr i = aurora::aisa::Instr::decode(w);
            if (i.cls == aurora::aisa::CLS_CTRL &&
                i.op_base() == aurora::aisa::ctrl::BSSY)
                ++bssy_count;
        }
        CHECK(bssy_count >= 2,
              "loop-exit phi branch gets its own BSSY after the loop region");
    }

    // H1 control-dependence variant: the exit phi merges constants from the
    // loop header and the per-lane break block.  Both operands are uniform,
    // but the incoming blocks are control-dependent on non-uniform branches,
    // so the post-loop branch needs a region outside the loop's own region.
    const std::string break_phi_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %i = call i32 @aurora.global_id_x()\n"
        "  %lim = and i32 %i, 3\n"
        "  br label %header\n"
        "header:\n"
        "  %k = phi i32 [ 0, %entry ], [ %kn, %body ]\n"
        "  %lc = icmp ult i32 %k, %lim\n"
        "  br i1 %lc, label %body, label %exit\n"
        "body:\n"
        "  %kn = add i32 %k, 1\n"
        "  %bc = icmp eq i32 %i, 0\n"
        "  br i1 %bc, label %exit, label %header\n"
        "exit:\n"
        "  %x = phi i32 [ 3, %header ], [ 4, %body ]\n"
        "  %is3 = icmp eq i32 %x, 3\n"
        "  br i1 %is3, label %a, label %b\n"
        "a:\n"
        "  br label %join\n"
        "b:\n"
        "  br label %join\n"
        "join:\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult bp =
        aurora::llvm_backend::llvm_ir_to_aisa(break_phi_ir, {}, {}, 0);
    CHECK(bp.ok, ("break-exit phi reproducer: " + bp.error).c_str());
    if (bp.ok) {
        check_regions(bp.code, "break-exit phi reproducer");
        int bssy_count = 0;
        for (uint64_t w : bp.code) {
            const aurora::aisa::Instr i = aurora::aisa::Instr::decode(w);
            if (i.cls == aurora::aisa::CLS_CTRL &&
                i.op_base() == aurora::aisa::ctrl::BSSY)
                ++bssy_count;
        }
        CHECK(bssy_count >= 2,
              "break-exit phi branch gets a region outside the loop");
    }

    // H2 direct reproducer: entry conditionally branches to the loop header,
    // so the header's unique external predecessor is a guard block rather than
    // a plain preheader.  The loop condition is lane-varying and needs PBREAK,
    // so this must be rejected before any region is emitted.
    const std::string guard_loop_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %i = call i32 @aurora.global_id_x()\n"
        "  %odd = and i32 %i, 1\n"
        "  %c = icmp ne i32 %odd, 0\n"
        "  br i1 %c, label %header, label %done\n"
        "header:\n"
        "  %j = phi i32 [ 0, %entry ], [ %next, %body ]\n"
        "  %lc = icmp ult i32 %i, 5\n"
        "  br i1 %lc, label %body, label %done\n"
        "body:\n"
        "  %next = add i32 %j, 1\n"
        "  br label %header\n"
        "done:\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult gl =
        aurora::llvm_backend::llvm_ir_to_aisa(guard_loop_ir, {}, {}, 0);
    CHECK(!gl.ok, "conditional-guard loop preheader rejected");
    CHECK(gl.error.find("preheader") != std::string::npos ||
              gl.error.find("unconditional") != std::string::npos,
          "guard-loop diagnostic names the preheader restriction");

    // Irreducible CFG: two entries into one SCC, no natural loop header.
    const std::string irreducible_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %i = call i32 @aurora.global_id_x()\n"
        "  %c = icmp eq i32 %i, 0\n"
        "  br i1 %c, label %a, label %b\n"
        "a:\n"
        "  br label %cblock\n"
        "b:\n"
        "  br label %cblock\n"
        "cblock:\n"
        "  br i1 %c, label %a, label %done\n"
        "done:\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult irr =
        aurora::llvm_backend::llvm_ir_to_aisa(irreducible_ir, {}, {}, 0);
    CHECK(!irr.ok, "irreducible CFG rejected");
    CHECK(irr.error.find("irreducible") != std::string::npos,
          "irreducible diagnostic names the CFG class");

    // Compile-time mask-stack depth limit: 8 nested divergent loops compile,
    // 9 are rejected before runtime.  Each loop has its own exit so region
    // coalescing cannot collapse the nesting.
    auto nested_loop_ir = [](int depth) {
        std::string ir =
            "define void @main() {\n"
            "entry:\n"
            "  %i = call i32 @aurora.global_id_x()\n"
            "  %c = icmp eq i32 %i, 0\n"
            "  br label %p1\n";
        for (int i = 1; i <= depth; ++i) {
            ir += "p" + std::to_string(i) + ":\n  br label %h" +
                  std::to_string(i) + "\n";
            ir += "h" + std::to_string(i) + ":\n  br i1 %c, label %b" +
                  std::to_string(i) + ", label %e" + std::to_string(i) + "\n";
            ir += "b" + std::to_string(i) + ":\n  br label %" +
                  (i < depth ? "p" + std::to_string(i + 1)
                             : "h" + std::to_string(i)) +
                  "\n";
        }
        ir += "e" + std::to_string(depth) + ":\n  br label %" +
              (depth == 1 ? std::string("done")
                          : "l" + std::to_string(depth - 1)) +
              "\n";
        for (int i = depth - 1; i >= 1; --i) {
            ir += "l" + std::to_string(i) + ":\n  br label %h" +
                  std::to_string(i) + "\n";
            ir += "e" + std::to_string(i) + ":\n  br label %" +
                  (i == 1 ? std::string("done")
                          : "l" + std::to_string(i - 1)) +
                  "\n";
        }
        ir += "done:\n  ret void\n}\n";
        return ir;
    };
    aurora::llvm_backend::BackendResult d8 =
        aurora::llvm_backend::llvm_ir_to_aisa(nested_loop_ir(8), {}, {}, 0);
    CHECK(d8.ok, ("depth-8 regions: " + d8.error).c_str());
    if (d8.ok) check_regions(d8.code, "depth-8 regions");
    aurora::llvm_backend::BackendResult d9 =
        aurora::llvm_backend::llvm_ir_to_aisa(nested_loop_ir(9), {}, {}, 0);
    CHECK(!d9.ok, "depth-9 mask stack rejected at compile time");
    CHECK(d9.error.find("depth 8") != std::string::npos,
          "depth diagnostic mentions the architectural limit");
}

// Execute atomic.comp (2 workgroups x 64 threads, 128 invocations) and
// validate both the final words and every returned old value.
bool run_atomic_kernel(const aurora::CompileResult& cr,
                       std::vector<uint32_t>* data_words,
                       std::vector<uint32_t>* signed_words,
                       std::vector<uint32_t>* old_words,
                       uint64_t* instructions, uint32_t* atom_count) {
    aurora::Memory mem;
    std::string err;
    const uint64_t data = mem.allocate(8192, 64, &err);
    const uint64_t sdata = mem.allocate(8192, 64, &err);
    const uint64_t out = mem.allocate(8192, 64, &err);
    if (!data || !sdata || !out) return false;
    std::vector<uint32_t> dw(2048, 0), sw(2048, 0), ow(2048, 0);
    dw[0] = 0;            // add counter
    dw[1] = 0xFFFFFFFFu;  // unsigned min
    dw[2] = 0;            // unsigned max
    dw[3] = 0xFFFFFFFFu;  // and mask
    dw[4] = 0;            // or mask
    dw[5] = 0;            // xor mask
    dw[6] = 1000;         // exchange
    dw[7] = 11;           // compare/exchange
    sw[0] = 0x7FFFFFFFu;  // signed min
    sw[1] = 0x80000000u;  // signed max
    sw[2] = 0;            // signed add
    if (!mem.write(data, dw.data(), dw.size() * 4, &err) ||
        !mem.write(sdata, sw.data(), sw.size() * 4, &err) ||
        !mem.write(out, ow.data(), ow.size() * 4, &err))
        return false;
    std::vector<uint8_t> push;
    aurora::Kernel k = make_kernel(
        cr, 2, {{{0, 0}, data}, {{0, 1}, sdata}, {{0, 2}, out}}, push);
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "atomic dispatch: %s\n",
                     r.fault.message.c_str());
        return false;
    }
    *instructions = r.instructions;
    *atom_count = 0;
    for (uint64_t w : cr.code) {
        const aurora::aisa::Instr in = aurora::aisa::Instr::decode(w);
        if (in.cls == aurora::aisa::CLS_MEM &&
            (in.op_base() == aurora::aisa::mem::ATOM ||
             in.op_base() == aurora::aisa::mem::ATOMS))
            ++*atom_count;
    }
    data_words->assign(dw.size(), 0);
    signed_words->assign(sw.size(), 0);
    old_words->assign(ow.size(), 0);
    return mem.read(data, data_words->data(), data_words->size() * 4, &err) &&
           mem.read(sdata, signed_words->data(), signed_words->size() * 4,
                    &err) &&
           mem.read(out, old_words->data(), old_words->size() * 4, &err);
}

void test_atomics() {
    const std::vector<uint8_t> blob = read_file(shader("atomic.spv"));
    CHECK(!blob.empty(), "atomic.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("atomic.before.ll", lr.spirv_ir);
    maybe_dump("atomic.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, lr.result.error.c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.local_size[0] == 64, "atomic local size");
    CHECK(lr.result.bindings.size() == 3, "atomic binding count");

    std::vector<uint32_t> data, sdata, out;
    uint64_t insns = 0;
    uint32_t atoms = 0;
    CHECK(run_atomic_kernel(lr.result, &data, &sdata, &out, &insns, &atoms),
          "atomic kernel dispatch");
    CHECK(atoms == 13, "atomic kernel emits 13 ATOM/ATOMS instructions");
    std::printf("atomic kernel: %zu AISA words, %u ATOM words, "
                "%llu instructions\n",
                lr.result.code.size(), atoms,
                static_cast<unsigned long long>(insns));

    CHECK(data[0] == 128, "atomicAdd final value");
    std::vector<uint32_t> adds(out.begin(), out.begin() + 128);
    std::sort(adds.begin(), adds.end());
    bool add_perm = true;
    for (uint32_t i = 0; i < 128; ++i)
        if (adds[i] != i) add_perm = false;
    CHECK(add_perm, "atomicAdd returned every old value once");
    CHECK(data[1] == 1, "atomicMin (unsigned) final value");
    CHECK(data[2] == 128, "atomicMax (unsigned) final value");
    CHECK(data[3] == 0xFFFFFF00u, "atomicAnd final value");
    CHECK(data[4] == 0xFFu, "atomicOr final value");
    CHECK(data[5] == 0u, "atomicXor final value");
    CHECK(data[6] < 128u, "atomicExchange final value");
    CHECK(data[7] == 22u, "atomicCompSwap final value");
    CHECK(data[8] == 64u, "shared atomicAdd final value");

    std::vector<uint32_t> exch(out.begin() + 768, out.begin() + 896);
    CHECK(std::count(exch.begin(), exch.end(), 1000u) == 1,
          "atomicExchange returned the initial value once");
    std::vector<uint32_t> cas(out.begin() + 896, out.begin() + 1024);
    CHECK(std::count(cas.begin(), cas.end(), 11u) == 1,
          "atomicCompSwap succeeded exactly once");
    CHECK(std::count(cas.begin(), cas.end(), 22u) == 127,
          "atomicCompSwap failures returned the current value");

    CHECK(sdata[0] == 1, "atomicMin (signed) final value");
    CHECK(sdata[1] == 128, "atomicMax (signed) final value");
    CHECK(sdata[2] == 0xFFFFFF80u, "atomicAdd (signed) final value");
    std::vector<int32_t> ssub;
    for (size_t i = 0; i < 128; ++i)
        ssub.push_back(static_cast<int32_t>(out[1280 + i]));
    std::sort(ssub.begin(), ssub.end());
    bool sub_perm = true;
    for (int32_t i = 0; i < 128; ++i)
        if (ssub[static_cast<size_t>(i)] != i - 127) sub_perm = false;
    CHECK(sub_perm, "atomicAdd(-1) returned every old value once");
    std::vector<uint32_t> shared_old(out.begin() + 1408,
                                     out.begin() + 1536);
    std::sort(shared_old.begin(), shared_old.end());
    bool shared_perm = true;
    for (uint32_t i = 0; i < 128; ++i)
        if (shared_old[i] != i / 2) shared_perm = false;
    CHECK(shared_perm, "shared atomicAdd returned every old value twice");

    // Unsupported widths/selectors/scopes/semantics must fail loudly.
    const std::string base =
        "define void @main() {\nentry:\n"
        "  %p = call ptr @aurora.buffer(i32 256)\n";
    auto rejects = [&](const std::string& call, const char* needle,
                       const char* what) {
        aurora::llvm_backend::BackendResult br =
            aurora::llvm_backend::llvm_ir_to_aisa(
                base + "  %o = " + call + "\n  ret void\n}\n", {}, {}, 0);
        CHECK(!br.ok, what);
        CHECK(br.error.find(needle) != std::string::npos,
              (std::string(what) + " diagnostic").c_str());
    };
    rejects("call i32 @aurora.atomic_i32(ptr %p, i32 1, i32 0, i32 0, "
            "i32 6, i32 1, i32 0)",
            "32-bit", "64-bit atomic width rejected");
    rejects("call i32 @aurora.atomic_i32(ptr %p, i32 1, i32 0, i32 9, "
            "i32 4, i32 1, i32 0)",
            "selector", "unknown atomic selector rejected");
    rejects("call i32 @aurora.atomic_i32(ptr %p, i32 1, i32 0, i32 0, "
            "i32 4, i32 5, i32 0)",
            "scope", "queue-family atomic scope rejected");
    rejects("call i32 @aurora.atomic_i32(ptr %p, i32 1, i32 0, i32 0, "
            "i32 4, i32 1, i32 32768)",
            "semantics", "volatile atomic semantics rejected");
    {
        const std::string misaligned =
            "define void @main() {\nentry:\n"
            "  %p = call ptr @aurora.buffer(i32 256)\n"
            "  %q = getelementptr i8, ptr %p, i64 2\n"
            "  %o = call i32 @aurora.atomic_i32(ptr %q, i32 1, i32 0, "
            "i32 0, i32 4, i32 1, i32 0)\n"
            "  ret void\n}\n";
        aurora::llvm_backend::BackendResult br =
            aurora::llvm_backend::llvm_ir_to_aisa(misaligned, {}, {}, 0);
        CHECK(!br.ok, "misaligned atomic address rejected");
        CHECK(br.error.find("aligned") != std::string::npos,
              "misaligned atomic diagnostic");
    }

    // Direct LLVM IR: all 64-bit selectors and shared pointers are accepted;
    // unknown selectors, malformed signed flags and misaligned addresses are
    // rejected loudly.
    auto rejects64 = [&](const std::string& ir, const char* needle,
                         const char* what) {
        aurora::llvm_backend::BackendResult br =
            aurora::llvm_backend::llvm_ir_to_aisa(ir, {}, {}, 0);
        CHECK(!br.ok, what);
        CHECK(br.error.find(needle) != std::string::npos,
              (std::string(what) + " diagnostic").c_str());
    };
    const std::string b64 =
        "define void @main() {\nentry:\n"
        "  %p = call ptr @aurora.buffer(i32 256)\n";
    {
        const std::string shared_ir =
            "define void @main() {\nentry:\n"
            "  %p = call ptr @aurora.shared(i32 0)\n"
            "  %o = call i64 @aurora.atomic_i64(ptr %p, i64 1, i64 0, "
            "i32 1, i32 6, i32 1, i32 0, i32 1)\n  ret void\n}\n";
        aurora::llvm_backend::BackendResult br =
            aurora::llvm_backend::llvm_ir_to_aisa(shared_ir, {}, {}, 0);
        CHECK(br.ok, ("64-bit shared atomic MIN.S64 accepted: " +
                      br.error).c_str());
        bool saw = false;
        for (uint64_t word : br.code) {
            const aurora::aisa::Instr in = aurora::aisa::Instr::decode(word);
            if (in.cls == aurora::aisa::CLS_MEM &&
                in.op_base() == aurora::aisa::mem::ATOMS &&
                in.typ == aurora::aisa::TYP_U64 && in.sat &&
                (in.imm18 & 7) == aurora::aisa::atom::MIN)
                saw = true;
        }
        CHECK(saw, "64-bit shared atomic MIN.S64 lowers to ATOMS.MIN.S64");
    }
    rejects64(b64 +
                  "  %o = call i64 @aurora.atomic_i64(ptr %p, i64 1, i64 0, "
                  "i32 8, i32 6, i32 1, i32 0)\n  ret void\n}\n",
              "selector", "unknown 64-bit atomic selector rejected");
    rejects64(b64 +
                  "  %o = call i64 @aurora.atomic_i64(ptr %p, i64 1, i64 0, "
                  "i32 0, i32 6, i32 1, i32 0, i32 1)\n  ret void\n}\n",
              "signed modifier", "signed flag on 64-bit ADD rejected");
    rejects64(b64 +
                  "  %q = getelementptr i8, ptr %p, i64 4\n"
                  "  %o = call i64 @aurora.atomic_i64(ptr %q, i64 1, i64 0, "
                  "i32 0, i32 6, i32 1, i32 0)\n  ret void\n}\n",
              "8-byte aligned", "misaligned 64-bit atomic rejected");

    // Compiled 64-bit global atomics: ADD/EXCH/CAS lowering and execution.
    const std::vector<uint8_t> blob64 = read_file(shader("atomic64.spv"));
    CHECK(!blob64.empty(), "atomic64.spv present");
    if (!blob64.empty()) {
        aurora::LlvmCompileResult lr64 =
            aurora::compile_spirv_llvm(blob64.data(), blob64.size(), {});
        CHECK(lr64.result.ok, ("atomic64 compile: " + lr64.result.error).c_str());
        if (lr64.result.ok) {
            CHECK(lr64.result.uses_int64_buffer_atomics &&
                      !lr64.result.uses_int64_shared_atomics,
                  "atomic64 reports buffer atomics only");
            CHECK(lr64.result.bindings.size() == 2,
                  "atomic64 binding count");
            uint32_t a64 = 0;
            for (uint64_t w : lr64.result.code) {
                const aurora::aisa::Instr in =
                    aurora::aisa::Instr::decode(w);
                if (in.cls == aurora::aisa::CLS_MEM &&
                    in.op_base() == aurora::aisa::mem::ATOM &&
                    in.typ == aurora::aisa::TYP_U64)
                    ++a64;
            }
            CHECK(a64 == 3, "atomic64 emits 3 ATOM.U64 words");
            aurora::Memory am;
            std::string aerr;
            const uint64_t bbuf = am.allocate(4096, 64, &aerr);
            const uint64_t obuf = am.allocate(4096, 64, &aerr);
            CHECK(bbuf && obuf, "atomic64 allocations");
            if (bbuf && obuf) {
                std::vector<uint8_t> bi(4096, 0), bo(4096, 0);
                const uint64_t sentinel = 0xFEDCBA9876543210ull;
                std::memcpy(bi.data() + 8, &sentinel, 8);
                const uint64_t five = 5;
                std::memcpy(bi.data() + 16, &five, 8);
                CHECK(am.write(bbuf, bi.data(), bi.size(), &aerr) &&
                          am.write(obuf, bo.data(), bo.size(), &aerr),
                      "atomic64 init write");
                aurora::Kernel ak = make_kernel(
                    lr64.result, 1, {{{0, 0}, bbuf}, {{0, 1}, obuf}}, {});
                auto ab = aurora::make_ref_backend();
                const aurora::DispatchResult ar = ab->dispatch(ak, am);
                CHECK(ar.ok, ("atomic64 RefBackend: " +
                              ar.fault.message).c_str());
                if (ar.ok) {
                    std::vector<uint8_t> br(4096, 0), orr(4096, 0);
                    CHECK(am.read(bbuf, br.data(), br.size(), &aerr) &&
                              am.read(obuf, orr.data(), orr.size(), &aerr),
                          "atomic64 readback");
                    auto r64 = [](const std::vector<uint8_t>& v,
                                  size_t off) -> uint64_t {
                        uint64_t x = 0;
                        std::memcpy(&x, v.data() + off, 8);
                        return x;
                    };
                    CHECK(r64(br, 0) == 528ull, "atomic64 ADD final");
                    CHECK(r64(br, 8) == 0x11Full,
                          "atomic64 EXCH final");
                    CHECK(r64(br, 16) == 0x1000ull,
                          "atomic64 CAS final");
                    uint32_t bad = 0;
                    for (uint32_t i = 0; i < 32; ++i) {
                        const uint64_t want_add =
                            static_cast<uint64_t>(i) * (i + 1u) / 2u;
                        const uint64_t want_exch =
                            i == 0 ? sentinel : (0x100ull + i - 1u);
                        const uint64_t want_cas =
                            i == 0 ? 5ull : 0x1000ull;
                        if (r64(orr, 8 * i) != want_add) ++bad;
                        if (r64(orr, 8 * (32 + i)) != want_exch) ++bad;
                        if (r64(orr, 8 * (64 + i)) != want_cas) ++bad;
                    }
                    CHECK(bad == 0, "atomic64 old values exact");
                }
            }
        }
    }
}

void test_atomic64_breadth() {
    const std::vector<uint8_t> blob = read_file(shader("atomic64_breadth.spv"));
    CHECK(!blob.empty(), "atomic64_breadth.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(lr.result.ok,
          ("atomic64_breadth compile: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.uses_int64_buffer_atomics &&
              lr.result.uses_int64_shared_atomics,
          "atomic64_breadth reports buffer and shared 64-bit atomics");
    CHECK(lr.result.bindings.size() == 4, "atomic64_breadth binding count");
    uint32_t atom_words = 0, atoms_words = 0, signed_words = 0;
    for (uint64_t w : lr.result.code) {
        const aurora::aisa::Instr in = aurora::aisa::Instr::decode(w);
        if (in.cls != aurora::aisa::CLS_MEM ||
            in.typ != aurora::aisa::TYP_U64)
            continue;
        if (in.op_base() == aurora::aisa::mem::ATOM) ++atom_words;
        if (in.op_base() == aurora::aisa::mem::ATOMS) ++atoms_words;
        if (in.sat) ++signed_words;
    }
    CHECK(atom_words == 10, "atomic64_breadth emits 10 global ATOM.U64");
    CHECK(atoms_words == 11, "atomic64_breadth emits 11 shared ATOMS.U64");
    CHECK(signed_words == 4, "atomic64_breadth emits 4 signed .S64 MIN/MAX");

    aurora::Memory mem;
    std::string err;
    const uint64_t bb = mem.allocate(4096, 64, &err);
    const uint64_t sb = mem.allocate(4096, 64, &err);
    const uint64_t ob = mem.allocate(8192, 64, &err);
    const uint64_t oi = mem.allocate(4096, 64, &err);
    CHECK(bb && sb && ob && oi, "atomic64_breadth allocations");
    if (!bb || !sb || !ob || !oi) return;
    std::vector<uint8_t> vb(4096, 0), vs(4096, 0), vo(8192, 0),
        voi(4096, 0);
    auto put_at = [](std::vector<uint8_t>& v, size_t index, uint64_t x) {
        std::memcpy(v.data() + 8 * index, &x, 8);
    };
    auto get_at = [](const std::vector<uint8_t>& v, size_t index) {
        uint64_t x = 0;
        std::memcpy(&x, v.data() + 8 * index, 8);
        return x;
    };
    const uint64_t mask_lo =
        (0xFFFF0000ull << 32) | 0xFFFFFFFFull;
    const uint64_t op_and =
        (0x00FF00FFull << 32) | 0x00FF00FFull;
    const uint64_t op_or_hi = 0x80000000ull << 32;
    const uint64_t op_xor = (0xFFFF0000ull << 32) | 0xFFFF0000ull;
    const uint64_t exch_mid = 0xFEDCBA98ull << 32;
    const uint64_t new_cas = 0x200000000ull;
    const uint64_t xor_base = (0xAAAA5555ull << 32) | 0xAAAA5555ull;
    const uint64_t one_hi = 1ull << 32;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint64_t u = i;
        put_at(vb, 0 * 32 + i, u * 10);
        put_at(vb, 1 * 32 + i, u + 100);
        put_at(vb, 2 * 32 + i, u + 100);
        put_at(vb, 3 * 32 + i, mask_lo ^ u);
        put_at(vb, 4 * 32 + i, one_hi + u);
        put_at(vb, 5 * 32 + i, xor_base ^ u);
        put_at(vb, 6 * 32 + i, (0x12345678ull << 32) | u);
        put_at(vb, 7 * 32 + i, one_hi + u);
        const int64_t s = static_cast<int64_t>(i);
        put_at(vs, 0 * 32 + i, static_cast<uint64_t>(s - 100));
        put_at(vs, 1 * 32 + i, static_cast<uint64_t>(s - 100));
    }
    CHECK(mem.write(bb, vb.data(), vb.size(), &err) &&
              mem.write(sb, vs.data(), vs.size(), &err) &&
              mem.write(ob, vo.data(), vo.size(), &err) &&
              mem.write(oi, voi.data(), voi.size(), &err),
          "atomic64_breadth init writes");
    aurora::Kernel k = make_kernel(
        lr.result, 1,
        {{{0, 0}, bb}, {{0, 1}, sb}, {{0, 2}, ob}, {{0, 3}, oi}}, {});
    for (const auto& slot : lr.result.bindings) {
        const uint64_t range = slot.binding == 2 ? 8192 : 4096;
        put_u64(k.constants, slot.const_bank_offset + 8, range);
    }
    auto rb = aurora::make_ref_backend();
    const aurora::DispatchResult dr = rb->dispatch(k, mem);
    CHECK(dr.ok, ("atomic64_breadth RefBackend: " +
                  dr.fault.message).c_str());
    if (!dr.ok) return;
    CHECK(mem.read(bb, vb.data(), vb.size(), &err) &&
              mem.read(sb, vs.data(), vs.size(), &err) &&
              mem.read(ob, vo.data(), vo.size(), &err) &&
              mem.read(oi, voi.data(), voi.size(), &err),
          "atomic64_breadth readback");
    uint32_t bad = 0;
    auto chk = [&](size_t index, uint64_t want) {
        if (get_at(vo, index) != want) ++bad;
    };
    auto chks = [&](size_t index, int64_t want) {
        if (get_at(voi, index) != static_cast<uint64_t>(want)) ++bad;
    };
    uint64_t old_contention[32] = {};
    for (uint32_t i = 0; i < 32; ++i) {
        const uint64_t u = i;
        const uint64_t add_old = u * 10;
        const uint64_t add_final = add_old + u + 1;
        const uint64_t min_old = u + 100;
        const uint64_t min_final = u + 50;
        const uint64_t max_old = u + 100;
        const uint64_t max_final = u + 150;
        const uint64_t and_old = mask_lo ^ u;
        const uint64_t and_op = (u << 12) ^ op_and;
        const uint64_t and_final = and_old & and_op;
        const uint64_t or_old = one_hi + u;
        const uint64_t or_op = (u << 20) | op_or_hi;
        const uint64_t or_final = or_old | or_op;
        const uint64_t xor_old = xor_base ^ u;
        const uint64_t xor_op = (u << 24) ^ op_xor;
        const uint64_t xor_final = xor_old ^ xor_op;
        const uint64_t exch_old = (0x12345678ull << 32) | u;
        const uint64_t exch_new = exch_mid | (u + 7);
        const uint64_t cas_old = one_hi + u;
        const uint64_t cas_new = new_cas | u;
        const uint64_t cas_final = (i & 1u) ? cas_old : cas_new;
        const uint64_t old[8] = {add_old, min_old, max_old, and_old, or_old,
                                 xor_old, exch_old, cas_old};
        const uint64_t fin[8] = {add_final, min_final, max_final, and_final,
                                 or_final, xor_final, exch_new, cas_final};
        const int64_t smin_old = static_cast<int64_t>(i) - 100;
        const int64_t smin_op = static_cast<int64_t>(i) + 50;
        const int64_t smin_final = std::min(smin_old, smin_op);
        const int64_t smax_old = static_cast<int64_t>(i) - 100;
        const int64_t smax_final = static_cast<int64_t>(i) + 40;
        for (uint32_t g = 0; g < 8; ++g) {
            chk(g * 32 + i, old[g]);
            chk((8 + g) * 32 + i, old[g]);
            chk((16 + g) * 32 + i, fin[g]);
            if (get_at(vb, g * 32 + i) != fin[g]) ++bad;
        }
        chks(i, smin_old);
        chks(32 + i, smax_old);
        chks(64 + i, smin_old);
        chks(96 + i, smax_old);
        chks(128 + i, smin_final);
        chks(160 + i, smax_final);
        if (get_at(vs, i) != static_cast<uint64_t>(smin_final)) ++bad;
        if (get_at(vs, 32 + i) != static_cast<uint64_t>(smax_final)) ++bad;
        old_contention[i] = get_at(vo, 24 * 32 + i);
    }
    std::sort(old_contention, old_contention + 32);
    for (uint32_t i = 0; i < 32; ++i)
        if (old_contention[i] != i) ++bad;
    if (get_at(vo, 24 * 32 + 32) != 32) ++bad;
    CHECK(bad == 0, "atomic64_breadth RefBackend exact values");
    std::printf("  atomic64_breadth: %u ATOM.U64, %u ATOMS.U64, "
                "%u signed .S64 words, RefBackend exact\n",
                atom_words, atoms_words, signed_words);
}

// A hand-built SPIR-V module for OpAtomicISub.  GLSL has no atomic-subtract
// spelling, so this is the only way to exercise the front-end's
// "ADD of the two's-complement negation" lowering.  The module decrements
// v[0] by 1 and copies the pre-update value to v[1].
std::vector<uint8_t> atomic_isub_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 17u, 0u};
    ins(17, {1});                       // OpCapability Shader
    ins(14, {0, 1});                    // OpMemoryModel Logical GLSL450
    ins(15, {5, 12, 0x6e69616du});      // OpEntryPoint GLCompute %main "main"
    ins(16, {12, 17, 1, 1, 1});         // OpExecutionMode LocalSize 1 1 1
    ins(71, {4, 6, 4});                 // OpDecorate %arr ArrayStride 4
    ins(72, {5, 0, 35, 0});             // OpMemberDecorate %block 0 Offset 0
    ins(71, {11, 34, 0});               // OpDecorate %buf DescriptorSet 0
    ins(71, {11, 33, 0});               // OpDecorate %buf Binding 0
    ins(19, {1});                       // OpTypeVoid %void
    ins(33, {2, 1});                    // OpTypeFunction %fn %void
    ins(21, {3, 32, 0});                // OpTypeInt %uint 32 0
    ins(29, {4, 3});                    // OpTypeRuntimeArray %arr %uint
    ins(30, {5, 4});                    // OpTypeStruct %block %arr
    ins(32, {6, 12, 5});                // OpTypePointer %ptr_block ...
    ins(32, {7, 12, 3});                // OpTypePointer %ptr_uint ...
    ins(43, {3, 8, 0});                 // OpConstant %uint 0
    ins(43, {3, 9, 1});                 // OpConstant %uint 1
    ins(59, {6, 11, 12});               // OpVariable %buf StorageBuffer
    ins(54, {1, 12, 0, 2});             // OpFunction %main
    ins(248, {13});                     // OpLabel
    ins(65, {7, 14, 11, 8, 8});         // OpAccessChain %p = &v[0]
    ins(235, {3, 15, 14, 9, 8, 9});     // OpAtomicISub %old, %p, dev, 0, 1
    ins(65, {7, 16, 11, 8, 9});         // OpAccessChain %p1 = &v[1]
    ins(62, {16, 15});                  // OpStore %p1, %old
    ins(253, {});                       // OpReturn
    ins(56, {});                        // OpFunctionEnd
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

// Hand-built SPIR-V module for 32-bit OpSMod: v[2] = OpSMod(v[0], v[1]).
// GLSL % on signed ints emits OpSMod for both 32- and 64-bit widths; the
// 32-bit path lowers via i64 srem + sign correction rather than rejecting.
std::vector<uint8_t> smod32_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 20u, 0u};
    ins(17, {1});                       // OpCapability Shader
    ins(14, {0, 1});                    // OpMemoryModel Logical GLSL450
    ins(15, {5, 12, 0x6e69616du});      // OpEntryPoint GLCompute %main "main"
    ins(16, {12, 17, 1, 1, 1});         // OpExecutionMode LocalSize 1 1 1
    ins(71, {4, 6, 4});                 // OpDecorate %arr ArrayStride 4
    ins(72, {5, 0, 35, 0});             // OpMemberDecorate %block 0 Offset 0
    ins(71, {11, 34, 0});               // OpDecorate %buf DescriptorSet 0
    ins(71, {11, 33, 0});               // OpDecorate %buf Binding 0
    ins(19, {1});                       // OpTypeVoid %void
    ins(33, {2, 1});                    // OpTypeFunction %fn %void
    ins(21, {3, 32, 1});                // OpTypeInt %int 32 1 (signed)
    ins(29, {4, 3});                    // OpTypeRuntimeArray %arr %int
    ins(30, {5, 4});                    // OpTypeStruct %block %arr
    ins(32, {6, 12, 5});                // OpTypePointer %ptr_block ...
    ins(32, {7, 12, 3});                // OpTypePointer %ptr_int ...
    ins(43, {3, 8, 0});                 // OpConstant %int 0
    ins(43, {3, 9, 1});                 // OpConstant %int 1
    ins(43, {3, 10, 2});                // OpConstant %int 2
    ins(59, {6, 11, 12});               // OpVariable %buf StorageBuffer
    ins(54, {1, 12, 0, 2});             // OpFunction %main
    ins(248, {13});                     // OpLabel
    ins(65, {7, 14, 11, 8, 8});         // %p0 = &v[0]
    ins(61, {3, 15, 14});               // %a = load %p0
    ins(65, {7, 16, 11, 8, 9});         // %p1 = &v[1]
    ins(61, {3, 17, 16});               // %b = load %p1
    ins(65, {7, 18, 11, 8, 10});        // %p2 = &v[2]
    ins(139, {3, 19, 15, 17});          // OpSMod %r = %a, %b
    ins(62, {18, 19});                  // store %p2, %r
    ins(253, {});                       // OpReturn
    ins(56, {});                        // OpFunctionEnd
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

void test_smod32() {
    const std::vector<uint8_t> blob = smod32_spirv();
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("smod32.before.ll", lr.spirv_ir);
    maybe_dump("smod32.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("OpSMod i32: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.spirv_ir.find("srem i64") != std::string::npos,
          "OpSMod i32 lowers through bounded 64-bit srem");
    CHECK(lr.spirv_ir.find("icmp slt i64") != std::string::npos,
          "OpSMod i32 emits sign-difference correction");
    bool saw_rem64 = false;
    for (uint64_t word : lr.result.code) {
        const aurora::aisa::Instr in = aurora::aisa::Instr::decode(word);
        if (in.cls == aurora::aisa::CLS_SYS &&
            in.op_base() == aurora::aisa::sys::WIDE64 &&
            static_cast<uint8_t>(in.rc & 0x0F) ==
                aurora::aisa::sys::WIDE_REM)
            saw_rem64 = true;
    }
    CHECK(saw_rem64, "OpSMod i32 emits REM64");

    aurora::Memory mem;
    std::string err;
    const uint64_t buf = mem.allocate(64, 16, &err);
    CHECK(buf != 0, "OpSMod i32 buffer allocation");
    if (!buf) return;
    aurora::Kernel k;
    k.code = lr.result.code;
    k.entry_pc = lr.result.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = 0;
    k.num_gprs = lr.result.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = 1;
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    put_u64(k.constants, lr.result.bindings[0].const_bank_offset, buf);
    put_u64(k.constants, lr.result.bindings[0].const_bank_offset + 8, 64);
    auto backend = aurora::make_ref_backend();
    struct Case {
        int32_t a;
        int32_t b;
        int32_t want;
    };
    const Case cases[] = {
        {7, 3, 1},         {-7, 3, 2},         {7, -3, -2},
        {-7, -3, -1},      {-6, 3, 0},         {6, -3, 0},
        {0, -3, 0},        {7, 7, 0},          {-7, -7, 0},
        {1, 3, 1},         {-1, 3, 2},         {1, -3, -2},
        {-1, -3, -1},      {INT32_MIN, 3, 1},  {INT32_MIN, -3, -2},
        {INT32_MAX, -3, -2},
    };
    int bad = 0;
    for (const Case& c : cases) {
        int32_t init[3] = {c.a, c.b, 0};
        CHECK(mem.write(buf, init, sizeof init, &err),
              "OpSMod i32 buffer init");
        const aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, r.fault.message.c_str());
        int32_t got[3] = {0, 0, 0};
        CHECK(mem.read(buf, got, sizeof got, &err),
              "OpSMod i32 result read");
        if (!r.ok || got[2] != c.want) {
            ++bad;
            std::fprintf(stderr, "  OpSMod i32: %d %% %d -> %d want %d\n",
                         c.a, c.b, got[2], c.want);
        }
    }
    CHECK(bad == 0, ("OpSMod i32 mismatches: " + std::to_string(bad)).c_str());
    if (bad == 0)
        std::printf("  OpSMod i32: sign-of-divisor remainder exact on %zu "
                    "cases\n",
                    sizeof(cases) / sizeof(cases[0]));
}

void test_i1_phi() {
    // Boolean phis live as normalized 0/1 GPR bits and convert to predicate
    // registers at branch/select consumers.  The render-pass CTS fragment
    // shaders merge i1 select results through OpPhi and then feed the phi
    // into select/br.  Exercise both a constant i1 edge and a comparison
    // edge.
    const std::string ir =
        "define void @main() {\n"
        "entry:\n"
        "  %p = call ptr @aurora.buffer(i32 256)\n"
        "  %v = load i32, ptr %p, align 4\n"
        "  %c = icmp eq i32 %v, 0\n"
        "  br i1 %c, label %then, label %else\n"
        "then:\n"
        "  br label %join\n"
        "else:\n"
        "  br label %join\n"
        "join:\n"
        "  %q = phi i1 [ true, %then ], [ %c, %else ]\n"
        "  %r = select i1 %q, i32 7, i32 9\n"
        "  store i32 %r, ptr %p, align 4\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult br =
        aurora::llvm_backend::llvm_ir_to_aisa(ir, {}, {}, 0);
    CHECK(br.ok, ("i1 phi IR: " + br.error).c_str());
    if (!br.ok) return;
    aurora::Memory mem;
    std::string err;
    const uint64_t buf = mem.allocate(64, 16, &err);
    CHECK(buf != 0, "i1 phi buffer allocation");
    if (!buf) return;
    for (uint32_t input : {0u, 1u}) {
        const uint32_t init = input;
        CHECK(mem.write(buf, &init, sizeof init, &err), "i1 phi init");
        aurora::Kernel k;
        k.code = br.code;
        k.entry_pc = 0;
        k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
        k.smem_bytes = 0;
        k.num_gprs = 32;
        k.launch.grid[0] = 1;
        k.launch.grid[1] = 1;
        k.launch.grid[2] = 1;
        k.launch.block[0] = 1;
        k.launch.block[1] = 1;
        k.launch.block[2] = 1;
        put_u64(k.constants, 256, buf);
        put_u64(k.constants, 256 + 8, 64);
        auto backend = aurora::make_ref_backend();
        const aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, r.fault.message.c_str());
        uint32_t got = 0;
        CHECK(mem.read(buf, &got, sizeof got, &err), "i1 phi read");
        const uint32_t want = input == 0 ? 7u : 9u;
        CHECK(got == want, ("i1 phi select result for input " +
                            std::to_string(input)).c_str());
    }
}

void test_atomic_isub() {
    const std::vector<uint8_t> blob = atomic_isub_spirv();
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(lr.result.ok, lr.result.error.c_str());
    if (!lr.result.ok) return;
    CHECK(lr.spirv_ir.find("@aurora.atomic_i32") != std::string::npos,
          "OpAtomicISub lowered to the atomic intrinsic");
    aurora::Memory mem;
    std::string err;
    const uint64_t buf = mem.allocate(64, 16, &err);
    CHECK(buf != 0, "atomic ISub buffer allocation");
    uint32_t init[2] = {10, 0};
    CHECK(mem.write(buf, init, sizeof init, &err),
          "atomic ISub buffer init");
    aurora::Kernel k;
    k.code = lr.result.code;
    k.entry_pc = lr.result.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = 0;
    k.num_gprs = lr.result.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = 1;
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    put_u64(k.constants, lr.result.bindings[0].const_bank_offset, buf);
    put_u64(k.constants, lr.result.bindings[0].const_bank_offset + 8, 64);
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, r.fault.message.c_str());
    if (r.ok) {
        uint32_t got[2] = {0, 0};
        CHECK(mem.read(buf, got, sizeof got, &err),
              "atomic ISub result read");
        CHECK(got[0] == 9u, "OpAtomicISub subtracts the operand");
        CHECK(got[1] == 10u, "OpAtomicISub returns the pre-update value");
    }
}

// Minimal SPIR-V modules for the low-level integer atomic opcodes and the
// BDA pointer-operation matrix (OpPtrAccessChain/Equal/NotEqual/Diff).
std::vector<uint8_t> atomic_extra_spirv(uint16_t opcode, uint32_t scope,
                                        uint32_t semantics) {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 16u, 0u};
    ins(17, {1});
    ins(14, {0, 1});
    ins(15, {5, 13, 0x6e69616du});
    ins(16, {13, 17, 1, 1, 1});
    ins(71, {4, 6, 4});
    ins(72, {5, 0, 35, 0});
    ins(71, {12, 34, 0});
    ins(71, {12, 33, 0});
    ins(19, {1});
    ins(33, {2, 1});
    ins(21, {3, 32, 0});
    ins(29, {4, 3});
    ins(30, {5, 4});
    ins(32, {6, 12, 5});
    ins(32, {7, 12, 3});
    ins(43, {3, 8, 0});
    ins(43, {3, 9, 1});
    ins(43, {3, 10, scope});
    ins(43, {3, 11, semantics});
    ins(59, {6, 12, 12});
    ins(54, {1, 13, 0, 2});
    ins(248, {14});
    ins(65, {7, 15, 12, 8, 8});  // &v[0]
    ins(65, {7, 16, 12, 8, 9});  // &v[1]
    if (opcode == 227) {         // OpAtomicLoad
        ins(227, {3, 17, 15, 10, 11});
        ins(62, {16, 17});
    } else if (opcode == 228) {  // OpAtomicStore
        ins(228, {15, 10, 11, 9});
    } else if (opcode == 232 || opcode == 233) {  // Inc / Dec
        ins(opcode, {3, 17, 15, 10, 11});
        ins(62, {16, 17});
    } else if (opcode == 231) {  // OpAtomicCompareExchangeWeak
        ins(231, {3, 17, 15, 10, 11, 11, 9, 8});
        ins(62, {16, 17});
    }
    ins(253, {});
    ins(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

bool run_atomic_extra_case(uint16_t opcode, uint32_t scope, uint32_t sem,
                           uint32_t init_v0, uint32_t expect_v0,
                           uint32_t expect_v1, const char* label) {
    const std::vector<uint8_t> blob = atomic_extra_spirv(opcode, scope, sem);
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(lr.result.ok, (std::string(label) + ": " + lr.result.error).c_str());
    if (!lr.result.ok) return false;
    aurora::Memory mem;
    std::string err;
    const uint64_t buf = mem.allocate(64, 16, &err);
    uint32_t init[2] = {init_v0, 0};
    CHECK(mem.write(buf, init, sizeof init, &err), label);
    aurora::Kernel k = make_kernel(lr.result, 1, {{{0, 0}, buf}}, {});
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, (std::string(label) + ": " + r.fault.message).c_str());
    if (!r.ok) return false;
    uint32_t got[2] = {0, 0};
    CHECK(mem.read(buf, got, sizeof got, &err), label);
    CHECK(got[0] == expect_v0, label);
    CHECK(got[1] == expect_v1, label);
    return true;
}

std::vector<uint8_t> barrier_spirv(uint16_t opcode, uint32_t a, uint32_t b,
                                   uint32_t c) {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 16u, 0u};
    ins(17, {1});
    ins(14, {0, 1});
    ins(15, {5, 12, 0x6e69616du});
    ins(16, {12, 17, 1, 1, 1});
    ins(19, {1});
    ins(33, {2, 1});
    ins(21, {3, 32, 0});
    ins(43, {3, 4, a});
    ins(43, {3, 5, b});
    ins(43, {3, 6, c});
    ins(54, {1, 12, 0, 2});
    ins(248, {13});
    if (opcode == 225)
        ins(225, {4, 6});
    else
        ins(224, {4, 5, 6});
    ins(253, {});
    ins(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

void test_atomic_load_store_extra() {
    {
        const std::vector<uint8_t> mbar = barrier_spirv(225, 5, 0, 8);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(mbar.data(), mbar.size(), {});
        CHECK(!lr.result.ok, "QueueFamily memory-barrier scope rejected");
        CHECK(lr.result.error.find("scope") != std::string::npos,
              "memory-barrier scope diagnostic");
    }
    {
        const std::vector<uint8_t> mbar = barrier_spirv(225, 1, 0, 0x2000);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(mbar.data(), mbar.size(), {});
        CHECK(!lr.result.ok, "MakeAvailable barrier semantics rejected");
        CHECK(lr.result.error.find("MakeAvailable") != std::string::npos,
              "memory-barrier semantics diagnostic");
    }
    {
        const std::vector<uint8_t> cbar = barrier_spirv(224, 1, 2, 8);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(cbar.data(), cbar.size(), {});
        CHECK(!lr.result.ok, "non-Workgroup control-barrier scope rejected");
        CHECK(lr.result.error.find("execution scope") != std::string::npos,
              "control-barrier execution scope diagnostic");
    }
    {
        const std::vector<uint8_t> cbar = barrier_spirv(224, 2, 2, 8);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(cbar.data(), cbar.size(), {});
        CHECK(lr.result.ok, lr.result.error.c_str());
        if (lr.result.ok)
            CHECK(lr.result.listing.find("MEMBAR") != std::string::npos &&
                      lr.result.listing.find("BAR.SYNC") != std::string::npos,
                  "legal control barrier emits MEMBAR+BAR.SYNC");
    }
    {
        const std::vector<uint8_t> mbar = barrier_spirv(225, 0, 0, 8);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(mbar.data(), mbar.size(), {});
        CHECK(lr.result.ok, lr.result.error.c_str());
        if (lr.result.ok)
            CHECK(lr.result.listing.find("MEMBAR") != std::string::npos,
                  "CrossDevice memory barrier emits SYS MEMBAR");
    }
    run_atomic_extra_case(227, 1, 0, 42, 42, 42, "OpAtomicLoad relaxed");
    run_atomic_extra_case(227, 1, 2, 42, 42, 42, "OpAtomicLoad acquire");
    run_atomic_extra_case(228, 1, 0, 0, 1, 0, "OpAtomicStore relaxed");
    run_atomic_extra_case(228, 1, 4, 0, 1, 0, "OpAtomicStore release");
    run_atomic_extra_case(232, 1, 0, 10, 11, 10, "OpAtomicIIncrement");
    run_atomic_extra_case(233, 1, 0, 10, 9, 10, "OpAtomicIDecrement");
    run_atomic_extra_case(231, 1, 0, 0, 1, 0,
                          "OpAtomicCompareExchangeWeak success");
    {
        const std::vector<uint8_t> bad_scope =
            atomic_extra_spirv(227, 5, 0);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(bad_scope.data(), bad_scope.size(), {});
        CHECK(!lr.result.ok, "QueueFamily atomic scope rejected");
        CHECK(lr.result.error.find("scope") != std::string::npos,
              "QueueFamily atomic scope diagnostic");
    }
    {
        const std::vector<uint8_t> bad_sem = atomic_extra_spirv(227, 1, 4);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(bad_sem.data(), bad_sem.size(), {});
        CHECK(!lr.result.ok, "release semantics on atomic load rejected");
        CHECK(lr.result.error.find("Release") != std::string::npos,
              "atomic load release diagnostic");
    }
    {
        const std::vector<uint8_t> bad_vol = atomic_extra_spirv(232, 1, 1);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(bad_vol.data(), bad_vol.size(), {});
        CHECK(!lr.result.ok, "Volatile atomic semantics rejected");
        CHECK(lr.result.error.find("semantics") != std::string::npos,
              "volatile atomic semantics diagnostic");
    }
    // Memory barriers: GLSL emits OpMemoryBarrier/OpControlBarrier with
    // Workgroup memory/execution scopes and AcquireRelease semantics.
    {
        const std::vector<uint8_t> blob = read_file(shader("memory_barrier.spv"));
        CHECK(!blob.empty(), "memory_barrier.spv present");
        if (!blob.empty()) {
            aurora::LlvmCompileResult lr =
                aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
            CHECK(lr.result.ok, lr.result.error.c_str());
            if (lr.result.ok) {
                CHECK(lr.result.listing.find("MEMBAR") != std::string::npos &&
                          lr.result.listing.find("BAR.SYNC") !=
                              std::string::npos,
                      "memory barriers emit MEMBAR and BAR.SYNC");
            }
        }
    }
}

std::vector<uint8_t> bda_ptr_ops_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 64u, 0u};
    ins(17, {1});
    ins(17, {11});       // Int64
    ins(17, {5347});     // PhysicalStorageBufferAddresses
    ins(14, {5348, 1});  // PhysicalStorageBuffer64, GLSL450
    ins(15, {5, 16, 0x6e69616du});
    ins(16, {16, 17, 1, 1, 1});
    ins(72, {7, 0, 35, 0});
    ins(72, {7, 1, 35, 8});
    ins(72, {8, 0, 35, 0});
    ins(72, {8, 1, 35, 4});
    ins(72, {8, 2, 35, 8});
    ins(72, {8, 3, 35, 12});
    ins(71, {14, 34, 0});
    ins(71, {14, 33, 0});
    ins(71, {15, 34, 0});
    ins(71, {15, 33, 1});
    ins(19, {1});
    ins(20, {2});
    ins(33, {3, 1});
    ins(21, {4, 32, 0});
    ins(21, {5, 64, 0});
    ins(21, {6, 64, 1});
    ins(30, {7, 5, 4});
    ins(30, {8, 4, 4, 4, 4});
    ins(32, {9, 12, 7});
    ins(32, {10, 12, 8});
    ins(32, {11, 5349, 4});
    ins(32, {22, 12, 5});
    ins(32, {23, 12, 4});
    ins(43, {4, 12, 0});
    ins(43, {4, 13, 1});
    ins(43, {4, 20, 2});
    ins(43, {4, 21, 3});
    ins(59, {9, 14, 12});
    ins(59, {10, 15, 12});
    ins(54, {1, 16, 0, 3});
    ins(248, {17});
    ins(65, {22, 30, 14, 12});  // &root.addr
    ins(61, {5, 31, 30});           // load u64 addr
    ins(120, {11, 32, 31});         // OpConvertUToPtr p
    ins(65, {23, 33, 14, 13});  // &root.idx
    ins(61, {4, 34, 33});           // load idx
    ins(67, {11, 35, 32, 34});      // OpPtrAccessChain p2 = p + idx
    ins(61, {4, 37, 35});           // val = *p2
    ins(65, {23, 38, 15, 12});  // &out.val
    ins(62, {38, 37});
    ins(401, {2, 39, 35, 32});      // OpPtrEqual p2,p
    ins(169, {4, 40, 39, 13, 12});  // OpSelect eq ? 1 : 0
    ins(65, {23, 45, 15, 13});  // &out.eq
    ins(62, {45, 40});
    ins(402, {2, 41, 35, 32});      // OpPtrNotEqual
    ins(169, {4, 44, 41, 13, 12});
    ins(65, {23, 46, 15, 20});  // &out.neq
    ins(62, {46, 44});
    ins(403, {6, 42, 35, 32});      // OpPtrDiff p2,p (signed long)
    ins(114, {4, 43, 42});          // OpSConvert long -> uint
    ins(65, {23, 47, 15, 21});  // &out.diff
    ins(62, {47, 43});
    ins(253, {});
    ins(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

void test_bda_ptr_ops() {
    const std::vector<uint8_t> blob = bda_ptr_ops_spirv();
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(lr.result.ok, ("bda ptr ops: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.spirv_ir.find("getelementptr") != std::string::npos &&
              lr.spirv_ir.find("inttoptr") != std::string::npos,
          "OpPtrAccessChain lowers through the 64-bit BDA pointer path");
    aurora::Memory mem;
    std::string err;
    const uint64_t root = mem.allocate(64, 16, &err);
    const uint64_t out = mem.allocate(64, 16, &err);
    const uint64_t data = mem.allocate(64, 16, &err);
    CHECK(root && out && data, "BDA pointer-ops allocations");
    if (!root || !out || !data) return;
    uint32_t vals[4] = {100, 200, 300, 400};
    CHECK(mem.write(data, vals, sizeof vals, &err), "BDA data init");
    uint8_t root_bytes[64] = {};
    std::memcpy(root_bytes, &data, 8);
    const uint32_t idx = 2;
    std::memcpy(root_bytes + 8, &idx, 4);
    CHECK(mem.write(root, root_bytes, sizeof root_bytes, &err),
          "BDA root init");
    aurora::Kernel k =
        make_kernel(lr.result, 1, {{{0, 0}, root}, {{0, 1}, out}}, {});
    put_u64(k.constants, aurora::abi::BDA_VALID_BASE, data);
    put_u64(k.constants, aurora::abi::BDA_VALID_LIMIT, data + 64);
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, ("BDA pointer-ops dispatch: " + r.fault.message).c_str());
    if (r.ok) {
        uint32_t got[4] = {};
        CHECK(mem.read(out, got, sizeof got, &err), "BDA out read");
        CHECK(got[0] == 300, "OpPtrAccessChain dynamic element offset");
        CHECK(got[1] == 0, "OpPtrEqual false for distinct pointers");
        CHECK(got[2] == 1, "OpPtrNotEqual true for distinct pointers");
        CHECK(got[3] == 2, "OpPtrDiff returns element distance");
    }
    // Out-of-window dynamic element traps through the BDA range guard.
    {
        aurora::Memory bad_mem;
        const uint64_t broot = bad_mem.allocate(64, 16, &err);
        const uint64_t bout = bad_mem.allocate(64, 16, &err);
        const uint64_t bdata = bad_mem.allocate(64, 16, &err);
        uint8_t rb[64] = {};
        std::memcpy(rb, &bdata, 8);
        const uint32_t big = 0x10000u;
        std::memcpy(rb + 8, &big, 4);
        CHECK(bad_mem.write(broot, rb, sizeof rb, &err), "BDA bad root");
        aurora::Kernel bk = make_kernel(lr.result, 1,
                                        {{{0, 0}, broot}, {{0, 1}, bout}},
                                        {});
        put_u64(bk.constants, aurora::abi::BDA_VALID_BASE, bdata);
        put_u64(bk.constants, aurora::abi::BDA_VALID_LIMIT, bdata + 64);
        const aurora::DispatchResult br = backend->dispatch(bk, bad_mem);
        CHECK(!br.ok, "BDA out-of-window pointer traps");
        if (!br.ok)
            CHECK(br.fault.code == aurora::FaultCode::Trap,
                  "BDA out-of-window fault is TRAP code 6");
    }
}

// Minimal SPIR-V modules with one 64-bit integer binary op.  Used to pin the
// bounded compiler slice: add/sub/bitwise/shift/compare lower, multiply is
// still rejected with an explicit diagnostic.
std::vector<uint8_t> i64_bin_spirv(uint16_t opcode) {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 17u, 0u};
    ins(17, {1});                       // OpCapability Shader
    ins(17, {11});                      // OpCapability Int64
    ins(14, {0, 1});                    // OpMemoryModel Logical GLSL450
    ins(15, {5, 12, 0x6e69616du});      // OpEntryPoint GLCompute %main "main"
    ins(16, {12, 17, 1, 1, 1});         // OpExecutionMode LocalSize 1 1 1
    ins(19, {1});                       // OpTypeVoid
    ins(33, {2, 1});                    // OpTypeFunction
    ins(21, {3, 64, 0});                // OpTypeInt %u64 64 0
    ins(43, {3, 5, 1, 0});              // OpConstant %u64 1
    ins(43, {3, 6, 2, 0});              // OpConstant %u64 2
    ins(54, {1, 12, 0, 2});             // OpFunction %main
    ins(248, {13});                     // OpLabel
    ins(opcode, {3, 14, 5, 6});         // binary op %u64 %14 %5 %6
    ins(253, {});                       // OpReturn
    ins(56, {});                        // OpFunctionEnd
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

void test_i64_alu() {
    // Supported SPIR-V 64-bit arithmetic is accepted by the front-end:
    // add/sub/mul/div/rem (signed, unsigned and signed-mod).
    for (const uint16_t opcode : {128, 132, 134, 135, 137, 138, 139}) {
        const std::vector<uint8_t> blob = i64_bin_spirv(opcode);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok,
              ("i64 SPIR-V op " + std::to_string(opcode) + ": " +
               lr.result.error).c_str());
    }

    // Compiled 64-bit kernel: widen two signed and two unsigned 32-bit inputs,
    // run add/sub/bitwise/shifts/signed+unsigned compares/select, and store
    // low/high 32-bit result words.  This stays inside the narrow-address RTL
    // subset (no 64-bit memory access and no IMAD.WIDE).
    const std::vector<uint8_t> blob = read_file(shader("int64_alu.spv"));
    CHECK(!blob.empty(), "int64_alu.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("int64_alu.before.ll", lr.spirv_ir);
    maybe_dump("int64_alu.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, lr.result.error.c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.bindings.size() == 1, "int64_alu binding count");

    uint32_t ops = 0;
    bool saw_iadd64 = false, saw_sys = false, saw_sel = false;
    bool saw_ext = false, saw_setp = false;
    for (uint64_t word : lr.result.code) {
        const aurora::aisa::Instr in = aurora::aisa::Instr::decode(word);
        if (in.cls == aurora::aisa::CLS_ALU &&
            in.op_base() == aurora::aisa::alu::IADD64)
            saw_iadd64 = true;
        if (in.cls == aurora::aisa::CLS_SYS) {
            saw_sys = true;
            const uint8_t op = in.op_base();
            if (op == aurora::aisa::sys::SEL64) saw_sel = true;
            if (op == aurora::aisa::sys::EXT64) saw_ext = true;
            if (op == aurora::aisa::sys::SETP64) saw_setp = true;
            ++ops;
        }
    }
    CHECK(saw_iadd64, "int64_alu emits IADD64");
    CHECK(saw_sys && ops >= 6, "int64_alu emits class-7 64-bit ALU ops");
    CHECK(saw_sel, "int64_alu emits SEL64");
    CHECK(saw_ext, "int64_alu emits SEXT64/ZEXT64");
    CHECK(saw_setp, "int64_alu emits SETP.*64");

    aurora::Memory mem;
    std::string err;
    const uint64_t buf = mem.allocate(128, 16, &err);
    CHECK(buf != 0, "int64_alu buffer allocation");
    if (!buf) return;
    const uint32_t input[20] = {0xFFFFFFFEu, 5u, 0x80000000u, 7u};
    std::vector<uint8_t> init(128, 0);
    std::memcpy(init.data(), input, sizeof input);
    CHECK(mem.write(buf, init.data(), init.size(), &err), err.c_str());
    aurora::Kernel k;
    k.code = lr.result.code;
    k.entry_pc = lr.result.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = 0;
    k.num_gprs = lr.result.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = 1;
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    put_u64(k.constants, lr.result.bindings[0].const_bank_offset, buf);
    put_u64(k.constants, lr.result.bindings[0].const_bank_offset + 8, 128);
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, r.fault.message.c_str());
    if (!r.ok) return;
    std::vector<uint8_t> out(128, 0);
    CHECK(mem.read(buf, out.data(), out.size(), &err), err.c_str());
    auto u32 = [&](size_t i) {
        uint32_t v = 0;
        std::memcpy(&v, out.data() + 4 * i, 4);
        return v;
    };
    const int64_t a = static_cast<int32_t>(0xFFFFFFFEu);
    const int64_t b = 5;
    const uint64_t ua = 0x80000000u;
    const uint64_t ub = 7u;
    const int64_t add = a + b;
    const int64_t sub = a - b;
    const uint64_t bits_u = (static_cast<uint64_t>(add) &
                             static_cast<uint64_t>(sub)) |
                            (static_cast<uint64_t>(add) ^
                             0x5555555555555555ull);
    const int64_t bits = static_cast<int64_t>(bits_u);
    const int64_t shl = static_cast<int64_t>(static_cast<uint64_t>(bits) << 5);
    const int64_t sar = bits >> 3;
    const uint64_t shr = static_cast<uint64_t>(bits) >> 7;
    const uint64_t uxor = ua ^ ub;
    const int64_t sel_s = (add < sub) ? bits : sub;
    const uint64_t sel_u = (uxor < ub) ? uxor : static_cast<uint64_t>(bits);
    const struct { int64_t v; size_t lo; } signed_cases[] = {
        {add, 4}, {sub, 6}, {bits, 8}, {shl, 10},
        {sar, 12}, {sel_s, 16},
    };
    uint32_t bad = 0;
    for (const auto& c : signed_cases) {
        const uint64_t u = static_cast<uint64_t>(c.v);
        if (u32(c.lo) != static_cast<uint32_t>(u)) ++bad;
        if (u32(c.lo + 1) != static_cast<uint32_t>(u >> 32)) ++bad;
    }
    if (u32(14) != static_cast<uint32_t>(shr)) ++bad;
    if (u32(15) != static_cast<uint32_t>(shr >> 32)) ++bad;
    if (u32(18) != static_cast<uint32_t>(sel_u)) ++bad;
    if (u32(19) != static_cast<uint32_t>(sel_u >> 32)) ++bad;
    const uint64_t usum = ua + ub;
    if (u32(20) != static_cast<uint32_t>(usum)) ++bad;
    if (u32(21) != static_cast<uint32_t>(usum >> 32)) ++bad;
    CHECK(bad == 0, ("int64_alu mismatches: " + std::to_string(bad)).c_str());

    // Direct LLVM IR compare/select: signed and unsigned 64-bit predicates
    // plus equality must use the class-7 SETP.*64 and SEL64 words.
    const std::string cmp_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %p = call ptr @aurora.buffer(i32 256)\n"
        "  %v = or i64 -9223372036854775808, 2\n"
        "  %c = icmp ult i64 %v, 7\n"
        "  %s = select i1 %c, i64 %v, i64 9\n"
        "  %c2 = icmp sge i64 %s, 0\n"
        "  %s2 = select i1 %c2, i64 %s, i64 1\n"
        "  %c3 = icmp ne i64 %s2, 0\n"
        "  %s3 = select i1 %c3, i64 %s2, i64 2\n"
        "  %c4 = icmp eq i64 %s3, 9\n"
        "  %s4 = select i1 %c4, i64 %s3, i64 0\n"
        "  store i64 %s4, ptr %p, align 8\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult cbr =
        aurora::llvm_backend::llvm_ir_to_aisa(cmp_ir, {}, {}, 0);
    CHECK(cbr.ok, ("i64 compare/select IR: " + cbr.error).c_str());
    if (cbr.ok) {
        CHECK(cbr.listing.find("SETP.LT64.U64") != std::string::npos,
              "i64 unsigned ordered compare emitted");
        CHECK(cbr.listing.find("SETP.GE64") != std::string::npos,
              "i64 signed GE compare emitted");
        CHECK(cbr.listing.find("SETP.NE64") != std::string::npos,
              "i64 NE compare emitted");
        CHECK(cbr.listing.find("SETP.EQ64") != std::string::npos,
              "i64 EQ compare emitted");
        CHECK(cbr.listing.find("SEL64") != std::string::npos,
              "i64 select emitted");
        std::vector<uint32_t> out_words;
        CHECK(run_single_buffer(cbr.code, {256}, 1, &out_words),
              "i64 compare/select RefBackend run");
        // v = 0x8000000000000002: ult 7 is false -> 9; sge 0/ne 0/eq 9
        // keep 9.  The stored i64 pair is low=9, high=0.
        const uint64_t got = out_words.size() < 2
                                 ? 0
                                 : (static_cast<uint64_t>(out_words[0]) |
                                    (static_cast<uint64_t>(out_words[1]) << 32));
        CHECK(got == 9ull, "i64 compare/select result");
    }

    // Direct LLVM IR: multiply and 64-bit phis now lower to MUL64 and pair
    // MOV64/phi edges.
    const std::string mul_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %a = add i64 1, 2\n"
        "  %m = mul i64 %a, 3\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult br =
        aurora::llvm_backend::llvm_ir_to_aisa(mul_ir, {}, {}, 0);
    CHECK(br.ok, ("64-bit LLVM IR multiply: " + br.error).c_str());
    if (br.ok) {
        CHECK(br.listing.find("MUL64") != std::string::npos,
              "64-bit LLVM IR multiply emits MUL64");
    }
    const std::string phi_ir =
        "define void @main() {\n"
        "entry:\n"
        "  br label %join\n"
        "join:\n"
        "  %x = phi i64 [ 1, %entry ]\n"
        "  ret void\n"
        "}\n";
    br = aurora::llvm_backend::llvm_ir_to_aisa(phi_ir, {}, {}, 0);
    CHECK(br.ok, ("64-bit LLVM IR phi: " + br.error).c_str());
    if (br.ok) {
        CHECK(br.listing.find("MOV64") != std::string::npos,
              "64-bit phi edge emits MOV64");
    }

    // Direct LLVM IR: 64-bit negate/not plus signed remainder and phi all
    // lower and execute on the RefBackend.
    const std::string wide_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %p = call ptr @aurora.buffer(i32 256)\n"
        "  br label %join\n"
        "join:\n"
        "  %x = phi i64 [ 11, %entry ]\n"
        "  %a = add i64 100, 0\n"
        "  %b = add i64 7, 0\n"
        "  %m = mul i64 %a, %b\n"
        "  %q = sdiv i64 %a, %b\n"
        "  %r = srem i64 %a, %b\n"
        "  %n = sub i64 0, %a\n"
        "  %v = xor i64 %a, -1\n"
        "  %s = add i64 %m, %x\n"
        "  store i64 %s, ptr %p, align 8\n"
        "  %p8 = getelementptr i8, ptr %p, i64 8\n"
        "  store i64 %q, ptr %p8, align 8\n"
        "  %p16 = getelementptr i8, ptr %p, i64 16\n"
        "  store i64 %r, ptr %p16, align 8\n"
        "  %p24 = getelementptr i8, ptr %p, i64 24\n"
        "  store i64 %n, ptr %p24, align 8\n"
        "  %p32 = getelementptr i8, ptr %p, i64 32\n"
        "  store i64 %v, ptr %p32, align 8\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult wr =
        aurora::llvm_backend::llvm_ir_to_aisa(wide_ir, {}, {}, 0);
    CHECK(wr.ok, ("i64 wide IR: " + wr.error).c_str());
    if (wr.ok) {
        CHECK(wr.listing.find("MUL64") != std::string::npos,
              "i64 wide IR emits MUL64");
        CHECK(wr.listing.find("DIV64") != std::string::npos,
              "i64 wide IR emits DIV64");
        CHECK(wr.listing.find("REM64") != std::string::npos,
              "i64 wide IR emits REM64");
        CHECK(wr.listing.find("NEG64") != std::string::npos,
              "i64 wide IR emits NEG64");
        CHECK(wr.listing.find("NOT64") != std::string::npos,
              "i64 wide IR emits NOT64");
        std::vector<uint32_t> words;
        CHECK(run_single_buffer(wr.code, {256}, 1, &words),
              "i64 wide IR RefBackend run");
        auto out64 = [&](size_t lo) -> uint64_t {
            if (lo + 1 >= words.size()) return 0;
            return static_cast<uint64_t>(words[lo]) |
                   (static_cast<uint64_t>(words[lo + 1]) << 32);
        };
        CHECK(out64(0) == 711ull, "i64 wide IR mul+phi result");
        CHECK(out64(2) == 14ull, "i64 wide IR sdiv result");
        CHECK(out64(4) == 2ull, "i64 wide IR srem result");
        CHECK(out64(6) == static_cast<uint64_t>(-100), "i64 wide IR neg result");
        CHECK(out64(8) == ~uint64_t{100}, "i64 wide IR not result");
    }

    // 32-bit division/remainder lower through the bounded 64-bit DIV64/REM64
    // path; 64-bit shared-memory access remains outside the narrow-address
    // subset and is tested below.
    const std::string div32_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %q = udiv i32 4, 2\n"
        "  %r = srem i32 7, 3\n"
        "  ret void\n"
        "}\n";
    br = aurora::llvm_backend::llvm_ir_to_aisa(div32_ir, {}, {}, 0);
    CHECK(br.ok, ("32-bit LLVM IR division: " + br.error).c_str());
    if (br.ok) {
        CHECK(br.listing.find("DIV64") != std::string::npos,
              "32-bit LLVM IR division emits DIV64");
        CHECK(br.listing.find("REM64") != std::string::npos,
              "32-bit LLVM IR remainder emits REM64");
    }
    const std::string sh64_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %p = call ptr @aurora.shared(i32 0)\n"
        "  %g = call ptr @aurora.buffer(i32 256)\n"
        "  store i64 1234605616436508552, ptr %p, align 8\n"
        "  %p8 = getelementptr i8, ptr %p, i64 8\n"
        "  store i64 72623859790382856, ptr %p8, align 8\n"
        "  %x = load i64, ptr %p, align 8\n"
        "  %y = load i64, ptr %p8, align 8\n"
        "  %z = add i64 %x, %y\n"
        "  store i64 %z, ptr %g, align 8\n"
        "  ret void\n"
        "}\n";
    br = aurora::llvm_backend::llvm_ir_to_aisa(sh64_ir, {}, {}, 0);
    CHECK(br.ok, ("64-bit shared IR: " + br.error).c_str());
    if (br.ok) {
        CHECK(br.listing.find("LDS.64") != std::string::npos,
              "64-bit shared load emits LDS.64");
        CHECK(br.listing.find("STS.64") != std::string::npos,
              "64-bit shared store emits STS.64");
        std::vector<uint32_t> sw;
        CHECK(run_single_buffer(br.code, {256}, 1, &sw),
              "64-bit shared RefBackend run");
        auto out64 = [&](size_t lo) -> uint64_t {
            if (lo + 1 >= sw.size()) return 0;
            return static_cast<uint64_t>(sw[lo]) |
                   (static_cast<uint64_t>(sw[lo + 1]) << 32);
        };
        CHECK(out64(0) == 1234605616436508552ull + 72623859790382856ull,
              "64-bit shared round-trip/endian");
    }
    const std::string sh64_bad_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %p = call ptr @aurora.shared(i32 0)\n"
        "  %q = getelementptr i8, ptr %p, i64 4\n"
        "  %x = load i64, ptr %q, align 8\n"
        "  ret void\n"
        "}\n";
    br = aurora::llvm_backend::llvm_ir_to_aisa(sh64_bad_ir, {}, {}, 0);
    CHECK(!br.ok, "misaligned 64-bit shared load rejected loudly");
    CHECK(br.error.find("misaligned 64-bit shared-memory") !=
              std::string::npos,
          "misaligned 64-bit shared load diagnostic");

    // Compiled 64-bit wide kernel: multiply, unsigned/signed divide and
    // remainder (GLSL % emits OpSMod, lowered as SRem + sign correction),
    // negate, not, and a loop with 64-bit phis.
    const std::vector<uint8_t> wblob = read_file(shader("int64_wide.spv"));
    CHECK(!wblob.empty(), "int64_wide.spv present");
    if (!wblob.empty()) {
        aurora::LlvmCompileResult wlr =
            aurora::compile_spirv_llvm(wblob.data(), wblob.size(), {});
        maybe_dump("int64_wide.before.ll", wlr.spirv_ir);
        maybe_dump("int64_wide.after.ll", wlr.optimized_ir);
        CHECK(wlr.result.ok, wlr.result.error.c_str());
        if (wlr.result.ok) {
            CHECK(wlr.result.bindings.size() == 1, "int64_wide binding count");
            bool saw_mul = false, saw_div = false, saw_rem = false;
            bool saw_neg = false, saw_not = false, saw_mov = false;
            for (uint64_t word : wlr.result.code) {
                const aurora::aisa::Instr in = aurora::aisa::Instr::decode(word);
                if (in.cls != aurora::aisa::CLS_SYS) continue;
                const uint8_t op = in.op_base();
                if (op == aurora::aisa::sys::WIDE64) {
                    const uint8_t kind = static_cast<uint8_t>(in.rc & 0x0F);
                    if (kind == aurora::aisa::sys::WIDE_MUL) saw_mul = true;
                    if (kind == aurora::aisa::sys::WIDE_DIV) saw_div = true;
                    if (kind == aurora::aisa::sys::WIDE_REM) saw_rem = true;
                } else if (op == aurora::aisa::sys::EXT64) {
                    const uint8_t sel = static_cast<uint8_t>(in.imm18 & 7);
                    if (sel == aurora::aisa::sys::EXT_NEG) saw_neg = true;
                    if (sel == aurora::aisa::sys::EXT_NOT) saw_not = true;
                } else if (op == aurora::aisa::sys::MOV64) {
                    saw_mov = true;
                }
            }
            CHECK(saw_mul, "int64_wide emits MUL64");
            CHECK(saw_div, "int64_wide emits DIV64");
            CHECK(saw_rem, "int64_wide emits REM64");
            CHECK(saw_neg, "int64_wide emits NEG64");
            CHECK(saw_not, "int64_wide emits NOT64");
            CHECK(saw_mov, "int64_wide loop/phi emits MOV64");

            aurora::Memory wmem;
            std::string werr;
            const uint64_t wbuf = wmem.allocate(256, 16, &werr);
            CHECK(wbuf != 0, "int64_wide buffer allocation");
            if (wbuf) {
                const uint64_t ua = 0xFFFFFFFFFFFFFFF9ull;  // -7
                const uint64_t ub = 3ull;
                uint32_t win[4] = {
                    static_cast<uint32_t>(ua),
                    static_cast<uint32_t>(ua >> 32),
                    static_cast<uint32_t>(ub),
                    static_cast<uint32_t>(ub >> 32)};
                std::vector<uint8_t> winit(256, 0);
                std::memcpy(winit.data(), win, sizeof win);
                CHECK(wmem.write(wbuf, winit.data(), winit.size(), &werr),
                      werr.c_str());
                aurora::Kernel wk;
                wk.code = wlr.result.code;
                wk.entry_pc = wlr.result.entry_pc[0];
                wk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                wk.smem_bytes = 0;
                wk.num_gprs = wlr.result.num_gprs;
                wk.launch.grid[0] = 1;
                wk.launch.grid[1] = 1;
                wk.launch.grid[2] = 1;
                wk.launch.block[0] = 1;
                wk.launch.block[1] = 1;
                wk.launch.block[2] = 1;
                put_u64(wk.constants,
                        wlr.result.bindings[0].const_bank_offset, wbuf);
                put_u64(wk.constants,
                        wlr.result.bindings[0].const_bank_offset + 8, 256);
                auto wbackend = aurora::make_ref_backend();
                const aurora::DispatchResult wd = wbackend->dispatch(wk, wmem);
                CHECK(wd.ok, wd.fault.message.c_str());
                if (wd.ok) {
                    std::vector<uint8_t> wout(256, 0);
                    CHECK(wmem.read(wbuf, wout.data(), wout.size(), &werr),
                          werr.c_str());
                    auto w32 = [&](size_t i) {
                        uint32_t v = 0;
                        std::memcpy(&v, wout.data() + 4 * i, 4);
                        return v;
                    };
                    auto w64 = [&](size_t i) -> uint64_t {
                        return static_cast<uint64_t>(w32(i)) |
                               (static_cast<uint64_t>(w32(i + 1)) << 32);
                    };
                    const int64_t sa = static_cast<int64_t>(ua);
                    const int64_t sb = static_cast<int64_t>(ub);
                    uint64_t acc = 0, x = ua;
                    for (int i = 0; i < 5; ++i) {
                        acc += x * static_cast<uint64_t>(i + 1);
                        x = x ^ (x >> 7);
                    }
                    const struct { uint64_t v; size_t lo; } wexp[] = {
                        {ua * ub, 4},
                        {ua / ub, 6},
                        {ua % ub, 8},
                        {static_cast<uint64_t>(sa / sb), 10},
                        {static_cast<uint64_t>(
                             (sa % sb != 0 && ((sa < 0) != (sb < 0)))
                                 ? (sa % sb + sb)
                                 : (sa % sb)), 12},
                        {static_cast<uint64_t>(-sa), 14},
                        {~ua, 16},
                        {acc, 18},
                    };
                    uint32_t wbad = 0;
                    for (const auto& c : wexp)
                        if (w64(c.lo) != c.v) ++wbad;
                    CHECK(wbad == 0,
                          ("int64_wide mismatches: " +
                           std::to_string(wbad)).c_str());
                }
            }
        }
    }
    std::printf("  i64 ALU: %zu AISA words, %u SYS words, bounded slice ok\n",
                lr.result.code.size(), ops);
}

void test_i64_memory() {
    // Bounded narrow-address 64-bit global memory compiler slice (G2.8):
    // uint64_t/int64_t storage-buffer loads/stores lower to scalar LDG.U64 /
    // STG.U64 (aligned register pairs, little-endian low/high words), with
    // dynamic and constant indices and a per-lane divergent branch.
    const std::vector<uint8_t> blob = read_file(shader("int64_mem.spv"));
    CHECK(!blob.empty(), "int64_mem.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult wide =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("int64_mem.before.ll", wide.spirv_ir);
    maybe_dump("int64_mem.after.ll", wide.optimized_ir);
    CHECK(wide.result.ok, ("int64_mem: " + wide.result.error).c_str());
    aurora::CompileOptions narrow_opts;
    narrow_opts.narrow_addresses = true;
    aurora::LlvmCompileResult narrow =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), narrow_opts);
    CHECK(narrow.result.ok, ("int64_mem narrow: " + narrow.result.error).c_str());
    if (!wide.result.ok || !narrow.result.ok) return;
    CHECK(wide.result.bindings.size() == 3, "int64_mem binding count");

    auto count_words = [](const std::vector<uint64_t>& code, bool* saw_wide,
                          uint32_t* ldg64, uint32_t* stg64) {
        *saw_wide = false;
        *ldg64 = 0;
        *stg64 = 0;
        for (uint64_t w : code) {
            const aurora::aisa::Instr in = aurora::aisa::Instr::decode(w);
            if (in.cls == aurora::aisa::CLS_ALU &&
                in.op_base() == aurora::aisa::alu::IMAD_WIDE && !in.imm_form())
                *saw_wide = true;
            if (in.cls == aurora::aisa::CLS_MEM &&
                in.typ == aurora::aisa::TYP_U64) {
                if (in.op_base() == aurora::aisa::mem::LDG ||
                    in.op_base() == aurora::aisa::mem::LD)
                    ++*ldg64;
                if (in.op_base() == aurora::aisa::mem::STG ||
                    in.op_base() == aurora::aisa::mem::ST)
                    ++*stg64;
            }
        }
    };
    bool wide_imad = false;
    uint32_t wide_ldg = 0, wide_stg = 0;
    count_words(wide.result.code, &wide_imad, &wide_ldg, &wide_stg);
    CHECK(wide_imad, "int64_mem default mode uses IMAD.WIDE address math");
    CHECK(wide_ldg >= 1 && wide_stg >= 1,
          "int64_mem emits 64-bit LDG/STG");
    bool narrow_imad = false;
    uint32_t narrow_ldg = 0, narrow_stg = 0;
    count_words(narrow.result.code, &narrow_imad, &narrow_ldg, &narrow_stg);
    CHECK(!narrow_imad,
          "int64_mem narrow-address mode has no IMAD.WIDE");
    CHECK(narrow_ldg >= 1 && narrow_stg >= 1,
          "int64_mem narrow mode emits 64-bit LDG/STG");
    CHECK(narrow.result.listing.find("BSSY") != std::string::npos,
          "int64_mem divergent branch emits BSSY");
    CHECK(narrow.result.listing.find("BSYNC") != std::string::npos,
          "int64_mem divergent branch emits BSYNC");

    auto run_i64_mem = [&](const aurora::CompileResult& cr, const char* label,
                           uint32_t* bad_out, uint64_t* insns_out) {
        aurora::Memory mem;
        std::string err;
        constexpr uint32_t kWords = 40;
        constexpr size_t kBytes = kWords * 8;
        const uint64_t u = mem.allocate(kBytes, 16, &err);
        const uint64_t sv = mem.allocate(kBytes, 16, &err);
        const uint64_t out = mem.allocate(kBytes, 16, &err);
        CHECK(u && sv && out, "int64_mem allocations");
        if (!u || !sv || !out) return;
        std::vector<uint8_t> hu(kBytes, 0), hs(kBytes, 0), ho(kBytes, 0);
        const uint64_t corners[] = {
            0x0000000000000000ull, 0xFFFFFFFFFFFFFFFFull,
            0x8000000000000000ull, 0x7FFFFFFFFFFFFFFFull,
            0x0123456789ABCDEFull, 0xFEDCBA9876543210ull};
        std::vector<uint64_t> uv(kWords, 0), svv(kWords, 0);
        for (uint32_t i = 0; i < kWords; ++i) {
            uv[i] = (i < 6) ? corners[i]
                            : ((0x9E3779B97F4A7C15ull * (i + 1)) ^
                               (static_cast<uint64_t>(i) << 33));
            svv[i] = (i < 6) ? corners[5 - i]
                             : ((0xBF58476D1CE4E5B9ull * (i + 3)) ^
                                (static_cast<uint64_t>(i) << 29));
            if (i >= 32) {
                uv[i] = 0;
                svv[i] = 0;
            }
            std::memcpy(hu.data() + 8 * i, &uv[i], 8);
            std::memcpy(hs.data() + 8 * i, &svv[i], 8);
        }
        const uint8_t sentinel = 0x5A;
        std::fill(ho.begin(), ho.end(), sentinel);
        CHECK(mem.write(u, hu.data(), hu.size(), &err), err.c_str());
        CHECK(mem.write(sv, hs.data(), hs.size(), &err), err.c_str());
        CHECK(mem.write(out, ho.data(), ho.size(), &err), err.c_str());

        aurora::Kernel k;
        k.name = label;
        k.code = cr.code;
        k.entry_pc = cr.entry_pc[0];
        k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
        k.smem_bytes = cr.smem_bytes;
        k.num_gprs = cr.num_gprs;
        k.launch.grid[0] = 1;
        k.launch.grid[1] = 1;
        k.launch.grid[2] = 1;
        k.launch.block[0] = 32;
        k.launch.block[1] = 1;
        k.launch.block[2] = 1;
        const uint64_t bases[3] = {u, sv, out};
        for (size_t i = 0; i < 3; ++i) {
            put_u64(k.constants, cr.bindings[i].const_bank_offset, bases[i]);
            put_u64(k.constants, cr.bindings[i].const_bank_offset + 8, kBytes);
        }
        auto backend = aurora::make_ref_backend();
        const aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, r.fault.message.c_str());
        if (!r.ok) return;
        *insns_out = r.instructions;
        std::vector<uint8_t> got(kBytes, 0);
        CHECK(mem.read(out, got.data(), got.size(), &err), err.c_str());
        uint32_t bad = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            const uint64_t y = svv[i ^ 3u];
            const uint64_t expect =
                (i & 1u) == 0u ? (uv[i] + y) : (uv[i] - y);
            uint64_t g = 0;
            std::memcpy(&g, got.data() + 8 * i, 8);
            if (g != expect) {
                if (bad < 4)
                    std::fprintf(stderr,
                                 "int64_mem %s elem %u: got 0x%016llx "
                                 "want 0x%016llx\n",
                                 label, i,
                                 static_cast<unsigned long long>(g),
                                 static_cast<unsigned long long>(expect));
                ++bad;
            }
        }
        uint64_t tail = 0;
        std::memcpy(&tail, got.data() + 8 * 32, 8);
        if (tail != svv[0]) ++bad;
        for (uint32_t i = 33; i < kWords; ++i) {
            uint64_t g = 0;
            std::memcpy(&g, got.data() + 8 * i, 8);
            if (g != 0x5A5A5A5A5A5A5A5Aull) ++bad;
        }
        if (bad)
            std::fprintf(stderr, "int64_mem %s: %u mismatches\n", label, bad);
        *bad_out = bad;
    };

    uint32_t wide_bad = 0, narrow_bad = 0;
    uint64_t wide_insns = 0, narrow_insns = 0;
    run_i64_mem(wide.result, "wide", &wide_bad, &wide_insns);
    run_i64_mem(narrow.result, "narrow", &narrow_bad, &narrow_insns);
    CHECK(wide_bad == 0, "int64_mem default RefBackend matches");
    CHECK(narrow_bad == 0, "int64_mem narrow RefBackend matches");

    // Direct LLVM IR: a 64-bit constant store must materialise both words,
    // a 64-bit load into a pair feeds an i64 add, and a second store writes
    // the result little-endian.  This exercises the reg_pair_of store path.
    const std::string mem_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %p = call ptr @aurora.buffer(i32 256)\n"
        "  store i64 -9223372036854775808, ptr %p, align 8\n"
        "  %p8 = getelementptr i8, ptr %p, i64 8\n"
        "  %v = load i64, ptr %p8, align 8\n"
        "  %s = add i64 %v, 1234605616436508552\n"
        "  store i64 %s, ptr %p8, align 8\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult mr =
        aurora::llvm_backend::llvm_ir_to_aisa(mem_ir, {}, {}, 0);
    CHECK(mr.ok, ("i64 memory IR: " + mr.error).c_str());
    if (mr.ok) {
        CHECK(mr.listing.find("LDG") != std::string::npos,
              "i64 memory IR emits a 64-bit load");
        CHECK(mr.listing.find("STG") != std::string::npos,
              "i64 memory IR emits a 64-bit store");
        std::vector<uint32_t> words;
        CHECK(run_single_buffer(mr.code, {256}, 1, &words),
              "i64 memory IR RefBackend run");
        auto out64 = [&](size_t lo) -> uint64_t {
            if (lo + 1 >= words.size()) return 0;
            return static_cast<uint64_t>(words[lo]) |
                   (static_cast<uint64_t>(words[lo + 1]) << 32);
        };
        CHECK(out64(0) == 0x8000000000000000ull,
              "i64 constant store writes both little-endian words");
        CHECK(out64(2) == 0x1122334455667788ull,
              "i64 load/store round-trip and add");
    }

    // Compiled shared int64_t/uint64_t load/store kernel (dynamic index,
    // divergence, barrier) runs on RefBackend and emits dedicated LDS/STS.64.
    const std::vector<uint8_t> shblob = read_file(shader("int64_shared.spv"));
    CHECK(!shblob.empty(), "int64_shared.spv present");
    if (!shblob.empty()) {
        aurora::LlvmCompileResult slr =
            aurora::compile_spirv_llvm(shblob.data(), shblob.size(), {});
        CHECK(slr.result.ok, ("int64_shared compile: " +
                              slr.result.error).c_str());
        if (slr.result.ok) {
            bool saw_lds64 = false, saw_sts64 = false;
            for (uint64_t w : slr.result.code) {
                const aurora::aisa::Instr in =
                    aurora::aisa::Instr::decode(w);
                if (in.cls != aurora::aisa::CLS_MEM) continue;
                if (in.op_base() == aurora::aisa::mem::LDS64)
                    saw_lds64 = true;
                if (in.op_base() == aurora::aisa::mem::STS64)
                    saw_sts64 = true;
            }
            CHECK(saw_lds64, "int64_shared emits LDS.64");
            CHECK(saw_sts64, "int64_shared emits STS.64");
            aurora::Memory sm;
            std::string serr;
            const uint64_t sin = sm.allocate(256, 16, &serr);
            const uint64_t sout = sm.allocate(256, 16, &serr);
            CHECK(sin && sout, "int64_shared allocations");
            if (sin && sout) {
                std::vector<uint8_t> hi(256, 0), ho(256, 0);
                uint64_t in64[32];
                for (uint32_t i = 0; i < 32; ++i) {
                    in64[i] = (0x9E3779B97F4A7C15ull * (i + 1)) ^
                              (static_cast<uint64_t>(i) << 29);
                    std::memcpy(hi.data() + 8 * i, &in64[i], 8);
                }
                CHECK(sm.write(sin, hi.data(), hi.size(), &serr) &&
                          sm.write(sout, ho.data(), ho.size(), &serr),
                      "int64_shared init write");
                aurora::Kernel sk = make_kernel(
                    slr.result, 1, {{{0, 0}, sin}, {{0, 1}, sout}}, {});
                auto sb = aurora::make_ref_backend();
                const aurora::DispatchResult sr = sb->dispatch(sk, sm);
                CHECK(sr.ok, ("int64_shared RefBackend: " +
                              sr.fault.message).c_str());
                if (sr.ok) {
                    CHECK(sm.read(sout, ho.data(), ho.size(), &serr),
                          "int64_shared readback");
                    uint64_t sh[32] = {};
                    uint32_t sbad = 0;
                    for (uint32_t lid = 0; lid < 32; ++lid)
                        sh[lid] = (lid & 1u) == 0u
                                      ? in64[lid]
                                      : (0ull - in64[lid]);
                    for (uint32_t lid = 0; lid < 32; ++lid) {
                        const uint32_t idx = (lid * 7u + 3u) & 31u;
                        uint64_t z = sh[idx] ^ in64[lid];
                        if ((lid & 2u) != 0u) z = ~z;
                        uint64_t got = 0;
                        std::memcpy(&got, ho.data() + 8 * lid, 8);
                        if (got != z) ++sbad;
                    }
                    CHECK(sbad == 0, "int64_shared RefBackend exact");
                    std::printf("  int64_shared/LLVM: %zu AISA words, "
                                "LDS.64/STS.64 RefBackend exact\n",
                                slr.result.code.size());
                }
            }
        }
    }
    const std::string sh64_bad_store_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %p = call ptr @aurora.shared(i32 0)\n"
        "  %q = getelementptr i8, ptr %p, i64 4\n"
        "  store i64 7, ptr %q, align 8\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult sr_bad =
        aurora::llvm_backend::llvm_ir_to_aisa(sh64_bad_store_ir, {}, {}, 0);
    CHECK(!sr_bad.ok, "misaligned 64-bit shared store rejected loudly");
    CHECK(sr_bad.error.find("misaligned 64-bit shared-memory") !=
              std::string::npos,
          "misaligned 64-bit shared store diagnostic");

    std::printf("  int64_mem/LLVM: %zu AISA words (%u LDG.U64 / %u STG.U64), "
                "%llu instr, wide+narrow RefBackend ok\n",
                wide.result.code.size(), wide_ldg, wide_stg,
                static_cast<unsigned long long>(wide_insns));
}

static void test_subgroup_primitive_words() {
    using namespace aurora::aisa;
    Builder b;
    b.emit(make_s2r(1, SR_LANEID));
    b.emit(make_alu_imm(alu::SHL, 5, 1, 2));  // byte offset = lane * 4
    b.emit(make_alu_imm(alu::SETP_LT, 0, 1, 16, TYP_U32));
    b.emit(make_ballot_sync(2, 0));
    b.emit(make_alu_imm(alu::SHR, 3, 1, 4));
    b.emit(make_match_any(4, 3));
    b.emit(make_redux(2, 1, redux::ADD));
    b.emit(make_mov_ur(7, 2));
    b.emit(make_mov_imm(6, 7));
    b.emit(make_shfl(misc::SHFL_XOR, 8, 1, 6));

    b.emit(make_ldc(20, 0x100));
    b.emit(make_ldc(21, 0x104));
    b.emit(make_mov(22, 5));
    b.emit(make_mov_imm(23, 1));
    b.emit(make_imad_wide(20, 22, 23, 20));
    b.emit(make_stg(20, 2, 0, TYP_U32));
    b.emit(make_stg(20, 4, 0x80, TYP_U32));
    b.emit(make_stg(20, 7, 0x100, TYP_U32));
    b.emit(make_stg(20, 8, 0x180, TYP_U32));
    b.emit(make_exit());
    std::string err;
    const bool built = b.finish(&err);
    CHECK(built, ("raw subgroup primitive builder: " + err).c_str());
    if (!built) return;
    std::vector<uint32_t> out;
    CHECK(run_single_buffer(b.words(), {0x100}, 32, &out),
          "raw subgroup primitive RefBackend dispatch");
    int bad = 0;
    for (uint32_t l = 0; l < 32; ++l) {
        if (out[l] != 0xFFFFu) ++bad;
        const uint32_t want_match = l < 16 ? 0x0000FFFFu : 0xFFFF0000u;
        if (out[32 + l] != want_match) ++bad;
        if (out[64 + l] != 496u) ++bad;
        if (out[96 + l] != (l ^ 7u)) ++bad;
    }
    CHECK(bad == 0,
          ("raw subgroup primitive mismatches: " + std::to_string(bad)).c_str());
    std::printf("  subgroup raw AISA on RefBackend: BALLOT.SYNC/MATCH.ANY/"
                "REDUX/MOV.UR/SHFL.XOR all 32 lanes ok\n");
}

static bool run_words_kernel(const aurora::CompileResult& cr,
                             const std::vector<uint32_t>& in_words,
                             size_t out_words, uint32_t grid,
                             std::vector<uint32_t>* out, uint64_t* insns,
                             const char* label) {
    std::vector<uint8_t> in_bytes(out_words * 4, 0);
    for (size_t i = 0; i < in_words.size() && (i + 1) * 4 <= in_bytes.size();
         ++i)
        std::memcpy(in_bytes.data() + i * 4, &in_words[i], 4);
    std::vector<uint8_t> out_bytes;
    if (!run_buffer_kernel(cr, in_bytes, &out_bytes, insns, grid)) {
        std::fprintf(stderr, "subgroup kernel dispatch failed: %s\n", label);
        return false;
    }
    if (out_bytes.size() < out_words * 4) return false;
    out->assign(out_words, 0);
    for (size_t i = 0; i < out_words; ++i)
        std::memcpy(&(*out)[i], out_bytes.data() + i * 4, 4);
    return true;
}

void test_vec128_mem() {
    // G2.10: whole vec4/uvec4 storage-buffer loads/stores lower to aligned
    // four-register LDG.128/STG.128 words with little-endian word order.
    const std::vector<uint8_t> blob = read_file(shader("vec128_mem.spv"));
    CHECK(!blob.empty(), "vec128_mem.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("vec128_mem.before.ll", lr.spirv_ir);
    maybe_dump("vec128_mem.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("vec128_mem: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.bindings.size() == 4, "vec128_mem binding count");
    CHECK(lr.optimized_ir.find("<4 x float>") != std::string::npos,
          "vec128_mem keeps <4 x float> load/store");
    CHECK(lr.optimized_ir.find("<4 x i32>") != std::string::npos,
          "vec128_mem keeps <4 x i32> load/store");

    uint32_t ldg128 = 0, stg128 = 0, bad_windows = 0;
    for (uint64_t word : lr.result.code) {
        const aurora::aisa::Instr in = aurora::aisa::Instr::decode(word);
        if (in.cls != aurora::aisa::CLS_MEM ||
            in.typ != aurora::aisa::TYP_128)
            continue;
        if (in.op_base() == aurora::aisa::mem::LDG) {
            ++ldg128;
            if (in.rd_uni || (in.rd & 1) != 0 || in.rd > 28) ++bad_windows;
        } else if (in.op_base() == aurora::aisa::mem::STG) {
            ++stg128;
            if ((in.rb & 1) != 0 ||
                (in.rb_uni ? in.rb > 12 : in.rb > 28))
                ++bad_windows;
        }
    }
    CHECK(ldg128 == 2, "vec128_mem emits two LDG.128 words");
    CHECK(stg128 == 2, "vec128_mem emits two STG.128 words");
    CHECK(bad_windows == 0, "vec128_mem uses aligned even 4-reg windows");

    constexpr uint32_t kLanes = 64;
    constexpr size_t kBytes = kLanes * 16;
    aurora::Memory mem;
    std::string err;
    const uint64_t fin = mem.allocate(kBytes, 16, &err);
    const uint64_t fout = mem.allocate(kBytes, 16, &err);
    const uint64_t uin = mem.allocate(kBytes, 16, &err);
    const uint64_t uout = mem.allocate(kBytes, 16, &err);
    CHECK(fin && fout && uin && uout, "vec128_mem allocations");
    if (!fin || !fout || !uin || !uout) return;
    std::vector<uint8_t> hfin(kBytes), huin(kBytes), hfout(kBytes, 0xEE),
        huout(kBytes, 0xEE);
    for (uint32_t i = 0; i < kLanes * 4; ++i) {
        const float f = static_cast<float>(i) * 0.25f - 7.0f;
        const uint32_t u = 0x10203040u + i * 17u;
        std::memcpy(hfin.data() + 4 * i, &f, 4);
        std::memcpy(huin.data() + 4 * i, &u, 4);
    }
    CHECK(mem.write(fin, hfin.data(), kBytes, &err), "fin write");
    CHECK(mem.write(uin, huin.data(), kBytes, &err), "uin write");
    CHECK(mem.write(fout, hfout.data(), kBytes, &err), "fout init");
    CHECK(mem.write(uout, huout.data(), kBytes, &err), "uout init");
    aurora::Kernel k;
    k.name = "vec128_mem";
    k.code = lr.result.code;
    k.entry_pc = lr.result.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = lr.result.smem_bytes;
    k.num_gprs = lr.result.num_gprs;
    k.launch.grid[0] = kLanes / lr.result.local_size[0];
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = lr.result.local_size[0];
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    const uint64_t bases[4] = {fin, fout, uin, uout};
    for (size_t i = 0; i < 4; ++i) {
        put_u64(k.constants, lr.result.bindings[i].const_bank_offset,
                bases[i]);
        put_u64(k.constants, lr.result.bindings[i].const_bank_offset + 8,
                kBytes);
    }
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, r.fault.message.c_str());
    if (r.ok) {
        std::vector<uint8_t> of(kBytes, 0), ou(kBytes, 0);
        CHECK(mem.read(fout, of.data(), kBytes, &err), "fout read");
        CHECK(mem.read(uout, ou.data(), kBytes, &err), "uout read");
        int bad = 0;
        for (uint32_t i = 0; i < kLanes * 4; ++i) {
            float in_f = 0, got_f = 0;
            uint32_t in_u = 0, got_u = 0;
            std::memcpy(&in_f, hfin.data() + 4 * i, 4);
            std::memcpy(&got_f, of.data() + 4 * i, 4);
            std::memcpy(&in_u, huin.data() + 4 * i, 4);
            std::memcpy(&got_u, ou.data() + 4 * i, 4);
            const float want_f = in_f + static_cast<float>(1 + (i & 3u));
            const uint32_t want_u = in_u ^ (1u + (i & 3u));
            float want_f_bits = 0, got_f_bits = 0;
            (void)want_f_bits;
            (void)got_f_bits;
            if (std::memcmp(&got_f, &want_f, 4) != 0) ++bad;
            if (got_u != want_u) ++bad;
        }
        CHECK(bad == 0, ("vec128_mem mismatches: " +
                         std::to_string(bad)).c_str());
    }

    // Direct textual IR: a <4 x i32> constant store lowers to STG.128 and a
    // statically misaligned vector load is rejected loudly.
    {
        const std::string ok_ir =
            "declare ptr @aurora.buffer(i32)\n"
            "define void @f() {\n"
            "entry:\n"
            "  %p = call ptr @aurora.buffer(i32 256)\n"
            "  store <4 x i32> <i32 1, i32 2, i32 3, i32 4>, ptr %p, align 16\n"
            "  ret void\n"
            "}\n";
        aurora::llvm_backend::BackendResult br =
            aurora::llvm_backend::llvm_ir_to_aisa(ok_ir, {}, {}, 0);
        CHECK(br.ok, br.error.c_str());
        if (br.ok) {
            bool saw_stg128 = false;
            for (uint64_t w : br.code) {
                const aurora::aisa::Instr in = aurora::aisa::Instr::decode(w);
                if (in.cls == aurora::aisa::CLS_MEM &&
                    in.typ == aurora::aisa::TYP_128 &&
                    in.op_base() == aurora::aisa::mem::STG)
                    saw_stg128 = true;
            }
            CHECK(saw_stg128, "direct IR std::vector constant emits STG.128");
            aurora::Memory dm;
            std::string derr;
            const uint64_t buf = dm.allocate(16, 16, &derr);
            CHECK(buf != 0, "direct vec4 buffer");
            aurora::Kernel dk;
            dk.code = br.code;
            dk.entry_pc = 0;
            dk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            dk.num_gprs = 32;
            dk.launch.grid[0] = dk.launch.grid[1] = dk.launch.grid[2] = 1;
            dk.launch.block[0] = dk.launch.block[1] = dk.launch.block[2] = 1;
            put_u64(dk.constants, 0x100, buf);
            put_u64(dk.constants, 0x108, 16);
            auto db = aurora::make_ref_backend();
            const aurora::DispatchResult dr = db->dispatch(dk, dm);
            CHECK(dr.ok, dr.fault.message.c_str());
            if (dr.ok) {
                uint32_t got[4] = {0, 0, 0, 0};
                CHECK(dm.read(buf, got, sizeof got, &derr), "direct vec4 read");
                CHECK(got[0] == 1 && got[1] == 2 && got[2] == 3 &&
                          got[3] == 4,
                      "direct <4 x i32> constant store little-endian words");
            }
        }
        const std::string bad_ir =
            "declare ptr @aurora.buffer(i32)\n"
            "define void @f() {\n"
            "entry:\n"
            "  %p = call ptr @aurora.buffer(i32 256)\n"
            "  %q = getelementptr i8, ptr %p, i64 4\n"
            "  %v = load <4 x i32>, ptr %q, align 16\n"
            "  %x = extractelement <4 x i32> %v, i64 0\n"
            "  store i32 %x, ptr %p, align 4\n"
            "  ret void\n"
            "}\n";
        aurora::llvm_backend::BackendResult bad =
            aurora::llvm_backend::llvm_ir_to_aisa(bad_ir, {}, {}, 0);
        CHECK(!bad.ok, "misaligned 128-bit direct IR load rejected");
        CHECK(bad.error.find("misaligned 128-bit") != std::string::npos,
              "misaligned 128-bit diagnostic");
    }
    std::printf("  vec128_mem/LLVM: %zu AISA words, %u LDG.128 + %u STG.128, "
                "64 lanes exact\n",
                lr.result.code.size(), ldg128, stg128);
}


// S6.5 bounded 8/16-bit subgroup extended scope: 16-bit and 8-bit signed/
// unsigned storage reads and subgroup arithmetic/shuffle/broadcast/quad ops
// normalize to the promoted 32-bit token with explicit sign/zero extension.
void test_subgroup_extended16() {
    const std::vector<uint8_t> blob =
        read_file(shader("subgroup_ext16.spv"));
    CHECK(!blob.empty(), "subgroup_ext16.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("subgroup_ext16.before.ll", lr.spirv_ir);
    maybe_dump("subgroup_ext16.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("subgroup_ext16: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.listing.find("SHFL") != std::string::npos &&
              lr.result.listing.find("REDUX") != std::string::npos,
          "subgroup_ext16 lowers to SHFL/REDUX");
    // Layout: outv[512] uint at 0, int16 in16[32] at 2048,
    // uint16 uin16[32] at 2112, int8 in8[32] at 2176, uint8 uin8[32] at 2208.
    std::vector<uint32_t> in(4096, 0);
    auto set16 = [&](size_t byte_off, uint16_t v) {
        std::memcpy(reinterpret_cast<uint8_t*>(in.data()) + byte_off, &v, 2);
    };
    auto set8 = [&](size_t byte_off, uint8_t v) {
        std::memcpy(reinterpret_cast<uint8_t*>(in.data()) + byte_off, &v, 1);
    };
    int16_t s16[32];
    uint16_t u16[32];
    int8_t s8[32];
    uint8_t u8[32];
    for (uint32_t l = 0; l < 32; ++l) {
        s16[l] = static_cast<int16_t>(static_cast<int>(l) * 37 - 500);
        u16[l] = static_cast<uint16_t>(l * 100u + 1u);
        s8[l] = static_cast<int8_t>(static_cast<int>(l) * 7 - 100);
        u8[l] = static_cast<uint8_t>(l * 5u + 3u);
        set16(2048 + 2 * l, static_cast<uint16_t>(s16[l]));
        set16(2112 + 2 * l, u16[l]);
        set8(2176 + l, static_cast<uint8_t>(s8[l]));
        set8(2208 + l, u8[l]);
    }
    std::vector<uint32_t> out;
    uint64_t insns = 0;
    CHECK(run_words_kernel(lr.result, in, 4096, 1, &out, &insns,
                           "subgroup_ext16"),
          "subgroup_ext16 dispatch");
    int sum_s16 = 0, sum_u16 = 0, sum_s8 = 0, sum_u8 = 0;
    int min_s16 = 32767, max_u16 = 0, min_s8 = 127, max_u8 = 0;
    for (int l = 0; l < 32; ++l) {
        sum_s16 += s16[l];
        sum_u16 = (sum_u16 + u16[l]) & 0xFFFF;
        sum_s8 += s8[l];
        sum_u8 = (sum_u8 + u8[l]) & 0xFF;
        min_s16 = std::min(min_s16, static_cast<int>(s16[l]));
        max_u16 = std::max(max_u16, static_cast<int>(u16[l]));
        min_s8 = std::min(min_s8, static_cast<int>(s8[l]));
        max_u8 = std::max(max_u8, static_cast<int>(u8[l]));
    }
    auto norm16s = [](int v) -> uint32_t {
        int16_t x = static_cast<int16_t>(v & 0xFFFF);
        return static_cast<uint32_t>(static_cast<int32_t>(x));
    };
    auto norm8s = [](int v) -> uint32_t {
        int8_t x = static_cast<int8_t>(v & 0xFF);
        return static_cast<uint32_t>(static_cast<int32_t>(x));
    };
    int bad = 0;
    for (uint32_t l = 0; l < 32; ++l) {
        const uint32_t want[12] = {
            norm16s(sum_s16), static_cast<uint32_t>(sum_u16),
            norm16s(min_s16), static_cast<uint32_t>(max_u16),
            norm8s(sum_s8), static_cast<uint32_t>(sum_u8),
            norm8s(min_s8), static_cast<uint32_t>(max_u8),
            static_cast<uint32_t>(static_cast<int32_t>(s16[0])),
            u16[5],
            norm8s(s8[l ^ 3]),
            static_cast<uint32_t>(u8[(l & ~3u) | 1u])};
        for (int b = 0; b < 12; ++b)
            if (out[b * 32 + l] != want[b]) {
                if (bad < 8)
                    std::fprintf(stderr,
                                 "subgroup_ext16 lane %u block %d: got %#x "
                                 "want %#x\n",
                                 l, b, out[b * 32 + l], want[b]);
                ++bad;
            }
    }
    CHECK(bad == 0, ("subgroup_ext16 mismatches: " +
                     std::to_string(bad)).c_str());
    std::printf("  subgroup_ext16/LLVM: %zu AISA words, %llu instr, "
                "8/16-bit signed/unsigned subgroup ops exact\n",
                lr.result.code.size(),
                static_cast<unsigned long long>(insns));
}

// S6.5 64-bit integer subgroup extended-type breadth: scalar and vector
// signed/unsigned reductions/scans, broadcasts, shuffles, quad operations and
// vote allEqual.  Two words per 64-bit lane output, checked bit-exact.
void test_subgroup_extended64() {
    const std::vector<uint8_t> blob =
        read_file(shader("subgroup_ext64.spv"));
    CHECK(!blob.empty(), "subgroup_ext64.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("subgroup_ext64.before.ll", lr.spirv_ir);
    maybe_dump("subgroup_ext64.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("subgroup_ext64: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.listing.find("SHFL") != std::string::npos &&
              lr.result.listing.find("IADD64") != std::string::npos,
          "subgroup_ext64 lowers to SHFL + 64-bit ALU");
    const size_t kBytes = 8704;
    std::vector<uint32_t> in(kBytes / 4, 0), out;
    int64_t sv[32];
    uint64_t uv[32];
    for (int l = 0; l < 32; ++l) {
        sv[l] = static_cast<int64_t>(l - 16) * 0x100000001ll +
                static_cast<int64_t>(l * 3 - 40);
        uv[l] = 0x8000000000000000ull + static_cast<uint64_t>(l) *
                                            0x100000003ull +
                static_cast<uint64_t>(l * 7);
        std::memcpy(reinterpret_cast<uint8_t*>(in.data()) + 8192 + 8 * l,
                    &sv[l], 8);
        std::memcpy(reinterpret_cast<uint8_t*>(in.data()) + 8448 + 8 * l,
                    &uv[l], 8);
    }
    uint64_t insns = 0;
    CHECK(run_words_kernel(lr.result, in, kBytes / 4, 1, &out, &insns,
                           "subgroup_ext64"),
          "subgroup_ext64 dispatch");
    auto get64 = [&](uint32_t block, uint32_t lane) -> uint64_t {
        const size_t idx = 2 * (block * 32u + lane);
        return static_cast<uint64_t>(out[idx]) |
               (static_cast<uint64_t>(out[idx + 1]) << 32);
    };
    uint64_t add_s = 0, add_u = 0, mul_s = 1, mul_u = 1;
    uint64_t and_s = ~0ull, or_u = 0, xor_s = 0, ucmin = ~0ull, ucmax = 0;
    int64_t smin = 0x7fffffffffffffffLL, smax = (-0x7fffffffffffffffLL - 1);
    uint64_t add_x = 0;
    for (int l = 0; l < 32; ++l) {
        add_s += static_cast<uint64_t>(sv[l]);
        add_u += uv[l];
        mul_s *= static_cast<uint64_t>(sv[l]);
        mul_u *= uv[l];
        and_s &= static_cast<uint64_t>(sv[l]);
        or_u |= uv[l];
        xor_s ^= static_cast<uint64_t>(sv[l]);
        smin = std::min(smin, sv[l]);
        smax = std::max(smax, sv[l]);
        ucmin = std::min(ucmin, uv[l]);
        ucmax = std::max(ucmax, uv[l]);
        add_x += static_cast<uint64_t>(sv[l] ^ int64_t(0x12345678));
    }
    uint32_t bad = 0;
    auto expect = [&](uint32_t block, uint32_t lane, uint64_t want,
                      const char* name) {
        const uint64_t got = get64(block, lane);
        if (got != want) {
            if (bad < 8)
                std::fprintf(stderr,
                             "subgroup_ext64 %s lane %u: got %#llx want "
                             "%#llx\n",
                             name, lane, static_cast<unsigned long long>(got),
                             static_cast<unsigned long long>(want));
            ++bad;
        }
    };
    uint64_t incl_add = 0, excl_add = 0, incl_xor = 0;
    int64_t incl_min = 0x7fffffffffffffffLL;
    int64_t excl_max = (-0x7fffffffffffffffLL - 1);
    for (uint32_t l = 0; l < 32; ++l) {
        const uint64_t s = static_cast<uint64_t>(sv[l]);
        const uint64_t u = uv[l];
        incl_add += s;
        incl_xor ^= u;
        incl_min = std::min(incl_min, sv[l]);
        expect(0, l, add_s, "add_s");
        expect(1, l, add_u, "add_u");
        expect(2, l, static_cast<uint64_t>(smin), "smin");
        expect(3, l, static_cast<uint64_t>(smax), "smax");
        expect(4, l, ucmin, "umin");
        expect(5, l, ucmax, "umax");
        expect(6, l, mul_s, "mul_s");
        expect(7, l, mul_u, "mul_u");
        expect(8, l, and_s, "and_s");
        expect(9, l, or_u, "or_u");
        expect(10, l, xor_s, "xor_s");
        expect(11, l, incl_add, "incl_add_s");
        expect(12, l, excl_add, "excl_add_u");
        expect(13, l, static_cast<uint64_t>(incl_min), "incl_min_s");
        expect(14, l, static_cast<uint64_t>(excl_max), "excl_max_s");
        expect(15, l, incl_xor, "incl_xor_u");
        expect(16, l, static_cast<uint64_t>(sv[0]), "bcast_first");
        expect(17, l, static_cast<uint64_t>(sv[5]), "bcast5");
        expect(18, l, static_cast<uint64_t>(sv[l ^ 3u]), "shuffle");
        expect(19, l, static_cast<uint64_t>(sv[l ^ 7u]), "shuffle_xor");
        expect(20, l,
               static_cast<uint64_t>(sv[l < 2u ? l : l - 2u]), "shuffle_up");
        expect(21, l,
               static_cast<uint64_t>(sv[l + 4u > 31u ? l : l + 4u]),
               "shuffle_down");
        expect(22, l,
               static_cast<uint64_t>(sv[(l & ~3u) | 1u]), "quad_bcast");
        expect(23, l, static_cast<uint64_t>(sv[l ^ 1u]), "quad_h");
        expect(24, l, static_cast<uint64_t>(sv[l ^ 2u]), "quad_v");
        expect(25, l, static_cast<uint64_t>(sv[l ^ 3u]), "quad_d");
        expect(26, l, 1, "alleq_const");
        expect(27, l, 0, "alleq_lane");
        expect(28, l, 1, "alleq_shared");
        expect(29, l, add_s, "vec_add_x");
        expect(30, l, add_x, "vec_add_y");
        const uint64_t vu4 = uv[4];
        const uint64_t vu4y = vu4 + 0x100000000ull;
        expect(31, l, vu4 ^ vu4y, "vec_shuffle_xor");
        excl_add += u;
        excl_max = std::max(excl_max, sv[l]);
    }
    CHECK(bad == 0, ("subgroup_ext64 mismatches: " +
                     std::to_string(bad)).c_str());
    std::printf("  subgroup_ext64/LLVM: %zu AISA words, %llu instr, "
                "64-bit scalar/vector subgroup ops exact\n",
                lr.result.code.size(),
                static_cast<unsigned long long>(insns));
}

static float test_half_to_float(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | static_cast<uint32_t>(e + 127) << 23 | mant << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | mant << 13;
    } else {
        bits = sign | (exp + 112u) << 23 | mant << 13;
    }
    float f = 0;
    std::memcpy(&f, &bits, 4);
    return f;
}

static uint16_t test_float_to_half(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = -14 - exp + 13;
        uint32_t hm = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0;
            if (exp + 1 > 15) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | ((exp + 1 + 15) << 10));
        }
    }
    return static_cast<uint16_t>(sign | ((exp + 15) << 10) | hm);
}

void test_subgroup_f16() {
    const std::vector<uint8_t> blob = read_file(shader("subgroup_f16.spv"));
    CHECK(!blob.empty(), "subgroup_f16.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("subgroup_f16.before.ll", lr.spirv_ir);
    maybe_dump("subgroup_f16.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("subgroup_f16: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.listing.find("SHFL") != std::string::npos,
          "subgroup_f16 lowers to SHFL");
    CHECK(lr.result.listing.find("F2F") == std::string::npos,
          "subgroup_f16 avoids RTL-unsupported F2F conversions");
    const size_t kBytes = 1664;
    std::vector<uint32_t> in(kBytes / 4, 0), out;
    float fv[32];
    uint16_t hb[32];
    for (int l = 0; l < 32; ++l) {
        fv[l] = 0.5f + 0.0625f * static_cast<float>(l % 4) -
                0.25f * static_cast<float>((l >> 2) % 2);
        hb[l] = test_float_to_half(fv[l]);
        std::memcpy(reinterpret_cast<uint8_t*>(in.data()) + 1600 + 2 * l,
                    &hb[l], 2);
    }
    uint64_t insns = 0;
    CHECK(run_words_kernel(lr.result, in, kBytes / 4, 1, &out, &insns,
                           "subgroup_f16"),
          "subgroup_f16 dispatch");
    auto get_half = [&](uint32_t block, uint32_t lane) -> uint16_t {
        const uint32_t byte = (block * 32u + lane) * 2u;
        return static_cast<uint16_t>(
            (out[byte / 4] >> ((byte % 4) * 8)) & 0xFFFFu);
    };
    uint32_t bad = 0;
    auto exact = [&](uint32_t block, uint32_t lane, uint16_t want,
                     const char* name) {
        const uint16_t got = get_half(block, lane);
        if (got != want) {
            if (bad < 8)
                std::fprintf(stderr,
                             "subgroup_f16 %s lane %u: got %#x want %#x\n",
                             name, lane, got, want);
            ++bad;
        }
    };
    auto close = [&](uint32_t block, uint32_t lane, float want,
                     const char* name) {
        const float got = test_half_to_float(get_half(block, lane));
        const float diff = std::fabs(got - want);
        if (diff > 0.05f + 0.02f * std::fabs(want)) {
            if (bad < 8)
                std::fprintf(stderr,
                             "subgroup_f16 %s lane %u: got %g want %g\n",
                             name, lane, got, want);
            ++bad;
        }
    };
    float sum = 0.0f, prod = 1.0f, fmin = fv[0], fmax = fv[0];
    for (int l = 0; l < 32; ++l) {
        sum += fv[l];
        prod *= fv[l];
        fmin = std::min(fmin, fv[l]);
        fmax = std::max(fmax, fv[l]);
    }
    float acc = 0.0f, pacc = 1.0f;
    for (uint32_t l = 0; l < 32; ++l) {
        close(0, l, sum, "add");
        close(1, l, prod, "mul");
        exact(2, l, test_float_to_half(fmin), "min");
        exact(3, l, test_float_to_half(fmax), "max");
        const float inc = acc + fv[l];
        close(4, l, inc, "incl_add");
        close(5, l, acc, "excl_add");
        const float pinc = pacc * fv[l];
        close(6, l, pinc, "incl_mul");
        close(7, l, pacc, "excl_mul");
        acc = inc;
        pacc = pinc;
        exact(8, l, hb[0], "bcast_first");
        exact(9, l, hb[5], "bcast5");
        exact(10, l, hb[7], "shuffle7");
        exact(11, l, hb[l ^ 3u], "shuffle_xor");
        exact(12, l, hb[l < 2u ? l : l - 2u], "shuffle_up");
        exact(13, l, hb[l + 4u > 31u ? l : l + 4u], "shuffle_down");
        exact(14, l, hb[(l & ~3u) | 1u], "quad_bcast");
        exact(15, l, hb[l ^ 1u], "quad_h");
        exact(16, l, hb[l ^ 2u], "quad_v");
        exact(17, l, hb[l ^ 3u], "quad_d");
        exact(18, l, 0x0000u, "alleq_var");
        exact(19, l, 0x3C00u, "alleq_const");
        exact(20, l, 0x3C00u, "alleq_load");
        exact(21, l, hb[2], "vec_bcast_x");
        exact(22, l, hb[2], "vec_bcast_y");
        exact(23, l, hb[4], "vec_shfl_x");
        exact(24, l, hb[4], "vec_shfl_y");
    }
    CHECK(bad == 0, ("subgroup_f16 mismatches: " +
                     std::to_string(bad)).c_str());
    std::printf("  subgroup_f16/LLVM: %zu AISA words, %llu instr, "
                "float16 scalar/vector subgroup ops exact\n",
                lr.result.code.size(),
                static_cast<unsigned long long>(insns));
}

// VK_KHR_shader_subgroup_rotate compute lowering: unclustered and bounded
// constant-ClusterSize rotation over scalar/vector 32-bit types, 8/16/64-bit
// integers and float16, lowered to the existing SHFL.IDX primitive.
void test_subgroup_rotate() {
    const std::vector<uint8_t> blob =
        read_file(shader("subgroup_rotate.spv"));
    CHECK(!blob.empty(), "subgroup_rotate.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("subgroup_rotate.before.ll", lr.spirv_ir);
    maybe_dump("subgroup_rotate.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("subgroup_rotate: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.uses_subgroup_rotate,
          "subgroup_rotate records GroupNonUniformRotateKHR use");
    CHECK(lr.result.uses_subgroup_rotate_clustered,
          "subgroup_rotate records ClusterSize operand use");
    CHECK(lr.result.listing.find("SHFL") != std::string::npos,
          "subgroup_rotate lowers to SHFL.IDX");

    // Buffer layout (verified from SPIR-V member offsets):
    //   outv[22*32] uint @0, out64[4*32] u64 @2816,
    //   out_f16[2*32] f16 @3840, in_s64[32] @3968, in_u64[32] @4224,
    //   in_s16[32] @4480, in_u16[32] @4544, in_s8[32] @4608,
    //   in_u8[32] @4640, in_f16[32] @4672.
    constexpr size_t kBytes = 4736;
    std::vector<uint32_t> in(kBytes / 4, 0), out;
    uint8_t* raw = reinterpret_cast<uint8_t*>(in.data());
    int64_t s64[32];
    uint64_t u64[32];
    int16_t s16[32];
    uint16_t u16[32];
    int8_t s8[32];
    uint8_t u8[32];
    uint16_t hb[32];
    for (int l = 0; l < 32; ++l) {
        s64[l] = static_cast<int64_t>(l - 16) * 0x100000001ll +
                 static_cast<int64_t>(l * 3 - 40);
        u64[l] = 0x8000000000000000ull +
                 static_cast<uint64_t>(l) * 0x100000003ull +
                 static_cast<uint64_t>(l * 7);
        s16[l] = static_cast<int16_t>(l * 37 - 500);
        u16[l] = static_cast<uint16_t>(l * 100u + 1u);
        s8[l] = static_cast<int8_t>(l * 7 - 100);
        u8[l] = static_cast<uint8_t>(l * 5u + 3u);
        const float fv = 0.5f + 0.0625f * static_cast<float>(l % 4) -
                         0.25f * static_cast<float>((l >> 2) % 2);
        hb[l] = test_float_to_half(fv);
        std::memcpy(raw + 3968 + 8 * l, &s64[l], 8);
        std::memcpy(raw + 4224 + 8 * l, &u64[l], 8);
        std::memcpy(raw + 4480 + 2 * l, &s16[l], 2);
        std::memcpy(raw + 4544 + 2 * l, &u16[l], 2);
        std::memcpy(raw + 4608 + l, &s8[l], 1);
        std::memcpy(raw + 4640 + l, &u8[l], 1);
        std::memcpy(raw + 4672 + 2 * l, &hb[l], 2);
    }
    uint64_t insns = 0;
    CHECK(run_words_kernel(lr.result, in, kBytes / 4, 1, &out, &insns,
                           "subgroup_rotate"),
          "subgroup_rotate dispatch");
    auto src = [](uint32_t l, uint32_t delta, uint32_t cluster) -> uint32_t {
        if (cluster == 0) return (l + delta) & 31u;
        return (l & ~(cluster - 1u)) | ((l + delta) & (cluster - 1u));
    };
    auto get_half = [&](uint32_t block, uint32_t lane) -> uint16_t {
        const size_t byte = 3840u + (block * 32u + lane) * 2u;
        const uint32_t w = out[byte / 4u];
        return static_cast<uint16_t>((w >> ((byte % 4u) * 8u)) & 0xFFFFu);
    };
    auto get64 = [&](uint32_t block, uint32_t lane) -> uint64_t {
        const size_t w = 2816u / 4u + (block * 32u + lane) * 2u;
        return static_cast<uint64_t>(out[w]) |
               (static_cast<uint64_t>(out[w + 1]) << 32);
    };
    uint32_t bad = 0;
    auto expect32 = [&](uint32_t block, uint32_t lane, uint32_t want,
                        const char* name) {
        const uint32_t got = out[block * 32u + lane];
        if (got != want) {
            if (bad < 8)
                std::fprintf(stderr,
                             "subgroup_rotate %s lane %u: got %#x want %#x\n",
                             name, lane, got, want);
            ++bad;
        }
    };
    auto expect64 = [&](uint32_t block, uint32_t lane, uint64_t want,
                        const char* name) {
        const uint64_t got = get64(block, lane);
        if (got != want) {
            if (bad < 8)
                std::fprintf(stderr,
                             "subgroup_rotate %s lane %u: got %#llx want "
                             "%#llx\n",
                             name, lane,
                             static_cast<unsigned long long>(got),
                             static_cast<unsigned long long>(want));
            ++bad;
        }
    };
    auto expect16 = [&](uint32_t block, uint32_t lane, uint16_t want,
                        const char* name) {
        const uint16_t got = get_half(block, lane);
        if (got != want) {
            if (bad < 8)
                std::fprintf(stderr,
                             "subgroup_rotate %s lane %u: got %#x want %#x\n",
                             name, lane, got, want);
            ++bad;
        }
    };
    uint32_t xu[32], xf[32], xb[32], vx[32], vy[32], xi[32];
    for (uint32_t l = 0; l < 32; ++l) {
        xu[l] = 0x1000u + l * 131u;
        xi[l] = static_cast<uint32_t>(static_cast<int32_t>(l) * 37 - 500);
        xf[l] = 0x3f800000u + l * 0x00010000u;
        xb[l] = (l % 3u) == 0u ? 1u : 0u;
        vx[l] = 0x12340000u + l;
        vy[l] = 0x00aa0000u + l * 3u;
    }
    for (uint32_t l = 0; l < 32; ++l) {
        expect32(0, l, xu[src(l, 5, 0)], "uint_delta5");
        expect32(1, l, xi[src(l, 5, 0)], "int_delta5");
        expect32(2, l, xf[src(l, 3, 0)], "float_delta3");
        expect32(3, l, xb[src(l, 7, 0)], "bool_delta7");
        expect32(4, l, vx[src(l, 11, 0)], "vec_x_delta11");
        expect32(5, l, vy[src(l, 11, 0)], "vec_y_delta11");
        expect32(6, l, xu[src(l, 0, 0)], "delta0_identity");
        expect32(7, l, xu[src(l, 31, 0)], "delta31_inverse");
        expect32(8, l, xu[src(l, 37, 0)], "delta37_wrap");
        expect32(9, l, xu[src(l, 1, 2)], "cluster2");
        expect32(10, l, xu[src(l, 3, 4)], "cluster4");
        expect32(11, l, xu[src(l, 5, 8)], "cluster8");
        expect32(12, l, xu[src(l, 7, 16)], "cluster16");
        expect32(13, l, xu[src(l, 9, 32)], "cluster32");
        expect32(14, l, xu[src(l, 13, 1)], "cluster1_identity");
        expect32(15, l, vy[src(l, 6, 8)], "clustered_vec_y");
        expect32(16, l, static_cast<uint32_t>(u8[src(l, 5, 0)]),
                 "uint8_delta5");
        expect32(17, l,
                 static_cast<uint32_t>(
                     static_cast<int32_t>(s8[src(l, 3, 0)])),
                 "int8_delta3");
        expect32(18, l, static_cast<uint32_t>(u16[src(l, 7, 0)]),
                 "uint16_delta7");
        expect32(19, l,
                 static_cast<uint32_t>(
                     static_cast<int32_t>(s16[src(l, 9, 0)])),
                 "int16_delta9");
        expect32(20, l, static_cast<uint32_t>(u8[src(l, 1, 4)]),
                 "uint8_cluster4");
        expect32(21, l,
                 static_cast<uint32_t>(
                     static_cast<int32_t>(s16[src(l, 2, 8)])),
                 "int16_cluster8");
        expect64(0, l, u64[src(l, 3, 0)], "uint64_delta3");
        expect64(1, l,
                 static_cast<uint64_t>(
                     s64[src(l, 5, 0)]),
                 "int64_delta5");
        expect64(2, l, u64[src(l, 1, 4)], "uint64_cluster4");
        const uint32_t s = src(l, 7, 0);
        expect64(3, l, u64[s] ^ (u64[s] ^ 0x100000000ull),
                 "u64vec2_xor");
        expect16(0, l, hb[src(l, 5, 0)], "f16_delta5");
        expect16(1, l, hb[src(l, 2, 8)], "f16_cluster8");
    }
    CHECK(bad == 0, ("subgroup_rotate mismatches: " +
                     std::to_string(bad)).c_str());
    std::printf("  subgroup_rotate/LLVM: %zu AISA words, %llu instr, "
                "unclustered/clustered rotate types exact\n",
                lr.result.code.size(),
                static_cast<unsigned long long>(insns));
}

void test_subgroups() {
    // ---- vote / ballot / ballot-bit ops / subgroup builtins --------------
    {
        aurora::LlvmCompileResult lr = llvm_compile(shader("subgroup_vote.spv"));
        CHECK(lr.result.ok, ("subgroup_vote: " + lr.result.error).c_str());
        if (lr.result.ok) {
            maybe_dump("subgroup_vote.before.ll", lr.spirv_ir);
            maybe_dump("subgroup_vote.after.ll", lr.optimized_ir);
            for (const char* op : {"VOTE.BALLOT", "VOTE.ALL", "VOTE.ANY",
                                   "MATCH.ANY", "POPC", "CLZ", "BREV"})
                CHECK(lr.result.listing.find(op) != std::string::npos,
                      (std::string("subgroup_vote emits ") + op).c_str());
            std::vector<uint32_t> in(4096, 0), out;
            uint64_t insns = 0;
            CHECK(run_words_kernel(lr.result, in, 4096, 1, &out, &insns,
                                   "subgroup_vote"),
                  "subgroup_vote dispatch");
            int bad = 0;
            for (uint32_t l = 0; l < 32; ++l) {
                auto want = [&](size_t block, uint32_t value) {
                    if (out[block * 32 + l] != value) {
                        if (bad < 8)
                            std::fprintf(stderr,
                                         "subgroup_vote lane %u block %zu: "
                                         "got %#x want %#x\n",
                                         l, block, out[block * 32 + l],
                                         value);
                        ++bad;
                    }
                };
                const bool odd = (l & 1u) != 0;
                const bool ball = (l & 3u) == 1u;
                uint32_t inc = 0, exc = 0;
                for (uint32_t s = 0; s < 32; ++s) {
                    if ((s & 3u) == 1u) {
                        if (s <= l) ++inc;
                        if (s < l) ++exc;
                    }
                }
                const uint32_t eq = 1u << l;
                const uint32_t ge = 0xFFFFFFFFu << l;
                const uint32_t gt = l == 31 ? 0u : (0xFFFFFFFFu << (l + 1));
                const uint32_t le = l == 31 ? 0xFFFFFFFFu
                                            : ((1u << (l + 1)) - 1u);
                const uint32_t lt = (1u << l) - 1u;
                want(0, l);
                want(1, 32);
                want(2, 0);
                want(3, 1);
                want(4, 0);
                want(5, 1);
                want(6, 1);
                want(7, 0);
                want(8, l == 0 ? 1u : 0u);
                want(9, 0);
                want(10, 1);
                want(11, 0x22222222u);
                want(12, 0);
                want(13, 0);
                want(14, 0);
                want(15, ball ? 1u : 0u);
                want(16, ball ? 1u : 0u);
                want(17, 1);
                want(18, 0);
                want(19, 8);
                want(20, inc);
                want(21, exc);
                want(22, 1);
                want(23, 29);
                want(24, 0xFFFFFFFFu);
                want(25, 0xFFFFFFFFu);
                want(26, eq);
                want(27, ge);
                want(28, gt);
                want(29, le);
                want(30, lt);
                (void)odd;
            }
            CHECK(bad == 0,
                  ("subgroup_vote mismatches: " + std::to_string(bad)).c_str());
            std::printf("  subgroup_vote/LLVM: %zu AISA words, %llu instr, "
                        "32/32 lanes ok\n",
                        lr.result.code.size(),
                        static_cast<unsigned long long>(insns));
        }
    }

    // ---- integer reductions / scans / logical reductions -----------------
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("subgroup_arith.spv"));
        CHECK(lr.result.ok, ("subgroup_arith: " + lr.result.error).c_str());
        if (lr.result.ok) {
            maybe_dump("subgroup_arith.before.ll", lr.spirv_ir);
            maybe_dump("subgroup_arith.after.ll", lr.optimized_ir);
            for (const char* op : {"REDUX.ADD", "REDUX.MIN", "REDUX.MAX",
                                   "REDUX.AND", "REDUX.OR", "REDUX.XOR",
                                   "SHFL.IDX"})
                CHECK(lr.result.listing.find(op) != std::string::npos,
                      (std::string("subgroup_arith emits ") + op).c_str());
            std::vector<uint32_t> in(4096, 0);
            std::vector<int32_t> sv(32);
            for (int i = 0; i < 32; ++i) {
                sv[i] = ((i % 5) - 2) * 37 + i * 3 + 1;
                in[i] = static_cast<uint32_t>(sv[i]);
            }
            std::vector<uint32_t> out;
            uint64_t insns = 0;
            CHECK(run_words_kernel(lr.result, in, 4096, 1, &out, &insns,
                                   "subgroup_arith"),
                  "subgroup_arith dispatch");
            uint32_t sum_u = 0, mul_u = 1, and_u = 0xFFFFFFFFu, or_u = 0,
                     xor_u = 0;
            uint32_t min_u = 0xFFFFFFFFu, max_u = 0;
            int32_t min_s = INT32_MAX, max_s = INT32_MIN;
            bool all_true = true, any_true = false;
            uint32_t xor_parity = 0;
            for (int i = 0; i < 32; ++i) {
                const uint32_t u = static_cast<uint32_t>(sv[i]);
                sum_u += u;
                mul_u *= u;
                and_u &= u;
                or_u |= u;
                xor_u ^= u;
                min_u = std::min(min_u, u);
                max_u = std::max(max_u, u);
                min_s = std::min(min_s, sv[i]);
                max_s = std::max(max_s, sv[i]);
                const bool b = (u & 1u) != 0;
                if (!b) all_true = false;
                if (b) any_true = true;
                xor_parity ^= b ? 1u : 0u;
            }
            int bad = 0;
            auto want = [&](size_t block, uint32_t value, const char* name) {
                for (uint32_t l = 0; l < 32; ++l) {
                    if (out[block * 32 + l] != value) {
                        if (bad < 8)
                            std::fprintf(stderr,
                                         "subgroup_arith %s lane %u: got %#x "
                                         "want %#x\n",
                                         name, l, out[block * 32 + l], value);
                        ++bad;
                    }
                }
            };
            want(2, sum_u, "add_u");
            want(3, sum_u, "add_s");
            want(4, mul_u, "mul");
            want(5, min_u, "umin");
            want(6, max_u, "umax");
            want(7, static_cast<uint32_t>(min_s), "smin");
            want(8, static_cast<uint32_t>(max_s), "smax");
            want(9, and_u, "and");
            want(10, or_u, "or");
            want(11, xor_u, "xor");
            auto cfail = [&](size_t block, uint32_t l, uint32_t got,
                             uint32_t wantv, const char* nm) {
                if (got != wantv) {
                    if (bad < 16)
                        std::fprintf(stderr,
                                     "subgroup_arith %s lane %u: got %#x "
                                     "want %#x\n",
                                     nm, l, got, wantv);
                    ++bad;
                }
            };
            uint32_t acc = 0, min_prefix = 0x7FFFFFFFu;
            int32_t max_prefix = INT32_MIN;
            for (uint32_t l = 0; l < 32; ++l) {
                const uint32_t inc = acc + static_cast<uint32_t>(sv[l]);
                const uint32_t exc = acc;
                cfail(12, l, out[12 * 32 + l], inc, "incl_add");
                cfail(13, l, out[13 * 32 + l], exc, "excl_add");
                int32_t pmin = static_cast<int32_t>(
                    std::min(static_cast<int32_t>(min_prefix), sv[l]));
                cfail(14, l, out[14 * 32 + l], static_cast<uint32_t>(pmin),
                      "incl_min");
                const uint32_t emax = static_cast<uint32_t>(max_prefix);
                cfail(15, l, out[15 * 32 + l], emax, "excl_max");
                acc = inc;
                min_prefix = static_cast<uint32_t>(pmin);
                if (sv[l] > max_prefix) max_prefix = sv[l];
            }
            for (uint32_t l = 0; l < 32; ++l) {
                const uint32_t b = (((static_cast<uint32_t>(sv[l])) & 1u)
                                    != 0) ? 1u : 0u;
                cfail(16, l, out[16 * 32 + l], all_true ? 1u : 0u, "log_all");
                cfail(17, l, out[17 * 32 + l], any_true ? 1u : 0u, "log_any");
                cfail(18, l, out[18 * 32 + l], all_true ? 1u : 0u, "log_and");
                cfail(19, l, out[19 * 32 + l], any_true ? 1u : 0u, "log_or");
                cfail(20, l, out[20 * 32 + l], xor_parity, "log_xor");
                (void)b;
                uint32_t ex_bits = 0;
                for (uint32_t s = 0; s < l; ++s)
                    ex_bits ^= (((static_cast<uint32_t>(sv[s])) & 1u) != 0)
                                   ? 1u : 0u;
                cfail(22, l, out[22 * 32 + l], ex_bits, "excl_xor");
                uint32_t in_bits = 0;
                for (uint32_t s = 0; s <= l; ++s)
                    in_bits |= (((static_cast<uint32_t>(sv[s])) & 1u) != 0)
                                   ? 1u : 0u;
                cfail(21, l, out[21 * 32 + l], in_bits ? 1u : 0u, "incl_or");
            }
            CHECK(bad == 0,
                  ("subgroup_arith mismatches: " +
                   std::to_string(bad)).c_str());
            std::printf("  subgroup_arith/LLVM: %zu AISA words, %llu instr, "
                        "reductions/scans/logical ok\n",
                        lr.result.code.size(),
                        static_cast<unsigned long long>(insns));
        }
    }

    // ---- float reductions, scans, shuffles, quad ops ---------------------
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("subgroup_float.spv"));
        CHECK(lr.result.ok, ("subgroup_float: " + lr.result.error).c_str());
        if (lr.result.ok) {
            maybe_dump("subgroup_float.after.ll", lr.optimized_ir);
            for (const char* op : {"FADD", "FMUL", "FMIN", "FMAX", "SHFL.IDX",
                                   "SHFL.XOR", "SHFL.UP", "SHFL.DOWN"})
                CHECK(lr.result.listing.find(op) != std::string::npos,
                      (std::string("subgroup_float emits ") + op).c_str());
            float fv[32];
            std::vector<uint32_t> in(4096, 0);
            for (int i = 0; i < 32; ++i) {
                fv[i] = static_cast<float>(i) * 0.25f - 2.0f;
                std::memcpy(&in[i], &fv[i], 4);
            }
            std::vector<uint32_t> out;
            uint64_t insns = 0;
            CHECK(run_words_kernel(lr.result, in, 4096, 1, &out, &insns,
                                   "subgroup_float"),
                  "subgroup_float dispatch");
            auto fbits = [](float f) {
                uint32_t b = 0;
                std::memcpy(&b, &f, 4);
                return b;
            };
            auto get_f = [&](size_t block, uint32_t l) {
                return out[block * 32 + l];
            };
            float sum = 0.0f, prod = 1.0f, fmin = fv[0], fmax = fv[0];
            for (int i = 0; i < 32; ++i) {
                sum += fv[i];
                prod *= fv[i];
                fmin = std::min(fmin, fv[i]);
                fmax = std::max(fmax, fv[i]);
            }
            int bad = 0;
            auto wantf = [&](size_t block, uint32_t l, float v,
                             const char* name) {
                if (get_f(block, l) != fbits(v)) {
                    if (bad < 8)
                        std::fprintf(stderr,
                                     "subgroup_float %s lane %u: got %#x "
                                     "want %#x\n",
                                     name, l, get_f(block, l), fbits(v));
                    ++bad;
                }
            };
            float acc = 0.0f;
            for (uint32_t l = 0; l < 32; ++l) {
                wantf(2, l, sum, "add");
                wantf(3, l, prod, "mul");
                wantf(4, l, fmin, "min");
                wantf(5, l, fmax, "max");
                const float inc = acc + fv[l];
                wantf(6, l, inc, "incl_add");
                wantf(7, l, acc, "excl_add");
                acc = inc;
                wantf(8, l, fv[0], "bcast_first");
                wantf(9, l, fv[5], "bcast");
                wantf(10, l, fv[7], "shuffle");
                wantf(11, l, fv[l ^ 3u], "xor");
                wantf(12, l, l < 2 ? fv[l] : fv[l - 2], "up");
                wantf(13, l, l + 4 > 31 ? fv[l] : fv[l + 4], "down");
                wantf(14, l, fv[(l & ~3u) | 1u], "quad_bcast");
                wantf(15, l, fv[l ^ 1u], "quad_h");
                wantf(16, l, fv[l ^ 2u], "quad_v");
                wantf(17, l, fv[l ^ 3u], "quad_d");
                wantf(18, l, 0.0f, "alleq_false");
                wantf(19, l, 0.0f, "alleq_lane_false");
                wantf(20, l, 1.0f, "alleq_true");
            }
            CHECK(bad == 0,
                  ("subgroup_float mismatches: " +
                   std::to_string(bad)).c_str());
            std::printf("  subgroup_float/LLVM: %zu AISA words, %llu instr, "
                        "float reductions/scans/shuffles/quad ok\n",
                        lr.result.code.size(),
                        static_cast<unsigned long long>(insns));
        }
    }

    // ---- integer shuffles / broadcasts / quad swaps ----------------------
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("subgroup_shuffle.spv"));
        CHECK(lr.result.ok, ("subgroup_shuffle: " + lr.result.error).c_str());
        if (lr.result.ok) {
            for (const char* op : {"SHFL.IDX", "SHFL.XOR", "SHFL.UP",
                                   "SHFL.DOWN"})
                CHECK(lr.result.listing.find(op) != std::string::npos,
                      (std::string("subgroup_shuffle emits ") + op).c_str());
            std::vector<uint32_t> in(4096, 0), out;
            for (uint32_t i = 0; i < 32; ++i) in[i] = 1000u + 7u * i;
            uint64_t insns = 0;
            CHECK(run_words_kernel(lr.result, in, 4096, 1, &out, &insns,
                                   "subgroup_shuffle"),
                  "subgroup_shuffle dispatch");
            int bad = 0;
            auto check = [&](size_t block, uint32_t l, uint32_t v,
                             const char* name) {
                if (out[block * 32 + l] != v) {
                    if (bad < 8)
                        std::fprintf(stderr,
                                     "subgroup_shuffle %s lane %u: got %u "
                                     "want %u\n",
                                     name, l, out[block * 32 + l], v);
                    ++bad;
                }
            };
            for (uint32_t l = 0; l < 32; ++l) {
                check(2, l, 1000u + 7u * 0u, "bcast_first");
                check(3, l, 1000u + 7u * 3u, "bcast3");
                check(4, l, 1000u + 7u * 5u, "shuffle5");
                check(5, l, 1000u + 7u * l, "shuffle_lane");
                check(6, l, 1000u + 7u * (l ^ 7u), "xor7");
                check(7, l, 1000u + 7u * (l < 2 ? l : l - 2), "up2");
                check(8, l, 1000u + 7u * (l + 4 > 31 ? l : l + 4), "down4");
                check(9, l, 1000u + 7u * ((l & ~3u) | 1u), "quad_bcast");
                check(10, l, 1000u + 7u * (l ^ 1u), "quad_h");
                check(11, l, 1000u + 7u * (l ^ 2u), "quad_v");
                check(12, l, 1000u + 7u * (l ^ 3u), "quad_d");
                check(13, l, 1000u + 7u * 2u, "vec_bcast_x");
                check(14, l, 1000u + 7u * 2u + 100000u, "vec_bcast_y");
                check(15, l, 1000u + 7u * 4u, "vec_shuffle_x");
                check(16, l, 1000u + 7u * 4u + 100000u, "vec_shuffle_y");
            }
            CHECK(bad == 0,
                  ("subgroup_shuffle mismatches: " +
                   std::to_string(bad)).c_str());
            std::printf("  subgroup_shuffle/LLVM: %zu AISA words, %llu instr, "
                        "uint shuffles/quad ok\n",
                        lr.result.code.size(),
                        static_cast<unsigned long long>(insns));
        }
    }

    // ---- divergence / active-mask branch semantics -----------------------
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("subgroup_divergent.spv"));
        CHECK(lr.result.ok, ("subgroup_divergent: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.listing.find("BSSY") != std::string::npos &&
                      lr.result.listing.find("BSYNC") != std::string::npos,
                  "subgroup_divergent keeps BSSY/BSYNC");
            check_regions(lr.result.code, "subgroup_divergent.spv");
            std::vector<uint32_t> in(4096, 0), out;
            uint64_t insns = 0;
            CHECK(run_words_kernel(lr.result, in, 4096, 1, &out, &insns,
                                   "subgroup_divergent"),
                  "subgroup_divergent dispatch");
            int bad = 0;
            auto want = [&](size_t block, uint32_t l, uint32_t v) {
                if (out[block * 32 + l] != v) {
                    if (bad < 8)
                        std::fprintf(stderr,
                                     "subgroup_divergent lane %u block %zu: "
                                     "got %#x want %#x\n",
                                     l, block, out[block * 32 + l], v);
                    ++bad;
                }
            };
            for (uint32_t l = 0; l < 32; ++l) {
                const bool low = l < 16;
                const uint32_t ballot = low ? 0x0000AAAAu : 0xAAAA0000u;
                want(2, l, ballot);
                want(3, l, low ? 120u : 376u);
                want(4, l, low ? 0u : 31u);
                want(5, l, 1u);
                want(6, l, 1u);
                want(7, l, (l == 0 || l == 16) ? 1u : 0u);
                want(8, l, low ? 0u : 16u);
                want(9, l, l);
                want(10, l, l);
            }
            CHECK(bad == 0,
                  ("subgroup_divergent mismatches: " +
                   std::to_string(bad)).c_str());
            std::printf("  subgroup_divergent/LLVM: %zu AISA words, %llu "
                        "instr, active-mask branches ok\n",
                        lr.result.code.size(),
                        static_cast<unsigned long long>(insns));
        }
    }

    // ---- multi-warp workgroup independence (block 48 and block 128) ------
    {
        struct WG {
            const char* file;
            uint32_t block;
            uint32_t warps;
            uint32_t words;
        } cases[] = {
            {"subgroup_workgroup48.spv", 48, 2, 2048},
            {"subgroup_workgroup128.spv", 128, 4, 4096},
        };
        for (const WG& c : cases) {
            aurora::LlvmCompileResult lr = llvm_compile(shader(c.file));
            CHECK(lr.result.ok, (std::string(c.file) + ": " +
                                 lr.result.error).c_str());
            if (!lr.result.ok) continue;
            CHECK(lr.result.local_size[0] == c.block,
                  (std::string(c.file) + " local size").c_str());
            std::vector<uint32_t> in(c.words, 0), out;
            uint64_t insns = 0;
            CHECK(run_words_kernel(lr.result, in, c.words, 1, &out, &insns,
                                   c.file),
                  "workgroup subgroup dispatch");
            int bad = 0;
            const uint32_t offs[11] = {0, 128, 256, 384, 512, 640, 768, 896,
                                       1024, 1152, 1280};
            for (uint32_t l = 0; l < c.block; ++l) {
                const uint32_t lid = l;
                const uint32_t warp = l / 32u;
                const uint32_t lane = l % 32u;
                const uint32_t active =
                    std::min<uint32_t>(32u, c.block - warp * 32u);
                uint32_t ballot = 0, warp_sum = 0, scan = 0;
                for (uint32_t x = 0; x < active; ++x) {
                    if ((x & 1u) == 0u) ballot |= (1u << x);
                    warp_sum += warp * 32u + x;
                    if (x <= lane) scan += warp * 32u + x;
                }
                const uint32_t expect[11] = {
                    lid, warp, lane, 32u, c.warps,
                    lane == 0 ? 1u : 0u, ballot, warp_sum,
                    active > 5u ? 1u : 0u, warp * 32u, scan,
                };
                for (int b = 0; b < 11; ++b) {
                    if (out[offs[b] + l] != expect[b]) {
                        if (bad < 8)
                            std::fprintf(stderr,
                                         "%s lid %u block %d: got %#x want "
                                         "%#x\n",
                                         c.file, l, b, out[offs[b] + l],
                                         expect[b]);
                        ++bad;
                    }
                }
            }
            CHECK(bad == 0,
                  (std::string(c.file) + " mismatches: " +
                   std::to_string(bad)).c_str());
            std::printf("  %s/LLVM: %zu AISA words, %llu instr, %u-thread "
                        "workgroup subgroups ok\n",
                        c.file, lr.result.code.size(),
                        static_cast<unsigned long long>(insns), c.block);
        }
    }

    // ---- VK_KHR_shader_subgroup_uniform_control_flow execution mode ------
    {
        const std::vector<uint8_t> mode_blob =
            aurora_spirv13_test::subgroup_uniform_control_flow_module(true,
                                                                      true);
        const std::vector<uint8_t> base_blob =
            aurora_spirv13_test::subgroup_uniform_control_flow_module(false,
                                                                      false);
        aurora::LlvmCompileResult mlr = aurora::compile_spirv_llvm(
            mode_blob.data(), mode_blob.size(), {});
        aurora::LlvmCompileResult blr = aurora::compile_spirv_llvm(
            base_blob.data(), base_blob.size(), {});
        CHECK(mlr.result.ok,
              ("subgroup uniform control flow: " + mlr.result.error).c_str());
        CHECK(blr.result.ok,
              ("baseline subgroup shader: " + blr.result.error).c_str());
        CHECK(mlr.result.ok &&
                  mlr.result.uses_subgroup_uniform_control_flow,
              "SubgroupUniformControlFlowKHR metadata recorded");
        CHECK(blr.result.ok &&
                  !blr.result.uses_subgroup_uniform_control_flow,
              "baseline shader has no uniform-control-flow requirement");
        CHECK(mlr.result.ok && blr.result.ok &&
                  mlr.result.code == blr.result.code,
              "SubgroupUniformControlFlowKHR preserves AISA words");
        const std::vector<uint8_t> noext_blob =
            aurora_spirv13_test::subgroup_uniform_control_flow_module(true,
                                                                      false);
        aurora::LlvmCompileResult nr = aurora::compile_spirv_llvm(
            noext_blob.data(), noext_blob.size(), {});
        CHECK(!nr.result.ok &&
                  nr.result.error.find(
                      "SPV_KHR_subgroup_uniform_control_flow") !=
                      std::string::npos,
              "SubgroupUniformControlFlowKHR without extension rejected");
    }

    // ---- VK_KHR_shader_maximal_reconvergence execution mode ----------------
    {
        const std::vector<uint8_t> mode_blob =
            aurora_spirv13_test::maximal_reconvergence_module(true, true);
        const std::vector<uint8_t> base_blob =
            aurora_spirv13_test::maximal_reconvergence_module(false, false);
        aurora::LlvmCompileResult mlr = aurora::compile_spirv_llvm(
            mode_blob.data(), mode_blob.size(), {});
        aurora::LlvmCompileResult blr = aurora::compile_spirv_llvm(
            base_blob.data(), base_blob.size(), {});
        CHECK(mlr.result.ok,
              ("maximal reconvergence: " + mlr.result.error).c_str());
        CHECK(blr.result.ok,
              ("baseline maximal-reconvergence shader: " +
               blr.result.error)
                  .c_str());
        CHECK(mlr.result.ok && mlr.result.uses_maximal_reconvergence,
              "MaximallyReconvergesKHR metadata recorded");
        CHECK(blr.result.ok && !blr.result.uses_maximal_reconvergence,
              "baseline shader has no maximal-reconvergence requirement");
        CHECK(mlr.result.ok && blr.result.ok &&
                  mlr.result.code == blr.result.code,
              "MaximallyReconvergesKHR preserves AISA words byte-identically");
        const std::vector<uint8_t> noext_blob =
            aurora_spirv13_test::maximal_reconvergence_module(true, false);
        aurora::LlvmCompileResult nr = aurora::compile_spirv_llvm(
            noext_blob.data(), noext_blob.size(), {});
        CHECK(!nr.result.ok &&
                  nr.result.error.find(
                      "SPV_KHR_maximal_reconvergence") !=
                      std::string::npos,
              "MaximallyReconvergesKHR without extension rejected");
    }

    // ---- negative subgroup cases stay loud -------------------------------
    {
        for (const auto& c : std::vector<std::pair<const char*, const char*>>{
                 {"subgroup_clustered.spv", "clustered"},
                 {"subgroup_bad_f64.spv", "Float64"},
                 {"subgroup_rotate_clustered_bad.spv", "ClusterSize"},
                 {"subgroup_rotate_dynamic_cluster.spv",
                  "compile-time constant"},
                 {"subgroup_rotate_bad_f64.spv", "Float64"},
                 {"subgroup_graphics.spv", "compute"}}) {
            const std::vector<uint8_t> blob = read_file(shader(c.first));
            CHECK(!blob.empty(), (std::string(c.first) + " present").c_str());
            if (blob.empty()) continue;
            aurora::LlvmCompileResult lr =
                aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
            CHECK(!lr.result.ok,
                  (std::string(c.first) + " must be rejected").c_str());
            CHECK(lr.result.error.find(c.second) != std::string::npos,
                  (std::string(c.first) + " diagnostic mentions " +
                   c.second).c_str());
        }
    }
}

// SPV_KHR_expect_assume: OpExpectKHR is an identity copy and OpAssumeTrueKHR
// is a no-op hint.  Both keep the AISA stream identical to the baseline and
// record the shaderExpectAssume capability requirement for pipeline gating.
void test_shader_expect_assume() {
    using aurora_spirv13_test::Module;
    using aurora_spirv13_test::kVersion13;
    const std::vector<uint8_t> pos =
        aurora_spirv13_test::shader_expect_assume_module(true, true, true);
    const std::vector<uint8_t> base =
        aurora_spirv13_test::shader_expect_assume_module(false, false, false);
    aurora::LlvmCompileResult plr =
        aurora::compile_spirv_llvm(pos.data(), pos.size(), {});
    aurora::LlvmCompileResult blr =
        aurora::compile_spirv_llvm(base.data(), base.size(), {});
    CHECK(plr.result.ok, ("expect/assume: " + plr.result.error).c_str());
    CHECK(blr.result.ok, ("baseline: " + blr.result.error).c_str());
    CHECK(plr.result.ok && plr.result.uses_shader_expect_assume,
          "ExpectAssumeKHR capability metadata recorded");
    CHECK(blr.result.ok && !blr.result.uses_shader_expect_assume,
          "baseline leaves shaderExpectAssume metadata clear");
    CHECK(plr.result.ok && blr.result.ok &&
              plr.result.code == blr.result.code,
          "expect/assume hints preserve AISA words");
    {
        const std::vector<uint8_t> vpos =
            aurora_spirv13_test::shader_expect_assume_vertex_module(
                true, true, true);
        const std::vector<uint8_t> vbase =
            aurora_spirv13_test::shader_expect_assume_vertex_module(
                false, false, false);
        aurora::LlvmCompileResult vpr =
            aurora::compile_spirv_llvm(vpos.data(), vpos.size(), {});
        aurora::LlvmCompileResult vbr =
            aurora::compile_spirv_llvm(vbase.data(), vbase.size(), {});
        CHECK(vpr.result.ok, ("vertex expect/assume: " +
                              vpr.result.error)
                                 .c_str());
        CHECK(vbr.result.ok, ("vertex baseline: " + vbr.result.error)
                                 .c_str());
        CHECK(vpr.result.ok && vpr.result.uses_shader_expect_assume,
              "vertex ExpectAssumeKHR metadata recorded");
        CHECK(vpr.result.ok && vbr.result.ok &&
                  vpr.result.code == vbr.result.code,
              "expect/assume hints preserve vertex AISA words");
    }
    {
        const std::vector<uint8_t> noext =
            aurora_spirv13_test::shader_expect_assume_module(true, true,
                                                             false);
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(noext.data(), noext.size(), {});
        CHECK(!r.result.ok &&
                  r.result.error.find("SPV_KHR_expect_assume") !=
                      std::string::npos,
              "expect/assume without extension rejected");
        const std::vector<uint8_t> nocap =
            aurora_spirv13_test::shader_expect_assume_module(true, false,
                                                             true);
        aurora::LlvmCompileResult c =
            aurora::compile_spirv_llvm(nocap.data(), nocap.size(), {});
        CHECK(!c.result.ok &&
                  c.result.error.find("ExpectAssumeKHR") !=
                      std::string::npos,
              "expect/assume without capability rejected");
    }
    // Invalid operand/type shapes stay loud through the LLVM pipeline.
    {
        Module m(kVersion13);
        m.ins(17, {1});
        m.ins(17, {5629});
        m.ins(10, Module::str_words("SPV_KHR_expect_assume"));
        m.ins(14, {0, 1});
        m.entry_point(5, 9, "main");
        m.ins(16, {9, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 1});
        m.ins(22, {4, 32});
        m.ins(43, {4, 5, 0x3F800000u});
        m.ins(54, {1, 9, 0, 2});
        m.ins(248, {6});
        m.ins(5631, {4, 7, 5, 5});  // float result type is invalid
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(10);
        const std::vector<uint8_t> bad_float = m.bytes();
        aurora::LlvmCompileResult r = aurora::compile_spirv_llvm(
            bad_float.data(), bad_float.size(), {});
        CHECK(!r.result.ok &&
                  r.result.error.find("scalar or vector of integer type or "
                                      "Boolean") != std::string::npos,
              "OpExpectKHR float result rejected by LLVM pipeline");
        Module b(kVersion13);
        b.ins(17, {1});
        b.ins(17, {5629});
        b.ins(10, Module::str_words("SPV_KHR_expect_assume"));
        b.ins(14, {0, 1});
        b.entry_point(5, 9, "main");
        b.ins(16, {9, 17, 1, 1, 1});
        b.ins(19, {1});
        b.ins(33, {2, 1});
        b.ins(54, {1, 9, 0, 2});
        b.ins(248, {6});
        b.ins(5630, {5});  // missing/undefined condition operand id
        b.ins(253, {});
        b.ins(56, {});
        b.set_bound(10);
        const std::vector<uint8_t> bad = b.bytes();
        aurora::LlvmCompileResult br =
            aurora::compile_spirv_llvm(bad.data(), bad.size(), {});
        CHECK(!br.result.ok &&
                  br.result.error.find("OpAssumeTrueKHR") !=
                      std::string::npos,
              "OpAssumeTrueKHR invalid condition rejected by LLVM pipeline");
    }
}


// SPV_KHR_relaxed_extended_instruction: forward-referencing non-semantic
// instructions are eliminated before LLVM translation, preserving the AISA
// stream and recording extension/feature metadata for pipeline gating.
void test_shader_relaxed_extended_instruction() {
    using aurora_spirv13_test::Module;
    using aurora_spirv13_test::kVersion13;
    const std::vector<uint8_t> pos =
        aurora_spirv13_test::shader_relaxed_extended_instruction_module();
    const std::vector<uint8_t> base =
        aurora_spirv13_test::shader_relaxed_extended_instruction_module(
            false, false, false);
    const std::vector<uint8_t> ext_only =
        aurora_spirv13_test::shader_relaxed_extended_instruction_module(
            false, true, true);
    aurora::LlvmCompileResult plr =
        aurora::compile_spirv_llvm(pos.data(), pos.size(), {});
    aurora::LlvmCompileResult blr =
        aurora::compile_spirv_llvm(base.data(), base.size(), {});
    aurora::LlvmCompileResult elr =
        aurora::compile_spirv_llvm(ext_only.data(), ext_only.size(), {});
    CHECK(plr.result.ok, ("relaxed LLVM: " + plr.result.error).c_str());
    CHECK(blr.result.ok, ("relaxed baseline LLVM: " + blr.result.error)
                             .c_str());
    CHECK(elr.result.ok, ("relaxed extension-only LLVM: " +
                          elr.result.error)
                             .c_str());
    CHECK(plr.result.ok &&
              plr.result.uses_shader_relaxed_extended_instruction &&
              plr.result.uses_shader_relaxed_extended_instruction_extension,
          "relaxed LLVM metadata records extension and feature");
    CHECK(blr.result.ok && !blr.result.uses_shader_relaxed_extended_instruction &&
              !blr.result.uses_shader_relaxed_extended_instruction_extension,
          "relaxed LLVM baseline leaves metadata clear");
    CHECK(elr.result.ok &&
              elr.result.uses_shader_relaxed_extended_instruction_extension &&
              !elr.result.uses_shader_relaxed_extended_instruction,
          "relaxed LLVM extension-only module metadata");
    CHECK(plr.result.ok && blr.result.ok &&
              plr.result.code == blr.result.code,
          "relaxed non-semantic instructions preserve LLVM-pipeline AISA");
    {
        const std::vector<uint8_t> noext =
            aurora_spirv13_test::shader_relaxed_extended_instruction_module(
                true, false, true);
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(noext.data(), noext.size(), {});
        CHECK(!r.result.ok &&
                  r.result.error.find("SPV_KHR_relaxed_extended_instruction") !=
                      std::string::npos,
              "relaxed opcode without extension rejected by LLVM pipeline");
        const std::vector<uint8_t> nons =
            aurora_spirv13_test::shader_relaxed_extended_instruction_module(
                true, true, false);
        aurora::LlvmCompileResult n =
            aurora::compile_spirv_llvm(nons.data(), nons.size(), {});
        CHECK(!n.result.ok &&
                  n.result.error.find("SPV_KHR_non_semantic_info") !=
                      std::string::npos,
              "relaxed extension without non-semantic extension rejected");
        Module bad(kVersion13);
        bad.ins(17, {1});
        bad.ins(10, Module::str_words("SPV_KHR_relaxed_extended_instruction"));
        bad.ins(10, Module::str_words("SPV_KHR_non_semantic_info"));
        std::vector<uint32_t> imp = {10};
        auto sw = Module::str_words("NonSemantic.Foo");
        imp.insert(imp.end(), sw.begin(), sw.end());
        bad.ins(11, imp);
        bad.ins(14, {0, 1});
        bad.entry_point(5, 13, "main");
        bad.ins(16, {13, 17, 1, 1, 1});
        bad.ins(19, {1});
        bad.ins(33, {2, 1});
        bad.ins(21, {3, 32, 0});
        bad.ins(43, {3, 5, 0});
        bad.ins(54, {1, 13, 0, 2});
        bad.ins(248, {14});
        bad.ins(4433, {1, 15, 10, 1, 5});
        bad.ins(128, {3, 17, 5, 5});
        bad.ins(253, {});
        bad.ins(56, {});
        bad.set_bound(18);
        const std::vector<uint8_t> bad_blob = bad.bytes();
        aurora::LlvmCompileResult br =
            aurora::compile_spirv_llvm(bad_blob.data(), bad_blob.size(), {});
        CHECK(!br.result.ok &&
                  br.result.error.find("forward reference") !=
                      std::string::npos,
              "relaxed opcode without forward reference rejected by LLVM "
              "pipeline");
    }
}

// SPV_EXT_replicated_composites: replicated constants, spec constants and
// runtime composite constructs lower through the LLVM pipeline with the same
// AISA as ordinary composite spelling and record extension/feature metadata.
void test_shader_replicated_composites() {
    using aurora_spirv13_test::Module;
    using aurora_spirv13_test::kVersion13;
    const std::vector<uint8_t> pos =
        aurora_spirv13_test::shader_replicated_composites_module(
            true, true, true);
    const std::vector<uint8_t> base =
        aurora_spirv13_test::shader_replicated_composites_module(
            false, false, false);
    const std::vector<uint8_t> ext_only =
        aurora_spirv13_test::shader_replicated_composites_module(
            false, false, true);
    aurora::LlvmCompileResult plr =
        aurora::compile_spirv_llvm(pos.data(), pos.size(), {});
    aurora::LlvmCompileResult blr =
        aurora::compile_spirv_llvm(base.data(), base.size(), {});
    aurora::LlvmCompileResult elr =
        aurora::compile_spirv_llvm(ext_only.data(), ext_only.size(), {});
    CHECK(plr.result.ok,
          ("replicated composites LLVM: " + plr.result.error).c_str());
    CHECK(blr.result.ok,
          ("replicated baseline LLVM: " + blr.result.error).c_str());
    CHECK(elr.result.ok,
          ("replicated extension-only LLVM: " + elr.result.error).c_str());
    CHECK(plr.result.ok && plr.result.uses_shader_replicated_composites &&
              plr.result.uses_shader_replicated_composites_extension,
          "replicated composites record capability and extension metadata");
    CHECK(blr.result.ok &&
              !blr.result.uses_shader_replicated_composites &&
              !blr.result.uses_shader_replicated_composites_extension,
          "replicated baseline leaves metadata clear");
    CHECK(elr.result.ok &&
              elr.result.uses_shader_replicated_composites_extension &&
              !elr.result.uses_shader_replicated_composites,
          "replicated extension-only module metadata");
    CHECK(plr.result.ok && blr.result.ok &&
              plr.result.code == blr.result.code,
          "replicated composites preserve LLVM-pipeline AISA words");
    {
        const std::vector<uint8_t> frag =
            aurora_spirv13_test::shader_replicated_composites_fragment_module();
        aurora::LlvmCompileResult fr =
            aurora::compile_spirv_llvm(frag.data(), frag.size(), {});
        CHECK(fr.result.ok, ("replicated fragment LLVM: " +
                             fr.result.error)
                                .c_str());
        CHECK(fr.result.ok &&
                  fr.result.uses_shader_replicated_composites &&
                  fr.result.uses_shader_replicated_composites_extension &&
                  fr.result.graphics.stage ==
                      aurora::GraphicsInfo::Fragment,
              "replicated fragment shader metadata through LLVM pipeline");
    }
    {
        const std::vector<uint8_t> noext =
            aurora_spirv13_test::shader_replicated_composites_module(
                true, true, false);
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(noext.data(), noext.size(), {});
        CHECK(!r.result.ok &&
                  r.result.error.find("SPV_EXT_replicated_composites") !=
                      std::string::npos,
              "replicated capability without extension rejected");
        const std::vector<uint8_t> nocap =
            aurora_spirv13_test::shader_replicated_composites_module(
                true, false, true);
        aurora::LlvmCompileResult c =
            aurora::compile_spirv_llvm(nocap.data(), nocap.size(), {});
        CHECK(!c.result.ok &&
                  c.result.error.find("ReplicatedCompositesEXT") !=
                      std::string::npos,
              "replicated instructions without capability rejected");
    }
    // Invalid Result Type / Value shapes stay loud through the LLVM pipeline.
    {
        Module m(kVersion13);
        m.ins(17, {1});
        m.ins(17, {6024});
        m.ins(10, Module::str_words("SPV_EXT_replicated_composites"));
        m.ins(14, {0, 1});
        m.entry_point(5, 20, "main");
        m.ins(16, {20, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(22, {4, 32});
        m.ins(43, {3, 5, 9});
        m.ins(50, {3, 6, 9});
        m.ins(30, {7, 3, 4});  // heterogeneous struct
        m.ins(4461, {7, 8, 5});
        m.ins(54, {1, 20, 0, 2});
        m.ins(248, {21});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(22);
        const std::vector<uint8_t> blob = m.bytes();
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!r.result.ok &&
                  r.result.error.find("homogeneous composite") !=
                      std::string::npos,
              "heterogeneous replicated struct rejected by LLVM pipeline");
    }
    {
        Module m(kVersion13);
        m.ins(17, {1});
        m.ins(17, {6024});
        m.ins(10, Module::str_words("SPV_EXT_replicated_composites"));
        m.ins(14, {0, 1});
        m.entry_point(5, 20, "main");
        m.ins(16, {20, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(23, {4, 3, 4});
        m.ins(50, {3, 5, 7});
        m.ins(4461, {4, 6, 5});  // plain constant from spec constant
        m.ins(54, {1, 20, 0, 2});
        m.ins(248, {21});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(22);
        const std::vector<uint8_t> blob = m.bytes();
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!r.result.ok &&
                  r.result.error.find("non-specialization") !=
                      std::string::npos,
              "plain replicated constant with spec Value rejected");
    }
}

// SPV_KHR_workgroup_memory_explicit_layout: explicit Workgroup Block layout
// with Offset/ArrayStride, scalar-alignment feature, aliasing shared storage
// and negative validation through the LLVM compiler pipeline.

// SPV_KHR_float_controls2 through the LLVM pipeline: metadata, AISA
// invariance against the baseline, and representative validation negatives.
void test_shader_float_controls2() {
    using aurora_spirv13_test::FloatControls2ProbeOptions;
    const std::vector<uint8_t> pos =
        aurora_spirv13_test::shader_float_controls2_module();
    const std::vector<uint8_t> base =
        aurora_spirv13_test::shader_float_controls2_module(
            false, false, false, false);
    const std::vector<uint8_t> ext_only =
        aurora_spirv13_test::shader_float_controls2_module(
            false, true, false, false);
    aurora::LlvmCompileResult plr =
        aurora::compile_spirv_llvm(pos.data(), pos.size(), {});
    aurora::LlvmCompileResult blr =
        aurora::compile_spirv_llvm(base.data(), base.size(), {});
    aurora::LlvmCompileResult elr =
        aurora::compile_spirv_llvm(ext_only.data(), ext_only.size(), {});
    CHECK(plr.result.ok, ("float-controls2 LLVM: " + plr.result.error)
                             .c_str());
    CHECK(blr.result.ok, ("float-controls2 baseline LLVM: " +
                          blr.result.error)
                             .c_str());
    CHECK(elr.result.ok, ("float-controls2 extension-only LLVM: " +
                          elr.result.error)
                             .c_str());
    CHECK(plr.result.ok && plr.result.uses_shader_float_controls2 &&
              plr.result.uses_shader_float_controls2_extension,
          "float-controls2 LLVM metadata records extension and feature");
    CHECK(blr.result.ok && !blr.result.uses_shader_float_controls2 &&
              !blr.result.uses_shader_float_controls2_extension,
          "float-controls2 LLVM baseline metadata clear");
    CHECK(elr.result.ok &&
              elr.result.uses_shader_float_controls2_extension &&
              !elr.result.uses_shader_float_controls2,
          "float-controls2 LLVM extension-only metadata");
    CHECK(plr.result.ok && blr.result.ok &&
              plr.result.code == blr.result.code,
          "float-controls2 mode/decorations preserve LLVM-pipeline AISA");

    const auto check_probe = [&](const FloatControls2ProbeOptions& o,
                                 bool want_ok, const char* needle,
                                 const char* name) {
        const std::vector<uint8_t> blob =
            aurora_spirv13_test::shader_float_controls2_probe(o);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        if (want_ok) {
            CHECK(lr.result.ok, (std::string(name) + ": " +
                                 lr.result.error)
                                    .c_str());
        } else {
            CHECK(!lr.result.ok, name);
            if (!lr.result.ok)
                CHECK(lr.result.error.find(needle) != std::string::npos,
                      (std::string(name) + " error '" + lr.result.error +
                       "' must mention " + needle)
                          .c_str());
        }
    };
    {
        FloatControls2ProbeOptions o;
        o.with_default_mode = false;
        o.with_decoration = false;
        check_probe(o, true, "", "declaration-only probe compiles via LLVM");
        o = {};
        o.default_target = 1;
        check_probe(o, false, "scalar",
                    "vector FPFastMathDefault target rejected via LLVM");
        o = {};
        o.mode_opcode = 50;
        check_probe(o, false, "specialization",
                    "spec-constant FPFastMathDefault mode rejected via LLVM");
        o = {};
        o.duplicate_default_mode = true;
        check_probe(o, false, "more than once",
                    "duplicate FPFastMathDefault target rejected via LLVM");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0u;
        o.no_contraction_on_body = true;
        check_probe(o, false, "NoContraction",
                    "FPFastMathMode+NoContraction rejected via LLVM");
        o = {};
        o.with_unreachable_function = true;
        o.unreachable_fast = true;
        o.unreachable_no_contraction = true;
        o.with_decoration = false;
        check_probe(o, true, "",
                    "unreachable Fast/NoContraction with default ok via LLVM");
    }
    {
        const auto missing_cap =
            aurora_spirv13_test::shader_float_controls2_module(
                false, true, true, false);
        aurora::LlvmCompileResult r = aurora::compile_spirv_llvm(
            missing_cap.data(), missing_cap.size(), {});
        CHECK(!r.result.ok &&
                  r.result.error.find("FloatControls2") !=
                      std::string::npos,
              "FPFastMathDefault without capability rejected via LLVM");
        const auto bad_mask =
            aurora_spirv13_test::shader_float_controls2_module(
                true, true, true, false, 0u, 0x40000u);
        r = aurora::compile_spirv_llvm(bad_mask.data(), bad_mask.size(), {});
        CHECK(!r.result.ok &&
                  r.result.error.find("AllowTransform") != std::string::npos,
              "AllowTransform mask rejected via LLVM");
    }
    std::printf("  shader_float_controls2/LLVM: metadata, AISA parity and "
                "validation negatives ok\n");
}

// SPV_KHR_workgroup_memory_explicit_layout: explicit Workgroup Block layout
// with Offset/ArrayStride, scalar-alignment feature, aliasing shared storage
// and negative validation through the LLVM compiler pipeline.

void test_workgroup_memory_explicit_layout() {
    using aurora_spirv13_test::Module;
    using aurora_spirv13_test::kVersion14;
    auto words_from = [](const aurora::LlvmCompileResult& lr,
                         std::vector<uint32_t>* words,
                         uint64_t* insns) -> bool {
        if (!lr.result.ok || lr.result.bindings.size() != 1) return false;
        std::vector<uint8_t> in(64, 0), out;
        if (!run_buffer_kernel(lr.result, in, &out, insns, 1)) return false;
        words->resize(6, 0);
        for (size_t i = 0; i < words->size(); ++i)
            std::memcpy(&(*words)[i], out.data() + 4 * i, 4);
        return true;
    };

    const std::vector<uint8_t> base =
        aurora_spirv13_test::workgroup_explicit_layout_module();
    aurora::LlvmCompileResult blr =
        aurora::compile_spirv_llvm(base.data(), base.size(), {});
    CHECK(blr.result.ok, ("workgroup explicit: " + blr.result.error)
                             .c_str());
    if (blr.result.ok) {
        CHECK(blr.result.smem_bytes == 32,
              "workgroup explicit Block allocation size 32");
        CHECK(blr.result.uses_workgroup_memory_explicit_layout &&
                  blr.result.uses_workgroup_memory_explicit_layout_extension,
              "workgroup explicit metadata recorded");
        CHECK(!blr.result.uses_workgroup_memory_explicit_layout_scalar_block_layout,
              "base layout metadata does not claim scalar feature");
        CHECK(blr.spirv_ir.find("@aurora.shared") != std::string::npos,
              "workgroup explicit Block lowers to @aurora.shared");
        std::vector<uint32_t> w;
        uint64_t insns = 0;
        CHECK(words_from(blr, &w, &insns),
              "workgroup explicit RefBackend dispatch");
        CHECK(w[0] == 11 && w[1] == 22 && w[2] == 33 && w[3] == 44 &&
                  w[4] == 55,
              "workgroup explicit Offset/ArrayStride execution exact");
        std::printf("  workgroup_explicit_layout/LLVM: %zu AISA words, "
                    "offset/stride exact\n",
                    blr.result.code.size());
    }

    const std::vector<uint8_t> alias =
        aurora_spirv13_test::workgroup_explicit_layout_alias_module();
    aurora::LlvmCompileResult alr =
        aurora::compile_spirv_llvm(alias.data(), alias.size(), {});
    CHECK(alr.result.ok, ("workgroup explicit alias: " + alr.result.error)
                             .c_str());
    if (alr.result.ok) {
        CHECK(alr.result.smem_bytes == 16,
              "Aliased Workgroup Blocks share max-size allocation");
        std::vector<uint32_t> w;
        CHECK(words_from(alr, &w, nullptr),
              "workgroup explicit alias dispatch");
        CHECK(w[0] == 10 && w[1] == 30,
              "Aliased Workgroup Block views execute over shared storage");
    }

    const std::vector<uint8_t> scalar =
        aurora_spirv13_test::workgroup_explicit_layout_scalar_module();
    aurora::LlvmCompileResult soff =
        aurora::compile_spirv_llvm(scalar.data(), scalar.size(), {});
    CHECK(!soff.result.ok,
          "scalar Workgroup Block rejected without scalar feature");
    CHECK(soff.result.error.find(
              "workgroupMemoryExplicitLayoutScalarBlockLayout") !=
              std::string::npos,
          "scalar Workgroup rejection names missing feature");
    aurora::CompileOptions sopts;
    sopts.workgroup_memory_explicit_layout_scalar_block_layout = true;
    aurora::LlvmCompileResult slr =
        aurora::compile_spirv_llvm(scalar.data(), scalar.size(), sopts);
    CHECK(slr.result.ok, ("workgroup scalar: " + slr.result.error).c_str());
    if (slr.result.ok) {
        CHECK(slr.result.smem_bytes == 24,
              "scalar Workgroup Block allocation size 24");
        CHECK(slr.result
                  .uses_workgroup_memory_explicit_layout_scalar_block_layout,
              "scalar Workgroup layout metadata recorded");
        std::vector<uint32_t> w;
        CHECK(words_from(slr, &w, nullptr),
              "workgroup scalar RefBackend dispatch");
        CHECK(w[0] == 100 && w[1] == 44 && w[2] == 55 && w[3] == 66 &&
                  w[4] == 77 && w[5] == 88,
              "scalar Workgroup aligned vectors exact");
    }

    // Negative SPIR-V forms stay loud through the LLVM pipeline.
    {
        Module m(kVersion14);
        m.ins(17, {1});
        m.ins(17, {39});  // Int8
        m.ins(17, {4428});
        m.ins(10, Module::str_words(
                      "SPV_KHR_workgroup_memory_explicit_layout"));
        m.ins(14, {0, 1});
        m.entry_point(5, 9, "main", {8});
        m.ins(16, {9, 17, 1, 1, 1});
        m.ins(71, {5, 2});        // struct Block
        m.ins(72, {5, 0, 35, 0});  // Offset 0
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 8, 1});     // int8
        m.ins(30, {5, 3});
        m.ins(32, {6, 4, 5});     // ptr Workgroup struct
        m.ins(59, {6, 8, 4});     // var
        m.ins(54, {1, 9, 0, 2});
        m.ins(248, {10});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(11);
        const std::vector<uint8_t> bad = m.bytes();
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(bad.data(), bad.size(), {});
        CHECK(!r.result.ok,
              "8-bit Workgroup Block member rejected by LLVM pipeline");
        CHECK(r.result.error.find(
                  "workgroupMemoryExplicitLayout8BitAccess") !=
                  std::string::npos,
              "8-bit Workgroup rejection names missing feature");
    }
    {
        Module m(kVersion14);
        m.ins(17, {1});
        m.ins(17, {4428});
        m.ins(10, Module::str_words(
                      "SPV_KHR_workgroup_memory_explicit_layout"));
        m.ins(14, {0, 1});
        m.entry_point(5, 9, "main", {8});
        m.ins(16, {9, 17, 1, 1, 1});
        m.ins(71, {5, 2});        // Block
        m.ins(72, {5, 0, 35, 0});  // Offset 0
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(29, {4, 3});        // RuntimeArray
        m.ins(71, {4, 6, 4});     // ArrayStride 4
        m.ins(30, {5, 4});
        m.ins(32, {6, 4, 5});
        m.ins(59, {6, 8, 4});
        m.ins(54, {1, 9, 0, 2});
        m.ins(248, {10});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(11);
        const std::vector<uint8_t> bad = m.bytes();
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(bad.data(), bad.size(), {});
        CHECK(!r.result.ok,
              "runtime array Workgroup Block member rejected");
        CHECK(r.result.error.find("runtime array") != std::string::npos,
              "runtime array Workgroup diagnostic");
    }
}

void test_int16_breadth() {
    const std::vector<uint8_t> blob = read_file(shader("int16_ops.spv"));
    CHECK(!blob.empty(), "int16_ops.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("int16_ops.before.ll", lr.spirv_ir);
    maybe_dump("int16_ops.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("int16_ops: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.uses_int8_capability,
          "int16_ops records Int8 capability for shaderInt8 pipeline gating");
    CHECK(lr.result.bindings.size() == 2, "int16_ops bindings");
    aurora::Memory mem;
    std::string err;
    const uint64_t in = mem.allocate(128, 16, &err);
    const uint64_t out = mem.allocate(1024, 16, &err);
    CHECK(in && out, "int16_ops allocations");
    if (!in || !out) return;
    std::vector<uint8_t> in_bytes(128, 0);
    int16_t a[32], b[32];
    for (int i = 0; i < 32; ++i) {
        a[i] = static_cast<int16_t>((i * 4321 - 16000) ^ (i << 9));
        b[i] = static_cast<int16_t>(i * -987 - 12345 + i * i * 17);
        std::memcpy(in_bytes.data() + 2 * i, &a[i], 2);
        std::memcpy(in_bytes.data() + 64 + 2 * i, &b[i], 2);
    }
    CHECK(mem.write(in, in_bytes.data(), in_bytes.size(), &err),
          "int16_ops input write");
    aurora::Kernel k =
        make_kernel(lr.result, 1, {{{0, 0}, in}, {{0, 1}, out}}, {});
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, ("int16_ops dispatch: " + r.fault.message).c_str());
    if (!r.ok) return;
    std::vector<uint8_t> got(1024, 0);
    CHECK(mem.read(out, got.data(), got.size(), &err), "int16_ops read");
    auto rd16 = [&](uint32_t off) -> int16_t {
        int16_t v = 0;
        std::memcpy(&v, got.data() + off, 2);
        return v;
    };
    auto rdu16 = [&](uint32_t off) -> uint16_t {
        uint16_t v = 0;
        std::memcpy(&v, got.data() + off, 2);
        return v;
    };
    auto rd32 = [&](uint32_t off) -> int32_t {
        int32_t v = 0;
        std::memcpy(&v, got.data() + off, 4);
        return v;
    };
    auto rd8 = [&](uint32_t off) -> int8_t {
        return static_cast<int8_t>(got[off]);
    };
    uint32_t bad = 0;
    for (int i = 0; i < 32; ++i) {
        const int32_t ai = a[i], bi = b[i];
        const int16_t sum = static_cast<int16_t>(ai + bi);
        const int16_t dif = static_cast<int16_t>(ai - bi);
        const int16_t mul = static_cast<int16_t>(ai * bi);
        const int16_t asr = static_cast<int16_t>(ai >> 3);
        const uint16_t lsr = static_cast<uint16_t>(
            (static_cast<uint32_t>(static_cast<uint16_t>(ai)) +
             static_cast<uint32_t>(static_cast<uint16_t>(bi))) &
            0xffffu) >> 2;
        const int32_t wide_s = ai;
        const int32_t wide_u =
            static_cast<int32_t>(static_cast<uint16_t>(ai)) -
            static_cast<int32_t>(static_cast<uint16_t>(bi));
        const int8_t sum8 = static_cast<int8_t>(
            static_cast<int8_t>(ai) + static_cast<int8_t>(bi));
        const uint8_t sumu8 = static_cast<uint8_t>(
            static_cast<uint8_t>(static_cast<uint16_t>(ai)) +
            static_cast<uint8_t>(static_cast<uint16_t>(bi)));
        if (rd16(0 + 2 * i) != sum || rd16(64 + 2 * i) != dif ||
            rd16(128 + 2 * i) != mul || rd16(192 + 2 * i) != asr ||
            rdu16(256 + 2 * i) != lsr ||
            rd32(320 + 4 * i) != wide_s ||
            rd32(448 + 4 * i) != wide_u ||
            rd8(576 + i) != sum8 || static_cast<uint8_t>(got[608 + i]) != sumu8) {
            if (bad < 4)
                std::fprintf(stderr,
                             "int16 lane %d a=%d b=%d got sum=%d dif=%d mul=%d "
                             "asr=%d lsr=%u ws=%d wu=%d s8=%d u8=%u\n",
                             i, ai, bi, rd16(2 * i), rd16(64 + 2 * i),
                             rd16(128 + 2 * i), rd16(192 + 2 * i),
                             rdu16(256 + 2 * i), rd32(320 + 4 * i),
                             rd32(448 + 4 * i), static_cast<int>(rd8(576 + i)),
                             static_cast<unsigned>(static_cast<uint8_t>(got[608 + i])));
            ++bad;
        }
    }
    CHECK(bad == 0, "int16_ops 16/8-bit arithmetic and conversions exact");
    {
        const std::vector<uint8_t> bad_blob =
            read_file(shader("subgroup_bad_i16.spv"));
        CHECK(!bad_blob.empty(), "subgroup_bad_i16.spv present");
        if (!bad_blob.empty()) {
            aurora::LlvmCompileResult br =
                aurora::compile_spirv_llvm(bad_blob.data(), bad_blob.size(),
                                           {});
            CHECK(br.result.ok && !br.result.code.empty(),
                  "bounded 16-bit subgroup reduction lowered");
            CHECK(br.result.code.size() > 1,
                  "16-bit subgroup reduction emits AISA words");
        }
    }
    // Vulkan VUID-RuntimeSpirv-None-10980 unconditionally forbids 8-bit
    // integer elements in Input/Output storage classes.  The compiler rejects
    // every 8-bit stage interface form even with Int8 declared, while a legal
    // Int8 capability module records the shaderInt8 gating metadata.
    {
        auto compile_bytes = [](const std::vector<uint8_t>& b) {
            return aurora::compile_spirv_llvm(b.data(), b.size(), {});
        };
        struct I8Case {
            const char* label;
            std::vector<uint8_t> module;
        };
        const I8Case cases[] = {
            {"8-bit vertex output",
             aurora_spirv13_test::graphics_8bit_interface_module(
                 false, true, true, 1, true, 0)},
            {"8-bit vertex input",
             aurora_spirv13_test::graphics_8bit_interface_module(
                 false, false, false, 3, true, 0)},
            {"8-bit fragment input",
             aurora_spirv13_test::graphics_8bit_interface_module(
                 true, false, true, 4, false, 0)},
            {"8-bit fragment output",
             aurora_spirv13_test::graphics_8bit_interface_module(
                 true, true, false, 2, true, 0)},
            {"8-bit interface array",
             aurora_spirv13_test::graphics_8bit_interface_module(
                 true, false, true, 1, true, 1)},
            {"8-bit interface block",
             aurora_spirv13_test::graphics_8bit_interface_module(
                 true, false, false, 1, true, 2)},
            {"8-bit fragment builtin",
             aurora_spirv13_test::graphics_8bit_interface_module(
                 true, false, true, 4, true, 3)},
        };
        for (const I8Case& c : cases) {
            const aurora::LlvmCompileResult r = compile_bytes(c.module);
            CHECK(!r.result.ok,
                  (std::string(c.label) + " rejected").c_str());
            CHECK(r.result.error.find("VUID-RuntimeSpirv-None-10980") !=
                      std::string::npos,
                  (std::string(c.label) + " VUID diagnostic: " +
                   r.result.error)
                      .c_str());
            CHECK(r.result.error.find("Int8") != std::string::npos &&
                      r.result.error.find("8-bit") != std::string::npos,
                  (std::string(c.label) + " 8-bit/Int8 diagnostic: " +
                   r.result.error)
                      .c_str());
        }
        {
            const std::vector<uint8_t> mod =
                aurora_spirv13_test::minimal_vertex_module(true);
            const aurora::LlvmCompileResult r = compile_bytes(mod);
            CHECK(r.result.ok,
                  ("Int8 vertex module: " + r.result.error).c_str());
            if (r.result.ok)
                CHECK(r.result.uses_int8_capability,
                      "Int8 capability metadata recorded");
            const std::vector<uint8_t> mod_no =
                aurora_spirv13_test::minimal_vertex_module(false);
            const aurora::LlvmCompileResult rn = compile_bytes(mod_no);
            CHECK(rn.result.ok,
                  ("non-Int8 vertex module: " + rn.result.error).c_str());
            if (rn.result.ok)
                CHECK(!rn.result.uses_int8_capability,
                      "non-Int8 capability metadata clear");
        }
    }
    std::printf("  int16_ops/LLVM: %zu AISA words, directed 32-lane "
                "16/8-bit matrix exact, 8-bit stage I/O rejected\n",
                lr.result.code.size());
}

void test_storage16_u16_signed_compare() {
    const std::vector<uint8_t> blob =
        read_file(shader("storage16_u16_scmp.comp.spv"));
    CHECK(!blob.empty(), "storage16_u16_scmp.comp.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(lr.result.ok,
          ("storage16_u16_scmp: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    aurora::Memory mem;
    std::string err;
    const uint64_t in = mem.allocate(4096, 16, &err);
    const uint64_t out = mem.allocate(4096, 16, &err);
    CHECK(in && out, "storage16_u16_scmp allocations");
    if (!in || !out) return;
    const std::pair<uint16_t, uint16_t> edge[] = {
        {0x8000u, 0x7fffu}, {0x7fffu, 0x8000u}, {0xffffu, 0x8001u},
        {0x8000u, 0x8000u}, {0x0005u, 0x0005u}, {0xfffeu, 0xffffu},
        {0x1234u, 0xf000u}, {0x0001u, 0xffffu},
    };
    uint16_t xv[32], yv[32];
    std::vector<uint8_t> in_bytes(4096, 0);
    for (uint32_t i = 0; i < 32; ++i) {
        if (i < 8) {
            xv[i] = edge[i].first;
            yv[i] = edge[i].second;
        } else {
            xv[i] = static_cast<uint16_t>(i * 7919u + 0x8000u);
            yv[i] = static_cast<uint16_t>(i * 104729u + 0x7fffu);
        }
        std::memcpy(in_bytes.data() + 2 * i, &xv[i], 2);
        std::memcpy(in_bytes.data() + 64 + 2 * i, &yv[i], 2);
    }
    CHECK(mem.write(in, in_bytes.data(), in_bytes.size(), &err),
          "storage16_u16_scmp input write");
    aurora::Kernel k =
        make_kernel(lr.result, 1, {{{0, 0}, in}, {{0, 1}, out}}, {});
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, ("storage16_u16_scmp dispatch: " + r.fault.message).c_str());
    if (!r.ok) return;
    std::vector<uint8_t> got(4096, 0);
    CHECK(mem.read(out, got.data(), got.size(), &err),
          "storage16_u16_scmp read");
    int bad = 0;
    for (uint32_t i = 0; i < 32; ++i) {
        const int32_t x = static_cast<int16_t>(xv[i]);
        const int32_t y = static_cast<int16_t>(yv[i]);
        const int32_t want = (x > y ? 1 : 0) | (x >= y ? 2 : 0) |
                             (x < y ? 4 : 0) | (x <= y ? 8 : 0);
        int32_t v = -1;
        std::memcpy(&v, got.data() + 4 * i, 4);
        if (v != want) ++bad;
    }
    CHECK(bad == 0,
          "storage16_u16_scmp signed predicates on uint16_t exact");
    std::printf("  storage16_u16_scmp/LLVM: %zu AISA words, signed "
                "comparisons on uint16_t exact\n",
                lr.result.code.size());
}

void test_storage16_switch_phi() {
    const std::vector<uint8_t> blob =
        read_file(shader("storage16_switch.comp.spv"));
    CHECK(!blob.empty(), "storage16_switch.comp.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(lr.result.ok,
          ("storage16_switch: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    aurora::Memory mem;
    std::string err;
    const uint64_t in = mem.allocate(4096, 16, &err);
    const uint64_t out = mem.allocate(4096, 16, &err);
    CHECK(in && out, "storage16_switch allocations");
    if (!in || !out) return;
    const int16_t v[10] = {-3221, 3210, 19597, 5, -7,
                           10,    100, 110,   120, 32767};
    const int16_t e[10] = {100, 110, 120, 10, 11,
                           10,  10,  10,  10, 10};
    std::vector<uint8_t> in_bytes(4096, 0);
    for (int k = 0; k < 10; ++k) {
        std::memcpy(in_bytes.data() + 2 * k, &v[k], 2);
        std::memcpy(in_bytes.data() + 20 + 2 * k, &e[k], 2);
    }
    CHECK(mem.write(in, in_bytes.data(), in_bytes.size(), &err),
          "storage16_switch input write");
    aurora::Kernel k =
        make_kernel(lr.result, 1, {{{0, 0}, in}, {{0, 1}, out}}, {});
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, ("storage16_switch dispatch: " + r.fault.message).c_str());
    if (!r.ok) return;
    std::vector<uint8_t> got(4096, 0);
    CHECK(mem.read(out, got.data(), got.size(), &err),
          "storage16_switch read");
    int bad = 0;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        int32_t count = -1;
        std::memcpy(&count, got.data() + 4 * lane, 4);
        if (count != 1) ++bad;
    }
    CHECK(bad == 0,
          "storage16_switch out-of-order loop-latch block preserves phi");
    std::printf("  storage16_switch/LLVM: %zu AISA words, out-of-order "
                "switch default leaf exact\n",
                lr.result.code.size());
}

void test_storage16_type_ext() {
    const std::vector<uint8_t> blob =
        read_file(shader("storage16_type_ext.comp.spv"));
    CHECK(!blob.empty(), "storage16_type_ext.comp.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(lr.result.ok,
          ("storage16_type_ext: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.bindings.size() == 2,
          "storage16_type_ext two bindings");
    aurora::Memory mem;
    std::string err;
    const uint64_t in = mem.allocate(640, 16, &err);
    const uint64_t out = mem.allocate(1536, 16, &err);
    CHECK(in && out, "storage16_type_ext allocations");
    if (!in || !out) return;
    std::vector<uint8_t> in_bytes(640, 0);
    std::vector<int16_t> av(32), bv(32);
    const int16_t bvals[10] = {-7, -3, -1, 1, 2, 5, 13, 100, 32767, 17};
    for (int i = 0; i < 32; ++i) {
        const int32_t v[4] = {
            i * 100003 - 700001,
            -(i * 7919 + 30000),
            0x7fff0000 + i * 3,
            0xffff8000 - i * 5,
        };
        for (int c = 0; c < 4; ++c)
            std::memcpy(in_bytes.data() + 16 * i + 4 * c, &v[c], 4);
        av[i] = static_cast<int16_t>(
            (i * 4321 - 16000) ^ (i << 9));
        if (i == 0) av[i] = -32768;
        bv[i] = bvals[i % 10];
        if (i == 1) av[i] = bv[i];
        std::memcpy(in_bytes.data() + 512 + 2 * i, &av[i], 2);
        std::memcpy(in_bytes.data() + 576 + 2 * i, &bv[i], 2);
    }
    CHECK(mem.write(in, in_bytes.data(), in_bytes.size(), &err),
          "storage16_type_ext input write");
    aurora::Kernel k =
        make_kernel(lr.result, 1, {{{0, 0}, in}, {{0, 1}, out}}, {});
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, ("storage16_type_ext dispatch: " + r.fault.message).c_str());
    if (!r.ok) return;
    std::vector<uint8_t> got(1536, 0);
    CHECK(mem.read(out, got.data(), 1536, &err),
          "storage16_type_ext read");
    auto rd32 = [&](uint32_t off) -> int32_t {
        int32_t v = 0;
        std::memcpy(&v, got.data() + off, 4);
        return v;
    };
    auto rd16 = [&](uint32_t off) -> int16_t {
        int16_t v = 0;
        std::memcpy(&v, got.data() + off, 2);
        return v;
    };
    uint32_t bad = 0;
    for (int i = 0; i < 32; ++i) {
        const int32_t x = av[i], y = bv[i];
        int32_t smod = x % y;
        if (smod != 0 && ((smod < 0) != (y < 0))) smod += y;
        const int32_t want_hv[4] = {
            static_cast<int16_t>(static_cast<uint16_t>(i * 100003 - 700001)),
            static_cast<int16_t>(static_cast<uint16_t>(-(i * 7919 + 30000))),
            static_cast<int16_t>(static_cast<uint16_t>(0x7fff0000 + i * 3)),
            static_cast<int16_t>(static_cast<uint16_t>(0xffff8000 - i * 5)),
        };
        const int32_t want[11] = {
            static_cast<int16_t>(x / y),
            static_cast<int16_t>(smod),
            0,
            x == y ? 1 : 0,
            static_cast<int16_t>(static_cast<uint16_t>(x) << 3),
            static_cast<int16_t>(static_cast<uint16_t>(x) >> 3),
            static_cast<int16_t>(x < -100 ? -100 : (x > 100 ? 100 : x)),
            static_cast<int16_t>(x < y ? x : y),
            static_cast<int16_t>(x > y ? x : y),
            x < 0 ? -1 : (x > 0 ? 1 : 0),
        };
        for (int c = 0; c < 4; ++c) {
            if (rd16(8 * i + 2 * c) != want_hv[c]) {
                if (bad < 4)
                    std::fprintf(stderr,
                                 "storage16_type_ext lane %d hv[%d] got %d "
                                 "want %d\n",
                                 i, c, rd16(8 * i + 2 * c), want_hv[c]);
                ++bad;
            }
        }
        const uint32_t offs[10] = {256, 384, 512, 640, 768,
                                   896, 1024, 1152, 1280, 1408};
        for (int j = 0; j < 10; ++j) {
            if (rd32(offs[j] + 4 * i) != want[j]) {
                if (bad < 4)
                    std::fprintf(stderr,
                                 "storage16_type_ext lane %d field %d got "
                                 "%d want %d\n",
                                 i, j, rd32(offs[j] + 4 * i), want[j]);
                ++bad;
            }
        }
    }
    CHECK(bad == 0,
          "storage16_type_ext vector conv/div/mod/UConvert/shift/clamp exact");
    {
        const std::vector<uint8_t> bad_v = read_file(
            shader("io16_bad_vertex_in.vert.spv"));
        const std::vector<uint8_t> bad_f = read_file(
            shader("io16_bad_frag_out.frag.spv"));
        CHECK(!bad_v.empty() && !bad_f.empty(),
              "io16 negative shaders present");
        if (!bad_v.empty()) {
            aurora::LlvmCompileResult br = aurora::compile_spirv_llvm(
                bad_v.data(), bad_v.size(), {});
            CHECK(!br.result.ok &&
                      br.result.error.find("16-bit matrix or array") !=
                          std::string::npos,
                  "16-bit vertex input matrix rejected");
        }
        if (!bad_f.empty()) {
            aurora::LlvmCompileResult br = aurora::compile_spirv_llvm(
                bad_f.data(), bad_f.size(), {});
            CHECK(!br.result.ok &&
                      br.result.error.find("16-bit matrix or array") !=
                          std::string::npos,
                  "16-bit fragment output array rejected");
        }
    }
    std::printf("  storage16_type_ext/LLVM: %zu AISA words, vector "
                "conversion/i16 div-mod/shift/clamp exact\n",
                lr.result.code.size());
}

void test_sparse_layout() {
    const std::vector<uint8_t> blob = read_file(shader("vecadd.spv"));
    if (blob.empty()) return;
    aurora::CompileOptions opts;
    opts.binding_offsets[{0, 0}] = 0x100;
    opts.binding_offsets[{0, 1}] = 0x120;
    opts.binding_offsets[{0, 2}] = 0x140;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), opts);
    CHECK(lr.result.ok, lr.result.error.c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.bindings.size() == 3, "sparse binding count");
    for (const auto& slot : lr.result.bindings) {
        const uint32_t expect = slot.binding == 0 ? 0x100
                                : slot.binding == 1 ? 0x120
                                                     : 0x140;
        CHECK(slot.const_bank_offset == expect, "sparse layout slot");
    }
}

void test_storage_images() {
    // ---- the copy kernel: read one image, write another + QuerySize ----
    aurora::LlvmCompileResult lr = llvm_compile(shader("storage_image.spv"));
    CHECK(lr.result.ok, ("storage_image.spv: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.bindings.size() == 2, "storage image has two bindings");
    for (size_t i = 0; i < lr.result.bindings.size() && i < 2; ++i) {
        CHECK(lr.result.bindings[i].kind ==
                  aurora::BindingSlot::Kind::StorageImage,
              "binding is a storage image");
        CHECK(lr.result.bindings[i].binding == i, "storage binding index");
    }
    CHECK(lr.spirv_ir.find("@aurora.storage_image_load") !=
              std::string::npos,
          "storage image read intrinsic emitted");
    CHECK(lr.spirv_ir.find("@aurora.storage_image_store") !=
              std::string::npos,
          "storage image write intrinsic emitted");
    CHECK(lr.spirv_ir.find("@aurora.storage_image_dim") != std::string::npos,
          "storage image query-size intrinsic emitted");

    constexpr uint32_t kW = 16, kH = 16;
    constexpr size_t kBytes = kW * kH * 4;
    aurora::Memory mem;
    std::string err;
    const uint64_t src = mem.allocate(kBytes, 16, &err);
    const uint64_t dst = mem.allocate(kBytes, 16, &err);
    CHECK(src && dst, "storage image allocations");
    if (!src || !dst) return;
    std::vector<uint8_t> pattern(kBytes), before(kBytes, 0xEE);
    for (size_t i = 0; i < kBytes; ++i)
        pattern[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    CHECK(mem.write(src, pattern.data(), kBytes, &err), "src upload");
    CHECK(mem.write(dst, before.data(), kBytes, &err), "dst init");

    aurora::Kernel k;
    k.code = lr.result.code;
    k.entry_pc = lr.result.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = lr.result.smem_bytes;
    k.num_gprs = lr.result.num_gprs;
    k.launch.grid[0] = kW / lr.result.local_size[0];
    k.launch.grid[1] = kH / lr.result.local_size[1];
    k.launch.grid[2] = 1;
    k.launch.block[0] = lr.result.local_size[0];
    k.launch.block[1] = lr.result.local_size[1];
    k.launch.block[2] = 1;
    auto fill_storage = [&](const aurora::BindingSlot& b, uint64_t base) {
        put_u64(k.constants, b.const_bank_offset, base);
        put_u64(k.constants, b.const_bank_offset + 8, kBytes);
        const uint32_t d =
            aurora::abi::storage_image_descriptor_offset(b.const_bank_offset);
        put_u64(k.constants, d + aurora::abi::STORAGE_IMAGE_BASE, base);
        put_u32(k.constants, d + aurora::abi::STORAGE_IMAGE_WIDTH, kW);
        put_u32(k.constants, d + aurora::abi::STORAGE_IMAGE_HEIGHT, kH);
        put_u32(k.constants, d + aurora::abi::STORAGE_IMAGE_ROW_PITCH, kW * 4);
        put_u32(k.constants, d + aurora::abi::STORAGE_IMAGE_FORMAT,
                aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_UNORM);
    };
    fill_storage(lr.result.bindings[0], src);
    fill_storage(lr.result.bindings[1], dst);
    auto backend = aurora::make_ref_backend();
    aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, r.fault.message.c_str());
    if (!r.ok) return;
    CHECK(r.workgroups == 4, "storage image workgroups");
    std::vector<uint8_t> out(kBytes);
    CHECK(mem.read(dst, out.data(), kBytes, &err), "dst readback");
    CHECK(out == pattern, "storage image copy matches byte for byte");

    // A larger grid writes out of range: the write is discarded, not a fault.
    CHECK(mem.write(dst, before.data(), kBytes, &err), "dst re-init");
    k.launch.grid[0] = 3;
    k.launch.grid[1] = 3;
    r = backend->dispatch(k, mem);
    CHECK(r.ok, "out-of-range storage image writes are discarded");
    CHECK(mem.read(dst, out.data(), kBytes, &err), "dst readback 2");
    CHECK(out == pattern, "out-of-range writes leave the image unchanged");

    // ---- robust read: out-of-range load is zero, OOB store discarded ----
    aurora::LlvmCompileResult rr =
        llvm_compile(shader("storage_image_robust.spv"));
    CHECK(rr.result.ok, ("storage_image_robust.spv: " +
                         rr.result.error).c_str());
    if (rr.result.ok) {
        constexpr uint32_t rw = 4, rh = 4;
        constexpr size_t rbytes = rw * rh * 4;
        aurora::Memory rm;
        const uint64_t rsrc = rm.allocate(rbytes, 16, &err);
        const uint64_t rdst = rm.allocate(rbytes, 16, &err);
        CHECK(rsrc && rdst, "robust image allocations");
        if (rsrc && rdst) {
            std::vector<uint8_t> rsrc_data(rbytes, 0xAB);
            std::vector<uint8_t> rdst_data(rbytes, 0xEE);
            CHECK(rm.write(rsrc, rsrc_data.data(), rbytes, &err), "robust src");
            CHECK(rm.write(rdst, rdst_data.data(), rbytes, &err), "robust dst");
            aurora::Kernel rk;
            rk.code = rr.result.code;
            rk.entry_pc = rr.result.entry_pc[0];
            rk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            rk.smem_bytes = rr.result.smem_bytes;
            rk.num_gprs = rr.result.num_gprs;
            rk.launch.grid[0] = 1;
            rk.launch.grid[1] = 1;
            rk.launch.grid[2] = 1;
            rk.launch.block[0] = 1;
            rk.launch.block[1] = 1;
            rk.launch.block[2] = 1;
            auto fill_r = [&](const aurora::BindingSlot& b, uint64_t base) {
                put_u64(rk.constants, b.const_bank_offset, base);
                put_u64(rk.constants, b.const_bank_offset + 8, rbytes);
                const uint32_t d = aurora::abi::storage_image_descriptor_offset(
                    b.const_bank_offset);
                put_u64(rk.constants, d + aurora::abi::STORAGE_IMAGE_BASE,
                        base);
                put_u32(rk.constants, d + aurora::abi::STORAGE_IMAGE_WIDTH,
                        rw);
                put_u32(rk.constants, d + aurora::abi::STORAGE_IMAGE_HEIGHT,
                        rh);
                put_u32(rk.constants,
                        d + aurora::abi::STORAGE_IMAGE_ROW_PITCH, rw * 4);
            };
            fill_r(rr.result.bindings[0], rsrc);
            fill_r(rr.result.bindings[1], rdst);
            aurora::DispatchResult rr_res = backend->dispatch(rk, rm);
            CHECK(rr_res.ok, rr_res.fault.message.c_str());
            std::vector<uint8_t> rout(rbytes, 0);
            CHECK(rm.read(rdst, rout.data(), rbytes, &err), "robust readback");
            bool zero_texel = true;
            for (size_t i = 0; i < 4; ++i) zero_texel = zero_texel && rout[i] == 0;
            CHECK(zero_texel, "out-of-range storage image read returns zero");
            bool untouched = true;
            for (size_t i = 4; i < rbytes; ++i)
                untouched = untouched && rout[i] == 0xEE;
            CHECK(untouched,
                  "out-of-range storage image write is discarded");
        }
    }

    // ---- negative: unsupported texel format is rejected loudly ----
    const std::vector<uint8_t> bad =
        read_file(shader("storage_image_bad_format.spv"));
    if (!bad.empty()) {
        aurora::LlvmCompileResult br =
            aurora::compile_spirv_llvm(bad.data(), bad.size(), {});
        CHECK(!br.result.ok, "rgba16_snorm storage image rejected");
        CHECK(br.result.error.find("format 16") != std::string::npos,
              "unsupported storage format diagnostic names the format");
        CHECK(br.result.error.find("RGBA8") != std::string::npos,
              "unsupported storage format diagnostic names supported formats");
    }

    // ---- G5.xa: R32_UINT load/store + bounded integer image atomics ------
    const std::vector<uint8_t> r32 = read_file(shader("storage_image_r32.spv"));
    if (!r32.empty()) {
        aurora::LlvmCompileResult rl =
            aurora::compile_spirv_llvm(r32.data(), r32.size(), {});
        CHECK(rl.result.ok, ("R32 storage image: " + rl.result.error).c_str());
        if (rl.result.ok) {
            CHECK(rl.result.bindings.size() == 5,
                  "R32 storage image has five bindings");
            for (size_t i = 0; i < 3 && i < rl.result.bindings.size(); ++i) {
                CHECK(rl.result.bindings[i].kind ==
                          aurora::BindingSlot::Kind::StorageImage &&
                          rl.result.bindings[i].storage_format ==
                              aurora::BindingSlot::StorageFormat::R32Uint,
                      "R32 binding metadata records R32_UINT");
            }
            CHECK(rl.spirv_ir.find("@aurora.storage_image_load_u32") !=
                      std::string::npos &&
                      rl.spirv_ir.find("@aurora.storage_image_store_u32") !=
                          std::string::npos &&
                      rl.spirv_ir.find("@aurora.storage_image_atomic") !=
                          std::string::npos,
                  "R32 lowering uses u32 load/store/atomic intrinsics");
            for (const char* op :
                 {"ATOM.ADD.U32", "ATOM.MIN.U32", "ATOM.MAX.U32",
                  "ATOM.AND.U32", "ATOM.OR.U32", "ATOM.XOR.U32",
                  "ATOM.EXCH.U32", "ATOM.CAS.U32"})
                CHECK(rl.result.listing.find(op) != std::string::npos,
                      (std::string("R32 listing contains ") + op).c_str());
        }
        // Unsupported R32f format and unsupported image atomic opcodes reject.
        const std::vector<uint8_t> rbad =
            read_file(shader("storage_image_r32_bad_format.spv"));
        if (!rbad.empty()) {
            aurora::LlvmCompileResult b =
                aurora::compile_spirv_llvm(rbad.data(), rbad.size(), {});
            CHECK(!b.result.ok, "RGBA16_SNORM storage image rejected");
            CHECK(b.result.error.find("format 16") != std::string::npos &&
                      b.result.error.find("SINT/SFLOAT") != std::string::npos &&
                      b.result.error.find("RGBA16F") != std::string::npos,
                  "unsupported format rejection names the format and slice");
        }
        const std::vector<uint8_t> fatomic =
            read_file(shader("storage_image_rgba8_float_atomic.spv"));
        if (!fatomic.empty()) {
            aurora::LlvmCompileResult b =
                aurora::compile_spirv_llvm(fatomic.data(), fatomic.size(), {});
            CHECK(!b.result.ok, "float image atomic rejected");
            CHECK(b.result.error.find("not supported") != std::string::npos,
                  "float image atomic diagnostic is explicit");
        }
        // Patch an image atomic opcode to an out-of-subset form.
        std::vector<uint8_t> patched = r32;
        bool found = false;
        if (patched.size() >= 20 && (patched.size() % 4) == 0) {
            std::vector<uint32_t> words(patched.size() / 4);
            std::memcpy(words.data(), patched.data(), patched.size());
            for (size_t i = 5; i < words.size();) {
                const uint32_t wc = words[i] >> 16;
                if (wc == 0 || i + wc > words.size()) break;
                if ((words[i] & 0xffffu) == 234) {  // OpAtomicIAdd
                    words[i] = (words[i] & 0xffff0000u) | 235;  // AtomicISub
                    std::memcpy(patched.data(), words.data(), patched.size());
                    found = true;
                    break;
                }
                i += wc;
            }
        }
        CHECK(found, "patched R32 image atomic opcode");
        if (found) {
            aurora::LlvmCompileResult b =
                aurora::compile_spirv_llvm(patched.data(), patched.size(), {});
            CHECK(b.result.ok, "R32_UINT image AtomicISub accepted");
            if (b.result.ok)
                CHECK(b.result.listing.find("ATOM.ADD.U32") !=
                          std::string::npos,
                      "image AtomicISub lowers to ATOM.ADD");
        }
    }
    // ---- G5.xc: R32_SINT load/store + RGBA16F load/store conversions ---
    const std::vector<uint8_t> sint =
        read_file(shader("storage_image_r32sint.spv"));
    if (!sint.empty()) {
        aurora::LlvmCompileResult sl =
            aurora::compile_spirv_llvm(sint.data(), sint.size(), {});
        CHECK(sl.result.ok, ("R32_SINT compile: " +
                             sl.result.error).c_str());
        if (sl.result.ok) {
            CHECK(sl.result.bindings.size() == 3,
                  "R32_SINT storage image has three bindings");
            for (size_t i = 0; i < 2 && i < sl.result.bindings.size(); ++i)
                CHECK(sl.result.bindings[i].kind ==
                          aurora::BindingSlot::Kind::StorageImage &&
                          sl.result.bindings[i].storage_format ==
                              aurora::BindingSlot::StorageFormat::R32Sint,
                      "R32_SINT binding metadata records R32_SINT");
            CHECK(sl.result.listing.find("LDG.U32") != std::string::npos &&
                      sl.result.listing.find("STG.U32") != std::string::npos,
                  "R32_SINT listing uses guarded LDG/STG.U32");
            CHECK(sl.result.listing.find("ATOM") == std::string::npos,
                  "R32_SINT listing contains no image atomics");
        }
    }
    const std::vector<uint8_t> satomic =
        read_file(shader("storage_image_r32sint_atomic.spv"));
    if (!satomic.empty()) {
        aurora::LlvmCompileResult sl =
            aurora::compile_spirv_llvm(satomic.data(), satomic.size(), {});
        CHECK(sl.result.ok, ("R32_SINT atomic compile: " +
                             sl.result.error).c_str());
        if (sl.result.ok) {
            CHECK(sl.result.bindings.size() == 4 &&
                      sl.result.bindings[2].kind ==
                          aurora::BindingSlot::Kind::StorageImage &&
                      sl.result.bindings[2].storage_format ==
                          aurora::BindingSlot::StorageFormat::R32Sint,
                  "R32_SINT atomic binding metadata");
            for (const char* op :
                 {"ATOM.ADD.S32", "ATOM.MIN.S32", "ATOM.MAX.S32",
                  "ATOM.AND.S32", "ATOM.OR.S32", "ATOM.XOR.S32",
                  "ATOM.EXCH.S32", "ATOM.CAS.S32"})
                CHECK(sl.result.listing.find(op) != std::string::npos,
                      (std::string("R32_SINT listing contains ") + op).c_str());
        }
        // Patch AtomicIAdd -> AtomicUMin: unsigned selector on signed image.
        std::vector<uint8_t> patched = satomic;
        bool found = false;
        if (patched.size() >= 20 && (patched.size() % 4) == 0) {
            std::vector<uint32_t> words(patched.size() / 4);
            std::memcpy(words.data(), patched.data(), patched.size());
            for (size_t i = 5; i < words.size();) {
                const uint32_t wc = words[i] >> 16;
                if (wc == 0 || i + wc > words.size()) break;
                if ((words[i] & 0xffffu) == 234) {
                    words[i] = (words[i] & 0xffff0000u) | 237;
                    std::memcpy(patched.data(), words.data(), patched.size());
                    found = true;
                    break;
                }
                i += wc;
            }
        }
        CHECK(found, "patched R32_SINT image atomic opcode");
        if (found) {
            aurora::LlvmCompileResult b = aurora::compile_spirv_llvm(
                patched.data(), patched.size(), {});
            CHECK(!b.result.ok, "unsigned selector on signed image rejected");
            CHECK(b.result.error.find("unsigned image atomic opcode") !=
                      std::string::npos,
                  "signed image atomic rejection names signed op matrix");
        }
    }
    // S6.1 packed RGBA8_UINT/RGBA8_SINT compile + metadata.
    for (const auto& c : std::vector<std::pair<const char*, bool>>{
             {"storage_image_rgba8_uint.spv", false},
             {"storage_image_rgba8_sint.spv", true}}) {
        const std::vector<uint8_t> blob = read_file(shader(c.first));
        if (blob.empty()) continue;
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(r.result.ok, (std::string(c.first) + ": " +
                            r.result.error).c_str());
        if (!r.result.ok) continue;
        CHECK(r.result.bindings.size() == 3 &&
                  r.result.bindings[0].storage_format ==
                      (c.second
                           ? aurora::BindingSlot::StorageFormat::Rgba8Sint
                           : aurora::BindingSlot::StorageFormat::Rgba8Uint),
              "RGBA8 integer binding metadata");
        CHECK(r.result.listing.find("LDG.U32") != std::string::npos &&
                  r.result.listing.find("STG.U32") != std::string::npos &&
                  r.result.listing.find("ATOM") == std::string::npos,
              "RGBA8 integer listing uses guarded LDG/STG.U32, no atomics");
        if (c.second) {
            CHECK(r.result.listing.find("SSUB.SAT") != std::string::npos ||
                      r.result.listing.find("MIN") != std::string::npos,
                  "RGBA8_SINT listing materialises signed saturation");
        }

    }
    const std::vector<uint8_t> f16 =
        read_file(shader("storage_image_rgba16f.spv"));
    if (!f16.empty()) {
        aurora::LlvmCompileResult fl =
            aurora::compile_spirv_llvm(f16.data(), f16.size(), {});
        CHECK(fl.result.ok, ("RGBA16F compile: " +
                             fl.result.error).c_str());
        if (fl.result.ok) {
            CHECK(fl.result.bindings.size() == 4,
                  "RGBA16F storage image has four bindings");
            for (size_t i = 0; i < 2 && i < fl.result.bindings.size(); ++i)
                CHECK(fl.result.bindings[i].kind ==
                          aurora::BindingSlot::Kind::StorageImage &&
                          fl.result.bindings[i].storage_format ==
                              aurora::BindingSlot::StorageFormat::Rgba16f,
                      "RGBA16F binding metadata records RGBA16F");
            CHECK(fl.spirv_ir.find("@aurora.storage_image_load_rgba16f") !=
                      std::string::npos &&
                      fl.spirv_ir.find(
                          "@aurora.storage_image_store_rgba16f") !=
                          std::string::npos,
                  "RGBA16F lowering uses f16x4 load/store intrinsics");
            CHECK(fl.result.listing.find("CLZ") != std::string::npos &&
                      fl.result.listing.find("LDG.U32") != std::string::npos &&
                      fl.result.listing.find("STG.U32") != std::string::npos,
                  "RGBA16F listing uses integer CLZ and guarded LDG/STG");
            CHECK(fl.result.listing.find("F2F") == std::string::npos,
                  "RGBA16F listing avoids F2F instructions");
        }
    }
    const std::vector<uint8_t> fatomic =
        read_file(shader("storage_image_rgba16f_float_atomic.spv"));
    if (!fatomic.empty()) {
        aurora::LlvmCompileResult b =
            aurora::compile_spirv_llvm(fatomic.data(), fatomic.size(), {});
        CHECK(!b.result.ok, "RGBA16F float image atomic rejected");
        CHECK(b.result.error.find("R32_UINT") != std::string::npos &&
                  b.result.error.find("atomics") != std::string::npos,
              "RGBA16F atomic rejection names bounded atomics slice");
    }
    std::printf("  storage images/LLVM: RGBA8 + RGBA8_UINT/SINT + R32_UINT + "
                "R32_SINT + RGBA16F load/store/atomics + negatives\n");
}

void test_i64_ops_breadth() {
    const std::vector<uint8_t> blob = read_file(shader("int64_ops.spv"));
    CHECK(!blob.empty(), "int64_ops.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("int64_ops.before.ll", lr.spirv_ir);
    maybe_dump("int64_ops.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("int64_ops compile: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.bindings.size() == 1, "int64_ops binding count");
    CHECK(lr.result.local_size[0] == 32, "int64_ops local size");
    for (const char* op : {"POPC", "CLZ", "BREV", "SEL64", "SHL64",
                           "SHR64", "SETP.GT64", "SETP.LT64"})
        CHECK(lr.result.listing.find(op) != std::string::npos,
              (std::string("int64_ops lowering uses ") + op).c_str());

    aurora::Memory mem;
    std::string err;
    const uint64_t buf = mem.allocate(8192, 16, &err);
    CHECK(buf != 0, "int64_ops buffer allocation");
    if (!buf) return;
    std::vector<uint8_t> data(8192, 0);
    aurora::Kernel k;
    k.code = lr.result.code;
    k.entry_pc = lr.result.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = lr.result.smem_bytes;
    k.num_gprs = lr.result.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = lr.result.local_size[0];
    k.launch.block[1] = lr.result.local_size[1];
    k.launch.block[2] = lr.result.local_size[2];
    put_u64(k.constants, lr.result.bindings[0].const_bank_offset, buf);
    put_u64(k.constants, lr.result.bindings[0].const_bank_offset + 8, 8192);
    auto backend = aurora::make_ref_backend();
    auto run_batch = [&](const uint64_t in[64], uint64_t seed,
                         const char* label) {
        std::fill(data.begin(), data.end(), 0);
        for (size_t i = 0; i < 64; ++i)
            put_u64(data, i * 8, in[i]);
        bool ok = mem.write(buf, data.data(), data.size(), &err);
        CHECK(ok, label);
        put_u64(k.constants, aurora::abi::PUSH_CONSTANT, seed);
        const aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, (std::string(label) + ": " + r.fault.message).c_str());
        if (!r.ok) return;
        std::vector<uint8_t> out(8192, 0);
        CHECK(mem.read(buf, out.data(), out.size(), &err), label);
        uint32_t bad = 0;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            uint64_t want[20] = {};
            aurora_i64_test::compute_ops_expected(
                in[2u * lane], in[2u * lane + 1u], seed, want);
            for (uint32_t j = 0; j < 20; ++j) {
                const size_t off = 8u * (64u + 20u * lane + j);
                uint64_t got = 0;
                std::memcpy(&got, out.data() + off, 8);
                if (got != want[j]) {
                    if (bad < 4)
                        std::fprintf(stderr,
                                     "int64_ops %s lane %u out %u: got %016llx"
                                     " want %016llx\n",
                                     label, lane, j,
                                     static_cast<unsigned long long>(got),
                                     static_cast<unsigned long long>(want[j]));
                    ++bad;
                }
            }
        }
        CHECK(bad == 0,
              (std::string("int64_ops mismatches: ") + label).c_str());
    };
    uint64_t inputs[64] = {};
    aurora_i64_test::fill_directed_inputs(inputs);
    run_batch(inputs, 0x0123456789ABCDEFull, "int64_ops directed");
    static const uint64_t seeds[4] = {
        0x13579BDF2468ACE0ull, 0x0F1E2D3C4B5A6978ull,
        0xA5A5A5A55A5A5A5Aull, 0x0123456789ABCDEFull};
    for (uint64_t seed : seeds) {
        aurora_i64_test::fill_random_inputs(seed, inputs);
        run_batch(inputs, seed ^ 0x55AA55AA55AA55AAull,
                  "int64_ops random");
    }
    std::printf("  int64_ops/LLVM: %zu AISA words, directed + 4 random "
                "batches exact\n",
                lr.result.code.size());

    // 64-bit vector storage layout and component operations (std430 u64vec2
    // elements are 16 bytes; each component is a scalar 64-bit load/store).
    const std::vector<uint8_t> vblob = read_file(shader("int64_vec.spv"));
    CHECK(!vblob.empty(), "int64_vec.spv present");
    if (!vblob.empty()) {
        aurora::LlvmCompileResult vl =
            aurora::compile_spirv_llvm(vblob.data(), vblob.size(), {});
        CHECK(vl.result.ok, ("int64_vec compile: " + vl.result.error).c_str());
        if (vl.result.ok) {
            CHECK(vl.result.bindings.size() == 1, "int64_vec binding count");
            aurora::Memory vmem;
            std::string verr;
            const uint64_t vbuf = vmem.allocate(4096, 16, &verr);
            CHECK(vbuf != 0, "int64_vec buffer allocation");
            if (vbuf) {
                const uint64_t ax = 0xFFFFFFFFFFFFFFFBull;  // signed -5
                const uint64_t ay = 0xFFFFFFFFFFFFFFFFull;
                const uint64_t bx = 5ull;
                const uint64_t by = 0x8000000000000000ull;  // INT64_MIN
                std::vector<uint8_t> vdata(4096, 0);
                put_u64(vdata, 0, ax);
                put_u64(vdata, 8, ay);
                put_u64(vdata, 16, bx);
                put_u64(vdata, 24, by);
                CHECK(vmem.write(vbuf, vdata.data(), vdata.size(), &verr),
                      "int64_vec input write");
                aurora::Kernel vk;
                vk.code = vl.result.code;
                vk.entry_pc = vl.result.entry_pc[0];
                vk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                vk.smem_bytes = vl.result.smem_bytes;
                vk.num_gprs = vl.result.num_gprs;
                vk.launch.grid[0] = 1;
                vk.launch.grid[1] = 1;
                vk.launch.grid[2] = 1;
                vk.launch.block[0] = 1;
                vk.launch.block[1] = 1;
                vk.launch.block[2] = 1;
                put_u64(vk.constants, vl.result.bindings[0].const_bank_offset,
                        vbuf);
                put_u64(vk.constants,
                        vl.result.bindings[0].const_bank_offset + 8, 4096);
                const aurora::DispatchResult r = backend->dispatch(vk, vmem);
                CHECK(r.ok, ("int64_vec dispatch: " + r.fault.message).c_str());
                if (r.ok) {
                    std::vector<uint8_t> vout(4096, 0);
                    CHECK(vmem.read(vbuf, vout.data(), vout.size(), &verr),
                          "int64_vec readback");
                    auto u64at = [&](size_t off) {
                        uint64_t x = 0;
                        std::memcpy(&x, vout.data() + off, 8);
                        return x;
                    };
                    CHECK(u64at(32) == ax + bx && u64at(40) == ay + by,
                          "int64_vec component-wise add");
                    CHECK(u64at(48) == (ax > bx ? ax : bx) &&
                              u64at(56) == (ay > by ? ay : by),
                          "int64_vec component-wise max");
                    CHECK(u64at(64) == 5ull && u64at(72) == by,
                          "int64_vec component-wise signed abs wrap");
                }
            }
            std::printf("  int64_vec/LLVM: %zu AISA words, std430 u64vec2 "
                        "16-byte stride exact\n",
                        vl.result.code.size());
        }
    }
}

void test_i64_extended() {
    const std::vector<uint8_t> blob = aurora_i64_test::extended_spirv();
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(lr.result.ok,
          ("int64_extended compile: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.bindings.size() == 1, "int64_extended binding count");
    for (const char* op : {"POPC", "BREV", "SHL64", "SHR64", "OR64",
                           "SETP.", "SEL64"})
        CHECK(lr.result.listing.find(op) != std::string::npos,
              (std::string("int64_extended lowering uses ") + op).c_str());

    aurora::Memory mem;
    std::string err;
    const uint64_t buf = mem.allocate(4096, 16, &err);
    CHECK(buf != 0, "int64_extended buffer allocation");
    if (!buf) return;
    std::vector<uint8_t> data(4096, 0);
    aurora::Kernel k;
    k.code = lr.result.code;
    k.entry_pc = lr.result.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = lr.result.smem_bytes;
    k.num_gprs = lr.result.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = 1;
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    put_u64(k.constants, lr.result.bindings[0].const_bank_offset, buf);
    put_u64(k.constants, lr.result.bindings[0].const_bank_offset + 8, 4096);
    auto backend = aurora::make_ref_backend();
    const uint64_t pairs[][2] = {
        {0ull, 0ull},
        {1ull, 1ull},
        {0xFFFFFFFFFFFFFFFFull, 1ull},
        {0x8000000000000000ull, 0x7FFFFFFFFFFFFFFFull},
        {0xFEDCBA9876543210ull, 0x123456789ABCDEF0ull},
        {0x0000000001000001ull, 0xFFFFFFFFFFFFFFFFull},
    };
    uint32_t bad = 0;
    for (const auto& pair : pairs) {
        std::fill(data.begin(), data.end(), 0);
        put_u64(data, 0, pair[0]);
        put_u64(data, 8, pair[1]);
        CHECK(mem.write(buf, data.data(), data.size(), &err),
              "int64_extended input write");
        const aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, ("int64_extended dispatch: " + r.fault.message).c_str());
        if (!r.ok) continue;
        std::vector<uint8_t> out(4096, 0);
        CHECK(mem.read(buf, out.data(), out.size(), &err),
              "int64_extended read");
        uint64_t want[13] = {};
        aurora_i64_test::extended_expected(pair[0], pair[1], want);
        for (uint32_t j = 0; j < 13; ++j) {
            uint64_t got = 0;
            std::memcpy(&got, out.data() + 8u * (2u + j), 8);
            if (got != want[j]) {
                if (bad < 8)
                    std::fprintf(stderr,
                                 "int64_extended %016llx/%016llx out %u: got "
                                 "%016llx want %016llx\n",
                                 static_cast<unsigned long long>(pair[0]),
                                 static_cast<unsigned long long>(pair[1]), j,
                                 static_cast<unsigned long long>(got),
                                 static_cast<unsigned long long>(want[j]));
                ++bad;
            }
        }
    }
    CHECK(bad == 0, "int64_extended exact values");
    std::printf("  int64_extended/LLVM: %zu AISA words, carry/borrow/"
                "mul-extended/bitfield/bitreverse/bitcount exact\n",
                lr.result.code.size());
}

void test_i64_graphics() {
    aurora::LlvmCompileResult vr;
    const std::vector<uint8_t> vblob = read_file(shader("int64_push.vert.spv"));
    CHECK(!vblob.empty(), "int64_push.vert.spv present");
    if (vblob.empty()) return;
    vr = aurora::compile_spirv_llvm(vblob.data(), vblob.size(), {});
    CHECK(vr.result.ok, ("int64_push.vert: " + vr.result.error).c_str());
    const std::vector<uint8_t> fblob = read_file(shader("int64_push.frag.spv"));
    CHECK(!fblob.empty(), "int64_push.frag.spv present");
    if (!fblob.empty()) {
        aurora::LlvmCompileResult fr =
            aurora::compile_spirv_llvm(fblob.data(), fblob.size(), {});
        CHECK(fr.result.ok, ("int64_push.frag: " + fr.result.error).c_str());
        if (fr.result.ok) {
            CHECK(static_cast<uint32_t>(fr.result.graphics.stage) ==
                      aurora::GraphicsInfo::Fragment,
                  "int64_push.frag is a fragment stage");
            CHECK(fr.result.graphics.input_stride == 48,
                  "int64_push.frag input stride");
            CHECK(fr.result.graphics.output_stride == 16,
                  "int64_push.frag output stride");
            CHECK(fr.result.graphics.push_constant_bytes == 16,
                  "int64_push.frag 64-bit push constants are 16 bytes");
            CHECK(fr.result.listing.find("SETP.") != std::string::npos &&
                      fr.result.listing.find("AND64") != std::string::npos,
                  "int64_push.frag lowers 64-bit comparisons/bitwise ops");
            CHECK(fr.result.listing.find("MUL64") != std::string::npos,
                  "int64_push.frag lowers 64-bit multiply");
        }
    }
    if (vr.result.ok) {
        CHECK(static_cast<uint32_t>(vr.result.graphics.stage) ==
                  aurora::GraphicsInfo::Vertex,
              "int64_push.vert is a vertex stage");
        CHECK(vr.result.graphics.has_position,
              "int64_push.vert writes gl_Position");
        CHECK(vr.result.graphics.input_stride == 16,
              "int64_push.vert input stride");
        CHECK(vr.result.graphics.output_stride == 32,
              "int64_push.vert output stride");
        CHECK(vr.result.graphics.push_constant_bytes == 16,
              "int64_push.vert 64-bit push constants are 16 bytes");
        CHECK(vr.result.listing.find("MUL64") != std::string::npos,
              "int64_push.vert lowers 64-bit multiply");
        CHECK(vr.spirv_ir.find("@aurora.push_i32") != std::string::npos,
              "int64_push.vert uses the scalar push intrinsic for 64-bit "
              "push constants");
    }
    // Execute both graphics stages through the canonical staging ABI on the
    // RefBackend.
    constexpr uint32_t kThreads = 64;
    const uint64_t mul = 0x0000000123456789ull;
    const uint64_t add = 0x0000000100000000ull;
    if (vr.result.ok) {
        aurora::Memory mem;
        std::string err;
        const uint32_t in_stride = vr.result.graphics.input_stride;
        const uint32_t out_stride = vr.result.graphics.output_stride;
        const uint64_t in_base = mem.allocate(kThreads * in_stride, 16, &err);
        const uint64_t out_base = mem.allocate(kThreads * out_stride, 16, &err);
        CHECK(in_base && out_base, "int64_push vertex staging allocations");
        if (in_base && out_base) {
            std::vector<uint8_t> staged(kThreads * in_stride, 0);
            for (uint32_t tid = 0; tid < kThreads; ++tid) {
                const float pos[4] = {tid * 0.25f, -1.5f,
                                      static_cast<float>(tid % 5), 1.0f};
                for (int j = 0; j < 4; ++j)
                    std::memcpy(staged.data() + tid * in_stride + 4 * j,
                                &pos[j], 4);
            }
            CHECK(mem.write(in_base, staged.data(), staged.size(), &err),
                  "int64_push vertex input write");
            std::vector<uint8_t> out_zero(kThreads * out_stride, 0);
            CHECK(mem.write(out_base, out_zero.data(), out_zero.size(), &err),
                  "int64_push vertex output clear");
            aurora::Kernel vk;
            vk.code = vr.result.code;
            vk.entry_pc = vr.result.entry_pc[0];
            vk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            vk.smem_bytes = vr.result.smem_bytes;
            vk.num_gprs = vr.result.num_gprs;
            vk.launch.grid[0] = 1;
            vk.launch.grid[1] = 1;
            vk.launch.grid[2] = 1;
            vk.launch.block[0] = kThreads;
            vk.launch.block[1] = 1;
            vk.launch.block[2] = 1;
            put_u64(vk.constants, aurora::abi::GRAPHICS_IN_BASE, in_base);
            put_u32(vk.constants, aurora::abi::GRAPHICS_IN_STRIDE, in_stride);
            put_u64(vk.constants, aurora::abi::GRAPHICS_OUT_BASE, out_base);
            put_u32(vk.constants, aurora::abi::GRAPHICS_OUT_STRIDE,
                    out_stride);
            put_u32(vk.constants, aurora::abi::GRAPHICS_INVOCATION_COUNT,
                    kThreads);
            put_u32(vk.constants, aurora::abi::GRAPHICS_VERTEX_INDEX_BASE, 0);
            put_u32(vk.constants, aurora::abi::HEADER_GRID, 1);
            put_u32(vk.constants, aurora::abi::HEADER_GRID + 4, 1);
            put_u32(vk.constants, aurora::abi::HEADER_GRID + 8, 1);
            put_u32(vk.constants, aurora::abi::HEADER_BLOCK, kThreads);
            put_u32(vk.constants, aurora::abi::HEADER_BLOCK + 4, 1);
            put_u32(vk.constants, aurora::abi::HEADER_BLOCK + 8, 1);
            put_u32(vk.constants, aurora::abi::HEADER_SMEM, 0);
            put_u64(vk.constants, aurora::abi::PUSH_CONSTANT, mul);
            put_u64(vk.constants, aurora::abi::PUSH_CONSTANT + 8, add);
            auto backend = aurora::make_ref_backend();
            const aurora::DispatchResult r = backend->dispatch(vk, mem);
            CHECK(r.ok, ("int64_push vertex dispatch: " +
                         r.fault.message).c_str());
            if (r.ok) {
                std::vector<uint8_t> out(kThreads * out_stride, 0);
                CHECK(mem.read(out_base, out.data(), out.size(), &err),
                      "int64_push vertex readback");
                uint32_t bad = 0;
                for (uint32_t tid = 0; tid < kThreads; ++tid) {
                    for (int j = 0; j < 4; ++j) {
                        float got = 0.0f;
                        std::memcpy(&got, out.data() + tid * out_stride + 4 * j,
                                    4);
                        const float want =
                            j == 0 ? tid * 0.25f
                                   : j == 1 ? -1.5f
                                            : j == 2
                                                  ? static_cast<float>(tid % 5)
                                                  : 1.0f;
                        if (got != want) ++bad;
                    }
                    const uint64_t t =
                        (static_cast<uint64_t>(tid) + 1u) * mul + add;
                    const uint64_t r64 = (t << 7) | (t >> 57);
                    const uint32_t want_tag =
                        static_cast<uint32_t>(r64 ^ (r64 >> 32));
                    uint32_t got_tag = 0;
                    std::memcpy(&got_tag,
                                out.data() + tid * out_stride + 16, 4);
                    if (got_tag != want_tag) ++bad;
                }
                CHECK(bad == 0, "int64_push vertex exact staging values");
                std::printf("  int64_push.vert/LLVM: %llu warp instructions, "
                            "64/64 vertex records exact\n",
                            static_cast<unsigned long long>(r.instructions));
            }
        }
    }
    if (!fblob.empty()) {
        aurora::LlvmCompileResult fr =
            aurora::compile_spirv_llvm(fblob.data(), fblob.size(), {});
        if (fr.result.ok) {
            aurora::Memory mem;
            std::string err;
            const uint32_t in_stride = fr.result.graphics.input_stride;
            const uint32_t out_stride = fr.result.graphics.output_stride;
            const uint64_t in_base =
                mem.allocate(kThreads * in_stride, 16, &err);
            const uint64_t out_base =
                mem.allocate(kThreads * out_stride, 16, &err);
            CHECK(in_base && out_base, "int64_push fragment staging allocs");
            if (in_base && out_base) {
                std::vector<uint8_t> staged(kThreads * in_stride, 0);
                std::vector<uint32_t> tags(kThreads, 0);
                for (uint32_t tid = 0; tid < kThreads; ++tid) {
                    tags[tid] = tid == 0 ? 0u
                                         : 0x80000000u + tid * 0x01010101u;
                    std::memcpy(staged.data() + tid * in_stride + 32,
                                &tags[tid], 4);
                }
                CHECK(mem.write(in_base, staged.data(), staged.size(), &err),
                      "int64_push fragment input write");
                std::vector<uint8_t> out_zero(kThreads * out_stride, 0);
                CHECK(mem.write(out_base, out_zero.data(), out_zero.size(),
                                &err),
                      "int64_push fragment output clear");
                aurora::Kernel fk;
                fk.code = fr.result.code;
                fk.entry_pc = fr.result.entry_pc[0];
                fk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                fk.smem_bytes = fr.result.smem_bytes;
                fk.num_gprs = fr.result.num_gprs;
                fk.launch.grid[0] = 1;
                fk.launch.grid[1] = 1;
                fk.launch.grid[2] = 1;
                fk.launch.block[0] = kThreads;
                fk.launch.block[1] = 1;
                fk.launch.block[2] = 1;
                put_u64(fk.constants, aurora::abi::GRAPHICS_IN_BASE, in_base);
                put_u32(fk.constants, aurora::abi::GRAPHICS_IN_STRIDE,
                        in_stride);
                put_u64(fk.constants, aurora::abi::GRAPHICS_OUT_BASE, out_base);
                put_u32(fk.constants, aurora::abi::GRAPHICS_OUT_STRIDE,
                        out_stride);
                put_u32(fk.constants, aurora::abi::GRAPHICS_INVOCATION_COUNT,
                        kThreads);
                put_u32(fk.constants, aurora::abi::GRAPHICS_VERTEX_INDEX_BASE,
                        0);
                put_u32(fk.constants, aurora::abi::HEADER_GRID, 1);
                put_u32(fk.constants, aurora::abi::HEADER_GRID + 4, 1);
                put_u32(fk.constants, aurora::abi::HEADER_GRID + 8, 1);
                put_u32(fk.constants, aurora::abi::HEADER_BLOCK, kThreads);
                put_u32(fk.constants, aurora::abi::HEADER_BLOCK + 4, 1);
                put_u32(fk.constants, aurora::abi::HEADER_BLOCK + 8, 1);
                put_u32(fk.constants, aurora::abi::HEADER_SMEM, 0);
                put_u64(fk.constants, aurora::abi::PUSH_CONSTANT, mul);
                put_u64(fk.constants, aurora::abi::PUSH_CONSTANT + 8, add);
                auto backend = aurora::make_ref_backend();
                const aurora::DispatchResult r = backend->dispatch(fk, mem);
                CHECK(r.ok, ("int64_push fragment dispatch: " +
                             r.fault.message).c_str());
                if (r.ok) {
                    std::vector<uint8_t> out(kThreads * out_stride, 0);
                    CHECK(mem.read(out_base, out.data(), out.size(), &err),
                          "int64_push fragment readback");
                    uint32_t bad = 0;
                    const float inv = 1.0f / 65535.0f;
                    for (uint32_t tid = 0; tid < kThreads; ++tid) {
                        const uint64_t x =
                            static_cast<uint64_t>(tags[tid]) * mul + add;
                        const float f =
                            static_cast<float>(static_cast<uint32_t>(
                                x & 0xFFFFu)) * inv;
                        const uint64_t above = x > add ? 1u : 0u;
                        const uint64_t flag = (x & 1u) * above;
                        const float want[4] = {
                            flag != 0 ? f : 0.0f, flag != 0 ? 0.0f : f,
                            0.0f, 1.0f};
                        for (int j = 0; j < 4; ++j) {
                            float got = 0.0f;
                            std::memcpy(&got,
                                        out.data() + tid * out_stride + 4 * j,
                                        4);
                            if (got != want[j]) ++bad;
                        }
                    }
                    CHECK(bad == 0,
                          "int64_push fragment exact staging values");
                    std::printf("  int64_push.frag/LLVM: %llu warp "
                                "instructions, 64/64 fragments exact\n",
                                static_cast<unsigned long long>(
                                    r.instructions));
                }
            }
        }
    }
    // Negative matrix: 64-bit stage I/O and Float64 conversions reject
    // loudly instead of being silently truncated.
    {
        const std::vector<uint8_t> stage_bad =
            read_file(shader("int64_stage_bad.frag.spv"));
        CHECK(!stage_bad.empty(), "int64_stage_bad.frag.spv present");
        if (!stage_bad.empty()) {
            aurora::LlvmCompileResult sr = aurora::compile_spirv_llvm(
                stage_bad.data(), stage_bad.size(), {});
            CHECK(!sr.result.ok,
                  "64-bit graphics stage I/O is rejected");
            CHECK(sr.result.error.find("32-bit") != std::string::npos,
                  "64-bit stage I/O diagnostic names the staging width");
        }
        const std::vector<uint8_t> fp64_bad =
            read_file(shader("int64_fp64_bad.comp.spv"));
        CHECK(!fp64_bad.empty(), "int64_fp64_bad.comp.spv present");
        if (!fp64_bad.empty()) {
            aurora::LlvmCompileResult dr = aurora::compile_spirv_llvm(
                fp64_bad.data(), fp64_bad.size(), {});
            CHECK(!dr.result.ok, "Float64 conversion is rejected");
            CHECK(dr.result.error.find("Float64") != std::string::npos,
                  "Float64 diagnostic names the unsupported feature");
        }
        const std::vector<uint8_t> sw64 =
            aurora_i64_test::switch64_spirv();
        aurora::LlvmCompileResult swr =
            aurora::compile_spirv_llvm(sw64.data(), sw64.size(), {});
        CHECK(!swr.result.ok, "64-bit OpSwitch selector is rejected");
        CHECK(swr.result.error.find("OpSwitch on 64-bit selectors") !=
                  std::string::npos,
              "64-bit OpSwitch diagnostic names the unsupported selector");
    }
}

// RowMajor uniform/storage/push block matrix layout (SPIR-V MatrixStride
// applies between rows; GLSL element c,r lives at r*stride + c*elem_size).
void test_row_major_layout() {
    const std::vector<uint8_t> blob = read_file(shader("row_major_layout.spv"));
    CHECK(!blob.empty(), "row_major_layout.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("row_major_layout.before.ll", lr.spirv_ir);
    maybe_dump("row_major_layout.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, ("row_major_layout: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    check_llvm_ok(shader("row_major_layout.spv"), "row_major_layout");
    CHECK(lr.spirv_ir.find("getelementptr") != std::string::npos,
          "row_major_layout lowers to element-offset GEPs");

    aurora::Memory mem;
    std::string err;
    const uint64_t ub = mem.allocate(512, 16, &err);
    const uint64_t sb = mem.allocate(512, 16, &err);
    const uint64_t ob = mem.allocate(512, 16, &err);
    CHECK(ub && sb && ob, "row_major_layout allocations");
    if (!ub || !sb || !ob) return;
    std::vector<uint8_t> inu(512, 0), ins(512, 0), out(512, 0);
    // std140 U: rowmajor mat2 u at 0 (stride 16), rowmajor mat2x3 m at 32,
    // column-major mat2 c at 96.
    put_f32(inu, 0, 1.0f);
    put_f32(inu, 16, 2.0f);
    put_f32(inu, 4, 3.0f);
    put_f32(inu, 20, 4.0f);
    put_f32(inu, 32 + 2 * 16 + 4, 7.0f);  // m[1][2]
    put_f32(inu, 96 + 4, 9.0f);           // c[0][1] column-major
    // std430 S: rowmajor mat2 r at 0 (stride 8), rowmajor mat2 arr[2] at 16
    // (array stride 16), rowmajor mat2x3 rm at 64 (stride 8).
    put_f32(ins, 8, 11.0f);               // r[0][1]
    put_f32(ins, 4, 12.0f);               // r[1][0]
    put_f32(ins, 12, 13.0f);              // r[1][1]
    put_f32(ins, 16 + 16 + 8, 21.0f);     // arr[1][0][1]
    put_f32(ins, 64 + 2 * 8 + 4, 31.0f);  // rm[1][2]
    CHECK(mem.write(ub, inu.data(), inu.size(), &err) &&
              mem.write(sb, ins.data(), ins.size(), &err) &&
              mem.write(ob, out.data(), out.size(), &err),
          err.c_str());
    std::vector<uint8_t> push(16, 0);
    put_f32(push, 4, 42.0f);              // p[1][0]
    put_f32(push, 8, 41.0f);              // p[0][1]
    aurora::Kernel k =
        make_kernel(lr.result, 1, {{{0, 0}, ub}, {{0, 1}, sb}, {{0, 2}, ob}},
                    push);
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult dr = backend->dispatch(k, mem);
    CHECK(dr.ok, "row_major_layout dispatch");
    if (!dr.ok) return;
    CHECK(mem.read(ob, out.data(), out.size(), &err) &&
              mem.read(sb, ins.data(), ins.size(), &err),
          err.c_str());
    const float want_vals[16] = {1.0f, 2.0f, 3.0f, 4.0f, 7.0f, 9.0f,
                                 11.0f, 12.0f, 13.0f, 21.0f, 31.0f, 41.0f,
                                 42.0f, 12.0f, 13.0f, 7.5f};
    int bad = 0;
    for (uint32_t i = 0; i < 16; ++i)
        if (get_f32(out, 4 * i) != want_vals[i]) ++bad;
    // Stored row-major layout: S.r row0 [1,3], row1 [7,4];
    // arr[1] row0 [5,15], row1 [6,8]; O.e row0 [1,5.5], row1 [2,4].
    const float want_r[4] = {1.0f, 3.0f, 7.0f, 4.0f};
    const float want_arr[4] = {5.0f, 15.0f, 6.0f, 8.0f};
    for (uint32_t i = 0; i < 4; ++i) {
        if (get_f32(ins, 4 * i) != want_r[i]) ++bad;
        if (get_f32(ins, 32 + 4 * i) != want_arr[i]) ++bad;
    }
    const float want_e[4] = {1.0f, 5.5f, 2.0f, 4.0f};
    for (uint32_t i = 0; i < 4; ++i)
        if (get_f32(out, 64 + 4 * i) != want_e[i]) ++bad;
    CHECK(bad == 0, ("row_major_layout mismatches: " + std::to_string(bad)).c_str());
    if (bad == 0)
        std::printf("  row_major_layout: uniform/storage/push RowMajor exact\n");

    auto reject = [&](const char* name, const char* needle) {
        const std::vector<uint8_t> badblob = read_file(shader(name));
        CHECK(!badblob.empty(), (std::string(name) + " present").c_str());
        if (badblob.empty()) return;
        aurora::LlvmCompileResult br =
            aurora::compile_spirv_llvm(badblob.data(), badblob.size(), {});
        CHECK(!br.result.ok, (std::string(name) + " rejected").c_str());
        CHECK(br.result.error.find(needle) != std::string::npos,
              (std::string(name) + " diagnostic: " + br.result.error).c_str());
    };
    reject("rowmajor_bad_member.spv",
           "RowMajor decoration requires a matrix");
    reject("rowmajor_missing_stride.spv",
           "RowMajor matrix member is missing a MatrixStride");
    reject("rowmajor_bad_stride.spv",
           "RowMajor MatrixStride must be a multiple");

    const std::vector<uint8_t> uvec2_blob =
        read_file(shader("bda_uvec2.spv"));
    CHECK(!uvec2_blob.empty(), "bda_uvec2.spv present");
    if (!uvec2_blob.empty()) {
        aurora::LlvmCompileResult ur = aurora::compile_spirv_llvm(
            uvec2_blob.data(), uvec2_blob.size(), {});
        CHECK(ur.result.ok, ("bda_uvec2: " + ur.result.error).c_str());
        if (ur.result.ok) {
            CHECK(ur.spirv_ir.find("inttoptr") != std::string::npos &&
                      ur.spirv_ir.find("ptrtoint") != std::string::npos &&
                      ur.spirv_ir.find("lshr i64") != std::string::npos,
                  "uvec2 pointer bitcasts split/rejoin low/high 32-bit words");
        }
    }
}

// G5.xb bounded buffer-device-address lowering and negative matrix.
void test_bda_llvm() {
    const std::vector<uint8_t> blob = read_file(shader("bda_breadth.spv"));
    CHECK(!blob.empty(), "bda_breadth.spv present");
    if (blob.empty()) return;
    aurora::CompileOptions narrow;
    narrow.narrow_addresses = true;
    aurora::LlvmCompileResult wide =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    aurora::LlvmCompileResult rtl =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), narrow);
    maybe_dump("bda_breadth.before.ll", wide.spirv_ir);
    maybe_dump("bda_breadth.after.ll", wide.optimized_ir);
    CHECK(wide.result.ok, ("bda_breadth: " + wide.result.error).c_str());
    CHECK(rtl.result.ok, ("bda_breadth narrow: " +
                          rtl.result.error).c_str());
    if (!wide.result.ok || !rtl.result.ok) return;
    CHECK(wide.result.uses_bda && rtl.result.uses_bda,
          "bda_breadth records uses_bda");
    CHECK(wide.result.bindings.size() == 2, "bda_breadth bindings");
    CHECK(wide.spirv_ir.find("inttoptr") != std::string::npos &&
              wide.spirv_ir.find("ptrtoint") != std::string::npos,
          "BDA IR carries inttoptr/ptrtoint boundary");
    CHECK(rtl.result.listing.find("IMAD.WIDE") != std::string::npos,
          "narrow BDA dynamic address math keeps IMAD.WIDE");
    CHECK(rtl.result.listing.find("LDG.128") != std::string::npos ||
              rtl.result.listing.find("STG.128") != std::string::npos,
          "BDA vector access lowers to 128-bit global memory");
    CHECK(rtl.result.listing.find("BSSY") != std::string::npos &&
              rtl.result.listing.find("BSYNC") != std::string::npos &&
              rtl.result.listing.find("CTRL.7") != std::string::npos,
          "BDA guards emit BSSY/BSYNC/TRAP");
    CHECK(rtl.result.listing.find("SETP.LT64") != std::string::npos &&
              rtl.result.listing.find("SEL64") != std::string::npos,
          "BDA guard uses 64-bit compare/select");

    // S6.3: PhysicalStorageBuffer atomics lower through the guarded
    // 32/64-bit atomic path with the runtime range/alignment guard.
    const std::vector<uint8_t> atomic_blob =
        read_file(shader("bda_atomic.spv"));
    CHECK(!atomic_blob.empty(), "bda_atomic.spv present");
    if (!atomic_blob.empty()) {
        aurora::LlvmCompileResult ar =
            aurora::compile_spirv_llvm(atomic_blob.data(), atomic_blob.size(),
                                       narrow);
        CHECK(ar.result.ok, ("BDA atomic compile: " +
                             ar.result.error).c_str());
        if (ar.result.ok) {
            CHECK(ar.result.listing.find("ATOM") != std::string::npos,
                  "BDA atomic listing contains ATOM");
            CHECK(ar.result.listing.find("BSSY") != std::string::npos &&
                      ar.result.listing.find("BSYNC") != std::string::npos,
                  "BDA atomic accesses carry the runtime guard region");
        }
    }
    const std::vector<uint8_t> graph_blob =
        read_file(shader("bda_graphs.spv"));
    CHECK(!graph_blob.empty(), "bda_graphs.spv present");
    if (!graph_blob.empty()) {
        aurora::LlvmCompileResult gr =
            aurora::compile_spirv_llvm(graph_blob.data(), graph_blob.size(),
                                       narrow);
        CHECK(gr.result.ok, ("BDA graph compile: " +
                             gr.result.error).c_str());
        if (gr.result.ok) {
            CHECK(gr.spirv_ir.find("phi ptr") != std::string::npos ||
                      gr.optimized_ir.find("phi ptr") != std::string::npos,
                  "BDA pointer graph forms a pointer phi");
        }
    }
    const std::vector<uint8_t> batom_blob =
        read_file(shader("bda_atomics.spv"));
    CHECK(!batom_blob.empty(), "bda_atomics.spv present");
    if (!batom_blob.empty()) {
        aurora::LlvmCompileResult br =
            aurora::compile_spirv_llvm(batom_blob.data(), batom_blob.size(),
                                       narrow);
        CHECK(br.result.ok, ("BDA atomics compile: " +
                             br.result.error).c_str());
        if (br.result.ok) {
            CHECK(br.result.listing.find("ATOM.ADD.U32") != std::string::npos &&
                      br.result.listing.find("BAR.SYNC") != std::string::npos,
                  "BDA atomics listing emits ATOM.ADD.U32 and BAR.SYNC");
        }
    }
    const std::vector<uint8_t> pop_blob =
        read_file(shader("bda_ptr_ops.spv"));
    if (!pop_blob.empty()) {
        aurora::LlvmCompileResult pr =
            aurora::compile_spirv_llvm(pop_blob.data(), pop_blob.size(), {});
        CHECK(pr.result.ok, ("BDA pointer ops compile: " +
                             pr.result.error).c_str());
        if (pr.result.ok) {
            CHECK(pr.result.listing.find("SETP.EQ64") != std::string::npos &&
                      pr.result.listing.find("SETP.NE64") != std::string::npos,
                  "BDA pointer compare lowers to 64-bit SETP");
            CHECK(pr.result.listing.find("DIV64") != std::string::npos ||
                      pr.result.listing.find("ISUB64") != std::string::npos,
                  "BDA pointer difference lowers to 64-bit subtraction");

        }
    }

    // Misaligned constant-offset PhysicalStorageBuffer access rejected at
    // compile time (dynamic misalignment faults through the runtime guard).
    const std::string mis_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %p = inttoptr i64 2097152 to ptr\n"
        "  %q = getelementptr i8, ptr %p, i64 4\n"
        "  %v = load i64, ptr %q, align 8\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult mis =
        aurora::llvm_backend::llvm_ir_to_aisa(mis_ir, {}, {}, 0);
    CHECK(!mis.ok, "misaligned PhysicalStorageBuffer load rejected");
    CHECK(mis.error.find("misaligned 8-byte PhysicalStorageBuffer") !=
              std::string::npos,
          "misaligned BDA diagnostic names alignment");

    // PhysicalStorageBuffer atomics lower at the AISA backend boundary too
    // (with the runtime range/alignment guard).
    const std::string atomic_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %p = inttoptr i64 2097152 to ptr\n"
        "  %v = call i32 @aurora.atomic_i32(ptr %p, i32 1, i32 0, "
        "i32 0, i32 4, i32 1, i32 0)\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult ares =
        aurora::llvm_backend::llvm_ir_to_aisa(atomic_ir, {}, {}, 0);
    CHECK(ares.ok, ("PhysicalStorageBuffer atomic IR: " +
                    ares.error).c_str());
    if (ares.ok) {
        bool saw_atom = false, saw_trap = false;
        for (uint64_t w : ares.code) {
            const aurora::aisa::Instr in = aurora::aisa::Instr::decode(w);
            if (in.cls == aurora::aisa::CLS_MEM &&
                in.op_base() == aurora::aisa::mem::ATOM)
                saw_atom = true;
            if (in.cls == aurora::aisa::CLS_CTRL &&
                in.op_base() == aurora::aisa::ctrl::TRAP)
                saw_trap = true;
        }
        CHECK(saw_atom, "direct BDA atomic IR emits ATOM");
        CHECK(saw_trap, "direct BDA atomic IR emits the guard TRAP");
        CHECK(ares.listing.find("ATOM") != std::string::npos &&
                  ares.listing.find("CTRL.7") != std::string::npos,
              "BDA atomic IR emits guarded ATOM");
    }

    // Generic BDA pointer graphs/loops lower through 64-bit pointer phis.
    const std::string phi_ir =
        "define void @main() {\n"
        "entry:\n"
        "  %p = inttoptr i64 2097152 to ptr\n"
        "  %i = call i32 @aurora.global_id_x()\n"
        "  %c = icmp eq i32 %i, 0\n"
        "  br i1 %c, label %a, label %b\n"
        "a:\n"
        "  br label %m\n"
        "b:\n"
        "  br label %m\n"
        "m:\n"
        "  %q = phi ptr [ %p, %a ], [ %p, %b ]\n"
        "  store i32 1, ptr %q, align 4\n"
        "  ret void\n"
        "}\n";
    aurora::llvm_backend::BackendResult ph =
        aurora::llvm_backend::llvm_ir_to_aisa(phi_ir, {}, {}, 0);
    CHECK(ph.ok, ("pointer phi compile: " + ph.error).c_str());
    if (ph.ok) {
        bool saw_mov64 = false;
        for (uint64_t w : ph.code) {
            const aurora::aisa::Instr in = aurora::aisa::Instr::decode(w);
            if (in.cls == aurora::aisa::CLS_SYS &&
                in.op_base() == aurora::aisa::sys::MOV64)
                saw_mov64 = true;
        }
        CHECK(saw_mov64, "pointer phi carries a 64-bit pointer pair");
        CHECK(ph.listing.find("BSSY") != std::string::npos &&
                  ph.listing.find("STG.U32") != std::string::npos,
              "pointer phi graph lowers to guarded store");
    }
}

std::vector<uint8_t> add_source_extension(const std::vector<uint8_t>& blob,
                                          const std::string& ext) {
    if (blob.size() < 20 || (blob.size() % 4) != 0) return {};
    std::vector<uint32_t> w(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
    std::vector<uint32_t> inst;
    const size_t words = (ext.size() + 1 + 3) / 4;
    inst.push_back(static_cast<uint32_t>((1 + words) << 16) | 4u);
    std::vector<uint8_t> bytes(ext.begin(), ext.end());
    bytes.push_back(0);
    bytes.resize(words * 4, 0);
    for (size_t i = 0; i < words; i++) {
        uint32_t v = 0;
        std::memcpy(&v, bytes.data() + i * 4, 4);
        inst.push_back(v);
    }
    std::vector<uint32_t> out;
    out.insert(out.end(), w.begin(), w.begin() + 5);
    out.insert(out.end(), inst.begin(), inst.end());
    out.insert(out.end(), w.begin() + 5, w.end());
    std::vector<uint8_t> res(out.size() * 4);
    std::memcpy(res.data(), out.data(), res.size());
    return res;
}

void test_cache_policy_metadata() {
    auto compile_blob = [](const std::vector<uint8_t>& blob,
                           aurora::CompileResult* out) {
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        if (out) *out = lr.result;
        return lr;
    };
    const std::vector<uint8_t> vec = read_file(shader("vecadd.spv"));
    const std::vector<uint8_t> tex =
        read_file(shader("texture_sample.frag.spv"));
    CHECK(!vec.empty() && !tex.empty(), "cache policy shader inputs present");
    auto check_mem = [](const aurora::CompileResult& cr, uint32_t pol) {
        if (!cr.ok) return false;
        int tagged = 0, total = 0;
        for (uint64_t w : cr.code) {
            const aurora::aisa::Instr ins = aurora::aisa::Instr::decode(w);
            if (ins.cls == aurora::aisa::CLS_MEM) {
                const uint8_t op = ins.op_base();
                if (op == aurora::aisa::mem::LDG ||
                    op == aurora::aisa::mem::STG ||
                    op == aurora::aisa::mem::LD ||
                    op == aurora::aisa::mem::ST ||
                    op == aurora::aisa::mem::LDG_128 ||
                    op == aurora::aisa::mem::STG_128) {
                    total++;
                    if ((ins.rc & 0x1F) == pol) tagged++;
                }
            }
        }
        return total > 0 && tagged == total;
    };
    auto check_tex = [](const aurora::CompileResult& cr, uint32_t pol) {
        if (!cr.ok) return false;
        int tagged = 0, total = 0;
        for (uint64_t w : cr.code) {
            const aurora::aisa::Instr ins = aurora::aisa::Instr::decode(w);
            if (ins.cls == aurora::aisa::CLS_TEX) {
                const uint8_t op = ins.op_base();
                if (op == aurora::aisa::tex::TEX ||
                    op == aurora::aisa::tex::TXL ||
                    op == aurora::aisa::tex::TLD ||
                    op == aurora::aisa::tex::TEX_GRAD ||
                    op == aurora::aisa::tex::TEX_CUBE) {
                    total++;
                    const uint32_t enc = (ins.sat ? 4u : 0u) |
                                         (ins.abs_a ? 2u : 0u) |
                                         (ins.neg_a ? 1u : 0u);
                    if (enc == pol && !ins.abs_b && !ins.neg_b) tagged++;
                }
            }
        }
        return total > 0 && tagged == total;
    };
    {
        auto lr = compile_blob(add_source_extension(
            vec, "AURORA.cache_policy=evict_first"), nullptr);
        CHECK(lr.result.ok, lr.result.error.c_str());
        CHECK(check_mem(lr.result, 2), "memory instructions carry policy 2");
        std::printf("  cache_policy: vecadd metadata emits rc=2 on LDG/STG\n");
    }
    {
        auto lr = compile_blob(add_source_extension(
            tex, "AURORA.cache_policy=no_allocate"), nullptr);
        CHECK(lr.result.ok, lr.result.error.c_str());
        CHECK(check_tex(lr.result, 3), "texture instructions carry policy 3");
        std::printf("  cache_policy: texture metadata emits TEX sideband 3\n");
    }
    {
        auto lr = compile_blob(add_source_extension(
            vec, "AURORA.cache_policy=2"), nullptr);
        CHECK(lr.result.ok && check_mem(lr.result, 2),
              "numeric cache_policy=2 accepted");
    }
    {
        auto lr = compile_blob(add_source_extension(
            vec, "AURORA.cache_policy=4"), nullptr);
        CHECK(!lr.result.ok &&
                  lr.result.error.find("invalid AURORA.cache_policy") !=
                      std::string::npos,
              "reserved cache_policy=4 rejected loudly");
        auto bad = compile_blob(add_source_extension(
            vec, "AURORA.cache_policy=bogus"), nullptr);
        CHECK(!bad.result.ok &&
                  bad.result.error.find("invalid AURORA.cache_policy") !=
                      std::string::npos,
              "malformed cache_policy spelling rejected loudly");
        auto conflict = add_source_extension(
            add_source_extension(vec, "AURORA.cache_policy=default"),
            "AURORA.cache_policy=evict_first");
        auto cf = compile_blob(conflict, nullptr);
        CHECK(!cf.result.ok &&
                  cf.result.error.find("conflicting AURORA.cache_policy") !=
                      std::string::npos,
              "conflicting cache_policy declarations rejected loudly");
    }
    {
        aurora::CompileResult plain;
        compile_blob(vec, &plain);
        int rc_nonzero = 0;
        for (uint64_t w : plain.code) {
            const auto ins = aurora::aisa::Instr::decode(w);
            if (ins.cls == aurora::aisa::CLS_MEM &&
                (ins.op_base() == aurora::aisa::mem::LDG ||
                 ins.op_base() == aurora::aisa::mem::STG) &&
                ins.rc != 0)
                rc_nonzero++;
        }
        CHECK(plain.ok && rc_nonzero == 0,
              "default shader emits inherit policy (rc=0)");

    }
}

// ---------------------------------------------------------------------------
// Core shader feature slice: scalar/std430 block layouts, workgroup zero
// initialization, demote-to-helper-invocation and terminate-invocation.
// ---------------------------------------------------------------------------

static bool run_two_buffer_kernel(const aurora::CompileResult& cr,
                                  uint32_t grid_x,
                                  const std::vector<uint8_t>& b0_init,
                                  const std::vector<uint8_t>& b1_init,
                                  std::vector<uint8_t>* b0_out,
                                  std::vector<uint8_t>* b1_out) {
    aurora::Memory mem;
    std::string err;
    const size_t s0 = std::max<size_t>(b0_init.size(), 16);
    const size_t s1 = std::max<size_t>(b1_init.size(), 16);
    const uint64_t a = mem.allocate(s0, 16, &err);
    const uint64_t b = mem.allocate(s1, 16, &err);
    if (!a || !b) return false;
    std::vector<uint8_t> i0(s0, 0), i1(s1, 0);
    std::memcpy(i0.data(), b0_init.data(), b0_init.size());
    std::memcpy(i1.data(), b1_init.data(), b1_init.size());
    if (!mem.write(a, i0.data(), i0.size(), &err) ||
        !mem.write(b, i1.data(), i1.size(), &err))
        return false;
    aurora::Kernel k;
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    k.launch.grid[0] = grid_x;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = cr.local_size[0];
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    const uint64_t addrs[2] = {a, b};
    const size_t sizes[2] = {s0, s1};
    for (size_t i = 0; i < cr.bindings.size() && i < 2; ++i) {
        put_u64(k.constants, cr.bindings[i].const_bank_offset, addrs[i]);
        put_u64(k.constants, cr.bindings[i].const_bank_offset + 8, sizes[i]);
    }
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "two-buffer dispatch: %s\n",
                     r.fault.message.c_str());
        return false;
    }
    b0_out->assign(s0, 0);
    b1_out->assign(s1, 0);
    return mem.read(a, b0_out->data(), b0_out->size(), &err) &&
           mem.read(b, b1_out->data(), b1_out->size(), &err);
}

// Launch a fragment shader directly through the AISA backend with the
// canonical graphics staging ABI and one storage-buffer binding.
static bool run_fragment_stage(const aurora::CompileResult& cr,
                               uint32_t invocations,
                               const std::vector<uint8_t>& frag_in,
                               const std::vector<uint8_t>& ssbo_init,
                               std::vector<uint8_t>* frag_out,
                               std::vector<uint8_t>* ssbo_out) {
    const aurora::GraphicsInfo& gi = cr.graphics;
    if (gi.stage != aurora::GraphicsInfo::Fragment) return false;
    aurora::Memory mem;
    std::string err;
    const uint64_t in = mem.allocate(frag_in.size(), 16, &err);
    const size_t out_bytes =
        static_cast<size_t>(invocations) * std::max(gi.output_stride, 16u);
    const size_t sb_bytes = std::max<size_t>(ssbo_init.size(), 16);
    const uint64_t out = mem.allocate(out_bytes, 16, &err);
    const uint64_t sb = mem.allocate(sb_bytes, 16, &err);
    if (!in || !out || !sb) return false;
    std::vector<uint8_t> zero_out(out_bytes, 0);
    std::vector<uint8_t> sbz(sb_bytes, 0);
    std::memcpy(sbz.data(), ssbo_init.data(), ssbo_init.size());
    if (!mem.write(in, frag_in.data(), frag_in.size(), &err) ||
        !mem.write(out, zero_out.data(), zero_out.size(), &err) ||
        !mem.write(sb, sbz.data(), sbz.size(), &err))
        return false;
    aurora::Kernel k;
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    const uint32_t block = cr.local_size[0] ? cr.local_size[0] : 1;
    k.launch.grid[0] = (invocations + block - 1) / block;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = block;
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    put_u64(k.constants, aurora::abi::GRAPHICS_IN_BASE, in);
    put_u32(k.constants, aurora::abi::GRAPHICS_IN_STRIDE, gi.input_stride);
    put_u64(k.constants, aurora::abi::GRAPHICS_OUT_BASE, out);
    put_u32(k.constants, aurora::abi::GRAPHICS_OUT_STRIDE, gi.output_stride);
    put_u32(k.constants, aurora::abi::GRAPHICS_INVOCATION_COUNT, invocations);
    put_u32(k.constants, aurora::abi::GRAPHICS_VERTEX_INDEX_BASE, 0);
    for (const auto& b : cr.bindings)
        if (b.set == 0 && b.binding == 0) {
            put_u64(k.constants, b.const_bank_offset, sb);
            put_u64(k.constants, b.const_bank_offset + 8, sb_bytes);
        }
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "fragment stage dispatch: %s\n",
                     r.fault.message.c_str());
        return false;
    }
    frag_out->assign(out_bytes, 0);
    ssbo_out->assign(sb_bytes, 0);
    return mem.read(out, frag_out->data(), frag_out->size(), &err) &&
           mem.read(sb, ssbo_out->data(), ssbo_out->size(), &err);
}

void test_shader_layout_features() {
    const std::vector<uint8_t> scalar_blob = read_file(shader("scalar_layout.spv"));
    CHECK(!scalar_blob.empty(), "scalar_layout.spv present");
    if (!scalar_blob.empty()) {
        aurora::LlvmCompileResult off = aurora::compile_spirv_llvm(
            scalar_blob.data(), scalar_blob.size(), {});
        CHECK(!off.result.ok, "scalar layout rejected without feature");
        CHECK(off.result.error.find("scalar") != std::string::npos,
              "scalar layout rejection names the layout feature");
        aurora::CompileOptions only_ubs;
        only_ubs.uniform_buffer_standard_layout = true;
        aurora::LlvmCompileResult off2 = aurora::compile_spirv_llvm(
            scalar_blob.data(), scalar_blob.size(), only_ubs);
        CHECK(!off2.result.ok,
              "scalar storage-block layout still rejected with only UBSL");
        aurora::CompileOptions on;
        on.scalar_block_layout = true;
        aurora::LlvmCompileResult lr = aurora::compile_spirv_llvm(
            scalar_blob.data(), scalar_blob.size(), on);
        CHECK(lr.result.ok, ("scalar_layout: " + lr.result.error).c_str());
        if (lr.result.ok) {
            // U buffer offsets: vec3@0, float@12, vec2[2]@16, mat3@32
            // (MatrixStride 12); B: pad@0, vec4@4, vec3@20, arr@32, vec2@44.
            std::vector<uint8_t> in(512, 0), binit(512, 0), uout, bout;
            write_f32(&in, 0, 1.0f);
            write_f32(&in, 4, 2.0f);
            write_f32(&in, 8, 3.0f);
            write_f32(&in, 12, 4.0f);
            write_f32(&in, 16, 5.0f);
            write_f32(&in, 20, 6.0f);
            write_f32(&in, 24, 7.0f);
            write_f32(&in, 28, 8.0f);
            write_f32(&in, 32 + 12 + 8, 9.0f);   // m[1][2]
            write_f32(&in, 32 + 24 + 0, 10.0f);  // m[2][0]
            write_f32(&binit, 0, 3.0f);          // pad
            bool ran = run_two_buffer_kernel(lr.result, 1, in, binit,
                                              &uout, &bout);
            CHECK(ran, "scalar_layout dispatch");
            if (ran) {
                const float want_v4[4] = {5.0f, 9.0f, 12.0f, 2.0f};
                const float want_v3[3] = {5.0f, 6.0f, 10.0f};
                int bad = 0;
                for (int i = 0; i < 4; ++i)
                    if (read_f32(bout, 4 + 4 * i) != want_v4[i]) ++bad;
                for (int i = 0; i < 3; ++i)
                    if (read_f32(bout, 20 + 4 * i) != want_v3[i]) ++bad;
                if (read_f32(bout, 32 + 4) != 5.0f) ++bad;
                if (read_f32(bout, 44) != 7.0f ||
                    read_f32(bout, 48) != 8.0f)
                    ++bad;
                CHECK(bad == 0,
                      ("scalar_layout mismatches: " + std::to_string(bad))
                          .c_str());
                if (bad == 0)
                    std::printf("  scalar_layout/LLVM: %zu words, "
                                "misaligned vec4 + scalar arrays/matrices exact\n",
                                lr.result.code.size());
            }
        }
    }

    const std::vector<uint8_t> ubsl_blob = read_file(shader("ubsl_std430.spv"));
    CHECK(!ubsl_blob.empty(), "ubsl_std430.spv present");
    if (!ubsl_blob.empty()) {
        aurora::LlvmCompileResult off = aurora::compile_spirv_llvm(
            ubsl_blob.data(), ubsl_blob.size(), {});
        CHECK(!off.result.ok, "std430 uniform block rejected by default");
        CHECK(off.result.error.find("uniformBufferStandardLayout") !=
                  std::string::npos,
              "std430 uniform block rejection names UBSL/scalar features");
        aurora::CompileOptions on;
        on.uniform_buffer_standard_layout = true;
        aurora::LlvmCompileResult lr = aurora::compile_spirv_llvm(
            ubsl_blob.data(), ubsl_blob.size(), on);
        CHECK(lr.result.ok, ("ubsl_std430: " + lr.result.error).c_str());
        if (lr.result.ok) {
            // std430 U: float arr[3]@0 (stride4), vec2 v2[2]@16 (stride8),
            // mat2 m@32 (stride8), vec4 v4@48.
            std::vector<uint8_t> in(512, 0), binit(512, 0), uout, bout;
            write_f32(&in, 4, 2.0f);              // arr[1]
            write_f32(&in, 16 + 8 + 4, 7.0f);     // v2[1].y
            write_f32(&in, 32 + 8 + 0, 10.0f);    // m[1][0]
            write_f32(&in, 48 + 8, 14.0f);        // v4.z
            bool ran = run_two_buffer_kernel(lr.result, 1, in, binit,
                                              &uout, &bout);
            CHECK(ran, "ubsl_std430 dispatch");
            if (ran) {
                const float want[4] = {2.0f, 7.0f, 10.0f, 14.0f};
                int bad = 0;
                for (int i = 0; i < 4; ++i)
                    if (read_f32(bout, 4 * i) != want[i]) ++bad;
                CHECK(bad == 0,
                      ("ubsl_std430 mismatches: " + std::to_string(bad))
                          .c_str());
                if (bad == 0)
                    std::printf("  ubsl_std430/LLVM: %zu words, "
                                "std430 UBO offsets exact\n",
                                lr.result.code.size());
            }
        }
    }
}

void test_workgroup_zero_initialize() {
    const std::vector<uint8_t> blob =
        read_file(shader("zero_workgroup.spv"));
    CHECK(!blob.empty(), "zero_workgroup.spv present");
    if (blob.empty()) return;
    aurora::LlvmCompileResult off =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(!off.result.ok, "workgroup null initializer rejected without feature");
    CHECK(off.result.error.find("shaderZeroInitializeWorkgroupMemory") !=
              std::string::npos,
          "workgroup zero-init rejection names the feature");
    aurora::CompileOptions on;
    on.shader_zero_initialize_workgroup_memory = true;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), on);
    CHECK(lr.result.ok, ("zero_workgroup: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    CHECK(lr.result.smem_bytes >= 4 && lr.result.smem_bytes <= 64,
          "zero_workgroup shared allocation size");
    CHECK(lr.result.listing.find("BAR.SYNC") != std::string::npos,
          "zero_workgroup emits a workgroup barrier after zeroing");
    // 2 workgroups x 8 invocations; each workgroup writes 18 words.
    std::vector<uint8_t> in(36 * 4, 0xFF), out;
    uint64_t insns = 0;
    bool ran = run_buffer_kernel(lr.result, in, &out, &insns, 2);
    CHECK(ran, "zero_workgroup dispatch");
    if (!ran) return;
    int bad = 0;
    for (uint32_t wg = 0; wg < 2; ++wg) {
        const uint32_t base = wg * 18;
        uint32_t w = 0;
        auto word = [&](uint32_t i) {
            std::memcpy(&w, out.data() + 4 * i, 4);
            return w;
        };
        if (word(base + 0) != 0u || word(base + 1) != 0u) ++bad;
        for (uint32_t l = 0; l < 8; ++l) {
            if (word(base + 2 + l) != 42u) ++bad;
            if (word(base + 10 + l) != 7u) ++bad;
        }
    }
    CHECK(bad == 0,
          ("zero_workgroup mismatches: " + std::to_string(bad)).c_str());
    if (bad == 0)
        std::printf("  zero_workgroup/LLVM: %zu words, 2 workgroups exact\n",
                    lr.result.code.size());
}

void test_demote_and_terminate() {
    // ---- OpDemoteToHelperInvocation ----
    const std::vector<uint8_t> demote_blob =
        read_file(shader("demote_helper.spv"));
    CHECK(!demote_blob.empty(), "demote_helper.spv present");
    if (!demote_blob.empty()) {
        aurora::LlvmCompileResult off = aurora::compile_spirv_llvm(
            demote_blob.data(), demote_blob.size(), {});
        CHECK(!off.result.ok, "demote rejected without feature");
        CHECK(off.result.error.find("shaderDemoteToHelperInvocation") !=
                  std::string::npos,
              "demote rejection names the feature");
        aurora::CompileOptions on;
        on.shader_demote_to_helper_invocation = true;
        on.graphics_block = 2;
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(demote_blob.data(), demote_blob.size(),
                                       on);
        CHECK(lr.result.ok, ("demote_helper: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.graphics.stage == aurora::GraphicsInfo::Fragment,
                  "demote shader is fragment");
            CHECK(lr.result.graphics.has_discard,
                  "demote reserves discard-status output");
            CHECK(lr.result.graphics.input_stride == 32,
                  "demote shader FragCoord-only input stride");
            // Two fragments with FragCoord.x = 0 and 1.  Lane 0 demotes in a
            // helper function; its SSBO store/atomic must be suppressed while
            // lane 1 performs both.
            std::vector<uint8_t> fin(2 * 32, 0), fout, sout;
            put_u32(fin, 0, 0);
            put_u32(fin, 32, 1);
            std::vector<uint8_t> ssbo(16, 0);
            bool ran = run_fragment_stage(lr.result, 2, fin, ssbo, &fout,
                                          &sout);
            CHECK(ran, "demote_helper fragment dispatch");
            if (ran) {
                const uint32_t stride = lr.result.graphics.output_stride;
                const uint32_t doff = lr.result.graphics.discard_offset;
                uint32_t disc0 = 0, disc1 = 0, stored = 0, atom = 0;
                std::memcpy(&disc0, fout.data() + doff, 4);
                std::memcpy(&disc1, fout.data() + stride + doff, 4);
                std::memcpy(&stored, sout.data() + 0, 4);
                std::memcpy(&atom, sout.data() + 4, 4);
                CHECK(disc0 != 0 && disc1 == 0,
                      "demoted lane carries discard status only");
                CHECK(stored == 11u,
                      "demoted lane SSBO store suppressed (lane 1 wrote 11)");
                CHECK(atom == 1u,
                      "demoted lane atomic suppressed (one increment only)");
                CHECK(read_f32(fout, 0) == 1.0f &&
                          read_f32(fout, stride) == 2.0f,
                      "HelperInvocation / IsHelperInvocationEXT state exact");
                if (disc0 != 0 && disc1 == 0 && stored == 11u && atom == 1u)
                    std::printf("  demote_helper/LLVM: %zu words, helper "
                                "state + side-effect suppression exact\n",
                                lr.result.code.size());
            }
        }
    }

    // ---- OpTerminateInvocation ----
    const std::vector<uint8_t> term_blob =
        read_file(shader("terminate_invocation.spv"));
    CHECK(!term_blob.empty(), "terminate_invocation.spv present");
    if (!term_blob.empty()) {
        aurora::LlvmCompileResult off = aurora::compile_spirv_llvm(
            term_blob.data(), term_blob.size(), {});
        CHECK(!off.result.ok, "terminate rejected without feature");
        CHECK(off.result.error.find("shaderTerminateInvocation") !=
                  std::string::npos,
              "terminate rejection names the feature");
        aurora::CompileOptions on;
        on.shader_terminate_invocation = true;
        on.graphics_block = 2;
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(term_blob.data(), term_blob.size(),
                                       on);
        CHECK(lr.result.ok,
              ("terminate_invocation: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.listing.find("KILL") != std::string::npos,
                  "OpTerminateInvocation lowers to AISA KILL");
            std::vector<uint8_t> fin(2 * 32, 0), fout, sout;
            put_u32(fin, 0, 0);
            put_u32(fin, 32, 1);
            std::vector<uint8_t> ssbo(16, 0);
            bool ran = run_fragment_stage(lr.result, 2, fin, ssbo, &fout,
                                          &sout);
            CHECK(ran, "terminate_invocation fragment dispatch");
            if (ran) {
                const uint32_t stride = lr.result.graphics.output_stride;
                const uint32_t doff = lr.result.graphics.discard_offset;
                uint32_t disc0 = 0, disc1 = 0, before = 0, after = 0;
                std::memcpy(&disc0, fout.data() + doff, 4);
                std::memcpy(&disc1, fout.data() + stride + doff, 4);
                std::memcpy(&before, sout.data() + 0, 4);
                std::memcpy(&after, sout.data() + 4, 4);
                CHECK(disc0 != 0 && disc1 == 0,
                      "terminated lane carries discard status only");
                CHECK(before == 7u,
                      "store before terminate commits");
                CHECK(after == 11u,
                      "store after terminate is skipped for terminated lane");
                CHECK(read_f32(fout, stride) == 3.0f,
                      "surviving lane writes its colour");
                if (disc0 != 0 && disc1 == 0 && before == 7u &&
                    after == 11u)
                    std::printf("  terminate_invocation/LLVM: %zu words, "
                                "immediate terminate semantics exact\n",
                                lr.result.code.size());
            }
        }
    }
}

void test_fragment_outputs() {
    aurora::CompileOptions opts;
    opts.graphics_block = 1;
    auto compile_path = [&](const char* name) {
        const std::vector<uint8_t> blob = read_file(shader(name));
        CHECK(!blob.empty(), (std::string(name) + " present").c_str());
        if (blob.empty()) return aurora::LlvmCompileResult{};
        return aurora::compile_spirv_llvm(blob.data(), blob.size(), opts);
    };
    auto run_one = [&](const aurora::CompileResult& cr,
                       std::vector<uint8_t>* fout) {
        std::vector<uint8_t> fin(
            static_cast<size_t>(cr.graphics.input_stride ? cr.graphics.input_stride
                                                          : 32u),
            0);
        std::vector<uint8_t> sout;
        return run_fragment_stage(cr, 1, fin, {}, fout, &sout);
    };
    auto find_var = [](const aurora::GraphicsInfo& gi, uint32_t loc,
                       uint32_t idx, uint32_t comp)
        -> const aurora::StageVarying* {
        for (const aurora::StageVarying& v : gi.fragment_outputs)
            if (v.location == loc && v.index == idx &&
                v.component == comp)
                return &v;
        return nullptr;
    };
    auto expect_float = [&](const std::vector<uint8_t>& out, size_t off,
                            float want, const char* label) {
        CHECK(read_f32(out, off) == want, label);
    };

    {
        aurora::LlvmCompileResult lr =
            compile_path("frag_out_scalar.frag.spv");
        CHECK(lr.result.ok, ("frag_out_scalar: " + lr.result.error).c_str());
        if (lr.result.ok) {
            const aurora::GraphicsInfo& gi = lr.result.graphics;
            CHECK(gi.fragment_outputs.size() == 1,
                  "scalar output recorded");
            const aurora::StageVarying* v = find_var(gi, 0, 0, 0);
            CHECK(v && v->components == 1 &&
                      v->scalar == aurora::StageScalar::Float32,
                  "scalar output metadata location/component/type");
            CHECK(gi.output_stride == 16, "scalar output stride 16");
            std::vector<uint8_t> fout;
            CHECK(run_one(lr.result, &fout), "scalar fragment dispatch");
            if (fout.size() >= 16) {
                expect_float(fout, 0, 0.5f, "scalar R written");
                expect_float(fout, 4, 0.0f, "scalar G deterministic zero");
                expect_float(fout, 8, 0.0f, "scalar B deterministic zero");
                expect_float(fout, 12, 0.0f, "scalar A deterministic zero");
            }
        }
    }
    {
        aurora::LlvmCompileResult lr =
            compile_path("frag_out_vec2.frag.spv");
        CHECK(lr.result.ok, ("frag_out_vec2: " + lr.result.error).c_str());
        if (lr.result.ok) {
            const aurora::GraphicsInfo& gi = lr.result.graphics;
            const aurora::StageVarying* v = find_var(gi, 0, 0, 0);
            CHECK(v && v->components == 2 &&
                      v->scalar == aurora::StageScalar::Float32,
                  "vec2 output metadata");
            CHECK(gi.output_stride == 16, "vec2 output stride 16");
            std::vector<uint8_t> fout;
            CHECK(run_one(lr.result, &fout), "vec2 fragment dispatch");
            if (fout.size() >= 16) {
                expect_float(fout, 0, 0.25f, "vec2 R written");
                expect_float(fout, 4, 0.5f, "vec2 G written");
                expect_float(fout, 8, 0.0f, "vec2 B deterministic zero");
                expect_float(fout, 12, 0.0f, "vec2 A deterministic zero");
            }
        }
    }
    {
        aurora::LlvmCompileResult lr =
            compile_path("frag_out_vec3.frag.spv");
        CHECK(lr.result.ok, ("frag_out_vec3: " + lr.result.error).c_str());
        if (lr.result.ok) {
            const aurora::GraphicsInfo& gi = lr.result.graphics;
            const aurora::StageVarying* v = find_var(gi, 0, 0, 0);
            CHECK(v && v->components == 3 &&
                      v->scalar == aurora::StageScalar::Float32,
                  "vec3 output metadata");
            std::vector<uint8_t> fout;
            CHECK(run_one(lr.result, &fout), "vec3 fragment dispatch");
            if (fout.size() >= 16) {
                expect_float(fout, 0, 0.25f, "vec3 R written");
                expect_float(fout, 4, 0.5f, "vec3 G written");
                expect_float(fout, 8, 0.75f, "vec3 B written");
                expect_float(fout, 12, 0.0f, "vec3 A deterministic zero");
            }
        }
    }
    {
        aurora::LlvmCompileResult lr =
            compile_path("frag_out_pack.frag.spv");
        CHECK(lr.result.ok, ("frag_out_pack: " + lr.result.error).c_str());
        if (lr.result.ok) {
            const aurora::GraphicsInfo& gi = lr.result.graphics;
            CHECK(gi.fragment_outputs.size() == 4,
                  "Component-packed outputs recorded individually");
            const aurora::StageVarying* r = find_var(gi, 0, 0, 0);
            const aurora::StageVarying* gb = find_var(gi, 0, 0, 1);
            const aurora::StageVarying* a = find_var(gi, 0, 0, 3);
            const aurora::StageVarying* l1 = find_var(gi, 1, 0, 0);
            CHECK(r && r->components == 1 && gb && gb->components == 2 &&
                      a && a->components == 1 && l1 && l1->components == 2,
                  "Component-packed metadata locations/components");
            CHECK(r && gb && a && l1 &&
                      r->scalar == aurora::StageScalar::Float32 &&
                      gb->scalar == aurora::StageScalar::Float32 &&
                      a->scalar == aurora::StageScalar::Float32 &&
                      l1->scalar == aurora::StageScalar::Float32,
                  "Component-packed scalar metadata");
            CHECK(gi.output_stride == 32,
                  "Component-packed two-location output stride");
            std::vector<uint8_t> fout;
            CHECK(run_one(lr.result, &fout), "Component-packed dispatch");
            if (fout.size() >= 32) {
                expect_float(fout, 0, 0.25f, "packed R from scalar");
                expect_float(fout, 4, 0.5f, "packed G from vec2");
                expect_float(fout, 8, 0.75f, "packed B from vec2");
                expect_float(fout, 12, 1.0f, "packed A from scalar");
                expect_float(fout, 16, 0.125f, "location 1 R from vec2");
                expect_float(fout, 20, 0.375f, "location 1 G from vec2");
                expect_float(fout, 24, 0.0f, "location 1 B zero");
                expect_float(fout, 28, 0.0f, "location 1 A zero");
            }
        }
    }
    {
        aurora::LlvmCompileResult lr =
            compile_path("frag_out_pack_u.frag.spv");
        CHECK(lr.result.ok, ("frag_out_pack_u: " + lr.result.error).c_str());
        if (lr.result.ok) {
            const aurora::GraphicsInfo& gi = lr.result.graphics;
            const aurora::StageVarying* v = find_var(gi, 0, 0, 0);
            CHECK(v && v->scalar == aurora::StageScalar::UInt32 &&
                      v->components == 1 && gi.fragment_outputs.size() == 3,
                  "unsigned Component-packed metadata");
            std::vector<uint8_t> fout;
            CHECK(run_one(lr.result, &fout),
                  "unsigned Component-packed dispatch");
            if (fout.size() >= 16) {
                uint32_t vals[4] = {0, 0, 0, 0};
                std::memcpy(vals, fout.data(), 16);
                CHECK(vals[0] == 1u && vals[1] == 2u && vals[2] == 3u &&
                          vals[3] == 4u,
                      "unsigned Component-packed component words exact");
            }
        }
    }
    {
        aurora::LlvmCompileResult lr =
            compile_path("frag_out_dual_pack.frag.spv");
        CHECK(lr.result.ok,
              ("frag_out_dual_pack: " + lr.result.error).c_str());
        if (lr.result.ok) {
            const aurora::GraphicsInfo& gi = lr.result.graphics;
            CHECK(gi.has_dual_source, "packed dual-source flag");
            CHECK(gi.dual_source_offset == 16 &&
                      gi.output_stride == 32,
                  "packed dual-source slots");
            int s0 = 0, s1 = 0;
            for (const aurora::StageVarying& v : gi.fragment_outputs) {
                if (v.location != 0) continue;
                if (v.index == 0) ++s0;
                if (v.index == 1) ++s1;
            }
            CHECK(s0 == 4 && s1 == 4,
                  "packed dual-source outputs record Index 0/1");
            const aurora::StageVarying* first2 =
                find_var(gi, 0, 1, 2);
            CHECK(first2 && first2->components == 1 &&
                      first2->scalar == aurora::StageScalar::Float32,
                  "dual-source component 2 metadata recorded");
            std::vector<uint8_t> fout;
            CHECK(run_one(lr.result, &fout), "packed dual-source dispatch");
            if (fout.size() >= 32) {
                expect_float(fout, 0, 0.1f, "dual source0 R");
                expect_float(fout, 4, 0.2f, "dual source0 G");
                expect_float(fout, 8, 0.3f, "dual source0 B");
                expect_float(fout, 12, 0.4f, "dual source0 A");
                expect_float(fout, 16, 0.5f, "dual source1 R");
                expect_float(fout, 20, 0.6f, "dual source1 G");
                expect_float(fout, 24, 0.7f, "dual source1 B");
                expect_float(fout, 28, 0.8f, "dual source1 A");
            }
        }
    }
    {
        aurora::LlvmCompileResult lr =
            compile_path("frag_out_partial.frag.spv");
        CHECK(lr.result.ok, ("frag_out_partial: " + lr.result.error).c_str());
        if (lr.result.ok) {
            const aurora::GraphicsInfo& gi = lr.result.graphics;
            CHECK(gi.fragment_outputs.size() == 2,
                  "partial Component packing metadata");
            std::vector<uint8_t> fout;
            CHECK(run_one(lr.result, &fout), "partial Component dispatch");
            if (fout.size() >= 16) {
                expect_float(fout, 0, 0.25f, "partial R written");
                expect_float(fout, 4, 0.5f, "partial G written");
                expect_float(fout, 8, 0.0f, "partial B zero");
                expect_float(fout, 12, 0.0f, "partial A zero");
            }
        }
    }
    // Negative compiler matrix: invalid Component bounds/overlap, mixed
    // numeric types at one Location, dual-source Index rules and Component
    // decorations on non-fragment-output interfaces.
    {
        aurora::LlvmCompileResult lr =
            compile_path("frag_out_in_component.frag.spv");
        CHECK(!lr.result.ok,
              "Component decoration on fragment input rejected");
        CHECK(lr.result.error.find("Component decoration on graphics input") !=
                  std::string::npos,
              "fragment input Component diagnostic");
    }
    {
        aurora::LlvmCompileResult lr =
            compile_path("frag_out_vert_component.vert.spv");
        CHECK(!lr.result.ok,
              "Component decoration on vertex output rejected");
        CHECK(lr.result.error.find("only supported on fragment outputs") !=
                  std::string::npos,
              "vertex output Component diagnostic");
    }
    auto check_reject = [&](const std::vector<uint8_t>& blob,
                            const char* needle, const char* label) {
        CHECK(!blob.empty(), (std::string(label) + " blob present").c_str());
        if (blob.empty()) return;
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), opts);
        CHECK(!lr.result.ok, label);
        CHECK(lr.result.error.find(needle) != std::string::npos,
              (std::string(label) + ": " + lr.result.error).c_str());
    };
    {
        std::vector<uint8_t> blob = read_file(shader("frag_out_pack.frag.spv"));
        CHECK(patch_spirv_decoration_literal(blob, 31, 3, 4),
              "patch Component to 4");
        check_reject(blob, "must be 0..3",
                     "Component value > 3 rejected");
    }
    {
        std::vector<uint8_t> blob = read_file(shader("frag_out_pack.frag.spv"));
        CHECK(patch_spirv_decoration_literal(blob, 31, 1, 3),
              "patch Component sum > 4");
        check_reject(blob, "exceeds the 4-component Location width",
                     "Component + vector width > 4 rejected");
    }
    {
        std::vector<uint8_t> blob = read_file(shader("frag_out_pack.frag.spv"));
        CHECK(patch_spirv_decoration_literal(blob, 31, 3, 1),
              "patch Component overlap");
        check_reject(blob, "overlaps another fragment output",
                     "overlapping Component slots rejected");
    }
    {
        std::vector<uint8_t> blob =
            read_file(shader("frag_out_two_types.frag.spv"));
        CHECK(patch_spirv_decoration_literal(blob, 30, 1, 0),
              "patch Location to collide types");
        check_reject(blob, "same numeric type",
                     "mixed numeric types in one Location rejected");
    }
    {
        std::vector<uint8_t> blob =
            read_file(shader("frag_out_dual_pack.frag.spv"));
        CHECK(patch_spirv_decoration_literal(blob, 30, 0, 1),
              "patch dual Location to 1");
        check_reject(blob, "Index=1 requires Location 0",
                     "dual-source Index 1 outside Location 0 rejected");
    }
    {
        std::vector<uint8_t> blob =
            read_file(shader("frag_out_dual_pack.frag.spv"));
        CHECK(patch_spirv_decoration_literal(blob, 32, 1, 0),
              "patch dual Index to 0");
        check_reject(blob, "overlaps another fragment output",
                     "dual-source Index 0/1 collision rejected");
    }
    std::printf("  fragment_outputs/LLVM: scalar/vec2/vec3, Component packing, "
                "dual-source Index and negative matrix ok\n");
}

}  // namespace

// Bounded shared-atomic OpAtomicIAdd SPIR-V module.  LLVM opt annotates the
// @aurora.shared call result as `ptr nonnull` at the atomic call; the backend
// must skip the parameter attribute and emit ATOMS rather than treating
// `nonnull` as an integer operand.
std::vector<uint8_t> shared_atomic_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 19u, 0u};
    ins(17, {1});                       // OpCapability Shader
    ins(14, {0, 1});                    // OpMemoryModel Logical GLSL450
    ins(15, {5, 13, 0x6e69616du});       // OpEntryPoint GLCompute %main "main"
    ins(16, {13, 17, 1, 1, 1});          // OpExecutionMode LocalSize 1 1 1
    ins(71, {4, 6, 4});                  // OpDecorate %arr ArrayStride 4
    ins(72, {5, 0, 35, 0});              // OpMemberDecorate %block 0 Offset 0
    ins(71, {11, 34, 0});                // OpDecorate %buf DescriptorSet 0
    ins(71, {11, 33, 0});                // OpDecorate %buf Binding 0
    ins(19, {1});                        // OpTypeVoid %void
    ins(33, {2, 1});                     // OpTypeFunction %fn %void
    ins(21, {3, 32, 0});                 // OpTypeInt %uint 32 0
    ins(29, {4, 3});                     // OpTypeRuntimeArray %arr %uint
    ins(30, {5, 4});                     // OpTypeStruct %block %arr
    ins(32, {6, 12, 5});                 // OpTypePointer SB %block
    ins(32, {7, 12, 3});                 // OpTypePointer SB %uint
    ins(32, {8, 4, 3});                  // OpTypePointer Workgroup %uint
    ins(43, {3, 9, 0});                  // OpConstant %uint 0
    ins(43, {3, 10, 1});                 // OpConstant %uint 1
    ins(59, {6, 11, 12});                // OpVariable %buf StorageBuffer
    ins(59, {8, 12, 4});                 // OpVariable %shared Workgroup
    ins(54, {1, 13, 0, 2});              // OpFunction %void %main
    ins(248, {14});                      // OpLabel
    ins(62, {12, 9});                    // OpStore %shared, 0
    ins(234, {3, 16, 12, 10, 9, 10});    // OpAtomicIAdd %old, %shared, 1
    ins(65, {7, 15, 11, 9, 9});          // OpAccessChain %buf.values[0]
    ins(62, {15, 16});                   // OpStore %buf.values[0], %old
    ins(61, {3, 17, 12});                // OpLoad %shared
    ins(65, {7, 18, 11, 9, 10});         // OpAccessChain %buf.values[1]
    ins(62, {18, 17});                   // OpStore %buf.values[1], %loaded
    ins(253, {});                        // OpReturn
    ins(56, {});                         // OpFunctionEnd
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

// Minimal OpArrayLength module: writes (buffer_range / 4) into values[0].
std::vector<uint8_t> array_length_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 16u, 0u};
    ins(17, {1});                        // OpCapability Shader
    ins(14, {0, 1});                     // OpMemoryModel Logical GLSL450
    ins(15, {5, 12, 0x6e69616du});        // OpEntryPoint GLCompute %main "main"
    ins(16, {12, 17, 1, 1, 1});           // OpExecutionMode LocalSize 1 1 1
    ins(71, {4, 6, 4});                   // OpDecorate %arr ArrayStride 4
    ins(72, {5, 0, 35, 0});               // OpMemberDecorate %block 0 Offset 0
    ins(71, {11, 34, 0});                 // OpDecorate %buf DescriptorSet 0
    ins(71, {11, 33, 0});                 // OpDecorate %buf Binding 0
    ins(19, {1});                         // OpTypeVoid
    ins(33, {2, 1});                      // OpTypeFunction
    ins(21, {3, 32, 0});                  // OpTypeInt %uint 32 0
    ins(29, {4, 3});                      // OpTypeRuntimeArray %arr %uint
    ins(30, {5, 4});                      // OpTypeStruct %block %arr
    ins(32, {6, 12, 5});                  // OpTypePointer SB %block
    ins(32, {7, 12, 3});                  // OpTypePointer SB %uint
    ins(43, {3, 8, 0});                   // OpConstant %uint 0
    ins(59, {6, 11, 12});                 // OpVariable %buf StorageBuffer
    ins(54, {1, 12, 0, 2});               // OpFunction %void %main
    ins(248, {13});                       // OpLabel
    ins(68, {3, 14, 11, 0});              // OpArrayLength %len, %buf, 0
    ins(65, {7, 15, 11, 8, 8});           // %p = &buf.values[0]
    ins(62, {15, 14});                    // OpStore %p, %len
    ins(253, {});                         // OpReturn
    ins(56, {});                          // OpFunctionEnd
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> spec_local_size_id_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010300u, 0u, 9u, 0u};
    ins(17, {1});                        // OpCapability Shader
    ins(14, {0, 1});                     // OpMemoryModel Logical GLSL450
    ins(15, {5, 4, 0x6e69616du});         // OpEntryPoint GLCompute %main
    ins(331, {4, 38, 5, 6, 7});          // OpExecutionModeId LocalSizeId %5 %6 %7
    ins(71, {5, 1, 0});                  // SpecId 0
    ins(71, {6, 1, 1});                  // SpecId 1
    ins(71, {7, 1, 2});                  // SpecId 2
    ins(19, {1});                        // OpTypeVoid
    ins(33, {2, 1});                     // OpTypeFunction
    ins(21, {3, 32, 0});                 // OpTypeInt %uint 32 0
    ins(50, {3, 5, 1});                  // OpSpecConstant %uint 1
    ins(50, {3, 6, 1});
    ins(50, {3, 7, 1});
    ins(54, {1, 4, 0, 2});               // OpFunction %void %main
    ins(248, {8});                       // OpLabel
    ins(253, {});                        // OpReturn
    ins(56, {});                         // OpFunctionEnd
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> spec_workgroup_size_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 11u, 0u};
    ins(17, {1});                        // OpCapability Shader
    ins(14, {0, 1});                     // OpMemoryModel Logical GLSL450
    ins(15, {5, 4, 0x6e69616du});         // OpEntryPoint GLCompute %main
    ins(16, {4, 17, 1, 1, 1});           // OpExecutionMode LocalSize 1 1 1
    ins(71, {5, 1, 0});                  // SpecId 0
    ins(71, {6, 1, 1});                  // SpecId 1
    ins(71, {7, 1, 2});                  // SpecId 2
    ins(71, {9, 11, 25});                // BuiltIn WorkgroupSize
    ins(19, {1});                        // OpTypeVoid
    ins(33, {2, 1});                     // OpTypeFunction
    ins(21, {3, 32, 0});                 // OpTypeInt %uint 32 0
    ins(23, {8, 3, 3});                  // OpTypeVector %uint 3
    ins(50, {3, 5, 1});                  // OpSpecConstant %uint 1
    ins(50, {3, 6, 1});
    ins(50, {3, 7, 1});
    ins(51, {8, 9, 5, 6, 7});            // OpSpecConstantComposite
    ins(54, {1, 4, 0, 2});               // OpFunction %void %main
    ins(248, {10});                      // OpLabel
    ins(253, {});                        // OpReturn
    ins(56, {});                         // OpFunctionEnd
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> spec_const16_spirv() {
    // Scalar 16-bit specialization constants and OpSpecConstantOp
    // FConvert/UConvert folding: writes five u32 outputs (SpecId overrides
    // 0..3 -> 0xBEEF, 0x40000000, 0xABCD, 0xBEEF, 0x40000000).
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010300u, 0u, 90u, 0u};
    ins(17, {1});                        // OpCapability Shader
    ins(17, {9});                        // OpCapability Float16
    ins(17, {22});                       // OpCapability Int16
    ins(14, {0, 1});                     // OpMemoryModel Logical GLSL450
    ins(15, {5, 50, 0x6e69616du});       // OpEntryPoint GLCompute %main
    ins(16, {50, 17, 1, 1, 1});          // LocalSize 1 1 1
    ins(71, {30, 1, 0});                 // SpecId 0
    ins(71, {31, 1, 1});                 // SpecId 1
    ins(71, {32, 1, 2});                 // SpecId 2
    ins(71, {33, 1, 3});                 // SpecId 3
    ins(71, {4, 6, 4});                  // ArrayStride 4
    ins(72, {5, 0, 35, 0});              // Member 0 Offset 0
    ins(71, {45, 34, 0});                // DescriptorSet 0
    ins(71, {45, 33, 0});                // Binding 0
    ins(19, {1});                        // OpTypeVoid
    ins(33, {2, 1});                     // OpTypeFunction
    ins(21, {3, 32, 0});                 // uint32
    ins(29, {4, 3});                     // runtime array uint32
    ins(30, {5, 4});                     // block { uint32[] }
    ins(32, {6, 12, 5});                 // ptr StorageBuffer block
    ins(32, {7, 12, 3});                 // ptr StorageBuffer uint32
    ins(21, {8, 16, 0});                 // uint16
    ins(22, {10, 32});                   // float32
    ins(22, {11, 16});                   // float16
    ins(43, {3, 20, 0});                 // uint 0
    ins(43, {3, 21, 1});                 // uint 1
    ins(43, {3, 22, 2});                 // uint 2
    ins(43, {3, 23, 3});                 // uint 3
    ins(43, {3, 24, 4});                 // uint 4
    ins(50, {10, 30, 0x3FC00000u});      // OpSpecConstant f32 1.5
    ins(50, {8, 31, 0x1234u});           // OpSpecConstant u16
    ins(50, {3, 32, 0x0000ABCDu});       // OpSpecConstant u32
    ins(50, {11, 33, 0x3E00u});          // OpSpecConstant f16 1.5
    ins(52, {11, 40, 115, 30});          // FConvert f32->f16
    ins(52, {10, 41, 115, 40});          // FConvert f16->f32
    ins(52, {8, 42, 113, 32});           // UConvert u32->u16
    ins(52, {3, 43, 113, 31});           // UConvert u16->u32
    ins(52, {10, 44, 115, 33});          // FConvert f16->f32
    ins(59, {6, 45, 12});                // OpVariable out StorageBuffer
    ins(54, {1, 50, 0, 2});              // OpFunction void main
    ins(248, {60});                      // OpLabel
    ins(113, {3, 61, 31});               // u16 -> u32
    ins(124, {3, 62, 41});               // bitcast f32 -> u32
    ins(113, {3, 63, 42});               // u16 -> u32
    ins(113, {3, 64, 43});               // u32 identity
    ins(124, {3, 65, 44});               // bitcast f32 -> u32
    ins(65, {7, 80, 45, 20, 20});        // &out[0]
    ins(62, {80, 61});                   // store
    ins(65, {7, 81, 45, 20, 21});        // &out[1]
    ins(62, {81, 62});
    ins(65, {7, 82, 45, 20, 22});        // &out[2]
    ins(62, {82, 63});
    ins(65, {7, 83, 45, 20, 23});        // &out[3]
    ins(62, {83, 64});
    ins(65, {7, 84, 45, 20, 24});        // &out[4]
    ins(62, {84, 65});
    ins(253, {});                        // OpReturn
    ins(56, {});                         // OpFunctionEnd
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

void test_compute_pipeline_breadth() {
    // Shared atomic with LLVM-opt-inferred `ptr nonnull` argument.
    {
        const std::vector<uint8_t> blob = shared_atomic_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        maybe_dump("shared_atomic.before.ll", lr.spirv_ir);
        maybe_dump("shared_atomic.after.ll", lr.optimized_ir);
        CHECK(lr.result.ok, ("shared atomic: " + lr.result.error).c_str());
        if (lr.result.ok) {
            bool saw_atoms = false;
            for (uint64_t word : lr.result.code) {
                const aurora::aisa::Instr in =
                    aurora::aisa::Instr::decode(word);
                if (in.cls == aurora::aisa::CLS_MEM &&
                    in.op_base() == aurora::aisa::mem::ATOMS)
                    saw_atoms = true;
            }
            CHECK(saw_atoms, "shared atomic emits ATOMS");
            std::vector<uint8_t> in(64, 0), out;
            uint64_t insns = 0;
            CHECK(run_buffer_kernel(lr.result, in, &out, &insns, 1),
                  "shared atomic dispatch");
            if (out.size() >= 8) {
                uint32_t oldv = 0, newv = 0;
                std::memcpy(&oldv, out.data(), 4);
                std::memcpy(&newv, out.data() + 4, 4);
                CHECK(oldv == 0, "shared atomic returns old value 0");
                CHECK(newv == 1, "shared atomic leaves shared value 1");
            }
        }
    }

    // OpArrayLength computes the runtime array length from the descriptor
    // byte range minus member offset, divided by ArrayStride.
    {
        const std::vector<uint8_t> blob = array_length_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok, ("OpArrayLength: " + lr.result.error).c_str());
        if (lr.result.ok) {
            std::vector<uint8_t> in40(40, 0), in64(64, 0), out40, out64;
            uint64_t insns = 0;
            CHECK(run_buffer_kernel(lr.result, in40, &out40, &insns, 1),
                  "OpArrayLength 40-byte dispatch");
            CHECK(run_buffer_kernel(lr.result, in64, &out64, &insns, 1),
                  "OpArrayLength 64-byte dispatch");
            uint32_t len40 = 0, len64 = 0;
            if (out40.size() >= 4 && out64.size() >= 4) {
                std::memcpy(&len40, out40.data(), 4);
                std::memcpy(&len64, out64.data(), 4);
            }
            CHECK(len40 == 10, "OpArrayLength 40-byte buffer -> 10 uint");
            CHECK(len64 == 16, "OpArrayLength 64-byte buffer -> 16 uint");
        }
    }

    // Specialization-constant LocalSizeId overrides.
    {
        const std::vector<uint8_t> blob = spec_local_size_id_spirv();
        aurora::CompileOptions o;
        o.spec_constant_u32[0] = 4;
        o.spec_constant_u32[1] = 2;
        o.spec_constant_u32[2] = 1;
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), o);
        CHECK(lr.result.ok, ("LocalSizeId spec: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.local_size[0] == 4 &&
                      lr.result.local_size[1] == 2 &&
                      lr.result.local_size[2] == 1,
                  "LocalSizeId specialization override applied");
        }
        aurora::CompileOptions ignored;
        ignored.spec_constant_u32[3] = 1;
        aurora::LlvmCompileResult ir =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), ignored);
        CHECK(ir.result.ok && ir.result.local_size[0] == 1 &&
                  ir.result.local_size[1] == 1 &&
                  ir.result.local_size[2] == 1,
              "unknown specialization constant id ignored");
    }

    // SPIR-V 1.0 BuiltIn WorkgroupSize specialization constants.
    {
        const std::vector<uint8_t> blob = spec_workgroup_size_spirv();
        aurora::CompileOptions o;
        o.spec_constant_u32[0] = 4;
        o.spec_constant_u32[1] = 1;
        o.spec_constant_u32[2] = 1;
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), o);
        CHECK(lr.result.ok, ("WorkgroupSize spec: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.local_size[0] == 4 &&
                      lr.result.local_size[1] == 1 &&
                      lr.result.local_size[2] == 1,
                  "BuiltIn WorkgroupSize specialization override applied");
        }
    }

    // 16-bit specialization constants and FConvert/UConvert SpecConstantOp
    // re-folding after typed override application.
    {
        const std::vector<uint8_t> blob = spec_const16_spirv();
        aurora::CompileOptions o;
        o.spec_constant_overrides[0] = {0x40000000ull, 4u};  // 2.0f
        o.spec_constant_overrides[1] = {0xBEEFull, 2u};
        o.spec_constant_overrides[2] = {0x1234ABCDull, 4u};
        o.spec_constant_overrides[3] = {0x4000ull, 2u};      // half 2.0
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), o);
        CHECK(lr.result.ok, ("spec16 override: " + lr.result.error).c_str());
        if (lr.result.ok) {
            std::vector<uint8_t> in(20, 0), out;
            uint64_t insns = 0;
            CHECK(run_buffer_kernel(lr.result, in, &out, &insns, 1),
                  "spec16 override dispatch");
            const uint32_t want[5] = {0xBEEFu, 0x40000000u, 0xABCDu,
                                      0xBEEFu, 0x40000000u};
            for (int k = 0; k < 5 && out.size() >= 20; ++k) {
                uint32_t got = 0;
                std::memcpy(&got, out.data() + 4 * k, 4);
                CHECK(got == want[k],
                      ("spec16 output " + std::to_string(k) +
                       " mismatch: " + std::to_string(got) + " vs " +
                       std::to_string(want[k])).c_str());
            }
        }
        aurora::CompileOptions bad;
        bad.spec_constant_overrides[1] = {0xBEEFull, 4u};
        aurora::LlvmCompileResult br =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), bad);
        CHECK(!br.result.ok &&
                  br.result.error.find("requires 2 bytes") != std::string::npos,
              "16-bit specialization constant mismatched size rejected");
    }

    // Long-lived boolean SSA values live in GPRs, so eight comparisons can be
    // live across a select chain without exhausting predicate registers.
    {
        const std::string ir =
            "define void @main() {\n"
            "entry:\n"
            "  %p = call ptr @aurora.buffer(i32 256)\n"
            "  %v = load i32, ptr %p, align 4\n"
            "  %c0 = icmp ult i32 %v, 100\n"
            "  %c1 = icmp ult i32 %v, 101\n"
            "  %c2 = icmp ult i32 %v, 102\n"
            "  %c3 = icmp ult i32 %v, 103\n"
            "  %c4 = icmp ult i32 %v, 104\n"
            "  %c5 = icmp ult i32 %v, 105\n"
            "  %c6 = icmp ult i32 %v, 106\n"
            "  %c7 = icmp ult i32 %v, 107\n"
            "  %s0 = select i1 %c0, i1 %c1, i1 false\n"
            "  %s1 = select i1 %s0, i1 %c2, i1 false\n"
            "  %s2 = select i1 %s1, i1 %c3, i1 false\n"
            "  %s3 = select i1 %s2, i1 %c4, i1 false\n"
            "  %s4 = select i1 %s3, i1 %c5, i1 false\n"
            "  %s5 = select i1 %s4, i1 %c6, i1 false\n"
            "  %s6 = select i1 %s5, i1 %c7, i1 false\n"
            "  %r = select i1 %s6, i32 1, i32 0\n"
            "  store i32 %r, ptr %p, align 4\n"
            "  ret void\n"
            "}\n";
        aurora::llvm_backend::BackendResult br =
            aurora::llvm_backend::llvm_ir_to_aisa(ir, {}, {}, 0);
        CHECK(br.ok, ("predicate-pressure i1 IR: " + br.error).c_str());
        if (br.ok) {
            aurora::Memory mem;
            std::string err;
            const uint64_t buf = mem.allocate(64, 16, &err);
            CHECK(buf != 0, "predicate-pressure buffer allocation");
            if (buf) {
                auto backend = aurora::make_ref_backend();
                for (uint32_t input : {5u, 200u}) {
                    uint32_t init = input;
                    CHECK(mem.write(buf, &init, sizeof init, &err),
                          "predicate-pressure init");
                    aurora::Kernel k;
                    k.code = br.code;
                    k.entry_pc = 0;
                    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                    k.num_gprs = 32;
                    k.launch.grid[0] = 1;
                    k.launch.grid[1] = 1;
                    k.launch.grid[2] = 1;
                    k.launch.block[0] = 1;
                    k.launch.block[1] = 1;
                    k.launch.block[2] = 1;
                    put_u64(k.constants, 256, buf);
                    put_u64(k.constants, 256 + 8, 64);
                    const aurora::DispatchResult r =
                        backend->dispatch(k, mem);
                    CHECK(r.ok, r.fault.message.c_str());
                    uint32_t got = 0;
                    CHECK(mem.read(buf, &got, sizeof got, &err),
                          "predicate-pressure read");
                    CHECK(got == (input == 5u ? 1u : 0u),
                          "predicate-pressure select chain result");
                }
            }
        }
    }
}


// ---- image query / GLSL Log2 SPIR-V fixtures --------------------------------
std::vector<uint8_t> make_log2_module() {
    using aurora_spirv13_test::Module;
    Module m(aurora_spirv13_test::kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t float_t = nid();
    const uint32_t uint_t = nid();
    const uint32_t rtarr_t = nid();
    const uint32_t block_t = nid();
    const uint32_t ptr_block_t = nid();
    const uint32_t ptr_float_t = nid();
    const uint32_t c0 = nid();
    const uint32_t c1 = nid();
    const uint32_t glsl = nid();
    const uint32_t v3u_t = nid();
    const uint32_t ptr_gid_t = nid();
    const uint32_t gid_var = nid();
    const uint32_t out_var = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();
    const uint32_t gid_v = nid();
    const uint32_t idx = nid();
    const uint32_t p = nid();
    const uint32_t x = nid();
    const uint32_t r = nid();
    const uint32_t bound = nid();

    m.ins(17, {1});   // Shader
    std::vector<uint32_t> ext = {glsl};
    auto sw = Module::str_words("GLSL.std.450");
    ext.insert(ext.end(), sw.begin(), sw.end());
    m.ins(11, ext);
    m.ins(14, {0, 1});
    m.entry_point(5, mainf, "main", {out_var, gid_var});
    m.ins(16, {mainf, 17, 32, 1, 1});
    m.ins(71, {rtarr_t, 6, 4});       // ArrayStride 4
    m.ins(71, {block_t, 2});          // Block
    m.ins(72, {block_t, 0, 35, 0});   // Offset 0
    m.ins(71, {out_var, 34, 0});
    m.ins(71, {out_var, 33, 0});
    m.ins(71, {gid_var, 11, 28});     // BuiltIn GlobalInvocationId

    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(22, {float_t, 32});
    m.ins(21, {uint_t, 32, 0});
    m.ins(29, {rtarr_t, float_t});
    m.ins(30, {block_t, rtarr_t});
    m.ins(32, {ptr_block_t, 12, block_t});
    m.ins(32, {ptr_float_t, 12, float_t});
    m.ins(43, {uint_t, c0, 0});
    m.ins(43, {uint_t, c1, 1});
    m.ins(23, {v3u_t, uint_t, 3});
    m.ins(32, {ptr_gid_t, 1, v3u_t});
    m.ins(59, {ptr_gid_t, gid_var, 1});
    m.ins(59, {ptr_block_t, out_var, 12});

    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    m.ins(61, {v3u_t, gid_v, gid_var});
    m.ins(81, {uint_t, idx, gid_v, 0});
    m.ins(65, {ptr_float_t, p, out_var, c0, idx});
    m.ins(61, {float_t, x, p});
    m.ins(12, {float_t, r, glsl, 30, x});
    m.ins(62, {p, r});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(bound);
    return m.bytes();
}

std::vector<uint8_t> make_image_query_module() {
    using aurora_spirv13_test::Module;
    Module m(aurora_spirv13_test::kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t int_t = nid();
    const uint32_t uint_t = nid();
    const uint32_t rtarr_t = nid();
    const uint32_t block_t = nid();
    const uint32_t ptr_block_t = nid();
    const uint32_t ptr_int_t = nid();
    const uint32_t float_t = nid();
    const uint32_t img_t = nid();
    const uint32_t samp_t = nid();
    const uint32_t ptr_samp_t = nid();
    const uint32_t v2i_t = nid();
    const uint32_t ci0 = nid();
    const uint32_t ci1 = nid();
    const uint32_t ci8 = nid();
    uint32_t cu[8];
    for (uint32_t i = 0; i < 8; ++i) cu[i] = nid();
    const uint32_t tex_var = nid();
    const uint32_t out_var = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();

    m.ins(17, {1});
    m.ins(17, {50});  // ImageQuery
    m.ins(14, {0, 1});
    m.entry_point(5, mainf, "main", {out_var, tex_var});
    m.ins(16, {mainf, 17, 1, 1, 1});
    m.ins(71, {rtarr_t, 6, 4});       // ArrayStride 4
    m.ins(71, {block_t, 2});          // Block
    m.ins(72, {block_t, 0, 35, 0});   // Offset 0
    m.ins(71, {out_var, 34, 0});
    m.ins(71, {out_var, 33, 0});
    m.ins(71, {tex_var, 34, 0});
    m.ins(71, {tex_var, 33, 1});

    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(21, {int_t, 32, 1});
    m.ins(21, {uint_t, 32, 0});
    m.ins(22, {float_t, 32});
    m.ins(23, {v2i_t, int_t, 2});
    m.ins(25, {img_t, float_t, 1, 0, 0, 0, 1, 0});  // 2D sampled float
    m.ins(27, {samp_t, img_t});
    m.ins(32, {ptr_samp_t, 0, samp_t});
    m.ins(29, {rtarr_t, int_t});
    m.ins(30, {block_t, rtarr_t});
    m.ins(32, {ptr_block_t, 12, block_t});
    m.ins(32, {ptr_int_t, 12, int_t});
    m.ins(43, {int_t, ci0, 0});
    m.ins(43, {int_t, ci1, 1});
    m.ins(43, {int_t, ci8, 8});
    for (uint32_t i = 0; i < 8; ++i) m.ins(43, {uint_t, cu[i], i});
    m.ins(59, {ptr_samp_t, tex_var, 0});
    m.ins(59, {ptr_block_t, out_var, 12});

    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    const uint32_t sampv = nid();
    const uint32_t imgv = nid();
    m.ins(61, {samp_t, sampv, tex_var});
    m.ins(100, {img_t, imgv, sampv});        // OpImage
    auto store_scalar = [&](uint32_t value, uint32_t index) {
        const uint32_t p = nid();
        m.ins(65, {ptr_int_t, p, out_var, cu[0], cu[index]});
        m.ins(62, {p, value});
    };
    auto store_vec2 = [&](uint32_t vec, uint32_t base) {
        const uint32_t x = nid();
        const uint32_t y = nid();
        m.ins(81, {int_t, x, vec, 0});
        store_scalar(x, base);
        m.ins(81, {int_t, y, vec, 1});
        store_scalar(y, base + 1);
    };
    {
        const uint32_t sz1 = nid();
        m.ins(103, {v2i_t, sz1, imgv, ci1});  // QuerySizeLod lod=1
        store_vec2(sz1, 0);
        const uint32_t sz8 = nid();
        m.ins(103, {v2i_t, sz8, imgv, ci8});  // QuerySizeLod lod=8
        store_vec2(sz8, 2);
        const uint32_t lev = nid();
        m.ins(106, {int_t, lev, imgv});        // QueryLevels
        store_scalar(lev, 4);
        const uint32_t smp = nid();
        m.ins(107, {int_t, smp, imgv});        // QuerySamples
        store_scalar(smp, 5);
        const uint32_t siz = nid();
        m.ins(104, {v2i_t, siz, imgv});        // QuerySize
        store_vec2(siz, 6);
    }
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(nid());
    return m.bytes();
}
struct QueryLodVariant {
    uint32_t result_vector = 2;
    bool result_int = false;
    bool image_extract = false;
    uint32_t dim = 1;  // 0=1D, 1=2D, 2=3D, 3=Cube
    bool arrayed = false;
    bool depth = false;
    bool ms = false;
    uint32_t coord_comps = 2;
    bool coord_int = false;
    bool unknown_grad_coord = false;
    bool flat_input = false;
    bool image_query_cap = true;
};

std::vector<uint8_t> make_query_lod_module(const QueryLodVariant& v = {}) {
    using aurora_spirv13_test::Module;
    Module m(0x00010300u);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t float_t = nid();
    const uint32_t int_t = nid();
    const uint32_t v2f_t = nid();
    const uint32_t v3f_t = nid();
    const uint32_t v2i_t = nid();
    const uint32_t result_t = nid();
    const uint32_t ptr_out_t = nid();
    const uint32_t ptr_in_t = nid();
    const uint32_t img_t = nid();
    const uint32_t samp_t = nid();
    const uint32_t ptr_samp_t = nid();
    const uint32_t out_var = nid();
    const uint32_t in_var = nid();
    const uint32_t tex_var = nid();
    const uint32_t c0 = nid();
    const uint32_t c1 = nid();
    const uint32_t const_vec = nid();
    const uint32_t glsl = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();
    const uint32_t sampv = nid();
    const uint32_t imgv = nid();
    const uint32_t coord = nid();
    const uint32_t lod = nid();
    const uint32_t bound = nid();

    m.ins(17, {1});
    if (v.image_query_cap) m.ins(17, {50});
    if (v.dim == 3 && v.arrayed) m.ins(17, {45});  // SampledCubeArray
    {
        std::vector<uint32_t> ext = {glsl};
        auto sw = Module::str_words("GLSL.std.450");
        ext.insert(ext.end(), sw.begin(), sw.end());
        m.ins(11, ext);
    }
    m.ins(14, {0, 1});
    m.entry_point(4, mainf, "main", {out_var, in_var});
    m.ins(16, {mainf, 7});  // OriginUpperLeft
    m.ins(71, {out_var, 30, 0});
    m.ins(71, {in_var, 30, 0});
    if (v.flat_input || v.coord_int) m.ins(71, {in_var, 14});  // Flat
    m.ins(71, {tex_var, 34, 0});
    m.ins(71, {tex_var, 33, 0});

    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(22, {float_t, 32});
    m.ins(21, {int_t, 32, 1});
    m.ins(23, {v2f_t, float_t, 2});
    m.ins(23, {v3f_t, float_t, 3});
    m.ins(23, {v2i_t, int_t, 2});
    const uint32_t scalar_t = v.result_int ? int_t : float_t;
    if (v.result_vector == 1) {
        if (v.result_int)
            m.ins(21, {result_t, 32, 1});
        else
            m.ins(22, {result_t, 32});
    } else {
        m.ins(23, {result_t, scalar_t, v.result_vector});
    }
    const uint32_t coord_t =
        v.coord_int ? v2i_t
                   : (v.coord_comps == 1
                          ? float_t
                          : (v.coord_comps == 2 ? v2f_t : v3f_t));
    m.ins(32, {ptr_out_t, 3, result_t});
    m.ins(32, {ptr_in_t, 1, coord_t});
    m.ins(25, {img_t, float_t, v.dim, v.depth ? 1u : 0u,
               v.arrayed ? 1u : 0u, v.ms ? 1u : 0u, 1u, 0u});
    m.ins(27, {samp_t, img_t});
    m.ins(32, {ptr_samp_t, 0, samp_t});
    m.ins(59, {ptr_out_t, out_var, 3});
    m.ins(59, {ptr_in_t, in_var, 1});
    m.ins(59, {ptr_samp_t, tex_var, 0});
    m.ins(43, {float_t, c0, 0x3f800000u});
    m.ins(43, {float_t, c1, 0x3f800000u});
    m.ins(44, {v2f_t, const_vec, c0, c1});

    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    m.ins(61, {samp_t, sampv, tex_var});
    m.ins(61, {coord_t, coord, in_var});
    uint32_t qcoord = coord;
    if (v.unknown_grad_coord) {
        const uint32_t absv = nid();
        m.ins(12, {coord_t, absv, glsl, 4, coord});  // GLSL FAbs
        qcoord = absv;
    }
    if (v.image_extract) m.ins(100, {img_t, imgv, sampv});
    m.ins(105, {result_t, lod, v.image_extract ? imgv : sampv, qcoord});
    m.ins(62, {out_var, lod});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(bound);
    return m.bytes();
}
struct ImageFixtureOpts {
    uint32_t opcode = 87;       // OpImageSampleImplicitLod
    bool dref = false;
    uint32_t dim = 1;           // 0=1D, 1=2D, 2=3D, 3=Cube
    bool arrayed = false;
    uint32_t coord_comps = 2;
    uint32_t mask = 0;          // 0 omits the Image Operands operand
    uint32_t offset_comps = 2;
    uint32_t lod_bits = 0;      // float constant for the Lod operand
    bool dynamic_lod = false;   // load Lod from fragment input location 1
    uint32_t minlod_bits = 0x40a00000u;  // float 5.0 for MinLod
};

// Direct fragment SPIR-V fixture for projection/offset image sample tests.
std::vector<uint8_t> make_image_sample_fixture(const ImageFixtureOpts& o) {
    using aurora_spirv13_test::Module;
    Module m(aurora_spirv13_test::kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t float_t = nid();
    const uint32_t int_t = nid();
    const uint32_t coord_t = nid();  // vector (or float for 1 comp)
    const uint32_t out_t = nid();
    const uint32_t img_t = nid();
    const uint32_t samp_t = nid();
    const uint32_t ptr_samp_t = nid();
    const uint32_t ptr_in_t = nid();
    const uint32_t ptr_out_t = nid();
    const uint32_t tex_var = nid();
    const uint32_t in_var = nid();
    const uint32_t out_var = nid();
    const uint32_t ptr_lod_t = nid();
    const uint32_t lod_in_var = nid();
    const uint32_t c_float0 = nid();
    const uint32_t c_float05 = nid();
    const uint32_t c_lod = nid();
    const uint32_t c_minlod = nid();
    const uint32_t c_int0 = nid();
    const uint32_t c_int1 = nid();
    const uint32_t offset_t = nid();
    const uint32_t offset_val = nid();
    const uint32_t grad_t = nid();
    const uint32_t grad0 = nid();
    const uint32_t grad_val = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();
    const uint32_t sampv = nid();
    const uint32_t coordv = nid();
    const uint32_t res = nid();

    m.ins(17, {1});
    if (o.mask & 0x80u) m.ins(17, {42});  // MinLod capability
    m.ins(14, {0, 1});
    std::vector<uint32_t> ifaces = {out_var, in_var};
    if (o.dynamic_lod) ifaces.push_back(lod_in_var);
    m.entry_point_vec(4, mainf, "main", ifaces);
    m.ins(16, {mainf, 7});  // OriginUpperLeft
    m.ins(71, {out_var, 30, 0});
    m.ins(71, {in_var, 30, 0});
    if (o.dynamic_lod) m.ins(71, {lod_in_var, 30, 1});
    m.ins(71, {tex_var, 34, 0});
    m.ins(71, {tex_var, 33, 0});

    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(22, {float_t, 32});
    m.ins(21, {int_t, 32, 1});
    if (o.coord_comps == 1) {
        m.ins(22, {coord_t, 32});
    } else {
        m.ins(23, {coord_t, float_t, o.coord_comps});
    }
    if (o.dref) {
        m.ins(22, {out_t, 32});
    } else {
        m.ins(23, {out_t, float_t, 4});
    }
    m.ins(25, {img_t, float_t, o.dim, o.dref ? 1u : 0u,
               o.arrayed ? 1u : 0u, 0u, 1u, 0u});
    m.ins(27, {samp_t, img_t});
    m.ins(32, {ptr_samp_t, 0, samp_t});
    m.ins(32, {ptr_in_t, 1, coord_t});
    m.ins(32, {ptr_out_t, 3, out_t});
    if (o.dynamic_lod) m.ins(32, {ptr_lod_t, 1, float_t});
    m.ins(43, {float_t, c_float0, 0u});
    m.ins(43, {float_t, c_float05, 0x3f000000u});
    m.ins(43, {float_t, c_lod, o.lod_bits});
    m.ins(43, {float_t, c_minlod, o.minlod_bits});
    m.ins(43, {int_t, c_int0, 0});
    m.ins(43, {int_t, c_int1, 1});
    if (o.mask & (0x8u | 0x10u | 0x20u)) {
        if (o.offset_comps == 1) {
            // Scalar offset uses the int type directly.
        } else {
            m.ins(23, {offset_t, int_t, o.offset_comps});
        }
        const uint32_t off_ty = o.offset_comps == 1 ? int_t : offset_t;
        if (o.offset_comps == 1) {
            m.ins(43, {off_ty, offset_val, 1});
        } else {
            std::vector<uint32_t> parts;
            for (uint32_t k = 0; k < o.offset_comps; ++k)
                parts.push_back(k == 0 ? c_int1 : c_int0);
            std::vector<uint32_t> a = {off_ty, offset_val};
            a.insert(a.end(), parts.begin(), parts.end());
            m.ins(44, a);
        }
    }
    if (o.mask & 0x4u) {
        const uint32_t gcomps = 2u;
        m.ins(23, {grad_t, float_t, gcomps});
        m.ins(44, {grad_t, grad0, c_float0, c_float0});
        m.ins(44, {grad_t, grad_val, c_float0, c_float0});
    }
    m.ins(59, {ptr_samp_t, tex_var, 0});
    m.ins(59, {ptr_in_t, in_var, 1});
    m.ins(59, {ptr_out_t, out_var, 3});
    if (o.dynamic_lod) m.ins(59, {ptr_lod_t, lod_in_var, 1});
    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    m.ins(61, {samp_t, sampv, tex_var});
    m.ins(61, {coord_t, coordv, in_var});
    uint32_t lod_id = c_lod;
    if (o.dynamic_lod) {
        const uint32_t lodv = nid();
        m.ins(61, {float_t, lodv, lod_in_var});
        lod_id = lodv;
    }

    std::vector<uint32_t> a = {out_t, res, sampv, coordv};
    if (o.dref) a.push_back(c_float05);
    if (o.mask != 0) {
        a.push_back(o.mask);
        if (o.mask & 0x2u) a.push_back(lod_id);
        if (o.mask & 0x4u) {
            a.push_back(grad0);
            a.push_back(grad_val);
        }
        if (o.mask & (0x8u | 0x10u | 0x20u)) a.push_back(offset_val);
        if (o.mask & 0x80u) a.push_back(c_minlod);
    }
    m.ins(o.opcode, a);
    m.ins(62, {out_var, res});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(id);
    return m.bytes();
}

struct GatherFixtureOpts {
    uint32_t opcode = 96;  // OpImageGather; 97 = OpImageDrefGather
    uint32_t dim = 1;      // 0=1D, 1=2D, 2=3D, 3=Cube, 4=Rect, 6=Subpass
    bool arrayed = false;
    bool ms = false;
    bool depth = false;
    bool int_image = false;
    bool signed_image = false;
    uint32_t coord_comps = 2;
    bool coord_int = false;
    uint32_t result_comps = 4;
    bool result_int = false;
    bool include_cap = false;
    uint32_t mask = 0;
    bool include_mask_word = false;
    uint32_t component = 0;
    bool dynamic_component = false;
    int32_t offset_x = 1;
    int32_t offset_y = 0;
    bool dynamic_offset = false;
    bool offsets_nonconst = false;
    uint32_t offsets_len = 4;
    bool offsets_oob = false;
    bool offsets_wrong_elem = false;
};

// Direct fragment SPIR-V fixture for OpImageGather / OpImageDrefGather.
std::vector<uint8_t> make_image_gather_fixture(const GatherFixtureOpts& o) {
    using aurora_spirv13_test::Module;
    Module m(aurora_spirv13_test::kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t float_t = nid();
    const uint32_t int_t = nid();
    const uint32_t uint_t = nid();
    const uint32_t scalar_t = o.int_image
                                  ? (o.signed_image ? int_t : uint_t)
                                  : float_t;
    const uint32_t coord_t = nid();
    const uint32_t result_t = nid();
    const uint32_t img_t = nid();
    const uint32_t samp_t = nid();
    const uint32_t ptr_samp_t = nid();
    const uint32_t ptr_in_t = nid();
    const uint32_t ptr_out_t = nid();
    const uint32_t tex_var = nid();
    const uint32_t in_var = nid();
    const uint32_t out_var = nid();
    const uint32_t c_float0 = nid();
    const uint32_t c_float05 = nid();
    const uint32_t c_int0 = nid();
    const uint32_t c_int1 = nid();
    const uint32_t c_component = nid();
    const uint32_t c_off0 = nid();
    const uint32_t c_off1 = nid();
    const uint32_t off_t = nid();
    const uint32_t off_val = nid();
    uint32_t off_arr_t = 0, off_arr_val = 0;
    if (o.mask & 0x20u) {
        off_arr_t = nid();
        off_arr_val = nid();
    }
    const uint32_t mainf = nid();
    const uint32_t label = nid();
    const uint32_t sampv = nid();
    const uint32_t coordv = nid();
    const uint32_t res = nid();

    m.ins(17, {1});
    if (o.include_cap) m.ins(17, {25});
    m.ins(14, {0, 1});
    m.entry_point(4, mainf, "main", {out_var, in_var});
    m.ins(16, {mainf, 7});  // OriginUpperLeft
    m.ins(71, {out_var, 30, 0});
    m.ins(71, {in_var, 30, 0});
    if (o.coord_int) m.ins(71, {in_var, 14});  // Flat
    m.ins(71, {tex_var, 34, 0});
    m.ins(71, {tex_var, 33, 0});

    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(22, {float_t, 32});
    m.ins(21, {int_t, 32, 1});
    m.ins(21, {uint_t, 32, 0});
    auto vec_type = [&](uint32_t tid, uint32_t comp, uint32_t n) {
        if (n == 1) {
            m.ins(22, {tid, 32});
        } else {
            m.ins(23, {tid, comp, n});
        }
    };
    vec_type(coord_t, o.coord_int ? int_t : float_t, o.coord_comps);
    vec_type(result_t, o.result_int ? (o.signed_image ? int_t : uint_t)
                                    : float_t,
             o.result_comps);
    m.ins(25, {img_t, scalar_t, o.dim, o.depth ? 1u : 0u,
               o.arrayed ? 1u : 0u, o.ms ? 1u : 0u, 1u, 0u});
    m.ins(27, {samp_t, img_t});
    m.ins(32, {ptr_samp_t, 0, samp_t});
    m.ins(32, {ptr_in_t, 1, coord_t});
    m.ins(32, {ptr_out_t, 3, result_t});
    m.ins(43, {float_t, c_float0, 0u});
    m.ins(43, {float_t, c_float05, 0x3f000000u});
    m.ins(43, {int_t, c_int0, 0});
    m.ins(43, {int_t, c_int1, 1});
    m.ins(43, {int_t, c_component,
               o.component == 4 ? 4u : o.component});
    m.ins(23, {off_t, int_t, 2});
    m.ins(43, {int_t, c_off0,
               static_cast<uint32_t>(o.offset_x)});
    m.ins(43, {int_t, c_off1,
               static_cast<uint32_t>(o.offset_y)});
    m.ins(44, {off_t, off_val, c_off0, c_off1});
    if (o.mask & 0x20u) {
        const uint32_t len_c = nid();
        m.ins(43, {int_t, len_c, o.offsets_len});
        if (o.offsets_wrong_elem) {
            m.ins(28, {off_arr_t, int_t, len_c});
            std::vector<uint32_t> elems;
            for (uint32_t k = 0; k < o.offsets_len; ++k)
                elems.push_back(c_int0);
            std::vector<uint32_t> a = {off_arr_t, off_arr_val};
            a.insert(a.end(), elems.begin(), elems.end());
            m.ins(44, a);
        } else {
            m.ins(28, {off_arr_t, off_t, len_c});
            std::vector<uint32_t> elems;
            for (uint32_t k = 0; k < o.offsets_len; ++k) {
                const uint32_t e = nid();
                const uint32_t dx = (k == 0 && o.offsets_oob)
                                        ? c_int1
                                        : ((k & 1u) ? c_int1 : c_int0);
                const uint32_t dy = (k == 0 && o.offsets_oob)
                                        ? c_int1
                                        : ((k & 2u) ? c_int1 : c_int0);
                const uint32_t xc = nid();
                const uint32_t yc = nid();
                m.ins(43, {int_t, xc,
                           (k == 0 && o.offsets_oob) ? 32u : 0u});
                m.ins(43, {int_t, yc, 0u});
                m.ins(44, {off_t, e, xc, yc});
                (void)dx;
                (void)dy;
                elems.push_back(e);
            }
            std::vector<uint32_t> a = {off_arr_t, off_arr_val};
            a.insert(a.end(), elems.begin(), elems.end());
            m.ins(44, a);
        }
    }
    m.ins(59, {ptr_samp_t, tex_var, 0});
    m.ins(59, {ptr_in_t, in_var, 1});
    m.ins(59, {ptr_out_t, out_var, 3});
    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    m.ins(61, {samp_t, sampv, tex_var});
    m.ins(61, {coord_t, coordv, in_var});
    uint32_t comp_id = c_component;
    if (o.dynamic_component) {
        const uint32_t und = nid();
        m.ins(1, {int_t, und});  // OpUndef int (non-constant)
        comp_id = und;
    }
    uint32_t offset_id = off_val;
    if ((o.mask & (0x8u | 0x10u)) && o.dynamic_offset) {
        const uint32_t und = nid();
        m.ins(1, {off_t, und});  // OpUndef ivec2 (non-constant)
        offset_id = und;
    }
    uint32_t offsets_id = off_arr_val;
    if ((o.mask & 0x20u) && o.offsets_nonconst) {
        const uint32_t und = nid();
        m.ins(1, {off_arr_t, und});
        offsets_id = und;
    }
    std::vector<uint32_t> a = {result_t, res, sampv, coordv};
    if (o.opcode == 97)
        a.push_back(c_float05);
    else
        a.push_back(comp_id);
    if (o.mask != 0 || o.include_mask_word) {
        a.push_back(o.mask);
        if (o.mask & (0x8u | 0x10u)) a.push_back(offset_id);
        if (o.mask & 0x20u) a.push_back(offsets_id);
    }
    m.ins(o.opcode, a);
    m.ins(62, {out_var, res});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(id);
    return m.bytes();
}

// Direct compute fixture for OpImageFetch with image operands.
std::vector<uint8_t> make_image_fetch_offset_fixture(uint32_t mask,
                                                     bool include_lod) {
    using aurora_spirv13_test::Module;
    Module m(aurora_spirv13_test::kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t float_t = nid();
    const uint32_t int_t = nid();
    const uint32_t uint_t = nid();
    const uint32_t img_t = nid();
    const uint32_t samp_t = nid();
    const uint32_t v4f_t = nid();
    const uint32_t v2i_t = nid();
    const uint32_t ptr_samp_t = nid();
    const uint32_t tex_var = nid();
    const uint32_t c0 = nid();
    const uint32_t c1 = nid();
    const uint32_t coord = nid();
    const uint32_t off = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();
    const uint32_t sampv = nid();
    const uint32_t imgv = nid();
    const uint32_t res = nid();

    m.ins(17, {1});
    m.ins(14, {0, 1});
    m.entry_point_vec(5, mainf, "main", {});
    m.ins(16, {mainf, 17, 1, 1, 1});
    m.ins(71, {tex_var, 34, 0});
    m.ins(71, {tex_var, 33, 0});
    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(22, {float_t, 32});
    m.ins(21, {int_t, 32, 1});
    m.ins(21, {uint_t, 32, 0});
    m.ins(25, {img_t, float_t, 1, 0, 0, 0, 1, 0});
    m.ins(27, {samp_t, img_t});
    m.ins(23, {v4f_t, float_t, 4});
    m.ins(23, {v2i_t, int_t, 2});
    m.ins(32, {ptr_samp_t, 0, samp_t});
    m.ins(43, {int_t, c0, 0});
    m.ins(43, {int_t, c1, 1});
    m.ins(44, {v2i_t, coord, c0, c0});
    m.ins(44, {v2i_t, off, c1, c0});
    m.ins(59, {ptr_samp_t, tex_var, 0});
    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    m.ins(61, {samp_t, sampv, tex_var});
    m.ins(100, {img_t, imgv, sampv});
    std::vector<uint32_t> a = {v4f_t, res, imgv, coord, mask};
    if (include_lod) a.push_back(c0);
    a.push_back(off);
    m.ins(95, a);
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(id);
    return m.bytes();
}

// Direct compute fixture for OpImageFetch with an explicit integer Lod
// operand (constant nonzero or dynamic via a storage-buffer input), used to
// exercise the TLD explicit-Lod path and its loud rejection matrix.
struct FetchLodFixtureOpts {
    uint32_t dim = 1;          // 0=1D, 1=2D, 2=3D, 3=Cube, 5=Buffer
    bool arrayed = false;
    bool ms = false;
    bool integer = false;
    bool signed_image = false;
    bool dynamic_lod = false;
    bool include_lod = true;
    bool float_lod = false;
    bool include_offset = false;
    uint32_t offset_mask = 0x8u;  // ConstOffset (0x8) or Offset (0x10)
    bool sample_operand = false;
    uint32_t coord_comps_override = 0;
    std::array<int32_t, 4> coord = {{0, 0, 0, 0}};
    int32_t const_lod = 2;
};

std::vector<uint8_t> make_image_fetch_lod_fixture(
    const FetchLodFixtureOpts& o) {
    using aurora_spirv13_test::Module;
    Module m(aurora_spirv13_test::kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t float_t = nid();
    const uint32_t int_t = nid();
    const uint32_t uint_t = nid();
    const uint32_t scalar_t = o.integer ? (o.signed_image ? int_t : uint_t)
                                        : float_t;
    const uint32_t coord_scalar_t = int_t;
    uint32_t coord_comps = 2;
    if (o.dim == 5)
        coord_comps = 1;
    else if (o.dim == 0)
        coord_comps = o.arrayed ? 2u : 1u;
    else if (o.dim == 1)
        coord_comps = o.arrayed ? 3u : 2u;
    else if (o.dim == 2)
        coord_comps = 3u;
    else if (o.dim == 3)
        coord_comps = o.arrayed ? 4u : 3u;
    if (o.coord_comps_override != 0) coord_comps = o.coord_comps_override;
    const uint32_t coord_t = nid();
    const uint32_t v4_t = nid();
    const uint32_t rtarr_t = nid();
    const uint32_t block_t = nid();
    const uint32_t ptr_block_t = nid();
    const uint32_t ptr_scalar_t = nid();
    const uint32_t in_block_t = nid();
    const uint32_t ptr_in_block_t = nid();
    const uint32_t ptr_in_int_t = nid();
    const uint32_t img_t = nid();
    const uint32_t samp_t = nid();
    const uint32_t ptr_samp_t = nid();
    const uint32_t out_var = nid();
    const uint32_t tex_var = nid();
    const uint32_t in_var = nid();
    const uint32_t ci0 = nid();
    const uint32_t ci1 = nid();
    const uint32_t ci2 = nid();
    const uint32_t ci3 = nid();
    const uint32_t ci4 = nid();
    uint32_t coord_val = 0;
    const uint32_t cf = nid();
    const uint32_t lod_const = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();
    const uint32_t sampv = nid();
    const uint32_t imgv = nid();
    const uint32_t lodv = nid();
    const uint32_t res = nid();

    m.ins(17, {1});
    m.ins(14, {0, 1});
    std::vector<uint32_t> iface = {out_var, tex_var};
    if (o.dynamic_lod) iface.push_back(in_var);
    m.entry_point_vec(5, mainf, "main", iface);
    m.ins(16, {mainf, 17, 1, 1, 1});
    m.ins(71, {rtarr_t, 6, 4});       // ArrayStride 4
    m.ins(71, {block_t, 2});          // Block
    m.ins(72, {block_t, 0, 35, 0});   // Offset 0
    m.ins(71, {out_var, 34, 0});
    m.ins(71, {out_var, 33, 0});
    m.ins(71, {tex_var, 34, 0});
    m.ins(71, {tex_var, 33, 1});
    if (o.dynamic_lod) {
        m.ins(71, {in_block_t, 2});
        m.ins(72, {in_block_t, 0, 35, 0});
        m.ins(71, {in_var, 34, 0});
        m.ins(71, {in_var, 33, 2});
    }
    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(22, {float_t, 32});
    m.ins(21, {int_t, 32, 1});
    m.ins(21, {uint_t, 32, 0});
    if (coord_comps == 1)
        m.ins(21, {coord_t, 32, 1});
    else
        m.ins(23, {coord_t, coord_scalar_t, coord_comps});
    m.ins(23, {v4_t, scalar_t, 4});
    m.ins(25, {img_t, scalar_t, o.dim, 0u, o.arrayed ? 1u : 0u,
               o.ms ? 1u : 0u, 1u, 0u});
    m.ins(27, {samp_t, img_t});
    m.ins(32, {ptr_samp_t, 0, samp_t});
    m.ins(43, {int_t, ci0, 0});
    m.ins(43, {int_t, ci1, 1});
    m.ins(43, {int_t, ci2, 2});
    m.ins(43, {int_t, ci3, 3});
    m.ins(43, {int_t, ci4, 4});
    std::vector<uint32_t> coord_consts(coord_comps);
    for (uint32_t k = 0; k < coord_comps; ++k) {
        coord_consts[k] = nid();
        const int32_t cv = k < 4 ? o.coord[k] : 0;
        m.ins(43, {int_t, coord_consts[k], static_cast<uint32_t>(cv)});
    }
    if (coord_comps == 1) {
        coord_val = coord_consts[0];
    } else {
        coord_val = nid();
        std::vector<uint32_t> ca = {coord_t, coord_val};
        for (uint32_t k = 0; k < coord_comps; ++k)
            ca.push_back(coord_consts[k]);
        m.ins(44, ca);
    }
    m.ins(28, {rtarr_t, scalar_t, ci4});
    m.ins(30, {block_t, rtarr_t});
    m.ins(32, {ptr_block_t, 12, block_t});
    m.ins(32, {ptr_scalar_t, 12, scalar_t});
    if (o.dynamic_lod) {
        m.ins(30, {in_block_t, int_t});
        m.ins(32, {ptr_in_block_t, 12, in_block_t});
        m.ins(32, {ptr_in_int_t, 12, int_t});
    }
    m.ins(59, {ptr_samp_t, tex_var, 0});
    m.ins(59, {ptr_block_t, out_var, 12});
    if (o.dynamic_lod) m.ins(59, {ptr_in_block_t, in_var, 12});
    m.ins(43, {float_t, cf, 0x3f800000u});
    if (o.include_lod) {
        if (o.float_lod)
            m.ins(43, {float_t, lod_const, 0x3f800000u});
        else
            m.ins(43, {int_t, lod_const,
                       static_cast<uint32_t>(o.const_lod)});
    }
    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    m.ins(61, {samp_t, sampv, tex_var});
    m.ins(100, {img_t, imgv, sampv});
    uint32_t lod_id = lod_const;
    if (o.dynamic_lod) {
        const uint32_t p = nid();
        m.ins(65, {ptr_in_int_t, p, in_var, ci0});
        m.ins(61, {int_t, lodv, p});
        lod_id = lodv;
    }
    std::vector<uint32_t> a = {v4_t, res, imgv, coord_val};
    uint32_t mask = 0;
    if (o.include_lod) mask |= 0x2u;
    if (o.include_offset) mask |= o.offset_mask;
    if (o.sample_operand) mask |= 0x40u;
    if (mask != 0) {
        a.push_back(mask);
        if (o.include_lod) a.push_back(lod_id);
        if (o.include_offset) a.push_back(ci0);
        if (o.sample_operand) a.push_back(ci0);
    }
    m.ins(95, a);
    const uint32_t idxs[4] = {ci0, ci1, ci2, ci3};
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t x = nid();
        m.ins(81, {scalar_t, x, res, c});
        const uint32_t p = nid();
        m.ins(65, {ptr_scalar_t, p, out_var, idxs[0], idxs[c]});
        m.ins(62, {p, x});
    }
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(id);
    return m.bytes();
}

aurora::LlvmCompileResult llvm_compile_blob(const std::vector<uint8_t>& blob) {
    return aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
}

// Run the compute image-query fixture against a TEX descriptor with the given
// dimensions/mip count and check every queried value.
bool run_image_query_fixture(const aurora::CompileResult& cr,
                             uint32_t width, uint32_t height,
                             uint32_t mips, uint32_t lod1_w, uint32_t lod1_h,
                             uint32_t lod8_w, uint32_t lod8_h,
                             uint32_t mip_word_extra = 0) {
    if (!cr.ok || cr.bindings.size() != 2) return false;
    uint32_t out_off = 0, tex_off = 0;
    bool saw_out = false, saw_tex = false;
    for (const auto& b : cr.bindings) {
        if (b.kind == aurora::BindingSlot::Kind::SampledImage) {
            tex_off = b.const_bank_offset;
            saw_tex = true;
        } else {
            out_off = b.const_bank_offset;
            saw_out = true;
        }
    }
    if (!saw_out || !saw_tex) return false;
    aurora::Memory mem;
    std::string err;
    const uint64_t out = mem.allocate(64, 16, &err);
    if (!out) return false;
    std::vector<uint8_t> zero(64, 0);
    if (!mem.write(out, zero.data(), zero.size(), &err)) return false;
    aurora::Kernel k;
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = 1;
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    put_u64(k.constants, out_off, out);
    put_u64(k.constants, out_off + 8, 64);
    const uint32_t tex = aurora::abi::texture_descriptor_offset(tex_off);
    put_u32(k.constants, tex + aurora::abi::TEXTURE_WIDTH, width);
    put_u32(k.constants, tex + aurora::abi::TEXTURE_HEIGHT, height);
    const uint32_t mip_word = (mips & 0xffffu) | mip_word_extra;
    put_u32(k.constants, tex + aurora::abi::TEXTURE_MIP_COUNT, mip_word);
    put_u32(k.constants, tex + aurora::abi::TEXTURE_FORMAT,
            aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM);
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "image query dispatch: %s\n",
                     r.fault.message.c_str());
        return false;
    }
    std::vector<uint8_t> result(64, 0);
    if (!mem.read(out, result.data(), result.size(), &err)) return false;
    const int32_t want[8] = {static_cast<int32_t>(lod1_w),
                             static_cast<int32_t>(lod1_h),
                             static_cast<int32_t>(lod8_w),
                             static_cast<int32_t>(lod8_h),
                             static_cast<int32_t>(mips), 1,
                             static_cast<int32_t>(width),
                             static_cast<int32_t>(height)};
    int bad = 0;
    for (int i = 0; i < 8; ++i) {
        int32_t got = 0;
        std::memcpy(&got, result.data() + 4 * i, 4);
        if (got != want[i]) {
            std::fprintf(stderr, "image query[%d]: got %d want %d\n", i, got,
                         want[i]);
            ++bad;
        }
    }
    return bad == 0;
}

void test_image_queries_and_log2() {
    // GLSL.std.450 Log2 numeric sweep on RefBackend.
    {
        const std::vector<uint8_t> blob = make_log2_module();
        aurora::LlvmCompileResult lr = llvm_compile_blob(blob);
        CHECK(lr.result.ok, ("log2 module: " + lr.result.error).c_str());
        if (lr.result.ok) {
            const float values[32] = {
                0.5f,     1.0f,      2.0f,      3.0f,      10.0f,
                0.001f,   1000.0f,   0.1f,      0.3f,      0.70710678f,
                1.41421356f, 12345.0f, 1.0f / 1024.0f, 4096.0f, 1.0001f,
                0.9999f,  7.25f,     0.015625f, 64.0f,     2.5f,
                5.0f,     0.25f,     8.0f,      1024.0f,   0.03125f,
                16.0f,    33.3333f,  0.3333333f, 512.0f,   0.75f,
                1.5f,     100000.0f};
            std::vector<uint8_t> in(32 * 4), out;
            for (uint32_t i = 0; i < 32; ++i)
                std::memcpy(in.data() + 4 * i, &values[i], 4);
            uint64_t insns = 0;
            const bool ran = run_buffer_kernel(lr.result, in, &out, &insns);
            CHECK(ran, "log2 dispatch");
            if (ran) {
                int bad = 0;
                float maxerr = 0.0f;
                for (uint32_t i = 0; i < 32; ++i) {
                    float got = 0.0f;
                    std::memcpy(&got, out.data() + 4 * i, 4);
                    const float want = std::log2(values[i]);
                    const float err =
                        std::fabs(got - want) /
                        std::fmax(1.0f, std::fabs(want));
                    if (err > maxerr) maxerr = err;
                    if (!(err <= 1e-4f)) ++bad;
                }
                CHECK(bad == 0,
                      ("log2 mismatches: " + std::to_string(bad)).c_str());
                if (bad == 0)
                    std::printf("  log2/LLVM: 32/32 ok (max rel err %.2e)\n",
                                static_cast<double>(maxerr));
            }
        }
    }

    // OpImageQuerySizeLod / QuerySize / QueryLevels / QuerySamples execute on
    // RefBackend against a synthetic TEX descriptor (256x128, 4 mips).
    {
        const std::vector<uint8_t> blob = make_image_query_module();
        aurora::LlvmCompileResult lr = llvm_compile_blob(blob);
        CHECK(lr.result.ok,
              ("image query module: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("@aurora.texture_width") !=
                      std::string::npos &&
                      lr.spirv_ir.find("@aurora.texture_sample_count") !=
                          std::string::npos,
                  "image query intrinsics emitted");
            const bool ok = run_image_query_fixture(
                lr.result, 256, 128, 4, 128, 64, 1, 1);
            CHECK(ok, "image query fixture values (256x128, mips=4)");
            const bool stride_ok = run_image_query_fixture(
                lr.result, 256, 128, 4, 128, 64, 1, 1,
                aurora::abi::TEXTURE_MIP_COUNT_LAYER_STRIDE);
            CHECK(stride_ok,
                  "image query fixture ignores MIP_COUNT layer-stride bit");
            if (ok && stride_ok)
                std::printf("  image queries/LLVM: SizeLod/Size/Levels/"
                            "Samples exact (incl. layer-stride marker)\n");
        }
    }

    // OpImageQueryLod fragment front-end: derivative metadata and lowering.
    {
        const std::vector<uint8_t> blob = make_query_lod_module();
        aurora::LlvmCompileResult lr = llvm_compile_blob(blob);
        CHECK(lr.result.ok, ("queryLod module: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.graphics.stage == aurora::GraphicsInfo::Fragment,
                  "queryLod fragment stage metadata");
            CHECK(lr.result.graphics.has_derivatives,
                  "queryLod reserves the derivative staging area");
            CHECK(lr.result.graphics.derivative_input_locations.size() == 1 &&
                      lr.result.graphics.derivative_input_locations[0] == 0,
                  "queryLod records the coordinate input location");
            CHECK(lr.result.graphics.input_stride == 80,
                  "queryLod extends the fragment input record by 32 bytes");
            CHECK(lr.spirv_ir.find("@aurora.texture_width") !=
                      std::string::npos &&
                      lr.spirv_ir.find("@aurora.texture_flags") !=
                          std::string::npos,
                  "queryLod emits descriptor metadata reads");
            CHECK(lr.spirv_ir.find("1597463007") != std::string::npos,
                  "queryLod lowers the anisotropic minor-axis sqrt path");
        }
    }

    // Bounded queryLod shape coverage: spatial-only coordinates for 1D/
    // 1DArray/2D/2DArray/3D/Cube/CubeArray and depth (shadow) variants.
    {
        struct ShapeCase {
            const char* name;
            QueryLodVariant v;
            bool cube_projection;
            bool volume_depth;
        };
        auto shape = [](uint32_t dim, bool arrayed, bool depth,
                        uint32_t coord_comps) {
            QueryLodVariant q;
            q.dim = dim;
            q.arrayed = arrayed;
            q.depth = depth;
            q.coord_comps = coord_comps;
            return q;
        };
        const ShapeCase shapes[] = {
            {"1D", shape(0, false, false, 1), false, false},
            {"1DArray", shape(0, true, false, 1), false, false},
            {"2D", shape(1, false, false, 2), false, false},
            {"2DArray", shape(1, true, false, 2), false, false},
            {"2DShadow", shape(1, false, true, 2), false, false},
            {"3D", shape(2, false, false, 3), false, true},
            {"Cube", shape(3, false, false, 3), true, false},
            {"CubeArray", shape(3, true, false, 3), true, false},
            {"CubeShadow", shape(3, false, true, 3), true, false},
            {"CubeArrayShadow", shape(3, true, true, 3), true, false},
            {"1DShadow", shape(0, false, true, 1), false, false},
            {"1DArrayShadow", shape(0, true, true, 1), false, false},
            {"2DArrayShadow", shape(1, true, true, 2), false, false},
        };
        for (const ShapeCase& sc : shapes) {
            aurora::LlvmCompileResult lr =
                llvm_compile_blob(make_query_lod_module(sc.v));
            CHECK(lr.result.ok,
                  (std::string("queryLod compiles ") + sc.name + ": " +
                   lr.result.error)
                      .c_str());
            if (!lr.result.ok) continue;
            CHECK(lr.result.graphics.has_derivatives &&
                      lr.result.graphics.derivative_input_locations.size() ==
                          1 &&
                      lr.result.graphics.derivative_input_locations[0] == 0,
                  (std::string("queryLod derivative area for ") + sc.name)
                      .c_str());
            CHECK(lr.spirv_ir.find("@aurora.texture_width") !=
                          std::string::npos &&
                      lr.spirv_ir.find("@aurora.texture_flags") !=
                          std::string::npos,
                  (std::string("queryLod metadata reads for ") + sc.name)
                      .c_str());
            if (sc.cube_projection) {
                CHECK(lr.spirv_ir.find("@aurora.fabs") != std::string::npos,
                      (std::string("queryLod cube face projection for ") +
                       sc.name)
                          .c_str());
            }
            if (sc.volume_depth) {
                CHECK(lr.spirv_ir.find("@aurora.texture_depth") !=
                          std::string::npos,
                      (std::string("queryLod W gradient scaling for ") +
                       sc.name)
                          .c_str());
            }
            if (sc.v.dim == 3 && sc.v.arrayed) {
                CHECK(lr.result.uses_image_cube_array,
                      "queryLod cube-array records cube-array capability use");
            }
        }
    }

    // Negative validation matrix for OpImageQueryLod.
    {
        QueryLodVariant cap = {};
        cap.image_query_cap = false;
        aurora::LlvmCompileResult r =
            llvm_compile_blob(make_query_lod_module(cap));
        CHECK(!r.result.ok &&
                  r.result.error.find("ImageQuery") != std::string::npos,
              "queryLod requires ImageQuery capability");

        QueryLodVariant vec3 = {};
        vec3.result_vector = 3;
        r = llvm_compile_blob(make_query_lod_module(vec3));
        CHECK(!r.result.ok &&
                  r.result.error.find("2-component") != std::string::npos,
              "queryLod rejects non-vec2 result type");

        QueryLodVariant ivec = {};
        ivec.result_int = true;
        r = llvm_compile_blob(make_query_lod_module(ivec));
        CHECK(!r.result.ok &&
                  r.result.error.find("32-bit float") != std::string::npos,
              "queryLod rejects integer result components");

        QueryLodVariant extracted = {};
        extracted.image_extract = true;
        r = llvm_compile_blob(make_query_lod_module(extracted));
        CHECK(!r.result.ok &&
                  r.result.error.find("Sampled Image") != std::string::npos,
              "queryLod rejects an extracted OpImage operand");

        QueryLodVariant intcoord = {};
        intcoord.coord_int = true;
        r = llvm_compile_blob(make_query_lod_module(intcoord));
        CHECK(!r.result.ok &&
                  r.result.error.find("32-bit float") != std::string::npos,
              ("queryLod rejects integer coordinates: " + r.result.error)
                  .c_str());

        QueryLodVariant too_few = {};
        too_few.dim = 2;  // 3D needs vec3
        too_few.coord_comps = 2;
        r = llvm_compile_blob(make_query_lod_module(too_few));
        CHECK(!r.result.ok &&
                  r.result.error.find("too few") != std::string::npos,
              "queryLod rejects coordinates with too few components");

        QueryLodVariant ms = {};
        ms.ms = true;
        r = llvm_compile_blob(make_query_lod_module(ms));
        CHECK(!r.result.ok &&
                  r.result.error.find("multisampled") != std::string::npos,
              "queryLod rejects multisampled sampled images");

        QueryLodVariant nograd = {};
        nograd.unknown_grad_coord = true;
        r = llvm_compile_blob(make_query_lod_module(nograd));
        CHECK(!r.result.ok &&
                  r.result.error.find("derivatives") != std::string::npos,
              ("queryLod rejects coordinates without fragment derivatives: " +
               r.result.error).c_str());

        QueryLodVariant flat = {};
        flat.flat_input = true;
        r = llvm_compile_blob(make_query_lod_module(flat));
        CHECK(!r.result.ok && r.result.error.find("flat") != std::string::npos,
              ("queryLod rejects flat-qualified coordinates: " +
               r.result.error).c_str());

        QueryLodVariant flat_cube_z = {};
        flat_cube_z.dim = 3;
        flat_cube_z.coord_comps = 3;
        flat_cube_z.flat_input = true;
        r = llvm_compile_blob(make_query_lod_module(flat_cube_z));
        CHECK(!r.result.ok && r.result.error.find("flat") != std::string::npos,
              ("queryLod rejects flat cube z coordinate: " +
               r.result.error).c_str());
    }
}

// Raw SPIR-V module for 32-bit OpFRem: v[2] = OpFRem(v[0], v[1]).
std::vector<uint8_t> frem_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 22u, 0u};
    ins(17, {1});                       // OpCapability Shader
    ins(14, {0, 1});                    // OpMemoryModel Logical GLSL450
    ins(15, {5, 13, 0x6e69616du});      // OpEntryPoint GLCompute %main "main"
    ins(16, {13, 17, 1, 1, 1});         // OpExecutionMode LocalSize 1 1 1
    ins(71, {4, 6, 4});                 // OpDecorate %arr ArrayStride 4
    ins(72, {5, 0, 35, 0});             // OpMemberDecorate %block 0 Offset 0
    ins(71, {12, 34, 0});               // DescriptorSet 0
    ins(71, {12, 33, 0});               // Binding 0
    ins(19, {1});                       // void
    ins(33, {2, 1});                    // function type
    ins(22, {3, 32});                   // float
    ins(21, {8, 32, 0});                // uint (access-chain index type)
    ins(29, {4, 3});                    // runtime array float
    ins(30, {5, 4});                    // block struct
    ins(32, {6, 12, 5});                // ptr StorageBuffer block
    ins(32, {7, 12, 3});                // ptr StorageBuffer float
    ins(43, {8, 9, 0});                 // constant uint 0
    ins(43, {8, 10, 1});                // constant uint 1
    ins(43, {8, 11, 2});                // constant uint 2
    ins(59, {6, 12, 12});               // OpVariable %buf StorageBuffer
    ins(54, {1, 13, 0, 2});             // OpFunction main
    ins(248, {14});                     // OpLabel
    ins(65, {7, 15, 12, 9, 9});         // %p0 = &v[0]
    ins(61, {3, 16, 15});               // %a = load %p0
    ins(65, {7, 17, 12, 9, 10});        // %p1 = &v[1]
    ins(61, {3, 18, 17});               // %b = load %p1
    ins(65, {7, 19, 12, 9, 11});        // %p2 = &v[2]
    ins(140, {3, 20, 16, 18});          // OpFRem %r = %a, %b
    ins(62, {19, 20});                  // store %p2, %r
    ins(253, {});                       // OpReturn
    ins(56, {});                        // OpFunctionEnd
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}
// Raw SPIR-V module exercising the core float-classification ops
// OpIsFinite/OpIsNormal/OpSignBitSet on v[0], writing float 0/1 results to
// v[1..3].
std::vector<uint8_t> float_class_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 40u, 0u};
    ins(17, {1});                       // OpCapability Shader
    ins(14, {0, 1});                    // OpMemoryModel Logical GLSL450
    ins(15, {5, 17, 0x6e69616du});      // OpEntryPoint GLCompute %main "main"
    ins(16, {17, 17, 1, 1, 1});         // LocalSize 1 1 1
    ins(71, {4, 6, 4});                 // ArrayStride 4
    ins(72, {5, 0, 35, 0});             // Member 0 Offset 0
    ins(71, {16, 34, 0});               // DescriptorSet 0
    ins(71, {16, 33, 0});               // Binding 0
    ins(19, {1});                       // void
    ins(33, {2, 1});                    // function type
    ins(22, {3, 32});                   // float
    ins(21, {8, 32, 0});                // uint
    ins(20, {9});                       // bool
    ins(29, {4, 3});                    // runtime array float
    ins(30, {5, 4});                    // block struct
    ins(32, {6, 12, 5});                // ptr StorageBuffer block
    ins(32, {7, 12, 3});                // ptr StorageBuffer float
    ins(43, {8, 10, 0});                // uint 0
    ins(43, {8, 11, 1});                // uint 1
    ins(43, {8, 12, 2});                // uint 2
    ins(43, {8, 13, 3});                // uint 3
    ins(43, {3, 14, 0});                // float 0.0
    ins(43, {3, 15, 0x3f800000u});      // float 1.0
    ins(59, {6, 16, 12});               // OpVariable %buf StorageBuffer
    ins(54, {1, 17, 0, 2});             // OpFunction main
    ins(248, {18});                     // OpLabel
    ins(65, {7, 20, 16, 10, 10});       // &v[0]
    ins(61, {3, 21, 20});               // load x
    ins(158, {9, 22, 21});              // OpIsFinite
    ins(159, {9, 23, 21});              // OpIsNormal
    ins(160, {9, 24, 21});              // OpSignBitSet
    ins(169, {3, 25, 22, 15, 14});      // select finite ? 1 : 0
    ins(169, {3, 26, 23, 15, 14});      // select normal ? 1 : 0
    ins(169, {3, 27, 24, 15, 14});      // select sign ? 1 : 0
    ins(65, {7, 28, 16, 10, 11});       // &v[1]
    ins(62, {28, 25});
    ins(65, {7, 29, 16, 10, 12});       // &v[2]
    ins(62, {29, 26});
    ins(65, {7, 30, 16, 10, 13});       // &v[3]
    ins(62, {30, 27});
    ins(253, {});
    ins(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

// Core Vulkan 1.1 shaderDrawParameters intrinsics and negative matrix
// through the full SPIR-V -> LLVM IR -> opt -> AISA pipeline.
void test_draw_parameters() {
    aurora::LlvmCompileResult pack =
        llvm_compile(shader("draw_params_pack.vert.spv"));
    CHECK(pack.result.ok,
          ("draw_params_pack.vert: " + pack.result.error).c_str());
    if (pack.result.ok) {
        CHECK(pack.result.graphics.uses_shader_draw_parameters,
              "draw_params_pack.vert metadata uses_shader_draw_parameters");
        CHECK(pack.spirv_ir.find("call i32 @aurora.base_vertex()") !=
                  std::string::npos,
              "BaseVertex lowers to @aurora.base_vertex()");
        CHECK(pack.spirv_ir.find("call i32 @aurora.base_instance()") !=
                  std::string::npos,
              "BaseInstance lowers to @aurora.base_instance()");
        CHECK(pack.spirv_ir.find("call i32 @aurora.draw_index()") !=
                  std::string::npos,
              "DrawIndex lowers to @aurora.draw_index()");
        CHECK(!pack.result.code.empty(), "draw_params_pack.vert emits AISA");
        CHECK(pack.result.listing.find("LDC") != std::string::npos,
              "draw-parameter builtins lower to constant-bank LDC");
    }
    for (const char* file : {"draw_params_base_vertex.vert.spv",
                             "draw_params_base_instance.vert.spv",
                             "draw_params_draw_index.vert.spv",
                             "draw_params_all.vert.spv"}) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(file));
        CHECK(lr.result.ok,
              (std::string(file) + ": " + lr.result.error).c_str());
        CHECK(lr.result.graphics.uses_shader_draw_parameters &&
                  !lr.result.code.empty(),
              (std::string(file) + ": draw-parameter metadata + code").c_str());
    }
    aurora::LlvmCompileResult frag =
        llvm_compile(shader("draw_params.frag.spv"));
    CHECK(frag.result.ok,
          ("draw_params.frag: " + frag.result.error).c_str());
    if (frag.result.ok) {
        CHECK(!frag.result.graphics.uses_shader_draw_parameters,
              "draw_params.frag has no draw-parameter metadata");
    }
    {
        aurora::LlvmCompileResult u =
            llvm_compile(shader("draw_params_unsigned.spv"));
        CHECK(u.result.ok,
              ("draw_params_unsigned: " + u.result.error).c_str());
        if (u.result.ok) {
            CHECK(u.result.requires_shader_draw_parameters &&
                      u.result.graphics.uses_shader_draw_parameters,
                  "unsigned vertex builtins accepted with metadata");
        }
    }
    for (const char* file : {"draw_params_cap_only.spv",
                             "draw_params_ext_only.spv"}) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(file));
        CHECK(lr.result.ok,
              (std::string(file) + ": " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.requires_shader_draw_parameters &&
                      !lr.result.graphics.uses_shader_draw_parameters,
                  (std::string(file) +
                   ": capability/ext-only feature metadata").c_str());
        }
    }
    struct Negative {
        const char* file;
        const char* needle;
        const char* label;
    };
    const Negative kNeg[] = {
        {"draw_params_bad_frag.spv", "vertex-stage builtin",
         "fragment BaseVertex rejected"},
        {"draw_params_bad_compute.spv", "vertex-stage builtin",
         "compute BaseInstance rejected"},
        {"draw_params_bad_frag_out.spv", "Input variable",
         "fragment BaseVertex output rejected"},
        {"draw_params_bad_float.spv", "32-bit scalar",
         "float BaseVertex rejected"},
        {"draw_params_bad_vec.spv", "32-bit scalar",
         "vector BaseInstance rejected"},
        {"draw_params_bad_i64.spv", "32-bit scalar",
         "int64 DrawIndex rejected"},
        {"draw_params_bad_alias.spv", "Location/Index",
         "BaseVertex/Location alias rejected"},
        {"draw_params_bad_index.spv", "Location/Index",
         "DrawIndex/Index alias rejected"},
        {"draw_params_bad_interp.spv", "interpolation qualifier",
         "BaseInstance interpolation qualifier rejected"},
        {"draw_params_bad_dup_var.spv", "multiple vertex BaseVertex",
         "duplicate BaseVertex declarations rejected"},
        {"draw_params_bad_dup_deco.spv", "duplicate BuiltIn decoration",
         "duplicate BaseVertex BuiltIn decoration rejected"},
        {"draw_params_bad_struct.spv", "standalone Input variable",
         "struct-member BaseVertex rejected"},
        {"draw_params_bad_store.spv", "read-only",
         "store to BaseInstance input rejected"},
        {"draw_params_bad_nocap.spv", "DrawParameters capability",
         "BaseVertex without DrawParameters capability rejected"},
        {"draw_params_bad_load_type.spv", "load as a 32-bit integer",
         "malformed BaseVertex OpLoad result type rejected"},
        {"draw_params_bad_geom.spv", "execution model 3",
         "geometry draw-parameter builtin rejected"},
        {"draw_params_bad_tesc.spv", "Tessellation is not supported",
         "tessellation-control draw-parameter builtin rejected"},
        {"draw_params_bad_tese.spv", "Tessellation is not supported",
         "tessellation-evaluation draw-parameter builtin rejected"},
        {"draw_params_bad_vindex_frag.spv", "VertexIndex is a vertex-stage",
         "fragment VertexIndex rejected"},
        {"draw_params_bad_vindex_vec.spv", "VertexIndex must be a 32-bit scalar",
         "vector VertexIndex rejected"},
        {"draw_params_bad_iindex_type.spv",
         "InstanceIndex must be a 32-bit scalar",
         "float InstanceIndex rejected"},
        {"draw_params_bad_vindex_loc.spv", "Location/Index",
         "VertexIndex/Location alias rejected"},
        {"draw_params_bad_iindex_store.spv", "read-only",
         "store to InstanceIndex input rejected"},
        {"draw_params_bad_vindex_dup.spv", "multiple vertex VertexIndex",
         "duplicate VertexIndex declarations rejected"},
        {"draw_params_bad_iindex_struct.spv", "standalone Input variable",
         "struct-member InstanceIndex rejected"},
        {"draw_params_bad_vindex_interp.spv", "interpolation qualifier",
         "VertexIndex interpolation qualifier rejected"},
    };
    for (const Negative& n : kNeg) {
        aurora::LlvmCompileResult bad = llvm_compile(shader(n.file));
        CHECK(!bad.result.ok, n.label);
        CHECK(bad.result.error.find(n.needle) != std::string::npos,
              (std::string(n.label) + ": " + bad.result.error).c_str());
    }
    std::printf("  draw_parameters/LLVM: 3 constant-bank intrinsics, preserved "
                "metadata, 26 negatives rejected\n");
}

void test_glsl_ops() {
    // OpFRem raw SPIR-V path (GLSL has no direct operator for it).
    {
        const std::vector<uint8_t> blob = frem_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok, ("OpFRem: " + lr.result.error).c_str());
        if (lr.result.ok) {
            const float cases[][3] = {
                {5.5f, 2.0f, 1.5f},
                {-5.5f, 2.0f, -1.5f},
                {5.5f, -2.0f, 1.5f},
                {-5.5f, -2.0f, -1.5f},
            };
            int bad = 0;
            for (const auto& c : cases) {
                std::vector<uint8_t> in(12, 0), out;
                std::memcpy(in.data(), &c[0], 4);
                std::memcpy(in.data() + 4, &c[1], 4);
                CHECK(run_buffer_kernel(lr.result, in, &out, nullptr, 1),
                      "OpFRem dispatch");
                float got = 0.0f;
                if (out.size() >= 12) std::memcpy(&got, out.data() + 8, 4);
                if (got != c[2]) ++bad;
            }
            CHECK(bad == 0,
                  ("OpFRem mismatches: " + std::to_string(bad)).c_str());
        }
    }

    // Core float classification ops on normal, subnormal, zero, inf and NaN.
    {
        const std::vector<uint8_t> blob = float_class_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok, ("float_class: " + lr.result.error).c_str());
        if (lr.result.ok) {
            struct Case {
                uint32_t bits;
                float fin, nor, sgn;
            } cases[] = {
                {0x3f800000u, 1.0f, 1.0f, 0.0f},   // 1.0 normal
                {0x00000000u, 1.0f, 0.0f, 0.0f},   // +0
                {0x80000000u, 1.0f, 0.0f, 1.0f},   // -0
                {0x00000001u, 1.0f, 0.0f, 0.0f},   // subnormal
                {0x7f800000u, 0.0f, 0.0f, 0.0f},   // +inf
                {0xff800000u, 0.0f, 0.0f, 1.0f},   // -inf
                {0x7fc00000u, 0.0f, 0.0f, 0.0f},   // qNaN
                {0xbf000000u, 1.0f, 1.0f, 1.0f},   // -0.5 normal
            };
            int bad = 0;
            for (const auto& c : cases) {
                std::vector<uint8_t> in(16, 0), out;
                std::memcpy(in.data(), &c.bits, 4);
                CHECK(run_buffer_kernel(lr.result, in, &out, nullptr, 1),
                      "float_class dispatch");
                float got[3] = {0.0f, 0.0f, 0.0f};
                if (out.size() >= 16) std::memcpy(got, out.data() + 4, 12);
                if (got[0] != c.fin || got[1] != c.nor || got[2] != c.sgn)
                    ++bad;
            }
            CHECK(bad == 0,
                  ("float_class mismatches: " + std::to_string(bad)).c_str());
        }
    }

    // Uniform-buffer selector load + OpSwitch stays on the uniform path and
    // executes on the RefBackend.
    {
        aurora::LlvmCompileResult us =
            llvm_compile(shader("uniform_switch.spv"));
        CHECK(us.result.ok, ("uniform_switch: " + us.result.error).c_str());
        if (us.result.ok) {
            CHECK(us.spirv_ir.find("@aurora.uniform_buffer") !=
                      std::string::npos,
                  "uniform block lowers through @aurora.uniform_buffer");
            int bad = 0;
            const struct { int sel; int want; } cases[] = {
                {0, 10}, {1, 20}, {2, 30}, {7, 99}};
            for (const auto& c : cases) {
                std::vector<uint8_t> in(4, 0), out;
                std::memcpy(in.data(), &c.sel, 4);
                CHECK(run_buffer_kernel(us.result, in, &out, nullptr, 1),
                      "uniform switch dispatch");
                int got = -1;
                if (out.size() >= 4) std::memcpy(&got, out.data(), 4);
                if (got != c.want) ++bad;
            }
            CHECK(bad == 0,
                  ("uniform switch mismatches: " + std::to_string(bad)).c_str());
        }
    }

    // Full GLSL op breadth kernel: pack/unpack, isnan/isinf, mod/fma/sign/
    // mix/step/smoothstep.
    aurora::LlvmCompileResult ops = llvm_compile(shader("glsl_ops.spv"));
    CHECK(ops.result.ok, ("glsl_ops: " + ops.result.error).c_str());
    if (!ops.result.ok) return;
    {
        auto clampf = [](float x, float lo, float hi) {
            return x < lo ? lo : (x > hi ? hi : x);
        };
        auto round_away = [](float x) -> int32_t {
            return x >= 0.0f ? static_cast<int32_t>(x + 0.5f)
                             : static_cast<int32_t>(x - 0.5f);
        };
        auto pack_unorm = [&](float x, float scale) -> uint32_t {
            const float c = clampf(x, 0.0f, 1.0f) * scale;
            return static_cast<uint32_t>(clampf(c + 0.5f, 0.0f, scale));
        };
        auto pack_snorm = [&](float x, float scale) -> uint32_t {
            const float c = clampf(x, -1.0f, 1.0f) * scale;
            return static_cast<uint32_t>(round_away(c)) & 0xFFFFu;
        };
        auto half_bits = [](float v) -> uint16_t {
            if (v == -1.0f) return 0xBC00u;
            if (v == -0.5f) return 0xB800u;
            if (v == 0.0f) return 0x0000u;
            if (v == 0.5f) return 0x3800u;
            if (v == 1.0f) return 0x3C00u;
            if (v == 2.0f) return 0x4000u;
            return 0xFFFFu;
        };
        auto half_value = [](uint16_t h) -> float {
            if (h == 0xBC00u) return -1.0f;
            if (h == 0xB800u) return -0.5f;
            if (h == 0x0000u) return 0.0f;
            if (h == 0x3800u) return 0.5f;
            if (h == 0x3C00u) return 1.0f;
            if (h == 0x4000u) return 2.0f;
            return 0.0f;
        };
        const float fvals[5] = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
        const uint32_t spats[6] = {0x7FC00000u, 0x7F800000u, 0xFF800000u,
                                   0x3F800000u, 0x00000000u, 0x7FC00001u};
        const uint16_t hvals[6] = {0x0000u, 0x3800u, 0xB800u,
                                   0x3C00u, 0xBC00u, 0x4000u};
        const size_t buf_size = 8192;
        std::vector<uint8_t> in(buf_size, 0);
        uint32_t uin[32][4]{};
        for (uint32_t i = 0; i < 32; ++i) {
            float f[4];
            for (int j = 0; j < 4; ++j) {
                f[j] = fvals[(i + j) % 5];
                std::memcpy(in.data() + i * 16 + j * 4, &f[j], 4);
            }
            uin[i][0] = spats[i % 6];
            uin[i][1] = 0x7FFF8000u ^ (i * 0x01010101u);
            uin[i][2] = 0x80007FFFu ^ (i * 0x00010001u);
            const uint16_t lo = hvals[i % 6];
            const uint16_t hi = hvals[(i + 2) % 6];
            uin[i][3] = (static_cast<uint32_t>(hi) << 16) | lo;
            std::memcpy(in.data() + 512 + i * 16, uin[i], 16);
        }
        std::vector<uint8_t> out;
        uint64_t insns = 0;
        CHECK(run_buffer_kernel(ops.result, in, &out, &insns, 1),
              "glsl_ops dispatch");
        if (out.size() < buf_size) return;
        auto read_u32 = [&](size_t off) {
            uint32_t v = 0;
            std::memcpy(&v, out.data() + off, 4);
            return v;
        };
        auto read_f32 = [&](size_t off) {
            float v = 0.0f;
            std::memcpy(&v, out.data() + off, 4);
            return v;
        };
        auto close = [](float a, float b, float eps) {
            return std::fabs(a - b) <= eps;
        };
        int bad = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            const float f[4] = {fvals[(i + 0) % 5], fvals[(i + 1) % 5],
                                fvals[(i + 2) % 5], fvals[(i + 3) % 5]};
            const uint32_t hi = uin[i][1] >> 16, lo = uin[i][1] & 0xFFFFu;
            // Packed uint outputs.
            const uint32_t unorm2 =
                pack_unorm(f[0], 65535.0f) |
                (pack_unorm(f[1], 65535.0f) << 16);
            const uint32_t snorm2 =
                pack_snorm(f[0], 32767.0f) |
                (pack_snorm(f[1], 32767.0f) << 16);
            uint32_t unorm4 = 0, snorm4 = 0;
            for (int c = 0; c < 4; ++c) {
                unorm4 |= pack_unorm(f[c], 255.0f) << (8 * c);
                snorm4 |= (pack_snorm(f[c], 127.0f) & 0xFFu) << (8 * c);
            }
            const uint32_t halfp =
                static_cast<uint32_t>(half_bits(f[2])) |
                (static_cast<uint32_t>(half_bits(f[3])) << 16);
            const uint32_t exp_u[5] = {unorm2, snorm2, unorm4, snorm4, halfp};
            for (int k = 0; k < 5; ++k) {
                const uint32_t got =
                    read_u32(1024 + (static_cast<uint32_t>(k) * 32 + i) * 4);
                if (got != exp_u[k]) ++bad;
            }
            auto read_fout = [&](int k, int c) {
                return read_f32(2048 + (static_cast<size_t>(k) * 32 + i) * 16 +
                                static_cast<size_t>(c) * 4);
            };
            // Unpack outputs.
            if (!close(read_fout(0, 0), lo / 65535.0f, 1e-6f) ||
                !close(read_fout(0, 1), hi / 65535.0f, 1e-6f)) ++bad;
            auto snorm_val = [&](uint32_t bits16) {
                int16_t sv = static_cast<int16_t>(bits16 & 0xFFFFu);
                return clampf(sv / 32767.0f, -1.0f, 1.0f);
            };
            if (!close(read_fout(1, 0), snorm_val(lo), 1e-6f) ||
                !close(read_fout(1, 1), snorm_val(hi), 1e-6f)) ++bad;
            const uint32_t uz = uin[i][2];
            for (int c = 0; c < 4; ++c) {
                const uint32_t byte = (uz >> (8 * c)) & 0xFFu;
                const float eu = byte / 255.0f;
                const float es =
                    clampf(static_cast<int8_t>(byte) / 127.0f, -1.0f, 1.0f);
                if (!close(read_fout(2, c), eu, 1e-6f)) ++bad;
                if (!close(read_fout(3, c), es, 1e-6f)) ++bad;
            }
            const uint32_t uw = uin[i][3];
            if (!close(read_fout(4, 0), half_value(uw & 0xFFFFu), 0.0f) ||
                !close(read_fout(4, 1), half_value(uw >> 16), 0.0f)) ++bad;
            const float a = static_cast<float>(i) * 0.125f - 1.5f;
            const float c = 1.25f;
            const float e_mod = a - c * std::floor(a / c);
            if (!close(read_fout(5, 0), e_mod, 1e-5f) ||
                !close(read_fout(5, 1), std::fma(a, c, 0.25f), 1e-5f) ||
                !close(read_fout(5, 2), (a > 0.0f ? 1.0f : (a < 0.0f ? -1.0f : 0.0f)), 0.0f) ||
                !close(read_fout(5, 3), a * 0.75f + c * 0.25f, 1e-5f)) ++bad;
            const float e_step = a >= 0.5f ? 1.0f : 0.0f;
            const float t = clampf((a + 1.0f) / 3.0f, 0.0f, 1.0f);
            const float e_smooth = t * t * (3.0f - 2.0f * t);
            if (!close(read_fout(6, 0), e_step, 0.0f) ||
                !close(read_fout(6, 1), e_smooth, 1e-5f)) ++bad;
            for (int c = 0; c < 4; ++c) {
                const uint32_t bits = uin[i][c];
                const bool isnan = (bits & 0x7F800000u) == 0x7F800000u &&
                                   (bits & 0x007FFFFFu) != 0;
                const bool isinf = (bits & 0x7FFFFFFFu) == 0x7F800000u;
                if (!close(read_fout(7, c), isnan ? 1.0f : 0.0f, 0.0f))
                    ++bad;
                if (!close(read_fout(8, c), isinf ? 1.0f : 0.0f, 0.0f))
                    ++bad;
            }
        }
        CHECK(bad == 0,
              ("glsl_ops mismatches: " + std::to_string(bad)).c_str());
        std::printf("  glsl_ops/LLVM: %zu AISA words, %llu warp "
                    "instructions, pack/unpack+isnan+isinf+math ok\n",
                    ops.result.code.size(),
                    static_cast<unsigned long long>(insns));
    }
}

void test_glsl_vector_ops() {
    aurora::LlvmCompileResult lr =
        llvm_compile(shader("glsl_vector_ops.spv"));
    CHECK(lr.result.ok, ("glsl_vector_ops: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    const size_t kBuf = 12288;
    std::vector<uint8_t> in(kBuf, 0);
    float av[32][4]{};
    float bv[32][4]{};
    for (uint32_t i = 0; i < 32; ++i) {
        av[i][0] = 0.5f + static_cast<float>(i % 4) * 0.5f;
        av[i][1] = 0.25f + static_cast<float>(i % 3) * 0.25f;
        av[i][2] = 0.75f;
        av[i][3] = 1.0f;
        bv[i][0] = 1.0f;
        bv[i][1] = 0.5f;
        bv[i][2] = 0.25f + static_cast<float>(i % 3) * 0.25f;
        bv[i][3] = 1.0f;
        std::memcpy(in.data() + i * 16, av[i], 16);
        std::memcpy(in.data() + 512 + i * 16, bv[i], 16);
    }
    std::vector<uint8_t> out;
    uint64_t insns = 0;
    CHECK(run_buffer_kernel(lr.result, in, &out, &insns, 1),
          "glsl_vector_ops dispatch");
    if (out.size() < kBuf) return;
    auto fo = [&](int block, uint32_t lane, int comp) {
        float v = 0.0f;
        std::memcpy(&v,
                    out.data() + 1024 +
                        (static_cast<size_t>(block) * 32 + lane) * 16 +
                        static_cast<size_t>(comp) * 4,
                    4);
        return v;
    };
    auto close = [](float a, float b, float eps) {
        return std::fabs(a - b) <= eps;
    };
    int bad = 0;
    int bad_blocks[16] = {};
    auto ck = [&](int block, float got, float want, float eps,
                  uint32_t lane) {
        if (close(got, want, eps)) return;
        ++bad;
        ++bad_blocks[block];
        if (bad <= 8)
            std::fprintf(stderr,
                         "glsl_vector_ops mismatch lane %u block %d got "
                         "%.9g want %.9g\n",
                         lane, block, got, want);
    };
    const float pi = 3.14159265358979323846f;
    for (uint32_t i = 0; i < 32; ++i) {
        const float* va = av[i];
        const float* vb = bv[i];
        float la = 0.0f, lb = 0.0f, dist = 0.0f;
        for (int c = 0; c < 4; ++c) {
            la += va[c] * va[c];
            lb += vb[c] * vb[c];
            const float d = va[c] - vb[c];
            dist += d * d;
        }
        la = std::sqrt(la);
        lb = std::sqrt(lb);
        dist = std::sqrt(dist);
        const float x = static_cast<float>(i) * 0.125f - 1.5f;
        const float rnd = std::round(x);
        const float fl = std::floor(x);
        const float frac = x - fl;
        const int fli = static_cast<int>(fl);
        const float re = (frac > 0.5f ||
                          (frac == 0.5f && (fli % 2) != 0))
                             ? fl + 1.0f
                             : fl;
        ck(0, fo(0, i, 0), la, 1e-4f, i);
        ck(0, fo(0, i, 1), dist, 1e-4f, i);
        ck(0, fo(0, i, 2), rnd, 0.0f, i);
        ck(0, fo(0, i, 3), re, 0.0f, i);
        ck(1, fo(1, i, 0), x * (pi / 180.0f), 1e-5f, i);
        ck(1, fo(1, i, 1), x * (180.0f / pi), 1e-4f, i);
        ck(1, fo(1, i, 2), 1.0f / std::sqrt(std::fabs(x) + 0.5f), 1e-4f,
           i);
        const float cr[3] = {
            va[1] * vb[2] - va[2] * vb[1],
            va[2] * vb[0] - va[0] * vb[2],
            va[0] * vb[1] - va[1] * vb[0]};
        for (int c = 0; c < 3; ++c)
            ck(2, fo(2, i, c), cr[c], 1e-5f, i);
        const float la3 =
            std::sqrt(va[0] * va[0] + va[1] * va[1] + va[2] * va[2]);
        const float lb3 =
            std::sqrt(vb[0] * vb[0] + vb[1] * vb[1] + vb[2] * vb[2]);
        float nb[3] = {vb[0] / lb3, vb[1] / lb3, vb[2] / lb3};
        float na[3] = {va[0] / la3, va[1] / la3, va[2] / la3};
        const float dn = nb[0] * va[0] + nb[1] * va[1] + nb[2] * va[2];
        for (int c = 0; c < 3; ++c) {
            const float refl = va[c] - 2.0f * dn * nb[c];
            ck(3, fo(3, i, c), refl, 1e-4f, i);
            const float ff =
                (na[0] * vb[0] + na[1] * vb[1] + na[2] * vb[2]) < 0.0f
                    ? va[c]
                    : -va[c];
            ck(4, fo(4, i, c), ff, 1e-5f, i);
            const float eta = 0.5f;
            const float dnn = nb[0] * va[0] + nb[1] * va[1] +
                              nb[2] * va[2];
            const float k = 1.0f - eta * eta * (1.0f - dnn * dnn);
            const float refr =
                k < 0.0f
                    ? 0.0f
                    : eta * va[c] -
                          (eta * dnn + std::sqrt(k)) * nb[c];
            ck(5, fo(5, i, c), refr, 1e-4f, i);
            ck(6, fo(6, i, c), na[c], 1e-4f, i);
        }
        for (int c = 0; c < 4; ++c)
            ck(7, fo(7, i, c), va[c] / la, 1e-4f, i);

        const float p = 2.0f + static_cast<float>(i & 1u);
        const float M[3][3] = {
            {p, 0.0f, 0.1f}, {0.1f, 3.0f, 0.0f}, {0.0f, 0.2f, 4.0f}};
        const float det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
                          M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                          M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
        ck(8, fo(8, i, 0), det, 1e-4f, i);
        for (int r = 0; r < 3; ++r) {
            const float tv = M[0][r] * va[0] + M[1][r] * va[1] +
                             M[2][r] * va[2];
            ck(8, fo(8, i, 1 + r), tv, 1e-4f, i);
        }
        float inv[3][3];
        inv[0][0] = (M[1][1] * M[2][2] - M[1][2] * M[2][1]) / det;
        inv[0][1] = (M[0][2] * M[2][1] - M[0][1] * M[2][2]) / det;
        inv[0][2] = (M[0][1] * M[1][2] - M[0][2] * M[1][1]) / det;
        inv[1][0] = (M[1][2] * M[2][0] - M[1][0] * M[2][2]) / det;
        inv[1][1] = (M[0][0] * M[2][2] - M[0][2] * M[2][0]) / det;
        inv[1][2] = (M[0][2] * M[1][0] - M[0][0] * M[1][2]) / det;
        inv[2][0] = (M[1][0] * M[2][1] - M[1][1] * M[2][0]) / det;
        inv[2][1] = (M[0][1] * M[2][0] - M[0][0] * M[2][1]) / det;
        inv[2][2] = (M[0][0] * M[1][1] - M[0][1] * M[1][0]) / det;
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 3; ++r)
                ck(9 + c, fo(9 + c, i, r), inv[r][c], 1e-4f, i);
            for (int r = 0; r < 3; ++r)
                ck(12 + c, fo(12 + c, i, r), va[r] * vb[c], 1e-5f, i);
        }
    }
    if (bad) {
        std::fprintf(stderr, "glsl_vector_ops bad blocks:");
        for (int b = 0; b < 16; ++b)
            if (bad_blocks[b]) std::fprintf(stderr, " %d:%d", b, bad_blocks[b]);
        std::fprintf(stderr, "\n");
    }
    CHECK(bad == 0,
          ("glsl_vector_ops mismatches: " + std::to_string(bad)).c_str());
    std::printf("  glsl_vector_ops/LLVM: %zu AISA words, %llu warp "
                "instructions, vector/matrix ops ok\n",
                lr.result.code.size(),
                static_cast<unsigned long long>(insns));
    aurora::LlvmCompileResult rops =
        llvm_compile(shader("glsl_rtl_ops.spv"));
    CHECK(rops.result.ok, ("glsl_rtl_ops: " + rops.result.error).c_str());
    if (rops.result.ok)
        CHECK(rops.result.listing.find("FFMA") != std::string::npos &&
                  rops.result.listing.find("FMIN") != std::string::npos,
              "glsl_rtl_ops lowers RTL-supported FP ops");
}

void test_glsl_vec_index() {
    aurora::LlvmCompileResult lr = llvm_compile(shader("glsl_vec_index.spv"));
    CHECK(lr.result.ok, ("glsl_vec_index: " + lr.result.error).c_str());
    if (!lr.result.ok) return;
    const size_t kBuf = 4096;
    std::vector<uint8_t> in(kBuf, 0);
    float av[32][4]{}, bv[32][4]{};
    for (uint32_t i = 0; i < 32; ++i) {
        av[i][0] = 0.5f + static_cast<float>(i % 4) * 0.5f;
        av[i][1] = 0.25f + static_cast<float>(i % 3) * 0.25f;
        av[i][2] = 0.75f;
        av[i][3] = 1.0f;
        bv[i][0] = 1.0f;
        bv[i][1] = 0.5f;
        bv[i][2] = 0.25f + static_cast<float>(i % 3) * 0.25f;
        bv[i][3] = 1.0f;
        std::memcpy(in.data() + i * 16, av[i], 16);
        std::memcpy(in.data() + 512 + i * 16, bv[i], 16);
        const int32_t idx = static_cast<int32_t>((i % 7) - 3);
        std::memcpy(in.data() + 1024 + i * 16, &idx, 4);
    }
    std::vector<uint8_t> out;
    CHECK(run_buffer_kernel(lr.result, in, &out, nullptr, 1),
          "glsl_vec_index dispatch");
    if (out.size() < kBuf) return;
    auto fo = [&](size_t base, uint32_t lane, int comp) {
        float v = 0.0f;
        std::memcpy(&v, out.data() + base + lane * 16 + comp * 4, 4);
        return v;
    };
    auto close = [](float a, float b) { return std::fabs(a - b) <= 1e-5f; };
    int bad = 0;
    for (uint32_t i = 0; i < 32; ++i) {
        const int idx = static_cast<int32_t>((i % 7) - 3);
        const uint32_t k = static_cast<uint32_t>(idx) & 3u;
        float ev[4], ew[4];
        std::memcpy(ev, av[i], 16);
        std::memcpy(ew, bv[i], 16);
        ev[k] = ev[k] + static_cast<float>(k) + 1.0f;
        ew[k] = ew[k] + 2.0f;
        for (int c = 0; c < 4; ++c) {
            if (!close(fo(1536, i, c), ev[c])) ++bad;
            if (!close(fo(2048, i, c), ew[c])) ++bad;
        }
        if (!close(fo(2560, i, 0), av[i][k] + bv[i][k])) ++bad;
    }
    CHECK(bad == 0,
          ("glsl_vec_index mismatches: " + std::to_string(bad)).c_str());
    std::printf("  glsl_vec_index/LLVM: %zu AISA words, dynamic vector "
                "component indexing ok\n",
                lr.result.code.size());
}

void test_texel_buffers() {
    aurora::LlvmCompileResult uni =
        llvm_compile(shader("texel_buffer_uniform.spv"));
    CHECK(uni.result.ok,
          ("texel_buffer_uniform.spv: " + uni.result.error).c_str());
    if (uni.result.ok) {
        CHECK(uni.result.bindings.size() == 4,
              "uniform texel buffer has four bindings");
        for (size_t i = 0; i < 3 && i < uni.result.bindings.size(); ++i) {
            const aurora::BindingSlot& b = uni.result.bindings[i];
            CHECK(b.kind ==
                      aurora::BindingSlot::Kind::UniformTexelBuffer,
                  "uniform texel buffer binding kind");
            CHECK(b.storage_format ==
                      (i == 0 ? aurora::BindingSlot::StorageFormat::R32Sfloat
                       : i == 1
                           ? aurora::BindingSlot::StorageFormat::R32Uint
                           : aurora::BindingSlot::StorageFormat::R32Sint),
                  "uniform texel buffer R32 format metadata");
        }
        CHECK(uni.spirv_ir.find("@aurora.storage_image_load_u32") !=
                  std::string::npos,
              "uniform texel fetch uses guarded u32 load intrinsic");
        CHECK(uni.result.listing.find("TEX") == std::string::npos &&
                  uni.result.listing.find("TLD") == std::string::npos,
              "uniform texel buffer does not use the TEX/TLD path");
    }
    aurora::LlvmCompileResult u32 =
        llvm_compile(shader("texel_buffer_storage_u32.spv"));
    CHECK(u32.result.ok,
          ("texel_buffer_storage_u32.spv: " + u32.result.error).c_str());
    if (u32.result.ok) {
        CHECK(u32.result.bindings.size() == 4,
              "storage u32 texel buffer has four bindings");
        for (size_t i = 0; i < 3 && i < u32.result.bindings.size(); ++i)
            CHECK(u32.result.bindings[i].kind ==
                      aurora::BindingSlot::Kind::StorageTexelBuffer &&
                      u32.result.bindings[i].storage_format ==
                          aurora::BindingSlot::StorageFormat::R32Uint,
                  "storage u32 texel buffer binding metadata");
        CHECK(u32.result.listing.find("ATOM.ADD.U32") != std::string::npos &&
                  u32.result.listing.find("LDG.U32") != std::string::npos &&
                  u32.result.listing.find("STG.U32") != std::string::npos,
              "storage u32 texel buffer uses guarded LDG/STG/ATOM");
    }
    aurora::LlvmCompileResult s32 =
        llvm_compile(shader("texel_buffer_storage_s32.spv"));
    CHECK(s32.result.ok,
          ("texel_buffer_storage_s32.spv: " + s32.result.error).c_str());
    if (s32.result.ok)
        for (size_t i = 0; i < 3 && i < s32.result.bindings.size(); ++i)
            CHECK(s32.result.bindings[i].kind ==
                      aurora::BindingSlot::Kind::StorageTexelBuffer &&
                      s32.result.bindings[i].storage_format ==
                          aurora::BindingSlot::StorageFormat::R32Sint,
                  "storage s32 texel buffer binding metadata");
    struct FmtCase {
        const char* file;
        aurora::BindingSlot::StorageFormat fmt;
    };
    const FmtCase kFmts[] = {
        {"texel_buffer_storage_rgba8.spv",
         aurora::BindingSlot::StorageFormat::Rgba8Unorm},
        {"texel_buffer_storage_rgba16f.spv",
         aurora::BindingSlot::StorageFormat::Rgba16f},
        {"texel_buffer_storage_r32f.spv",
         aurora::BindingSlot::StorageFormat::R32Sfloat},
    };
    for (const FmtCase& fc : kFmts) {
        aurora::LlvmCompileResult fmts = llvm_compile(shader(fc.file));
        CHECK(fmts.result.ok,
              (std::string(fc.file) + ": " + fmts.result.error).c_str());
        if (!fmts.result.ok) continue;
        CHECK(fmts.result.bindings.size() == 3,
              "storage format texel buffer binding count");
        for (size_t i = 0; i < 2 && i < fmts.result.bindings.size(); ++i)
            CHECK(fmts.result.bindings[i].kind ==
                          aurora::BindingSlot::Kind::StorageTexelBuffer &&
                      fmts.result.bindings[i].storage_format == fc.fmt,
                  "storage texel buffer format metadata");
        CHECK(fmts.result.listing.find("STG.U32") != std::string::npos,
              "storage format texel buffer lowers to guarded STG.U32");
    }
    const std::vector<uint8_t> bad =
        read_file(shader("texel_buffer_storage_bad_format.spv"));
    if (!bad.empty()) {
        aurora::LlvmCompileResult br =
            aurora::compile_spirv_llvm(bad.data(), bad.size(), {});
        CHECK(!br.result.ok, "unsupported storage texel format rejected");
        CHECK(br.result.error.find("bounded texel formats") !=
                  std::string::npos,
              "texel format rejection names the bounded slice");
    }
    std::printf("  texel_buffers/LLVM: uniform R32 fetch + storage R32/"
                "RGBA8/RGBA16F lowering ok\n");
}

// VK_KHR_variable_pointers compiler coverage: positive lowerings (StorageBuffer/
// Workgroup pointer variables, select/copy/phi/function params/returns, null
// select, pointer comparisons, descriptor-array pointer windows, aggregate
// pointer variables, Private pointer params, guarded LDG/STG/LDS/STS/ATOMS)
// and the loud negative matrix.
void test_variable_pointers_llvm() {
    aurora::CompileOptions robust;
    robust.robust_buffer_access = true;
    const std::vector<uint8_t> storage =
        read_file(shader("varptr_storage.spv"));
    CHECK(!storage.empty(), "varptr_storage.spv present");
    if (!storage.empty()) {
        aurora::LlvmCompileResult wide =
            aurora::compile_spirv_llvm(storage.data(), storage.size(), robust);
        aurora::CompileOptions narrow = robust;
        narrow.narrow_addresses = true;
        aurora::LlvmCompileResult rtl =
            aurora::compile_spirv_llvm(storage.data(), storage.size(), narrow);
        CHECK(wide.result.ok,
              ("varptr_storage robust: " + wide.result.error).c_str());
        CHECK(rtl.result.ok,
              ("varptr_storage robust narrow: " + rtl.result.error).c_str());
        if (wide.result.ok) {
            CHECK(wide.result.uses_variable_pointers_storage_buffer &&
                      !wide.result.uses_variable_pointers,
                  "StorageBuffer pointer shader records storage-buffer "
                  "variable pointers feature requirement");
            CHECK(wide.result.listing.find("LDG.U32") != std::string::npos &&
                      wide.result.listing.find("STG.U32") != std::string::npos,
                  "variable pointers lower to global LDG/STG");
            CHECK(wide.result.listing.find("ATOM") != std::string::npos,
                  "variable pointers lower atomics through the selected "
                  "pointer");
            CHECK(wide.result.listing.find("SEL64") != std::string::npos,
                  "pointer select/guard uses 64-bit select");
            CHECK(wide.spirv_ir.find("inttoptr") == std::string::npos,
                  "logical pointer values do not use BDA inttoptr");
        }
        if (rtl.result.ok) {
            CHECK(rtl.result.listing.find("LDG.U32") != std::string::npos &&
                      rtl.result.listing.find("STG.U32") != std::string::npos,
                  "narrow RTL variable pointers keep LDG/STG");
        }
    }
    const std::vector<uint8_t> phi =
        read_file(shader("varptr_storage_phi.spv"));
    CHECK(!phi.empty(), "varptr_storage_phi.spv present");
    if (!phi.empty()) {
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(phi.data(), phi.size(), robust);
        CHECK(r.result.ok, ("varptr_storage_phi: " + r.result.error).c_str());
        if (r.result.ok) {
            CHECK(r.optimized_ir.find("phi i64") != std::string::npos,
                  "StorageBuffer pointer loop forms a 64-bit address phi");
            CHECK(r.result.listing.find("LDG.U32") != std::string::npos &&
                      r.result.listing.find("STG.U32") != std::string::npos,
                  "pointer phi loads/stores lower to LDG/STG");
        }
    }
    const std::vector<uint8_t> guarded =
        read_file(shader("varptr_guarded.spv"));
    CHECK(!guarded.empty(), "varptr_guarded.spv present");
    if (!guarded.empty()) {
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(guarded.data(), guarded.size(), robust);
        CHECK(r.result.ok, ("varptr_guarded: " + r.result.error).c_str());
        if (r.result.ok) {
            CHECK(r.optimized_ir.find("@aurora.null_load_ptr") !=
                          std::string::npos &&
                      r.optimized_ir.find("@aurora.null_store_ptr") !=
                          std::string::npos,
                  "variable-pointer robust guards select null load/store "
                  "scratch");
            CHECK(r.result.listing.find("LDG.U32") != std::string::npos &&
                      r.result.listing.find("STG.U32") != std::string::npos,
                  "guarded variable-pointer accesses lower to LDG/STG");
        }
    }
    const std::vector<uint8_t> workgroup =
        read_file(shader("varptr_workgroup.spv"));
    CHECK(!workgroup.empty(), "varptr_workgroup.spv present");
    if (!workgroup.empty()) {
        aurora::LlvmCompileResult wide =
            aurora::compile_spirv_llvm(workgroup.data(), workgroup.size(),
                                       robust);
        aurora::CompileOptions narrow = robust;
        narrow.narrow_addresses = true;
        aurora::LlvmCompileResult rtl =
            aurora::compile_spirv_llvm(workgroup.data(), workgroup.size(),
                                       narrow);
        CHECK(wide.result.ok,
              ("varptr_workgroup: " + wide.result.error).c_str());
        CHECK(rtl.result.ok,
              ("varptr_workgroup narrow: " + rtl.result.error).c_str());
        if (wide.result.ok) {
            CHECK(wide.result.uses_variable_pointers_storage_buffer &&
                      wide.result.uses_variable_pointers,
                  "Workgroup pointer shader requires the variablePointers "
                  "feature");
            CHECK(wide.result.listing.find("LDS") != std::string::npos &&
                      wide.result.listing.find("STS") != std::string::npos &&
                      wide.result.listing.find("ATOM") != std::string::npos &&
                      wide.result.listing.find("BAR.SYNC") != std::string::npos,
                  "Workgroup pointer values lower to LDS/STS/ATOM/BAR");
            CHECK(wide.spirv_ir.find("@aurora.shared_offset") !=
                          std::string::npos &&
                      wide.spirv_ir.find("@aurora.shared_ptr") !=
                          std::string::npos,
                  "Workgroup pointer values carry shared-memory offsets");
        }
    }
    // Spec-completeness pointers: pointer-valued helper returns, pointer
    // variable initializers from module globals, null select, pointer
    // comparison/difference, descriptor-array pointer values and
    // Function/Private aggregate variables containing pointer leaves.
    struct Positive {
        const char* file;
        bool storage_vp;
        bool full_vp;
        bool workgroup_mem;
        bool loads;
    };
    const Positive vp_pos[] = {
        {"varptr_spec_returns.spv", true, false, false, true},
        {"varptr_spec_returns_array.spv", true, false, false, true},
        {"varptr_spec_private_param.spv", false, false, false, false},
        {"varptr_spec_workgroup_returns.spv", true, true, true, false},
        {"varptr_spec_desc_array.spv", true, true, false, true},
        {"varptr_spec_compare.spv", true, true, false, false},
        {"varptr_spec_agg_ptr.spv", true, false, false, true},
        {"varptr_spec_struct_copy.spv", true, true, true, true},
        {"varptr_spec_desc_array_select.spv", true, true, false, true},
        {"varptr_spec_wg_null.spv", true, true, false, false},
        {"varptr_spec_loop_compare.spv", true, true, false, true},
    };
    for (const Positive& pos : vp_pos) {
        const std::vector<uint8_t> blob = read_file(shader(pos.file));
        CHECK(!blob.empty(), (std::string(pos.file) + " present").c_str());
        if (blob.empty()) continue;
        aurora::LlvmCompileResult wide =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), robust);
        aurora::CompileOptions narrow = robust;
        narrow.narrow_addresses = true;
        aurora::LlvmCompileResult rtl =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), narrow);
        CHECK(wide.result.ok,
              (std::string(pos.file) + ": " + wide.result.error).c_str());
        CHECK(rtl.result.ok,
              (std::string(pos.file) + " narrow: " + rtl.result.error)
                  .c_str());
        if (!wide.result.ok) continue;
        CHECK(wide.result.uses_variable_pointers_storage_buffer ==
                  pos.storage_vp,
              (std::string(pos.file) +
               " records StorageBuffer variable pointers requirement")
                  .c_str());
        CHECK(wide.result.uses_variable_pointers == pos.full_vp,
              (std::string(pos.file) + " full variablePointers requirement")
                  .c_str());
        if (pos.workgroup_mem)
            CHECK(wide.result.listing.find("LDS") != std::string::npos &&
                      wide.result.listing.find("STS") != std::string::npos &&
                      wide.result.listing.find("BAR.SYNC") !=
                          std::string::npos,
                  "workgroup pointer returns/compare lower to LDS/STS/BAR");
        if (pos.loads)
            CHECK(wide.result.listing.find("LDG.U32") != std::string::npos,
                  (std::string(pos.file) + " lowers to LDG")
                      .c_str());
        CHECK(wide.result.listing.find("STG.U32") != std::string::npos,
              (std::string(pos.file) + " lowers to STG").c_str());
        CHECK(wide.spirv_ir.find("inttoptr") == std::string::npos,
              "logical pointer spec kernels do not use BDA inttoptr");
    }
    // Vulkan 1.1 variablePointers applies to graphics stages too: a vertex
    // shader with a StorageBuffer pointer-valued variable compiles and records
    // the StorageBuffer feature requirement (not the compute-only rejection
    // that predated graphics-stage support).
    {
        const std::vector<uint8_t> gfx =
            read_file(shader("varptr_bad_graphics.spv"));
        CHECK(!gfx.empty(), "varptr_bad_graphics.spv present");
        if (!gfx.empty()) {
            aurora::LlvmCompileResult r =
                aurora::compile_spirv_llvm(gfx.data(), gfx.size(), robust);
            CHECK(r.result.ok,
                  ("graphics-stage variable pointers: " + r.result.error)
                      .c_str());
            if (r.result.ok) {
                CHECK(r.result.uses_variable_pointers_storage_buffer &&
                          !r.result.uses_variable_pointers,
                      "graphics variable pointers record StorageBuffer "
                      "feature requirement");
                CHECK(r.result.graphics.stage ==
                          aurora::GraphicsInfo::Vertex,
                      "graphics variable pointer shader keeps vertex stage");
            }
        }
    }
    const std::vector<uint8_t> bda_ops =
        read_file(shader("bda_ptr_ops.spv"));
    if (!bda_ops.empty()) {
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(bda_ops.data(), bda_ops.size(), {});
        CHECK(r.result.ok, ("bda_ptr_ops: " + r.result.error).c_str());
        if (r.result.ok) {
            CHECK(r.result.uses_bda &&
                      !r.result.uses_variable_pointers &&
                      !r.result.uses_variable_pointers_storage_buffer,
                  "PhysicalStorageBuffer pointer ops do not require variable "
                  "pointer feature bits");
        }
    }
    struct Neg {
        const char* file;
        const char* needle;
    };
    const Neg negs[] = {
        {"varptr_bad_missing_cap.spv", "VariablePointersStorageBuffer"},
        {"varptr_bad_workgroup_cap.spv",
         "Workgroup pointer value but OpCapability VariablePointers"},
        {"varptr_bad_storage_class.spv", "unsupported pointer storage class"},
        {"varptr_bad_return.spv",
         "Function-storage pointer value is not supported"},
        {"varptr_bad_ptr_convert.spv",
         "logical pointer value is not supported"},
        {"varptr_bad_matrix.spv", "containing an OpTypeMatrix"},
        {"varptr_bad_block_array.spv", "array of Block/BufferBlock"},
        {"varptr_bad_mixed_storage_cap.spv",
         "different buffers requires OpCapability VariablePointers"},
        {"varptr_bad_arraylength_varptr.spv",
         "OpArrayLength must not take a variable pointer"},
        {"varptr_bad_workgroup_compare_cap.spv",
         "requires OpCapability VariablePointers"},
        {"varptr_bad_ptr_var_storage.spv",
         "must use Function or Private storage class"},
        {"varptr_bad_matrix_ptrchain.spv", "pointer to a matrix"},
        {"varptr_bad_struct_copy.spv",
         "OpCopyMemory source and target pointee types do not match"},
    };
    for (const Neg& n : negs) {
        const std::vector<uint8_t> blob = read_file(shader(n.file));
        CHECK(!blob.empty(), (std::string(n.file) + " present").c_str());
        if (blob.empty()) continue;
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!r.result.ok,
              (std::string(n.file) + " rejected").c_str());
        CHECK(r.result.error.find(n.needle) != std::string::npos,
              (std::string(n.file) + " diagnostic: " + r.result.error).c_str());
    }
    std::printf("  variable pointers/LLVM: storage+workgroup pointer values, "
                "phi/select/copy/params and guarded LDG/STG/LDS/STS/ATOM ok\n");
}

// ---------------------------------------------------------------------------
// SPIR-V op breadth: vector bitcasts/conversions, composite insert/extract/
// select/undef, narrow extended arithmetic, GLSL.std.450 half rounds and
// NMin/NMax/NClamp.  Raw modules avoid requiring new glslang shader files.
// ---------------------------------------------------------------------------
std::vector<uint8_t> conversion_bitcast_spirv() {
    std::vector<uint32_t> w;
    auto emit = [&](uint16_t op, const std::vector<uint32_t>& args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 256u, 0u};
    emit(17, {1});   // Shader
    emit(17, {9});   // Float16
    emit(17, {39});  // Int8
    emit(14, {0, 1});
    emit(15, {5, 33, 0x6e69616du});  // main id 33
    emit(16, {33, 17, 32, 1, 1});
    emit(71, {14, 6, 4});            // runtime array stride 4
    emit(72, {15, 0, 35, 0});        // block member 0 offset 0
    emit(71, {32, 34, 0});           // DescriptorSet 0
    emit(71, {32, 33, 0});           // Binding 0
    emit(19, {1});                   // void
    emit(33, {2, 1});                // fn void
    emit(21, {3, 32, 0});            // uint
    emit(21, {4, 32, 1});            // int
    emit(21, {5, 8, 0});             // ubyte
    emit(21, {6, 8, 1});             // sbyte
    emit(23, {7, 5, 4});             // v4ubyte
    emit(23, {8, 6, 4});             // v4sbyte
    emit(22, {9, 16});               // half
    emit(23, {10, 9, 2});            // v2half
    emit(22, {11, 32});              // float
    emit(23, {12, 11, 2});           // v2float
    emit(23, {13, 4, 2});            // v2int
    emit(29, {14, 3});               // runtime array uint
    emit(30, {15, 14});              // block
    emit(32, {16, 12, 15});          // ptr StorageBuffer block
    emit(32, {17, 12, 3});           // ptr StorageBuffer uint
    for (uint32_t k = 0; k <= 13; ++k) emit(43, {3, 18 + k, k});
    emit(59, {16, 32, 12});          // OpVariable %buf StorageBuffer
    uint32_t nid = 40;
    auto res = [&](uint16_t op, uint32_t type,
                   const std::vector<uint32_t>& rest) -> uint32_t {
        const uint32_t id = nid++;
        std::vector<uint32_t> a;
        a.push_back(type);
        a.push_back(id);
        a.insert(a.end(), rest.begin(), rest.end());
        emit(op, a);
        return id;
    };
    emit(54, {1, 33, 0, 2});
    emit(248, {34});
    const uint32_t p0 = res(65, 17, {32, 18, 18});
    const uint32_t word = res(61, 3, {p0});
    const uint32_t vu = res(124, 7, {word});
    const uint32_t vs = res(124, 8, {word});
    std::vector<uint32_t> sconv, uconv;
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t eu = res(81, 5, {vu, c});
        const uint32_t es = res(81, 6, {vs, c});
        const uint32_t si = res(114, 4, {eu});  // OpSConvert -> int
        const uint32_t ui = res(114, 4, {es});  // OpSConvert to sign-extend
        const uint32_t uzero = res(113, 4, {es});  // OpUConvert zero-extends
        (void)ui;
        sconv.push_back(si);
        uconv.push_back(uzero);
    }
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t ps = res(65, 17, {32, 18, 19 + c});
        emit(62, {ps, sconv[c]});
        const uint32_t pu = res(65, 17, {32, 18, 23 + c});
        emit(62, {pu, uconv[c]});
    }
    // OpConvertSToF vector i32 -> v2half then OpBitcast pack to uint.
    const uint32_t p9 = res(65, 17, {32, 18, 27});
    const uint32_t p10 = res(65, 17, {32, 18, 28});
    const uint32_t w9 = res(61, 3, {p9});
    const uint32_t w10 = res(61, 3, {p10});
    const uint32_t i9 = res(124, 4, {w9});
    const uint32_t i10 = res(124, 4, {w10});
    const uint32_t v2i = res(80, 13, {i9, i10});
    const uint32_t v2h = res(111, 10, {v2i});
    const uint32_t packed = res(124, 3, {v2h});
    const uint32_t p11 = res(65, 17, {32, 18, 29});
    emit(62, {p11, packed});
    // Unpack v2half -> v2float -> two float bit patterns at [12],[13].
    const uint32_t v2h2 = res(124, 10, {packed});
    const uint32_t v2f = res(115, 12, {v2h2});
    const uint32_t f0 = res(81, 11, {v2f, 0});
    const uint32_t f1 = res(81, 11, {v2f, 1});
    const uint32_t uf0 = res(124, 3, {f0});
    const uint32_t uf1 = res(124, 3, {f1});
    const uint32_t p12 = res(65, 17, {32, 18, 30});
    emit(62, {p12, uf0});
    const uint32_t p13 = res(65, 17, {32, 18, 31});
    emit(62, {p13, uf1});
    emit(253, {});
    emit(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> composite_ops_spirv() {
    std::vector<uint32_t> w;
    auto emit = [&](uint16_t op, const std::vector<uint32_t>& args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 128u, 0u};
    emit(17, {1});
    emit(14, {0, 1});
    emit(15, {5, 19, 0x6e69616du});
    emit(16, {19, 17, 32, 1, 1});
    emit(71, {7, 6, 4});
    emit(72, {8, 0, 35, 0});
    emit(71, {18, 34, 0});
    emit(71, {18, 33, 0});
    emit(19, {1});
    emit(33, {2, 1});
    emit(21, {3, 32, 1});   // int
    emit(23, {4, 3, 2});    // v2int
    emit(20, {5});          // bool
    emit(30, {6, 3, 3});    // struct S {int,int}
    emit(29, {7, 3});       // runtime array int
    emit(30, {8, 7});       // block
    emit(32, {9, 12, 8});
    emit(32, {10, 12, 3});
    emit(43, {3, 11, 0});   // int 0
    emit(43, {3, 12, 1});   // int 1
    emit(43, {3, 13, 2});   // int 2
    emit(43, {3, 14, 3});   // int 3
    emit(44, {6, 15, 12, 12});  // one={1,1}
    emit(44, {6, 16, 13, 13});  // two={2,2}
    emit(1, {4, 17});           // module-scope OpUndef v2int
    emit(59, {9, 18, 12});      // buffer
    emit(54, {1, 19, 0, 2});
    emit(248, {20});
    uint32_t nid = 21;
    auto res = [&](uint16_t op, uint32_t type,
                   const std::vector<uint32_t>& rest) -> uint32_t {
        const uint32_t id = nid++;
        std::vector<uint32_t> a;
        a.push_back(type);
        a.push_back(id);
        a.insert(a.end(), rest.begin(), rest.end());
        emit(op, a);
        return id;
    };
    const uint32_t p0 = res(65, 10, {18, 11, 11});
    const uint32_t in0 = res(61, 3, {p0});
    const uint32_t ins = res(82, 6, {in0, 15, 1});
    const uint32_t e1 = res(81, 3, {ins, 1});
    const uint32_t p1 = res(65, 10, {18, 11, 12});
    emit(62, {p1, e1});
    const uint32_t isz = res(170, 5, {in0, 11});
    const uint32_t sel = res(169, 6, {isz, 15, 16});
    const uint32_t e0 = res(81, 3, {sel, 0});
    const uint32_t p2 = res(65, 10, {18, 11, 13});
    emit(62, {p2, e0});
    const uint32_t ue = res(81, 3, {17, 0});
    const uint32_t p3 = res(65, 10, {18, 11, 14});
    emit(62, {p3, ue});
    emit(253, {});
    emit(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> narrow_extended_arith_spirv() {
    std::vector<uint32_t> w;
    auto emit = [&](uint16_t op, const std::vector<uint32_t>& args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 128u, 0u};
    emit(17, {1});   // Shader
    emit(17, {39});  // Int8
    emit(17, {22});  // Int16
    emit(14, {0, 1});
    emit(15, {5, 21, 0x6e69616du});
    emit(16, {21, 17, 32, 1, 1});
    emit(71, {8, 6, 4});
    emit(72, {9, 0, 35, 0});
    emit(71, {20, 34, 0});
    emit(71, {20, 33, 0});
    emit(19, {1});
    emit(33, {2, 1});
    emit(21, {3, 32, 1});  // int
    emit(21, {4, 8, 1});   // int8
    emit(21, {5, 16, 0});  // uint16
    emit(30, {6, 4, 4});   // struct {i8,i8}
    emit(30, {7, 5, 5});   // struct {u16,u16}
    emit(29, {8, 3});      // runtime array int
    emit(30, {9, 8});      // block
    emit(32, {10, 12, 9});
    emit(32, {11, 12, 3});
    for (uint32_t k = 0; k < 8; ++k) emit(43, {3, 12 + k, k});
    emit(59, {10, 20, 12});
    emit(54, {1, 21, 0, 2});
    emit(248, {22});
    uint32_t nid = 23;
    auto res = [&](uint16_t op, uint32_t type,
                   const std::vector<uint32_t>& rest) -> uint32_t {
        const uint32_t id = nid++;
        std::vector<uint32_t> a;
        a.push_back(type);
        a.push_back(id);
        a.insert(a.end(), rest.begin(), rest.end());
        emit(op, a);
        return id;
    };
    auto load_at = [&](uint32_t index_const) {
        const uint32_t p = res(65, 11, {20, 12, index_const});
        return res(61, 3, {p});
    };
    auto store_at = [&](uint32_t index_const, uint32_t value) {
        const uint32_t p = res(65, 11, {20, 12, index_const});
        emit(62, {p, value});
    };
    const uint32_t a32 = load_at(12);
    const uint32_t b32 = load_at(13);
    const uint32_t a8 = res(114, 4, {a32});
    const uint32_t b8 = res(114, 4, {b32});
    const uint32_t ps = res(152, 6, {a8, b8});
    const uint32_t slo8 = res(81, 4, {ps, 0});
    const uint32_t shi8 = res(81, 4, {ps, 1});
    const uint32_t slo32 = res(114, 3, {slo8});
    const uint32_t shi32 = res(114, 3, {shi8});
    store_at(14, slo32);
    store_at(15, shi32);
    const uint32_t a16s = load_at(16);
    const uint32_t b16s = load_at(17);
    const uint32_t a16 = res(113, 5, {a16s});
    const uint32_t b16 = res(113, 5, {b16s});
    const uint32_t pu = res(151, 7, {a16, b16});
    const uint32_t ulo16 = res(81, 5, {pu, 0});
    const uint32_t uhi16 = res(81, 5, {pu, 1});
    const uint32_t ulo32 = res(113, 3, {ulo16});
    const uint32_t uhi32 = res(113, 3, {uhi16});
    store_at(18, ulo32);
    store_at(19, uhi32);
    emit(253, {});
    emit(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> glsl_n_clamp_spirv() {
    std::vector<uint32_t> w;
    auto emit = [&](uint16_t op, const std::vector<uint32_t>& args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 128u, 0u};
    emit(17, {1});
    emit(11, {1, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0u});
    emit(14, {0, 1});
    emit(15, {5, 17, 0x6e69616du});
    emit(16, {17, 17, 32, 1, 1});
    emit(71, {6, 6, 4});
    emit(72, {7, 0, 35, 0});
    emit(71, {16, 34, 0});
    emit(71, {16, 33, 0});
    emit(19, {2});
    emit(33, {3, 2});
    emit(22, {4, 32});      // float
    emit(21, {5, 32, 0});   // uint
    emit(29, {6, 4});       // runtime array float
    emit(30, {7, 6});       // block
    emit(32, {8, 12, 7});
    emit(32, {9, 12, 4});
    for (uint32_t k = 0; k < 6; ++k) emit(43, {5, 10 + k, k});
    emit(59, {8, 16, 12});
    emit(54, {2, 17, 0, 3});
    emit(248, {18});
    uint32_t nid = 19;
    auto res = [&](uint16_t op, uint32_t type,
                   const std::vector<uint32_t>& rest) -> uint32_t {
        const uint32_t id = nid++;
        std::vector<uint32_t> a;
        a.push_back(type);
        a.push_back(id);
        a.insert(a.end(), rest.begin(), rest.end());
        emit(op, a);
        return id;
    };
    auto load_at = [&](uint32_t idx) {
        const uint32_t p = res(65, 9, {16, 10, idx});
        return res(61, 4, {p});
    };
    auto store_at = [&](uint32_t idx, uint32_t val) {
        const uint32_t p = res(65, 9, {16, 10, idx});
        emit(62, {p, val});
    };
    const uint32_t x = load_at(10);
    const uint32_t lo = load_at(11);
    const uint32_t hi = load_at(12);
    const uint32_t nmin = res(12, 4, {1, 79, x, lo});
    const uint32_t nmax = res(12, 4, {1, 80, x, lo});
    const uint32_t nclamp = res(12, 4, {1, 81, x, lo, hi});
    store_at(13, nmin);
    store_at(14, nmax);
    store_at(15, nclamp);
    emit(253, {});
    emit(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> half_glsl_spirv() {
    std::vector<uint32_t> w;
    auto emit = [&](uint16_t op, const std::vector<uint32_t>& args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 128u, 0u};
    emit(17, {1});
    emit(17, {9});  // Float16
    emit(11, {1, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0u});
    emit(14, {0, 1});
    emit(15, {5, 14, 0x6e69616du});
    emit(16, {14, 17, 32, 1, 1});
    emit(71, {7, 6, 4});
    emit(72, {8, 0, 35, 0});
    emit(71, {13, 34, 0});
    emit(71, {13, 33, 0});
    emit(19, {2});
    emit(33, {3, 2});
    emit(21, {4, 32, 0});   // uint
    emit(22, {5, 16});      // half
    emit(23, {6, 5, 2});    // v2half
    emit(29, {7, 4});       // runtime array uint
    emit(30, {8, 7});       // block
    emit(32, {9, 12, 8});
    emit(32, {10, 12, 4});
    emit(43, {4, 11, 0});
    emit(43, {4, 12, 1});
    emit(59, {9, 13, 12});
    emit(54, {2, 14, 0, 3});
    emit(248, {15});
    uint32_t nid = 16;
    auto res = [&](uint16_t op, uint32_t type,
                   const std::vector<uint32_t>& rest) -> uint32_t {
        const uint32_t id = nid++;
        std::vector<uint32_t> a;
        a.push_back(type);
        a.push_back(id);
        a.insert(a.end(), rest.begin(), rest.end());
        emit(op, a);
        return id;
    };
    const uint32_t p0 = res(65, 10, {13, 11, 11});
    const uint32_t word = res(61, 4, {p0});
    const uint32_t vh = res(124, 6, {word});
    const uint32_t h0 = res(81, 5, {vh, 0});
    const uint32_t h1 = res(81, 5, {vh, 1});
    const uint32_t rnd = res(12, 5, {1, 1, h0});
    const uint32_t stp = res(12, 5, {1, 48, h0, h1});
    const uint32_t outv = res(80, 6, {rnd, stp});
    const uint32_t packed = res(124, 4, {outv});
    const uint32_t p1 = res(65, 10, {13, 11, 12});
    emit(62, {p1, packed});
    emit(253, {});
    emit(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> bad_bitcast_spirv() {
    std::vector<uint32_t> w;
    auto emit = [&](uint16_t op, const std::vector<uint32_t>& args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 32u, 0u};
    emit(17, {1});
    emit(14, {0, 1});
    emit(15, {5, 6, 0x6e69616du});
    emit(16, {6, 17, 1, 1, 1});
    emit(19, {1});
    emit(33, {2, 1});
    emit(21, {3, 32, 0});
    emit(23, {4, 3, 2});
    emit(1, {4, 5});  // OpUndef v2uint
    emit(54, {1, 6, 0, 2});
    emit(248, {7});
    emit(124, {3, 8, 5});  // OpBitcast %uint %v2uint (64 -> 32 bits)
    emit(253, {});
    emit(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> compiler_breadth_spirv() {
    std::vector<uint32_t> w;
    auto emit = [&](uint16_t op, const std::vector<uint32_t>& args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 128u, 0u};
    emit(17, {1});  // Shader
    emit(11, {1, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0u});
    emit(3, {2, 450});           // OpSource GLSL 450
    emit(2, {0x656e694cu});      // OpSourceContinued metadata
    emit(14, {0, 1});
    emit(15, {5, 40, 0x6e69616du});
    emit(16, {40, 17, 32, 1, 1});
    emit(71, {7, 6, 4});         // ArrayStride 4 on runtime array
    emit(72, {8, 0, 35, 0});     // Block member 0 offset 0
    emit(71, {41, 34, 0});       // DescriptorSet 0
    emit(71, {41, 33, 0});       // Binding 0
    emit(19, {2});               // void
    emit(33, {3, 2});            // fn void
    emit(22, {4, 32});           // float
    emit(21, {5, 32, 0});        // uint
    emit(21, {6, 32, 1});        // int
    emit(29, {7, 4});            // runtime array float
    emit(30, {8, 7});            // block
    emit(32, {9, 12, 8});        // ptr StorageBuffer block
    emit(32, {10, 12, 4});       // ptr StorageBuffer float
    emit(30, {11, 4, 4});        // ModfStruct {float, float}
    emit(30, {12, 4, 6});        // FrexpStruct {float, int}
    for (uint32_t k = 0; k < 16; ++k) emit(43, {5, 13 + k, k});
    emit(43, {6, 29, 4});
    const uint32_t fbits[4] = {0x3fc00000u, 0x40200000u, 0x40600000u,
                               0x40900000u};  // 1.5, 2.5, 3.5, 4.5
    for (uint32_t k = 0; k < 4; ++k) emit(43, {4, 30 + k, fbits[k]});
    emit(28, {34, 4, 17});       // array[4] float
    emit(32, {35, 7, 34});       // ptr Function array[4]
    emit(32, {36, 7, 4});        // ptr Function float
    emit(59, {9, 41, 12});       // buffer variable
    emit(54, {2, 40, 0, 3});     // OpFunction main
    emit(248, {60});             // OpLabel
    emit(59, {35, 42, 7});       // local src array
    emit(59, {35, 43, 7});       // local dst array
    uint32_t nid = 61;
    auto res = [&](uint16_t op, uint32_t type,
                   const std::vector<uint32_t>& rest) -> uint32_t {
        const uint32_t id = nid++;
        std::vector<uint32_t> a;
        a.push_back(type);
        a.push_back(id);
        a.insert(a.end(), rest.begin(), rest.end());
        emit(op, a);
        return id;
    };
    auto buf_ptr = [&](uint32_t idx_const) {
        return res(65, 10, {41, 13, idx_const});
    };
    auto load_at = [&](uint32_t idx_const) {
        const uint32_t p = buf_ptr(idx_const);
        return res(61, 4, {p});
    };
    auto store_at = [&](uint32_t idx_const, uint32_t val) {
        const uint32_t p = buf_ptr(idx_const);
        emit(62, {p, val});
    };
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t p = res(65, 36, {42, 13 + k});
        emit(62, {p, 30 + k});
    }
    // Aggregate OpCopyMemory with explicit Aligned memory-access operands.
    emit(63, {43, 42, 2, 4, 2, 4});
    const uint32_t x0 = load_at(13);
    const uint32_t x1 = load_at(14);
    const uint32_t x2 = load_at(15);
    const uint32_t x3 = load_at(16);
    const uint32_t x4 = load_at(17);
    const uint32_t q0 = res(116, 4, {x0});  // OpQuantizeToF16
    const uint32_t q1 = res(116, 4, {x1});
    store_at(21, q0);
    store_at(22, q1);
    const uint32_t modf = res(12, 11, {1, 36, x2});  // ModfStruct
    const uint32_t whole = res(81, 4, {modf, 0});
    const uint32_t frac = res(81, 4, {modf, 1});
    store_at(23, whole);
    store_at(24, frac);
    const uint32_t frexp = res(12, 12, {1, 52, x3});  // FrexpStruct
    const uint32_t sig = res(81, 4, {frexp, 0});
    const uint32_t expi = res(81, 6, {frexp, 1});
    const uint32_t expf = res(124, 4, {expi});
    store_at(25, sig);
    store_at(26, expf);
    const uint32_t ldexp = res(12, 4, {1, 53, x4, 29});
    store_at(27, ldexp);
    const uint32_t src2 = res(65, 36, {43, 15});
    const uint32_t copied = res(61, 4, {src2});
    store_at(28, copied);
    emit(253, {});
    emit(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

void test_spirv_ops_breadth() {
    // OpSourceContinued metadata, OpQuantizeToF16 tie/denormal flush,
    // GLSL.std.450 ModfStruct/FrexpStruct/Ldexp, and streaming aggregate
    // OpCopyMemory with Aligned memory-access operands.
    {
        const std::vector<uint8_t> blob = compiler_breadth_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok, ("compiler_breadth: " + lr.result.error).c_str());
        if (lr.result.ok) {
            std::vector<uint8_t> in(16 * 4, 0), out;
            put_u32(in, 0, 0x33800000u);   // 2^-24 -> half subnormal -> +0
            put_u32(in, 4, 0x3f801000u);   // 1 + 2^-12 tie -> 1.0
            put_f32(in, 8, 3.5f);
            put_f32(in, 12, 8.0f);
            put_f32(in, 16, 0.5f);
            CHECK(run_buffer_kernel(lr.result, in, &out, nullptr),
                  "compiler_breadth dispatch");
            auto word_at = [&](uint32_t i) {
                uint32_t v = 0xdeadbeefu;
                if (out.size() >= (i + 1) * 4)
                    std::memcpy(&v, out.data() + i * 4, 4);
                return v;
            };
            CHECK(word_at(8) == 0u, "OpQuantizeToF16 flushes subnormal to 0");
            CHECK(word_at(9) == 0x3f800000u,
                  "OpQuantizeToF16 rounds tie to even");
            CHECK(word_at(10) == 0x3f000000u && word_at(11) == 0x40400000u,
                  "GLSL ModfStruct fraction/whole");
            CHECK(word_at(12) == 0x3f000000u && word_at(13) == 4u,
                  "GLSL FrexpStruct significand/exponent");
            CHECK(word_at(14) == 0x41000000u, "GLSL Ldexp");
            CHECK(word_at(15) == 0x40600000u,
                  "aggregate OpCopyMemory copies last element");
        }
    }
    // Vector bitcast pack/unpack, narrow SConvert/UConvert signedness, and
    // f16 vector conversions.
    {
        const std::vector<uint8_t> blob = conversion_bitcast_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok, ("bitcast_conv: " + lr.result.error).c_str());
        if (lr.result.ok) {
            std::vector<uint8_t> in(14 * 4, 0), out;
            put_u32(in, 0, 0x807f01ffu);
            put_u32(in, 9 * 4, 1u);
            put_u32(in, 10 * 4, 0xfffffffeu);
            CHECK(run_buffer_kernel(lr.result, in, &out, nullptr),
                  "bitcast_conv dispatch");
            const int32_t want_s[4] = {-1, 1, 127, -128};
            const uint32_t want_u[4] = {255, 1, 127, 128};
            for (uint32_t c = 0; c < 4; ++c) {
                int32_t got = 0;
                uint32_t gotu = 0;
                if (out.size() >= 14 * 4) {
                    std::memcpy(&got, out.data() + (1 + c) * 4, 4);
                    std::memcpy(&gotu, out.data() + (5 + c) * 4, 4);
                }
                CHECK(got == want_s[c], "SConvert narrow sign extension");
                CHECK(gotu == want_u[c], "UConvert narrow zero extension");
            }
            uint32_t packed = 0, f0 = 0, f1 = 0;
            if (out.size() >= 14 * 4) {
                std::memcpy(&packed, out.data() + 11 * 4, 4);
                std::memcpy(&f0, out.data() + 12 * 4, 4);
                std::memcpy(&f1, out.data() + 13 * 4, 4);
            }
            CHECK(packed == 0xc0003c00u,
                  "OpConvertSToF v2int->v2half + OpBitcast pack");
            CHECK(f0 == 0x3f800000u && f1 == 0xc0000000u,
                  "OpBitcast unpack v2half + OpFConvert v2float");
        }
    }
    // CompositeInsert struct member, aggregate OpSelect, module-scope OpUndef.
    {
        const std::vector<uint8_t> blob = composite_ops_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok, ("composite_ops: " + lr.result.error).c_str());
        if (lr.result.ok) {
            for (int x : {7, 0}) {
                std::vector<uint8_t> in(4 * 4, 0), out;
                put_u32(in, 0, static_cast<uint32_t>(x));
                CHECK(run_buffer_kernel(lr.result, in, &out, nullptr),
                      "composite_ops dispatch");
                int32_t o1 = -1, o2 = -1, o3 = -1;
                if (out.size() >= 16) {
                    std::memcpy(&o1, out.data() + 4, 4);
                    std::memcpy(&o2, out.data() + 8, 4);
                    std::memcpy(&o3, out.data() + 12, 4);
                }
                CHECK(o1 == x, "OpCompositeInsert struct field");
                CHECK(o2 == (x == 0 ? 1 : 2), "aggregate OpSelect");
                CHECK(o3 == 0, "module-scope OpUndef vector component");
            }
        }
    }
    // 8-bit signed and 16-bit unsigned extended multiplies without requiring
    // 16-bit storage classes.
    {
        const std::vector<uint8_t> blob = narrow_extended_arith_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok, ("narrow_ext: " + lr.result.error).c_str());
        if (lr.result.ok) {
            std::vector<uint8_t> in(8 * 4, 0), out;
            put_u32(in, 0, static_cast<uint32_t>(-3));
            put_u32(in, 4, 100u);
            put_u32(in, 16, 500u);
            put_u32(in, 20, 200u);
            CHECK(run_buffer_kernel(lr.result, in, &out, nullptr),
                  "narrow_ext dispatch");
            int32_t lo8 = 0, hi8 = 0, lo16 = 0, hi16 = 0;
            if (out.size() >= 32) {
                std::memcpy(&lo8, out.data() + 2 * 4, 4);
                std::memcpy(&hi8, out.data() + 3 * 4, 4);
                std::memcpy(&lo16, out.data() + 6 * 4, 4);
                std::memcpy(&hi16, out.data() + 7 * 4, 4);
            }
            CHECK(lo8 == -44 && hi8 == -2,
                  "OpSMulExtended 8-bit low/high");
            CHECK(lo16 == 34464 && hi16 == 1,
                  "OpUMulExtended 16-bit low/high");
        }
    }
    // GLSL.std.450 NMin/NMax/NClamp including NaN behavior.
    {
        const std::vector<uint8_t> blob = glsl_n_clamp_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok, ("n_ops: " + lr.result.error).c_str());
        if (lr.result.ok) {
            auto run_case = [&](uint32_t xbits, uint32_t lobits,
                                uint32_t hibits, bool want_nan,
                                float want_clamp) {
                std::vector<uint8_t> in(6 * 4, 0), out;
                put_u32(in, 0, xbits);
                put_u32(in, 4, lobits);
                put_u32(in, 8, hibits);
                CHECK(run_buffer_kernel(lr.result, in, &out, nullptr),
                      "n_ops dispatch");
                float mn = 0, mx = 0, cl = 0;
                if (out.size() >= 24) {
                    std::memcpy(&mn, out.data() + 12, 4);
                    std::memcpy(&mx, out.data() + 16, 4);
                    std::memcpy(&cl, out.data() + 20, 4);
                }
                if (want_nan) {
                    CHECK(std::isnan(mn) && std::isnan(mx),
                          "NMin/NMax propagate NaN");
                } else {
                    CHECK(!std::isnan(mn) && !std::isnan(mx),
                          "NMin/NMax finite");
                }
                CHECK(cl == want_clamp, "NClamp value");
            };
            auto fbits = [](float f) {
                uint32_t b = 0;
                std::memcpy(&b, &f, 4);
                return b;
            };
            run_case(fbits(0.5f), fbits(0.0f), fbits(1.0f), false, 0.5f);
            run_case(fbits(2.0f), fbits(0.0f), fbits(1.0f), false, 1.0f);
            run_case(0x7fc00000u, fbits(0.0f), fbits(1.0f), true, 0.0f);
            run_case(fbits(0.5f), fbits(0.0f), 0x7fc00000u, false, 0.5f);
        }
    }
    // Half-precision GLSL.std.450 rounding and step through the f16 wrapper.
    {
        const std::vector<uint8_t> blob = half_glsl_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(lr.result.ok, ("half_glsl: " + lr.result.error).c_str());
        if (lr.result.ok) {
            std::vector<uint8_t> in(2 * 4, 0), out;
            put_u32(in, 0, 0x42403e00u);  // half 2.25 (high), 1.5 (low)
            CHECK(run_buffer_kernel(lr.result, in, &out, nullptr),
                  "half_glsl dispatch");
            uint32_t got = 0;
            if (out.size() >= 8)
                std::memcpy(&got, out.data() + 4, 4);
            CHECK(got == 0x3c004000u,
                  "half Round + Step packed result");
        }
    }
    // Invalid vector->scalar bitcast with mismatched total width rejects.
    {
        const std::vector<uint8_t> blob = bad_bitcast_spirv();
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!lr.result.ok &&
                  lr.result.error.find("OpBitcast") != std::string::npos,
              "width-mismatched OpBitcast rejected loudly");
    }
    std::printf("  spirv_ops/LLVM: bitcast/convert, composite/select/undef, "
                "narrow extended arith, GLSL half/NMin ok\n");
}


void test_image_gather() {
    // Positive compile matrix (2D/2D-array color, depth Dref, integer,
    // ConstOffset/Offset/ConstOffsets).
    {
        aurora::LlvmCompileResult lr = llvm_compile(shader("image_gather.spv"));
        CHECK(lr.result.ok, ("image_gather.spv: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.uses_image_gather_extended,
                  "image_gather records shaderImageGatherExtended gating");
            CHECK(lr.spirv_ir.find("@aurora.texture_fetch") !=
                      std::string::npos,
                  "image_gather lowers to TLD fetches");
            CHECK(lr.spirv_ir.find("@aurora.texture_address_u") !=
                      std::string::npos,
                  "gather queries descriptor address modes via LDC");
            CHECK(lr.result.listing.find("TLD") != std::string::npos,
                  "gather listing contains TLD");
            CHECK(lr.result.listing.find("TEX") == std::string::npos,
                  "gather does not emit filtered TEX");
        }
    }
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("image_gather_basic.spv"));
        CHECK(lr.result.ok, ("image_gather_basic.spv: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(!lr.result.uses_image_gather_extended,
                  "basic/ConstOffset gather does not require "
                  "ImageGatherExtended gating");
        }
    }
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("image_gather_array.spv"));
        CHECK(lr.result.ok, ("image_gather_array.spv: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("@aurora.texture_fetch_array") !=
                      std::string::npos,
                  "2D-array gather lowers to array TLD fetches");
        }
    }
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("image_gather_dref.spv"));
        CHECK(lr.result.ok, ("image_gather_dref.spv: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.uses_image_gather_extended,
                  "dref gather records ImageGatherExtended gating");
            CHECK(lr.spirv_ir.find("@aurora.texture_fetch") !=
                      std::string::npos,
                  "dref gather lowers to raw-depth TLD fetches");
            CHECK(lr.spirv_ir.find("@aurora.texture_format") !=
                      std::string::npos,
                  "dref gather queries the descriptor format via LDC");
            CHECK(lr.result.listing.find("TLD") != std::string::npos,
                  "dref gather listing contains TLD");
        }
    }
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("image_gather_int.spv"));
        CHECK(lr.result.ok, ("image_gather_int.spv: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("@aurora.texture_fetch_i32") !=
                      std::string::npos,
                  "integer gather uses texture_fetch_i32");
            CHECK(lr.result.listing.find("TLD") != std::string::npos,
                  "integer gather lowers to TLD");
        }
    }
    for (const char* name : {"image_gather_cube.spv",
                             "image_gather_cube_array.spv",
                             "image_gather_cube_dref.spv",
                             "image_gather_cube_array_dref.spv",
                             "image_gather_cube_int.spv"}) {
        aurora::LlvmCompileResult lr = llvm_compile(shader(name));
        CHECK(lr.result.ok, (std::string(name) + ": " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("@aurora.texture_fetch_cube") !=
                      std::string::npos,
                  "cube gather lowers to cube TLD fetches");
            CHECK(lr.result.listing.find("TLD") != std::string::npos,
                  "cube gather listing contains TLD");
            CHECK(lr.result.listing.find("TEX") == std::string::npos,
                  "cube gather does not emit filtered TEX");
            CHECK(!lr.result.uses_image_gather_extended,
                  "basic cube gather needs no ImageGatherExtended gating");
        }
    }

    // RefBackend execution: color gather component/order, offsets, wrap,
    // swizzle, border synthesis, 2D array.
    {
        aurora::Memory mem;
        std::string err;
        const uint64_t img = mem.allocate(256, 16, &err);
        const uint64_t out = mem.allocate(256, 16, &err);
        CHECK(img && out, "image gather allocations");
        std::vector<uint8_t> texels(128, 0);
        for (uint32_t y = 0; y < 4; ++y)
            for (uint32_t x = 0; x < 4; ++x) {
                const uint32_t idx = x + 4 * y;
                texels[idx * 4 + 0] = static_cast<uint8_t>(idx);
                texels[idx * 4 + 1] = static_cast<uint8_t>(16 + idx);
                texels[idx * 4 + 2] = static_cast<uint8_t>(32 + idx);
                texels[idx * 4 + 3] = static_cast<uint8_t>(48 + idx);
                const uint32_t off = 64 + idx * 4;
                texels[off + 0] = static_cast<uint8_t>(64 + idx);
                texels[off + 1] = static_cast<uint8_t>(80 + idx);
                texels[off + 2] = static_cast<uint8_t>(96 + idx);
                texels[off + 3] = static_cast<uint8_t>(112 + idx);
            }
        CHECK(mem.write(img, texels.data(), texels.size(), &err),
              "image gather upload");
        std::vector<uint8_t> zero(256, 0);
        CHECK(mem.write(out, zero.data(), zero.size(), &err),
              "image gather out clear");
        auto near = [](float a, float b) {
            return std::fabs(a - b) < 1e-6f;
        };
        auto f255 = [](int v) { return static_cast<float>(v) / 255.0f; };
        auto set_color_desc = [&](aurora::Kernel& k,
                                  const aurora::BindingSlot& b,
                                  uint32_t wrap_u, uint32_t wrap_v,
                                  uint32_t swz, uint32_t border_mode,
                                  uint32_t layer_count) {
            const uint32_t td =
                aurora::abi::texture_descriptor_offset(b.const_bank_offset);
            put_u64(k.constants, b.const_bank_offset, img);
            put_u64(k.constants, b.const_bank_offset + 8, 128);
            put_u64(k.constants, td + aurora::abi::TEXTURE_TEXEL_BASE, img);
            put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH, 4);
            put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT, 4);
            put_u32(k.constants, td + aurora::abi::TEXTURE_ROW_PITCH, 16);
            put_u32(k.constants, td + aurora::abi::TEXTURE_FILTER, 1);
            const uint32_t addr_u =
                wrap_u | (swz << aurora::abi::TEXTURE_SWIZZLE_SHIFT);
            put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_U, addr_u);
            put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_V, wrap_v);
            put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT,
                    aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM);
            const uint32_t mip_word = 1u | (layer_count << 16);
            put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_COUNT,
                    mip_word);
            put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_STRIDE, 0);
            const uint32_t flags =
                (layer_count > 0 ? aurora::abi::TEXTURE_FLAG_ARRAYED : 0) |
                (border_mode << aurora::abi::TEXTURE_BORDER_SHIFT);
            put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS, flags);
        };
        auto make_kernel = [&](const aurora::CompileResult& cr) {
            aurora::Kernel k;
            k.code = cr.code;
            k.entry_pc = cr.entry_pc[0];
            k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            k.smem_bytes = cr.smem_bytes;
            k.num_gprs = cr.num_gprs;
            k.launch.grid[0] = 1;
            k.launch.grid[1] = 1;
            k.launch.grid[2] = 1;
            k.launch.block[0] = 1;
            k.launch.block[1] = 1;
            k.launch.block[2] = 1;
            return k;
        };
        auto dispatch_and_read = [&](aurora::Kernel& k, int nvec,
                                     float got[2][4]) -> bool {
            auto backend = aurora::make_ref_backend();
            const aurora::DispatchResult r = backend->dispatch(k, mem);
            if (!r.ok) {
                std::fprintf(stderr, "image gather dispatch: %s\n",
                             r.fault.message.c_str());
                return false;
            }
            std::vector<uint8_t> buf(256, 0);
            if (!mem.read(out, buf.data(), buf.size(), &err)) return false;
            for (int i = 0; i < nvec; ++i)
                for (int c = 0; c < 4; ++c)
                    std::memcpy(&got[i][c], buf.data() + i * 16 + c * 4, 4);
            return true;
        };
        auto check_pair = [&](const char* name, const float got[2][4],
                              const float want[2][4]) {
            bool ok = true;
            for (int i = 0; i < 2; ++i)
                for (int c = 0; c < 4; ++c)
                    if (!near(got[i][c], want[i][c])) {
                        std::fprintf(stderr,
                                     "FAIL gather %s v%d[%d]: %f != %f\n",
                                     name, i, c, got[i][c], want[i][c]);
                        ok = false;
                    }
            CHECK(ok, (std::string("image gather ") + name + " exact").c_str());
        };

        // image_gather.spv: dynamic Offset component 2 + ConstOffsets
        // component 3, varying wrap/swizzle/border through the descriptor.
        aurora::LlvmCompileResult lr = llvm_compile(shader("image_gather.spv"));
        CHECK(lr.result.ok, "image_gather exec compile");
        if (lr.result.ok) {
            auto run_color = [&](uint32_t wrap_u, uint32_t wrap_v,
                                 uint32_t swz, uint32_t border_mode,
                                 float u, float v, int32_t ox, int32_t oy,
                                 float got[2][4]) -> bool {
                aurora::Kernel k = make_kernel(lr.result);
                for (const auto& b : lr.result.bindings) {
                    if (b.binding == 0)
                        set_color_desc(k, b, wrap_u, wrap_v, swz,
                                       border_mode, 0);
                    else if (b.binding == 1) {
                        put_u64(k.constants, b.const_bank_offset, out);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    }
                }
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 0, u);
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 4, v);
                put_u32(k.constants, aurora::abi::PUSH_CONSTANT + 8,
                        static_cast<uint32_t>(ox));
                put_u32(k.constants, aurora::abi::PUSH_CONSTANT + 12,
                        static_cast<uint32_t>(oy));
                return dispatch_and_read(k, 2, got);
            };
            float got[2][4]{}, want[2][4]{};
            CHECK(run_color(0, 0, 0, 0, 0.5f, 0.5f, 1, -1, got),
                  "image gather clamp dispatch");
            {
                const float v[2][4] = {
                    {f255(38), f255(39), f255(35), f255(34)},
                    {f255(54), f255(57), f255(53), f255(58)}};
                std::memcpy(want, v, sizeof v);
                check_pair("clamp", got, want);
            }
            const uint32_t swz =
                aurora::abi::texture_swizzle_pack(4, 5, 3, 6);
            CHECK(run_color(0, 0, swz, 0, 0.5f, 0.5f, 1, -1, got),
                  "image gather swizzle dispatch");
            {
                const float v[2][4] = {
                    {f255(6), f255(7), f255(3), f255(2)},
                    {f255(54), f255(57), f255(53), f255(58)}};
                std::memcpy(want, v, sizeof v);
                check_pair("swizzle", got, want);
            }
            CHECK(run_color(3, 3, 0, 2, 0.0f, 0.0f, 0, 0, got),
                  "image gather border dispatch");
            {
                const float v[2][4] = {
                    {1.0f, f255(32), 1.0f, 1.0f},
                    {1.0f, 1.0f, 1.0f, f255(48)}};
                std::memcpy(want, v, sizeof v);
                check_pair("border", got, want);
            }
            CHECK(run_color(1, 1, 0, 0, 0.0f, 0.0f, 1, -1, got),
                  "image gather repeat dispatch");
            {
                const float v[2][4] = {
                    {f255(44), f255(45), f255(41), f255(40)},
                    {f255(60), f255(51), f255(63), f255(48)}};
                std::memcpy(want, v, sizeof v);
                check_pair("repeat", got, want);
            }
            CHECK(run_color(2, 2, 0, 0, -0.25f, -0.25f, 1, -1, got),
                  "image gather mirror dispatch");
            {
                const float v[2][4] = {
                    {f255(36), f255(36), f255(40), f255(40)},
                    {f255(52), f255(49), f255(53), f255(48)}};
                std::memcpy(want, v, sizeof v);
                check_pair("mirror", got, want);
            }
            CHECK(run_color(4, 4, 0, 0, -0.25f, -0.25f, 1, -1, got),
                  "image gather mirror-clamp dispatch");
            {
                const float v[2][4] = {
                    {f255(36), f255(36), f255(40), f255(40)},
                    {f255(52), f255(49), f255(53), f255(48)}};
                std::memcpy(want, v, sizeof v);
                check_pair("mirror-clamp", got, want);
            }
        }

        // image_gather_basic.spv: basic gather (component 0) and ConstOffset
        // (component 1), fixed uv=(0.5,0.5).
        aurora::LlvmCompileResult lb =
            llvm_compile(shader("image_gather_basic.spv"));
        CHECK(lb.result.ok, "image_gather_basic exec compile");
        if (lb.result.ok) {
            auto run_basic = [&](uint32_t swz, float got[2][4]) -> bool {
                aurora::Kernel k = make_kernel(lb.result);
                for (const auto& b : lb.result.bindings) {
                    if (b.binding == 0)
                        set_color_desc(k, b, 0, 0, swz, 0, 0);
                    else if (b.binding == 1) {
                        put_u64(k.constants, b.const_bank_offset, out);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    }
                }
                return dispatch_and_read(k, 2, got);
            };
            float got[2][4]{}, want[2][4]{};
            CHECK(run_basic(0, got), "basic gather dispatch");
            {
                const float v[2][4] = {
                    {f255(9), f255(10), f255(6), f255(5)},
                    {f255(26), f255(27), f255(23), f255(22)}};
                std::memcpy(want, v, sizeof v);
                check_pair("basic", got, want);
            }
            const uint32_t swz =
                aurora::abi::texture_swizzle_pack(4, 5, 3, 6);
            CHECK(run_basic(swz, got), "basic swizzle dispatch");
            {
                const float v[2][4] = {
                    {f255(25), f255(26), f255(22), f255(21)},
                    {f255(42), f255(43), f255(39), f255(38)}};
                std::memcpy(want, v, sizeof v);
                check_pair("basic-swizzle", got, want);
            }
        }

        // image_gather_array.spv: 2D-array gather component 1 in layer 1,
        // with the layer coordinate clamped to [0, layers-1].
        aurora::LlvmCompileResult la =
            llvm_compile(shader("image_gather_array.spv"));
        CHECK(la.result.ok, "image_gather_array exec compile");
        if (la.result.ok) {
            for (float layer : {1.0f, 5.0f}) {
                aurora::Kernel k = make_kernel(la.result);
                for (const auto& b : la.result.bindings) {
                    if (b.binding == 0)
                        set_color_desc(k, b, 0, 0, 0, 0, 2);
                    else if (b.binding == 1) {
                        put_u64(k.constants, b.const_bank_offset, out);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    }
                }
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 0, 0.5f);
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 4, 0.5f);
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 8, layer);
                float got[2][4]{};
                CHECK(dispatch_and_read(k, 1, got),
                      "image gather array dispatch");
                const float w[4] = {f255(89), f255(90), f255(86), f255(85)};
                bool ok = true;
                for (int c = 0; c < 4; ++c)
                    if (!near(got[0][c], w[c])) ok = false;
                CHECK(ok, "image gather array layer clamp exact");
            }
        }
    }

    // RefBackend execution: DrefGather on D32 shadow descriptor.
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("image_gather_dref.spv"));
        CHECK(lr.result.ok, "image_gather_dref exec compile");
        if (lr.result.ok) {
            aurora::Memory mem;
            std::string err;
            const uint64_t depth = mem.allocate(256, 16, &err);
            const uint64_t out = mem.allocate(256, 16, &err);
            CHECK(depth && out, "dref gather allocations");
            std::vector<uint8_t> dimg(64, 0);
            for (uint32_t y = 0; y < 4; ++y)
                for (uint32_t x = 0; x < 4; ++x) {
                    const float d = 0.05f + 0.10f * x + 0.20f * y;
                    std::memcpy(dimg.data() + (y * 4 + x) * 4, &d, 4);
                }
            CHECK(mem.write(depth, dimg.data(), dimg.size(), &err),
                  "dref gather upload");
            std::vector<uint8_t> zero(256, 0);
            CHECK(mem.write(out, zero.data(), zero.size(), &err),
                  "dref gather out clear");
            auto run_dref = [&](uint32_t wrap, uint32_t border_mode,
                                uint32_t cmp_op, float u, float v,
                                float ref, int32_t ox, int32_t oy,
                                float got[2][4]) -> bool {
                aurora::Kernel k;
                k.code = lr.result.code;
                k.entry_pc = lr.result.entry_pc[0];
                k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                k.smem_bytes = lr.result.smem_bytes;
                k.num_gprs = lr.result.num_gprs;
                k.launch.grid[0] = 1;
                k.launch.grid[1] = 1;
                k.launch.grid[2] = 1;
                k.launch.block[0] = 1;
                k.launch.block[1] = 1;
                k.launch.block[2] = 1;
                for (const auto& b : lr.result.bindings) {
                    if (b.binding == 0) {
                        const uint32_t td =
                            aurora::abi::texture_descriptor_offset(
                                b.const_bank_offset);
                        put_u64(k.constants, b.const_bank_offset, depth);
                        put_u64(k.constants, b.const_bank_offset + 8, 64);
                        put_u64(k.constants,
                                td + aurora::abi::TEXTURE_TEXEL_BASE, depth);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH,
                                4);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT,
                                4);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_ROW_PITCH, 16);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_FILTER,
                                1);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_ADDRESS_U, wrap);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_ADDRESS_V, wrap);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT,
                                aurora::abi::TEXTURE_FORMAT_D32_SFLOAT);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_MIP_COUNT, 1);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_MIP_STRIDE, 0);
                        const uint32_t flags =
                            aurora::abi::TEXTURE_FLAG_COMPARE |
                            (border_mode
                             << aurora::abi::TEXTURE_BORDER_SHIFT) |
                            (cmp_op
                             << aurora::abi::TEXTURE_COMPARE_OP_SHIFT);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS,
                                flags);
                    } else if (b.binding == 1) {
                        put_u64(k.constants, b.const_bank_offset, out);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    }
                }
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 0, u);
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 4, v);
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 8, ref);
                put_u32(k.constants, aurora::abi::PUSH_CONSTANT + 16,
                        static_cast<uint32_t>(ox));
                put_u32(k.constants, aurora::abi::PUSH_CONSTANT + 20,
                        static_cast<uint32_t>(oy));
                auto backend = aurora::make_ref_backend();
                const aurora::DispatchResult r = backend->dispatch(k, mem);
                if (!r.ok) {
                    std::fprintf(stderr, "dref gather dispatch: %s\n",
                                 r.fault.message.c_str());
                    return false;
                }
                std::vector<uint8_t> buf(256, 0);
                if (!mem.read(out, buf.data(), buf.size(), &err))
                    return false;
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        std::memcpy(&got[i][c],
                                    buf.data() + i * 16 + c * 4, 4);
                return true;
            };
            float got[2][4]{}, want[2][4]{};
            // LEQUAL: v[0] dynamic offset, v[1] ConstOffsets.
            CHECK(run_dref(0, 0, 3, 0.5f, 0.5f, 0.5f, 1, -1, got),
                  "dref gather LEQUAL dispatch");
            {
                const float v[2][4] = {
                    {0.0f, 1.0f, 0.0f, 0.0f},
                    {0.0f, 1.0f, 0.0f, 1.0f}};
                std::memcpy(want, v, sizeof v);
                bool ok = true;
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        if (std::fabs(got[i][c] - want[i][c]) > 1e-6f)
                            ok = false;
                CHECK(ok, "dref gather LEQUAL exact compare results");
            }
            // LESS against CLAMP_TO_BORDER opaque white (depth 1.0).
            CHECK(run_dref(3, 2, 1, 0.0f, 0.0f, 0.5f, 0, 0, got),
                  "dref gather border dispatch");
            {
                const float v[2][4] = {
                    {1.0f, 0.0f, 1.0f, 1.0f},
                    {1.0f, 1.0f, 1.0f, 0.0f}};
                std::memcpy(want, v, sizeof v);
                bool ok = true;
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        if (std::fabs(got[i][c] - want[i][c]) > 1e-6f)
                            ok = false;
                CHECK(ok, "dref gather border exact compare results");
            }
            // Narrow shadow formats: R8_UNORM / R16_UNORM / D16_UNORM
            // DrefGather executes the raw-depth TLD path and compares the
            // quantised UNORM reference in the stored integer domain.
            const uint32_t raw8[16] = {0, 200, 100, 50, 25, 1, 127, 255,
                                       254, 2, 254, 128, 64, 32, 16, 8};
            const uint32_t raw16[16] = {0, 40000, 20000, 10000, 1000, 1,
                                        32767, 65535, 65534, 2, 65535,
                                        32768, 16384, 8192, 4096, 2048};
            auto raw_at = [&](uint32_t fmt, int x, int y) -> uint32_t {
                const int idx = (y & 3) * 4 + (x & 3);
                return fmt == 12 ? raw8[idx] : raw16[idx];
            };
            auto q16_clamped = [](float x) -> uint32_t {
                if (std::isnan(x) || x <= 0.0f) return 0;
                if (x >= 1.0f) return 65536u;
                return static_cast<uint32_t>(
                    std::floor(static_cast<double>(x) * 65536.0));
            };
            auto cmp_int_op = [](uint32_t op, uint32_t a, uint32_t b) {
                switch (op) {
                    case 1: return a < b;
                    case 2: return a == b;
                    case 3: return a <= b;
                    case 4: return a > b;
                    case 5: return a != b;
                    case 6: return a >= b;
                    case 7: return true;
                    default: return false;
                }
            };
            auto run_narrow = [&](uint32_t fmt, uint32_t bpp,
                                  uint32_t maxv, uint32_t wrap,
                                  uint32_t border_mode, uint32_t cmp_op,
                                  uint32_t swz, float u, float v,
                                  float ref, int32_t ox, int32_t oy,
                                  float got[2][4]) -> bool {
                const size_t nbytes = 16 * bpp;
                std::vector<uint8_t> data(nbytes, 0);
                for (uint32_t y = 0; y < 4; ++y)
                    for (uint32_t x = 0; x < 4; ++x) {
                        const uint32_t raw =
                            raw_at(fmt, static_cast<int>(x),
                                   static_cast<int>(y));
                        if (bpp == 1) {
                            data[y * 4 + x] =
                                static_cast<uint8_t>(raw & 0xffu);
                        } else {
                            const uint32_t p = y * 8 + x * 2;
                            data[p] = static_cast<uint8_t>(raw & 0xffu);
                            data[p + 1] =
                                static_cast<uint8_t>((raw >> 8) & 0xffu);
                        }
                    }
                if (!mem.write(depth, data.data(), data.size(), &err))
                    return false;
                aurora::Kernel k;
                k.code = lr.result.code;
                k.entry_pc = lr.result.entry_pc[0];
                k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                k.smem_bytes = lr.result.smem_bytes;
                k.num_gprs = lr.result.num_gprs;
                k.launch.grid[0] = 1;
                k.launch.grid[1] = 1;
                k.launch.grid[2] = 1;
                k.launch.block[0] = 1;
                k.launch.block[1] = 1;
                k.launch.block[2] = 1;
                for (const auto& b : lr.result.bindings) {
                    if (b.binding == 0) {
                        const uint32_t td =
                            aurora::abi::texture_descriptor_offset(
                                b.const_bank_offset);
                        put_u64(k.constants, b.const_bank_offset, depth);
                        put_u64(k.constants, b.const_bank_offset + 8,
                                nbytes);
                        put_u64(k.constants,
                                td + aurora::abi::TEXTURE_TEXEL_BASE, depth);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH,
                                4);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT,
                                4);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_ROW_PITCH,
                                4u * bpp);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_FILTER,
                                1);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_ADDRESS_U,
                                wrap | (swz << aurora::abi::
                                             TEXTURE_SWIZZLE_SHIFT));
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_ADDRESS_V, wrap);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT,
                                fmt);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_MIP_COUNT, 1);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_MIP_STRIDE, 0);
                        const uint32_t flags =
                            aurora::abi::TEXTURE_FLAG_COMPARE |
                            (border_mode
                             << aurora::abi::TEXTURE_BORDER_SHIFT) |
                            (cmp_op
                             << aurora::abi::TEXTURE_COMPARE_OP_SHIFT);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS,
                                flags);
                    } else if (b.binding == 1) {
                        put_u64(k.constants, b.const_bank_offset, out);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    }
                }
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 0, u);
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 4, v);
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 8, ref);
                put_u32(k.constants, aurora::abi::PUSH_CONSTANT + 16,
                        static_cast<uint32_t>(ox));
                put_u32(k.constants, aurora::abi::PUSH_CONSTANT + 20,
                        static_cast<uint32_t>(oy));
                auto backend = aurora::make_ref_backend();
                const aurora::DispatchResult r = backend->dispatch(k, mem);
                if (!r.ok) {
                    std::fprintf(stderr, "narrow dref dispatch: %s\n",
                                 r.fault.message.c_str());
                    return false;
                }
                std::vector<uint8_t> buf(256, 0);
                if (!mem.read(out, buf.data(), buf.size(), &err))
                    return false;
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        std::memcpy(&got[i][c],
                                    buf.data() + i * 16 + c * 4, 4);
                return true;
            };
            auto expect_narrow = [&](uint32_t fmt, uint32_t maxv,
                                     uint32_t wrap, uint32_t border_mode,
                                     uint32_t cmp_op, uint32_t swz,
                                     float u, float v, float ref,
                                     int32_t ox, int32_t oy,
                                     float want[2][4]) {
                const uint32_t refi =
                    (q16_clamped(ref) * maxv + 32768u) >> 16;
                const int i0 =
                    static_cast<int>(std::floor(u * 4.0f - 0.5f));
                const int j0 =
                    static_cast<int>(std::floor(v * 4.0f - 0.5f));
                const int dx[4] = {0, 1, 1, 0};
                const int dy[4] = {1, 1, 0, 0};
                const int cox[4] = {1, 0, 0, 1};
                const int coy[4] = {0, 1, 0, 1};
                const uint32_t code0 = swz & 7u;
                for (int rec = 0; rec < 2; ++rec) {
                    for (int t = 0; t < 4; ++t) {
                        int x, y;
                        if (rec == 0) {
                            x = i0 + ox + dx[t];
                            y = j0 + oy + dy[t];
                        } else {
                            x = i0 + cox[t];
                            y = j0 + coy[t];
                        }
                        const bool border =
                            wrap == 3u &&
                            (x < 0 || x >= 4 || y < 0 || y >= 4);
                        uint32_t raw;
                        if (border) {
                            raw = border_mode == 2u ? maxv : 0u;
                        } else {
                            x = std::max(0, std::min(3, x));
                            y = std::max(0, std::min(3, y));
                            raw = raw_at(fmt, x, y);
                        }
                        bool pass = cmp_int_op(cmp_op, refi, raw);
                        float val = pass ? 1.0f : 0.0f;
                        if (code0 == 1u) val = 0.0f;
                        else if (code0 == 2u) val = 1.0f;
                        want[rec][t] = val;
                    }
                }
            };
            auto check_narrow = [&](const char* name, uint32_t fmt,
                                    uint32_t bpp, uint32_t maxv,
                                    uint32_t wrap, uint32_t border_mode,
                                    uint32_t cmp_op, uint32_t swz,
                                    float u, float v, float ref,
                                    int32_t ox, int32_t oy) {
                float ngot[2][4]{}, nwant[2][4]{};
                const bool ran = run_narrow(fmt, bpp, maxv, wrap, border_mode,
                                            cmp_op, swz, u, v, ref, ox, oy,
                                            ngot);
                expect_narrow(fmt, maxv, wrap, border_mode, cmp_op, swz, u,
                              v, ref, ox, oy, nwant);
                bool ok = ran;
                for (int i = 0; i < 2 && ok; ++i)
                    for (int c = 0; c < 4; ++c)
                        if (std::fabs(ngot[i][c] - nwant[i][c]) > 1e-6f)
                            ok = false;
                if (!ok) {
                    std::fprintf(stderr,
                                 "FAIL %s: got {%f,%f,%f,%f}/{%f,%f,%f,%f} "
                                 "want {%f,%f,%f,%f}/{%f,%f,%f,%f}\n",
                                 name, ngot[0][0], ngot[0][1], ngot[0][2],
                                 ngot[0][3], ngot[1][0], ngot[1][1],
                                 ngot[1][2], ngot[1][3], nwant[0][0],
                                 nwant[0][1], nwant[0][2], nwant[0][3],
                                 nwant[1][0], nwant[1][1], nwant[1][2],
                                 nwant[1][3]);
                }
                CHECK(ok, name);
            };
            struct NarrowFmt {
                uint32_t fmt, bpp, maxv;
                const char* name;
            } narrow[3] = {{12, 1, 255, "R8"},
                           {13, 2, 65535, "R16"},
                           {14, 2, 65535, "D16"}};
            for (const auto& nf : narrow) {
                for (uint32_t op = 0; op < 8; ++op) {
                    char label[128];
                    std::snprintf(label, sizeof label,
                                  "%s DrefGather compare op %u exact",
                                  nf.name, op);
                    check_narrow(label, nf.fmt, nf.bpp, nf.maxv, 0, 0, op, 0,
                                 0.5f, 0.5f, 0.5f, 0, 0);
                }
                char label[128];
                std::snprintf(label, sizeof label,
                              "%s DrefGather UNORM reference quantisation exact",
                              nf.name);
                check_narrow(label, nf.fmt, nf.bpp, nf.maxv, 0, 0, 2, 0,
                             0.5f, 0.5f, 0.003f, 0, 0);
                std::snprintf(label, sizeof label,
                              "%s DrefGather border white quantised compare",
                              nf.name);
                check_narrow(label, nf.fmt, nf.bpp, nf.maxv, 3, 2, 1, 0,
                             0.0f, 0.0f, 0.99999f, 0, 0);
                std::snprintf(label, sizeof label,
                              "%s DrefGather non-identity view swizzle exact",
                              nf.name);
                const uint32_t bgr_one =
                    aurora::abi::texture_swizzle_pack(4, 5, 3, 6);
                check_narrow(label, nf.fmt, nf.bpp, nf.maxv, 0, 0, 3,
                             bgr_one, 0.5f, 0.5f, 0.5f, 1, -1);
            }
            // Volume compare+TLD stays a loud RefBackend fault.
            {
                aurora::Kernel k;
                k.code = lr.result.code;
                k.entry_pc = lr.result.entry_pc[0];
                k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                k.smem_bytes = lr.result.smem_bytes;
                k.num_gprs = lr.result.num_gprs;
                k.launch.grid[0] = 1;
                k.launch.grid[1] = 1;
                k.launch.grid[2] = 1;
                k.launch.block[0] = 1;
                k.launch.block[1] = 1;
                k.launch.block[2] = 1;
                for (const auto& b : lr.result.bindings) {
                    if (b.binding == 0) {
                        const uint32_t td =
                            aurora::abi::texture_descriptor_offset(
                                b.const_bank_offset);
                        put_u64(k.constants, b.const_bank_offset, depth);
                        put_u64(k.constants, b.const_bank_offset + 8, 64);
                        put_u64(k.constants,
                                td + aurora::abi::TEXTURE_TEXEL_BASE, depth);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH,
                                4);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT,
                                4);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_ROW_PITCH, 8);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_FILTER,
                                1);
                        put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT,
                                aurora::abi::TEXTURE_FORMAT_D16_UNORM);
                        put_u32(k.constants,
                                td + aurora::abi::TEXTURE_MIP_COUNT,
                                1u | (4u << 16));
                        put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS,
                                aurora::abi::TEXTURE_FLAG_COMPARE |
                                    aurora::abi::TEXTURE_FLAG_VOLUME |
                                    (3u << aurora::abi::
                                               TEXTURE_COMPARE_OP_SHIFT));
                    } else if (b.binding == 1) {
                        put_u64(k.constants, b.const_bank_offset, out);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    }
                }
                auto backend = aurora::make_ref_backend();
                const aurora::DispatchResult r = backend->dispatch(k, mem);
                CHECK(!r.ok &&
                          r.fault.code ==
                              aurora::FaultCode::IllegalInstruction,
                      "RefBackend volume compare+TLD rejected loudly");
            }
        }
    }

    // RefBackend execution: integer gather (usampler/isampler, TLD i32).
    {
        aurora::LlvmCompileResult lr =
            llvm_compile(shader("image_gather_int.spv"));
        CHECK(lr.result.ok, "image_gather_int exec compile");
        if (lr.result.ok) {
            aurora::Memory mem;
            std::string err;
            const uint64_t img = mem.allocate(256, 16, &err);
            const uint64_t outu = mem.allocate(256, 16, &err);
            const uint64_t outi = mem.allocate(256, 16, &err);
            CHECK(img && outu && outi, "int gather allocations");
            std::vector<uint8_t> texels(64, 0);
            for (uint32_t y = 0; y < 4; ++y)
                for (uint32_t x = 0; x < 4; ++x) {
                    const uint32_t idx = x + 4 * y;
                    texels[idx * 4 + 0] = static_cast<uint8_t>(idx);
                    texels[idx * 4 + 1] = static_cast<uint8_t>(200 + idx);
                    texels[idx * 4 + 2] = static_cast<uint8_t>(100 + idx);
                    texels[idx * 4 + 3] = static_cast<uint8_t>(250 - idx);
                }
            CHECK(mem.write(img, texels.data(), texels.size(), &err),
                  "int gather upload");
            std::vector<uint8_t> zero(256, 0);
            CHECK(mem.write(outu, zero.data(), zero.size(), &err),
                  "int gather outu clear");
            CHECK(mem.write(outi, zero.data(), zero.size(), &err),
                  "int gather outi clear");
            aurora::Kernel k;
            k.code = lr.result.code;
            k.entry_pc = lr.result.entry_pc[0];
            k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            k.smem_bytes = lr.result.smem_bytes;
            k.num_gprs = lr.result.num_gprs;
            k.launch.grid[0] = 1;
            k.launch.grid[1] = 1;
            k.launch.grid[2] = 1;
            k.launch.block[0] = 1;
            k.launch.block[1] = 1;
            k.launch.block[2] = 1;
            for (const auto& b : lr.result.bindings) {
                if (b.binding == 0 || b.binding == 1) {
                    const uint32_t td =
                        aurora::abi::texture_descriptor_offset(
                            b.const_bank_offset);
                    put_u64(k.constants, b.const_bank_offset, img);
                    put_u64(k.constants, b.const_bank_offset + 8, 64);
                    put_u64(k.constants, td + aurora::abi::TEXTURE_TEXEL_BASE,
                            img);
                    put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH, 4);
                    put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT, 4);
                    put_u32(k.constants, td + aurora::abi::TEXTURE_ROW_PITCH,
                            16);
                    put_u32(k.constants, td + aurora::abi::TEXTURE_FILTER, 0);
                    put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_U,
                            0);
                    put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_V,
                            0);
                    put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT,
                            b.binding == 0
                                ? aurora::abi::TEXTURE_FORMAT_RGBA8_UINT
                                : aurora::abi::TEXTURE_FORMAT_RGBA8_SINT);
                    put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_COUNT,
                            1);
                    put_u32(k.constants,
                            td + aurora::abi::TEXTURE_MIP_STRIDE, 0);
                    put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS, 0);
                } else if (b.binding == 2) {
                    put_u64(k.constants, b.const_bank_offset, outu);
                    put_u64(k.constants, b.const_bank_offset + 8, 256);
                } else if (b.binding == 3) {
                    put_u64(k.constants, b.const_bank_offset, outi);
                    put_u64(k.constants, b.const_bank_offset + 8, 256);
                }
            }
            put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 0, 0.5f);
            put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 4, 0.5f);
            auto backend = aurora::make_ref_backend();
            const aurora::DispatchResult r = backend->dispatch(k, mem);
            CHECK(r.ok, ("int gather dispatch: " + r.fault.message).c_str());
            if (r.ok) {
                std::vector<uint8_t> bu(256, 0), bi(256, 0);
                CHECK(mem.read(outu, bu.data(), bu.size(), &err),
                      "int gather outu readback");
                CHECK(mem.read(outi, bi.data(), bi.size(), &err),
                      "int gather outi readback");
                const uint32_t wantu[4] = {209, 210, 206, 205};
                const int32_t wanti[4] = {-12, -13, -9, -8};
                bool ok = true;
                for (int c = 0; c < 4; ++c) {
                    uint32_t gu = 0;
                    int32_t gi = 0;
                    std::memcpy(&gu, bu.data() + c * 4, 4);
                    std::memcpy(&gi, bi.data() + c * 4, 4);
                    if (gu != wantu[c] || gi != wanti[c]) ok = false;
                }
                CHECK(ok, "int gather raw uvec4/ivec4 words exact");
            }
        }
    }

    // RefBackend execution: Cube / CubeArray gather (color, cube array,
    // D32 DrefGather, integer).  Verifies cube TLD intrinsic lowering, the
    // Vulkan face table and seamless tap selection.
    {
        auto px = [](uint32_t layer, uint32_t x, uint32_t y, uint32_t c) {
            return static_cast<uint8_t>(
                (13u + layer * 37u + x * 11u + y * 7u + c * 53u) & 0xffu);
        };
        auto fbits = [](float v) -> uint32_t {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return b;
        };
        auto fill_color = [&](aurora::Memory& mem, uint64_t base) {
            std::vector<uint8_t> img(768, 0);
            for (uint32_t layer = 0; layer < 12; ++layer)
                for (uint32_t y = 0; y < 4; ++y)
                    for (uint32_t x = 0; x < 4; ++x)
                        for (uint32_t c = 0; c < 4; ++c)
                            img[(layer * 16 + y * 4 + x) * 4 + c] =
                                px(layer, x, y, c);
            std::string err;
            CHECK(mem.write(base, img.data(), img.size(), &err),
                  "cube gather image upload");
        };
        auto put_desc = [&](aurora::Kernel& k,
                            const aurora::BindingSlot& b, uint64_t img,
                            uint32_t layers, uint32_t flags, uint32_t fmt) {
            const uint32_t td =
                aurora::abi::texture_descriptor_offset(b.const_bank_offset);
            put_u64(k.constants, b.const_bank_offset, img);
            put_u64(k.constants, b.const_bank_offset + 8, 768);
            put_u64(k.constants, td + aurora::abi::TEXTURE_TEXEL_BASE, img);
            put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH, 4);
            put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT, 4);
            put_u32(k.constants, td + aurora::abi::TEXTURE_ROW_PITCH, 16);
            put_u32(k.constants, td + aurora::abi::TEXTURE_FILTER, 0);
            put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_U, 0);
            put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_V, 0);
            put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT, fmt);
            put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_COUNT,
                    1u | (layers << 16));
            put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_STRIDE, 0);
            put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS, flags);
        };
        auto make_kernel = [&](const aurora::CompileResult& cr) {
            aurora::Kernel k;
            k.code = cr.code;
            k.entry_pc = cr.entry_pc[0];
            k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            k.smem_bytes = cr.smem_bytes;
            k.num_gprs = cr.num_gprs;
            k.launch.grid[0] = k.launch.grid[1] = k.launch.grid[2] = 1;
            k.launch.block[0] = k.launch.block[1] = k.launch.block[2] = 1;
            return k;
        };
        auto expected = [&](float dx, float dy, float dz, uint32_t comp,
                            uint32_t cube_base, uint8_t out[4]) {
            aurora::abi::TextureCubeCoord cc{};
            if (!aurora::abi::texture_cube_map(fbits(dx), fbits(dy),
                                               fbits(dz), &cc))
                return false;
            for (uint32_t t = 0; t < 4; ++t) {
                const auto ct = aurora::abi::texture_cube_gather_tap(
                    cc.face, cc.s_q16, cc.t_q16, 4, t);
                out[t] = px(cube_base + ct.face, ct.x, ct.y, comp);
            }
            return true;
        };
        const float dirs[8][3] = {
            {1.f, 0.f, 0.f}, {-1.f, 0.f, 0.f}, {0.f, 1.f, 0.f},
            {0.f, -1.f, 0.f}, {0.f, 0.f, 1.f}, {0.f, 0.f, -1.f},
            {0.9f, 0.f, 1.f}, {0.9f, 0.9f, 1.f}};

        // Cube color gather, component 2.
        {
            aurora::LlvmCompileResult lr =
                llvm_compile(shader("image_gather_cube.spv"));
            CHECK(lr.result.ok, ("cube gather exec compile: " +
                                 lr.result.error).c_str());
            if (lr.result.ok) {
                aurora::Memory mem;
                std::string err;
                const uint64_t img = mem.allocate(768, 16, &err);
                const uint64_t out = mem.allocate(256, 16, &err);
                fill_color(mem, img);
                std::vector<uint8_t> zero(256, 0);
                CHECK(mem.write(out, zero.data(), zero.size(), &err),
                      "cube gather out clear");
                aurora::Kernel k = make_kernel(lr.result);
                for (const auto& b : lr.result.bindings) {
                    if (b.binding == 0)
                        put_desc(k, b, img, 6,
                                 aurora::abi::TEXTURE_FLAG_CUBE,
                                 aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM);
                    else if (b.binding == 1) {
                        put_u64(k.constants, b.const_bank_offset, out);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    }
                }
                bool all = true;
                for (const auto& d : dirs) {
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 0,
                            d[0]);
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 4,
                            d[1]);
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 8,
                            d[2]);
                    aurora::DispatchResult r =
                        aurora::make_ref_backend()->dispatch(k, mem);
                    if (!r.ok) {
                        std::fprintf(stderr, "cube gather dispatch: %s\n",
                                     r.fault.message.c_str());
                        all = false;
                        break;
                    }
                    uint8_t got[16] = {0};
                    uint8_t wantv[4] = {0};
                    if (!mem.read(out, got, 16, &err) ||
                        !expected(d[0], d[1], d[2], 2, 0, wantv)) {
                        all = false;
                        break;
                    }
                    for (int t = 0; t < 4; ++t) {
                        float g = 0.0f;
                        std::memcpy(&g, got + t * 4, 4);
                        if (std::fabs(g -
                                      static_cast<float>(wantv[t]) / 255.0f) >
                            1e-6f)
                            all = false;
                    }
                }
                CHECK(all, "cube gather color components/taps exact");
                // Same cube gather over the generic sampled-format path
                // (VkFormat magic word: VK_FORMAT_R8G8B8A8_UNORM = 37).
                if (all) {
                    for (const auto& b : lr.result.bindings) {
                        if (b.binding == 0) {
                            const uint32_t td =
                                aurora::abi::texture_descriptor_offset(
                                    b.const_bank_offset);
                            put_u32(k.constants,
                                    td + aurora::abi::TEXTURE_FORMAT,
                                    aurora::abi::TEXTURE_FORMAT_VULKAN_MAGIC |
                                        37u);
                        }
                    }
                    const auto& d = dirs[6];
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 0,
                            d[0]);
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 4,
                            d[1]);
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 8,
                            d[2]);
                    aurora::DispatchResult gr =
                        aurora::make_ref_backend()->dispatch(k, mem);
                    bool gok = gr.ok;
                    uint8_t got[16] = {0}, wantv[4] = {0};
                    if (gok)
                        gok = mem.read(out, got, 16, &err) &&
                              expected(d[0], d[1], d[2], 2, 0, wantv);
                    for (int t = 0; gok && t < 4; ++t) {
                        float g = 0.0f;
                        std::memcpy(&g, got + t * 4, 4);
                        if (std::fabs(g -
                                      static_cast<float>(wantv[t]) / 255.0f) >
                            1e-6f)
                            gok = false;
                    }
                    CHECK(gok, "cube gather generic-format path exact");
                    // Additive generic descriptor ID 157 (RGBA8_SNORM) on the
                    // same cube gather path: decoded signed-normalized B
                    // components match the CPU decode for every gather tap.
                    if (gok) {
                        for (const auto& b : lr.result.bindings) {
                            if (b.binding == 0) {
                                const uint32_t td =
                                    aurora::abi::texture_descriptor_offset(
                                        b.const_bank_offset);
                                put_u32(k.constants,
                                        td + aurora::abi::TEXTURE_FORMAT,
                                        157u);
                            }
                        }
                        put_f32(k.constants,
                                aurora::abi::PUSH_CONSTANT + 0, d[0]);
                        put_f32(k.constants,
                                aurora::abi::PUSH_CONSTANT + 4, d[1]);
                        put_f32(k.constants,
                                aurora::abi::PUSH_CONSTANT + 8, d[2]);
                        aurora::DispatchResult nr =
                            aurora::make_ref_backend()->dispatch(k, mem);
                        bool nok = nr.ok;
                        uint8_t ngot[16] = {0};
                        if (nok)
                            nok = mem.read(out, ngot, 16, &err);
                        if (nok) {
                            uint32_t xb = 0, yb = 0, zb = 0;
                            std::memcpy(&xb, &d[0], 4);
                            std::memcpy(&yb, &d[1], 4);
                            std::memcpy(&zb, &d[2], 4);
                            aurora::abi::TextureCubeCoord cc{};
                            nok = aurora::abi::texture_cube_map(
                                xb, yb, zb, &cc);
                            for (uint32_t t = 0; t < 4 && nok; ++t) {
                                const auto ct =
                                    aurora::abi::texture_cube_gather_tap(
                                        cc.face, cc.s_q16, cc.t_q16, 4, t);
                                const uint8_t raw =
                                    px(ct.face, ct.x, ct.y, 2);
                                const int sv = raw >= 128 ? int(raw) - 256
                                                          : int(raw);
                                const float want = static_cast<float>(
                                    std::max(sv / 127.0, -1.0));
                                float g = 0.0f;
                                std::memcpy(&g, ngot + t * 4, 4);
                                if (std::fabs(g - want) > 1e-6f) nok = false;
                            }
                        }
                        CHECK(nok,
                              "cube gather additive generic SNORM path exact");
                    }
                }
            }
        }
        // Cube-array gather component 1, layer clamp and seams.
        {
            aurora::LlvmCompileResult lr =
                llvm_compile(shader("image_gather_cube_array.spv"));
            CHECK(lr.result.ok, ("cube array gather exec compile: " +
                                 lr.result.error).c_str());
            if (lr.result.ok) {
                aurora::Memory mem;
                std::string err;
                const uint64_t img = mem.allocate(768, 16, &err);
                const uint64_t out = mem.allocate(256, 16, &err);
                fill_color(mem, img);
                std::vector<uint8_t> zero(256, 0);
                CHECK(mem.write(out, zero.data(), zero.size(), &err),
                      "cube array gather out clear");
                aurora::Kernel k = make_kernel(lr.result);
                for (const auto& b : lr.result.bindings) {
                    if (b.binding == 0)
                        put_desc(k, b, img, 12,
                                 aurora::abi::TEXTURE_FLAG_CUBE |
                                     aurora::abi::TEXTURE_FLAG_ARRAYED,
                                 aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM);
                    else if (b.binding == 1) {
                        put_u64(k.constants, b.const_bank_offset, out);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    }
                }
                const float layers[4] = {0.0f, 1.0f, 5.0f, -2.0f};
                const uint32_t want_layer[4] = {0, 1, 1, 0};
                bool all = true;
                for (int li = 0; li < 4; ++li) {
                    const auto& d = dirs[6];
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 0,
                            d[0]);
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 4,
                            d[1]);
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 8,
                            d[2]);
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 12,
                            layers[li]);
                    aurora::DispatchResult r =
                        aurora::make_ref_backend()->dispatch(k, mem);
                    if (!r.ok) {
                        all = false;
                        break;
                    }
                    uint8_t got[16] = {0};
                    uint8_t wantv[4] = {0};
                    if (!mem.read(out, got, 16, &err) ||
                        !expected(d[0], d[1], d[2], 1,
                                  want_layer[li] * 6, wantv)) {
                        all = false;
                        break;
                    }
                    for (int t = 0; t < 4; ++t) {
                        float g = 0.0f;
                        std::memcpy(&g, got + t * 4, 4);
                        if (std::fabs(g -
                                      static_cast<float>(wantv[t]) / 255.0f) >
                            1e-6f)
                            all = false;
                    }
                }
                CHECK(all, "cube array gather layers/clamp/seams exact");
            }
        }
        // Cube D32 DrefGather.
        {
            aurora::LlvmCompileResult lr =
                llvm_compile(shader("image_gather_cube_dref.spv"));
            CHECK(lr.result.ok, ("cube dref gather exec compile: " +
                                 lr.result.error).c_str());
            if (lr.result.ok) {
                aurora::Memory mem;
                std::string err;
                const uint64_t img = mem.allocate(384, 16, &err);
                const uint64_t out = mem.allocate(256, 16, &err);
                std::vector<uint8_t> dimg(384, 0);
                auto depth = [](uint32_t layer, uint32_t x, uint32_t y) {
                    return 0.05f + 0.07f * layer + 0.11f * x + 0.13f * y;
                };
                for (uint32_t layer = 0; layer < 6; ++layer)
                    for (uint32_t y = 0; y < 4; ++y)
                        for (uint32_t x = 0; x < 4; ++x) {
                            const float v = depth(layer, x, y);
                            std::memcpy(dimg.data() +
                                            (layer * 16 + y * 4 + x) * 4,
                                        &v, 4);
                        }
                CHECK(mem.write(img, dimg.data(), dimg.size(), &err),
                      "cube dref upload");
                std::vector<uint8_t> zero(256, 0);
                CHECK(mem.write(out, zero.data(), zero.size(), &err),
                      "cube dref out clear");
                aurora::Kernel k = make_kernel(lr.result);
                for (const auto& b : lr.result.bindings) {
                    if (b.binding == 0)
                        put_desc(k, b, img, 6,
                                 aurora::abi::TEXTURE_FLAG_CUBE |
                                     aurora::abi::TEXTURE_FLAG_COMPARE |
                                     (3u << aurora::abi::
                                                TEXTURE_COMPARE_OP_SHIFT),
                                 aurora::abi::TEXTURE_FORMAT_D32_SFLOAT);
                    else if (b.binding == 1) {
                        put_u64(k.constants, b.const_bank_offset, out);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    }
                }
                bool all = true;
                for (const auto& d : dirs) {
                    const float ref = 0.42f;
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 0,
                            d[0]);
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 4,
                            d[1]);
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 8,
                            d[2]);
                    put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 12,
                            ref);
                    aurora::DispatchResult r =
                        aurora::make_ref_backend()->dispatch(k, mem);
                    if (!r.ok) {
                        all = false;
                        break;
                    }
                    uint8_t got[16] = {0};
                    uint8_t wantv[4] = {0};
                    if (!mem.read(out, got, 16, &err) ||
                        !expected(d[0], d[1], d[2], 0, 0, wantv)) {
                        all = false;
                        break;
                    }
                    aurora::abi::TextureCubeCoord cc{};
                    aurora::abi::texture_cube_map(fbits(d[0]), fbits(d[1]),
                                                  fbits(d[2]), &cc);
                    for (int t = 0; t < 4; ++t) {
                        const auto ct = aurora::abi::texture_cube_gather_tap(
                            cc.face, cc.s_q16, cc.t_q16, 4, t);
                        const bool pass =
                            ref <= depth(ct.face, ct.x, ct.y);
                        const float wantf = pass ? 1.0f : 0.0f;
                        float g = 0.0f;
                        std::memcpy(&g, got + t * 4, 4);
                        if (std::fabs(g - wantf) > 1e-6f) all = false;
                    }
                }
                CHECK(all, "cube D32 DrefGather compare taps exact");
            }
        }
        // Cube integer gather (usamplerCube / isamplerCube).
        {
            aurora::LlvmCompileResult lr =
                llvm_compile(shader("image_gather_cube_int.spv"));
            CHECK(lr.result.ok, ("cube int gather exec compile: " +
                                 lr.result.error).c_str());
            if (lr.result.ok) {
                auto ipx = [](uint32_t layer, uint32_t x, uint32_t y,
                              uint32_t c) -> uint8_t {
                    return static_cast<uint8_t>(
                        (20u + layer * 17u + x * 5u + y * 3u + c * 41u) &
                        0xffu);
                };
                aurora::Memory mem;
                std::string err;
                const uint64_t img = mem.allocate(768, 16, &err);
                const uint64_t outu = mem.allocate(256, 16, &err);
                const uint64_t outi = mem.allocate(256, 16, &err);
                std::vector<uint8_t> texels(768, 0);
                for (uint32_t layer = 0; layer < 6; ++layer)
                    for (uint32_t y = 0; y < 4; ++y)
                        for (uint32_t x = 0; x < 4; ++x)
                            for (uint32_t c = 0; c < 4; ++c)
                                texels[(layer * 16 + y * 4 + x) * 4 + c] =
                                    ipx(layer, x, y, c);
                CHECK(mem.write(img, texels.data(), texels.size(), &err),
                      "cube int upload");
                std::vector<uint8_t> zero(256, 0);
                CHECK(mem.write(outu, zero.data(), zero.size(), &err) &&
                          mem.write(outi, zero.data(), zero.size(), &err),
                      "cube int outputs clear");
                aurora::Kernel k = make_kernel(lr.result);
                for (const auto& b : lr.result.bindings) {
                    if (b.binding == 0 || b.binding == 1) {
                        put_desc(k, b, img, 6,
                                 aurora::abi::TEXTURE_FLAG_CUBE,
                                 b.binding == 0
                                     ? aurora::abi::TEXTURE_FORMAT_RGBA8_UINT
                                     : aurora::abi::TEXTURE_FORMAT_RGBA8_SINT);
                    } else if (b.binding == 2) {
                        put_u64(k.constants, b.const_bank_offset, outu);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    } else if (b.binding == 3) {
                        put_u64(k.constants, b.const_bank_offset, outi);
                        put_u64(k.constants, b.const_bank_offset + 8, 256);
                    }
                }
                const auto& d = dirs[7];
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 0, d[0]);
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 4, d[1]);
                put_f32(k.constants, aurora::abi::PUSH_CONSTANT + 8, d[2]);
                aurora::DispatchResult r =
                    aurora::make_ref_backend()->dispatch(k, mem);
                CHECK(r.ok, ("cube int gather dispatch: " +
                             r.fault.message).c_str());
                if (r.ok) {
                    uint8_t bu[16] = {0}, bi[16] = {0};
                    CHECK(mem.read(outu, bu, 16, &err) &&
                              mem.read(outi, bi, 16, &err),
                          "cube int readback");
                    aurora::abi::TextureCubeCoord cc{};
                    aurora::abi::texture_cube_map(fbits(d[0]), fbits(d[1]),
                                                  fbits(d[2]), &cc);
                    bool ok = true;
                    for (uint32_t t = 0; t < 4; ++t) {
                        const auto ct = aurora::abi::texture_cube_gather_tap(
                            cc.face, cc.s_q16, cc.t_q16, 4, t);
                        const uint32_t wu = ipx(ct.face, ct.x, ct.y, 1);
                        const int32_t wi = static_cast<int8_t>(
                            ipx(ct.face, ct.x, ct.y, 3));
                        uint32_t gu = 0;
                        int32_t gi = 0;
                        std::memcpy(&gu, bu + t * 4, 4);
                        std::memcpy(&gi, bi + t * 4, 4);
                        if (gu != wu || gi != wi) ok = false;
                    }
                    CHECK(ok, "cube integer gather raw words exact");
                }
            }
        }
    }

    // Compiler negative matrix: loud rejects with clear diagnostics.
    {
        aurora::LlvmCompileResult dyn =
            llvm_compile(shader("image_gather_dynarray_bad.spv"));
        CHECK(!dyn.result.ok &&
                  dyn.result.error.find("statically bound") !=
                      std::string::npos,
              "dynamic sampled-image-array gather rejected loudly");
    }
    {
        // Cube gather accepts the basic form but rejects offsets/formats.
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 3;
        o.coord_comps = 3;
        auto okc = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(okc.result.ok,
              ("basic cube gather fixture compiles: " +
               okc.result.error).c_str());
        o.mask = 0x8u;
        o.include_cap = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("not valid for Cube") !=
                      std::string::npos,
              "cube ConstOffset gather rejected loudly");
        GatherFixtureOpts arr;
        arr.opcode = 96;
        arr.dim = 3;
        arr.arrayed = true;
        arr.coord_comps = 4;
        auto oka = llvm_compile_blob(make_image_gather_fixture(arr));
        CHECK(oka.result.ok,
              ("basic cube-array gather fixture compiles: " +
               oka.result.error).c_str());
        arr.coord_comps = 3;
        auto lra = llvm_compile_blob(make_image_gather_fixture(arr));
        CHECK(!lra.result.ok &&
                  lra.result.error.find("vec4 (x, y, z, layer)") !=
                      std::string::npos,
              "cube-array gather requires vec4 coordinate");
        GatherFixtureOpts shortc;
        shortc.opcode = 96;
        shortc.dim = 3;
        shortc.coord_comps = 2;
        auto lrs = llvm_compile_blob(make_image_gather_fixture(shortc));
        CHECK(!lrs.result.ok &&
                  lrs.result.error.find("vec3 (x, y, z)") !=
                      std::string::npos,
              "cube gather requires vec3 coordinate");
        GatherFixtureOpts dref;
        dref.opcode = 97;
        dref.dim = 3;
        dref.depth = true;
        dref.coord_comps = 3;
        auto lrd = llvm_compile_blob(make_image_gather_fixture(dref));
        CHECK(lrd.result.ok,
              ("cube DrefGather fixture compiles: " +
               lrd.result.error).c_str());
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 2;  // 3D
        o.coord_comps = 3;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok && lr.result.error.find("3D") != std::string::npos,
              "3D gather rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 0;  // 1D
        o.coord_comps = 1;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok && lr.result.error.find("1D") != std::string::npos,
              "1D gather rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.ms = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("multisampled") != std::string::npos,
              "multisampled gather rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.depth = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("depth/shadow") != std::string::npos,
              "OpImageGather on depth image rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 97;
        o.dim = 1;
        o.depth = false;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("depth/shadow") != std::string::npos,
              "OpImageDrefGather on non-depth image rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.dynamic_component = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("constant instruction") !=
                      std::string::npos,
              "non-constant Component rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.component = 4;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("0..3") != std::string::npos,
              "out-of-range Component rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.result_comps = 3;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("4-component") != std::string::npos,
              "non-vec4 gather result rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.coord_int = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("32-bit float") != std::string::npos,
              "integer coordinate gather rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.mask = 0x8u;
        o.offset_x = 32;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("[-32, 31]") != std::string::npos,
              "out-of-range ConstOffset rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.mask = 0x8u;
        o.dynamic_offset = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("constant ivec2") != std::string::npos,
              "non-constant ConstOffset rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.mask = 0x10u;
        o.dynamic_offset = true;
        o.include_cap = false;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("ImageGatherExtended") !=
                      std::string::npos,
              "Offset without ImageGatherExtended capability rejected");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.mask = 0x20u;
        o.include_cap = true;
        o.offsets_len = 3;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("four elements") != std::string::npos,
              "ConstOffsets length 3 rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.mask = 0x20u;
        o.include_cap = true;
        o.offsets_wrong_elem = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("array<4 x ivec2>") !=
                      std::string::npos,
              "ConstOffsets non-ivec2 element rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.mask = 0x20u;
        o.include_cap = true;
        o.offsets_oob = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("[-32, 31]") != std::string::npos,
              "ConstOffsets out-of-range offset rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.mask = 0x20u;
        o.include_cap = true;
        o.offsets_nonconst = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("constant") != std::string::npos,
              "non-constant ConstOffsets rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.mask = 0x1u;  // Bias is invalid on gather
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("not supported on gather") !=
                      std::string::npos,
              "Bias operand on gather rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.mask = 0x8u | 0x10u;
        o.include_cap = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("at most one") != std::string::npos,
              "ConstOffset+Offset rejected loudly");
    }
    {
        GatherFixtureOpts o;
        o.opcode = 96;
        o.dim = 1;
        o.include_cap = true;
        o.mask = 0x0u;
        o.include_mask_word = true;
        auto lr = llvm_compile_blob(make_image_gather_fixture(o));
        CHECK(lr.result.ok,
              ("basic gather with ImageGatherExtended cap compiles: " +
               lr.result.error).c_str());
    }
    std::printf("  image gather: color/dref/integer + offsets/wrap/swizzle/"
                "border execution and negative matrix ok\n");
}

void test_image_fetch_lod() {
    // OpImageFetch with constant nonzero and dynamic Lod lowers through the
    // additive TLD explicit-Lod intrinsic (imm18 bit 5 + GPR index) while the
    // legacy Lod 0 / omitted Lod encoding stays byte-identical.
    auto has_tld_lod_imm = [](const aurora::CompileResult& cr) {
        for (uint64_t w : cr.code) {
            const aurora::aisa::Instr in =
                aurora::aisa::Instr::decode(w);
            if (in.cls == aurora::aisa::CLS_TEX &&
                in.op_base() == aurora::aisa::tex::TLD &&
                (in.imm18 & 0x20u) != 0)
                return true;
        }
        return false;
    };
    struct ShapeCase {
        const char* label;
        FetchLodFixtureOpts opts;
        const char* want_intr;
    };
    FetchLodFixtureOpts p2d;
    FetchLodFixtureOpts p2da;
    p2da.arrayed = true;
    FetchLodFixtureOpts p3d;
    p3d.dim = 2;
    FetchLodFixtureOpts p1d;
    p1d.dim = 0;
    FetchLodFixtureOpts p1da;
    p1da.dim = 0;
    p1da.arrayed = true;
    FetchLodFixtureOpts pdyn;
    pdyn.dynamic_lod = true;
    FetchLodFixtureOpts pcube;
    pcube.dim = 3;
    pcube.const_lod = 2;
    pcube.coord = {{7, 1, 2, 9}};
    FetchLodFixtureOpts pcubedyn;
    pcubedyn.dim = 3;
    pcubedyn.dynamic_lod = true;
    pcubedyn.coord = {{0, 1, 2, 0}};
    FetchLodFixtureOpts pcubear;
    pcubear.dim = 3;
    pcubear.arrayed = true;
    pcubear.const_lod = 2;
    pcubear.coord = {{11, 1, 2, 9}};
    ShapeCase positives[] = {
        {"2D const Lod 2", p2d, "@aurora.texture_fetch_lod"},
        {"2D dynamic Lod", pdyn, "@aurora.texture_fetch_lod"},
        {"2D array const Lod 2", p2da, "@aurora.texture_fetch_lod_array"},
        {"3D const Lod 2", p3d, "@aurora.texture_fetch_lod_3d"},
        {"1D const Lod 2", p1d, "@aurora.texture_fetch_lod"},
        {"1D array const Lod 2", p1da, "@aurora.texture_fetch_lod_array"},
        {"Cube const Lod 2", pcube, "@aurora.texture_fetch_cube_texel_lod"},
        {"Cube dynamic Lod", pcubedyn,
         "@aurora.texture_fetch_cube_texel_lod"},
        {"CubeArray const Lod 2", pcubear,
         "@aurora.texture_fetch_cube_texel_lod"},
    };
    for (const ShapeCase& c : positives) {
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(c.opts));
        CHECK(lr.result.ok, (std::string(c.label) + ": " +
                             lr.result.error).c_str());
        if (!lr.result.ok) continue;
        CHECK(lr.spirv_ir.find(std::string("call float ") + c.want_intr +
                               "(") != std::string::npos,
              (std::string(c.label) + " intrinsic").c_str());
        CHECK(lr.result.listing.find("TLD") != std::string::npos,
              (std::string(c.label) + " lowers to TLD").c_str());
        CHECK(has_tld_lod_imm(lr.result),
              (std::string(c.label) + " sets TLD imm18 Lod").c_str());
    }
    // Legacy Lod 0 and omitted Lod do not use the _lod intrinsic or imm18.
    {
        FetchLodFixtureOpts z;
        z.const_lod = 0;
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(z));
        CHECK(lr.result.ok, ("fetch Lod 0: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("call float @aurora.texture_fetch(i32 ") !=
                      std::string::npos,
                  "fetch Lod 0 keeps legacy @aurora.texture_fetch");
            CHECK(lr.spirv_ir.find(
                      "call float @aurora.texture_fetch_lod(") ==
                      std::string::npos,
                  "fetch Lod 0 does not emit the _lod intrinsic");
            CHECK(!has_tld_lod_imm(lr.result),
                  "fetch Lod 0 keeps TLD imm18 zero");
        }
        FetchLodFixtureOpts none;
        none.include_lod = false;
        lr = llvm_compile_blob(make_image_fetch_lod_fixture(none));
        CHECK(lr.result.ok, ("fetch omitted Lod: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find(
                      "call float @aurora.texture_fetch(i32 ") !=
                      std::string::npos &&
                      lr.spirv_ir.find(
                          "call float @aurora.texture_fetch_lod(") ==
                          std::string::npos &&
                      !has_tld_lod_imm(lr.result),
                  "fetch omitted Lod keeps the legacy encoding");
        }
    }
    // Bounded cube/cube-array fetch with Lod 0 or omitted Lod keeps imm18
    // zero and uses the non-_lod cube texel intrinsic (trailing coordinate
    // components are ignored; the bounded contract uses ivec3 (layer,u,v)).
    for (bool omit : {false, true}) {
        FetchLodFixtureOpts cz;
        cz.dim = 3;
        cz.arrayed = true;
        cz.include_lod = !omit;
        cz.const_lod = 0;
        cz.coord = {{7, 1, 2, 9}};
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(cz));
        CHECK(lr.result.ok, (std::string("cube fetch ") +
                             (omit ? "omitted" : "Lod 0") +
                             ": " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find(
                      "call float @aurora.texture_fetch_cube_texel(i32 ") !=
                      std::string::npos,
                  (std::string("cube fetch ") +
                   (omit ? "omitted" : "Lod 0") +
                   " uses base cube texel intrinsic").c_str());
            CHECK(lr.spirv_ir.find(
                      "call float @aurora.texture_fetch_cube_texel_lod(") ==
                      std::string::npos &&
                      !has_tld_lod_imm(lr.result),
                  (std::string("cube fetch ") +
                   (omit ? "omitted" : "Lod 0") +
                   " keeps TLD imm18 zero").c_str());
        }
    }
    // Cube/cube-array integer fetch uses raw i32 return words and supports
    // constant/dynamic Lod (legacy multi-mip integer descriptor contract).
    for (const auto& ic : {std::make_pair("cube integer const Lod",
                                          pcube),
                           std::make_pair("cube integer dynamic Lod",
                                          pcubedyn),
                           std::make_pair("cube array integer const Lod",
                                          pcubear)}) {
        FetchLodFixtureOpts o = ic.second;
        o.integer = true;
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(o));
        CHECK(lr.result.ok, (std::string(ic.first) + ": " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find(
                      "call i32 @aurora.texture_fetch_cube_texel_lod_i32(") !=
                      std::string::npos,
                  (std::string(ic.first) + " uses cube texel lod i32").c_str());
            CHECK(has_tld_lod_imm(lr.result),
                  (std::string(ic.first) + " sets imm18 Lod").c_str());
        }
    }
    {
        FetchLodFixtureOpts cz;
        cz.dim = 3;
        cz.integer = true;
        cz.signed_image = true;
        cz.const_lod = 0;
        cz.coord = {{3, 1, 2, 0}};
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(cz));
        CHECK(lr.result.ok, ("cube integer Lod 0: " + lr.result.error).c_str());
        if (lr.result.ok)
            CHECK(lr.spirv_ir.find(
                      "call i32 @aurora.texture_fetch_cube_texel_i32(i32 ") !=
                      std::string::npos &&
                      !has_tld_lod_imm(lr.result),
                  "cube integer Lod 0 uses base i32 cube texel intrinsic");
    }
    // Loud diagnostic rejects for shapes that cannot truthfully select a
    // nonzero mip level under the bounded descriptor contract.
    struct NegativeCase {
        const char* label;
        FetchLodFixtureOpts opts;
        const char* needle;
    };
    FetchLodFixtureOpts int_c;
    int_c.integer = true;
    int_c.const_lod = 1;
    FetchLodFixtureOpts int_d;
    int_d.integer = true;
    int_d.dynamic_lod = true;
    FetchLodFixtureOpts cube_offset;
    cube_offset.dim = 3;
    cube_offset.const_lod = 1;
    cube_offset.include_offset = true;
    FetchLodFixtureOpts cube_offset2 = cube_offset;
    cube_offset2.offset_mask = 0x10u;
    FetchLodFixtureOpts cube_shape;
    cube_shape.dim = 3;
    cube_shape.const_lod = 1;
    cube_shape.coord_comps_override = 2;
    FetchLodFixtureOpts cube_sample;
    cube_sample.dim = 3;
    cube_sample.const_lod = 1;
    cube_sample.sample_operand = true;
    FetchLodFixtureOpts tbuf;
    tbuf.dim = 5;
    tbuf.const_lod = 1;
    FetchLodFixtureOpts ms;
    ms.ms = true;
    ms.const_lod = 1;
    FetchLodFixtureOpts flod;
    flod.float_lod = true;
    flod.const_lod = 1;
    // Integer rect/array/3D fetch now supports the same explicit Lod path
    // with i32 return words.
    for (const auto& ic : {std::make_pair("integer constant fetch Lod",
                                          int_c),
                           std::make_pair("integer dynamic fetch Lod",
                                          int_d)}) {
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(ic.second));
        CHECK(lr.result.ok, (std::string(ic.first) + ": " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("call i32 @aurora.texture_fetch_lod_i32(") !=
                      std::string::npos,
                  (std::string(ic.first) + " uses i32 fetch Lod").c_str());
            CHECK(has_tld_lod_imm(lr.result),
                  (std::string(ic.first) + " sets TLD imm18 Lod").c_str());
        }
    }
    NegativeCase negatives[] = {
        {"cube fetch ConstOffset rejected", cube_offset,
         "ConstOffset/Offset is not supported for cube"},
        {"cube fetch Offset rejected", cube_offset2,
         "ConstOffset/Offset is not supported for cube"},
        {"cube fetch ivec2 coordinate rejected", cube_shape,
         "coordinate must be an ivec3 (layer, u, v)"},
        {"cube fetch Sample operand rejected", cube_sample,
         "Sample operand requires a multisampled"},
        {"texel buffer fetch Lod rejected", tbuf,
         "uniform texel buffers"},
        {"multisampled fetch Lod rejected", ms, "multisampled images"},
        {"float fetch Lod operand rejected", flod,
         "32-bit integer scalar"},
    };
    for (const NegativeCase& n : negatives) {
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(n.opts));
        CHECK(!lr.result.ok, n.label);
        CHECK(lr.result.error.find(n.needle) != std::string::npos,
              (std::string(n.label) + ": " + lr.result.error).c_str());
    }

    // End-to-end RefBackend execution on a packed 4-mip RGBA8 descriptor
    // through both the legacy TLD path (format 0) and the generic VkFormat
    // magic path (VK_FORMAT_R8G8B8A8_UNORM = 37, the path CTS uses for
    // RGBA16F).  Fetched texels are distinct per level so wrong mip/offset
    // selection cannot pass.
    auto run_fetch = [&](const aurora::CompileResult& cr, bool dynamic,
                         int32_t lod, uint32_t fmt_word,
                         bool expect_fault, uint32_t want[4],
                         std::string* fault_msg) -> bool {
        constexpr uint32_t kW = 8, kH = 8;
        constexpr uint32_t kMips = 4;
        const uint32_t level_w[kMips] = {8, 4, 2, 1};
        const uint32_t level_h[kMips] = {8, 4, 2, 1};
        const uint32_t level_pitch[kMips] = {32, 16, 8, 4};
        std::vector<uint8_t> imgbytes(512, 0);
        uint32_t off = 0;
        for (uint32_t l = 0; l < kMips; ++l) {
            for (uint32_t y = 0; y < level_h[l]; ++y) {
                for (uint32_t x = 0; x < level_w[l]; ++x) {
                    const uint32_t p = off + y * level_pitch[l] + x * 4;
                    imgbytes[p + 0] =
                        static_cast<uint8_t>(10 + l * 50 + x * 3);
                    imgbytes[p + 1] =
                        static_cast<uint8_t>(20 + l * 40 + y * 2);
                    imgbytes[p + 2] = static_cast<uint8_t>(30 + l * 30);
                    imgbytes[p + 3] = static_cast<uint8_t>(200 + l * 10);
                }
            }
            off += level_pitch[l] * level_h[l];
        }
        aurora::Memory mem;
        std::string err;
        const uint64_t img = mem.allocate(imgbytes.size(), 16, &err);
        const uint64_t out = mem.allocate(64, 16, &err);
        const uint64_t in = dynamic ? mem.allocate(16, 16, &err) : 0;
        if (!img || !out || (dynamic && !in)) return false;
        if (!mem.write(img, imgbytes.data(), imgbytes.size(), &err))
            return false;
        std::vector<uint8_t> zero(64, 0);
        if (!mem.write(out, zero.data(), zero.size(), &err)) return false;
        if (dynamic) {
            const int32_t lodv = lod;
            if (!mem.write(in, &lodv, 4, &err)) return false;
        }
        std::map<std::pair<uint32_t, uint32_t>, uint64_t> addrs;
        uint32_t tex_bank = 0;
        for (const auto& b : cr.bindings) {
            addrs[{b.set, b.binding}] = b.binding == 1
                                             ? img
                                             : (b.binding == 2 ? in : out);
            if (b.kind == aurora::BindingSlot::Kind::SampledImage)
                tex_bank = b.const_bank_offset;
        }
        aurora::Kernel k = make_kernel(cr, 1, addrs, {});
        const uint32_t td =
            aurora::abi::texture_descriptor_offset(tex_bank);
        put_u64(k.constants, td + aurora::abi::TEXTURE_TEXEL_BASE, img);
        put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH, kW);
        put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT, kH);
        put_u32(k.constants, td + aurora::abi::TEXTURE_ROW_PITCH, 32);
        put_u32(k.constants, td + aurora::abi::TEXTURE_FILTER, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_U, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_V, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT, fmt_word);
        put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_COUNT, kMips);
        put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_STRIDE, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS, 0);
        auto backend = aurora::make_ref_backend();
        const aurora::DispatchResult r = backend->dispatch(k, mem);
        if (expect_fault) {
            if (r.ok) return false;
            if (fault_msg) *fault_msg = r.fault.message;
            return true;
        }
        if (!r.ok) {
            if (fault_msg) *fault_msg = r.fault.message;
            return false;
        }
        std::vector<uint8_t> got(64, 0);
        if (!mem.read(out, got.data(), got.size(), &err)) return false;
        for (uint32_t c = 0; c < 4; ++c) {
            float f = 0.0f;
            std::memcpy(&f, got.data() + c * 4, 4);
            const float wantf =
                static_cast<float>(want[c]) / 255.0f;
            if (!(std::fabs(f - wantf) <= 1e-6f)) return false;
        }
        return true;
    };
    auto level_want = [](uint32_t lod, uint32_t w[4]) {
        w[0] = 10 + lod * 50;
        w[1] = 20 + lod * 40;
        w[2] = 30 + lod * 30;
        w[3] = 200 + lod * 10;
    };
    {
        FetchLodFixtureOpts c;
        c.const_lod = 2;
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(c));
        CHECK(lr.result.ok, ("fetch const Lod exec compile: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            uint32_t want[4];
            level_want(2, want);
            std::string msg;
            for (uint32_t fmt : {0u, 0x40000000u | 37u}) {
                const bool ok = run_fetch(lr.result, false, 0, fmt, false,
                                          want, &msg);
                CHECK(ok, ("fetch const Lod 2 RefBackend fmt " +
                           std::to_string(fmt) + ": " + msg).c_str());
            }
        }
    }
    {
        FetchLodFixtureOpts d;
        d.dynamic_lod = true;
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(d));
        CHECK(lr.result.ok, ("fetch dynamic Lod exec compile: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            for (int32_t lod : {1, 3}) {
                uint32_t want[4];
                level_want(static_cast<uint32_t>(lod), want);
                std::string msg;
                for (uint32_t fmt : {0u, 0x40000000u | 37u}) {
                    const bool ok = run_fetch(lr.result, true, lod, fmt,
                                              false, want, &msg);
                    CHECK(ok, ("fetch dynamic Lod " + std::to_string(lod) +
                               " RefBackend fmt " + std::to_string(fmt) +
                               ": " + msg).c_str());
                }
            }
            std::string msg;
            for (int32_t lod : {4, -1}) {
                const bool ok = run_fetch(lr.result, true, lod, 0, true,
                                          nullptr, &msg);
                CHECK(ok && msg.find("TLD lod") != std::string::npos,
                      ("fetch dynamic Lod " + std::to_string(lod) +
                       " faults loudly: " + msg).c_str());
            }
        }
    }
    // Bounded cube/cube-array OpImageFetch RefBackend execution: coordinate
    // contract is ivec3 (layer, u, v) where layer is the flattened face-layer
    // index in the layer-major cube layout.  Covers legacy and magic
    // RGBA8 descriptors, constant/dynamic Lod selection, integer UINT/SINT
    // raw words and loud coordinate/Lod faults.
    auto cube_pixel = [](uint32_t layer, uint32_t mip, uint32_t x, uint32_t y,
                         uint32_t c) {
        return static_cast<uint8_t>(
            (17u + layer * 29u + mip * 11u + x * 7u + y * 5u + c * 47u) &
            0xFFu);
    };
    auto run_cube_fetch = [&](const aurora::CompileResult& cr, bool dynamic,
                              int32_t lod, uint32_t fmt_word, bool arrayed,
                              bool expect_fault, uint32_t want[4],
                              std::string* fault_msg) -> bool {
        constexpr uint32_t kMips = 3;
        const uint32_t layers = arrayed ? 12u : 6u;
        const uint32_t mw[kMips] = {8, 4, 2};
        const uint32_t mp[kMips] = {32, 16, 8};
        uint32_t layer_bytes = 0;
        for (uint32_t m = 0; m < kMips; ++m)
            layer_bytes += mp[m] * mw[m];
        std::vector<uint8_t> imgbytes(static_cast<size_t>(layers) *
                                      layer_bytes, 0);
        for (uint32_t l = 0; l < layers; ++l) {
            uint32_t off = l * layer_bytes;
            for (uint32_t m = 0; m < kMips; ++m) {
                for (uint32_t y = 0; y < mw[m]; ++y)
                    for (uint32_t x = 0; x < mw[m]; ++x)
                        for (uint32_t c = 0; c < 4; ++c)
                            imgbytes[off + y * mp[m] + x * 4 + c] =
                                cube_pixel(l, m, x, y, c);
                off += mp[m] * mw[m];
            }
        }
        aurora::Memory mem;
        std::string err;
        const uint64_t img = mem.allocate(imgbytes.size(), 16, &err);
        const uint64_t out = mem.allocate(64, 16, &err);
        const uint64_t in = dynamic ? mem.allocate(16, 16, &err) : 0;
        if (!img || !out || (dynamic && !in)) return false;
        if (!mem.write(img, imgbytes.data(), imgbytes.size(), &err))
            return false;
        std::vector<uint8_t> zero(64, 0);
        if (!mem.write(out, zero.data(), zero.size(), &err)) return false;
        if (dynamic) {
            const int32_t lodv = lod;
            if (!mem.write(in, &lodv, 4, &err)) return false;
        }
        std::map<std::pair<uint32_t, uint32_t>, uint64_t> addrs;
        uint32_t tex_bank = 0;
        for (const auto& b : cr.bindings) {
            addrs[{b.set, b.binding}] =
                b.binding == 1 ? img : (b.binding == 2 ? in : out);
            if (b.kind == aurora::BindingSlot::Kind::SampledImage)
                tex_bank = b.const_bank_offset;
        }
        aurora::Kernel k = make_kernel(cr, 1, addrs, {});
        const uint32_t td = aurora::abi::texture_descriptor_offset(tex_bank);
        put_u64(k.constants, td + aurora::abi::TEXTURE_TEXEL_BASE, img);
        put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH, 8);
        put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT, 8);
        put_u32(k.constants, td + aurora::abi::TEXTURE_ROW_PITCH, 32);
        put_u32(k.constants, td + aurora::abi::TEXTURE_FILTER, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_U, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_V, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT, fmt_word);
        put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_COUNT,
                kMips | (layers << 16));
        put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_STRIDE, 0);
        put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS,
                aurora::abi::TEXTURE_FLAG_CUBE |
                    (arrayed ? aurora::abi::TEXTURE_FLAG_ARRAYED : 0u));
        auto backend = aurora::make_ref_backend();
        const aurora::DispatchResult r = backend->dispatch(k, mem);
        if (expect_fault) {
            if (r.ok) return false;
            if (fault_msg) *fault_msg = r.fault.message;
            return true;
        }
        if (!r.ok) {
            if (fault_msg) *fault_msg = r.fault.message;
            return false;
        }
        std::vector<uint8_t> got(64, 0);
        if (!mem.read(out, got.data(), got.size(), &err)) return false;
        const bool int_fmt = fmt_word == 2u || fmt_word == 3u;
        for (uint32_t c = 0; c < 4; ++c) {
            if (int_fmt) {
                uint32_t w32 = 0;
                std::memcpy(&w32, got.data() + c * 4, 4);
                if (w32 != want[c]) return false;
            } else {
                float f = 0.0f;
                std::memcpy(&f, got.data() + c * 4, 4);
                const float wantf = static_cast<float>(want[c]) / 255.0f;
                if (!(std::fabs(f - wantf) <= 1e-6f)) return false;
            }
        }
        return true;
    };
    auto cube_want = [&](uint32_t layer, uint32_t mip, uint32_t x, uint32_t y,
                         uint32_t w[4]) {
        for (uint32_t c = 0; c < 4; ++c)
            w[c] = cube_pixel(layer, mip, x, y, c);
    };
    {
        FetchLodFixtureOpts c;
        c.dim = 3;
        c.include_lod = false;
        c.coord = {{2, 5, 6, 0}};
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(c));
        CHECK(lr.result.ok, ("cube fetch exec compile: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            uint32_t want[4];
            cube_want(2, 0, 5, 6, want);
            std::string msg;
            for (uint32_t fmt : {0u, 0x40000000u | 37u}) {
                const bool ok = run_cube_fetch(lr.result, false, 0, fmt,
                                               false, false, want, &msg);
                CHECK(ok, ("cube fetch RefBackend fmt " +
                           std::to_string(fmt) + ": " + msg).c_str());
            }
        }
    }
    {
        FetchLodFixtureOpts ca;
        ca.dim = 3;
        ca.arrayed = true;
        ca.const_lod = 2;
        ca.coord = {{7, 1, 1, 0}};
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(ca));
        CHECK(lr.result.ok, ("cube array fetch exec compile: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            uint32_t want[4];
            cube_want(7, 2, 1, 1, want);
            std::string msg;
            for (uint32_t fmt : {0u, 0x40000000u | 37u}) {
                const bool ok = run_cube_fetch(lr.result, false, 0, fmt,
                                               true, false, want, &msg);
                CHECK(ok, ("cube array fetch RefBackend fmt " +
                           std::to_string(fmt) + ": " + msg).c_str());
            }
        }
    }
    {
        FetchLodFixtureOpts cd;
        cd.dim = 3;
        cd.dynamic_lod = true;
        cd.coord = {{0, 1, 1, 0}};
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(cd));
        CHECK(lr.result.ok, ("cube dynamic Lod exec compile: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            std::string msg;
            for (int32_t lod : {1, 2}) {
                uint32_t want[4];
                cube_want(0, static_cast<uint32_t>(lod), 1, 1, want);
                for (uint32_t fmt : {0u, 0x40000000u | 37u}) {
                    const bool ok = run_cube_fetch(lr.result, true, lod, fmt,
                                                   false, false, want, &msg);
                    CHECK(ok, ("cube dynamic Lod " + std::to_string(lod) +
                               " fmt " + std::to_string(fmt) + ": " + msg)
                                  .c_str());
                }
            }
            for (int32_t lod : {3, -1}) {
                const bool ok = run_cube_fetch(lr.result, true, lod, 0, false,
                                               true, nullptr, &msg);
                CHECK(ok && msg.find("TLD lod") != std::string::npos,
                      ("cube dynamic Lod " + std::to_string(lod) +
                       " faults loudly: " + msg).c_str());
            }
        }
    }
    // Cube integer runtime raw-word fetch and coordinate/layer faults.
    for (uint32_t ifmt : {2u, 3u}) {
        FetchLodFixtureOpts ci;
        ci.dim = 3;
        ci.integer = true;
        ci.signed_image = ifmt == 3u;
        ci.const_lod = 1;
        ci.coord = {{3, 1, 2, 0}};
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(ci));
        CHECK(lr.result.ok, ("cube integer fetch exec compile: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            uint32_t want[4];
            cube_want(3, 1, 1, 2, want);
            if (ifmt == 3u)
                for (uint32_t c = 0; c < 4; ++c)
                    if (want[c] >= 128) want[c] = (want[c] - 256) & 0xffffffffu;
            std::string msg;
            const bool ok = run_cube_fetch(lr.result, false, 0, ifmt, false,
                                           false, want, &msg);
            CHECK(ok, ("cube integer fetch RefBackend: " + msg).c_str());
        }
    }
    {
        FetchLodFixtureOpts bad;
        bad.dim = 3;
        bad.const_lod = 0;
        bad.coord = {{6, 0, 0, 0}};  // layer 6 of 6
        auto lr = llvm_compile_blob(make_image_fetch_lod_fixture(bad));
        CHECK(lr.result.ok, ("cube bad layer compile: " +
                             lr.result.error).c_str());
        std::string msg;
        CHECK(lr.result.ok &&
                  run_cube_fetch(lr.result, false, 0, 0, false, true, nullptr,
                                 &msg) &&
                  msg.find("cube layer") != std::string::npos,
              ("cube fetch layer 6 faults loudly: " + msg).c_str());
        FetchLodFixtureOpts badu = bad;
        badu.coord = {{0, 8, 0, 0}};
        lr = llvm_compile_blob(make_image_fetch_lod_fixture(badu));
        CHECK(lr.result.ok, ("cube bad u compile: " +
                             lr.result.error).c_str());
        msg.clear();
        CHECK(lr.result.ok &&
                  run_cube_fetch(lr.result, false, 0, 0, false, true, nullptr,
                                 &msg) &&
                  msg.find("TLD texel") != std::string::npos,
              ("cube fetch u 8 faults loudly: " + msg).c_str());
        FetchLodFixtureOpts badv = bad;
        badv.coord = {{0, 0, 8, 0}};
        lr = llvm_compile_blob(make_image_fetch_lod_fixture(badv));
        CHECK(lr.result.ok, ("cube bad v compile: " +
                             lr.result.error).c_str());
        msg.clear();
        CHECK(lr.result.ok &&
                  run_cube_fetch(lr.result, false, 0, 0, false, true, nullptr,
                                 &msg) &&
                  msg.find("TLD texel") != std::string::npos,
              ("cube fetch v 8 faults loudly: " + msg).c_str());
    }
    std::printf("  image fetch Lod/LLVM: const/dynamic 2D/array/3D/1D/cube TLD, "
                "RefBackend legacy+magic cube/cube-array execution, "
                "integer/cube-offset/texel-buffer/MS negatives ok\n");
}

void test_image_offsets_and_projection() {
    // Projected sampling opcode family (color implicit/explicit Lod and Dref
    // implicit) compiles through the existing TEX/TXL/TEX.GRAD path.
    {
        ImageFixtureOpts o;
        o.opcode = 91;  // OpImageSampleProjImplicitLod
        o.dim = 1;
        o.coord_comps = 3;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("proj implicit: " + lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("@aurora.texture_sample") != std::string::npos,
                  "proj implicit lowers to TEX.GRAD");
            CHECK(lr.result.listing.find("FDIV") == std::string::npos,
                  "proj implicit avoids RTL-absent FDIV");
        }
    }
    {
        ImageFixtureOpts o;
        o.opcode = 92;  // OpImageSampleProjExplicitLod
        o.dim = 1;
        o.coord_comps = 3;
        o.mask = 0x2u;  // Lod 0
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("proj explicit lod0: " +
                             lr.result.error).c_str());
        if (lr.result.ok)
            CHECK(lr.result.listing.find("TEX") != std::string::npos,
                  "proj explicit Lod 0 lowers to TEX");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 93;  // OpImageSampleProjDrefImplicitLod
        o.dref = true;
        o.dim = 1;
        o.coord_comps = 3;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("proj dref implicit: " +
                             lr.result.error).c_str());
        if (lr.result.ok)
            CHECK(lr.spirv_ir.find("@aurora.texture_sample_dref") !=
                      std::string::npos,
                  "proj dref implicit lowers to compare sampling");
    }

    // ConstOffset/Offset sampling operands compile; mip-dependent offsets use
    // per-level normalized offsets and TXL (no FDIV on RTL).
    {
        ImageFixtureOpts o;
        o.opcode = 87;
        o.dim = 1;
        o.coord_comps = 2;
        o.mask = 0x8u;  // ConstOffset
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("implicit ConstOffset: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("@aurora.texture_sample_lod") !=
                      std::string::npos,
                  "implicit ConstOffset emits per-level TXL sampling");
            CHECK(lr.result.listing.find("TXL") != std::string::npos,
                  "implicit ConstOffset lowers to TXL");
            CHECK(lr.result.listing.find("FDIV") == std::string::npos,
                  "implicit ConstOffset avoids RTL-absent FDIV");
        }
    }
    {
        ImageFixtureOpts o;
        o.opcode = 87;
        o.dim = 1;
        o.coord_comps = 2;
        o.mask = 0x10u;  // Offset opcode (constant value here)
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("implicit Offset: " + lr.result.error).c_str());
    }
    {
        ImageFixtureOpts o;
        o.opcode = 88;  // OpImageSampleExplicitLod
        o.dim = 1;
        o.coord_comps = 2;
        o.mask = 0x4u | 0x8u;  // Grad | ConstOffset
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("grad ConstOffset: " +
                             lr.result.error).c_str());
        if (lr.result.ok)
            CHECK(lr.result.listing.find("TXL") != std::string::npos,
                  "grad ConstOffset emits per-level TXL");
    }

    // Fetch offset (Lod|ConstOffset) lowers to TLD with integer add.
    {
        auto lr = llvm_compile_blob(
            make_image_fetch_offset_fixture(0x2u | 0x8u, true));
        CHECK(lr.result.ok, ("fetch Lod|ConstOffset: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("@aurora.texture_fetch") !=
                      std::string::npos,
                  "fetch offset emits TLD intrinsic");
            CHECK(lr.result.listing.find("TLD") != std::string::npos,
                  "fetch offset lowers to TLD");
        }
    }

    // shaderResourceMinLod: the MinLod operand clamps the sampled LOD via the
    // existing per-level TXL/TEX.GRAD path (no new ISA/RTL word).
    {
        ImageFixtureOpts o;
        o.opcode = 87;  // OpImageSampleImplicitLod
        o.dim = 1;
        o.coord_comps = 2;
        o.mask = 0x80u;  // MinLod
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("implicit MinLod: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.uses_min_lod,
                  "implicit MinLod records shaderResourceMinLod metadata");
            CHECK(lr.spirv_ir.find("@aurora.texture_sample_lod") !=
                      std::string::npos,
                  "implicit MinLod emits per-level TXL sampling");
            CHECK(lr.result.listing.find("TXL") != std::string::npos,
                  "implicit MinLod lowers to TXL");
        }
    }
    {
        ImageFixtureOpts o;
        o.opcode = 89;  // OpImageSampleDrefImplicitLod
        o.dref = true;
        o.dim = 1;
        o.coord_comps = 2;
        o.mask = 0x80u;  // MinLod
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("dref MinLod: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.uses_min_lod,
                  "dref MinLod records shaderResourceMinLod metadata");
            CHECK(lr.spirv_ir.find("@aurora.texture_sample_dref_grad") !=
                      std::string::npos,
                  "dref MinLod emits per-level compare TEX.GRAD");
        }
    }
    // Nonzero/dynamic explicit Lod Dref sampling uses native compare TXL for
    // the bounded non-cube forms (reference at ra+3, explicit Lod at ra+2).
    {
        ImageFixtureOpts o;
        o.opcode = 90;  // OpImageSampleDrefExplicitLod
        o.dref = true;
        o.dim = 1;
        o.coord_comps = 2;
        o.mask = 0x2u;  // Lod
        o.lod_bits = 0x3f800000u;  // 1.0f
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("dref explicit Lod 1: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("@aurora.texture_sample_dref_lod") !=
                      std::string::npos,
                  "dref nonzero Lod lowers to native compare TXL");
            CHECK(lr.result.listing.find("TXL") != std::string::npos,
                  "dref nonzero Lod emits TXL");
            CHECK(lr.result.listing.find("TEX.GRAD") == std::string::npos,
                  "dref nonzero Lod no longer emits compare TEX.GRAD");
        }
    }
    // Dynamic Lod, 2D-array and 3D volume explicit Dref sampling all use the
    // native compare TXL forms; MinLod/Offset keep the bounded synthesis.
    {
        ImageFixtureOpts o;
        o.opcode = 90;
        o.dref = true;
        o.dim = 1;
        o.coord_comps = 2;
        o.mask = 0x2u;
        o.dynamic_lod = true;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("dref dynamic Lod 2D: " +
                             lr.result.error).c_str());
        if (lr.result.ok)
            CHECK(lr.spirv_ir.find("@aurora.texture_sample_dref_lod(") !=
                      std::string::npos &&
                  lr.result.listing.find("TXL") != std::string::npos,
                  "dref dynamic Lod 2D emits native compare TXL");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 90;
        o.dref = true;
        o.dim = 1;
        o.arrayed = true;
        o.coord_comps = 3;
        o.mask = 0x2u;
        o.lod_bits = 0x3f800000u;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("dref explicit Lod 1 2D-array: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find(
                      "@aurora.texture_sample_dref_lod_array") !=
                      std::string::npos,
                  "2D-array dref nonzero Lod emits native compare TXL");
            CHECK(lr.result.listing.find("TXL") != std::string::npos &&
                      lr.result.listing.find("TEX.GRAD") ==
                          std::string::npos,
                  "2D-array dref nonzero Lod lowers to TXL");
        }
    }
    {
        ImageFixtureOpts o;
        o.opcode = 90;
        o.dref = true;
        o.dim = 2;  // 3D volume
        o.coord_comps = 3;
        o.mask = 0x2u;
        o.lod_bits = 0x3f800000u;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("dref explicit Lod 1 3D: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find(
                      "@aurora.texture_sample_dref_lod_3d") !=
                      std::string::npos,
                  "3D dref nonzero Lod emits native compare TXL");
            CHECK(lr.result.listing.find("TXL") != std::string::npos &&
                      lr.result.listing.find("TEX.GRAD") ==
                          std::string::npos,
                  "3D dref nonzero Lod lowers to TXL");
        }
    }
    {
        ImageFixtureOpts o;
        o.opcode = 90;
        o.dref = true;
        o.dim = 1;
        o.coord_comps = 2;
        o.mask = 0x2u | 0x80u;  // Lod | MinLod keeps synthesized path
        o.lod_bits = 0x3f800000u;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("dref explicit Lod + MinLod 2D: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("@aurora.texture_sample_dref_grad") !=
                      std::string::npos,
                  "2D dref explicit Lod + MinLod keeps compare TEX.GRAD");
        }
    }
    // Cube/CubeArray explicit Lod Dref sampling reuses the bounded compare
    // TEX.CUBE encoding (opcode 9, reference in rc) with per-level
    // synthesized gradients; constant Lod 0 keeps the legacy TEX path.
    {
        ImageFixtureOpts o;
        o.opcode = 90;  // OpImageSampleDrefExplicitLod
        o.dref = true;
        o.dim = 3;  // Cube
        o.coord_comps = 3;
        o.mask = 0x2u;  // Lod
        o.lod_bits = 0x3f800000u;  // 1.0f
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("cube dref explicit Lod 1: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find(
                      "@aurora.texture_sample_dref_grad_cube") !=
                      std::string::npos,
                  "cube dref nonzero Lod emits compare TEX.CUBE intrinsic");
            CHECK(lr.result.listing.find("TEX.CUBE") != std::string::npos,
                  "cube dref nonzero Lod lowers to TEX.CUBE");
            CHECK(lr.result.listing.find("FDIV") == std::string::npos,
                  "cube dref synthesized LOD avoids RTL-absent FDIV");
        }
    }
    {
        ImageFixtureOpts o;
        o.opcode = 90;
        o.dref = true;
        o.dim = 3;
        o.arrayed = true;
        o.coord_comps = 4;
        o.mask = 0x2u;
        o.lod_bits = 0x3f800000u;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("cube array dref explicit Lod 1: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find(
                      "@aurora.texture_sample_dref_grad_cube_array") !=
                      std::string::npos,
                  "cube-array dref nonzero Lod emits compare TEX.CUBE");
            CHECK(lr.result.listing.find("TEX.CUBE") != std::string::npos,
                  "cube-array dref nonzero Lod lowers to TEX.CUBE");
            CHECK(lr.spirv_ir.find("@aurora.texture_layers") !=
                      std::string::npos,
                  "cube-array dref clamps the cube index from layer count");
        }
    }
    {
        ImageFixtureOpts o;
        o.opcode = 90;
        o.dref = true;
        o.dim = 3;
        o.coord_comps = 3;
        o.mask = 0x2u;
        o.dynamic_lod = true;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("cube dref dynamic Lod: " +
                             lr.result.error).c_str());
        if (lr.result.ok)
            CHECK(lr.spirv_ir.find(
                      "@aurora.texture_sample_dref_grad_cube") !=
                      std::string::npos,
                  "cube dref dynamic Lod emits compare TEX.CUBE");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 90;
        o.dref = true;
        o.dim = 3;
        o.arrayed = true;
        o.coord_comps = 4;
        o.mask = 0x2u;
        o.dynamic_lod = true;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("cube array dref dynamic Lod: " +
                             lr.result.error).c_str());
        if (lr.result.ok)
            CHECK(lr.spirv_ir.find(
                      "@aurora.texture_sample_dref_grad_cube_array") !=
                      std::string::npos,
                  "cube-array dref dynamic Lod emits compare TEX.CUBE");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 90;
        o.dref = true;
        o.dim = 3;
        o.coord_comps = 3;
        o.mask = 0x2u;
        o.lod_bits = 0u;  // constant +0 Lod keeps the legacy TEX encoding
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("cube dref explicit Lod 0: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.spirv_ir.find("@aurora.texture_sample_dref_cube") !=
                      std::string::npos,
                  "cube dref Lod 0 keeps legacy TEX intrinsic");
            CHECK(lr.result.listing.find("TEX.CUBE") == std::string::npos,
                  "cube dref Lod 0 does not emit TEX.CUBE");
        }
    }
    {
        ImageFixtureOpts o;
        o.opcode = 90;
        o.dref = true;
        o.dim = 3;
        o.coord_comps = 3;
        o.mask = 0x2u | 0x80u;  // Lod | MinLod
        o.lod_bits = 0x3f800000u;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("cube dref explicit Lod + MinLod: " +
                             lr.result.error).c_str());
        if (lr.result.ok) {
            CHECK(lr.result.uses_min_lod,
                  "cube dref explicit Lod + MinLod records metadata");
            CHECK(lr.spirv_ir.find(
                      "@aurora.texture_sample_dref_grad_cube") !=
                      std::string::npos,
                  "cube dref explicit Lod + MinLod uses TEX.CUBE path");
        }
    }
    // Arrayed sampling clamps the normalized layer coordinate to [0, N-1]
    // before calling the TMU (whose raw layer conversion still faults on
    // out-of-range descriptor coordinates).
    {
        ImageFixtureOpts o;
        o.opcode = 87;
        o.dim = 1;
        o.arrayed = true;
        o.coord_comps = 3;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(lr.result.ok, ("arrayed layer clamp compile: " +
                             lr.result.error).c_str());
        if (lr.result.ok)
            CHECK(lr.spirv_ir.find("@aurora.texture_layers") !=
                      std::string::npos,
                  "arrayed sampling queries and clamps the layer count");
    }

    // Loud negative matrix.
    {
        ImageFixtureOpts o;
        o.opcode = 90;  // explicit Lod Dref on cube + ConstOffset
        o.dref = true;
        o.dim = 3;
        o.coord_comps = 3;
        o.mask = 0x2u | 0x8u;
        o.lod_bits = 0x3f800000u;
        o.offset_comps = 2;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("Cube") != std::string::npos,
              "cube explicit nonzero Lod Dref + offset rejected loudly");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 90;  // explicit Lod Dref on cube + Sample operand
        o.dref = true;
        o.dim = 3;
        o.coord_comps = 3;
        o.mask = 0x2u | 0x40u;
        o.lod_bits = 0x3f800000u;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("Sample") != std::string::npos,
              "cube explicit Lod Dref + Sample operand rejected loudly");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 94;  // OpImageSampleProjDrefExplicitLod on cube array
        o.dref = true;
        o.dim = 3;
        o.arrayed = true;
        o.coord_comps = 4;
        o.mask = 0x2u;
        o.lod_bits = 0x3f800000u;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("Arrayed/Cube") != std::string::npos,
              "cube-array explicit Lod Dref projection rejected loudly");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 87;
        o.dim = 1;
        o.coord_comps = 2;
        o.mask = 0x20u;  // ConstOffsets
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("ConstOffsets") != std::string::npos,
              "ConstOffsets rejected explicitly");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 87;
        o.dim = 3;  // Cube
        o.coord_comps = 3;
        o.mask = 0x8u;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("Cube") != std::string::npos,
              "cube ConstOffset rejected loudly");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 87;
        o.dim = 1;
        o.coord_comps = 2;
        o.mask = 0x8u;
        o.offset_comps = 3;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("Offset must have 2") !=
                      std::string::npos,
              "2D offset component-count mismatch rejected");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 91;
        o.dim = 1;
        o.coord_comps = 2;  // missing q component
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("coordinate") != std::string::npos,
              "projected sample without q rejected");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 91;
        o.dim = 1;
        o.arrayed = true;
        o.coord_comps = 4;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("Arrayed/Cube") != std::string::npos,
              "arrayed projection rejected per SPIR-V rules");
    }
    {
        ImageFixtureOpts o;
        o.opcode = 91;
        o.dim = 3;  // Cube
        o.coord_comps = 3;
        auto lr = llvm_compile_blob(make_image_sample_fixture(o));
        CHECK(!lr.result.ok &&
                  lr.result.error.find("Arrayed/Cube") != std::string::npos,
              "cube projection rejected per SPIR-V rules");
    }
    // Compare TXL RefBackend execution: native compare TXL for 2D, 2D-array
    // and 3D volume descriptors, plus loud rejection of the unsupported cube
    // raw compare+TXL encoding (cube uses TEX.CUBE).
    {
        auto run_dref_lod =
            [&](const aurora::CompileResult& cr,
                const std::vector<uint8_t>& img, uint32_t width,
                uint32_t height, uint32_t pitch, uint32_t format,
                uint32_t mips, uint32_t layers, uint32_t extra_flags,
                const float coords[3], bool has_dynamic_lod,
                uint32_t lod_bits, float* out_val,
                std::string* fault_msg) -> bool {
            aurora::Memory mem;
            std::string err;
            const uint64_t img_addr = mem.allocate(img.size(), 16, &err);
            const uint32_t in_stride = cr.graphics.input_stride;
            const uint32_t out_stride = cr.graphics.output_stride;
            const uint64_t in_addr = mem.allocate(in_stride, 16, &err);
            const uint64_t out_addr = mem.allocate(out_stride, 16, &err);
            if (!img_addr || !in_addr || !out_addr) return false;
            if (!mem.write(img_addr, img.data(), img.size(), &err))
                return false;
            std::vector<uint8_t> in_bytes(in_stride, 0);
            for (uint32_t c = 0; c < 3; ++c)
                std::memcpy(in_bytes.data() + 32 + c * 4, &coords[c], 4);
            if (has_dynamic_lod)
                std::memcpy(in_bytes.data() + 48, &lod_bits, 4);
            if (!mem.write(in_addr, in_bytes.data(), in_bytes.size(), &err))
                return false;
            std::vector<uint8_t> out_zero(out_stride, 0);
            if (!mem.write(out_addr, out_zero.data(), out_zero.size(), &err))
                return false;
            aurora::Kernel k;
            k.code = cr.code;
            k.entry_pc = cr.entry_pc[0];
            k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            k.smem_bytes = cr.smem_bytes;
            k.num_gprs = cr.num_gprs;
            k.launch.grid[0] = k.launch.grid[1] = k.launch.grid[2] = 1;
            k.launch.block[0] = 1;
            k.launch.block[1] = k.launch.block[2] = 1;
            put_u64(k.constants, aurora::abi::GRAPHICS_IN_BASE, in_addr);
            put_u32(k.constants, aurora::abi::GRAPHICS_IN_STRIDE, in_stride);
            put_u64(k.constants, aurora::abi::GRAPHICS_OUT_BASE, out_addr);
            put_u32(k.constants, aurora::abi::GRAPHICS_OUT_STRIDE,
                    out_stride);
            put_u32(k.constants, aurora::abi::GRAPHICS_INVOCATION_COUNT, 1);
            put_u32(k.constants, aurora::abi::GRAPHICS_VERTEX_INDEX_BASE, 0);
            for (const auto& b : cr.bindings) {
                if (b.kind != aurora::BindingSlot::Kind::SampledImage)
                    continue;
                put_u64(k.constants, b.const_bank_offset, img_addr);
                put_u64(k.constants, b.const_bank_offset + 8, img.size());
                const uint32_t td =
                    aurora::abi::texture_descriptor_offset(b.const_bank_offset);
                put_u64(k.constants, td + aurora::abi::TEXTURE_TEXEL_BASE,
                        img_addr);
                put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH, width);
                put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT, height);
                put_u32(k.constants, td + aurora::abi::TEXTURE_ROW_PITCH,
                        pitch);
                put_u32(k.constants, td + aurora::abi::TEXTURE_FILTER,
                        (extra_flags & 0x80000000u) ? 1u : 0u);
                put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_U, 0);
                put_u32(k.constants, td + aurora::abi::TEXTURE_ADDRESS_V, 0);
                put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT, format);
                put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_COUNT,
                        mips | (layers << 16));
                put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_STRIDE, 0);
                const uint32_t flags =
                    (extra_flags & 0x7fffffffu) |
                    aurora::abi::TEXTURE_FLAG_COMPARE |
                    (3u << aurora::abi::TEXTURE_COMPARE_OP_SHIFT) |
                    (15u << 23);
                put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS, flags);
            }
            const aurora::DispatchResult r =
                aurora::make_ref_backend()->dispatch(k, mem);
            if (!r.ok) {
                if (fault_msg) *fault_msg = r.fault.message;
                return false;
            }
            uint8_t out4[4] = {0, 0, 0, 0};
            if (!mem.read(out_addr, out4, 4, &err)) return false;
            std::memcpy(out_val, out4, 4);
            return true;
        };
        auto fbits_of = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return b;
        };
        // 2D constant Lod 1.0: uniform mip depths (mip0=40 fail, mip1=140
        // pass, mip2=240 pass against ref 0.5, LEQUAL).
        {
            ImageFixtureOpts o;
            o.opcode = 90;
            o.dref = true;
            o.dim = 1;
            o.coord_comps = 2;
            o.mask = 0x2u;
            o.lod_bits = 0x3f800000u;  // 1.0f
            auto lr = llvm_compile_blob(make_image_sample_fixture(o));
            CHECK(lr.result.ok, ("2D dref TXL exec compile: " +
                                 lr.result.error).c_str());
            if (lr.result.ok) {
                std::vector<uint8_t> img(21, 0);
                std::memset(img.data() + 0, 40, 16);
                std::memset(img.data() + 16, 140, 4);
                img[20] = 240;
                float coords[3] = {0.5f, 0.5f, 0.0f};
                float got = 0.0f;
                std::string msg;
                const bool ran = run_dref_lod(
                    lr.result, img, 4, 4, 4,
                    aurora::abi::TEXTURE_FORMAT_R8_UNORM, 3, 0, 0,
                    coords, false, 0, &got, &msg);
                CHECK(ran, ("2D compare TXL RefBackend run: " + msg).c_str());
                CHECK(ran && got == 1.0f,
                      "2D compare TXL explicit Lod 1 selects pass mip");
            }
        }
        // 2D dynamic Lod: negative/NaN clamp to mip 0 (fail), large clamps to
        // last mip (pass); linear PCF uniform mip still pass.
        {
            ImageFixtureOpts o;
            o.opcode = 90;
            o.dref = true;
            o.dim = 1;
            o.coord_comps = 2;
            o.mask = 0x2u;
            o.dynamic_lod = true;
            auto lr = llvm_compile_blob(make_image_sample_fixture(o));
            CHECK(lr.result.ok, ("2D dref dynamic TXL exec compile: " +
                                 lr.result.error).c_str());
            if (lr.result.ok) {
                std::vector<uint8_t> img(21, 0);
                std::memset(img.data() + 0, 40, 16);
                std::memset(img.data() + 16, 140, 4);
                img[20] = 240;
                float coords[3] = {0.5f, 0.5f, 0.0f};
                const struct { uint32_t bits; float want; const char* what; } cases[] = {
                    {fbits_of(-2.0f), 0.0f, "negative Lod clamps to mip 0"},
                    {0x7fc00000u, 0.0f, "NaN Lod clamps to mip 0"},
                    {fbits_of(2.0f), 1.0f, "explicit Lod 2 selects last mip"},
                    {fbits_of(40.0f), 1.0f, "large Lod clamps to last mip"}};
                for (const auto& c : cases) {
                    float got = -1.0f;
                    std::string msg;
                    const bool ran = run_dref_lod(
                        lr.result, img, 4, 4, 4,
                        aurora::abi::TEXTURE_FORMAT_R8_UNORM, 3, 0, 0,
                        coords, true, c.bits, &got, &msg);
                    CHECK(ran, ("2D compare dynamic Lod run: " + msg).c_str());
                    CHECK(ran && got == c.want,
                          ("2D compare TXL " + std::string(c.what)).c_str());
                }
                // Linear 2x2 PCF blend: pass bits 0,255,255,255 average to
                // 191/255 against ref 0.5 at u=v=0.25 (half-texel weights).
                std::vector<uint8_t> pcf(16, 0);
                pcf[0] = 10;   // (0,0) fail
                pcf[1] = 255;  // (1,0) pass
                pcf[4] = 255;  // (0,1) pass
                pcf[5] = 255;  // (1,1) pass
                float pcoords[3] = {0.25f, 0.25f, 0.0f};
                float got = -1.0f;
                std::string msg;
                const bool ran = run_dref_lod(
                    lr.result, pcf, 4, 4, 4,
                    aurora::abi::TEXTURE_FORMAT_R8_UNORM, 1, 0,
                    0x80000000u, pcoords, true, 0, &got, &msg);
                CHECK(ran, ("2D compare TXL linear PCF run: " + msg).c_str());
                CHECK(ran && std::fabs(got - 191.0f / 255.0f) <= 1e-6f,
                      "2D compare TXL linear 2x2 PCF exact blend");
            }
        }
        // 2D-array compare TXL: layer 1 pass, layer 0 fail (uniform depths).
        {
            ImageFixtureOpts o;
            o.opcode = 90;
            o.dref = true;
            o.dim = 1;
            o.arrayed = true;
            o.coord_comps = 3;
            o.mask = 0x2u;
            o.lod_bits = 0x3f800000u;
            auto lr = llvm_compile_blob(make_image_sample_fixture(o));
            CHECK(lr.result.ok, ("2D-array dref TXL exec compile: " +
                                 lr.result.error).c_str());
            if (lr.result.ok) {
                std::vector<uint8_t> img(32, 0);
                std::memset(img.data(), 10, 16);
                std::memset(img.data() + 16, 240, 16);
                for (int layer = 0; layer < 2; ++layer) {
                    float coords[3] = {0.5f, 0.5f, static_cast<float>(layer)};
                    float got = -1.0f;
                    std::string msg;
                    const bool ran = run_dref_lod(
                        lr.result, img, 4, 4, 4,
                        aurora::abi::TEXTURE_FORMAT_R8_UNORM, 1, 2,
                        aurora::abi::TEXTURE_FLAG_ARRAYED, coords, false, 0,
                        &got, &msg);
                    CHECK(ran, ("2D-array compare TXL run: " + msg).c_str());
                    CHECK(ran && got == (layer == 1 ? 1.0f : 0.0f),
                          "2D-array compare TXL layer selection exact");
                }
            }
        }
        // 3D volume compare TXL: slice 1 pass, slice 0 fail at W=0.75/0.25.
        {
            ImageFixtureOpts o;
            o.opcode = 90;
            o.dref = true;
            o.dim = 2;
            o.coord_comps = 3;
            o.mask = 0x2u;
            o.lod_bits = 0x3f800000u;
            auto lr = llvm_compile_blob(make_image_sample_fixture(o));
            CHECK(lr.result.ok, ("3D dref TXL exec compile: " +
                                 lr.result.error).c_str());
            if (lr.result.ok) {
                std::vector<uint8_t> img(32, 0);
                std::memset(img.data(), 10, 16);
                std::memset(img.data() + 16, 240, 16);
                for (int z = 0; z < 2; ++z) {
                    float coords[3] = {0.5f, 0.5f,
                                       z == 0 ? 0.25f : 0.75f};
                    float got = -1.0f;
                    std::string msg;
                    const bool ran = run_dref_lod(
                        lr.result, img, 4, 4, 4,
                        aurora::abi::TEXTURE_FORMAT_R8_UNORM, 1, 2,
                        aurora::abi::TEXTURE_FLAG_VOLUME, coords, false, 0,
                        &got, &msg);
                    CHECK(ran, ("3D compare TXL run: " + msg).c_str());
                    CHECK(ran && got == (z == 1 ? 1.0f : 0.0f),
                          "3D volume compare TXL W slice exact");
                }
            }
        }
        // Raw cube depth compare TXL remains a loud RefBackend reject.
        {
            using namespace aurora::aisa;
            Builder b;
            b.emit(make_mov_imm(24, 0));
            b.emit(make_mov_imm(25, 0));
            b.emit(make_mov_imm(26, 0));
            b.emit(make_mov_imm(27, 0));
            b.emit(make_mov_imm(3, 0x900));
            b.emit(make_tex(tex::TXL, 28, 24, 3, TYP_F32));
            b.emit(make_exit());
            std::string berr;
            CHECK(b.finish(&berr), ("raw cube compare TXL assemble: " +
                                    berr).c_str());
            if (berr.empty()) {
                aurora::Memory mem;
                std::string err;
                const uint64_t img = mem.allocate(16, 16, &err);
                std::vector<uint8_t> d8(16, 0);
                if (img) mem.write(img, d8.data(), d8.size(), &err);
                aurora::Kernel k;
                k.code = b.words();
                k.entry_pc = 0;
                k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                k.smem_bytes = 0;
                k.num_gprs = 32;
                k.launch.grid[0] = k.launch.grid[1] = k.launch.grid[2] = 1;
                k.launch.block[0] = k.launch.block[1] =
                    k.launch.block[2] = 1;
                const uint32_t td = aurora::abi::TEXTURE_DESCRIPTOR_TABLE;
                put_u64(k.constants, td + aurora::abi::TEXTURE_TEXEL_BASE,
                        img);
                put_u32(k.constants, td + aurora::abi::TEXTURE_WIDTH, 4);
                put_u32(k.constants, td + aurora::abi::TEXTURE_HEIGHT, 4);
                put_u32(k.constants, td + aurora::abi::TEXTURE_ROW_PITCH, 4);
                put_u32(k.constants, td + aurora::abi::TEXTURE_FORMAT,
                        aurora::abi::TEXTURE_FORMAT_R8_UNORM);
                put_u32(k.constants, td + aurora::abi::TEXTURE_MIP_COUNT,
                        1 | (6u << 16));
                put_u32(k.constants, td + aurora::abi::TEXTURE_FLAGS,
                        aurora::abi::TEXTURE_FLAG_CUBE |
                            aurora::abi::TEXTURE_FLAG_COMPARE |
                            (3u << aurora::abi::TEXTURE_COMPARE_OP_SHIFT) |
                            (15u << 23));
                const aurora::DispatchResult r =
                    aurora::make_ref_backend()->dispatch(k, mem);
                CHECK(!r.ok &&
                          r.fault.message.find("TEX.CUBE") !=
                              std::string::npos,
                      "RefBackend rejects cube compare+TXL loudly");
            }
        }
    }
    std::printf("  image offset/projection: positive/negative matrix ok\n");
}

// Minimal SPIR-V module for scalar float32 atomic opcodes on a single
// storage-buffer float slot.  op: 227 load, 228 store, 229 exchange,
// 6035 FAddEXT, 5614 FMinEXT, 5615 FMaxEXT.  variant 0 = scalar f32,
// 1 = vec2 f32 result type, 2 = f16 result type; extra_cap injects an
// additional capability declaration for rejection tests.
std::vector<uint8_t> atomic_float_spirv(uint16_t op, uint32_t initbits,
                                        uint32_t argbits, bool add_cap,
                                        bool minmax_cap, int variant = 0,
                                        uint32_t extra_cap = 0) {
    (void)initbits;
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t opc, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | opc);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 64u, 0u};
    ins(17, {1});  // Shader
    if (add_cap) ins(17, {6033});
    if (minmax_cap) ins(17, {5612});
    if (variant == 2) ins(17, {9});  // Float16
    if (extra_cap) ins(17, {extra_cap});
    ins(14, {0, 1});
    ins(15, {5, 16, 0x6e69616du, 0u, 14});
    ins(16, {16, 17, 1, 1, 1});
    ins(71, {8, 2});  // Block
    ins(72, {8, 0, 35, 0});
    ins(72, {8, 1, 35, 4});
    ins(71, {14, 34, 0});
    ins(71, {14, 33, 0});
    ins(19, {1});
    ins(33, {2, 1});
    ins(21, {3, 32, 0});
    ins(21, {4, 32, 1});
    ins(22, {5, 32});
    ins(30, {8, 5, 5});
    ins(32, {9, 12, 8});
    ins(32, {10, 12, 5});
    ins(43, {3, 11, 0});
    ins(43, {3, 12, 1});
    ins(43, {4, 13, 0});
    ins(43, {4, 14, 0});
    ins(43, {3, 15, 1});
    ins(43, {3, 18, 0});
    ins(43, {5, 17, argbits});
    uint32_t result_ty = 5;
    if (variant == 1) {
        ins(23, {30, 5, 2});
        result_ty = 30;
    } else if (variant == 2) {
        ins(22, {30, 16});
        result_ty = 30;
    }
    ins(59, {9, 14, 12});
    ins(54, {1, 16, 0, 2});
    ins(248, {20});
    ins(65, {10, 21, 14, 13});
    ins(65, {10, 22, 14, 15});
    if (op == 227) {
        ins(227, {result_ty, 23, 21, 15, 18});
        ins(62, {22, 23});
    } else if (op == 228) {
        ins(61, {5, 23, 21});
        ins(228, {22, 15, 18, 23});
    } else {
        ins(op, {result_ty, 23, 21, 15, 18, 17});
        ins(62, {22, 23});
    }
    ins(253, {});
    ins(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

bool run_atomic_float_case(uint16_t op, uint32_t initbits, uint32_t argbits,
                           uint32_t expect0, uint32_t expect1,
                           const char* label, bool add_cap, bool minmax_cap) {
    const std::vector<uint8_t> blob =
        atomic_float_spirv(op, initbits, argbits, add_cap, minmax_cap);
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(lr.result.ok, (std::string(label) + ": " + lr.result.error).c_str());
    if (!lr.result.ok) return false;
    aurora::Memory mem;
    std::string err;
    const uint64_t buf = mem.allocate(64, 16, &err);
    uint32_t init[2] = {initbits, 0};
    CHECK(mem.write(buf, init, sizeof init, &err), label);
    aurora::Kernel k = make_kernel(lr.result, 1, {{{0, 0}, buf}}, {});
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, (std::string(label) + ": " + r.fault.message).c_str());
    if (!r.ok) return false;
    uint32_t got[2] = {0, 0};
    CHECK(mem.read(buf, got, sizeof got, &err), label);
    CHECK(got[0] == expect0 && got[1] == expect1, label);
    const bool plain = op == 227 || op == 228 || op == 229;
    CHECK(lr.result.uses_float32_buffer_atomics == plain &&
              lr.result.uses_float32_buffer_atomic_add ==
                  (op == 6035) &&
              lr.result.uses_float32_buffer_atomic_minmax ==
                  (op == 5614 || op == 5615),
          (std::string(label) + " feature metadata").c_str());
    return got[0] == expect0 && got[1] == expect1;
}

void test_atomic_float() {
    auto bits = [](float f) {
        uint32_t b = 0;
        std::memcpy(&b, &f, 4);
        return b;
    };
    run_atomic_float_case(229, bits(1.5f), bits(2.25f), bits(2.25f),
                          bits(1.5f), "OpAtomicExchange float exchange",
                          false, false);
    run_atomic_float_case(227, bits(1.5f), 0, bits(1.5f), bits(1.5f),
                          "OpAtomicLoad float load", false, false);
    run_atomic_float_case(228, bits(1.5f), 0, bits(1.5f), bits(1.5f),
                          "OpAtomicStore float store", false, false);
    run_atomic_float_case(6035, bits(1.5f), bits(2.25f), bits(3.75f),
                          bits(1.5f), "OpAtomicFAddEXT float add", true,
                          false);
    run_atomic_float_case(5614, bits(1.5f), bits(-2.0f), bits(-2.0f),
                          bits(1.5f), "OpAtomicFMinEXT float min", false,
                          true);
    run_atomic_float_case(5615, bits(1.5f), bits(-2.0f), bits(1.5f),
                          bits(1.5f), "OpAtomicFMaxEXT float max", false,
                          true);
    // Signed-zero and NaN contract of min/max: IEEE minimumNumber/
    // maximumNumber matching the AISA FPU FMIN/FMAX semantics.
    run_atomic_float_case(5614, 0x00000000u, 0x80000000u, 0x80000000u,
                          0x00000000u, "OpAtomicFMinEXT +0/-0", false, true);
    run_atomic_float_case(5615, 0x80000000u, 0x00000000u, 0x00000000u,
                          0x80000000u, "OpAtomicFMaxEXT -0/+0", false, true);
    run_atomic_float_case(5614, 0x7fc00001u, bits(2.0f), bits(2.0f),
                          0x7fc00001u, "OpAtomicFMinEXT NaN old", false,
                          true);
    run_atomic_float_case(5615, bits(2.0f), 0x7fc00001u, bits(2.0f),
                          bits(2.0f), "OpAtomicFMaxEXT NaN value", false,
                          true);
    // Missing capability declarations are rejected loudly.
    {
        const std::vector<uint8_t> blob =
            atomic_float_spirv(6035, bits(1.5f), bits(2.25f), false, false);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!lr.result.ok, "OpAtomicFAddEXT requires AtomicFloat32AddEXT");
        CHECK(lr.result.error.find("AtomicFloat32AddEXT") !=
                  std::string::npos,
              "missing AtomicFloat32AddEXT diagnostic");
    }
    {
        const std::vector<uint8_t> blob =
            atomic_float_spirv(5614, bits(1.5f), bits(2.0f), false, false);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!lr.result.ok,
              "OpAtomicFMinEXT requires AtomicFloat32MinMaxEXT");
        CHECK(lr.result.error.find("AtomicFloat32MinMaxEXT") !=
                  std::string::npos,
              "missing AtomicFloat32MinMaxEXT diagnostic");
    }
    // Float16/float64/vector forms are rejected loudly.
    {
        const std::vector<uint8_t> blob =
            atomic_float_spirv(6035, bits(1.5f), bits(2.25f), true, false, 1);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!lr.result.ok, "vector float atomic rejected loudly");
        CHECK(lr.result.error.find("vector floating-point atomics") !=
                  std::string::npos,
              "vector float atomic diagnostic");
    }
    {
        const std::vector<uint8_t> blob =
            atomic_float_spirv(6035, bits(1.5f), bits(2.25f), true, false, 2);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!lr.result.ok, "float16 atomic rejected loudly");
        CHECK(lr.result.error.find("float16") != std::string::npos,
              "float16 atomic diagnostic");
    }
    // Unsupported float64/float16 atomic capabilities/extensions fail loudly.
    for (uint32_t cap : {6034u, 5613u, 6095u, 5404u}) {
        const std::vector<uint8_t> blob = atomic_float_spirv(
            229, bits(1.5f), bits(2.0f), false, false, 0, cap);
        aurora::LlvmCompileResult lr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!lr.result.ok,
              ("unsupported float atomic capability " + std::to_string(cap) +
               " rejected")
                  .c_str());
        CHECK(lr.result.error.find("is not supported") != std::string::npos,
              "unsupported float capability diagnostic");
    }
    // Full scalar f32 shader metadata + existing AISA instruction lowering.
    {
        const std::vector<uint8_t> blob =
            read_file(shader("atomic_float.spv"));
        CHECK(!blob.empty(), "atomic_float.spv present");
        if (!blob.empty()) {
            aurora::LlvmCompileResult lr =
                aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
            CHECK(lr.result.ok,
                  ("atomic_float compile: " + lr.result.error).c_str());
            if (lr.result.ok) {
                CHECK(lr.result.bindings.size() == 3 &&
                          lr.result.bindings[2].storage_format ==
                              aurora::BindingSlot::StorageFormat::R32Sfloat,
                      "atomic_float records R32_SFLOAT image binding");
                CHECK(lr.result.uses_float32_buffer_atomics &&
                          lr.result.uses_float32_buffer_atomic_add &&
                          lr.result.uses_float32_buffer_atomic_minmax &&
                          lr.result.uses_float32_shared_atomics &&
                          lr.result.uses_float32_shared_atomic_add &&
                          lr.result.uses_float32_shared_atomic_minmax &&
                          lr.result.uses_float32_image_atomics &&
                          lr.result.uses_float32_image_atomic_add &&
                          lr.result.uses_float32_image_atomic_minmax,
                      "atomic_float records all used float32 feature bits");
                CHECK(lr.result.listing.find("ATOM.CAS.U32") !=
                          std::string::npos &&
                          lr.result.listing.find("ATOM.EXCH.U32") !=
                              std::string::npos &&
                          lr.result.listing.find("FADD") !=
                              std::string::npos &&
                          lr.result.listing.find("FMIN") !=
                              std::string::npos &&
                          lr.result.listing.find("FMAX") !=
                              std::string::npos,
                      "atomic_float lowers to ATOM CAS/EXCH + FPU");
            }
        }
    }
    std::printf("  atomic_float: CAS loop/load/store/exchange + IEEE min/max "
                "+ negatives ok\n");
}


// SPV_EXT_shader_stencil_export: LLVM pipeline metadata/lowering and loud
// negative matrix for malformed/unsupported FragStencilRefEXT forms.
void test_shader_stencil_export() {
    using aurora_spirv13_test::StencilExportOptions;
    using aurora_spirv13_test::stencil_export_module;
    const std::vector<uint8_t> valid = stencil_export_module();
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(valid.data(), valid.size(), {});
    CHECK(lr.result.ok,
          ("stencil export LLVM: " + lr.result.error).c_str());
    CHECK(lr.result.ok && lr.result.uses_shader_stencil_export &&
              lr.result.uses_shader_stencil_export_extension &&
              lr.result.graphics.has_stencil_ref &&
              lr.result.graphics.stage == aurora::GraphicsInfo::Fragment &&
              lr.result.graphics.stencil_ref_offset % 16 == 0 &&
              lr.result.graphics.output_stride ==
                  lr.result.graphics.stencil_ref_offset + 16,
          "stencil export LLVM metadata and slot layout");
    for (uint32_t width : {16u, 64u}) {
        StencilExportOptions o;
        o.width = width;
        o.ref_value = width == 16 ? 0x5Au : 0x12345678A5ull;
        o.with_color = false;
        const std::vector<uint8_t> blob = stencil_export_module(o);
        aurora::LlvmCompileResult wr =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(wr.result.ok,
              ("stencil export width " + std::to_string(width) + " LLVM: " +
               wr.result.error)
                  .c_str());
        CHECK(wr.result.ok && wr.result.graphics.has_stencil_ref &&
                  wr.result.uses_shader_stencil_export,
              "stencil export LLVM width metadata");
    }
    auto check_bad = [&](const StencilExportOptions& o, const char* needle,
                         const char* label) {
        const std::vector<uint8_t> blob = stencil_export_module(o);
        aurora::LlvmCompileResult r =
            aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
        CHECK(!r.result.ok, label);
        if (!r.result.ok)
            CHECK(r.result.error.find(needle) != std::string::npos,
                  (std::string(label) + ": " + r.result.error).c_str());
    };
    {
        StencilExportOptions o;
        o.with_capability = false;
        check_bad(o, "StencilExportEXT", "missing capability rejected");
    }
    {
        StencilExportOptions o;
        o.with_extension = false;
        check_bad(o, "SPV_EXT_shader_stencil_export",
                  "missing extension rejected");
    }
    {
        StencilExportOptions o;
        o.with_mode = false;
        check_bad(o, "StencilRefReplacingEXT",
                  "missing StencilRefReplacingEXT rejected");
    }
    {
        StencilExportOptions o;
        o.execution_model = 0u;
        o.with_mode = false;
        o.with_color = false;
        o.write_ref = false;
        check_bad(o, "Fragment execution model",
                  "wrong-stage FragStencilRefEXT rejected");
    }
    {
        StencilExportOptions o;
        o.type_kind = 1;
        o.with_color = false;
        o.write_ref = false;
        check_bad(o, "scalar integer",
                  "float FragStencilRefEXT rejected");
    }
    {
        StencilExportOptions o;
        o.branch_partial_write = true;
        check_bad(o, "every non-helper execution path",
                  "partial write path rejected");
    }
    std::printf("  shader_stencil_export: LLVM metadata/lowering and "
                "negatives ok\n");
}

int main() {
    const std::string opt = [] {
        std::string p;
        std::string e;
        return aurora::llvm_opt_available(&p, &e) ? p : std::string();
    }();
    if (opt.empty()) {
        std::fprintf(stderr,
                     "SKIP: no LLVM opt found (run "
                     "sw/vulkan/scripts/fetch-llvm.sh)\n");
        return 77;
    }
    std::printf("LLVM compiler test (opt: %s)\n", opt.c_str());
    test_vecadd();
    test_saxpy();
    test_divergence();
    test_divergent_phi();
    test_divergent_early_return();
    test_guard_loop();
    test_shared_memory();
    test_glsl_std450();
    test_switch();
    test_nonuniform_switch();
    test_matrices();
    test_helper_functions();
    test_spec_constants();
    test_matrix_graphics();
    test_fragment_builtins_compiler();
    test_llm();
    test_graphics();
    test_textures();
    test_array_textures();
    test_1d_textures();
    test_1d_storage_images();
    test_integer_textures();
    test_image_gather();
    test_coopmat();
    test_diagnostics();
    test_atomics();
    test_atomic64_breadth();
    test_smod32();
    test_i1_phi();
    test_atomic_isub();
    test_atomic_load_store_extra();
    test_atomic_float();
    test_int16_breadth();
    test_storage16_type_ext();
    test_storage16_switch_phi();
    test_storage16_u16_signed_compare();
    test_i64_alu();
    test_i64_memory();
    test_vec128_mem();
    test_i64_ops_breadth();
    test_i64_extended();
    test_i64_graphics();
    test_subgroups();
    test_subgroup_extended16();
    test_subgroup_extended64();
    test_subgroup_f16();
    test_subgroup_rotate();
    test_subgroup_primitive_words();
    test_shader_expect_assume();
    test_shader_relaxed_extended_instruction();
    test_shader_replicated_composites();
    test_shader_float_controls2();
    test_shader_stencil_export();
    test_workgroup_memory_explicit_layout();
    test_sparse_layout();
    test_storage_images();
    test_texel_buffers();
    test_row_major_layout();
    test_shader_layout_features();
    test_workgroup_zero_initialize();
    test_demote_and_terminate();
    test_bda_llvm();
    test_bda_ptr_ops();
    test_variable_pointers_llvm();
    test_cache_policy_metadata();
    test_compute_pipeline_breadth();
    test_glsl_ops();
    test_glsl_vector_ops();
    test_glsl_vec_index();
    test_spirv_ops_breadth();
    test_primitive_id();
    test_clip_cull_distances();
    test_draw_parameters();
    test_image_queries_and_log2();
    test_image_offsets_and_projection();
    test_image_fetch_lod();
    test_fragment_outputs();
    test_half_matrix_pack_pressure();
    test_pressure_vector_store_scalarize();
    test_separate_samplers();
    test_sampler_array_pressure();
    test_stage_input_load_sink();
    test_store_consumed_load_pressure();
    test_i64_shift_pressure();
    test_subgroup_rotate_pressure();
    if (g_failures) {
        std::fprintf(stderr, "test_llvm_compiler: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_llvm_compiler: PASS\n");
    return 0;
}
