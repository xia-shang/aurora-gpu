// LLVM pipeline tests.
//
// Proves that every shader category the Vulkan stack ships compiles through
// SPIR-V -> LLVM IR -> opt -> AISA, that the pipeline artifacts are what the
// backend expects, and that vecadd/SAXPY execute with the CPU reference result.
// Category execution is also covered by test_compiler, test_coopmat and
// test_graphics.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "aurora/backend.hpp"
#include "aurora/compiler.hpp"
#include "aurora/compiler_llvm.hpp"
#include "aurora/aisa.hpp"
#include "../llvm/llvm_backend.hpp"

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

void test_graphics() {
    struct Case {
        const char* name;
        uint32_t stage;
        uint32_t in_stride;
        uint32_t out_stride;
        bool has_position;
    } cases[] = {
        {"triangle.vert.spv", aurora::GraphicsInfo::Vertex, 32, 32, true},
        {"triangle.frag.spv", aurora::GraphicsInfo::Fragment, 32, 16, false},
        {"cube.vert.spv", aurora::GraphicsInfo::Vertex, 32, 32, true},
        {"cube.frag.spv", aurora::GraphicsInfo::Fragment, 32, 16, false},
        {"depth_tri.vert.spv", aurora::GraphicsInfo::Vertex, 32, 32, true},
        {"depth_tri.frag.spv", aurora::GraphicsInfo::Fragment, 32, 16, false},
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
    std::printf("  graphics/LLVM: 6 vertex/fragment stages, staging ABI\n");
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

}  // namespace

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
    test_shared_memory();
    test_llm();
    test_graphics();
    test_textures();
    test_coopmat();
    test_diagnostics();
    test_sparse_layout();
    if (g_failures) {
        std::fprintf(stderr, "test_llvm_compiler: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_llvm_compiler: PASS\n");
    return 0;
}
