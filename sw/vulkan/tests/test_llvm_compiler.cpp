// LLVM bring-up compiler tests (G2).
//
// Compiles vecadd.spv through the LLVM path, checks the pipeline artifacts and
// metadata, executes the result on RefBackend, and compares the output with
// the hand-written compiler.  Exits 77 (CTest SKIP) when LLVM `opt` is absent.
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

// Runs vecadd with a=index, b=1000+index and returns the output buffer.
bool run_vecadd(const aurora::CompileResult& cr, std::vector<uint8_t>* result,
                uint64_t* instructions) {
    aurora::Memory mem;
    std::string err;
    const uint64_t a = mem.allocate(4096, 16, &err);
    const uint64_t b = mem.allocate(4096, 16, &err);
    const uint64_t c = mem.allocate(4096, 16, &err);
    if (!a || !b || !c) {
        std::fprintf(stderr, "FAIL: allocation: %s\n", err.c_str());
        return false;
    }
    std::vector<uint8_t> ha(4096), hb(4096);
    for (uint32_t i = 0; i < 1024; ++i) {
        const float fa = static_cast<float>(i);
        const float fb = 1000.0f + static_cast<float>(i);
        std::memcpy(ha.data() + 4 * i, &fa, 4);
        std::memcpy(hb.data() + 4 * i, &fb, 4);
    }
    if (!mem.write(a, ha.data(), ha.size(), &err) ||
        !mem.write(b, hb.data(), hb.size(), &err)) {
        std::fprintf(stderr, "FAIL: write: %s\n", err.c_str());
        return false;
    }
    std::vector<uint8_t> push(8);
    put_u32(push, 0, 1024);
    const float scale = 2.0f;
    std::memcpy(push.data() + 4, &scale, 4);
    std::map<std::pair<uint32_t, uint32_t>, uint64_t> addrs;
    addrs[{0, 0}] = a;
    addrs[{0, 1}] = b;
    addrs[{0, 2}] = c;
    aurora::Kernel k = make_kernel(cr, 16, addrs, push);
    auto backend = aurora::make_ref_backend();
    aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "FAIL: dispatch: %s\n", r.fault.message.c_str());
        return false;
    }
    *instructions = r.instructions;
    result->assign(4096, 0);
    if (!mem.read(c, result->data(), result->size(), &err)) {
        std::fprintf(stderr, "FAIL: read: %s\n", err.c_str());
        return false;
    }
    return true;
}

void maybe_dump(const char* name, const std::string& text) {
    const char* dir = std::getenv("AURORA_LLVM_DUMP_DIR");
    if (!dir || !dir[0]) return;
    const std::string path = std::string(dir) + "/" + name;
    std::ofstream f(path, std::ios::binary);
    f << text;
    std::printf("  wrote %s\n", path.c_str());
}

void test_vecadd() {
    const std::string spv = std::string(AURORA_SPV_DIR) + "/vecadd.spv";
    const std::vector<uint8_t> blob = read_file(spv);
    CHECK(!blob.empty(), "vecadd.spv read");
    if (blob.empty()) return;

    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("vecadd.before.ll", lr.spirv_ir);
    maybe_dump("vecadd.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, lr.result.error.c_str());
    if (!lr.result.ok) return;
    maybe_dump("vecadd.aisa.txt", lr.result.listing);

    CHECK(!lr.spirv_ir.empty(), "front-end emitted no IR");
    CHECK(lr.spirv_ir.find("@aurora.buffer") != std::string::npos,
          "pre-opt IR calls @aurora.buffer");
    CHECK(lr.spirv_ir.find("alloca i32") != std::string::npos,
          "pre-opt IR has the promotable alloca");
    CHECK(lr.optimized_ir.find("alloca") == std::string::npos,
          "LLVM mem2reg removed the alloca");
    CHECK(lr.optimized_ir.find("icmp ult") != std::string::npos,
          "optimized IR keeps the guard comparison");
    CHECK(!lr.opt_path.empty(), "opt path recorded");
    CHECK(lr.opt_passes.find("mem2reg") != std::string::npos,
          "optimization pipeline recorded");

    CHECK(lr.result.local_size[0] == 64 && lr.result.local_size[1] == 1 &&
              lr.result.local_size[2] == 1,
          "vecadd local size");
    CHECK(lr.result.bindings.size() == 3, "vecadd binding count");
    if (lr.result.bindings.size() == 3) {
        CHECK(lr.result.bindings[0].const_bank_offset == 0x100, "slot 0");
        CHECK(lr.result.bindings[1].const_bank_offset == 0x110, "slot 1");
        CHECK(lr.result.bindings[2].const_bank_offset == 0x120, "slot 2");
    }
    CHECK(!lr.result.code.empty(), "vecadd produced code");
    CHECK(!lr.result.warnings.empty(), "LLVM path records a coverage warning");

    // Differential check: compile the same shader with the legacy compiler and
    // compare executable metadata and output bytes exactly.
    aurora::CompileResult legacy = aurora::compile_spirv(blob.data(), blob.size());
    CHECK(legacy.ok, legacy.error.c_str());
    if (!legacy.ok) return;
    CHECK(legacy.local_size[0] == lr.result.local_size[0], "local size parity");
    CHECK(legacy.bindings.size() == lr.result.bindings.size(),
          "binding count parity");
    for (size_t i = 0; i < legacy.bindings.size() &&
                       i < lr.result.bindings.size();
         ++i) {
        CHECK(legacy.bindings[i].set == lr.result.bindings[i].set &&
                  legacy.bindings[i].binding == lr.result.bindings[i].binding &&
                  legacy.bindings[i].const_bank_offset ==
                      lr.result.bindings[i].const_bank_offset,
              "binding slot parity");
    }

    std::vector<uint8_t> llvm_out, legacy_out;
    uint64_t llvm_insns = 0, legacy_insns = 0;
    CHECK(run_vecadd(lr.result, &llvm_out, &llvm_insns), "LLVM dispatch");
    CHECK(run_vecadd(legacy, &legacy_out, &legacy_insns), "legacy dispatch");
    CHECK(llvm_out == legacy_out, "LLVM output equals legacy output");
    int bad = 0;
    for (uint32_t i = 0; i < 1024; ++i) {
        const float expect =
            2.0f * static_cast<float>(i) + (1000.0f + static_cast<float>(i));
        if (get_f32(llvm_out, 4 * i) != expect) ++bad;
    }
    CHECK(bad == 0, ("vecadd mismatches: " + std::to_string(bad)).c_str());
    std::printf(
        "  vecadd/LLVM: %zu AISA words, %llu warp instructions, 1024/1024 ok "
        "(legacy %llu instructions)\n",
        lr.result.code.size(),
        static_cast<unsigned long long>(llvm_insns),
        static_cast<unsigned long long>(legacy_insns));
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
    std::map<std::pair<uint32_t, uint32_t>, uint64_t> addrs;
    addrs[{0, 0}] = x;
    addrs[{0, 1}] = y;
    aurora::Kernel k = make_kernel(cr, 16, addrs, push);
    auto backend = aurora::make_ref_backend();
    aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "FAIL: saxpy dispatch: %s\n",
                     r.fault.message.c_str());
        return false;
    }
    *instructions = r.instructions;
    result->assign(4096, 0);
    return mem.read(y, result->data(), result->size(), &err);
}

void test_saxpy() {
    // Exercise phi nodes/loop backedges after LLVM mem2reg.
    const std::string spv = std::string(AURORA_SPV_DIR) + "/saxpy.spv";
    const std::vector<uint8_t> blob = read_file(spv);
    CHECK(!blob.empty(), "saxpy.spv read");
    if (blob.empty()) return;
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    maybe_dump("saxpy.before.ll", lr.spirv_ir);
    maybe_dump("saxpy.after.ll", lr.optimized_ir);
    CHECK(lr.result.ok, lr.result.error.c_str());
    if (!lr.result.ok) return;
    CHECK(lr.optimized_ir.find("phi") != std::string::npos,
          "mem2reg produced loop phis");
    aurora::CompileResult legacy =
        aurora::compile_spirv(blob.data(), blob.size());
    CHECK(legacy.ok, legacy.error.c_str());
    if (!legacy.ok) return;
    std::vector<uint8_t> llvm_out, legacy_out;
    uint64_t li = 0, gi = 0;
    maybe_dump("saxpy.aisa.txt", lr.result.listing);
    const bool lok = run_saxpy(lr.result, &llvm_out, &li);
    CHECK(lok, "LLVM saxpy dispatch");
    if (!lok) return;
    CHECK(run_saxpy(legacy, &legacy_out, &gi), "legacy saxpy dispatch");
    CHECK(llvm_out == legacy_out, "LLVM saxpy output equals legacy");
    int bad = 0;
    for (uint32_t i = 0; i < 1024; ++i) {
        const float expect = 2.0f * static_cast<float>(i);
        if (get_f32(llvm_out, 4 * i) != expect) ++bad;
    }
    CHECK(bad == 0, ("saxpy mismatches: " + std::to_string(bad)).c_str());
    std::printf(
        "  saxpy/LLVM: %zu AISA words, %llu warp instructions, 1024/1024 ok "
        "(legacy %llu instructions)\n",
        lr.result.code.size(), static_cast<unsigned long long>(li),
        static_cast<unsigned long long>(gi));
}

void test_select_guard() {
    // The pipeline must reject a construct outside the documented subset with
    // a diagnostic instead of silently miscompiling.  shared_rotate uses
    // workgroup memory, which the front-end does not model yet.
    const std::string spv = std::string(AURORA_SPV_DIR) + "/shared_rotate.spv";
    const std::vector<uint8_t> blob = read_file(spv);
    if (blob.empty()) {
        std::fprintf(stderr, "note: shared_rotate.spv missing; subset test skipped\n");
        return;
    }
    aurora::LlvmCompileResult lr =
        aurora::compile_spirv_llvm(blob.data(), blob.size(), {});
    CHECK(!lr.result.ok, "unsupported shader rejected");
    CHECK(lr.result.error.find("workgroup") != std::string::npos ||
              lr.result.error.find("not supported") != std::string::npos,
          "subset diagnostic names the unsupported construct");
    std::printf("  subset guard: %s\n", lr.result.error.c_str());

    // Garbage input must fail in the front-end, not in opt or the backend.
    std::vector<uint8_t> garbage(64, 0xAB);
    aurora::LlvmCompileResult bad =
        aurora::compile_spirv_llvm(garbage.data(), garbage.size(), {});
    CHECK(!bad.result.ok, "garbage SPIR-V rejected");
    CHECK(bad.result.error.find("SPIR-V") != std::string::npos,
          "garbage diagnostic mentions SPIR-V");

    // A graphics stage is outside the bring-up subset and must say so.
    const std::string vert =
        std::string(AURORA_SPV_DIR) + "/triangle.vert.spv";
    const std::vector<uint8_t> vblob = read_file(vert);
    if (!vblob.empty()) {
        aurora::LlvmCompileResult g =
            aurora::compile_spirv_llvm(vblob.data(), vblob.size(), {});
        CHECK(!g.result.ok, "graphics stage rejected");
        CHECK(g.result.error.find("GLCompute") != std::string::npos,
              "graphics diagnostic names GLCompute");
    }
}

void test_sparse_layout() {
    const std::string spv = std::string(AURORA_SPV_DIR) + "/vecadd.spv";
    const std::vector<uint8_t> blob = read_file(spv);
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
        const uint32_t expect =
            slot.binding == 0 ? 0x100 : (slot.binding == 1 ? 0x120 : 0x140);
        CHECK(slot.const_bank_offset == expect, "sparse layout slot");
    }
}

}  // namespace

int main() {
    std::string opt;
    std::string error;
    if (!aurora::llvm_opt_available(&opt, &error)) {
        std::fprintf(stderr, "SKIP: %s\n", error.c_str());
        return 77;
    }
    std::printf("LLVM bring-up compiler test (opt: %s)\n", opt.c_str());
    test_vecadd();
    test_saxpy();
    test_select_guard();
    test_sparse_layout();
    if (g_failures) {
        std::fprintf(stderr, "%d LLVM compiler test failure(s)\n", g_failures);
        return 1;
    }
    std::printf("LLVM compiler tests passed\n");
    return 0;
}
