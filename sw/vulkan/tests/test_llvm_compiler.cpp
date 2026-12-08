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

    // The non-uniform-branch policy is enforced in the front-end.
    const std::vector<uint8_t> vecadd = read_file(shader("vecadd.spv"));
    aurora::CompileOptions opts;
    opts.reject_non_uniform_branches = true;
    aurora::LlvmCompileResult un =
        aurora::compile_spirv_llvm(vecadd.data(), vecadd.size(), opts);
    CHECK(!un.result.ok, "non-uniform branch rejected");
    CHECK(un.result.error.find("uniform") != std::string::npos,
          "non-uniform diagnostic mentions uniformity");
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
