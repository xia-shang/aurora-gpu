// SPIR-V compiler + RefBackend tests.
//
// Compiles the glslang-produced demo shaders, executes them on the reference
// backend with hand-built descriptor/push-constant memory, and checks results
// against the CPU.  Also covers diagnostics for unsupported input.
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
uint32_t get_u32(const std::vector<uint8_t>& v, uint32_t off) {
    uint32_t x = 0;
    std::memcpy(&x, v.data() + off, 4);
    return x;
}
float get_f32(const std::vector<uint8_t>& v, uint32_t off) {
    float x = 0;
    std::memcpy(&x, v.data() + off, 4);
    return x;
}

// Descriptor addresses for set 0, binding -> device address.
std::map<std::pair<uint32_t, uint32_t>, uint64_t> addrs(
    std::initializer_list<std::pair<uint32_t, uint64_t>> list) {
    std::map<std::pair<uint32_t, uint32_t>, uint64_t> m;
    for (const auto& p : list) m[{0, p.first}] = p.second;
    return m;
}

aurora::Kernel make_kernel(const aurora::CompileResult& cr,
                           uint32_t grid_x,
                           const std::map<std::pair<uint32_t, uint32_t>, uint64_t>&
                               addresses,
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
        CHECK(it != addresses.end(), "missing descriptor address in test");
        if (it == addresses.end()) continue;
        put_u64(k.constants, b.const_bank_offset, it->second);
        put_u64(k.constants, b.const_bank_offset + 8, 4096);
    }
    if (!push.empty()) {
        CHECK(push.size() <= aurora::abi::PUSH_CONSTANT_MAX_BYTES,
              "push constants too large");
        std::memcpy(k.constants.data() + aurora::abi::PUSH_CONSTANT,
                    push.data(), push.size());
    }
    return k;
}

std::string error_text(const aurora::CompileResult& cr) { return cr.error; }

aurora::CompileResult compile_file(const std::string& path,
                                   const aurora::CompileOptions& opts = {}) {
    const std::vector<uint8_t> blob = read_file(path);
    if (blob.empty()) {
        aurora::CompileResult r;
        r.error = "cannot read " + path;
        return r;
    }
    return aurora::compile_spirv(blob.data(), blob.size(), opts);
}

void test_vecadd() {
    const std::string spv = std::string(AURORA_SPV_DIR) + "/vecadd.spv";
    aurora::CompileResult cr = compile_file(spv);
    CHECK(cr.ok, error_text(cr).c_str());
    if (!cr.ok) return;
    CHECK(!cr.code.empty(), "vecadd produced no code");
    CHECK(cr.local_size[0] == 64 && cr.local_size[1] == 1 &&
              cr.local_size[2] == 1,
          "vecadd local size");
    CHECK(cr.bindings.size() == 3, "vecadd binding count");
    CHECK(cr.bindings[0].const_bank_offset == 0x100, "binding 0 slot");
    CHECK(cr.bindings[1].const_bank_offset == 0x110, "binding 1 slot");
    CHECK(cr.bindings[2].const_bank_offset == 0x120, "binding 2 slot");
    CHECK(!cr.warnings.empty(),
          "vecadd guard should produce a divergence warning");

    // Run: C[i] = 2*A[i] + B[i].
    aurora::Memory mem;
    std::string err;
    const uint64_t a = mem.allocate(4096, 16, &err);
    const uint64_t b = mem.allocate(4096, 16, &err);
    const uint64_t c = mem.allocate(4096, 16, &err);
    CHECK(a && b && c, "device memory allocation");
    std::vector<uint8_t> ha(4096), hb(4096);
    for (uint32_t i = 0; i < 1024; ++i) {
        const float fa = static_cast<float>(i);
        const float fb = 1000.0f + static_cast<float>(i);
        std::memcpy(ha.data() + 4 * i, &fa, 4);
        std::memcpy(hb.data() + 4 * i, &fb, 4);
    }
    CHECK(mem.write(a, ha.data(), ha.size(), &err), err.c_str());
    CHECK(mem.write(b, hb.data(), hb.size(), &err), err.c_str());

    std::vector<uint8_t> push(8);
    put_u32(push, 0, 1024);
    const float scale = 2.0f;
    std::memcpy(push.data() + 4, &scale, 4);
    aurora::Kernel k = make_kernel(cr, 16, addrs({{0, a}, {1, b}, {2, c}}), push);
    auto backend = aurora::make_ref_backend();
    aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, r.fault.message.c_str());
    std::vector<uint8_t> hc(4096);
    CHECK(mem.read(c, hc.data(), hc.size(), &err), err.c_str());
    int bad = 0;
    for (uint32_t i = 0; i < 1024; ++i) {
        const float expect = 2.0f * static_cast<float>(i) +
                             (1000.0f + static_cast<float>(i));
        if (get_f32(hc, 4 * i) != expect) ++bad;
    }
    CHECK(bad == 0, ("vecadd mismatches: " + std::to_string(bad)).c_str());
    CHECK(r.workgroups == 16, "vecadd workgroup count");
    std::printf("  vecadd: %u workgroups, %llu warp instructions, 1024/1024 ok\n",
                r.workgroups,
                static_cast<unsigned long long>(r.instructions));

    // Explicit slot map with a gap (pipeline layout declares an unused binding
    // 7) must still place binding 0 at 0x100 and binding 1 at 0x120.
    aurora::CompileOptions opts;
    opts.binding_offsets[{0, 0}] = 0x100;
    opts.binding_offsets[{0, 1}] = 0x120;
    opts.binding_offsets[{0, 2}] = 0x140;
    opts.binding_offsets[{0, 7}] = 0x110;  // unused layout binding
    aurora::CompileResult cr2 = compile_file(spv, opts);
    CHECK(cr2.ok, error_text(cr2).c_str());
    if (cr2.ok) {
        CHECK(cr2.bindings.size() == 3, "sparse layout binding count");
        for (const auto& slot : cr2.bindings) {
            const uint32_t expect =
                slot.binding == 0 ? 0x100 : (slot.binding == 1 ? 0x120 : 0x140);
            CHECK(slot.const_bank_offset == expect, "sparse layout slot offset");
        }
    }
}

bool exec_saxpy(const aurora::CompileResult& cr, const char* label) {
    if (!cr.ok) {
        std::fprintf(stderr, "FAIL: %s: %s\n", label, cr.error.c_str());
        ++g_failures;
        return false;
    }
    CHECK(cr.bindings.size() == 2, "saxpy binding count");

    aurora::Memory mem;
    std::string err;
    const uint64_t x = mem.allocate(4096, 16, &err);
    const uint64_t y = mem.allocate(4096, 16, &err);
    CHECK(x && y, "saxpy memory");
    std::vector<uint8_t> hx(4096), hy(4096, 0);
    for (uint32_t i = 0; i < 1024; ++i) {
        const float v = static_cast<float>(i);
        std::memcpy(hx.data() + 4 * i, &v, 4);
    }
    CHECK(mem.write(x, hx.data(), hx.size(), &err), err.c_str());
    CHECK(mem.write(y, hy.data(), hy.size(), &err), err.c_str());

    std::vector<uint8_t> push(8);
    put_u32(push, 0, 1024);
    const float alpha = 2.0f;
    std::memcpy(push.data() + 4, &alpha, 4);

    aurora::Kernel k = make_kernel(cr, 16, addrs({{0, x}, {1, y}}), push);
    auto backend = aurora::make_ref_backend();
    aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, r.fault.message.c_str());
    std::vector<uint8_t> out(4096);
    CHECK(mem.read(y, out.data(), out.size(), &err), err.c_str());
    int bad = 0;
    for (uint32_t i = 0; i < 1024; ++i) {
        const float expect = 2.0f * static_cast<float>(i);
        if (get_f32(out, 4 * i) != expect) ++bad;
    }
    CHECK(bad == 0, (std::string(label) + " mismatches: " +
                     std::to_string(bad)).c_str());
    std::printf("  %s: %llu warp instructions, 1024/1024 ok\n", label,
                static_cast<unsigned long long>(r.instructions));
    return bad == 0;
}

void test_saxpy_loop() {
    const std::string spv = std::string(AURORA_SPV_DIR) + "/saxpy.spv";
    exec_saxpy(compile_file(spv), "saxpy (4-iteration loop)");

#ifdef AURORA_SPIRV_OPT
    // spirv-opt -O promotes the local variables to SSA phi nodes, which
    // exercises the compiler's OpPhi edge-copy lowering and the backend.
    const std::string opt_spv = std::string(AURORA_SPV_DIR) + "/saxpy_phi.spv";
    const std::string cmd = std::string(AURORA_SPIRV_OPT) + " -O \"" + spv +
                            "\" -o \"" + opt_spv + "\"";
    if (std::system(cmd.c_str()) == 0) {
        exec_saxpy(compile_file(opt_spv), "saxpy (spirv-opt -O, OpPhi)");
    } else {
        std::fprintf(stderr, "note: spirv-opt failed; phi path not exercised\n");
    }
#endif
}

void test_shared_memory() {
    const std::string spv = std::string(AURORA_SPV_DIR) + "/shared_rotate.spv";
    aurora::CompileResult cr = compile_file(spv);
    CHECK(cr.ok, error_text(cr).c_str());
    if (!cr.ok) return;
    CHECK(cr.smem_bytes == 256, "shared_rotate shared memory size");
    CHECK(cr.bindings.size() == 2, "shared_rotate bindings");

    aurora::Memory mem;
    std::string err;
    const uint64_t in = mem.allocate(4096, 16, &err);
    const uint64_t out = mem.allocate(4096, 16, &err);
    CHECK(in && out, "shared_rotate memory");
    std::vector<uint8_t> hin(4096), hout(4096, 0);
    for (uint32_t i = 0; i < 1024; ++i) {
        const float v = static_cast<float>(i);
        std::memcpy(hin.data() + 4 * i, &v, 4);
    }
    CHECK(mem.write(in, hin.data(), hin.size(), &err), err.c_str());
    CHECK(mem.write(out, hout.data(), hout.size(), &err), err.c_str());
    std::vector<uint8_t> push(8, 0);
    put_u32(push, 0, 1024);
    aurora::Kernel k = make_kernel(cr, 16, addrs({{0, in}, {1, out}}), push);
    auto backend = aurora::make_ref_backend();
    aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, r.fault.message.c_str());
    std::vector<uint8_t> res(4096);
    CHECK(mem.read(out, res.data(), res.size(), &err), err.c_str());
    int bad = 0;
    for (uint32_t i = 0; i < 1024; ++i) {
        const uint32_t wg = i / 64;
        const uint32_t lid = i % 64;
        const float expect = static_cast<float>(wg * 64 + ((lid + 1) & 63));
        if (get_f32(res, 4 * i) != expect) ++bad;
    }
    CHECK(bad == 0,
          ("shared_rotate mismatches: " + std::to_string(bad)).c_str());
    std::printf("  shared_rotate (LDS/STS/barrier): 1024/1024 ok, %u smem bytes\n",
                cr.smem_bytes);
}

void test_diagnostics() {
    // Garbage is rejected.
    {
        std::vector<uint8_t> blob(64, 0xAB);
        aurora::CompileResult r =
            aurora::compile_spirv(blob.data(), blob.size(), {});
        CHECK(!r.ok, "garbage SPIR-V accepted");
        CHECK(!r.error.empty(), "garbage SPIR-V has no diagnostic");
    }
    // Non-uniform branch rejection.
    {
        const std::string spv = std::string(AURORA_SPV_DIR) + "/vecadd.spv";
        aurora::CompileOptions opts;
        opts.reject_non_uniform_branches = true;
        aurora::CompileResult r = compile_file(spv, opts);
        CHECK(!r.ok, "non-uniform branch not rejected");
        CHECK(r.error.find("uniform") != std::string::npos,
              "non-uniform diagnostic mentions uniform control flow");
    }
    // Unsupported capability: patch vecadd's OpCapability operand to Kernel(6).
    {
        std::vector<uint8_t> blob =
            read_file(std::string(AURORA_SPV_DIR) + "/vecadd.spv");
        bool patched = false;
        for (size_t i = 5; i + 1 < blob.size() / 4; ++i) {
            const uint32_t w = get_u32(blob, static_cast<uint32_t>(i * 4));
            const uint16_t op = static_cast<uint16_t>(w & 0xFFFF);
            const uint16_t wc = static_cast<uint16_t>(w >> 16);
            if (op == 17 && wc >= 2) {
                put_u32(blob, static_cast<uint32_t>((i + 1) * 4), 6);
                patched = true;
                break;
            }
        }
        CHECK(patched, "could not locate OpCapability");
        aurora::CompileResult r =
            aurora::compile_spirv(blob.data(), blob.size(), {});
        CHECK(!r.ok, "unsupported capability accepted");
        CHECK(r.error.find("capability") != std::string::npos,
              "capability diagnostic");
    }
    // Out-of-range descriptor address must fault, not corrupt host memory.
    {
        const std::string spv = std::string(AURORA_SPV_DIR) + "/vecadd.spv";
        aurora::CompileResult cr = compile_file(spv);
        CHECK(cr.ok, "vecadd recompile");
        if (cr.ok) {
            aurora::Memory mem;
            std::string err;
            const uint64_t a = mem.allocate(4096, 16, &err);
            const uint64_t b = mem.allocate(4096, 16, &err);
            const uint64_t c = mem.allocate(4096, 16, &err);
            std::vector<uint8_t> push(8);
            put_u32(push, 0, 1024);
            const float scale = 1.0f;
            std::memcpy(push.data() + 4, &scale, 4);
            aurora::Kernel k =
                make_kernel(cr, 16, addrs({{0, a}, {1, b}, {2, c}}), push);
            put_u64(k.constants, cr.bindings[0].const_bank_offset,
                    0xDEADBEEF000ull);  // unmapped
            auto backend = aurora::make_ref_backend();
            aurora::DispatchResult r = backend->dispatch(k, mem);
            CHECK(!r.ok, "unmapped descriptor address did not fault");
            CHECK(r.fault.code == aurora::FaultCode::PageFault,
                  "unmapped descriptor fault is PAGE_FAULT");
        }
    }
}

}  // namespace

int main() {
    std::printf("test_compiler: demo shaders from %s\n", AURORA_SPV_DIR);
    test_vecadd();
    test_saxpy_loop();
    test_shared_memory();
    test_diagnostics();
    if (g_failures) {
        std::fprintf(stderr, "test_compiler: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_compiler: PASS\n");
    return 0;
}
