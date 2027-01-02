// SPIR-V compiler + RefBackend tests.
//
// Compiles the glslang-produced demo shaders, executes them on the reference
// backend with hand-built descriptor/push-constant memory, and checks results
// against the CPU.  Also covers diagnostics for unsupported input.
#include <algorithm>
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

bool patch_spirv_type_image_format(std::vector<uint8_t>& blob,
                                   uint32_t format) {
    if (blob.size() < 20 || (blob.size() % 4) != 0) return false;
    std::vector<uint32_t> w(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
    for (size_t i = 5; i < w.size();) {
        const uint32_t wc = w[i] >> 16;
        if (wc == 0 || i + wc > w.size()) return false;
        if ((w[i] & 0xffffu) == 25 && wc >= 9) {  // OpTypeImage
            w[i + 8] = format;
            std::memcpy(blob.data(), w.data(), blob.size());
            return true;
        }
        i += wc;
    }
    return false;
}

bool patch_spirv_type_image_dim(std::vector<uint8_t>& blob, uint32_t dim) {
    if (blob.size() < 20 || (blob.size() % 4) != 0) return false;
    std::vector<uint32_t> w(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
    for (size_t i = 5; i < w.size();) {
        const uint32_t wc = w[i] >> 16;
        if (wc == 0 || i + wc > w.size()) return false;
        if ((w[i] & 0xffffu) == 25 && wc >= 9) {  // OpTypeImage
            w[i + 3] = dim;
            std::memcpy(blob.data(), w.data(), blob.size());
            return true;
        }
        i += wc;
    }
    return false;
}

bool patch_spirv_type_image_arrayed(std::vector<uint8_t>& blob,
                                    uint32_t arrayed) {
    if (blob.size() < 20 || (blob.size() % 4) != 0) return false;
    std::vector<uint32_t> w(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
    for (size_t i = 5; i < w.size();) {
        const uint32_t wc = w[i] >> 16;
        if (wc == 0 || i + wc > w.size()) return false;
        if ((w[i] & 0xffffu) == 25 && wc >= 9) {  // OpTypeImage
            w[i + 5] = arrayed;
            std::memcpy(blob.data(), w.data(), blob.size());
            return true;
        }
        i += wc;
    }
    return false;
}

bool patch_spirv_opcode(std::vector<uint8_t>& blob, uint16_t from,
                        uint16_t to) {
    if (blob.size() < 20 || (blob.size() % 4) != 0) return false;
    std::vector<uint32_t> w(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
    for (size_t i = 5; i < w.size();) {
        const uint32_t wc = w[i] >> 16;
        if (wc == 0 || i + wc > w.size()) return false;
        if ((w[i] & 0xffffu) == from) {
            w[i] = (w[i] & 0xffff0000u) | to;
            std::memcpy(blob.data(), w.data(), blob.size());
            return true;
        }
        i += wc;
    }
    return false;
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
    // Structured non-uniform branches lower to mask-stack regions; the legacy
    // strict option is accepted and no longer rejects the supported path.
    {
        const std::string spv = std::string(AURORA_SPV_DIR) + "/vecadd.spv";
        aurora::CompileOptions opts;
        opts.reject_non_uniform_branches = true;
        aurora::CompileResult r = compile_file(spv, opts);
        CHECK(r.ok, r.error.c_str());
        CHECK(r.listing.find("BSSY") != std::string::npos,
              "vecadd guard emits BSSY");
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


uint16_t test_f32_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u |
                                                   (mant ? 0x200u : 0u));
    int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
}

float test_half_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) |
                   (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// 16/8-bit storage, fp16 arithmetic and packed int8 dot product on the
// RefBackend (the same path the LLM demo uses).
void test_llm_features() {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/llm_features.spv";
    aurora::CompileResult cr = compile_file(spv);
    CHECK(cr.ok, error_text(cr).c_str());
    if (!cr.ok) return;
    CHECK(cr.bindings.size() == 17, "llm_features binding count");
    CHECK(cr.local_size[0] == 64, "llm_features local size");
    CHECK(cr.uses_int8_capability,
          "llm_features records the Int8 capability for shaderInt8 gating");

    aurora::Memory mem;
    std::string err;
    std::vector<uint64_t> buf(17);
    for (int i = 0; i < 17; ++i) {
        const size_t bytes = i < 3 || i == 6 || i == 10 || i == 11 || i == 12 ||
                                     i == 13 || i == 14 || i == 15 || i == 16
                                 ? 256
                                 : (i < 6 ? 128 : 64);
        buf[i] = mem.allocate(bytes, 16, &err);
        CHECK(buf[i] != 0, "llm_features allocation");
    }
    std::vector<uint8_t> pa(256), pb(256), ha(128), hb(128), i8a(64), i8b(64);
    std::vector<uint8_t> addend(256), uaddend(256), va(256), vb(256);
    std::vector<int8_t> expect_a(256), expect_b(256);
    for (uint32_t i = 0; i < 64; ++i) {
        const int8_t a0 = static_cast<int8_t>(i - 32);
        const int8_t a1 = static_cast<int8_t>(i);
        const int8_t a2 = static_cast<int8_t>(-2 * i);
        const int8_t a3 = static_cast<int8_t>(3 * i);
        const int8_t b0 = static_cast<int8_t>(i);
        const int8_t b1 = static_cast<int8_t>(i - 40);
        const int8_t b2 = static_cast<int8_t>(i / 2);
        const int8_t b3 = static_cast<int8_t>(-i);
        uint32_t wa = static_cast<uint32_t>(static_cast<uint8_t>(a0)) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(a1)) << 8) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(a2)) << 16) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(a3)) << 24);
        uint32_t wb = static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
        put_u32(pa, 4 * i, wa);
        put_u32(pb, 4 * i, wb);
        expect_a[4 * i + 0] = a0;
        expect_a[4 * i + 1] = a1;
        expect_a[4 * i + 2] = a2;
        expect_a[4 * i + 3] = a3;
        expect_b[4 * i + 0] = b0;
        expect_b[4 * i + 1] = b1;
        expect_b[4 * i + 2] = b2;
        expect_b[4 * i + 3] = b3;
        const float fa = static_cast<float>(i % 8) * 0.5f - 1.0f;
        const float fb = static_cast<float>(i % 4) * 0.25f + 0.5f;
        const uint16_t hha = test_f32_to_half(fa);
        const uint16_t hhb = test_f32_to_half(fb);
        std::memcpy(ha.data() + 2 * i, &hha, 2);
        std::memcpy(hb.data() + 2 * i, &hhb, 2);
        i8a[i] = static_cast<uint8_t>(static_cast<int8_t>(i - 30));
        i8b[i] = static_cast<uint8_t>(static_cast<int8_t>(-i + 10));
        // Exercise saturating accumulation: even rows add INT_MAX/UINT_MAX-ish,
        // odd rows add INT_MIN.
        put_u32(addend, 4 * i,
                (i & 1) ? 0x80000000u : 0x7FFFFFFFu);
        put_u32(uaddend, 4 * i,
                (i & 1) ? 0xFFFFFFF0u : 0x00000010u);
        for (int j = 0; j < 4; ++j) {
            va[4 * i + j] = static_cast<uint8_t>(
                static_cast<int8_t>(a0 + b1 * j));
            vb[4 * i + j] = static_cast<uint8_t>(
                static_cast<int8_t>(b0 - a1 * j));
        }
    }
    CHECK(mem.write(buf[0], pa.data(), pa.size(), &err), err.c_str());
    CHECK(mem.write(buf[1], pb.data(), pb.size(), &err), err.c_str());
    CHECK(mem.write(buf[3], ha.data(), ha.size(), &err), err.c_str());
    CHECK(mem.write(buf[4], hb.data(), hb.size(), &err), err.c_str());
    CHECK(mem.write(buf[7], i8a.data(), i8a.size(), &err), err.c_str());
    CHECK(mem.write(buf[8], i8b.data(), i8b.size(), &err), err.c_str());
    CHECK(mem.write(buf[11], addend.data(), addend.size(), &err), err.c_str());
    CHECK(mem.write(buf[13], uaddend.data(), uaddend.size(), &err),
          err.c_str());
    CHECK(mem.write(buf[14], va.data(), va.size(), &err), err.c_str());
    CHECK(mem.write(buf[15], vb.data(), vb.size(), &err), err.c_str());

    aurora::Kernel k = make_kernel(
        cr, 1,
        addrs({{0, buf[0]}, {1, buf[1]}, {2, buf[2]}, {3, buf[3]}, {4, buf[4]},
               {5, buf[5]}, {6, buf[6]}, {7, buf[7]}, {8, buf[8]},
               {9, buf[9]}, {10, buf[10]}, {11, buf[11]}, {12, buf[12]},
               {13, buf[13]}, {14, buf[14]}, {15, buf[15]}, {16, buf[16]}}),
        {});
    auto backend = aurora::make_ref_backend();
    aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok, r.fault.message.c_str());
    if (!r.ok) return;

    std::vector<uint8_t> dots(256), hsum(128), hfloat(256), i8sum(64);
    std::vector<uint8_t> dotsat(256), udotsat(256), vdot(256);
    CHECK(mem.read(buf[2], dots.data(), dots.size(), &err), err.c_str());
    CHECK(mem.read(buf[5], hsum.data(), hsum.size(), &err), err.c_str());
    CHECK(mem.read(buf[6], hfloat.data(), hfloat.size(), &err), err.c_str());
    CHECK(mem.read(buf[9], i8sum.data(), i8sum.size(), &err), err.c_str());
    CHECK(mem.read(buf[10], dotsat.data(), dotsat.size(), &err), err.c_str());
    CHECK(mem.read(buf[12], udotsat.data(), udotsat.size(), &err), err.c_str());
    CHECK(mem.read(buf[16], vdot.data(), vdot.size(), &err), err.c_str());
    int bad_dot = 0, bad_half = 0, bad_hf = 0, bad_i8 = 0, bad_sat = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        int32_t dot = 0;
        for (int j = 0; j < 4; ++j) {
            dot += static_cast<int32_t>(expect_a[4 * i + j]) *
                   static_cast<int32_t>(expect_b[4 * i + j]);
        }
        if (static_cast<int32_t>(get_u32(dots, 4 * i)) != dot) ++bad_dot;
        const float fa = test_half_to_f32(static_cast<uint16_t>(
            ha[2 * i] | (ha[2 * i + 1] << 8)));
        const float fb = test_half_to_f32(static_cast<uint16_t>(
            hb[2 * i] | (hb[2 * i + 1] << 8)));
        const uint16_t expect_sum = test_f32_to_half(fa + fb);
        const uint16_t got_sum = static_cast<uint16_t>(
            hsum[2 * i] | (hsum[2 * i + 1] << 8));
        if (got_sum != expect_sum) ++bad_half;
        if (get_f32(hfloat, 4 * i) != fa * fb) ++bad_hf;
        const int8_t sum = static_cast<int8_t>(i8a[i]) +
                           static_cast<int8_t>(i8b[i]);
        if (static_cast<int8_t>(i8sum[i]) != sum) ++bad_i8;
        auto clamp_i32 = [](int64_t v) {
            if (v > INT32_MAX) return INT32_MAX;
            if (v < INT32_MIN) return INT32_MIN;
            return static_cast<int32_t>(v);
        };
        auto clamp_u32 = [](int64_t v) {
            if (v < 0) return 0u;
            if (v > static_cast<int64_t>(UINT32_MAX))
                return UINT32_MAX;
            return static_cast<uint32_t>(v);
        };
        const int32_t sat = clamp_i32(
            static_cast<int64_t>(dot) +
            static_cast<int32_t>(get_u32(addend, 4 * i)));
        if (static_cast<int32_t>(get_u32(dotsat, 4 * i)) != sat) ++bad_sat;
        uint32_t udot = 0;
        for (int j = 0; j < 4; ++j)
            udot += static_cast<uint32_t>(
                        static_cast<uint8_t>(expect_a[4 * i + j])) *
                    static_cast<uint32_t>(
                        static_cast<uint8_t>(expect_b[4 * i + j]));
        const uint32_t usat = clamp_u32(
            static_cast<int64_t>(udot) +
            static_cast<int64_t>(get_u32(uaddend, 4 * i)));
        if (get_u32(udotsat, 4 * i) != usat) ++bad_sat;
        int32_t vref = 0;
        for (int j = 0; j < 4; ++j)
            vref += static_cast<int32_t>(static_cast<int8_t>(va[4 * i + j])) *
                    static_cast<int32_t>(static_cast<int8_t>(vb[4 * i + j]));
        if (static_cast<int32_t>(get_u32(vdot, 4 * i)) != vref) ++bad_sat;
    }
    CHECK(bad_dot == 0, ("int8 packed dot mismatches: " +
                         std::to_string(bad_dot)).c_str());
    CHECK(bad_half == 0, ("fp16 add mismatches: " +
                          std::to_string(bad_half)).c_str());
    CHECK(bad_hf == 0, ("fp16 mul->float mismatches: " +
                        std::to_string(bad_hf)).c_str());
    CHECK(bad_i8 == 0, ("int8 add mismatches: " +
                        std::to_string(bad_i8)).c_str());
    CHECK(bad_sat == 0, ("saturating dot mismatches: " +
                         std::to_string(bad_sat)).c_str());
    std::printf("  llm_features: int8 dot/AccSat, fp16 add/mul and int8 add: "
                "64/64 ok\n");
}
}  // namespace

// G5.xb bounded buffer-device-address path: PhysicalStorageBuffer pointers
// lower to a full 64-bit AISA address pair with 64-bit ALU/memory words and
// compiler-emitted range/alignment guards in both wide (RefBackend) and
// narrow-address (RTL SimBackend) modes.
void test_buffer_device_address() {
    const std::string spv = std::string(AURORA_SPV_DIR) + "/bda.spv";
    aurora::CompileOptions narrow;
    narrow.narrow_addresses = true;
    aurora::CompileResult cr = compile_file(spv);
    aurora::CompileResult rtl = compile_file(spv, narrow);
    CHECK(cr.ok, error_text(cr).c_str());
    CHECK(rtl.ok, error_text(rtl).c_str());
    if (!cr.ok || !rtl.ok) return;
    CHECK(cr.uses_bda && rtl.uses_bda, "BDA compiler metadata");
    CHECK(cr.bindings.size() == 2, "bda binding count");
    CHECK(cr.bindings[0].const_bank_offset == 0x100, "bda root slot");
    CHECK(cr.bindings[1].const_bank_offset == 0x110, "bda out slot");
    for (const aurora::CompileResult* r : {&cr, &rtl}) {
        CHECK(r->listing.find("LDG.U32") != std::string::npos,
              "BDA lowering emits LDG.U32");
        CHECK(r->listing.find("STG.U32") != std::string::npos,
              "BDA lowering emits STG.U32");
        CHECK(r->listing.find("BSSY") != std::string::npos &&
                  r->listing.find("BSYNC") != std::string::npos &&
                  r->listing.find("CTRL.7") != std::string::npos,
              "BDA lowering emits range/alignment guard and TRAP stub");
        CHECK(r->listing.find("SETP.LT64") != std::string::npos &&
                  r->listing.find("SEL64") != std::string::npos,
              "BDA guard uses existing 64-bit compare/select words");
    }
    CHECK(rtl.listing.find("IADD64") != std::string::npos,
          "narrow BDA pointer offset uses 64-bit IADD64");

    auto backend = aurora::make_ref_backend();
    auto run_bda = [&](const aurora::CompileResult& r, const char* label) {
        aurora::Memory mem;
        std::string err;
        const uint64_t root = mem.allocate(4096, 16, &err);
        const uint64_t node = mem.allocate(4096, 16, &err);
        const uint64_t out = mem.allocate(4096, 16, &err);
        CHECK(root && node && out, "bda device memory");
        if (!root || !node || !out) return;
        std::vector<uint8_t> hroot(16);
        put_u64(hroot, 0, node);
        std::vector<uint8_t> hnode(16);
        const float value = 3.5f;
        std::memcpy(hnode.data(), &value, 4);
        put_u32(hnode, 4, 7);
        CHECK(mem.write(root, hroot.data(), hroot.size(), &err), err.c_str());
        CHECK(mem.write(node, hnode.data(), hnode.size(), &err), err.c_str());
        aurora::Kernel k = make_kernel(r, 1, addrs({{0, root}, {1, out}}), {});
        const uint64_t lo = std::min(root, std::min(node, out));
        const uint64_t hi = std::max(root, std::max(node, out)) + 4096;
        put_u64(k.constants, aurora::abi::BDA_VALID_BASE, lo);
        put_u64(k.constants, aurora::abi::BDA_VALID_LIMIT, hi);
        aurora::DispatchResult d = backend->dispatch(k, mem);
        CHECK(d.ok, (std::string(label) + ": " + d.fault.message).c_str());
        if (d.ok) {
            std::vector<uint8_t> hout(4), hnode2(16);
            CHECK(mem.read(out, hout.data(), hout.size(), &err), err.c_str());
            CHECK(get_f32(hout, 0) == 10.5f, "bda read result");
            CHECK(mem.read(node, hnode2.data(), hnode2.size(), &err),
                  err.c_str());
            CHECK(get_f32(hnode2, 0) == 10.5f, "bda pointer write");
            CHECK(get_u32(hnode2, 4) == 8, "bda pointer index write");
        }
        // Null/low and out-of-window device addresses fault through the
        // compiler range guard instead of reading unrelated host memory.
        put_u64(hroot, 0, 0x10);
        CHECK(mem.write(root, hroot.data(), hroot.size(), &err), err.c_str());
        aurora::DispatchResult bad = backend->dispatch(k, mem);
        CHECK(!bad.ok, "bda invalid low address must fault");
        put_u64(hroot, 0, 0xFFFFFFFFFFFFF000ull);
        CHECK(mem.write(root, hroot.data(), hroot.size(), &err), err.c_str());
        bad = backend->dispatch(k, mem);
        CHECK(!bad.ok, "bda out-of-window address must fault");
    };
    run_bda(cr, "wide");
    run_bda(rtl, "narrow");

    // Breadth shader compiles in both modes; narrow keeps the 64-bit
    // IMAD.WIDE pointer-index path and the guard.
    const std::string bspv = std::string(AURORA_SPV_DIR) + "/bda_breadth.spv";
    aurora::CompileResult bw = compile_file(bspv);
    aurora::CompileResult bn = compile_file(bspv, narrow);
    CHECK(bw.ok, error_text(bw).c_str());
    CHECK(bn.ok, error_text(bn).c_str());
    if (bw.ok && bn.ok) {
        CHECK(bw.uses_bda && bn.uses_bda, "BDA breadth metadata");
        CHECK(bw.local_size[0] == 32 && bn.local_size[0] == 32,
              "BDA breadth local size");
        CHECK(bn.listing.find("IMAD.WIDE") != std::string::npos,
              "narrow BDA dynamic indexing uses IMAD.WIDE");
        CHECK(bn.listing.find("LDG.128") != std::string::npos ||
                  bn.listing.find("STG.128") != std::string::npos,
              "BDA breadth uses 128-bit global vector memory");
        CHECK(bn.listing.find("LDG.U64") != std::string::npos,
              "BDA breadth uses 64-bit scalar memory");
    }

    // Batch-14 K3 breadth: PhysicalStorageBuffer atomics, pointer graphs
    // (pointer phi/select/convert) and barriers compile with explicit words.
    const std::string k3_aspv = std::string(AURORA_SPV_DIR) + "/bda_atomic.spv";
    aurora::CompileResult k3_atom = compile_file(k3_aspv, narrow);
    CHECK(k3_atom.ok, error_text(k3_atom).c_str());
    if (k3_atom.ok) {
        CHECK(k3_atom.listing.find("ATOM") != std::string::npos &&
                  k3_atom.listing.find("CTRL.7") != std::string::npos,
              "BDA atomic emits ATOM plus the BDA guard TRAP");
    }
    for (const char* name : {"bda_graph.spv", "bda_select.spv",
                             "bda_atomics_k3.spv"}) {
        aurora::CompileResult br =
            compile_file(std::string(AURORA_SPV_DIR) + "/" + name, narrow);
        CHECK(br.ok, (std::string(name) + ": " + error_text(br)).c_str());
    }
    aurora::CompileResult k3_ga =
        compile_file(std::string(AURORA_SPV_DIR) + "/bda_atomics_k3.spv", narrow);
    if (k3_ga.ok) {
        CHECK(k3_ga.listing.find("ATOM") != std::string::npos &&
                  k3_ga.listing.find("MEMBAR") != std::string::npos &&
                  k3_ga.listing.find("BAR.SYNC") != std::string::npos,
              "BDA atomics/barriers emit ATOM + MEMBAR + BAR.SYNC");
    }
    // S6.3: PhysicalStorageBuffer atomics, pointer graphs/loops and
    // comparison/difference/pointer-arithmetic ops compile in wide and
    // narrow modes; null/misaligned runtime guards stay active.
    const std::string aspv = std::string(AURORA_SPV_DIR) + "/bda_atomic.spv";
    aurora::CompileResult atom = compile_file(aspv);
    aurora::CompileResult atomn = compile_file(aspv, narrow);
    CHECK(atom.ok, ("BDA atomic shader: " + atom.error).c_str());
    CHECK(atomn.ok, ("BDA atomic narrow: " + atomn.error).c_str());
    if (atom.ok) {
        CHECK(atom.listing.find("ATOM") != std::string::npos,
              "BDA atomic shader emits ATOM");
        CHECK(atom.listing.find("BSSY") != std::string::npos &&
                  atom.listing.find("CTRL.7") != std::string::npos,
              "BDA atomic shader carries the pointer range/alignment guard");
    }
    const std::string gspv = std::string(AURORA_SPV_DIR) + "/bda_graphs.spv";
    aurora::CompileResult graph = compile_file(gspv);
    aurora::CompileResult graphn = compile_file(gspv, narrow);
    CHECK(graph.ok, ("BDA graph shader: " + graph.error).c_str());
    CHECK(graphn.ok, ("BDA graph narrow: " + graphn.error).c_str());
    if (graph.ok) {
        CHECK(graph.listing.find("MOV64") != std::string::npos ||
                  graph.listing.find("SEL64") != std::string::npos,
              "BDA pointer loop lowers through 64-bit pointer phi moves");
        CHECK(graph.listing.find("BSSY") != std::string::npos &&
                  graph.listing.find("CTRL.7") != std::string::npos,
              "BDA graph accesses carry runtime range/alignment guards");
    }
    const std::string apspv = std::string(AURORA_SPV_DIR) + "/bda_atomics.spv";
    aurora::CompileResult batom = compile_file(apspv);
    CHECK(batom.ok, ("BDA atomics/barrier shader: " + batom.error).c_str());
    if (batom.ok) {
        CHECK(batom.listing.find("ATOM.ADD.U32") != std::string::npos &&
                  batom.listing.find("BAR.SYNC") != std::string::npos,
              "BDA atomics shader emits PhysicalStorageBuffer atomic + barrier");
    }
    const std::string pspv = std::string(AURORA_SPV_DIR) + "/bda_ptr_ops.spv";
    const std::vector<uint8_t> pblob = read_file(pspv);
    if (!pblob.empty()) {
        aurora::CompileResult pop = aurora::compile_spirv(
            pblob.data(), pblob.size(), {});
        CHECK(pop.ok, ("BDA pointer ops shader: " + pop.error).c_str());
        if (pop.ok) {
            CHECK(pop.listing.find("SETP.EQ64") != std::string::npos &&
                      pop.listing.find("SETP.NE64") != std::string::npos,
                  "BDA pointer compares lower to 64-bit SETP");
            CHECK(pop.listing.find("DIV64") != std::string::npos ||
                      pop.listing.find("ISUB64") != std::string::npos,
                  "BDA OpPtrDiff lowers to 64-bit difference/division");
            CHECK(pop.listing.find("IADD64") != std::string::npos,
                  "BDA OpPtrAccessChain scales/adds the 64-bit address");
        }
    } else {
        std::printf("  NOTE: bda_ptr_ops.spv absent (spirv-as unavailable)\n");

    }
}

// Descriptor arrays: four storage-buffer descriptors occupy consecutive
// constant-bank slots; a dynamic shader index selects one at run time.
void test_descriptor_indexing() {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/descriptor_indexing.spv";
    aurora::CompileResult cr = compile_file(spv);
    CHECK(cr.ok, error_text(cr).c_str());
    if (!cr.ok) return;
    CHECK(cr.bindings.size() == 2, "descriptor-array binding count");
    CHECK(cr.bindings[0].count == 4, "descriptor array count");
    CHECK(cr.bindings[0].const_bank_offset == 0x100,
          "descriptor array first slot");
    CHECK(cr.bindings[1].const_bank_offset == 0x140,
          "binding after a four-element array");
    CHECK(cr.bindings[1].count == 1, "scalar binding count");

    aurora::Memory mem;
    std::string err;
    uint64_t bufs[4] = {};
    for (uint32_t i = 0; i < 4; ++i) {
        bufs[i] = mem.allocate(256, 16, &err);
        CHECK(bufs[i] != 0, "descriptor-array buffer allocation");
        std::vector<uint8_t> data(16);
        const float x = 10.0f * static_cast<float>(i + 1);
        std::memcpy(data.data(), &x, 4);
        CHECK(mem.write(bufs[i], data.data(), data.size(), &err),
              err.c_str());
    }
    const uint64_t out = mem.allocate(256, 16, &err);
    CHECK(out != 0, "descriptor-array output allocation");

    aurora::Kernel k = make_kernel(cr, 1, addrs({{0, bufs[0]}, {1, out}}), {});
    for (uint32_t i = 1; i < 4; ++i) {
        put_u64(k.constants, 0x100 + 16 * i, bufs[i]);
        put_u64(k.constants, 0x100 + 16 * i + 8, 256);
    }
    auto backend = aurora::make_ref_backend();
    auto run_index = [&](uint32_t idx, float* result) {
        std::vector<uint8_t> push(4);
        put_u32(push, 0, idx);
        std::memcpy(k.constants.data() + aurora::abi::PUSH_CONSTANT,
                    push.data(), push.size());
        aurora::DispatchResult r = backend->dispatch(k, mem);
        if (!r.ok) return false;
        std::vector<uint8_t> hout(4);
        if (!mem.read(out, hout.data(), hout.size(), &err)) return false;
        *result = get_f32(hout, 0);
        return true;
    };
    float result = 0;
    CHECK(run_index(2, &result), "descriptor array index 2 dispatch");
    CHECK(result == 32.0f, "descriptor array index 2 value");
    CHECK(run_index(0, &result), "descriptor array index 0 dispatch");
    CHECK(result == 10.0f, "descriptor array index 0 value");
    // An out-of-range dynamic index selects no slot (zero address) and the
    // backend faults instead of reading an unrelated allocation.
    CHECK(!run_index(7, &result), "descriptor array out-of-range index faults");
}

void test_robust_and_image_arrays() {
    aurora::CompileOptions robust;
    robust.robust_buffer_access = true;

    const std::string rspv =
        std::string(AURORA_SPV_DIR) + "/robust_descriptor.spv";
    aurora::CompileResult rc = compile_file(rspv, robust);
    CHECK(rc.ok, error_text(rc).c_str());
    if (rc.ok) {
        CHECK(rc.bindings.size() == 3, "robust shader binding count");
        CHECK(rc.bindings[0].count == 2 && rc.bindings[0].const_bank_offset == 0x100,
              "robust buffer array slot");
        CHECK(rc.bindings[1].const_bank_offset == 0x120,
              "robust vector slot");
        CHECK(rc.bindings[2].const_bank_offset == 0x130,
              "robust output slot");
        aurora::CompileResult plain = compile_file(rspv);
        CHECK(plain.ok, "robust shader default compile");
        CHECK(plain.code.size() != rc.code.size(),
              "robust option changes buffer access lowering");

        aurora::Memory mem;
        std::string err;
        const uint64_t b0 = mem.allocate(32, 16, &err);
        const uint64_t bvec = mem.allocate(32, 16, &err);
        const uint64_t bout = mem.allocate(48, 16, &err);
        const uint64_t scratch_load = mem.allocate(64, 16, &err);
        const uint64_t scratch_store = mem.allocate(64, 16, &err);
        CHECK(b0 && bvec && bout && scratch_load && scratch_store,
              "robust allocations");
        std::vector<uint32_t> init(16, 0);
        for (uint32_t i = 0; i < 8; ++i) init[i] = 10 + i;
        for (uint32_t i = 0; i < 8; ++i) init[8 + i] = 100 + i;
        CHECK(mem.write(b0, init.data(), 32, &err), "robust b0 init");
        CHECK(mem.write(bvec, init.data() + 8, 32, &err), "robust vec init");
        std::vector<uint8_t> zero(48, 0);
        CHECK(mem.write(bout, zero.data(), zero.size(), &err), "robust out init");
        aurora::Kernel k = make_kernel(
            rc, 1, addrs({{0, b0}, {1, bvec}, {2, bout}}), {});
        put_u64(k.constants, 0x100, b0);
        put_u64(k.constants, 0x108, 32);
        put_u64(k.constants, 0x110, 0);
        put_u64(k.constants, 0x118, 0);
        put_u64(k.constants, 0x120, bvec);
        put_u64(k.constants, 0x128, 32);
        put_u64(k.constants, 0x130, bout);
        put_u64(k.constants, 0x138, 48);
        put_u64(k.constants, aurora::abi::ROBUST_NULL_LOAD_ADDR,
                scratch_load);
        put_u64(k.constants, aurora::abi::ROBUST_NULL_STORE_ADDR,
                scratch_store);
        auto backend = aurora::make_ref_backend();
        auto run = [&](uint32_t idx, uint32_t off, uint32_t val,
                       const std::vector<uint32_t>& expect) {
            std::vector<uint8_t> push(12, 0);
            put_u32(push, 0, idx);
            put_u32(push, 4, off);
            put_u32(push, 8, val);
            std::memcpy(k.constants.data() + aurora::abi::PUSH_CONSTANT,
                        push.data(), push.size());
            aurora::DispatchResult r = backend->dispatch(k, mem);
            if (!r.ok) return false;
            std::vector<uint32_t> out(12, 0);
            if (!mem.read(bout, out.data(), 48, &err)) return false;
            for (size_t i = 0; i < 9; ++i)
                if (out[i] != expect[i]) return false;
            return true;
        };
        CHECK(run(0, 0, 5, {10, 100, 101, 102, 103, 10, 5, 6, 9}),
              "robust in-range execution");
        CHECK(run(1, 0, 7, {0, 6, 7, 8, 9, 0, 0, 8, 11}),
              "robust null element execution");
        CHECK(run(0, 8, 7, {0, 0, 0, 0, 0, 0, 0, 0, 0}),
              "robust out-of-range execution");
    }

    const std::string ispv =
        std::string(AURORA_SPV_DIR) + "/image_arrays.spv";
    aurora::CompileResult ic = compile_file(ispv, robust);
    CHECK(ic.ok, error_text(ic).c_str());
    if (ic.ok) {
        CHECK(ic.local_size[0] == 2, "image array local size");
        CHECK(ic.bindings.size() == 8, "image array binding count");
        CHECK(ic.bindings[0].count == 2 &&
                  ic.bindings[0].const_bank_offset == 0x100,
              "sampled image array slot");
        CHECK(ic.bindings[1].count == 2 &&
                  ic.bindings[1].const_bank_offset == 0x130,
              "storage image array slot reserves trailing null slot");
        CHECK(ic.bindings[7].const_bank_offset == 0x1b0,
              "variable storage image array slot");
        CHECK(ic.bindings[7].count == 2,
              "variable storage image max count");
    }
}

// G5.4.2 bounded runtime descriptor arrays: the SPIR-V front-end uses the
// pipeline-layout descriptorCount for OpTypeRuntimeArray variables and rejects
// the same shader loudly when no layout bound is supplied.
void test_runtime_descriptor_arrays() {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/runtime_arrays.spv";
    const std::vector<uint8_t> fixed = read_file(spv);
    CHECK(!fixed.empty(), "read runtime_arrays.spv");
    const std::vector<uint8_t> runtime =
        patch_descriptor_arrays_to_runtime(fixed);
    CHECK(!runtime.empty(), "patch runtime_arrays.spv to OpTypeRuntimeArray");

    aurora::CompileResult missing = aurora::compile_spirv(
        runtime.data(), runtime.size(), aurora::CompileOptions{});
    CHECK(!missing.ok, "runtime descriptor array without layout bound fails");
    CHECK(missing.error.find("runtime") != std::string::npos &&
              missing.error.find("descriptorCount") != std::string::npos,
          "runtime array rejection names pipeline layout descriptorCount");

    aurora::CompileOptions opts;
    opts.binding_counts[{0, 0}] = 4;
    opts.binding_counts[{0, 1}] = 4;
    opts.binding_counts[{0, 2}] = 4;
    opts.binding_counts[{0, 7}] = 4;
    aurora::CompileResult cr =
        aurora::compile_spirv(runtime.data(), runtime.size(), opts);
    CHECK(cr.ok, error_text(cr).c_str());
    if (!cr.ok) return;
    CHECK(cr.bindings.size() == 8, "runtime array binding count");
    CHECK(cr.bindings[0].runtime_array && cr.bindings[0].count == 4 &&
              cr.bindings[0].const_bank_offset == 0x100,
          "runtime buffer array metadata");
    CHECK(cr.bindings[1].runtime_array && cr.bindings[1].count == 4 &&
              cr.bindings[1].const_bank_offset == 0x140,
          "runtime sampled-image array metadata");
    CHECK(cr.bindings[2].runtime_array && cr.bindings[2].count == 4 &&
              cr.bindings[2].const_bank_offset == 0x190,
          "runtime storage-image array metadata reserves null slot");
    CHECK(cr.bindings[7].runtime_array && cr.bindings[7].count == 4,
          "runtime variable-count buffer array metadata");

    // Execute the runtime-buffer path on RefBackend: the runtime array uses
    // the same bounded slot selection as a fixed array.
    const std::string dspv =
        std::string(AURORA_SPV_DIR) + "/descriptor_indexing.spv";
    const std::vector<uint8_t> rfixed = read_file(dspv);
    const std::vector<uint8_t> rblob =
        patch_descriptor_arrays_to_runtime(rfixed);
    CHECK(!rblob.empty(), "patch descriptor_indexing.spv to runtime");
    aurora::CompileOptions ropts;
    ropts.binding_counts[{0, 0}] = 4;
    aurora::CompileResult rcr =
        aurora::compile_spirv(rblob.data(), rblob.size(), ropts);
    CHECK(rcr.ok, error_text(rcr).c_str());
    if (!rcr.ok) return;
    CHECK(rcr.bindings.size() == 2 && rcr.bindings[0].runtime_array &&
              rcr.bindings[0].count == 4 &&
              rcr.bindings[1].const_bank_offset == 0x140,
          "runtime descriptor-indexing metadata");
    aurora::Memory mem;
    std::string err;
    uint64_t bufs[4] = {};
    for (uint32_t i = 0; i < 4; ++i) {
        bufs[i] = mem.allocate(256, 16, &err);
        CHECK(bufs[i] != 0, "runtime array buffer allocation");
        std::vector<uint8_t> data(16);
        const float x = 20.0f * static_cast<float>(i + 1);
        std::memcpy(data.data(), &x, 4);
        CHECK(mem.write(bufs[i], data.data(), data.size(), &err),
              err.c_str());
    }
    const uint64_t out = mem.allocate(256, 16, &err);
    aurora::Kernel k = make_kernel(rcr, 1, addrs({{0, bufs[0]}, {1, out}}), {});
    for (uint32_t i = 1; i < 4; ++i) {
        put_u64(k.constants, 0x100 + 16 * i, bufs[i]);
        put_u64(k.constants, 0x100 + 16 * i + 8, 256);
    }
    auto backend = aurora::make_ref_backend();
    auto run_index = [&](uint32_t idx, float* result) {
        std::vector<uint8_t> push(4);
        put_u32(push, 0, idx);
        std::memcpy(k.constants.data() + aurora::abi::PUSH_CONSTANT,
                    push.data(), push.size());
        aurora::DispatchResult r = backend->dispatch(k, mem);
        if (!r.ok) return false;
        std::vector<uint8_t> hout(4);
        if (!mem.read(out, hout.data(), hout.size(), &err)) return false;
        *result = get_f32(hout, 0);
        return true;
    };
    float result = 0;
    CHECK(run_index(3, &result) && result == 83.0f,
          "runtime array index 3 selects fourth slot");
    CHECK(run_index(1, &result) && result == 41.0f,
          "runtime array index 1 selects second slot");
    CHECK(!run_index(4, &result), "runtime array out-of-range index faults");

    // Runtime image arrays use the 2..32 element range bound by the layout.
    const std::string bspv =
        std::string(AURORA_SPV_DIR) + "/runtime_bad_image.spv";
    const std::vector<uint8_t> bad_blob =
        patch_descriptor_arrays_to_runtime(read_file(bspv));
    CHECK(!bad_blob.empty(), "patch runtime_bad_image.spv");
    aurora::CompileOptions bad_opts;
    bad_opts.binding_counts[{0, 0}] = 1;
    aurora::CompileResult bad = aurora::compile_spirv(
        bad_blob.data(), bad_blob.size(), bad_opts);
    CHECK(!bad.ok &&
              bad.error.find("must have 2..32 elements") != std::string::npos,
          "runtime image array layout count 1 rejected loudly");
}

// G5.xa bounded R32_UINT storage images: positive shader metadata/lowering
// and loud negative format/op diagnostics.
void test_storage_image_r32() {
    const std::string r32 =
        std::string(AURORA_SPV_DIR) + "/storage_image_r32.spv";
    aurora::CompileResult cr = compile_file(r32);
    CHECK(cr.ok, error_text(cr).c_str());
    if (cr.ok) {
        CHECK(cr.bindings.size() == 5, "R32 storage-image binding count");
        if (cr.bindings.size() == 5) {
            for (uint32_t i = 0; i < 3; ++i) {
                CHECK(cr.bindings[i].kind ==
                          aurora::BindingSlot::Kind::StorageImage,
                      "R32 binding is a storage image");
                CHECK(cr.bindings[i].storage_format ==
                          aurora::BindingSlot::StorageFormat::R32Uint,
                      "R32 binding records R32_UINT format");
            }
            for (uint32_t i = 3; i < 5; ++i)
                CHECK(cr.bindings[i].kind ==
                          aurora::BindingSlot::Kind::Buffer,
                      "R32 scratch binding is a storage buffer");
        }
        for (const char* op :
             {"ATOM.ADD.U32", "ATOM.MIN.U32", "ATOM.MAX.U32",
              "ATOM.AND.U32", "ATOM.OR.U32", "ATOM.XOR.U32",
              "ATOM.EXCH.U32", "ATOM.CAS.U32"})
            CHECK(cr.listing.find(op) != std::string::npos,
                  (std::string("R32 lowering emits ") + op).c_str());
        CHECK(cr.listing.find("LDG.U32") != std::string::npos &&
                  cr.listing.find("STG.U32") != std::string::npos,
              "R32 lowering emits LDG/STG.U32");
    }

    const std::vector<uint8_t> badfmt = read_file(
        std::string(AURORA_SPV_DIR) + "/storage_image_r32_bad_format.spv");
    if (!badfmt.empty()) {
        aurora::CompileResult bad =
            aurora::compile_spirv(badfmt.data(), badfmt.size());
        CHECK(!bad.ok, "unsupported RGBA32UI storage image rejected");
        CHECK(bad.error.find("format 16") != std::string::npos &&
                  bad.error.find("SINT/SFLOAT") != std::string::npos &&
                  bad.error.find("RGBA16F") != std::string::npos,
              "unsupported format diagnostic names the format and slice");
    }
    const std::vector<uint8_t> fatomic = read_file(
        std::string(AURORA_SPV_DIR) +
        "/storage_image_rgba8_float_atomic.spv");
    if (!fatomic.empty()) {
        aurora::CompileResult bad =
            aurora::compile_spirv(fatomic.data(), fatomic.size());
        CHECK(!bad.ok, "float image atomic opcode rejected loudly");
        CHECK(bad.error.find("not supported") != std::string::npos,
              "float image atomic diagnostic is explicit");
    }
    std::vector<uint8_t> isub = read_file(r32);
    CHECK(!isub.empty(), "R32 SPIR-V present for opcode patch");
    if (patch_spirv_opcode(isub, 234, 235)) {  // AtomicIAdd -> AtomicISub
        aurora::CompileResult ok =
            aurora::compile_spirv(isub.data(), isub.size());
        CHECK(ok.ok, error_text(ok).c_str());
        CHECK(ok.listing.find("ATOM.ADD.U32") != std::string::npos,
              "image AtomicISub lowers to ATOM.ADD of the negation");
    } else {
        CHECK(false, "could not patch R32 SPIR-V OpAtomicIAdd");
    }
    std::vector<uint8_t> smin = read_file(r32);
    if (patch_spirv_opcode(smin, 237, 236)) {  // AtomicUMin -> AtomicSMin
        aurora::CompileResult bad =
            aurora::compile_spirv(smin.data(), smin.size());
        CHECK(!bad.ok, "signed image AtomicSMin on R32_UINT rejected loudly");
        CHECK(bad.error.find("R32_SINT") != std::string::npos,
              "signed image atomic diagnostic names the signed image slice");
    } else {
        CHECK(false, "could not patch R32 SPIR-V OpAtomicUMin");
    }
    std::printf("  storage_image_r32: 11 AISA atomics + format/op negatives ok\n");
}

// G5.xc bounded R32_SINT and RGBA16F storage-image metadata/lowering.
void test_storage_image_g5xc() {
    const std::string sint_path =
        std::string(AURORA_SPV_DIR) + "/storage_image_r32sint.spv";
    aurora::CompileResult sint = compile_file(sint_path);
    CHECK(sint.ok, error_text(sint).c_str());
    if (sint.ok) {
        CHECK(sint.bindings.size() == 3, "R32_SINT binding count");
        if (sint.bindings.size() == 3) {
            for (uint32_t i = 0; i < 2; ++i)
                CHECK(sint.bindings[i].kind ==
                          aurora::BindingSlot::Kind::StorageImage &&
                          sint.bindings[i].storage_format ==
                              aurora::BindingSlot::StorageFormat::R32Sint,
                      "R32_SINT binding metadata");
            CHECK(sint.bindings[2].kind ==
                      aurora::BindingSlot::Kind::Buffer,
                  "R32_SINT output buffer binding");
        }
        CHECK(sint.listing.find("LDG.U32") != std::string::npos &&
                  sint.listing.find("STG.U32") != std::string::npos,
              "R32_SINT lowering emits LDG/STG.U32");
        CHECK(sint.listing.find("ATOM") == std::string::npos,
              "R32_SINT lowering emits no image atomics");
    }
    const std::string f16_path =
        std::string(AURORA_SPV_DIR) + "/storage_image_rgba16f.spv";
    aurora::CompileResult f16 = compile_file(f16_path);
    CHECK(f16.ok, error_text(f16).c_str());
    if (f16.ok) {
        CHECK(f16.bindings.size() == 4, "RGBA16F binding count");
        if (f16.bindings.size() == 4) {
            for (uint32_t i = 0; i < 2; ++i)
                CHECK(f16.bindings[i].kind ==
                          aurora::BindingSlot::Kind::StorageImage &&
                          f16.bindings[i].storage_format ==
                              aurora::BindingSlot::StorageFormat::Rgba16f,
                      "RGBA16F binding metadata");
            for (uint32_t i = 2; i < 4; ++i)
                CHECK(f16.bindings[i].kind ==
                          aurora::BindingSlot::Kind::Buffer,
                      "RGBA16F buffer bindings");
        }
        CHECK(f16.listing.find("LDG.U32") != std::string::npos &&
                  f16.listing.find("STG.U32") != std::string::npos &&
                  f16.listing.find("CLZ") != std::string::npos,
              "RGBA16F lowering uses guarded LDG/STG.U32 and integer CLZ");
        CHECK(f16.listing.find("F2F") == std::string::npos,
              "RGBA16F lowering avoids RTL-unsupported F2F");
    }
    const std::vector<uint8_t> satomic = read_file(
        std::string(AURORA_SPV_DIR) +
        "/storage_image_r32sint_atomic.spv");
    if (!satomic.empty()) {
        aurora::CompileResult okc =
            aurora::compile_spirv(satomic.data(), satomic.size());
        CHECK(okc.ok, "R32_SINT image atomics compile");
        if (okc.ok) {
            CHECK(okc.bindings.size() == 4 &&
                      okc.bindings[2].kind ==
                          aurora::BindingSlot::Kind::StorageImage &&
                      okc.bindings[2].storage_format ==
                          aurora::BindingSlot::StorageFormat::R32Sint,
                  "R32_SINT atomic binding metadata");
            CHECK(okc.listing.find("ATOM.ADD.S32") != std::string::npos &&
                      okc.listing.find("ATOM.MIN.S32") != std::string::npos &&
                      okc.listing.find("ATOM.MAX.S32") != std::string::npos,
                  "R32_SINT lowering emits signed ATOM.S32 selectors");
        }
        std::vector<uint8_t> badblob = satomic;
        CHECK(patch_spirv_opcode(badblob, 234, 237),  // Add -> UMin
              "patch R32_SINT AtomicIAdd to AtomicUMin");
        aurora::CompileResult bad =
            aurora::compile_spirv(badblob.data(), badblob.size());
        CHECK(!bad.ok, "unsigned selector on R32_SINT rejected");
        CHECK(bad.error.find("unsigned image atomic opcode") != std::string::npos,
              "R32_SINT atomic rejection names the signed op matrix");
    }
    // S6.1 packed RGBA8 integer formats: metadata/lowering and negatives.
    for (const auto& c : std::vector<std::pair<const char*, bool>>{
             {"storage_image_rgba8_uint.spv", false},
             {"storage_image_rgba8_sint.spv", true}}) {
        const std::vector<uint8_t> blob =
            read_file(std::string(AURORA_SPV_DIR) + "/" + c.first);
        if (blob.empty()) continue;
        aurora::CompileResult r =
            aurora::compile_spirv(blob.data(), blob.size());
        CHECK(r.ok, (std::string(c.first) + ": " + error_text(r)).c_str());
        if (!r.ok) continue;
        CHECK(r.bindings.size() == 3 &&
                  r.bindings[0].storage_format ==
                      (c.second
                           ? aurora::BindingSlot::StorageFormat::Rgba8Sint
                           : aurora::BindingSlot::StorageFormat::Rgba8Uint) &&
                  r.bindings[1].storage_format ==
                      (c.second
                           ? aurora::BindingSlot::StorageFormat::Rgba8Sint
                           : aurora::BindingSlot::StorageFormat::Rgba8Uint),
              "RGBA8 integer binding format metadata");
        CHECK(r.listing.find("LDG.U32") != std::string::npos &&
                  r.listing.find("STG.U32") != std::string::npos &&
                  r.listing.find("ATOM") == std::string::npos,
              "RGBA8 integer lowering uses guarded LDG/STG.U32 and no atomics");
    }
    {
        std::vector<uint8_t> blob = read_file(
            std::string(AURORA_SPV_DIR) + "/storage_image_r32.spv");
        if (!blob.empty() &&
            patch_spirv_type_image_format(blob, 32)) {  // Rgba8ui
            aurora::CompileResult bad =
                aurora::compile_spirv(blob.data(), blob.size());
            CHECK(!bad.ok, "RGBA8_UINT image atomic rejected loudly");
            CHECK(bad.error.find("R32_UINT") != std::string::npos &&
                      bad.error.find("R32_SINT") != std::string::npos,
                  "RGBA8 atomic diagnostic names the scalar-R32 atomic slice");
        } else {
            CHECK(false, "could not patch R32 SPIR-V OpTypeImage format");
        }

    }
    const std::vector<uint8_t> fatomic = read_file(
        std::string(AURORA_SPV_DIR) +
        "/storage_image_rgba16f_float_atomic.spv");
    if (!fatomic.empty()) {
        aurora::CompileResult bad =
            aurora::compile_spirv(fatomic.data(), fatomic.size());
        CHECK(!bad.ok, "RGBA16F float image atomic rejected");
        CHECK(bad.error.find("R32_UINT") != std::string::npos &&
                  bad.error.find("atomics") != std::string::npos,
              "RGBA16F atomic diagnostic names the bounded atomics slice");
    }
    std::printf("  storage_image_g5xc: R32_SINT + RGBA16F + RGBA8 integer metadata/lowering/negatives ok\n");
}

// Bounded 1D/1D_ARRAY storage images: metadata/storage_1d lowering and
// loud coordinate/dimension negatives.
void test_storage_image_1d() {
    const std::string dir = AURORA_SPV_DIR;
    {
        aurora::CompileResult u = compile_file(
            dir + "/storage_image_1d_unorm.spv");
        CHECK(u.ok, error_text(u).c_str());
        if (u.ok) {
            CHECK(u.bindings.size() == 3, "1D unorm storage binding count");
            if (u.bindings.size() == 3) {
                for (uint32_t i = 0; i < 2; ++i) {
                    const aurora::BindingSlot& b = u.bindings[i];
                    CHECK(b.kind ==
                              aurora::BindingSlot::Kind::StorageImage &&
                              b.storage_format ==
                                  aurora::BindingSlot::StorageFormat::Rgba8Unorm &&
                              b.storage_1d && !b.storage_arrayed,
                          "1D RGBA8_UNORM storage metadata");
                }
                CHECK(u.bindings[2].kind ==
                          aurora::BindingSlot::Kind::Buffer,
                      "1D unorm output buffer");
            }
            CHECK(u.listing.find("LDG.U32") != std::string::npos &&
                      u.listing.find("STG.U32") != std::string::npos &&
                      u.listing.find("ATOM") == std::string::npos,
                  "1D unorm lowers to guarded LDG/STG without atomics");
        }
    }
    {
        aurora::CompileResult r = compile_file(
            dir + "/storage_image_1d_u32.spv");
        CHECK(r.ok, error_text(r).c_str());
        if (r.ok) {
            CHECK(r.bindings.size() == 4, "1D R32_UINT binding count");
            if (r.bindings.size() == 4) {
                for (uint32_t i = 0; i < 3; ++i) {
                    const aurora::BindingSlot& b = r.bindings[i];
                    CHECK(b.kind ==
                              aurora::BindingSlot::Kind::StorageImage &&
                              b.storage_format ==
                                  aurora::BindingSlot::StorageFormat::R32Uint &&
                              b.storage_1d && !b.storage_arrayed,
                          "1D R32_UINT storage metadata");
                }
                CHECK(r.bindings[3].kind ==
                          aurora::BindingSlot::Kind::Buffer,
                      "1D R32_UINT output buffer");
            }
            for (const char* op :
                 {"ATOM.ADD.U32", "ATOM.MIN.U32", "ATOM.MAX.U32",
                  "ATOM.AND.U32", "ATOM.OR.U32", "ATOM.XOR.U32",
                  "ATOM.EXCH.U32", "ATOM.CAS.U32"})
                CHECK(r.listing.find(op) != std::string::npos,
                      (std::string("1D R32_UINT emits ") + op).c_str());
            CHECK(r.listing.find("LDG.U32") != std::string::npos &&
                      r.listing.find("STG.U32") != std::string::npos,
                  "1D R32_UINT emits LDG/STG.U32");
        }
    }
    {
        aurora::CompileResult a = compile_file(
            dir + "/storage_image_1d_array_r32i.spv");
        CHECK(a.ok, error_text(a).c_str());
        if (a.ok) {
            CHECK(a.bindings.size() == 4, "1D_ARRAY R32_SINT binding count");
            if (a.bindings.size() == 4) {
                for (uint32_t i = 0; i < 3; ++i) {
                    const aurora::BindingSlot& b = a.bindings[i];
                    CHECK(b.kind ==
                              aurora::BindingSlot::Kind::StorageImage &&
                              b.storage_format ==
                                  aurora::BindingSlot::StorageFormat::R32Sint &&
                              b.storage_1d && b.storage_arrayed,
                          "1D_ARRAY R32_SINT storage metadata");
                }
                CHECK(a.bindings[3].kind ==
                          aurora::BindingSlot::Kind::Buffer,
                      "1D_ARRAY R32_SINT output buffer");
            }
            CHECK(a.listing.find("LDG.U32") != std::string::npos &&
                      a.listing.find("STG.U32") != std::string::npos &&
                      a.listing.find("ATOM.ADD.S32") != std::string::npos &&
                      a.listing.find("ATOM.MIN.S32") != std::string::npos &&
                      a.listing.find("ATOM.MAX.S32") != std::string::npos,
                  "1D_ARRAY R32_SINT emits guarded LDG/STG and signed atomics");
        }
    }
    {
        aurora::CompileResult f = compile_file(
            dir + "/storage_image_1d_formats.spv");
        CHECK(f.ok, error_text(f).c_str());
        if (f.ok) {
            CHECK(f.bindings.size() == 8, "1D format matrix binding count");
            const aurora::BindingSlot::StorageFormat want[7] = {
                aurora::BindingSlot::StorageFormat::Rgba16f,
                aurora::BindingSlot::StorageFormat::R32Sfloat,
                aurora::BindingSlot::StorageFormat::Rgba8Uint,
                aurora::BindingSlot::StorageFormat::Rgba8Sint,
                aurora::BindingSlot::StorageFormat::R16Uint,
                aurora::BindingSlot::StorageFormat::Rg16Sint,
                aurora::BindingSlot::StorageFormat::R8Uint,
            };
            if (f.bindings.size() == 8) {
                for (uint32_t i = 0; i < 7; ++i) {
                    const aurora::BindingSlot& b = f.bindings[i];
                    CHECK(b.kind ==
                              aurora::BindingSlot::Kind::StorageImage &&
                              b.storage_format == want[i] && b.storage_1d &&
                              !b.storage_arrayed,
                          "1D storage format matrix metadata");
                }
                CHECK(f.bindings[7].kind ==
                          aurora::BindingSlot::Kind::Buffer,
                      "1D storage format matrix output buffer");
            }
            CHECK(f.listing.find("LDG.U32") != std::string::npos &&
                      f.listing.find("STG.U32") != std::string::npos &&
                      f.listing.find("ATOM.AND.U32") != std::string::npos &&
                      f.listing.find("ATOM.OR.U32") != std::string::npos,
                  "1D format matrix uses guarded LDG/STG and narrow-word "
                  "ATOM AND/OR");
        }
    }
    {
        std::vector<uint8_t> blob = read_file(
            dir + "/storage_image_1d_unorm.spv");
        if (!blob.empty() && patch_spirv_type_image_dim(blob, 2)) {
            aurora::CompileResult bad =
                aurora::compile_spirv(blob.data(), blob.size());
            CHECK(!bad.ok, "scalar 3D storage image coordinate rejected");
            CHECK(bad.error.find("storage 3D image coordinate must be an "
                                 "ivec3") != std::string::npos,
                  "3D storage coordinate diagnostic names ivec3");
        } else {
            CHECK(false, "could not patch 1D storage image to 3D");
        }
    }
    {
        std::vector<uint8_t> blob = read_file(
            dir + "/storage_image_1d_unorm.spv");
        if (!blob.empty() && patch_spirv_type_image_arrayed(blob, 1)) {
            aurora::CompileResult bad =
                aurora::compile_spirv(blob.data(), blob.size());
            CHECK(!bad.ok, "scalar coordinate on 1D_ARRAY storage rejected");
            CHECK(bad.error.find("storage 1D array image coordinate must be an "
                                 "ivec2 (x, layer)") != std::string::npos,
                  "1D_ARRAY scalar coordinate diagnostic is explicit");
        } else {
            CHECK(false, "could not patch 1D storage image arrayed bit");
        }
    }
    std::printf("  storage_image_1d: 1D/1D_ARRAY metadata + format matrix "
                "lowering/negatives ok\n");
}

// Bounded Vulkan texel buffers: SPIR-V metadata/lowering and loud negatives.
void test_texel_buffers() {
    const std::string spv_dir = AURORA_SPV_DIR;
    const std::string uni_path = spv_dir + "/texel_buffer_uniform.spv";
    const std::string u32_path = spv_dir + "/texel_buffer_storage_u32.spv";
    const std::string s32_path = spv_dir + "/texel_buffer_storage_s32.spv";
    const std::string bad_path =
        spv_dir + "/texel_buffer_storage_bad_format.spv";

    aurora::CompileResult uni = compile_file(uni_path);
    CHECK(uni.ok, error_text(uni).c_str());
    if (uni.ok) {
        CHECK(uni.bindings.size() == 4, "uniform texel binding count");
        if (uni.bindings.size() == 4) {
            for (uint32_t i = 0; i < 3; ++i) {
                CHECK(uni.bindings[i].kind ==
                          aurora::BindingSlot::Kind::UniformTexelBuffer,
                      "uniform texel binding kind");
                CHECK(uni.bindings[i].set == 0 && uni.bindings[i].binding == i,
                      "uniform texel binding index");
            }
            CHECK(uni.bindings[0].sampled ==
                          aurora::BindingSlot::SampledType::Float &&
                      uni.bindings[0].storage_format ==
                          aurora::BindingSlot::StorageFormat::R32Sfloat,
                  "uniform float samplerBuffer metadata");
            CHECK(uni.bindings[1].sampled ==
                          aurora::BindingSlot::SampledType::Uint &&
                      uni.bindings[1].storage_format ==
                          aurora::BindingSlot::StorageFormat::R32Uint,
                  "uniform uint samplerBuffer metadata");
            CHECK(uni.bindings[2].sampled ==
                          aurora::BindingSlot::SampledType::Sint &&
                      uni.bindings[2].storage_format ==
                          aurora::BindingSlot::StorageFormat::R32Sint,
                  "uniform int samplerBuffer metadata");
            CHECK(uni.bindings[3].kind ==
                      aurora::BindingSlot::Kind::Buffer,
                  "uniform texel buffer output binding");
        }
        CHECK(uni.listing.find("LDG.U32") != std::string::npos &&
                  uni.listing.find("LDC") != std::string::npos,
              "uniform texel fetch lowers to LDC descriptor + guarded LDG");
        CHECK(uni.listing.find("TEX") == std::string::npos &&
                  uni.listing.find("TLD") == std::string::npos,
              "uniform texel buffer avoids the TEX/TLD sampled path");
    }

    aurora::CompileResult u32 = compile_file(u32_path);
    CHECK(u32.ok, error_text(u32).c_str());
    if (u32.ok) {
        CHECK(u32.bindings.size() == 4, "storage u32 texel binding count");
        for (uint32_t i = 0; i < 3 && i < u32.bindings.size(); ++i)
            CHECK(u32.bindings[i].kind ==
                          aurora::BindingSlot::Kind::StorageTexelBuffer &&
                      u32.bindings[i].storage_format ==
                          aurora::BindingSlot::StorageFormat::R32Uint,
                  "storage u32 texel binding metadata");
        for (const char* op :
             {"ATOM.ADD.U32", "ATOM.MIN.U32", "ATOM.MAX.U32",
              "ATOM.AND.U32", "ATOM.OR.U32", "ATOM.XOR.U32",
              "ATOM.EXCH.U32", "ATOM.CAS.U32"})
            CHECK(u32.listing.find(op) != std::string::npos,
                  (std::string("storage texel lowering emits ") + op).c_str());
        CHECK(u32.listing.find("LDG.U32") != std::string::npos &&
                  u32.listing.find("STG.U32") != std::string::npos,
              "storage u32 texel load/store lowers to guarded LDG/STG");
    }

    aurora::CompileResult s32 = compile_file(s32_path);
    CHECK(s32.ok, error_text(s32).c_str());
    if (s32.ok) {
        CHECK(s32.bindings.size() == 4, "storage s32 texel binding count");
        for (uint32_t i = 0; i < 3 && i < s32.bindings.size(); ++i)
            CHECK(s32.bindings[i].kind ==
                          aurora::BindingSlot::Kind::StorageTexelBuffer &&
                      s32.bindings[i].storage_format ==
                          aurora::BindingSlot::StorageFormat::R32Sint,
                  "storage s32 texel binding metadata");
        CHECK(s32.listing.find("ATOM.ADD.S32") != std::string::npos &&
                  s32.listing.find("ATOM.MIN.S32") != std::string::npos &&
                  s32.listing.find("ATOM.MAX.S32") != std::string::npos,
              "storage s32 texel lowering emits signed ATOMS");
    }

    struct FmtShaderCase {
        const char* file;
        aurora::BindingSlot::StorageFormat fmt;
        bool needs_clz;
    };
    const FmtShaderCase kFmtShaders[] = {
        {"texel_buffer_storage_rgba8.spv",
         aurora::BindingSlot::StorageFormat::Rgba8Unorm, false},
        {"texel_buffer_storage_rgba16f.spv",
         aurora::BindingSlot::StorageFormat::Rgba16f, true},
        {"texel_buffer_storage_r32f.spv",
         aurora::BindingSlot::StorageFormat::R32Sfloat, false},
    };
    for (const FmtShaderCase& fc : kFmtShaders) {
        aurora::CompileResult fmts =
            compile_file(spv_dir + "/" + fc.file);
        CHECK(fmts.ok,
              (std::string(fc.file) + ": " + error_text(fmts)).c_str());
        if (!fmts.ok) continue;
        CHECK(fmts.bindings.size() == 3,
              "storage format texel binding count");
        for (uint32_t i = 0; i < 2 && i < fmts.bindings.size(); ++i)
            CHECK(fmts.bindings[i].kind ==
                          aurora::BindingSlot::Kind::StorageTexelBuffer &&
                      fmts.bindings[i].storage_format == fc.fmt,
                  "storage texel buffer format metadata");
        CHECK(fmts.listing.find("LDG.U32") != std::string::npos &&
                  fmts.listing.find("STG.U32") != std::string::npos,
              "storage format texel buffer emits guarded LDG/STG.U32");
        if (fc.needs_clz)
            CHECK(fmts.listing.find("CLZ") != std::string::npos,
                  "RGBA16F texel buffer reuses integer conversion lowering");
    }

    {
        std::vector<uint8_t> bad = read_file(bad_path);
        CHECK(!bad.empty(), "bad-format texel shader present");
        if (!bad.empty()) {
            aurora::CompileResult br =
                aurora::compile_spirv(bad.data(), bad.size());
            CHECK(!br.ok, "RGBA16_SNORM storage texel buffer rejected loudly");
            CHECK(br.error.find("bounded texel formats") != std::string::npos,
                  "texel format rejection names the bounded slice");
        }
    }
    {
        std::vector<uint8_t> blob = read_file(uni_path);
        CHECK(!blob.empty(), "uniform texel SPIR-V present");
        if (!blob.empty() && patch_spirv_opcode(blob, 95, 98)) {
            aurora::CompileResult br =
                aurora::compile_spirv(blob.data(), blob.size());
            CHECK(!br.ok, "OpImageRead on a uniform texel buffer rejected");
            CHECK(br.error.find("OpImageRead requires a storage texel buffer") !=
                      std::string::npos,
                  "uniform read diagnostic names the storage texel slice");
        } else {
            CHECK(false, "could not patch uniform OpImageFetch -> OpImageRead");
        }
    }
    {
        std::vector<uint8_t> blob = read_file(uni_path);
        if (!blob.empty() && patch_spirv_type_image_dim(blob, 4)) {
            aurora::CompileResult br =
                aurora::compile_spirv(blob.data(), blob.size());
            CHECK(!br.ok, "OpTypeImage Dim=Rect rejected loudly");
            CHECK(br.error.find("outside the sampled") != std::string::npos,
                  "unsupported image dimension diagnostic is explicit");
        } else {
            CHECK(false, "could not patch OpTypeImage Dim");
        }
    }
    {
        std::vector<uint8_t> blob = read_file(u32_path);
        if (!blob.empty() && patch_spirv_type_image_format(blob, 38)) {
            aurora::CompileResult br =
                aurora::compile_spirv(blob.data(), blob.size());
            CHECK(!br.ok, "R16_UINT storage texel buffer rejected loudly");
            CHECK(br.error.find("bounded texel formats") != std::string::npos,
                  "unsupported texel format diagnostic is explicit");
        } else {
            CHECK(false, "could not patch texel OpTypeImage format");
        }
    }
    {
        std::vector<uint8_t> blob = read_file(u32_path);
        if (!blob.empty() && patch_spirv_type_image_format(blob, 24)) {
            aurora::CompileResult br =
                aurora::compile_spirv(blob.data(), blob.size());
            CHECK(!br.ok, "signed format on unsigned texel image rejected");
            CHECK(br.error.find("matching 32-bit signed/unsigned") !=
                      std::string::npos,
                  "texel sampled-type/format mismatch is explicit");
        } else {
            CHECK(false, "could not patch texel format to R32i");
        }
    }
    {
        std::vector<uint8_t> blob = read_file(u32_path);
        if (!blob.empty() && patch_spirv_opcode(blob, 237, 236)) {
            aurora::CompileResult br =
                aurora::compile_spirv(blob.data(), blob.size());
            CHECK(!br.ok, "signed image atomic on R32_UINT texel rejected");
            CHECK(br.error.find("R32_SINT") != std::string::npos,
                  "unsigned texel atomic diagnostic names R32_SINT");
        } else {
            CHECK(false, "could not patch texel AtomicUMin");
        }
    }
    {
        std::vector<uint8_t> blob = read_file(s32_path);
        if (!blob.empty() && patch_spirv_opcode(blob, 234, 237)) {
            aurora::CompileResult br =
                aurora::compile_spirv(blob.data(), blob.size());
            CHECK(!br.ok, "unsigned image atomic on R32_SINT texel rejected");
            CHECK(br.error.find("unsigned image atomic opcode") !=
                      std::string::npos,
                  "signed texel atomic diagnostic is explicit");
        } else {
            CHECK(false, "could not patch texel AtomicIAdd");
        }
    }
    std::printf("  texel_buffers: uniform/storage metadata, lowering and "
                "format/op negatives ok\n");
}

// Core Vulkan 1.2 shaderOutputViewportIndex layout and negative matrix.
void test_viewport_index() {
    const auto check_meta = [&](const char* file, bool point_size,
                                uint32_t vp_off, uint32_t out_stride) {
        const std::string path = std::string(AURORA_SPV_DIR) + "/" + file;
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok, (std::string(file) + ": " + error_text(cr)).c_str());
        if (!cr.ok) return;
        CHECK(cr.graphics.stage == aurora::GraphicsInfo::Vertex,
              (std::string(file) + ": vertex metadata").c_str());
        CHECK(cr.graphics.has_viewport_index,
              (std::string(file) + ": has_viewport_index").c_str());
        CHECK(cr.graphics.viewport_index_offset == vp_off,
              (std::string(file) + ": viewport index offset").c_str());
        CHECK(cr.graphics.has_point_size == point_size &&
                  cr.graphics.point_size_offset == (point_size ? 16u : 0u),
              (std::string(file) + ": point size slot layout").c_str());
        CHECK(cr.graphics.output_stride == out_stride,
              (std::string(file) + ": output record stride").c_str());
        CHECK(cr.graphics.output_locations.size() == 1 &&
                  cr.graphics.output_locations[0] == 0,
              (std::string(file) + ": varying location 0").c_str());
        CHECK(!cr.code.empty(), (std::string(file) + ": AISA emitted").c_str());
    };
    check_meta("viewport_index.vert.spv", false, 16, 48);
    check_meta("viewport_index_ext.vert.spv", false, 16, 48);
    check_meta("viewport_index_pointsize.vert.spv", true, 32, 64);

    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/viewport_index_frag_in.frag.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(!cr.ok, "fragment ViewportIndex input rejected");
        CHECK(cr.error.find("ViewportIndex") != std::string::npos &&
                  cr.error.find("fragment") != std::string::npos,
              "fragment ViewportIndex diagnostic");
    }
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/vp_index_frag_out.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(!cr.ok, "fragment ViewportIndex output rejected");
        CHECK(cr.error.find("ViewportIndex") != std::string::npos &&
                  cr.error.find("vertex shaders") != std::string::npos,
              "fragment ViewportIndex output diagnostic");
    }
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/vp_index_unwritten_vert.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(!cr.ok, "unwritten vertex ViewportIndex rejected");
        CHECK(cr.error.find("gl_ViewportIndex") != std::string::npos &&
                  cr.error.find("never writes") != std::string::npos,
              "unwritten vertex ViewportIndex diagnostic");
    }
    std::printf("  viewport_index: metadata/layout + negative builtin matrix ok\n");
}

// Vertex-stage BuiltIn Layer output (shaderOutputLayer) metadata/layout and
// negative declaration/stage matrix.
void test_layer_output() {
    const auto check_vertex_meta = [&](const char* file, bool point_size,
                                       bool viewport_index,
                                       uint32_t layer_off,
                                       uint32_t out_stride) {
        const std::string path = std::string(AURORA_SPV_DIR) + "/" + file;
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok, (std::string(file) + ": " + error_text(cr)).c_str());
        if (!cr.ok) return;
        CHECK(cr.graphics.stage == aurora::GraphicsInfo::Vertex,
              (std::string(file) + ": vertex metadata").c_str());
        CHECK(cr.graphics.has_layer,
              (std::string(file) + ": has_layer").c_str());
        CHECK(cr.graphics.layer_offset == layer_off,
              (std::string(file) + ": layer offset").c_str());
        CHECK(cr.graphics.has_point_size == point_size,
              (std::string(file) + ": has_point_size").c_str());
        CHECK(cr.graphics.has_viewport_index == viewport_index,
              (std::string(file) + ": has_viewport_index").c_str());
        CHECK(cr.graphics.output_stride == out_stride,
              (std::string(file) + ": output record stride").c_str());
        CHECK(!cr.code.empty(), (std::string(file) + ": AISA emitted").c_str());
    };
    check_vertex_meta("layer.vert.spv", false, false, 16, 48);
    check_vertex_meta("layer_ext.vert.spv", false, false, 16, 48);
    check_vertex_meta("layer_pointsize.vert.spv", true, true, 48, 80);
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/layer_read.frag.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok, ("layer_read.frag: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.stage == aurora::GraphicsInfo::Fragment,
                  "layer_read.frag stage");
            CHECK(cr.graphics.has_layer_input &&
                      cr.graphics.layer_input_offset == 48 &&
                      cr.graphics.input_stride == 64,
                  "layer_read.frag layer input block layout");
            CHECK(!cr.graphics.uses_view_index,
                  "fragment Layer input does not set uses_view_index");
        }
    }
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/layer_frag_out.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(!cr.ok, "fragment Layer output rejected");
        CHECK(cr.error.find("Layer") != std::string::npos &&
                  cr.error.find("vertex shaders") != std::string::npos,
              "fragment Layer output diagnostic");
    }
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/layer_unwritten_vert.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(!cr.ok, "unwritten vertex Layer rejected");
        CHECK(cr.error.find("gl_Layer") != std::string::npos &&
                  cr.error.find("never writes") != std::string::npos,
              "unwritten vertex Layer diagnostic");
    }
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/layer_nocap_vert.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(!cr.ok, "vertex Layer without capability rejected");
        CHECK(cr.error.find("ShaderLayer") != std::string::npos ||
                  cr.error.find("capability") != std::string::npos,
              "vertex Layer capability diagnostic");
    }
    std::printf("  layer_output: metadata/layout + negative builtin matrix ok\n");
}

// Bounded fragment BuiltIn PrimitiveId (gl_PrimitiveID) layout + negative
// declaration/stage matrix.
void test_primitive_id() {
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/primitive_id.frag.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok, ("primitive_id.frag: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.stage == aurora::GraphicsInfo::Fragment,
                  "primitive_id.frag stage");
            CHECK(cr.graphics.has_primitive_id,
                  "primitive_id.frag has_primitive_id");
            CHECK(cr.graphics.primitive_id_offset == 32,
                  "primitive_id.frag offset after header");
            CHECK(cr.graphics.input_stride == 48,
                  "primitive_id.frag appends a 16-byte block");
            CHECK(!cr.graphics.has_sample_builtins &&
                      cr.graphics.sample_builtins_offset == 0,
                  "primitive_id.frag leaves sample metadata absent");
            CHECK(!cr.graphics.has_derivatives,
                  "primitive_id.frag has no derivative area");
            CHECK(cr.graphics.output_stride == 16,
                  "primitive_id.frag output stride");
            CHECK(!cr.code.empty(),
                  "primitive_id.frag emits AISA");
        }
    }
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/primitive_id_layout.frag.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok, ("primitive_id_layout.frag: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.stage == aurora::GraphicsInfo::Fragment,
                  "primitive_id_layout stage");
            CHECK(cr.graphics.input_locations.size() == 1 &&
                      cr.graphics.input_locations[0] == 0 &&
                      cr.graphics.flat_input_locations.size() == 1 &&
                      cr.graphics.flat_input_locations[0] == 0,
                  "primitive_id_layout keeps flat varying metadata");
            CHECK(cr.graphics.has_sample_builtins &&
                      cr.graphics.sample_builtins_offset == 48,
                  "primitive_id_layout keeps sample block at 48");
            CHECK(cr.graphics.uses_sample_id &&
                      cr.graphics.uses_sample_position,
                  "primitive_id_layout sample builtin flags");
            CHECK(cr.graphics.has_primitive_id &&
                      cr.graphics.primitive_id_offset == 64,
                  "primitive_id_layout appends PrimitiveId after sample block");
            CHECK(cr.graphics.input_stride == 80,
                  "primitive_id_layout record stride 80");
        }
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
        const std::string path = std::string(AURORA_SPV_DIR) + "/" + n.file;
        aurora::CompileResult cr = compile_file(path);
        CHECK(!cr.ok, n.label);
        CHECK(cr.error.find(n.needle) != std::string::npos,
              (std::string(n.label) + ": " + cr.error).c_str());
    }
    std::printf("  primitive_id: layout/metadata + negative stage/declaration "
                "matrix ok\n");
}

// Core Vulkan 1.1 shaderDrawParameters (BaseVertex/BaseInstance/DrawIndex)
// metadata and negative declaration/type/stage matrix.
void test_draw_parameters() {
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/draw_params_pack.vert.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok, ("draw_params_pack.vert: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.stage == aurora::GraphicsInfo::Vertex,
                  "draw_params_pack.vert stage");
            CHECK(cr.graphics.uses_shader_draw_parameters,
                  "draw_params_pack.vert sets uses_shader_draw_parameters");
            CHECK(cr.graphics.input_locations.size() == 1 &&
                      cr.graphics.input_locations[0] == 0,
                  "draw_params_pack.vert keeps only the real vertex input");
            CHECK(cr.graphics.output_locations.size() == 3 &&
                      cr.graphics.output_locations[0] == 0 &&
                      cr.graphics.output_locations[1] == 1 &&
                      cr.graphics.output_locations[2] == 2,
                  "draw_params_pack.vert writes three flat varyings");
            CHECK(cr.graphics.input_stride == 16 &&
                      cr.graphics.output_stride == 64,
                  "draw_params_pack.vert preserves vertex records");
            CHECK(!cr.code.empty(),
                  "draw_params_pack.vert emits AISA");
        }
    }
    for (const char* file : {"draw_params_base_vertex.vert.spv",
                             "draw_params_base_instance.vert.spv",
                             "draw_params_draw_index.vert.spv",
                             "draw_params_all.vert.spv"}) {
        const std::string path = std::string(AURORA_SPV_DIR) + "/" + file;
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok,
              (std::string(file) + ": " + error_text(cr)).c_str());
        CHECK(cr.graphics.stage == aurora::GraphicsInfo::Vertex &&
                  cr.graphics.uses_shader_draw_parameters &&
                  cr.graphics.input_stride == 16 &&
                  cr.graphics.output_stride == 32,
              (std::string(file) + ": draw-parameter vertex metadata").c_str());
    }
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/draw_params_unsigned.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok, ("draw_params_unsigned: " + error_text(cr)).c_str());
        CHECK(cr.graphics.stage == aurora::GraphicsInfo::Vertex &&
                  cr.graphics.uses_shader_draw_parameters &&
                  cr.requires_shader_draw_parameters,
              "unsigned 32-bit vertex builtins accepted with metadata");
    }
    for (const char* file : {"draw_params_cap_only.spv",
                             "draw_params_ext_only.spv"}) {
        const std::string path = std::string(AURORA_SPV_DIR) + "/" + file;
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok, (std::string(file) + ": " + error_text(cr)).c_str());
        CHECK(cr.requires_shader_draw_parameters &&
                  !cr.graphics.uses_shader_draw_parameters,
              (std::string(file) + ": capability/ext-only feature metadata")
                  .c_str());
    }
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/draw_params.frag.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok, ("draw_params.frag: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.stage == aurora::GraphicsInfo::Fragment &&
                      !cr.graphics.uses_shader_draw_parameters,
                  "draw_params.frag has no draw-parameter metadata");
        }
    }
    struct Negative {
        const char* file;
        const char* needle;
        const char* label;
    };
    const Negative kNeg[] = {
        {"draw_params_bad_frag.spv", "BaseVertex is a vertex-stage builtin",
         "fragment BaseVertex rejected"},
        {"draw_params_bad_compute.spv",
         "BaseInstance is a vertex-stage builtin",
         "compute BaseInstance rejected"},
        {"draw_params_bad_frag_out.spv",
         "BaseVertex must be an Input variable",
         "fragment BaseVertex output rejected"},
        {"draw_params_bad_float.spv", "BaseVertex must be a 32-bit scalar",
         "float BaseVertex rejected"},
        {"draw_params_bad_vec.spv", "BaseInstance must be a 32-bit scalar",
         "vector BaseInstance rejected"},
        {"draw_params_bad_i64.spv", "DrawIndex must be a 32-bit scalar",
         "int64 DrawIndex rejected"},
        {"draw_params_bad_alias.spv",
         "BaseVertex must not carry a Location/Index",
         "BaseVertex/Location alias rejected"},
        {"draw_params_bad_index.spv",
         "DrawIndex must not carry a Location/Index",
         "DrawIndex/Index alias rejected"},
        {"draw_params_bad_interp.spv",
         "BaseInstance must not carry an interpolation qualifier",
         "BaseInstance interpolation qualifier rejected"},
        {"draw_params_bad_dup_var.spv",
         "multiple vertex BaseVertex declarations",
         "duplicate BaseVertex declarations rejected"},
        {"draw_params_bad_dup_deco.spv", "duplicate BuiltIn decoration",
         "duplicate BaseVertex BuiltIn decoration rejected"},
        {"draw_params_bad_struct.spv",
         "BaseVertex must be a standalone Input variable",
         "struct-member BaseVertex rejected"},
        {"draw_params_bad_store.spv", "read-only",
         "store to BaseInstance input rejected"},
        {"draw_params_bad_nocap.spv", "DrawParameters capability",
         "BaseVertex without DrawParameters capability rejected"},
        {"draw_params_bad_load_type.spv",
         "BaseVertex must load as a 32-bit integer",
         "malformed BaseVertex OpLoad result type rejected"},
        {"draw_params_bad_geom.spv", "execution model 3",
         "geometry draw-parameter builtin rejected"},
        {"draw_params_bad_tesc.spv", "Tessellation is not supported",
         "tessellation-control draw-parameter builtin rejected"},
        {"draw_params_bad_tese.spv", "Tessellation is not supported",
         "tessellation-evaluation draw-parameter builtin rejected"},
        {"draw_params_bad_vindex_frag.spv", "VertexIndex is a vertex-stage",
         "fragment VertexIndex rejected"},
        {"draw_params_bad_vindex_vec.spv",
         "VertexIndex must be a 32-bit scalar integer",
         "vector VertexIndex rejected"},
        {"draw_params_bad_iindex_type.spv",
         "InstanceIndex must be a 32-bit scalar integer",
         "float InstanceIndex rejected"},
        {"draw_params_bad_vindex_loc.spv",
         "VertexIndex must not carry a Location/Index",
         "VertexIndex/Location alias rejected"},
        {"draw_params_bad_iindex_store.spv",
         "store to a read-only storage class",
         "store to InstanceIndex input rejected"},
        {"draw_params_bad_vindex_dup.spv",
         "multiple vertex VertexIndex declarations",
         "duplicate VertexIndex declarations rejected"},
        {"draw_params_bad_iindex_struct.spv",
         "InstanceIndex must be a standalone Input variable",
         "struct-member InstanceIndex rejected"},
        {"draw_params_bad_vindex_interp.spv",
         "VertexIndex must not carry an interpolation qualifier",
         "VertexIndex interpolation qualifier rejected"},
    };
    for (const Negative& n : kNeg) {
        const std::string path = std::string(AURORA_SPV_DIR) + "/" + n.file;
        aurora::CompileResult cr = compile_file(path);
        CHECK(!cr.ok, n.label);
        CHECK(cr.error.find(n.needle) != std::string::npos,
              (std::string(n.label) + ": " + cr.error).c_str());
    }
    std::printf("  draw_parameters: metadata + 26 negative declarations ok\n");
}

// Vulkan 1.1 StorageInputOutput16: 16-bit vertex outputs / fragment inputs
// metadata and the loud negative matrix.
void test_storage_input_output_16() {
    {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/io16_flat.vert.spv");
        CHECK(cr.ok, ("io16_flat.vert: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.stage == aurora::GraphicsInfo::Vertex,
                  "io16_flat.vert stage");
            CHECK(cr.graphics.output_stride == 176,
                  "io16_flat.vert 16-byte location slots keep output stride");
            CHECK(cr.graphics.vertex_outputs.size() == 10,
                  "io16_flat.vert records 10 16-bit outputs");
            struct Want { uint32_t loc, comps; aurora::StageScalar s; };
            const Want want[] = {
                {0, 4, aurora::StageScalar::Float16},
                {1, 3, aurora::StageScalar::Float16},
                {2, 2, aurora::StageScalar::Float16},
                {3, 1, aurora::StageScalar::Float16},
                {4, 4, aurora::StageScalar::SInt16},
                {5, 2, aurora::StageScalar::SInt16},
                {6, 1, aurora::StageScalar::SInt16},
                {7, 4, aurora::StageScalar::UInt16},
                {8, 2, aurora::StageScalar::UInt16},
                {9, 1, aurora::StageScalar::UInt16},
            };
            for (size_t i = 0; i < cr.graphics.vertex_outputs.size() && i < 10;
                 ++i) {
                const aurora::StageVarying& v = cr.graphics.vertex_outputs[i];
                CHECK(v.location == want[i].loc &&
                          v.components == want[i].comps &&
                          v.scalar == want[i].s && v.is_16bit(),
                      "io16_flat.vert varying metadata");
            }
            CHECK(cr.listing.find("STG.U16") != std::string::npos,
                  "io16_flat.vert emits 16-bit stage stores");
            CHECK(cr.listing.find("F2F") == std::string::npos,
                  "io16_flat.vert avoids the RTL-absent F2F unit");
        }
    }
    {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/io16_flat.frag.spv");
        CHECK(cr.ok, ("io16_flat.frag: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.stage == aurora::GraphicsInfo::Fragment,
                  "io16_flat.frag stage");
            CHECK(cr.graphics.input_stride == 192,
                  "io16_flat.frag packed slots keep 16-byte location stride");
            CHECK(cr.graphics.fragment_inputs.size() == 10 &&
                      cr.graphics.flat_input_locations.size() == 10,
                  "io16_flat.frag flat metadata");
            CHECK(cr.graphics.push_constant_access_offset == 0 &&
                      cr.graphics.push_constant_access_end == 4,
                  "io16_flat.frag mode push constant span");
            CHECK(cr.listing.find("LDG.U16") != std::string::npos,
                  "io16_flat.frag emits 16-bit stage loads");
            CHECK(cr.listing.find("F2F") == std::string::npos &&
                      cr.listing.find("FDIV") == std::string::npos,
                  "io16_flat.frag executes on the RTL FPU subset");
        }
    }
    {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/io16_smooth.vert.spv");
        CHECK(cr.ok, ("io16_smooth.vert: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.output_stride == 96,
                  "io16_smooth.vert output stride");
            CHECK(cr.graphics.vertex_outputs.size() == 5,
                  "io16_smooth.vert five 16-bit outputs");
            for (const aurora::StageVarying& v :
                 cr.graphics.vertex_outputs)
                CHECK(v.is_float16(), "io16_smooth.vert outputs are float16");
            CHECK(cr.listing.find("F2F") == std::string::npos,
                  "io16_smooth.vert expands f16 conversion without F2F");
        }
    }
    {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/io16_smooth.frag.spv");
        CHECK(cr.ok, ("io16_smooth.frag: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.input_stride == 112,
                  "io16_smooth.frag input stride");
            CHECK(cr.graphics.fragment_inputs.size() == 5 &&
                      cr.graphics.flat_input_locations.size() == 1 &&
                      cr.graphics.flat_input_locations[0] == 4,
                  "io16_smooth.frag flat input metadata");
            CHECK(cr.graphics.noperspective_input_locations.size() == 2 &&
                      cr.graphics.noperspective_input_locations[0] == 1 &&
                      cr.graphics.noperspective_input_locations[1] == 3,
                  "io16_smooth.frag noperspective input metadata");
            CHECK(!cr.graphics.has_derivatives,
                  "io16_smooth.frag has no derivative area");
            CHECK(cr.listing.find("F2F") == std::string::npos &&
                      cr.listing.find("FDIV") == std::string::npos,
                  "io16_smooth.frag executes on the RTL FPU subset");
        }
    }
    {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/io16_vin_flat.vert.spv");
        CHECK(cr.ok, ("io16_vin_flat.vert: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.uses_storage_input_output_16,
                  "io16_vin_flat.vert records StorageInputOutput16");
            CHECK(cr.graphics.input_stride == 128,
                  "io16_vin_flat.vert input stride keeps 16-byte slots");
            CHECK(cr.graphics.vertex_inputs.size() == 7,
                  "io16_vin_flat.vert records seven vertex inputs");
            uint32_t n16 = 0;
            for (const aurora::StageVarying& v :
                 cr.graphics.vertex_inputs)
                if (v.is_16bit()) ++n16;
            CHECK(n16 == 6, "io16_vin_flat.vert six 16-bit vertex inputs");
            CHECK(cr.listing.find("LDG.U16") != std::string::npos,
                  "io16_vin_flat.vert emits 16-bit input loads");
        }
    }
    {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/io16_vin_flat.frag.spv");
        CHECK(cr.ok, ("io16_vin_flat.frag: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.input_stride == 128,
                  "io16_vin_flat.frag input stride");
            CHECK(cr.graphics.fragment_inputs.size() == 6 &&
                      cr.graphics.flat_input_locations.size() == 6,
                  "io16_vin_flat.frag flat inputs");
        }
    }
    {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/io16_fout_float.frag.spv");
        CHECK(cr.ok, ("io16_fout_float.frag: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.uses_storage_input_output_16,
                  "io16_fout_float.frag records StorageInputOutput16");
            CHECK(cr.graphics.output_stride == 48,
                  "io16_fout_float.frag output stride keeps 16-byte slots");
            CHECK(cr.graphics.fragment_outputs.size() == 3,
                  "io16_fout_float.frag records three outputs");
            CHECK(cr.listing.find("F2F") == std::string::npos,
                  "io16_fout_float.frag expands f16 conversion without F2F");
        }
    }
    {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/io16_fout_sint.frag.spv");
        CHECK(cr.ok, ("io16_fout_sint.frag: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.output_stride == 48,
                  "io16_fout_sint.frag output stride");
            CHECK(cr.graphics.fragment_outputs.size() == 3,
                  "io16_fout_sint.frag records three outputs");
        }
    }
    {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/io16_fout_uint.frag.spv");
        CHECK(cr.ok, ("io16_fout_uint.frag: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.graphics.output_stride == 48,
                  "io16_fout_uint.frag output stride");
            CHECK(cr.graphics.fragment_outputs.size() == 3,
                  "io16_fout_uint.frag records three outputs");
        }
    }
    {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/io16_match_bad.frag.spv");
        CHECK(cr.ok, "io16_match_bad.frag compiles individually");
    }
    struct Neg {
        const char* file;
        const char* needle;
        const char* label;
    };
    const Neg kNeg[] = {
        {"io16_bad_vertex_in.vert.spv", "16-bit matrix or array",
         "16-bit matrix vertex input rejected"},
        {"io16_bad_frag_out.frag.spv", "16-bit matrix or array",
         "16-bit array fragment output rejected"},
        {"io16_bad_matrix.vert.spv", "16-bit matrix or array",
         "16-bit matrix output rejected"},
        {"io16_bad_array.vert.spv", "16-bit matrix or array",
         "16-bit array output rejected"},
        {"io16_bad_nonflat_int.frag.spv",
         "must use a flat interpolation qualifier",
         "non-flat 16-bit integer fragment input rejected"},
        {"io16_bad_builtin.frag.spv", "16-bit builtin input",
         "16-bit builtin rejected"},
        {"io16_bad_nocap.vert.spv", "StorageInputOutput16 capability",
         "missing StorageInputOutput16 capability rejected"},
    };
    for (const Neg& n : kNeg) {
        aurora::CompileResult cr = compile_file(
            std::string(AURORA_SPV_DIR) + "/" + n.file);
        CHECK(!cr.ok, n.label);
        CHECK(cr.error.find(n.needle) != std::string::npos,
              (std::string(n.label) + ": " + cr.error).c_str());
    }
    // Vulkan unconditionally forbids 8-bit integer elements in Input/Output
    // storage classes (VUID-RuntimeSpirv-None-10980); shaderInt8/Int8 do not
    // enable 8-bit stage interfaces.  Every form rejects loudly even when the
    // module declares the Int8 capability.
    {
        auto compile_bytes = [](const std::vector<uint8_t>& b) {
            return aurora::compile_spirv(b.data(), b.size(), {});
        };
        struct I8Neg {
            const char* label;
            std::vector<uint8_t> module;
            const char* needle;
        };
        const std::vector<uint8_t> vs_i8 =
            aurora_spirv13_test::graphics_8bit_interface_module(
                false, true, true, 1, true, 0);
        const std::vector<uint8_t> vs_u8v4 =
            aurora_spirv13_test::graphics_8bit_interface_module(
                false, true, false, 4, true, 0);
        const std::vector<uint8_t> vs_i8in =
            aurora_spirv13_test::graphics_8bit_interface_module(
                false, false, true, 2, true, 0);
        const std::vector<uint8_t> fs_i8in =
            aurora_spirv13_test::graphics_8bit_interface_module(
                true, false, true, 4, true, 0);
        const std::vector<uint8_t> fs_u8out =
            aurora_spirv13_test::graphics_8bit_interface_module(
                true, true, false, 3, true, 0);
        const std::vector<uint8_t> fs_i8arr =
            aurora_spirv13_test::graphics_8bit_interface_module(
                true, false, true, 1, true, 1);
        const std::vector<uint8_t> fs_u8block =
            aurora_spirv13_test::graphics_8bit_interface_module(
                true, false, false, 1, true, 2);
        const std::vector<uint8_t> fs_i8builtin =
            aurora_spirv13_test::graphics_8bit_interface_module(
                true, false, true, 4, true, 3);
        const std::vector<uint8_t> vs_i8_nocap =
            aurora_spirv13_test::graphics_8bit_interface_module(
                false, true, true, 1, true, 0, false);
        const I8Neg i8negs[] = {
            {"8-bit vertex output rejected", vs_i8,
             "VUID-RuntimeSpirv-None-10980"},
            {"8-bit uint8 vec4 vertex output rejected", vs_u8v4,
             "VUID-RuntimeSpirv-None-10980"},
            {"8-bit vertex input rejected", vs_i8in,
             "VUID-RuntimeSpirv-None-10980"},
            {"8-bit fragment input rejected", fs_i8in,
             "VUID-RuntimeSpirv-None-10980"},
            {"8-bit fragment output rejected", fs_u8out,
             "VUID-RuntimeSpirv-None-10980"},
            {"8-bit array interface rejected", fs_i8arr,
             "VUID-RuntimeSpirv-None-10980"},
            {"8-bit interface block rejected", fs_u8block,
             "VUID-RuntimeSpirv-None-10980"},
            {"8-bit BuiltIn rejected", fs_i8builtin,
             "VUID-RuntimeSpirv-None-10980"},
            {"8-bit stage I/O without Int8 rejected", vs_i8_nocap,
             "Int8"},
        };
        for (const I8Neg& n : i8negs) {
            aurora::CompileResult r = compile_bytes(n.module);
            CHECK(!r.ok, n.label);
            CHECK(r.error.find(n.needle) != std::string::npos,
                  (std::string(n.label) + ": " + r.error).c_str());
            CHECK(r.error.find("8-bit") != std::string::npos,
                  (std::string(n.label) + " diagnostic names 8-bit: " +
                   r.error)
                      .c_str());
            if (std::string(n.needle) == "VUID-RuntimeSpirv-None-10980") {
                CHECK(r.error.find("Input") != std::string::npos &&
                          r.error.find("Output") != std::string::npos,
                      (std::string(n.label) +
                       " diagnostic names Input/Output: " + r.error)
                          .c_str());
            }
        }
        // A legal Int8-capability module with no 8-bit interface variable
        // compiles and exposes the pipeline feature-gating metadata.
        {
            const std::vector<uint8_t> mod =
                aurora_spirv13_test::minimal_vertex_module(true);
            aurora::CompileResult r = compile_bytes(mod);
            CHECK(r.ok, ("Int8 vertex module: " + r.error).c_str());
            if (r.ok) {
                CHECK(r.uses_int8_capability,
                      "Int8 capability recorded for shaderInt8 gating");
                CHECK(r.graphics.stage == aurora::GraphicsInfo::Vertex,
                      "Int8 vertex shader keeps vertex stage");
            }
            const std::vector<uint8_t> mod_no =
                aurora_spirv13_test::minimal_vertex_module(false);
            aurora::CompileResult rn = compile_bytes(mod_no);
            CHECK(rn.ok,
                  ("non-Int8 vertex module: " + rn.error).c_str());
            if (rn.ok)
                CHECK(!rn.uses_int8_capability,
                      "non-Int8 shader leaves shaderInt8 metadata clear");
        }
    }
    std::printf("  storage_input_output_16: metadata/layout + negatives + "
                "8-bit VUID rejection ok\n");
}

// Bounded scalar float32 atomics (VK_EXT_shader_atomic_float / float2):
// metadata, feature flags and CAS/exchange/FADD/FMIN/FMAX lowering.
void test_atomic_float_meta() {
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/atomic_float.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok, ("atomic_float.spv: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.bindings.size() == 3, "atomic_float binding count");
            if (cr.bindings.size() == 3) {
                CHECK(cr.bindings[0].kind == aurora::BindingSlot::Kind::Buffer &&
                          cr.bindings[1].kind ==
                              aurora::BindingSlot::Kind::Buffer &&
                          cr.bindings[2].kind ==
                              aurora::BindingSlot::Kind::StorageImage &&
                          cr.bindings[2].storage_format ==
                              aurora::BindingSlot::StorageFormat::R32Sfloat,
                      "atomic_float binding kinds/R32_SFLOAT metadata");
            }
            CHECK(cr.uses_float32_buffer_atomics &&
                      cr.uses_float32_buffer_atomic_add &&
                      cr.uses_float32_buffer_atomic_minmax &&
                      cr.uses_float32_shared_atomics &&
                      cr.uses_float32_shared_atomic_add &&
                      cr.uses_float32_shared_atomic_minmax &&
                      cr.uses_float32_image_atomics &&
                      cr.uses_float32_image_atomic_add &&
                      cr.uses_float32_image_atomic_minmax,
                  "atomic_float feature metadata records all used f32 ops");
            CHECK(cr.listing.find("ATOM.CAS.U32") != std::string::npos &&
                      cr.listing.find("ATOM.EXCH.U32") != std::string::npos &&
                      cr.listing.find("FADD") != std::string::npos &&
                      cr.listing.find("FMIN") != std::string::npos &&
                      cr.listing.find("FMAX") != std::string::npos,
                  "atomic_float lowers via existing ATOM CAS/EXCH + FPU");
            CHECK(cr.listing.find("F2F") == std::string::npos,
                  "atomic_float avoids RTL-unsupported F2F");
        }
    }
    {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/atomic_float_buffer.spv";
        aurora::CompileResult cr = compile_file(path);
        CHECK(cr.ok,
              ("atomic_float_buffer.spv: " + error_text(cr)).c_str());
        if (cr.ok) {
            CHECK(cr.uses_float32_buffer_atomics &&
                      cr.uses_float32_buffer_atomic_add &&
                      cr.uses_float32_buffer_atomic_minmax,
                  "buffer-only float atomic metadata");
            CHECK(!cr.uses_float32_shared_atomics &&
                      !cr.uses_float32_shared_atomic_add &&
                      !cr.uses_float32_shared_atomic_minmax &&
                      !cr.uses_float32_image_atomics &&
                      !cr.uses_float32_image_atomic_add &&
                      !cr.uses_float32_image_atomic_minmax,
                  "buffer-only float atomic metadata leaves other classes off");
        }
    }
    // Existing RGBA8/RGBA16F float image atomics stay loud negatives (the
    // bounded float image slice is R32_SFLOAT only).
    {
        const std::vector<uint8_t> bad = read_file(
            std::string(AURORA_SPV_DIR) +
            "/storage_image_rgba16f_float_atomic.spv");
        if (!bad.empty()) {
            aurora::CompileResult cr =
                aurora::compile_spirv(bad.data(), bad.size());
            CHECK(!cr.ok, "RGBA16F float image atomic still rejected");
            CHECK(cr.error.find("R32_UINT") != std::string::npos &&
                      cr.error.find("atomics") != std::string::npos &&
                      cr.error.find("not supported") != std::string::npos,
                  "RGBA16F float atomic diagnostic names bounded R32 slice");
        }
    }
    std::printf("  atomic_float: metadata/flags/lowering + negatives ok\n");
}

// SPV_KHR_expect_assume: OpExpectKHR returns the Value operand unchanged,
// OpAssumeTrueKHR is an assumption hint with no observable effect, and both
// leave the AISA stream byte-identical to the shader without hints.
void test_shader_expect_assume() {
    const std::vector<uint8_t> pos_blob =
        aurora_spirv13_test::shader_expect_assume_module(true, true, true);
    const std::vector<uint8_t> base_blob =
        aurora_spirv13_test::shader_expect_assume_module(false, false, false);
    aurora::CompileResult pos =
        aurora::compile_spirv(pos_blob.data(), pos_blob.size());
    aurora::CompileResult base =
        aurora::compile_spirv(base_blob.data(), base_blob.size());
    CHECK(pos.ok, ("expect/assume compute shader: " + pos.error).c_str());
    CHECK(base.ok, ("baseline compute shader: " + base.error).c_str());
    if (!pos.ok || !base.ok) return;
    CHECK(pos.uses_shader_expect_assume,
          "expect/assume records shaderExpectAssume metadata");
    CHECK(!base.uses_shader_expect_assume,
          "baseline leaves shaderExpectAssume metadata clear");
    CHECK(pos.code == base.code,
          "expect/assume hints preserve AISA words byte-identically");
    CHECK(pos.bindings.size() == 1, "expect/assume single storage buffer");
    aurora::Memory mem;
    std::string err;
    const uint64_t out = mem.allocate(64, 16, &err);
    CHECK(out != 0, "expect/assume output allocation");
    if (out) {
        std::vector<uint8_t> zero(64, 0);
        CHECK(mem.write(out, zero.data(), zero.size(), &err), err.c_str());
        aurora::Kernel k = make_kernel(pos, 1, addrs({{0, out}}), {});
        auto backend = aurora::make_ref_backend();
        aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, r.fault.message.c_str());
        std::vector<uint8_t> result(64, 0);
        CHECK(mem.read(out, result.data(), result.size(), &err), err.c_str());
        CHECK(get_u32(result, 0) == 7u,
              "OpExpectKHR returns the Value operand (7), not ExpectedValue "
              "(9)");
    }
    // Graphics-stage lowering: dead expect/assume hints leave a valid vertex
    // shader byte-identical to the unstyled baseline.
    {
        const std::vector<uint8_t> vpos_blob =
            aurora_spirv13_test::shader_expect_assume_vertex_module(
                true, true, true);
        const std::vector<uint8_t> vbase_blob =
            aurora_spirv13_test::shader_expect_assume_vertex_module(
                false, false, false);
        aurora::CompileResult vpos =
            aurora::compile_spirv(vpos_blob.data(), vpos_blob.size());
        aurora::CompileResult vbase =
            aurora::compile_spirv(vbase_blob.data(), vbase_blob.size());
        CHECK(vpos.ok, ("expect/assume vertex shader: " + vpos.error)
                           .c_str());
        CHECK(vbase.ok, ("baseline vertex shader: " + vbase.error).c_str());
        if (vpos.ok && vbase.ok) {
            CHECK(vpos.uses_shader_expect_assume,
                  "expect/assume vertex metadata recorded");
            CHECK(vpos.graphics.stage == aurora::GraphicsInfo::Vertex,
                  "expect/assume vertex stage preserved");
            CHECK(vpos.code == vbase.code,
                  "expect/assume hints leave vertex AISA unchanged");
        }
    }
    std::printf("  shader_expect_assume: lowering, metadata and AISA "
                "invariance ok\n");
}


// SPV_KHR_relaxed_extended_instruction: ignored non-semantic
// OpExtInstWithForwardRefsKHR instructions leave the AISA stream byte-
// identical to the baseline, record feature/extension metadata and execute
// identically on the RefBackend.
void test_shader_relaxed_extended_instruction() {
    const std::vector<uint8_t> pos_blob =
        aurora_spirv13_test::shader_relaxed_extended_instruction_module();
    const std::vector<uint8_t> base_blob =
        aurora_spirv13_test::shader_relaxed_extended_instruction_module(
            false, false, false);
    const std::vector<uint8_t> ext_only_blob =
        aurora_spirv13_test::shader_relaxed_extended_instruction_module(
            false, true, true);
    aurora::CompileResult pos =
        aurora::compile_spirv(pos_blob.data(), pos_blob.size());
    aurora::CompileResult base =
        aurora::compile_spirv(base_blob.data(), base_blob.size());
    aurora::CompileResult ext_only =
        aurora::compile_spirv(ext_only_blob.data(), ext_only_blob.size());
    CHECK(pos.ok, ("relaxed non-semantic shader: " + pos.error).c_str());
    CHECK(base.ok, ("relaxed baseline shader: " + base.error).c_str());
    CHECK(ext_only.ok,
          ("relaxed extension-only shader: " + ext_only.error).c_str());
    if (!pos.ok || !base.ok) return;
    CHECK(pos.uses_shader_relaxed_extended_instruction &&
              pos.uses_shader_relaxed_extended_instruction_extension,
          "relaxed shader records extension and feature metadata");
    CHECK(!base.uses_shader_relaxed_extended_instruction &&
              !base.uses_shader_relaxed_extended_instruction_extension,
          "baseline leaves relaxed metadata clear");
    if (ext_only.ok) {
        CHECK(ext_only.uses_shader_relaxed_extended_instruction_extension &&
                  !ext_only.uses_shader_relaxed_extended_instruction,
              "extension-only module records only extension metadata");
    }
    CHECK(pos.code == base.code,
          "relaxed non-semantic instructions preserve AISA words");
    CHECK(pos.bindings.size() == 1, "relaxed compute shader single buffer");
    aurora::Memory mem;
    std::string err;
    const uint64_t out = mem.allocate(64, 16, &err);
    CHECK(out != 0, "relaxed output allocation");
    if (out) {
        std::vector<uint8_t> zero(64, 0);
        CHECK(mem.write(out, zero.data(), zero.size(), &err), err.c_str());
        aurora::Kernel k = make_kernel(pos, 1, addrs({{0, out}}), {});
        auto backend = aurora::make_ref_backend();
        aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, r.fault.message.c_str());
        std::vector<uint8_t> result(64, 0);
        CHECK(mem.read(out, result.data(), result.size(), &err), err.c_str());
        CHECK(get_u32(result, 0) == 7u,
              "relaxed non-semantic shader stores baseline value 7");
    }
    {
        const std::vector<uint8_t> no_ext =
            aurora_spirv13_test::shader_relaxed_extended_instruction_module(
                true, false, true);
        aurora::CompileResult r =
            aurora::compile_spirv(no_ext.data(), no_ext.size());
        CHECK(!r.ok &&
                  r.error.find("SPV_KHR_relaxed_extended_instruction") !=
                      std::string::npos,
              "OpExtInstWithForwardRefsKHR without extension rejected");
    }
    std::printf("  shader_relaxed_extended_instruction: lowering, metadata, "
                "AISA invariance and dispatch ok\n");
}

// SPV_EXT_replicated_composites: valid constants/spec constants/runtime
// constructs lower byte-identically to equivalent ordinary composite
// operations, record capability/extension metadata, execute on RefBackend and
// reject unsupported/malformed forms loudly.
void test_shader_replicated_composites() {
    const std::vector<uint8_t> pos_blob =
        aurora_spirv13_test::shader_replicated_composites_module(
            true, true, true);
    const std::vector<uint8_t> base_blob =
        aurora_spirv13_test::shader_replicated_composites_module(
            false, false, false);
    const std::vector<uint8_t> ext_only_blob =
        aurora_spirv13_test::shader_replicated_composites_module(
            false, false, true);
    const std::vector<uint8_t> cap_only_blob =
        aurora_spirv13_test::shader_replicated_composites_module(
            false, true, true);
    aurora::CompileResult pos =
        aurora::compile_spirv(pos_blob.data(), pos_blob.size());
    aurora::CompileResult base =
        aurora::compile_spirv(base_blob.data(), base_blob.size());
    aurora::CompileResult ext_only =
        aurora::compile_spirv(ext_only_blob.data(), ext_only_blob.size());
    aurora::CompileResult cap_only =
        aurora::compile_spirv(cap_only_blob.data(), cap_only_blob.size());
    CHECK(pos.ok, ("replicated composites shader: " + pos.error).c_str());
    CHECK(base.ok, ("replicated composites baseline: " + base.error).c_str());
    CHECK(ext_only.ok,
          ("replicated extension-only shader: " + ext_only.error).c_str());
    CHECK(cap_only.ok,
          ("replicated capability-only shader: " + cap_only.error).c_str());
    if (!pos.ok || !base.ok) return;
    CHECK(pos.uses_shader_replicated_composites &&
              pos.uses_shader_replicated_composites_extension,
          "replicated shader records capability and extension metadata");
    CHECK(!base.uses_shader_replicated_composites &&
              !base.uses_shader_replicated_composites_extension,
          "baseline leaves replicated metadata clear");
    if (ext_only.ok) {
        CHECK(ext_only.uses_shader_replicated_composites_extension &&
                  !ext_only.uses_shader_replicated_composites,
              "extension-only module records only extension metadata");
    }
    if (cap_only.ok) {
        CHECK(cap_only.uses_shader_replicated_composites &&
                  cap_only.uses_shader_replicated_composites_extension,
              "capability-only module records feature requirement");
    }
    CHECK(pos.code == base.code,
          "replicated composites preserve ordinary-composite AISA words");
    CHECK(pos.bindings.size() == 1, "replicated compute shader one buffer");
    aurora::Memory mem;
    std::string err;
    const uint64_t out = mem.allocate(64, 16, &err);
    CHECK(out != 0, "replicated output allocation");
    if (out) {
        std::vector<uint8_t> zero(64, 0);
        CHECK(mem.write(out, zero.data(), zero.size(), &err), err.c_str());
        aurora::Kernel k = make_kernel(pos, 1, addrs({{0, out}}), {});
        auto backend = aurora::make_ref_backend();
        aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, r.fault.message.c_str());
        std::vector<uint8_t> result(64, 0);
        CHECK(mem.read(out, result.data(), result.size(), &err), err.c_str());
        CHECK(get_u32(result, 0) == 291u &&
                  get_u32(result, 4) == 168u &&
                  get_u32(result, 8) == 15u &&
                  get_u32(result, 12) == 60u &&
                  get_u32(result, 16) == 28u &&
                  get_u32(result, 20) == 20u,
              "replicated composite dispatch stores exact per-form values");
    }
    {
        const std::vector<uint8_t> frag =
            aurora_spirv13_test::shader_replicated_composites_fragment_module();
        aurora::CompileResult fr =
            aurora::compile_spirv(frag.data(), frag.size());
        CHECK(fr.ok, ("replicated composite fragment shader: " + fr.error)
                         .c_str());
        if (fr.ok) {
            CHECK(fr.uses_shader_replicated_composites &&
                      fr.uses_shader_replicated_composites_extension &&
                      fr.graphics.stage == aurora::GraphicsInfo::Fragment,
                  "fragment shader records replicated metadata and stage");
        }
    }
    auto compile_words = [](const std::vector<uint32_t>& w) {
        return aurora::compile_spirv(
            reinterpret_cast<const uint8_t*>(w.data()),
            w.size() * sizeof(uint32_t));
    };
    {
        const std::vector<uint8_t> no_ext =
            aurora_spirv13_test::shader_replicated_composites_module(
                true, true, false);
        aurora::CompileResult r =
            aurora::compile_spirv(no_ext.data(), no_ext.size());
        CHECK(!r.ok &&
                  r.error.find("SPV_EXT_replicated_composites") !=
                      std::string::npos,
              "replicated capability without OpExtension rejected");
    }
    {
        const std::vector<uint8_t> no_cap =
            aurora_spirv13_test::shader_replicated_composites_module(
                true, false, true);
        aurora::CompileResult r =
            aurora::compile_spirv(no_cap.data(), no_cap.size());
        CHECK(!r.ok && r.error.find("ReplicatedCompositesEXT") !=
                           std::string::npos,
              "replicated instructions without capability rejected");
    }
    {
        using aurora_spirv13_test::Module;
        Module m(aurora_spirv13_test::kVersion13);
        m.ins(17, {1});
        m.ins(17, {6024});
        m.ins(10, Module::str_words("SPV_EXT_replicated_composites"));
        m.ins(14, {0, 1});
        m.entry_point(5, 20, "main");
        m.ins(16, {20, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(22, {4, 32});  // float
        m.ins(43, {3, 5, 2});
        m.ins(30, {6, 3, 4});  // heterogeneous struct { uint, float }
        m.ins(54, {1, 20, 0, 2});
        m.ins(248, {21});
        m.ins(4463, {6, 8, 5});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(22);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(!r.ok && r.error.find("homogeneous composite") !=
                           std::string::npos,
              "runtime replicate heterogeneous struct rejected");
    }
    std::printf("  shader_replicated_composites: lowering, metadata, AISA "
                "invariance, dispatch and negatives ok\n");
}

void test_shader_float_controls2() {
    using aurora_spirv13_test::FloatControls2ProbeOptions;
    const auto run_probe = [&](const FloatControls2ProbeOptions& o,
                               bool want_ok, const char* needle,
                               const char* name) {
        const std::vector<uint8_t> blob =
            aurora_spirv13_test::shader_float_controls2_probe(o);
        aurora::CompileResult r =
            aurora::compile_spirv(blob.data(), blob.size());
        if (want_ok) {
            CHECK(r.ok, (std::string(name) + ": " + r.error).c_str());
        } else {
            CHECK(!r.ok, name);
            if (!r.ok) {
                CHECK(r.error.find(needle) != std::string::npos,
                      (std::string(name) + " error '" + r.error +
                       "' must mention " + needle)
                          .c_str());
            }
        }
    };

    // Full fast-math module vs baseline: AISA byte identity and RefBackend
    // execution with the fast-math flags still following strict IEEE results.
    {
        const std::vector<uint8_t> pos =
            aurora_spirv13_test::shader_float_controls2_module();
        const std::vector<uint8_t> base =
            aurora_spirv13_test::shader_float_controls2_module(
                false, false, false, false);
        const std::vector<uint8_t> ext_only =
            aurora_spirv13_test::shader_float_controls2_module(
                false, true, false, false);
        const std::vector<uint8_t> fast_deco =
            aurora_spirv13_test::shader_float_controls2_module(
                true, true, false, true, 0x7001Fu, 0u);
        aurora::CompileResult cp =
            aurora::compile_spirv(pos.data(), pos.size());
        aurora::CompileResult cb =
            aurora::compile_spirv(base.data(), base.size());
        aurora::CompileResult ce =
            aurora::compile_spirv(ext_only.data(), ext_only.size());
        aurora::CompileResult cf =
            aurora::compile_spirv(fast_deco.data(), fast_deco.size());
        CHECK(cp.ok, ("float-controls2 shader: " + cp.error).c_str());
        CHECK(cb.ok, ("float-controls2 baseline: " + cb.error).c_str());
        CHECK(ce.ok, ("float-controls2 extension-only: " + ce.error).c_str());
        CHECK(cf.ok, ("float-controls2 Fast decoration: " + cf.error).c_str());
        if (cp.ok && cb.ok) {
            CHECK(cp.uses_shader_float_controls2 &&
                      cp.uses_shader_float_controls2_extension,
                  "float-controls2 records extension and feature metadata");
            CHECK(!cb.uses_shader_float_controls2 &&
                      !cb.uses_shader_float_controls2_extension,
                  "float-controls2 baseline metadata clear");
            CHECK(cp.code == cb.code,
                  "float-controls2 decorations/mode preserve AISA words");
            aurora::Memory mem;
            std::string err;
            const uint64_t out = mem.allocate(64, 16, &err);
            CHECK(out != 0, "float-controls2 output allocation");
            if (out) {
                std::vector<uint8_t> zero(64, 0);
                CHECK(mem.write(out, zero.data(), zero.size(), &err),
                      err.c_str());
                aurora::Kernel k =
                    make_kernel(cp, 1, addrs({{0, out}}), {});
                auto backend = aurora::make_ref_backend();
                aurora::DispatchResult dr = backend->dispatch(k, mem);
                CHECK(dr.ok, dr.fault.message.c_str());
                std::vector<uint8_t> result(64, 0);
                CHECK(mem.read(out, result.data(), result.size(), &err),
                      err.c_str());
                CHECK(get_u32(result, 0) == 3u,
                      "float-controls2 fadd/fmul/f2u result is 3");
            }
        }
        if (ce.ok) {
            CHECK(ce.uses_shader_float_controls2_extension &&
                      !ce.uses_shader_float_controls2,
                  "extension-only module records only extension metadata");
            if (cb.ok) CHECK(ce.code == cb.code,
                             "extension-only module keeps AISA identical");
        }
        if (cf.ok && cb.ok)
            CHECK(cf.code == cb.code,
                  "decoration-only Fast mask keeps AISA identical");
    }

    // Missing capability/extension and SPIR-V version dependency.
    {
        const auto missing_cap =
            aurora_spirv13_test::shader_float_controls2_module(
                false, true, true, false);
        aurora::CompileResult r =
            aurora::compile_spirv(missing_cap.data(), missing_cap.size());
        CHECK(!r.ok &&
                  r.error.find("FloatControls2") != std::string::npos,
              "FPFastMathDefault without FloatControls2 capability rejected");
        const auto missing_cap_deco =
            aurora_spirv13_test::shader_float_controls2_module(
                false, true, false, true);
        r = aurora::compile_spirv(missing_cap_deco.data(),
                                  missing_cap_deco.size());
        CHECK(!r.ok &&
                  r.error.find("FloatControls2") != std::string::npos,
              "FPFastMathMode without FloatControls2 capability rejected");
        const auto missing_ext =
            aurora_spirv13_test::shader_float_controls2_module(
                true, false, false, false);
        r = aurora::compile_spirv(missing_ext.data(), missing_ext.size());
        CHECK(!r.ok &&
                  r.error.find("SPV_KHR_float_controls2") !=
                      std::string::npos,
              "FloatControls2 capability without extension rejected");
        const auto old_version =
            aurora_spirv13_test::shader_float_controls2_module(
                true, true, false, false, 0u, 0u, 0x00010100u);
        r = aurora::compile_spirv(old_version.data(), old_version.size());
        CHECK(!r.ok &&
                  r.error.find("1.2") != std::string::npos,
              "SPV_KHR_float_controls2 on SPIR-V 1.1 rejected");
    }

    // Mode/decoration mask and inter-mode negative matrix.
    {
        const auto bad_default_mask =
            aurora_spirv13_test::shader_float_controls2_module(
                true, true, true, false, 0u, 0x80000u);
        aurora::CompileResult r = aurora::compile_spirv(
            bad_default_mask.data(), bad_default_mask.size());
        CHECK(!r.ok && r.error.find("mask") != std::string::npos,
              "FPFastMathDefault unknown mask bits rejected");
        const auto transform_default =
            aurora_spirv13_test::shader_float_controls2_module(
                true, true, true, false, 0u, 0x40000u);
        r = aurora::compile_spirv(transform_default.data(),
                                  transform_default.size());
        CHECK(!r.ok && r.error.find("AllowTransform") != std::string::npos,
              "AllowTransform without Contract/Reassoc rejected");
        const auto fast_default =
            aurora_spirv13_test::shader_float_controls2_module(
                true, true, true, false, 0u, 0x10u);
        r = aurora::compile_spirv(fast_default.data(), fast_default.size());
        CHECK(!r.ok && r.error.find("Fast") != std::string::npos,
              "FPFastMathDefault including Fast rejected");
        const auto bad_deco_mask =
            aurora_spirv13_test::shader_float_controls2_module(
                true, true, false, true, 0x80000u, 0u);
        r = aurora::compile_spirv(bad_deco_mask.data(),
                                  bad_deco_mask.size());
        CHECK(!r.ok && r.error.find("mask") != std::string::npos,
              "FPFastMathMode unknown mask bits rejected");
        const auto transform_deco =
            aurora_spirv13_test::shader_float_controls2_module(
                true, true, false, true, 0x40000u, 0u);
        r = aurora::compile_spirv(transform_deco.data(),
                                  transform_deco.size());
        CHECK(!r.ok && r.error.find("AllowTransform") != std::string::npos,
              "FPFastMathMode AllowTransform without bits rejected");
        const auto fast_with_default =
            aurora_spirv13_test::shader_float_controls2_module(
                true, true, true, true, 0x10u, 0u);
        r = aurora::compile_spirv(fast_with_default.data(),
                                  fast_with_default.size());
        CHECK(!r.ok && r.error.find("Fast") != std::string::npos,
              "Fast decoration in FPFastMathDefault entry point rejected");
    }

    // Probe matrix for FPFastMathDefault operand/type rules and
    // NoContraction/SignedZeroInfNanPreserve/Fast interactions.
    {
        FloatControls2ProbeOptions o;
        o.with_default_mode = false;
        o.with_decoration = false;
        run_probe(o, true, "", "declaration-only float-controls2 module ok");

        o = {};
        o.float16_capability = true;
        o.default_target = 3;  // float16
        run_probe(o, true, "", "FPFastMathDefault float16 target accepted");

        o = {};
        o.default_target = 1;  // vec2 float
        run_probe(o, false, "scalar",
                  "FPFastMathDefault vector target rejected");
        o = {};
        o.default_target = 2;  // uint32
        run_probe(o, false, "scalar",
                  "FPFastMathDefault integer target rejected");
        o = {};
        o.mode_opcode = 50;  // OpSpecConstant
        run_probe(o, false, "specialization",
                  "FPFastMathDefault spec-constant mode rejected");
        o = {};
        o.mode_type = 1;  // float constant
        run_probe(o, false, "32-bit integer",
                  "FPFastMathDefault float mode constant rejected");
        o = {};
        o.mode_opcode = 0;  // undefined mode id
        run_probe(o, false, "FPFastMathDefault",
                  "FPFastMathDefault undefined mode id rejected");
        o = {};
        o.mode_opcode = 46;  // OpConstantNull
        run_probe(o, true, "", "FPFastMathDefault OpConstantNull mode accepted");
        o = {};
        o.duplicate_default_mode = true;
        run_probe(o, false, "more than once",
                  "duplicate FPFastMathDefault target rejected");
        o = {};
        o.literal_default_mode = true;
        run_probe(o, false, "OpExecutionModeId",
                  "FPFastMathDefault in OpExecutionMode rejected");

        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0x7001Fu;  // includes Fast, no default conflict
        o.with_default_mode = false;
        run_probe(o, true, "", "Fast decoration without default accepted");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0u;
        o.decorate_constant = true;
        run_probe(o, true, "", "FPFastMathMode on float constant accepted");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0u;
        o.decorate_type = true;
        run_probe(o, false, "FPFastMathMode",
                  "FPFastMathMode on type id rejected");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0u;
        o.decorate_duplicate = true;
        run_probe(o, false, "duplicate",
                  "duplicate FPFastMathMode decoration rejected");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0u;
        o.body_opcode = 128;  // OpIAdd
        run_probe(o, false, "floating-point",
                  "FPFastMathMode on non-FP instruction rejected");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0u;
        o.no_contraction_on_body = true;
        run_probe(o, false, "NoContraction",
                  "FPFastMathMode + NoContraction same target rejected");

        o = {};
        o.with_default_mode = true;
        o.no_contraction_on_body = true;
        o.with_decoration = false;
        run_probe(o, false, "NoContraction",
                  "NoContraction in FPFastMathDefault entry rejected");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0x10u;  // Fast
        run_probe(o, false, "Fast",
                  "Fast decoration in FPFastMathDefault entry rejected");
        o = {};
        o.signed_zero_inf_nan_preserve_capability = true;
        o.signed_zero_inf_nan_preserve_mode = true;
        o.with_default_mode = true;
        o.with_decoration = false;
        run_probe(o, false, "SignedZeroInfNanPreserve",
                  "SignedZeroInfNanPreserve with FPFastMathDefault rejected");
        o = {};
        o.signed_zero_inf_nan_preserve_capability = true;
        o.signed_zero_inf_nan_preserve_mode = true;
        o.with_default_mode = false;
        o.with_decoration = false;
        run_probe(o, true, "",
                  "SignedZeroInfNanPreserve without default accepted");
        o = {};
        o.with_unreachable_function = true;
        o.unreachable_fast = true;
        o.unreachable_no_contraction = true;
        o.with_decoration = false;
        run_probe(o, true, "",
                  "unreachable Fast/NoContraction with default accepted");
    }
    std::printf("  shader_float_controls2: lowering, metadata, AISA parity "
                "and validation matrix ok\n");
}

void test_workgroup_memory_explicit_layout() {
    auto run_words = [](const aurora::CompileResult& cr,
                        std::vector<uint32_t>* words) -> bool {
        if (!cr.ok || cr.bindings.size() != 1) return false;
        aurora::Memory mem;
        std::string err;
        const uint64_t out = mem.allocate(64, 16, &err);
        if (!out) return false;
        std::vector<uint8_t> zero(64, 0);
        if (!mem.write(out, zero.data(), zero.size(), &err)) return false;
        aurora::Kernel k = make_kernel(cr, 1, addrs({{0, out}}), {});
        auto backend = aurora::make_ref_backend();
        const aurora::DispatchResult r = backend->dispatch(k, mem);
        if (!r.ok) return false;
        std::vector<uint8_t> result(64, 0);
        if (!mem.read(out, result.data(), result.size(), &err)) return false;
        words->resize(6, 0);
        for (size_t i = 0; i < words->size(); ++i)
            (*words)[i] = get_u32(result, static_cast<uint32_t>(4 * i));
        return true;
    };

    const std::vector<uint8_t> base =
        aurora_spirv13_test::workgroup_explicit_layout_module();
    aurora::CompileResult br =
        aurora::compile_spirv(base.data(), base.size(), {});
    CHECK(br.ok, ("workgroup explicit layout: " + br.error).c_str());
    if (br.ok) {
        CHECK(br.uses_workgroup_memory_explicit_layout,
              "workgroup explicit layout capability metadata recorded");
        CHECK(br.uses_workgroup_memory_explicit_layout_extension,
              "workgroup explicit layout extension metadata recorded");
        CHECK(!br.uses_workgroup_memory_explicit_layout_scalar_block_layout,
              "base explicit layout does not require scalar alignment");
        CHECK(br.smem_bytes == 32,
              "workgroup explicit layout block size honors offsets/stride");
        std::vector<uint32_t> w;
        CHECK(run_words(br, &w), "workgroup explicit layout dispatch");
        CHECK(w.size() >= 5 && w[0] == 11 && w[1] == 22 && w[2] == 33 &&
                  w[3] == 44 && w[4] == 55,
              "workgroup explicit Offset/ArrayStride values exact");
    }

    const std::vector<uint8_t> alias =
        aurora_spirv13_test::workgroup_explicit_layout_alias_module();
    aurora::CompileResult ar =
        aurora::compile_spirv(alias.data(), alias.size(), {});
    CHECK(ar.ok, ("workgroup explicit alias: " + ar.error).c_str());
    if (ar.ok) {
        CHECK(ar.smem_bytes == 16,
              "aliased Workgroup Blocks share storage (max size)");
        std::vector<uint32_t> w;
        CHECK(run_words(ar, &w), "workgroup explicit alias dispatch");
        CHECK(w[0] == 10 && w[1] == 30,
              "Aliased Workgroup Block views share underlying storage");
    }

    const std::vector<uint8_t> scalar =
        aurora_spirv13_test::workgroup_explicit_layout_scalar_module();
    aurora::CompileResult sr =
        aurora::compile_spirv(scalar.data(), scalar.size(), {});
    CHECK(!sr.ok,
          "scalar Workgroup Block layout rejected without scalar feature");
    CHECK(sr.error.find("workgroupMemoryExplicitLayoutScalarBlockLayout") !=
              std::string::npos,
          "scalar Workgroup Block rejection names scalar feature");
    aurora::CompileOptions sopts;
    sopts.workgroup_memory_explicit_layout_scalar_block_layout = true;
    aurora::CompileResult sron =
        aurora::compile_spirv(scalar.data(), scalar.size(), sopts);
    CHECK(sron.ok, ("workgroup scalar layout: " + sron.error).c_str());
    if (sron.ok) {
        CHECK(sron.uses_workgroup_memory_explicit_layout_scalar_block_layout,
              "scalar Workgroup layout metadata recorded");
        std::vector<uint32_t> w;
        CHECK(run_words(sron, &w), "workgroup scalar layout dispatch");
        CHECK(w[0] == 100 && w[1] == 44 && w[2] == 55 && w[3] == 66 &&
                  w[4] == 77 && w[5] == 88,
              "workgroup scalar-aligned vector values exact");
    }

    // Legacy non-explicit Workgroup shaders do not gain the new metadata.
    const std::string legacy =
        std::string(AURORA_SPV_DIR) + "/shared_rotate.spv";
    aurora::CompileResult lr = compile_file(legacy);
    CHECK(lr.ok, ("legacy shared shader: " + lr.error).c_str());
    if (lr.ok) {
        CHECK(!lr.uses_workgroup_memory_explicit_layout &&
                  !lr.uses_workgroup_memory_explicit_layout_extension,
              "legacy Workgroup shader leaves explicit-layout metadata clear");
        CHECK(lr.smem_bytes == 256,
              "legacy Workgroup allocation size unchanged");
    }
    std::printf("  workgroup_explicit_layout: offset/stride/scalar/alias and "
                "metadata ok\n");
}


void test_shader_stencil_export() {
    using aurora_spirv13_test::StencilExportOptions;
    using aurora_spirv13_test::stencil_export_module;
    const std::vector<uint8_t> valid = stencil_export_module();
    aurora::CompileResult cr =
        aurora::compile_spirv(valid.data(), valid.size(), {});
    CHECK(cr.ok, ("stencil export fragment: " + cr.error).c_str());
    if (cr.ok) {
        CHECK(cr.uses_shader_stencil_export &&
                  cr.uses_shader_stencil_export_extension,
              "stencil export records capability/extension metadata");
        CHECK(cr.graphics.stage == aurora::GraphicsInfo::Fragment &&
                  cr.graphics.has_stencil_ref,
              "stencil export records fragment output metadata");
        CHECK(cr.graphics.stencil_ref_offset % 16 == 0 &&
                  cr.graphics.output_stride ==
                      cr.graphics.stencil_ref_offset + 16,
              "stencil reference occupies its own trailing 16-byte slot");
        std::vector<aurora::StageVarying> no_extra = cr.graphics.fragment_outputs;
        CHECK(no_extra.size() == 1 && no_extra[0].location == 0,
              "FragStencilRefEXT does not enter location outputs");
    }
    // Widths 16 and 64 are valid arbitrary-sized scalar integer outputs.
    for (uint32_t width : {16u, 64u}) {
        StencilExportOptions o;
        o.width = width;
        o.ref_value = width == 16 ? 0x5Au : 0x12345678A5ull;
        o.with_color = false;
        const std::vector<uint8_t> blob = stencil_export_module(o);
        aurora::CompileResult wr =
            aurora::compile_spirv(blob.data(), blob.size(), {});
        CHECK(wr.ok, ("stencil export width " + std::to_string(width) + ": " +
                      wr.error)
                         .c_str());
        if (wr.ok)
            CHECK(wr.graphics.has_stencil_ref &&
                      wr.uses_shader_stencil_export,
                  "stencil export width metadata recorded");
    }
    // Existing fragment shaders without the extension keep the old layout
    // and metadata/AISA stream.
    const std::string plain_path =
        std::string(AURORA_SPV_DIR) + "/depth_tri.frag.spv";
    aurora::CompileResult plain = compile_file(plain_path);
    CHECK(plain.ok, ("plain fragment shader: " + plain.error).c_str());
    if (plain.ok) {
        CHECK(!plain.uses_shader_stencil_export &&
                  !plain.uses_shader_stencil_export_extension &&
                  !plain.graphics.has_stencil_ref &&
                  plain.graphics.output_stride == 16,
              "fragment shader without stencil export keeps legacy layout");
    }

    auto expect_reject = [&](const StencilExportOptions& o,
                             const char* needle, const char* label) {
        const std::vector<uint8_t> blob = stencil_export_module(o);
        aurora::CompileResult r =
            aurora::compile_spirv(blob.data(), blob.size(), {});
        CHECK(!r.ok, label);
        if (!r.ok)
            CHECK(r.error.find(needle) != std::string::npos,
                  (std::string(label) + ": " + r.error).c_str());
    };
    {
        StencilExportOptions o;
        o.with_capability = false;
        expect_reject(o, "StencilExportEXT",
                      "FragStencilRefEXT without capability rejected");
    }
    {
        StencilExportOptions o;
        o.with_extension = false;
        expect_reject(o, "SPV_EXT_shader_stencil_export",
                      "stencil export capability without extension rejected");
    }
    {
        StencilExportOptions o;
        o.with_mode = false;
        expect_reject(o, "StencilRefReplacingEXT",
                      "write FragStencilRefEXT without mode rejected");
    }
    {
        StencilExportOptions o;
        o.execution_model = 0u;
        o.with_mode = false;
        o.with_color = false;
        o.write_ref = false;
        expect_reject(o, "Fragment execution model",
                      "FragStencilRefEXT in vertex shader rejected");
    }
    {
        StencilExportOptions o;
        o.execution_model = 5u;
        o.with_mode = false;
        o.with_color = false;
        o.write_ref = false;
        expect_reject(o, "Fragment execution model",
                      "FragStencilRefEXT in compute shader rejected");
    }
    {
        StencilExportOptions o;
        o.execution_model = 0u;
        o.with_color = false;
        o.write_ref = false;
        expect_reject(o, "only valid in fragment shaders",
                      "StencilRefReplacingEXT in vertex shader rejected");
    }
    {
        StencilExportOptions o;
        o.storage_class = 1u;
        o.write_ref = false;
        expect_reject(o, "Output storage class",
                      "FragStencilRefEXT in Input storage rejected");
    }
    for (int kind : {1, 2, 3}) {
        StencilExportOptions o;
        o.type_kind = kind;
        o.with_color = false;
        o.write_ref = false;
        expect_reject(o, "scalar integer",
                      "non-integer FragStencilRefEXT type rejected");
    }
    {
        StencilExportOptions o;
        o.width = 8;
        o.ref_value = 7;
        o.with_color = false;
        expect_reject(o, "8-bit integer",
                      "8-bit FragStencilRefEXT output rejected (VUID 10980)");
    }
    {
        StencilExportOptions o;
        o.duplicate_output = true;
        expect_reject(o, "multiple FragStencilRefEXT outputs",
                      "duplicate FragStencilRefEXT outputs rejected");
    }
    {
        StencilExportOptions o;
        o.duplicate_mode = true;
        expect_reject(o, "declared more than once",
                      "duplicate StencilRefReplacingEXT mode rejected");
    }
    {
        StencilExportOptions o;
        o.mode_extra_operand = true;
        o.duplicate_mode = false;
        expect_reject(o, "malformed StencilRefReplacingEXT",
                      "StencilRefReplacingEXT with extra operand rejected");
    }
    {
        StencilExportOptions o;
        o.branch_partial_write = true;
        expect_reject(o, "every non-helper execution path",
                      "partial-path FragStencilRefEXT write rejected");
    }
    std::printf("  shader_stencil_export: metadata/layout/types and "
                "negative matrix ok\n");
}

int main() {
    std::printf("test_compiler: demo shaders from %s\n", AURORA_SPV_DIR);
    test_vecadd();
    test_saxpy_loop();
    test_shared_memory();
    test_llm_features();
    test_buffer_device_address();
    test_descriptor_indexing();
    test_robust_and_image_arrays();
    test_runtime_descriptor_arrays();
    test_storage_image_r32();
    test_storage_image_g5xc();
    test_atomic_float_meta();
    test_shader_expect_assume();
    test_shader_relaxed_extended_instruction();
    test_shader_replicated_composites();
    test_shader_float_controls2();
    test_workgroup_memory_explicit_layout();
    test_shader_stencil_export();
    test_storage_image_1d();
    test_texel_buffers();
    test_viewport_index();
    test_layer_output();
    test_primitive_id();
    test_draw_parameters();
    test_storage_input_output_16();
    test_diagnostics();
    if (g_failures) {
        std::fprintf(stderr, "test_compiler: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_compiler: PASS\n");
    return 0;
}
