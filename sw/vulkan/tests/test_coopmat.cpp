// VK_KHR_cooperative_matrix compiler/lowering tests (RefBackend, direct link).
//
// Compiles the cooperative-matrix GEMM kernels with the SPIR-V compiler,
// executes them on the Aurora RefBackend with hand-built descriptor memory and
// checks the results against a CPU GEMM.  Also checks the loud rejection of
// unsupported shapes, component types, workgroup sizes and strides.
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
#include "aurora/aisa.hpp"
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

constexpr uint32_t kM = 64;
constexpr uint32_t kN = 64;
constexpr uint32_t kK = 64;

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

void put_u64(std::vector<uint8_t>& v, uint32_t off, uint64_t value) {
    std::memcpy(v.data() + off, &value, 8);
}

aurora::CompileResult compile_file(const std::string& path) {
    const std::vector<uint8_t> blob = read_file(path);
    if (blob.empty()) {
        aurora::CompileResult r;
        r.error = "cannot read " + path;
        return r;
    }
    return aurora::compile_spirv_active(blob.data(), blob.size());
}

aurora::Kernel make_kernel(
    const aurora::CompileResult& cr, uint32_t grid_x, uint32_t grid_y,
    const std::map<uint32_t, uint64_t>& binding_addresses) {
    aurora::Kernel k;
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    k.launch.grid[0] = grid_x;
    k.launch.grid[1] = grid_y;
    k.launch.grid[2] = 1;
    k.launch.block[0] = cr.local_size[0];
    k.launch.block[1] = cr.local_size[1];
    k.launch.block[2] = cr.local_size[2];
    for (const auto& b : cr.bindings) {
        auto it = binding_addresses.find(b.binding);
        CHECK(it != binding_addresses.end(), "missing binding address");
        if (it == binding_addresses.end()) continue;
        put_u64(k.constants, b.const_bank_offset, it->second);
        put_u64(k.constants, b.const_bank_offset + 8, 1u << 20);
    }
    return k;
}

uint32_t lcg_state = 0x9e3779b9u;
uint32_t next_rand() {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state;
}
int8_t rand_i8() {
    // Mixed signs, small enough that the CPU reference cannot overflow int32
    // for K=64 (max |sum| = 64*127*127 < 2^31).
    return static_cast<int8_t>((next_rand() >> 16) & 0xFFu);
}
float rand_f32() {
    return (static_cast<float>(next_rand() >> 8) *
                (1.0f / 16777216.0f) -
            0.5f) *
           4.0f;
}

uint16_t f32_to_f16(float f) {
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

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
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

void test_int8_gemm() {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/coopmat_gemm_int8.spv";
    aurora::CompileResult cr = compile_file(spv);
    CHECK(cr.ok, cr.error.c_str());
    if (!cr.ok) return;
    CHECK(cr.local_size[0] == 32 && cr.local_size[1] == 1 &&
              cr.local_size[2] == 1,
          "coopmat local size is one 32-lane subgroup");
    CHECK(cr.bindings.size() == 3, "coopmat int8 binding count");
    CHECK(cr.smem_bytes > 0 && cr.smem_bytes <= 32 * 1024,
          "coopmat shared-memory tiles fit the 32 KiB limit");
    CHECK(!cr.code.empty(), "coopmat int8 produced code");

    aurora::Memory mem;
    std::string err;
    const uint32_t a_bytes = kM * kK;
    const uint32_t b_bytes = kK * kN;
    const uint32_t c_bytes = kM * kN * 4;
    const uint64_t a = mem.allocate(a_bytes, 16, &err);
    const uint64_t b = mem.allocate(b_bytes, 16, &err);
    const uint64_t c = mem.allocate(c_bytes, 16, &err);
    CHECK(a && b && c, "device memory allocation");
    if (!a || !b || !c) return;

    std::vector<int8_t> ha(a_bytes), hb(b_bytes);
    std::vector<int32_t> ref(kM * kN, 0);
    for (auto& x : ha) x = rand_i8();
    for (auto& x : hb) x = rand_i8();
    for (uint32_t i = 0; i < kM; ++i)
        for (uint32_t j = 0; j < kN; ++j) {
            int32_t acc = 0;
            for (uint32_t k = 0; k < kK; ++k)
                acc += static_cast<int32_t>(ha[i * kK + k]) *
                       static_cast<int32_t>(hb[k * kN + j]);
            ref[i * kN + j] = acc;
        }
    CHECK(mem.write(a, ha.data(), ha.size(), &err), err.c_str());
    CHECK(mem.write(b, hb.data(), hb.size(), &err), err.c_str());

    aurora::Kernel kernel = make_kernel(cr, kM / 16, kN / 16, {{0, a}, {1, b}, {2, c}});
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(kernel, mem);
    CHECK(r.ok, r.fault.message.c_str());
    if (!r.ok) return;

    std::vector<int32_t> got(kM * kN);
    CHECK(mem.read(c, got.data(), got.size() * 4, &err), err.c_str());
    uint32_t bad = 0;
    for (uint32_t i = 0; i < got.size(); ++i)
        if (got[i] != ref[i]) ++bad;
    CHECK(bad == 0, "int8 cooperative GEMM matches the CPU reference");
    if (bad)
        std::fprintf(stderr, "  int8 mismatches: %u/%zu\n", bad, got.size());
    std::printf("  int8 coopmat GEMM %ux%ux%u: %s (smem %u B, %llu instrs)\n",
                kM, kN, kK, bad == 0 ? "PASS" : "FAIL", cr.smem_bytes,
                static_cast<unsigned long long>(r.instructions));
}

void test_fp16_gemm() {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/coopmat_gemm_fp16.spv";
    aurora::CompileResult cr = compile_file(spv);
    CHECK(cr.ok, cr.error.c_str());
    if (!cr.ok) return;

    aurora::Memory mem;
    std::string err;
    const uint32_t a_bytes = kM * kK * 2;
    const uint32_t b_bytes = kK * kN * 2;
    const uint32_t c_bytes = kM * kN * 4;
    const uint64_t a = mem.allocate(a_bytes, 16, &err);
    const uint64_t b = mem.allocate(b_bytes, 16, &err);
    const uint64_t c = mem.allocate(c_bytes, 16, &err);
    CHECK(a && b && c, "device memory allocation");
    if (!a || !b || !c) return;

    std::vector<uint16_t> ha(a_bytes / 2), hb(b_bytes / 2);
    std::vector<float> ref(kM * kN, 0.0f);
    for (auto& x : ha) x = f32_to_f16(rand_f32());
    for (auto& x : hb) x = f32_to_f16(rand_f32());
    for (uint32_t i = 0; i < kM; ++i)
        for (uint32_t j = 0; j < kN; ++j) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < kK; ++k)
                acc += f16_to_f32(ha[i * kK + k]) * f16_to_f32(hb[k * kN + j]);
            ref[i * kN + j] = acc;
        }
    CHECK(mem.write(a, ha.data(), ha.size() * 2, &err), err.c_str());
    CHECK(mem.write(b, hb.data(), hb.size() * 2, &err), err.c_str());

    aurora::Kernel kernel = make_kernel(cr, kM / 16, kN / 16, {{0, a}, {1, b}, {2, c}});
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(kernel, mem);
    CHECK(r.ok, r.fault.message.c_str());
    if (!r.ok) return;

    std::vector<float> got(kM * kN);
    CHECK(mem.read(c, got.data(), got.size() * 4, &err), err.c_str());
    uint32_t bad = 0;
    double max_err = 0.0;
    for (uint32_t i = 0; i < got.size(); ++i) {
        const double e = std::fabs(static_cast<double>(got[i]) -
                                   static_cast<double>(ref[i]));
        max_err = std::max(max_err, e);
        if (e > 1e-3 * std::max(1.0, std::fabs(static_cast<double>(ref[i]))))
            ++bad;
    }
    CHECK(bad == 0, "fp16 cooperative GEMM matches the CPU reference");
    if (bad)
        std::fprintf(stderr, "  fp16 mismatches: %u/%zu (max err %g)\n", bad,
                     got.size(), max_err);
    std::printf("  fp16 coopmat GEMM %ux%ux%u: %s (max err %.3g)\n", kM, kN,
                kK, bad == 0 ? "PASS" : "FAIL", max_err);
}

void test_rejections() {
    struct Case {
        const char* file;
        const char* needle;
    } cases[] = {
        {"coopmat_bad_shape.spv", "unsupported cooperative matrix shape"},
        {"coopmat_bad_local.spv", "local_size_x = 32"},
        {"coopmat_bad_type.spv", "cooperative matrix input component width"},
        {"coopmat_bad_stride.spv", "18-bit immediate range"},
    };
    for (const Case& c : cases) {
        const std::string spv = std::string(AURORA_SPV_DIR) + "/" + c.file;
        aurora::CompileResult cr = compile_file(spv);
        CHECK(!cr.ok, "unsupported cooperative matrix shader is rejected");
        CHECK(cr.error.find(c.needle) != std::string::npos,
              "rejection diagnostic names the unsupported construct");
        if (!cr.ok && cr.error.find(c.needle) == std::string::npos)
            std::fprintf(stderr, "  %s: got '%s'\n", c.file, cr.error.c_str());
        else
            std::printf("  reject %s: %s\n", c.file, cr.error.c_str());
    }
}

}  // namespace


// ---------------------------------------------------------------------------
// Direct AISA MMA.M16N8K16 / .F16 execution test
// ---------------------------------------------------------------------------
namespace {

void put_u64_bank(std::vector<uint8_t>& bank, uint32_t off, uint64_t value) {
    std::memcpy(bank.data() + off, &value, 8);
}

uint16_t f16_of(float f) { return f32_to_f16(f); }

void test_mma_backend() {
    using namespace aurora::aisa;
    auto backend = aurora::make_ref_backend();
    {
        // ---- INT8 MMA ----------------------------------------------------
        std::vector<int8_t> a(16 * 16), b(16 * 8);
        std::vector<int32_t> c(16 * 8, 0);
        for (auto& x : a) x = rand_i8();
        for (auto& x : b) x = rand_i8();
        for (auto& x : c)
            x = static_cast<int32_t>(next_rand() & 0xFFFFu) - 0x8000;
        std::vector<int32_t> ref(16 * 8, 0);
        for (int r = 0; r < 16; ++r)
            for (int j = 0; j < 8; ++j) {
                int32_t acc = c[r * 8 + j];
                for (int k = 0; k < 16; ++k)
                    acc += static_cast<int32_t>(a[r * 16 + k]) *
                           static_cast<int32_t>(b[k * 8 + j]);
                ref[r * 8 + j] = acc;
            }
        std::vector<uint8_t> input(32 * 32, 0);
        for (int lane = 0; lane < 32; ++lane) {
            uint8_t* rec = input.data() + lane * 32;
            for (int w = 0; w < 2; ++w)
                for (int i = 0; i < 4; ++i)
                    rec[4 * w + i] = static_cast<uint8_t>(
                        a[8 * lane + 4 * w + i]);
            for (int i = 0; i < 4; ++i)
                rec[8 + i] = static_cast<uint8_t>(b[4 * lane + i]);
            std::memcpy(rec + 16, &c[4 * lane], 16);
        }
        aurora::Memory mem;
        std::string err;
        const uint64_t in = mem.allocate(input.size(), 16, &err);
        const uint64_t out = mem.allocate(32 * 16, 16, &err);
        CHECK(in && out, "mma int8 allocations");
        if (!in || !out) return;
        CHECK(mem.write(in, input.data(), input.size(), &err), err.c_str());

        Builder builder;
        builder.emit(make_s2r(1, SR_LANEID));
        builder.emit(make_alu_imm(alu::SHL, 2, 1, 5));  // lane*32
        builder.emit(make_ldc(30, 0x100));
        builder.emit(make_ldc(31, 0x104));
        builder.emit(make_mov_imm(29, 1));
        builder.emit(make_imad_wide(30, 2, 29, 30));
        builder.emit(make_ldg(16, 30, 0, TYP_U64));
        builder.emit(make_ldg(20, 30, 8, TYP_U32));
        builder.emit(make_ldg(22, 30, 16, TYP_128));
        builder.emit(make_mma(mma::M16N8K16, 22, 16, 20, 22));
        builder.emit(make_alu_imm(alu::SHL, 2, 1, 4));  // lane*16
        builder.emit(make_ldc(30, 0x110));
        builder.emit(make_ldc(31, 0x114));
        builder.emit(make_imad_wide(30, 2, 29, 30));
        builder.emit(make_stg(30, 22, 0, TYP_128));
        builder.emit(make_exit());
        std::string berr;
        CHECK(builder.finish(&berr), berr.c_str());
        aurora::Kernel k;
        k.code = builder.words();
        k.entry_pc = 0;
        k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
        put_u64_bank(k.constants, 0x100, in);
        put_u64_bank(k.constants, 0x110, out);
        k.launch.grid[0] = 1;
        k.launch.block[0] = 32;
        const aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, r.fault.message.c_str());
        std::vector<int32_t> got(32 * 4);
        CHECK(mem.read(out, got.data(), got.size() * 4, &err), err.c_str());
        // The output is lane-linear: lane l words 4l..4l+3 = ref flat[4l..].
        uint32_t bad = 0;
        for (int lane = 0; lane < 32; ++lane)
            for (int w = 0; w < 4; ++w)
                if (got[4 * lane + w] != ref[4 * lane + w]) ++bad;
        CHECK(bad == 0, "MMA.M16N8K16 matches the INT8 golden model");
        std::printf("  MMA.M16N8K16: %s\n", bad == 0 ? "PASS" : "FAIL");
    }
    {
        // ---- FP16 MMA ----------------------------------------------------
        std::vector<uint16_t> a(16 * 16), b(16 * 8);
        std::vector<float> c(16 * 8, 0.0f), ref(16 * 8, 0.0f);
        for (auto& x : a) x = f16_of(rand_f32());
        for (auto& x : b) x = f16_of(rand_f32());
        for (auto& x : c) x = rand_f32();
        for (int r = 0; r < 16; ++r)
            for (int j = 0; j < 8; ++j) {
                float acc = c[r * 8 + j];
                for (int k = 0; k < 16; ++k) {
                    volatile float product =
                        f16_to_f32(a[r * 16 + k]) * f16_to_f32(b[k * 8 + j]);
                    acc = acc + product;
                }
                ref[r * 8 + j] = acc;
            }
        std::vector<uint8_t> input(32 * 48, 0);
        for (int lane = 0; lane < 32; ++lane) {
            uint8_t* rec = input.data() + lane * 48;
            for (int w = 0; w < 4; ++w) {
                const uint32_t word =
                    static_cast<uint32_t>(a[8 * lane + 2 * w]) |
                    (static_cast<uint32_t>(a[8 * lane + 2 * w + 1]) << 16);
                std::memcpy(rec + 4 * w, &word, 4);
            }
            for (int w = 0; w < 2; ++w) {
                const uint32_t word =
                    static_cast<uint32_t>(b[4 * lane + 2 * w]) |
                    (static_cast<uint32_t>(b[4 * lane + 2 * w + 1]) << 16);
                std::memcpy(rec + 16 + 4 * w, &word, 4);
            }
            std::memcpy(rec + 32, &c[4 * lane], 16);
        }
        aurora::Memory mem;
        std::string err;
        const uint64_t in = mem.allocate(input.size(), 16, &err);
        const uint64_t out = mem.allocate(32 * 16, 16, &err);
        CHECK(in && out, "mma fp16 allocations");
        if (!in || !out) return;
        CHECK(mem.write(in, input.data(), input.size(), &err), err.c_str());

        Builder builder;
        builder.emit(make_s2r(1, SR_LANEID));
        builder.emit(make_alu_imm(alu::SHL, 2, 1, 5));  // lane*32
        builder.emit(make_alu_imm(alu::SHL, 3, 1, 4));  // lane*16
        builder.emit(make_alu(alu::IADD, 2, 2, 3));     // lane*48
        builder.emit(make_ldc(30, 0x100));
        builder.emit(make_ldc(31, 0x104));
        builder.emit(make_mov_imm(29, 1));
        builder.emit(make_imad_wide(30, 2, 29, 30));
        builder.emit(make_ldg(16, 30, 0, TYP_128));
        builder.emit(make_ldg(20, 30, 16, TYP_U64));
        builder.emit(make_ldg(22, 30, 32, TYP_128));
        builder.emit(make_mma(mma::M16N8K16_F16, 22, 16, 20, 22));
        builder.emit(make_alu_imm(alu::SHL, 2, 1, 4));
        builder.emit(make_ldc(30, 0x110));
        builder.emit(make_ldc(31, 0x114));
        builder.emit(make_imad_wide(30, 2, 29, 30));
        builder.emit(make_stg(30, 22, 0, TYP_128));
        builder.emit(make_exit());
        std::string berr;
        CHECK(builder.finish(&berr), berr.c_str());
        aurora::Kernel k;
        k.code = builder.words();
        k.entry_pc = 0;
        k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
        put_u64_bank(k.constants, 0x100, in);
        put_u64_bank(k.constants, 0x110, out);
        k.launch.grid[0] = 1;
        k.launch.block[0] = 32;
        const aurora::DispatchResult r = backend->dispatch(k, mem);
        CHECK(r.ok, r.fault.message.c_str());
        std::vector<float> got(32 * 4);
        CHECK(mem.read(out, got.data(), got.size() * 4, &err), err.c_str());
        uint32_t bad = 0;
        for (int lane = 0; lane < 32; ++lane)
            for (int w = 0; w < 4; ++w) {
                const double e = std::fabs(static_cast<double>(
                    got[4 * lane + w] - ref[4 * lane + w]));
                if (e > 1e-6 * std::max(1.0, std::fabs(
                                                static_cast<double>(
                                                    ref[4 * lane + w]))))
                    ++bad;
            }
        CHECK(bad == 0, "MMA.M16N8K16.F16 matches the FP16 golden model");
        std::printf("  MMA.M16N8K16.F16: %s\n", bad == 0 ? "PASS" : "FAIL");
    }
}

}  // namespace

int main() {
    test_mma_backend();
    test_int8_gemm();
    test_fp16_gemm();
    test_rejections();
    if (g_failures) {
        std::fprintf(stderr, "test_coopmat: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_coopmat: PASS\n");
    return 0;
}

