// Direct SimBackend test: compile vecadd.spv, build the constant bank exactly
// like the ICD does, run it on aurora_sim and validate the results.
//
// This does not involve the Vulkan loader; it pins down the backend contract
// (memory relocation, descriptor rewriting, push constants, copy-back) and the
// loud rejection of launches the RTL build cannot execute.
//
// Exit status: 0 PASS, 1 FAIL, 77 SKIP (simulator absent or backend built out).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "aurora/aisa.hpp"
#include "aurora/backend.hpp"
#include "aurora/compiler.hpp"
#include "aurora/compiler_llvm.hpp"
#include "int64_reference.hpp"

namespace {

int checks = 0;
int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++checks;                                                            \
        if (!(cond)) {                                                       \
            ++failures;                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         #cond);                                             \
        }                                                                    \
    } while (0)

bool read_file(const char* path, std::vector<uint8_t>* out) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0) {
        std::fclose(f);
        return false;
    }
    out->resize(static_cast<size_t>(n));
    const size_t got = std::fread(out->data(), 1, out->size(), f);
    std::fclose(f);
    return got == out->size();
}

template <typename T>
void put(std::vector<uint8_t>* bank, uint32_t offset, const T& value) {
    std::memcpy(bank->data() + offset, &value, sizeof value);
}

void run_i64_breadth_rtl(aurora::AuroraBackend* backend,
                         const aurora::CompileOptions& opts,
                         std::string* err) {
#ifdef AURORA_SPV_DIR
    const std::string dir = std::string(AURORA_SPV_DIR) + "/";
#else
    const std::string dir;
#endif
    auto read_spv = [&](const char* name, std::vector<uint8_t>* out) {
        return read_file((dir + name).c_str(), out);
    };

    // ---- compute: scalar ops, conversions, 64-bit vector and push constants
    {
        std::vector<uint8_t> spv;
        CHECK(read_spv("int64_ops.spv", &spv));
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: int64_ops: %s\n",
                         cr.error.c_str());
        } else {
            CHECK(cr.bindings.size() == 1);
            CHECK(cr.local_size[0] == 32);
            if (cr.bindings.size() == 1) {
                aurora::Memory mem;
                const uint64_t buf = mem.allocate(8192, 16, err);
                CHECK(buf != 0);
                if (buf) {
                    aurora::Kernel k;
                    k.name = "int64_ops";
                    k.code = cr.code;
                    k.entry_pc = cr.entry_pc[0];
                    k.smem_bytes = cr.smem_bytes;
                    k.num_gprs = cr.num_gprs;
                    k.launch.grid[0] = 1;
                    k.launch.grid[1] = 1;
                    k.launch.grid[2] = 1;
                    k.launch.block[0] = cr.local_size[0];
                    k.launch.block[1] = 1;
                    k.launch.block[2] = 1;
                    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                    put(&k.constants, aurora::abi::HEADER_GRID, 1u);
                    put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
                    put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
                    put(&k.constants, aurora::abi::HEADER_BLOCK, 32u);
                    put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                    put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                    put(&k.constants, aurora::abi::HEADER_SMEM, 0u);
                    const uint32_t boff = cr.bindings[0].const_bank_offset;
                    const uint64_t range = 8192;
                    put(&k.constants, boff, buf);
                    put(&k.constants, boff + 8, range);
                    auto run_batch = [&](const uint64_t in[64], uint64_t seed,
                                         const char* label) {
                        std::vector<uint8_t> data(8192, 0);
                        for (size_t i = 0; i < 64; ++i)
                            std::memcpy(data.data() + 8 * i, &in[i], 8);
                        CHECK(mem.write(buf, data.data(), data.size(), err));
                        put(&k.constants, aurora::abi::PUSH_CONSTANT, seed);
                        const aurora::DispatchResult r =
                            backend->dispatch(k, mem);
                        CHECK(r.ok);
                        if (!r.ok) {
                            std::fprintf(stderr,
                                         "test_sim_backend: int64_ops %s: %s\n",
                                         label, r.fault.message.c_str());
                            return uint32_t{1};
                        }
                        std::vector<uint8_t> out(8192, 0);
                        CHECK(mem.read(buf, out.data(), out.size(), err));
                        uint32_t bad = 0;
                        for (uint32_t lane = 0; lane < 32; ++lane) {
                            uint64_t want[20] = {};
                            aurora_i64_test::compute_ops_expected(
                                in[2u * lane], in[2u * lane + 1u], seed,
                                want);
                            for (uint32_t j = 0; j < 20; ++j) {
                                const size_t off =
                                    8u * (64u + 20u * lane + j);
                                uint64_t got = 0;
                                std::memcpy(&got, out.data() + off, 8);
                                if (got != want[j]) {
                                    if (bad < 4)
                                        std::fprintf(
                                            stderr,
                                            "int64_ops RTL %s lane %u out %u: "
                                            "got %016llx want %016llx\n",
                                            label, lane, j,
                                            static_cast<unsigned long long>(
                                                got),
                                            static_cast<unsigned long long>(
                                                want[j]));
                                    ++bad;
                                }
                            }
                        }
                        CHECK(bad == 0);
                        if (bad == 0)
                            std::printf("int64_ops RTL %s: %llu cycles, "
                                        "32 lanes x 20 results exact\n",
                                        label,
                                        static_cast<unsigned long long>(
                                            r.cycles));
                        return bad;
                    };
                    uint64_t inputs[64] = {};
                    aurora_i64_test::fill_directed_inputs(inputs);
                    run_batch(inputs, 0x0123456789ABCDEFull, "directed");
                    aurora_i64_test::fill_random_inputs(
                        0x13579BDF2468ACE0ull, inputs);
                    run_batch(inputs, 0x55AA55AA55AA55AAull, "random");
                }
            }
        }
    }

    // ---- compute: 64-bit vector storage layout (std430 u64vec2, 16 bytes)
    {
        std::vector<uint8_t> spv;
        CHECK(read_spv("int64_vec.spv", &spv));
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: int64_vec: %s\n",
                         cr.error.c_str());
        } else if (cr.bindings.size() == 1) {
            aurora::Memory mem;
            const uint64_t buf = mem.allocate(4096, 16, err);
            CHECK(buf != 0);
            if (buf) {
                const uint64_t ax = 0xFFFFFFFFFFFFFFFBull;
                const uint64_t ay = 0xFFFFFFFFFFFFFFFFull;
                const uint64_t bx = 5ull;
                const uint64_t by = 0x8000000000000000ull;
                std::vector<uint8_t> data(4096, 0);
                std::memcpy(data.data(), &ax, 8);
                std::memcpy(data.data() + 8, &ay, 8);
                std::memcpy(data.data() + 16, &bx, 8);
                std::memcpy(data.data() + 24, &by, 8);
                CHECK(mem.write(buf, data.data(), data.size(), err));
                aurora::Kernel k;
                k.name = "int64_vec";
                k.code = cr.code;
                k.entry_pc = cr.entry_pc[0];
                k.smem_bytes = cr.smem_bytes;
                k.num_gprs = cr.num_gprs;
                k.launch.grid[0] = 1;
                k.launch.grid[1] = 1;
                k.launch.grid[2] = 1;
                k.launch.block[0] = 1;
                k.launch.block[1] = 1;
                k.launch.block[2] = 1;
                k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                put(&k.constants, aurora::abi::HEADER_GRID, 1u);
                put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
                put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
                put(&k.constants, aurora::abi::HEADER_BLOCK, 1u);
                put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                put(&k.constants, aurora::abi::HEADER_SMEM, 0u);
                const uint32_t boff = cr.bindings[0].const_bank_offset;
                const uint64_t range = 4096;
                put(&k.constants, boff, buf);
                put(&k.constants, boff + 8, range);
                const aurora::DispatchResult r = backend->dispatch(k, mem);
                CHECK(r.ok);
                if (!r.ok) {
                    std::fprintf(stderr, "test_sim_backend: int64_vec: %s\n",
                                 r.fault.message.c_str());
                } else {
                    std::vector<uint8_t> out(4096, 0);
                    CHECK(mem.read(buf, out.data(), out.size(), err));
                    auto u64at = [&](size_t off) {
                        uint64_t x = 0;
                        std::memcpy(&x, out.data() + off, 8);
                        return x;
                    };
                    uint32_t bad = 0;
                    if (u64at(32) != ax + bx || u64at(40) != ay + by) ++bad;
                    if (u64at(48) != (ax > bx ? ax : bx) ||
                        u64at(56) != (ay > by ? ay : by))
                        ++bad;
                    if (u64at(64) != 5ull || u64at(72) != by) ++bad;
                    CHECK(bad == 0);
                    if (bad == 0)
                        std::printf("int64_vec RTL: %llu cycles, std430 "
                                    "u64vec2 16-byte stride exact\n",
                                    static_cast<unsigned long long>(
                                        r.cycles));
                }
            }
        }
    }

    // ---- standalone extended-operations SPIR-V (carry/borrow/mul-extended/
    // bitfield/bitreverse/bitcount)
    {
        const std::vector<uint8_t> spv = aurora_i64_test::extended_spirv();
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: int64_extended: %s\n",
                         cr.error.c_str());
        } else if (cr.bindings.size() == 1) {
            aurora::Memory mem;
            const uint64_t buf = mem.allocate(4096, 16, err);
            CHECK(buf != 0);
            if (buf) {
                aurora::Kernel k;
                k.name = "int64_extended";
                k.code = cr.code;
                k.entry_pc = cr.entry_pc[0];
                k.smem_bytes = cr.smem_bytes;
                k.num_gprs = cr.num_gprs;
                k.launch.grid[0] = 1;
                k.launch.grid[1] = 1;
                k.launch.grid[2] = 1;
                k.launch.block[0] = 1;
                k.launch.block[1] = 1;
                k.launch.block[2] = 1;
                k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                put(&k.constants, aurora::abi::HEADER_GRID, 1u);
                put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
                put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
                put(&k.constants, aurora::abi::HEADER_BLOCK, 1u);
                put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                put(&k.constants, aurora::abi::HEADER_SMEM, 0u);
                const uint32_t boff = cr.bindings[0].const_bank_offset;
                const uint64_t range = 4096;
                put(&k.constants, boff, buf);
                put(&k.constants, boff + 8, range);
                const uint64_t pairs[][2] = {
                    {0xFEDCBA9876543210ull, 0x123456789ABCDEF0ull},
                    {0x8000000000000000ull, 0x7FFFFFFFFFFFFFFFull},
                };
                uint32_t bad_total = 0;
                uint64_t cycles_total = 0;
                for (const auto& pair : pairs) {
                    std::vector<uint8_t> data(4096, 0);
                    std::memcpy(data.data(), &pair[0], 8);
                    std::memcpy(data.data() + 8, &pair[1], 8);
                    CHECK(mem.write(buf, data.data(), data.size(), err));
                    const aurora::DispatchResult r =
                        backend->dispatch(k, mem);
                    CHECK(r.ok);
                    if (!r.ok) continue;
                    cycles_total += r.cycles;
                    std::vector<uint8_t> out(4096, 0);
                    CHECK(mem.read(buf, out.data(), out.size(), err));
                    uint64_t want[13] = {};
                    aurora_i64_test::extended_expected(pair[0], pair[1], want);
                    for (uint32_t j = 0; j < 13; ++j) {
                        uint64_t got = 0;
                        std::memcpy(&got, out.data() + 8u * (2u + j), 8);
                        if (got != want[j]) {
                            if (bad_total < 8)
                                std::fprintf(
                                    stderr,
                                    "int64_extended RTL out %u: got %016llx "
                                    "want %016llx\n",
                                    j,
                                    static_cast<unsigned long long>(got),
                                    static_cast<unsigned long long>(want[j]));
                            ++bad_total;
                        }
                    }
                }
                CHECK(bad_total == 0);
                if (bad_total == 0)
                    std::printf("int64_extended RTL: %llu cycles, 2x13 "
                                "results exact\n",
                                static_cast<unsigned long long>(
                                    cycles_total));
            }
        }
    }

    // ---- vertex/fragment stages with 64-bit push constants and arithmetic
    constexpr uint32_t kThreads = 64;
    const uint64_t mul = 0x0000000123456789ull;
    const uint64_t add = 0x0000000100000000ull;
    {
        std::vector<uint8_t> spv;
        CHECK(read_spv("int64_push.vert.spv", &spv));
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: int64_push.vert: %s\n",
                         cr.error.c_str());
        } else {
            CHECK(cr.graphics.input_stride == 16);
            CHECK(cr.graphics.output_stride == 32);
            CHECK(cr.graphics.push_constant_bytes == 16);
            aurora::Memory mem;
            const uint32_t is = cr.graphics.input_stride;
            const uint32_t os = cr.graphics.output_stride;
            const uint64_t in = mem.allocate(kThreads * is, 16, err);
            const uint64_t outb = mem.allocate(kThreads * os, 16, err);
            CHECK(in && outb);
            if (in && outb) {
                std::vector<uint8_t> staged(kThreads * is, 0);
                for (uint32_t tid = 0; tid < kThreads; ++tid) {
                    const float pos[4] = {tid * 0.25f, -1.5f,
                                          static_cast<float>(tid % 5), 1.0f};
                    std::memcpy(staged.data() + tid * is, pos, sizeof pos);
                }
                CHECK(mem.write(in, staged.data(), staged.size(), err));
                std::vector<uint8_t> out_zero(kThreads * os, 0);
                CHECK(mem.write(outb, out_zero.data(), out_zero.size(), err));
                aurora::Kernel k;
                k.name = "int64_push.vert";
                k.code = cr.code;
                k.entry_pc = cr.entry_pc[0];
                k.smem_bytes = cr.smem_bytes;
                k.num_gprs = cr.num_gprs;
                k.launch.grid[0] = 1;
                k.launch.grid[1] = 1;
                k.launch.grid[2] = 1;
                k.launch.block[0] = kThreads;
                k.launch.block[1] = 1;
                k.launch.block[2] = 1;
                k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                put(&k.constants, aurora::abi::HEADER_GRID, 1u);
                put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
                put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
                put(&k.constants, aurora::abi::HEADER_BLOCK, kThreads);
                put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                put(&k.constants, aurora::abi::HEADER_SMEM, 0u);
                put(&k.constants, aurora::abi::GRAPHICS_IN_BASE, in);
                put(&k.constants, aurora::abi::GRAPHICS_IN_STRIDE, is);
                put(&k.constants, aurora::abi::GRAPHICS_OUT_BASE, outb);
                put(&k.constants, aurora::abi::GRAPHICS_OUT_STRIDE, os);
                put(&k.constants, aurora::abi::GRAPHICS_INVOCATION_COUNT,
                    kThreads);
                put(&k.constants, aurora::abi::GRAPHICS_VERTEX_INDEX_BASE, 0u);
                put(&k.constants, aurora::abi::PUSH_CONSTANT, mul);
                put(&k.constants, aurora::abi::PUSH_CONSTANT + 8, add);
                const aurora::DispatchResult r =
                    backend->dispatch(k, mem);
                CHECK(r.ok);
                if (!r.ok) {
                    std::fprintf(stderr,
                                 "test_sim_backend: int64_push.vert: %s\n",
                                 r.fault.message.c_str());
                } else {
                    std::vector<uint8_t> out(kThreads * os, 0);
                    CHECK(mem.read(outb, out.data(), out.size(), err));
                    uint32_t bad = 0;
                    for (uint32_t tid = 0; tid < kThreads; ++tid) {
                        const float pos[4] = {tid * 0.25f, -1.5f,
                                              static_cast<float>(tid % 5),
                                              1.0f};
                        for (int j = 0; j < 4; ++j) {
                            float got = 0.0f;
                            std::memcpy(&got,
                                        out.data() + tid * os + 4 * j, 4);
                            if (got != pos[j]) ++bad;
                        }
                        const uint64_t t =
                            (static_cast<uint64_t>(tid) + 1u) * mul + add;
                        const uint64_t r64 = (t << 7) | (t >> 57);
                        const uint32_t want_tag =
                            static_cast<uint32_t>(r64 ^ (r64 >> 32));
                        uint32_t got_tag = 0;
                        std::memcpy(&got_tag, out.data() + tid * os + 16, 4);
                        if (got_tag != want_tag) ++bad;
                    }
                    CHECK(bad == 0);
                    if (bad == 0)
                        std::printf("int64_push.vert RTL: %llu cycles, "
                                    "64/64 vertex records exact\n",
                                    static_cast<unsigned long long>(
                                        r.cycles));
                }
            }
        }
    }
    {
        std::vector<uint8_t> spv;
        CHECK(read_spv("int64_push.frag.spv", &spv));
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: int64_push.frag: %s\n",
                         cr.error.c_str());
        } else {
            CHECK(cr.graphics.input_stride == 48);
            CHECK(cr.graphics.output_stride == 16);
            CHECK(cr.graphics.push_constant_bytes == 16);
            aurora::Memory mem;
            const uint32_t is = cr.graphics.input_stride;
            const uint32_t os = cr.graphics.output_stride;
            const uint64_t in = mem.allocate(kThreads * is, 16, err);
            const uint64_t outb = mem.allocate(kThreads * os, 16, err);
            CHECK(in && outb);
            if (in && outb) {
                std::vector<uint8_t> staged(kThreads * is, 0);
                std::vector<uint32_t> tags(kThreads, 0);
                for (uint32_t tid = 0; tid < kThreads; ++tid) {
                    tags[tid] = tid == 0
                                    ? 0u
                                    : 0x80000000u + tid * 0x01010101u;
                    std::memcpy(staged.data() + tid * is + 32, &tags[tid], 4);
                }
                CHECK(mem.write(in, staged.data(), staged.size(), err));
                std::vector<uint8_t> out_zero(kThreads * os, 0);
                CHECK(mem.write(outb, out_zero.data(), out_zero.size(), err));
                aurora::Kernel k;
                k.name = "int64_push.frag";
                k.code = cr.code;
                k.entry_pc = cr.entry_pc[0];
                k.smem_bytes = cr.smem_bytes;
                k.num_gprs = cr.num_gprs;
                k.launch.grid[0] = 1;
                k.launch.grid[1] = 1;
                k.launch.grid[2] = 1;
                k.launch.block[0] = kThreads;
                k.launch.block[1] = 1;
                k.launch.block[2] = 1;
                k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                put(&k.constants, aurora::abi::HEADER_GRID, 1u);
                put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
                put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
                put(&k.constants, aurora::abi::HEADER_BLOCK, kThreads);
                put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                put(&k.constants, aurora::abi::HEADER_SMEM, 0u);
                put(&k.constants, aurora::abi::GRAPHICS_IN_BASE, in);
                put(&k.constants, aurora::abi::GRAPHICS_IN_STRIDE, is);
                put(&k.constants, aurora::abi::GRAPHICS_OUT_BASE, outb);
                put(&k.constants, aurora::abi::GRAPHICS_OUT_STRIDE, os);
                put(&k.constants, aurora::abi::GRAPHICS_INVOCATION_COUNT,
                    kThreads);
                put(&k.constants, aurora::abi::GRAPHICS_VERTEX_INDEX_BASE, 0u);
                put(&k.constants, aurora::abi::PUSH_CONSTANT, mul);
                put(&k.constants, aurora::abi::PUSH_CONSTANT + 8, add);
                const aurora::DispatchResult r =
                    backend->dispatch(k, mem);
                CHECK(r.ok);
                if (!r.ok) {
                    std::fprintf(stderr,
                                 "test_sim_backend: int64_push.frag: %s\n",
                                 r.fault.message.c_str());
                } else {
                    std::vector<uint8_t> out(kThreads * os, 0);
                    CHECK(mem.read(outb, out.data(), out.size(), err));
                    uint32_t bad = 0;
                    const float inv = 1.0f / 65535.0f;
                    for (uint32_t tid = 0; tid < kThreads; ++tid) {
                        const uint64_t x =
                            static_cast<uint64_t>(tags[tid]) * mul + add;
                        const float f =
                            static_cast<float>(
                                static_cast<uint32_t>(x & 0xFFFFu)) * inv;
                        const uint64_t above = x > add ? 1u : 0u;
                        const uint64_t flag = (x & 1u) * above;
                        const float want[4] = {
                            flag != 0 ? f : 0.0f, flag != 0 ? 0.0f : f,
                            0.0f, 1.0f};
                        for (int j = 0; j < 4; ++j) {
                            float got = 0.0f;
                            std::memcpy(&got,
                                        out.data() + tid * os + 4 * j, 4);
                            if (got != want[j]) ++bad;
                        }
                    }
                    CHECK(bad == 0);
                    if (bad == 0)
                        std::printf("int64_push.frag RTL: %llu cycles, "
                                    "64/64 fragments exact\n",
                                    static_cast<unsigned long long>(
                                        r.cycles));
                }
            }
        }
    }
}

void run_int16_rtl(aurora::AuroraBackend* backend,
                   const aurora::CompileOptions& opts, std::string* err) {
#ifdef AURORA_SPV_DIR
    const std::string dir = std::string(AURORA_SPV_DIR) + "/";
#else
    const std::string dir;
#endif
    std::vector<uint8_t> spv;
    CHECK(read_file((dir + "int16_ops.spv").c_str(), &spv));
    aurora::CompileResult cr =
        aurora::compile_spirv(spv.data(), spv.size(), opts);
    CHECK(cr.ok);
    if (!cr.ok) {
        std::fprintf(stderr, "test_sim_backend: int16_ops: %s\n",
                     cr.error.c_str());
        return;
    }
    CHECK(cr.bindings.size() == 2);
    aurora::Memory mem;
    const uint64_t in = mem.allocate(128, 16, err);
    const uint64_t out = mem.allocate(1024, 16, err);
    CHECK(in != 0 && out != 0);
    if (!in || !out) return;
    std::vector<uint8_t> in_bytes(128, 0);
    int16_t a[32], b[32];
    for (int i = 0; i < 32; ++i) {
        a[i] = static_cast<int16_t>((i * 4321 - 16000) ^ (i << 9));
        b[i] = static_cast<int16_t>(i * -987 - 12345 + i * i * 17);
        std::memcpy(in_bytes.data() + 2 * i, &a[i], 2);
        std::memcpy(in_bytes.data() + 64 + 2 * i, &b[i], 2);
    }
    CHECK(mem.write(in, in_bytes.data(), in_bytes.size(), err));
    aurora::Kernel k;
    k.name = "int16_ops";
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = 32;
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    put(&k.constants, aurora::abi::HEADER_GRID, 1u);
    put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
    put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
    put(&k.constants, aurora::abi::HEADER_BLOCK, 32u);
    put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
    put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
    put(&k.constants, aurora::abi::HEADER_SMEM, 0u);
    for (const auto& bd : cr.bindings) {
        const uint64_t addr = bd.binding == 0 ? in : out;
        put(&k.constants, bd.const_bank_offset, addr);
        put(&k.constants, bd.const_bank_offset + 8,
            static_cast<uint64_t>(bd.binding == 0 ? 128 : 1024));
    }
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    CHECK(r.ok);
    if (!r.ok) {
        std::fprintf(stderr, "test_sim_backend: int16_ops dispatch: %s\n",
                     r.fault.message.c_str());
        return;
    }
    std::vector<uint8_t> got(1024, 0);
    CHECK(mem.read(out, got.data(), got.size(), err));
    auto rd16 = [&](uint32_t off) {
        int16_t v = 0;
        std::memcpy(&v, got.data() + off, 2);
        return v;
    };
    auto rdu16 = [&](uint32_t off) {
        uint16_t v = 0;
        std::memcpy(&v, got.data() + off, 2);
        return v;
    };
    auto rd32 = [&](uint32_t off) {
        int32_t v = 0;
        std::memcpy(&v, got.data() + off, 4);
        return v;
    };
    uint32_t bad = 0;
    for (int i = 0; i < 32; ++i) {
        const int32_t ai = a[i], bi = b[i];
        const uint16_t lsr = static_cast<uint16_t>(
            (static_cast<uint32_t>(static_cast<uint16_t>(ai)) +
             static_cast<uint32_t>(static_cast<uint16_t>(bi))) &
            0xffffu) >> 2;
        const int8_t sum8 = static_cast<int8_t>(
            static_cast<int8_t>(ai) + static_cast<int8_t>(bi));
        const uint8_t sumu8 = static_cast<uint8_t>(
            static_cast<uint8_t>(static_cast<uint16_t>(ai)) +
            static_cast<uint8_t>(static_cast<uint16_t>(bi)));
        if (rd16(2 * i) != static_cast<int16_t>(ai + bi) ||
            rd16(64 + 2 * i) != static_cast<int16_t>(ai - bi) ||
            rd16(128 + 2 * i) != static_cast<int16_t>(ai * bi) ||
            rd16(192 + 2 * i) != static_cast<int16_t>(ai >> 3) ||
            rdu16(256 + 2 * i) != lsr ||
            rd32(320 + 4 * i) != ai ||
            rd32(448 + 4 * i) !=
                static_cast<int32_t>(static_cast<uint16_t>(ai)) -
                    static_cast<int32_t>(static_cast<uint16_t>(bi)) ||
            static_cast<int8_t>(got[576 + i]) != sum8 ||
            got[608 + i] != sumu8)
            ++bad;
    }
    CHECK(bad == 0);
    if (bad == 0)
        std::printf("int16_ops RTL: %llu cycles, 32 lanes x 9 outputs exact\n",
                    static_cast<unsigned long long>(r.cycles));
}


// Core shader-layout and invocation-control slice on the RTL model:
// scalarBlockLayout / uniformBufferStandardLayout storage, workgroup zero
// initialization, and demote/terminate fragment execution.  Each case is
// compared byte-for-byte against the host RefBackend.
void run_shader_feature_rtl(aurora::AuroraBackend* backend,
                            const aurora::CompileOptions& base,
                            std::string* err) {
    auto read_spv = [&](const char* name, std::vector<uint8_t>* out) {
        const std::string path = std::string(AURORA_SPV_DIR) + "/" + name;
        return read_file(path.c_str(), out);
    };
    auto ref = aurora::make_ref_backend();

    auto run_compute = [&](aurora::AuroraBackend* be,
                           const aurora::CompileResult& cr,
                           uint32_t grid_x, uint32_t block_x,
                           const std::vector<std::vector<uint8_t>>& inits,
                           std::vector<std::vector<uint8_t>>* outs,
                           uint64_t* cycles) -> bool {
        aurora::Memory mem;
        std::string lerr;
        std::vector<uint64_t> addrs, sizes;
        for (const auto& init : inits) {
            const size_t sz = std::max<size_t>(init.size(), 16);
            const uint64_t a = mem.allocate(sz, 64, &lerr);
            if (!a) return false;
            std::vector<uint8_t> padded(sz, 0);
            std::memcpy(padded.data(), init.data(), init.size());
            if (!mem.write(a, padded.data(), padded.size(), &lerr)) return false;
            addrs.push_back(a);
            sizes.push_back(sz);
        }
        if (cr.bindings.size() != addrs.size()) return false;
        aurora::Kernel k;
        k.name = "shader_layout_feature";
        k.code = cr.code;
        k.entry_pc = cr.entry_pc[0];
        k.smem_bytes = cr.smem_bytes;
        k.num_gprs = cr.num_gprs;
        k.launch.grid[0] = grid_x;
        k.launch.grid[1] = 1;
        k.launch.grid[2] = 1;
        k.launch.block[0] = block_x;
        k.launch.block[1] = 1;
        k.launch.block[2] = 1;
        k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
        put(&k.constants, aurora::abi::HEADER_GRID, grid_x);
        put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
        put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
        put(&k.constants, aurora::abi::HEADER_BLOCK, block_x);
        put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
        put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
        put(&k.constants, aurora::abi::HEADER_SMEM, k.smem_bytes);
        for (size_t i = 0; i < cr.bindings.size(); ++i) {
            put(&k.constants, cr.bindings[i].const_bank_offset, addrs[i]);
            put(&k.constants, cr.bindings[i].const_bank_offset + 8, sizes[i]);
        }
        const aurora::DispatchResult r = be->dispatch(k, mem);
        if (!r.ok) {
            std::fprintf(stderr, "test_sim_backend: feature dispatch: %s\n",
                         r.fault.message.c_str());
            return false;
        }
        if (cycles) *cycles = r.cycles;
        outs->resize(addrs.size());
        for (size_t i = 0; i < addrs.size(); ++i) {
            (*outs)[i].assign(sizes[i], 0);
            if (!mem.read(addrs[i], (*outs)[i].data(), (*outs)[i].size(),
                          &lerr))
                return false;
        }
        return true;
    };

    auto run_fragment = [&](aurora::AuroraBackend* be,
                            const aurora::CompileResult& cr,
                            const std::vector<uint8_t>& fin,
                            const std::vector<uint8_t>& ssbo_init,
                            std::vector<uint8_t>* fout,
                            std::vector<uint8_t>* sout,
                            uint64_t* cycles) -> bool {
        aurora::Memory mem;
        std::string lerr;
        const uint32_t is = cr.graphics.input_stride;
        const uint32_t os = cr.graphics.output_stride;
        const uint32_t threads = cr.local_size[0] ? cr.local_size[0] : 2;
        const uint64_t in = mem.allocate(fin.size(), 64, &lerr);
        const uint64_t ob = mem.allocate(static_cast<size_t>(threads) * os, 64,
                                         &lerr);
        const size_t ssz = std::max<size_t>(ssbo_init.size(), 16);
        const uint64_t sb = mem.allocate(ssz, 64, &lerr);
        if (!in || !ob || !sb) return false;
        if (!mem.write(in, fin.data(), fin.size(), &lerr)) return false;
        std::vector<uint8_t> zero(static_cast<size_t>(threads) * os, 0);
        if (!mem.write(ob, zero.data(), zero.size(), &lerr)) return false;
        std::vector<uint8_t> sbz(ssz, 0);
        std::memcpy(sbz.data(), ssbo_init.data(), ssbo_init.size());
        if (!mem.write(sb, sbz.data(), sbz.size(), &lerr)) return false;
        aurora::Kernel k;
        k.name = "shader_feature_fragment";
        k.code = cr.code;
        k.entry_pc = cr.entry_pc[0];
        k.smem_bytes = cr.smem_bytes;
        k.num_gprs = cr.num_gprs;
        k.launch.grid[0] = 1;
        k.launch.grid[1] = 1;
        k.launch.grid[2] = 1;
        k.launch.block[0] = threads;
        k.launch.block[1] = 1;
        k.launch.block[2] = 1;
        k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
        put(&k.constants, aurora::abi::HEADER_GRID, 1u);
        put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
        put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
        put(&k.constants, aurora::abi::HEADER_BLOCK, threads);
        put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
        put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
        put(&k.constants, aurora::abi::HEADER_SMEM, k.smem_bytes);
        put(&k.constants, aurora::abi::GRAPHICS_IN_BASE, in);
        put(&k.constants, aurora::abi::GRAPHICS_IN_STRIDE, is);
        put(&k.constants, aurora::abi::GRAPHICS_OUT_BASE, ob);
        put(&k.constants, aurora::abi::GRAPHICS_OUT_STRIDE, os);
        put(&k.constants, aurora::abi::GRAPHICS_INVOCATION_COUNT, threads);
        if (cr.bindings.size() > 1) return false;
        if (cr.bindings.size() == 1) {
            put(&k.constants, cr.bindings[0].const_bank_offset, sb);
            put(&k.constants, cr.bindings[0].const_bank_offset + 8,
                static_cast<uint64_t>(ssz));
        }
        const aurora::DispatchResult r = be->dispatch(k, mem);
        if (!r.ok) {
            std::fprintf(stderr, "test_sim_backend: fragment dispatch: %s\n",
                         r.fault.message.c_str());
            return false;
        }
        if (cycles) *cycles = r.cycles;
        fout->assign(zero.size(), 0);
        sout->assign(ssz, 0);
        return mem.read(ob, fout->data(), fout->size(), &lerr) &&
               mem.read(sb, sout->data(), sout->size(), &lerr);
    };

    auto wf = [](std::vector<uint8_t>& v, size_t off, float val) {
        std::memcpy(v.data() + off, &val, 4);
    };
    auto rf = [](const std::vector<uint8_t>& v, size_t off) {
        float val = 0.0f;
        std::memcpy(&val, v.data() + off, 4);
        return val;
    };
    auto rw = [](const std::vector<uint8_t>& v, size_t off) {
        uint32_t val = 0;
        std::memcpy(&val, v.data() + off, 4);
        return val;
    };
    auto diff = [](const std::vector<uint8_t>& a,
                   const std::vector<uint8_t>& b) {
        return a.size() != b.size() ||
               std::memcmp(a.data(), b.data(), a.size()) != 0;
    };

    // ---- scalarBlockLayout ----
    {
        std::vector<uint8_t> spv;
        CHECK(read_spv("scalar_layout.spv", &spv));
        aurora::CompileOptions opts = base;
        opts.scalar_block_layout = true;
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: scalar_layout: %s\n",
                         cr.error.c_str());
        } else {
            CHECK(cr.bindings.size() == 2);
            std::vector<uint8_t> in(512, 0), binit(512, 0);
            wf(in, 0, 1.0f);
            wf(in, 4, 2.0f);
            wf(in, 8, 3.0f);
            wf(in, 12, 4.0f);
            wf(in, 16, 5.0f);
            wf(in, 20, 6.0f);
            wf(in, 24, 7.0f);
            wf(in, 28, 8.0f);
            wf(in, 32 + 12 + 8, 9.0f);
            wf(in, 32 + 24 + 0, 10.0f);
            wf(binit, 0, 3.0f);
            std::vector<std::vector<uint8_t>> outs, refs;
            uint64_t cycles = 0, ref_cycles = 0;
            bool ok = run_compute(backend, cr, 1, 1, {in, binit}, &outs,
                                  &cycles);
            CHECK(ok);
            bool rok = run_compute(ref.get(), cr, 1, 1, {in, binit}, &refs,
                                   &ref_cycles);
            CHECK(rok);
            if (ok && rok) {
                CHECK(!diff(outs[1], refs[1]));
                uint32_t bad = 0;
                const float want_v4[4] = {5.0f, 9.0f, 12.0f, 2.0f};
                const float want_v3[3] = {5.0f, 6.0f, 10.0f};
                for (int i = 0; i < 4; ++i)
                    if (rf(outs[1], 4 + 4 * i) != want_v4[i]) ++bad;
                for (int i = 0; i < 3; ++i)
                    if (rf(outs[1], 20 + 4 * i) != want_v3[i]) ++bad;
                if (rf(outs[1], 32 + 4) != 5.0f) ++bad;
                if (rf(outs[1], 44) != 7.0f || rf(outs[1], 48) != 8.0f) ++bad;
                CHECK(bad == 0);
                if (bad == 0)
                    std::printf("scalar_layout RTL: %llu cycles, misaligned "
                                "vec4/arrays/matrices byte-identical to Ref\n",
                                static_cast<unsigned long long>(cycles));
            }
        }
    }

    // ---- uniformBufferStandardLayout (std430 uniform block) ----
    {
        std::vector<uint8_t> spv;
        CHECK(read_spv("ubsl_std430.spv", &spv));
        aurora::CompileOptions opts = base;
        opts.uniform_buffer_standard_layout = true;
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: ubsl_std430: %s\n",
                         cr.error.c_str());
        } else {
            CHECK(cr.bindings.size() == 2);
            std::vector<uint8_t> in(512, 0), binit(512, 0);
            wf(in, 4, 2.0f);
            wf(in, 16 + 8 + 4, 7.0f);
            wf(in, 32 + 8 + 0, 10.0f);
            wf(in, 48 + 8, 14.0f);
            std::vector<std::vector<uint8_t>> outs, refs;
            uint64_t cycles = 0, ref_cycles = 0;
            bool ok = run_compute(backend, cr, 1, 1, {in, binit}, &outs,
                                  &cycles);
            CHECK(ok);
            bool rok = run_compute(ref.get(), cr, 1, 1, {in, binit}, &refs,
                                   &ref_cycles);
            CHECK(rok);
            if (ok && rok) {
                CHECK(!diff(outs[1], refs[1]));
                uint32_t bad = 0;
                const float want[4] = {2.0f, 7.0f, 10.0f, 14.0f};
                for (int i = 0; i < 4; ++i)
                    if (rf(outs[1], 4 * i) != want[i]) ++bad;
                CHECK(bad == 0);
                if (bad == 0)
                    std::printf("ubsl_std430 RTL: %llu cycles, std430 UBO "
                                "offsets byte-identical to Ref\n",
                                static_cast<unsigned long long>(cycles));
            }
        }
    }

    // ---- shaderZeroInitializeWorkgroupMemory ----
    {
        std::vector<uint8_t> spv;
        CHECK(read_spv("zero_workgroup.spv", &spv));
        aurora::CompileOptions opts = base;
        opts.shader_zero_initialize_workgroup_memory = true;
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: zero_workgroup: %s\n",
                         cr.error.c_str());
        } else {
            std::vector<uint8_t> in(36 * 4, 0xFF);
            std::vector<std::vector<uint8_t>> outs, refs;
            uint64_t cycles = 0, ref_cycles = 0;
            bool ok = run_compute(backend, cr, 2, 8, {in}, &outs, &cycles);
            CHECK(ok);
            bool rok = run_compute(ref.get(), cr, 2, 8, {in}, &refs,
                                   &ref_cycles);
            CHECK(rok);
            if (ok && rok) {
                CHECK(!diff(outs[0], refs[0]));
                if (diff(outs[0], refs[0])) {
                    for (uint32_t i = 0; i < 36; ++i)
                        std::fprintf(stderr,
                                     "zero_workgroup word %u: RTL %u Ref %u\n",
                                     i, rw(outs[0], i * 4),
                                     rw(refs[0], i * 4));
                }
                uint32_t bad = 0;
                for (uint32_t wg = 0; wg < 2; ++wg) {
                    const uint32_t base = wg * 18;
                    if (rw(outs[0], (base + 0) * 4) != 0u ||
                        rw(outs[0], (base + 1) * 4) != 0u)
                        ++bad;
                    for (uint32_t l = 0; l < 8; ++l) {
                        if (rw(outs[0], (base + 2 + l) * 4) != 42u) ++bad;
                        if (rw(outs[0], (base + 10 + l) * 4) != 7u) ++bad;
                    }
                }
                CHECK(bad == 0);
                if (bad == 0)
                    std::printf("zero_workgroup RTL: %llu cycles, 2 "
                                "workgroups byte-identical to Ref\n",
                                static_cast<unsigned long long>(cycles));
            }
        }
    }

    // ---- demote-to-helper-invocation and terminate-invocation ----
    {
        std::vector<uint8_t> spv;
        CHECK(read_spv("demote_helper.spv", &spv));
        aurora::CompileOptions opts = base;
        opts.shader_demote_to_helper_invocation = true;
        opts.graphics_block = 2;
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: demote_helper: %s\n",
                         cr.error.c_str());
        } else {
            CHECK(cr.bindings.size() == 1);
            const uint32_t is = cr.graphics.input_stride;
            CHECK(is == 32);
            std::vector<uint8_t> fin(2 * is, 0), fout, sout, fref, sref;
            put(&fin, 0, static_cast<uint32_t>(0));
            put(&fin, is, static_cast<uint32_t>(1));
            std::vector<uint8_t> ssbo(16, 0);
            uint64_t cycles = 0, ref_cycles = 0;
            bool ok = run_fragment(backend, cr, fin, ssbo, &fout, &sout,
                                   &cycles);
            CHECK(ok);
            bool rok = run_fragment(ref.get(), cr, fin, ssbo, &fref, &sref,
                                    &ref_cycles);
            CHECK(rok);
            if (ok && rok) {
                CHECK(!diff(fout, fref));
                CHECK(!diff(sout, sref));
                const uint32_t stride = cr.graphics.output_stride;
                const uint32_t doff = cr.graphics.discard_offset;
                uint32_t disc0 = 0, disc1 = 0;
                std::memcpy(&disc0, fout.data() + doff, 4);
                std::memcpy(&disc1, fout.data() + stride + doff, 4);
                CHECK(disc0 != 0 && disc1 == 0);
                CHECK(rw(sout, 0) == 11u && rw(sout, 4) == 1u);
                CHECK(rf(fout, 0) == 1.0f &&
                      rf(fout, stride) == 2.0f);
                if (disc0 != 0 && disc1 == 0 && rw(sout, 0) == 11u &&
                    rw(sout, 4) == 1u)
                    std::printf("demote_helper RTL: %llu cycles, helper state "
                                "and side-effect suppression byte-identical "
                                "to Ref\n",
                                static_cast<unsigned long long>(cycles));
            }
        }
    }
    // ---- fragment output interface: scalar/vec/Component-packed/dual ----
    {
        struct FragCase {
            const char* name;
            uint32_t out_stride;
            float want[8];
        } cases[] = {
            {"frag_out_scalar.frag.spv", 16u,
             {0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}},
            {"frag_out_vec2.frag.spv", 16u,
             {0.25f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}},
            {"frag_out_vec3.frag.spv", 16u,
             {0.25f, 0.5f, 0.75f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}},
            {"frag_out_pack.frag.spv", 32u,
             {0.25f, 0.5f, 0.75f, 1.0f, 0.125f, 0.375f, 0.0f, 0.0f}},
            {"frag_out_partial.frag.spv", 16u,
             {0.25f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}},
            {"frag_out_dual_pack.frag.spv", 32u,
             {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f}},
        };
        for (const FragCase& fc : cases) {
            std::vector<uint8_t> spv;
            CHECK(read_spv(fc.name, &spv));
            aurora::CompileOptions opts = base;
            opts.graphics_block = 1;
            aurora::CompileResult cr =
                aurora::compile_spirv(spv.data(), spv.size(), opts);
            CHECK(cr.ok);
            if (!cr.ok) {
                std::fprintf(stderr, "test_sim_backend: %s: %s\n", fc.name,
                             cr.error.c_str());
                continue;
            }
            CHECK(cr.graphics.output_stride == fc.out_stride);
            CHECK(cr.bindings.empty());
            const uint32_t is = cr.graphics.input_stride;
            std::vector<uint8_t> fin(is, 0), fout, sout, fref, sref;
            uint64_t cycles = 0, ref_cycles = 0;
            bool ok = run_fragment(backend, cr, fin, {}, &fout, &sout,
                                   &cycles);
            CHECK(ok);
            bool rok = run_fragment(ref.get(), cr, fin, {}, &fref, &sref,
                                    &ref_cycles);
            CHECK(rok);
            if (ok && rok) {
                CHECK(!diff(fout, fref));
                uint32_t bad = 0;
                const uint32_t comps = fc.out_stride >= 32u ? 8u : 4u;
                for (uint32_t i = 0; i < comps; ++i) {
                    const float got = rf(fout, 4u * i);
                    const float want = fc.want[i];
                    if (std::fabs(got - want) > 1e-6f) ++bad;
                }
                CHECK(bad == 0);
                if (bad == 0)
                    std::printf("fragment output %s RTL: %llu cycles, "
                                "staging byte-identical to Ref\n",
                                fc.name,
                                static_cast<unsigned long long>(cycles));
            }
        }
    }
    {
        std::vector<uint8_t> spv;
        CHECK(read_spv("terminate_invocation.spv", &spv));
        aurora::CompileOptions opts = base;
        opts.shader_terminate_invocation = true;
        opts.graphics_block = 2;
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: terminate: %s\n",
                         cr.error.c_str());
        } else {
            CHECK(cr.bindings.size() == 1);
            const uint32_t is = cr.graphics.input_stride;
            CHECK(is == 32);
            std::vector<uint8_t> fin(2 * is, 0), fout, sout, fref, sref;
            put(&fin, 0, static_cast<uint32_t>(0));
            put(&fin, is, static_cast<uint32_t>(1));
            std::vector<uint8_t> ssbo(16, 0);
            uint64_t cycles = 0, ref_cycles = 0;
            bool ok = run_fragment(backend, cr, fin, ssbo, &fout, &sout,
                                   &cycles);
            CHECK(ok);
            bool rok = run_fragment(ref.get(), cr, fin, ssbo, &fref, &sref,
                                    &ref_cycles);
            CHECK(rok);
            if (ok && rok) {
                CHECK(!diff(fout, fref));
                CHECK(!diff(sout, sref));
                const uint32_t stride = cr.graphics.output_stride;
                const uint32_t doff = cr.graphics.discard_offset;
                uint32_t disc0 = 0, disc1 = 0;
                std::memcpy(&disc0, fout.data() + doff, 4);
                std::memcpy(&disc1, fout.data() + stride + doff, 4);
                CHECK(disc0 != 0 && disc1 == 0);
                CHECK(rw(sout, 0) == 7u && rw(sout, 4) == 11u);
                CHECK(rf(fout, stride) == 3.0f);
                if (disc0 != 0 && disc1 == 0 && rw(sout, 0) == 7u &&
                    rw(sout, 4) == 11u)
                    std::printf("terminate_invocation RTL: %llu cycles, "
                                "immediate terminate semantics "
                                "byte-identical to Ref\n",
                                static_cast<unsigned long long>(cycles));
            }
        }
    }
    (void)err;
}

}  // namespace

bool run_glsl_kernel_one(aurora::AuroraBackend* be,
                         const aurora::CompileResult& cr,
                         const std::vector<uint8_t>& in,
                         std::vector<uint8_t>* out, uint64_t* cycles,
                         const char* name, std::string* err) {
    if (cr.bindings.empty()) return false;
    aurora::Memory mem;
    const uint64_t buf = mem.allocate(in.size(), 16, err);
    if (!buf) return false;
    if (!mem.write(buf, in.data(), in.size(), err)) return false;
    aurora::Kernel k;
    k.name = name;
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = cr.local_size[0];
    k.launch.block[1] = 1;
    k.launch.block[2] = 1;
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    put(&k.constants, aurora::abi::HEADER_GRID, 1u);
    put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
    put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
    put(&k.constants, aurora::abi::HEADER_BLOCK, k.launch.block[0]);
    put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
    put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
    put(&k.constants, aurora::abi::HEADER_SMEM, k.smem_bytes);
    const uint64_t range = in.size();
    for (const aurora::BindingSlot& slot : cr.bindings) {
        put(&k.constants, slot.const_bank_offset, buf);
        put(&k.constants, slot.const_bank_offset + 8, range);
    }
    const aurora::DispatchResult r = be->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "test_sim_backend: glsl %s: %s\n", name,
                     r.fault.message.c_str());
        return false;
    }
    if (cycles) *cycles = r.cycles;
    out->assign(in.size(), 0);
    return mem.read(buf, out->data(), out->size(), err);
}

void run_glsl_ops_rtl(aurora::AuroraBackend* backend,
                      const aurora::CompileOptions& opts, std::string* err) {
    struct ShaderCase {
        const char* name;
        size_t bytes;
        size_t uint_start, uint_end;     // exact integer-output byte range
        size_t float_start, float_end;   // tolerance-compared float range
    };
    const ShaderCase cases[] = {
        {"glsl_rtl_ops.spv", 12288, 1024, 2048, 2048, 2048 + 512 * 16},
        {"glsl_vec_index.spv", 4096, 0, 0, 1536, 3072},
        {"uniform_switch.spv", 16, 0, 4, 0, 0},
        {"nonuniform_switch.spv", 128, 0, 128, 0, 0},
    };
    auto ref = aurora::make_ref_backend();
    for (const ShaderCase& c : cases) {
        std::vector<uint8_t> spv;
        const std::string path = std::string(AURORA_SPV_DIR) + "/" + c.name;
        CHECK(read_file(path.c_str(), &spv));
        if (spv.empty()) continue;
        aurora::CompileResult cr =
            aurora::compile_spirv(spv.data(), spv.size(), opts);
        CHECK(cr.ok);
        if (!cr.ok) {
            std::fprintf(stderr, "test_sim_backend: glsl %s compile: %s\n",
                         c.name, cr.error.c_str());
            continue;
        }
        std::vector<uint8_t> in(c.bytes, 0);
        if (std::string(c.name) == "uniform_switch.spv") {
            const int32_t sel = 2;
            std::memcpy(in.data(), &sel, 4);
        } else if (std::string(c.name) == "glsl_rtl_ops.spv") {
            const float fvals[5] = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
            const uint32_t spats[6] = {0x7FC00000u, 0x7F800000u,
                                       0xFF800000u, 0x3F800000u,
                                       0x00000000u, 0x7FC00001u};
            const uint16_t hvals[6] = {0x0000u, 0x3800u, 0xB800u,
                                       0x3C00u, 0xBC00u, 0x4000u};
            for (uint32_t i = 0; i < 32; ++i) {
                for (int j = 0; j < 4; ++j) {
                    const float v = fvals[(i + j) % 5];
                    std::memcpy(in.data() + i * 16 + j * 4, &v, 4);
                }
                uint32_t u[4] = {
                    spats[i % 6], 0x7FFF8000u ^ (i * 0x01010101u),
                    0x80007FFFu ^ (i * 0x00010001u),
                    (static_cast<uint32_t>(hvals[(i + 2) % 6]) << 16) |
                        hvals[i % 6]};
                std::memcpy(in.data() + 512 + i * 16, u, 16);
            }
        } else if (std::string(c.name) == "nonuniform_switch.spv") {
            // The selector is gl_LocalInvocationIndex & 3; no input bytes.
        } else if (std::string(c.name) == "glsl_vector_ops.spv") {
            for (uint32_t i = 0; i < 32; ++i) {
                const float av[4] = {0.5f + static_cast<float>(i % 4) * 0.5f,
                                     0.25f + static_cast<float>(i % 3) * 0.25f,
                                     0.75f, 1.0f};
                const float bv[4] = {1.0f, 0.5f,
                                     0.25f + static_cast<float>(i % 3) * 0.25f,
                                     1.0f};
                std::memcpy(in.data() + i * 16, av, 16);
                std::memcpy(in.data() + 512 + i * 16, bv, 16);
            }
        } else {
            for (uint32_t i = 0; i < 32; ++i) {
                const float av[4] = {0.5f + static_cast<float>(i % 4) * 0.5f,
                                     0.25f + static_cast<float>(i % 3) * 0.25f,
                                     0.75f, 1.0f};
                const float bv[4] = {1.0f, 0.5f,
                                     0.25f + static_cast<float>(i % 3) * 0.25f,
                                     1.0f};
                std::memcpy(in.data() + i * 16, av, 16);
                std::memcpy(in.data() + 512 + i * 16, bv, 16);
                const int32_t idx = static_cast<int32_t>((i % 7) - 3);
                std::memcpy(in.data() + 1024 + i * 16, &idx, 4);
            }
        }
        std::vector<uint8_t> rtl, cpu;
        uint64_t rtl_cycles = 0, cpu_cycles = 0;
        CHECK(run_glsl_kernel_one(backend, cr, in, &rtl, &rtl_cycles,
                                  c.name, err));
        CHECK(run_glsl_kernel_one(ref.get(), cr, in, &cpu, &cpu_cycles,
                                  c.name, err));
        if (rtl.size() != cpu.size()) continue;
        uint32_t bad = 0;
        for (size_t off = 0; off + 4 <= rtl.size(); off += 4) {
            float f_rtl = 0.0f, f_cpu = 0.0f;
            std::memcpy(&f_rtl, rtl.data() + off, 4);
            std::memcpy(&f_cpu, cpu.data() + off, 4);
            bool equal = true;
            uint32_t rbits = 0, cbits = 0;
            std::memcpy(&rbits, rtl.data() + off, 4);
            std::memcpy(&cbits, cpu.data() + off, 4);
            if (off >= c.uint_start && off < c.uint_end) {
                equal = rbits == cbits;
            } else if (off >= c.float_start && off < c.float_end) {
                if (std::isnan(f_rtl) && std::isnan(f_cpu))
                    equal = true;
                else if (std::isnan(f_rtl) || std::isnan(f_cpu))
                    equal = false;
                else
                    equal = std::fabs(f_rtl - f_cpu) <=
                            5e-3f * std::max(1.0f, std::fabs(f_cpu));
            }
            if (!equal) {
                if (bad < 6)
                    std::fprintf(stderr,
                                 "test_sim_backend: glsl %s off %zu RTL %g "
                                 "(0x%08x) Ref %g (0x%08x)\n",
                                 c.name, off, f_rtl, rbits, f_cpu, cbits);
                ++bad;
            }
        }
        CHECK(bad == 0);
        if (bad == 0)
            std::printf("glsl RTL %s: %llu cycles, %zu bytes match "
                        "RefBackend\n",
                        c.name,
                        static_cast<unsigned long long>(rtl_cycles), rtl.size());
    }
}

int main(int argc, char** argv) {
    std::string err;
    // The backend resolves AURORA_SIM or the documented default paths.
    std::unique_ptr<aurora::AuroraBackend> backend =
        aurora::make_sim_backend(&err);
    if (!backend) {
        std::printf("test_sim_backend: SKIP: %s\n", err.c_str());
        return 77;
    }

#ifdef AURORA_SPV_DIR
    const std::string spv_path = std::string(AURORA_SPV_DIR) + "/vecadd.spv";
#else
    const std::string spv_path = "vecadd.spv";
#endif
    std::vector<uint8_t> spv;
    if (!read_file(spv_path.c_str(), &spv)) {
        std::fprintf(stderr, "test_sim_backend: cannot read '%s'\n",
                     spv_path.c_str());
        return 1;
    }

    aurora::CompileOptions opts;
    opts.narrow_addresses = backend->requires_narrow_addresses();
    if (argc > 1 && std::string(argv[1]) == "--glsl-rtl") {
        run_glsl_ops_rtl(backend.get(), opts, &err);
        if (failures) {
            std::fprintf(stderr, "test_sim_backend: FAIL (%d/%d checks)\n",
                         failures, checks);
            return 1;
        }
        std::printf("test_sim_backend(glsl): PASS (%d checks)\n", checks);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--shader-features") {
        run_shader_feature_rtl(backend.get(), opts, &err);
        if (failures) {
            std::fprintf(stderr, "test_sim_backend: FAIL (%d/%d checks)\n",
                         failures, checks);
            return 1;
        }
        std::printf("test_sim_backend(shader-features): PASS (%d checks)\n",
                    checks);
        return 0;
    }
    aurora::CompileResult cr =
        aurora::compile_spirv(spv.data(), spv.size(), opts);
    if (!cr.ok) {
        std::fprintf(stderr, "test_sim_backend: compile failed: %s\n",
                     cr.error.c_str());
        return 1;
    }
    CHECK(cr.bindings.size() == 3);
    CHECK(backend->name() != nullptr);

    constexpr uint32_t kN = 1024;
    constexpr size_t kBytes = kN * sizeof(float);
    aurora::Memory memory;
    uint64_t a = 0, b = 0, c = 0;
    CHECK((a = memory.allocate(kBytes, 16, &err)) != 0);
    CHECK((b = memory.allocate(kBytes, 16, &err)) != 0);
    CHECK((c = memory.allocate(kBytes, 16, &err)) != 0);
    if (failures) {
        std::fprintf(stderr, "test_sim_backend: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> input(kN);
    for (uint32_t i = 0; i < kN; ++i) input[i] = static_cast<float>(i);
    CHECK(memory.write(a, input.data(), kBytes, &err));
    for (uint32_t i = 0; i < kN; ++i) input[i] = 1000.0f + static_cast<float>(i);
    CHECK(memory.write(b, input.data(), kBytes, &err));

    aurora::Kernel kernel;
    kernel.name = "vecadd";
    kernel.code = cr.code;
    kernel.entry_pc = cr.entry_pc[0];
    kernel.smem_bytes = cr.smem_bytes;
    kernel.num_gprs = cr.num_gprs;
    kernel.launch.grid[0] = kN / cr.local_size[0];
    kernel.launch.grid[1] = 1;
    kernel.launch.grid[2] = 1;
    kernel.launch.block[0] = cr.local_size[0];
    kernel.launch.block[1] = 1;
    kernel.launch.block[2] = 1;
    kernel.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    put(&kernel.constants, aurora::abi::HEADER_GRID, kernel.launch.grid[0]);
    put(&kernel.constants, aurora::abi::HEADER_GRID + 4, kernel.launch.grid[1]);
    put(&kernel.constants, aurora::abi::HEADER_GRID + 8, kernel.launch.grid[2]);
    put(&kernel.constants, aurora::abi::HEADER_BLOCK, kernel.launch.block[0]);
    put(&kernel.constants, aurora::abi::HEADER_BLOCK + 4, kernel.launch.block[1]);
    put(&kernel.constants, aurora::abi::HEADER_BLOCK + 8, kernel.launch.block[2]);
    put(&kernel.constants, aurora::abi::HEADER_SMEM, kernel.smem_bytes);
    struct {
        uint32_t n;
        float scale;
    } push = {kN, 2.0f};
    std::memcpy(kernel.constants.data() + aurora::abi::PUSH_CONSTANT, &push,
                sizeof push);
    const uint64_t addrs[3] = {a, b, c};
    for (size_t i = 0; i < cr.bindings.size(); ++i) {
        const aurora::BindingSlot& slot = cr.bindings[i];
        std::memcpy(kernel.constants.data() + slot.const_bank_offset,
                    &addrs[i], 8);
        const uint64_t range = kBytes;
        std::memcpy(kernel.constants.data() + slot.const_bank_offset + 8,
                    &range, 8);
    }

    aurora::DispatchResult r = backend->dispatch(kernel, memory);
    if (!r.ok) {
        std::fprintf(stderr, "test_sim_backend: dispatch failed: %s\n",
                     r.fault.message.c_str());
        return 1;
    }
    CHECK(r.workgroups == 16);
    CHECK(r.cycles > 0);

    std::vector<float> out(kN, 0.0f);
    CHECK(memory.read(c, out.data(), kBytes, &err));
    int wrong = 0;
    for (uint32_t i = 0; i < kN; ++i) {
        const float expect = 2.0f * static_cast<float>(i) +
                             1000.0f + static_cast<float>(i);
        if (out[i] != expect) ++wrong;
    }
    CHECK(wrong == 0);
    if (wrong) std::fprintf(stderr, "  %d/%u elements wrong\n", wrong, kN);

    // A second dispatch must pick up host-visible updates and the new push
    // constants (the simulator image is rebuilt from device memory each time).
    for (uint32_t i = 0; i < kN; ++i) input[i] = 1.0f;
    CHECK(memory.write(a, input.data(), kBytes, &err));
    for (uint32_t i = 0; i < kN; ++i) input[i] = 2.0f;
    CHECK(memory.write(b, input.data(), kBytes, &err));
    push.scale = 3.0f;
    std::memcpy(kernel.constants.data() + aurora::abi::PUSH_CONSTANT, &push,
                sizeof push);
    r = backend->dispatch(kernel, memory);
    CHECK(r.ok);
    CHECK(memory.read(c, out.data(), kBytes, &err));
    wrong = 0;
    for (uint32_t i = 0; i < kN; ++i)
        if (out[i] != 5.0f) ++wrong;
    CHECK(wrong == 0);

    // Launches the RTL cannot execute must fail before any simulator process.
    aurora::Kernel too_wide = kernel;
    too_wide.launch.block[0] = 256;
    aurora::DispatchResult bad = backend->dispatch(too_wide, memory);
    CHECK(!bad.ok);
    CHECK(bad.fault.code == aurora::FaultCode::IllegalInstruction);
    CHECK(bad.fault.message.find("128") != std::string::npos);

    // Multi-dimensional launches and invalid shapes: 2-D is accepted, zero or
    // over-limit axes are rejected before any simulator process runs.
    aurora::Kernel zero_axis = kernel;
    zero_axis.launch.grid[1] = 0;
    bad = backend->dispatch(zero_axis, memory);
    CHECK(!bad.ok);
    CHECK(bad.fault.message.find("grid axis") != std::string::npos);
    aurora::Kernel block_over = kernel;
    block_over.launch.block[1] = 2;
    block_over.launch.block[0] = 128;
    bad = backend->dispatch(block_over, memory);
    CHECK(!bad.ok);
    CHECK(bad.fault.message.find("128") != std::string::npos);
    aurora::Kernel grid_over = kernel;
    grid_over.launch.grid[0] = 70000;
    bad = backend->dispatch(grid_over, memory);
    CHECK(!bad.ok);
    CHECK(bad.fault.message.find("grid axis") != std::string::npos);

    // The default (64-bit addressing) compilation contains IMAD.WIDE.  The
    // RTL now implements the v1 64-bit ALU words, so this kernel must execute
    // and produce the same result as the narrow-address build above.
    aurora::CompileOptions wide_opts;
    aurora::CompileResult wide = aurora::compile_spirv(spv.data(), spv.size(),
                                                       wide_opts);
    CHECK(wide.ok);
    bool saw_wide_mul = false;
    for (uint64_t w : wide.code) {
        const aurora::aisa::Instr in = aurora::aisa::Instr::decode(w);
        if (in.cls == aurora::aisa::CLS_ALU &&
            in.op_base() == aurora::aisa::alu::IMAD_WIDE)
            saw_wide_mul = true;
    }
    CHECK(saw_wide_mul);
    aurora::Kernel wide_kernel = kernel;
    wide_kernel.code = wide.code;
    wide_kernel.entry_pc = wide.entry_pc[0];
    std::vector<float> zero_out(kN, 0.0f);
    CHECK(memory.write(c, zero_out.data(), kBytes, &err));
    aurora::DispatchResult wr = backend->dispatch(wide_kernel, memory);
    CHECK(wr.ok);
    if (wr.ok) {
        CHECK(wr.workgroups == 16 && wr.cycles > 0);
        CHECK(memory.read(c, out.data(), kBytes, &err));
        wrong = 0;
        for (uint32_t i = 0; i < kN; ++i)
            if (out[i] != 5.0f) ++wrong;
        CHECK(wrong == 0);
    }

    // Descriptor arrays on the RTL: dynamic indexing lowers to bounded
    // LDC + SETP + predicated MOV selection, which stays inside the RTL
    // subset (no IMAD.WIDE).  The ICD/ABI puts the array in consecutive
    // 16-byte constant-bank slots.
    {
        std::vector<uint8_t> dspv;
        const std::string dpath =
            std::string(AURORA_SPV_DIR) + "/descriptor_indexing.spv";
        CHECK(read_file(dpath.c_str(), &dspv));
        if (!dspv.empty()) {
            aurora::CompileResult dcr =
                aurora::compile_spirv(dspv.data(), dspv.size(), opts);
            CHECK(dcr.ok);
            if (dcr.ok) {
                CHECK(dcr.bindings.size() == 2);
                CHECK(dcr.bindings[0].count == 4);
                CHECK(dcr.bindings[1].const_bank_offset ==
                      dcr.bindings[0].const_bank_offset + 4 * 16);
                uint64_t dbufs[4] = {};
                for (uint32_t i = 0; i < 4; ++i) {
                    CHECK((dbufs[i] = memory.allocate(64, 16, &err)) != 0);
                    const float value = 10.0f * static_cast<float>(i + 1);
                    CHECK(memory.write(dbufs[i], &value, 4, &err));
                }
                const uint64_t dout = memory.allocate(64, 16, &err);
                CHECK(dout != 0);
                aurora::Kernel dk;
                dk.name = "descriptor_indexing";
                dk.code = dcr.code;
                dk.entry_pc = dcr.entry_pc[0];
                dk.smem_bytes = dcr.smem_bytes;
                dk.num_gprs = dcr.num_gprs;
                dk.launch.grid[0] = 1;
                dk.launch.grid[1] = 1;
                dk.launch.grid[2] = 1;
                dk.launch.block[0] = dcr.local_size[0];
                dk.launch.block[1] = 1;
                dk.launch.block[2] = 1;
                dk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                put(&dk.constants, aurora::abi::HEADER_GRID, 1u);
                put(&dk.constants, aurora::abi::HEADER_GRID + 4, 1u);
                put(&dk.constants, aurora::abi::HEADER_GRID + 8, 1u);
                put(&dk.constants, aurora::abi::HEADER_BLOCK,
                    dk.launch.block[0]);
                put(&dk.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                put(&dk.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t off =
                        dcr.bindings[0].const_bank_offset + 16 * i;
                    put(&dk.constants, off, dbufs[i]);
                    const uint64_t range = 64;
                    put(&dk.constants, off + 8, range);
                }
                put(&dk.constants, dcr.bindings[1].const_bank_offset, dout);
                const uint64_t orng = 64;
                put(&dk.constants, dcr.bindings[1].const_bank_offset + 8,
                    orng);
                float result = 0.0f;
                auto run = [&](uint32_t idx) {
                    put(&dk.constants, aurora::abi::PUSH_CONSTANT, idx);
                    aurora::DispatchResult rr = backend->dispatch(dk, memory);
                    if (!rr.ok) return false;
                    CHECK(rr.cycles > 0);
                    CHECK(memory.read(dout, &result, 4, &err));
                    return true;
                };
                CHECK(run(3));
                CHECK(result == 43.0f);
                CHECK(run(1));
                CHECK(result == 21.0f);
            }
        }
    }

    // G5.xb: bounded PhysicalStorageBuffer BDA executes on the RTL
    // narrow-address path and matches the RefBackend bit-for-bit.  The direct
    // backend test uses the simulator's deterministic image address space for
    // device addresses (the ICD enables the same mode when bufferDeviceAddress
    // is enabled).  Invalid/low and misaligned addresses fault through the
    // compiler-emitted range/alignment guard.
    {
        std::vector<uint8_t> bspv;
        const std::string bpath = std::string(AURORA_SPV_DIR) + "/bda.spv";
        CHECK(read_file(bpath.c_str(), &bspv));
        if (!bspv.empty()) {
            aurora::CompileResult bcr =
                aurora::compile_spirv(bspv.data(), bspv.size(), opts);
            CHECK(bcr.ok);
            if (bcr.ok) {
                CHECK(bcr.uses_bda);
                CHECK(bcr.listing.find("CTRL.7") != std::string::npos);
                CHECK(bcr.bindings.size() == 2);
                aurora::Memory bmem;
                bmem.use_image_address_space(
                    aurora::abi::SIM_IMAGE_BUFFER_BASE,
                    aurora::abi::SIM_IMAGE_BYTES);
                std::string berr;
                auto setup = [&](bool reset_only, uint64_t* root_out,
                                 uint64_t* node_out, uint64_t* out_out) {
                    uint64_t root = (root_out && *root_out)
                                        ? *root_out
                                        : bmem.allocate(4096, 16, &berr);
                    uint64_t node = (node_out && *node_out)
                                        ? *node_out
                                        : bmem.allocate(4096, 16, &berr);
                    uint64_t out = (out_out && *out_out)
                                       ? *out_out
                                       : bmem.allocate(4096, 16, &berr);
                    CHECK(root && node && out);
                    if (!root || !node || !out) return false;
                    std::vector<uint8_t> hroot(16, 0), hnode(16, 0),
                        hout(16, 0);
                    put(&hroot, 0, node);
                    const float value = 3.5f;
                    std::memcpy(hnode.data(), &value, 4);
                    put(&hnode, 4, 7u);
                    CHECK(bmem.write(root, hroot.data(), hroot.size(),
                                     &berr));
                    CHECK(bmem.write(node, hnode.data(), hnode.size(),
                                     &berr));
                    CHECK(bmem.write(out, hout.data(), hout.size(),
                                     &berr));
                    (void)reset_only;
                    if (root_out) *root_out = root;
                    if (node_out) *node_out = node;
                    if (out_out) *out_out = out;
                    return true;
                };
                uint64_t root = 0, node = 0, out = 0;
                if (setup(false, &root, &node, &out)) {
                    aurora::Kernel bk;
                    bk.name = "bda";
                    bk.code = bcr.code;
                    bk.entry_pc = bcr.entry_pc[0];
                    bk.smem_bytes = bcr.smem_bytes;
                    bk.num_gprs = bcr.num_gprs;
                    bk.launch.grid[0] = 1;
                    bk.launch.grid[1] = 1;
                    bk.launch.grid[2] = 1;
                    bk.launch.block[0] = 1;
                    bk.launch.block[1] = 1;
                    bk.launch.block[2] = 1;
                    bk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                    put(&bk.constants, aurora::abi::HEADER_GRID, 1u);
                    put(&bk.constants, aurora::abi::HEADER_GRID + 4, 1u);
                    put(&bk.constants, aurora::abi::HEADER_GRID + 8, 1u);
                    put(&bk.constants, aurora::abi::HEADER_BLOCK, 1u);
                    put(&bk.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                    put(&bk.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                    put(&bk.constants, bcr.bindings[0].const_bank_offset,
                        root);
                    put(&bk.constants, bcr.bindings[0].const_bank_offset + 8,
                        4096ull);
                    put(&bk.constants, bcr.bindings[1].const_bank_offset,
                        out);
                    put(&bk.constants, bcr.bindings[1].const_bank_offset + 8,
                        4096ull);
                    const uint64_t lo = root;
                    const uint64_t hi = out + 4096;
                    put(&bk.constants, aurora::abi::BDA_VALID_BASE, lo);
                    put(&bk.constants, aurora::abi::BDA_VALID_LIMIT, hi);
                    aurora::DispatchResult rr = backend->dispatch(bk, bmem);
                    CHECK(rr.ok);
                    if (rr.ok) {
                        std::vector<uint8_t> hout(4), hnode(16);
                        CHECK(bmem.read(out, hout.data(), hout.size(), &berr));
                        CHECK(bmem.read(node, hnode.data(), hnode.size(),
                                        &berr));
                        float f = 0;
                        std::memcpy(&f, hout.data(), 4);
                        CHECK(f == 10.5f);
                        std::memcpy(&f, hnode.data(), 4);
                        CHECK(f == 10.5f);
                        uint32_t idx = 0;
                        std::memcpy(&idx, hnode.data() + 4, 4);
                        CHECK(idx == 8u);
                        std::printf("bda RTL: %llu cycles, pointer read/write "
                                    "exact\n",
                                    static_cast<unsigned long long>(
                                        rr.cycles));
                    }
                    // RefBackend on the same synthetic-address memory image:
                    // byte-identical output.
                    CHECK(setup(true, &root, &node, &out));
                    auto ref = aurora::make_ref_backend();
                    aurora::DispatchResult fr = ref->dispatch(bk, bmem);
                    CHECK(fr.ok);
                    if (fr.ok) {
                        std::vector<uint8_t> hout(4), hnode(16);
                        CHECK(bmem.read(out, hout.data(), hout.size(), &berr));
                        CHECK(bmem.read(node, hnode.data(), hnode.size(),
                                        &berr));
                        float f = 0;
                        std::memcpy(&f, hout.data(), 4);
                        CHECK(f == 10.5f);
                        std::memcpy(&f, hnode.data(), 4);
                        CHECK(f == 10.5f);
                        uint32_t idx = 0;
                        std::memcpy(&idx, hnode.data() + 4, 4);
                        CHECK(idx == 8u);
                    }
                    // Low/out-of-window address faults via the guard.
                    std::vector<uint8_t> hroot(16, 0);
                    put(&hroot, 0, 0x10ull);
                    CHECK(bmem.write(root, hroot.data(), hroot.size(),
                                     &berr));
                    aurora::DispatchResult bad = backend->dispatch(bk, bmem);
                    CHECK(!bad.ok);
                    CHECK(bad.fault.code == aurora::FaultCode::Trap);
                    // Misaligned BDA base (node + 1) traps via the alignment
                    // check, matching the intended bounded alignment contract.
                    put(&hroot, 0, node + 1);
                    CHECK(bmem.write(root, hroot.data(), hroot.size(),
                                     &berr));
                    aurora::DispatchResult mis = backend->dispatch(bk, bmem);
                    CHECK(!mis.ok);
                    CHECK(mis.fault.code == aurora::FaultCode::Trap);
                }
            }
        }
    }

    // G2.4/G2.4b: the same shaders (recompiled with narrow addresses for the
    // RTL backend) run on the RTL model.  The vectors are structured SPIR-V:
    // the loop exercises PBREAK, the nested if/else exercises BSSY/BSYNC
    // reconvergence per lane, and divergent_phi branches on a control-sensitive
    // phi after a divergent merge.
    {
        const char* names[] = {"divergent_nested.spv", "divergent_loop.spv",
                               "divergent_phi.spv"};
        for (const char* name : names) {
            std::vector<uint8_t> dspv;
            const std::string dpath = std::string(AURORA_SPV_DIR) + "/" + name;
            CHECK(read_file(dpath.c_str(), &dspv));
            if (dspv.empty()) continue;
            aurora::CompileResult dcr =
                aurora::compile_spirv(dspv.data(), dspv.size(), opts);
            CHECK(dcr.ok);
            if (!dcr.ok) {
                std::fprintf(stderr, "test_sim_backend: %s: %s\n", name,
                             dcr.error.c_str());
                continue;
            }
            CHECK(dcr.bindings.size() == 1);
            if (dcr.bindings.size() != 1) continue;
            aurora::Memory dmem;
            const uint64_t dout = dmem.allocate(8192, 16, &err);
            CHECK(dout != 0);
            std::vector<uint8_t> zero(8192, 0);
            CHECK(dmem.write(dout, zero.data(), zero.size(), &err));

            aurora::Kernel dk;
            dk.name = name;
            dk.code = dcr.code;
            dk.entry_pc = dcr.entry_pc[0];
            dk.smem_bytes = dcr.smem_bytes;
            dk.num_gprs = dcr.num_gprs;
            dk.launch.grid[0] = 1;
            dk.launch.grid[1] = 1;
            dk.launch.grid[2] = 1;
            dk.launch.block[0] = dcr.local_size[0];
            dk.launch.block[1] = 1;
            dk.launch.block[2] = 1;
            dk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            put(&dk.constants, dcr.bindings[0].const_bank_offset, dout);
            const uint64_t range = 8192;
            put(&dk.constants, dcr.bindings[0].const_bank_offset + 8, range);
            aurora::DispatchResult dr = backend->dispatch(dk, dmem);
            CHECK(dr.ok);
            if (!dr.ok) {
                std::fprintf(stderr, "test_sim_backend: %s dispatch: %s\n",
                             name, dr.fault.message.c_str());
                continue;
            }
            std::vector<uint32_t> got(2048, 0);
            CHECK(dmem.read(dout, got.data(), got.size() * 4, &err));
            uint32_t bad_lanes = 0;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                if (std::strcmp(name, "divergent_nested.spv") == 0) {
                    const uint32_t want =
                        (lane & 1u) ? ((lane & 2u) ? 0x11u : 0x12u)
                                    : ((lane & 2u) ? 0x21u : 0x22u);
                    if (got[lane] != want) ++bad_lanes;
                } else if (std::strcmp(name, "divergent_phi.spv") == 0) {
                    const bool odd = (lane & 1u) != 0u;
                    if (got[lane] != (odd ? 0xAAu : 0xBBu)) ++bad_lanes;
                    if (got[1024 + lane] != (odd ? 1u : 2u)) ++bad_lanes;
                } else {
                    const uint32_t limit = 2u + (lane & 3u);
                    uint32_t j = 0, s = 0;
                    while (j < limit) {
                        if (s + j > 5u) break;
                        s += j;
                        ++j;
                    }
                    if (got[lane] != j || got[1024 + lane] != s) ++bad_lanes;
                }
            }
            CHECK(bad_lanes == 0);
            if (bad_lanes)
                std::fprintf(stderr,
                             "test_sim_backend: %s: %u lane mismatches\n",
                             name, bad_lanes);
        }
    }

    // G2 breadth: GLSL.std.450, SAbs and OpSwitch execute on the RTL model
    // with the same narrow-address lowering the ICD uses for simulation.
    {
        struct Breadth {
            const char* name;
            uint32_t bytes;
            uint32_t grid;
        } cases[] = {{"glsl_math_rtl.spv", 128, 1},
                     {"glsl_int.spv", 128, 1},
                     {"switch.spv", 6 * 32 * 4, 6},
                     {"nonuniform_switch.spv", 4 * 32 * 4, 4}};
        const float math_values[16] = {-3.75f, -2.0f, -1.5f, -0.75f, -0.5f,
                                       -0.25f, 0.0f,  0.25f,  0.5f,   1.5f,
                                       2.0f,   2.75f, 3.0f,  4.5f,   7.25f,
                                       10.0f};
        const int32_t int_values[13] = {-1500, -1000, -999, -64, -7, -1, 0,
                                        1,     7,     64,   999, 1000, 1500};
        for (const Breadth& c : cases) {
            std::vector<uint8_t> bspv;
            const std::string bpath = std::string(AURORA_SPV_DIR) + "/" + c.name;
            CHECK(read_file(bpath.c_str(), &bspv));
            if (bspv.empty()) continue;
            aurora::CompileResult bcr =
                aurora::compile_spirv(bspv.data(), bspv.size(), opts);
            CHECK(bcr.ok);
            if (!bcr.ok) {
                std::fprintf(stderr, "test_sim_backend: %s: %s\n", c.name,
                             bcr.error.c_str());
                continue;
            }
            CHECK(bcr.bindings.size() == 1);
            if (bcr.bindings.size() != 1) continue;
            std::vector<uint8_t> input(c.bytes, 0);
            if (std::strcmp(c.name, "glsl_math_rtl.spv") == 0) {
                for (uint32_t i = 0; i < c.bytes / 4; ++i)
                    std::memcpy(input.data() + 4 * i,
                                &math_values[i % 16], 4);
            } else if (std::strcmp(c.name, "glsl_int.spv") == 0) {
                for (uint32_t i = 0; i < c.bytes / 4; ++i)
                    std::memcpy(input.data() + 4 * i,
                                &int_values[i % 13], 4);
            }
            aurora::Memory bmem;
            const uint64_t bbuf = bmem.allocate(c.bytes, 16, &err);
            CHECK(bbuf != 0);
            CHECK(bmem.write(bbuf, input.data(), input.size(), &err));
            aurora::Kernel bk;
            bk.name = c.name;
            bk.code = bcr.code;
            bk.entry_pc = bcr.entry_pc[0];
            bk.smem_bytes = bcr.smem_bytes;
            bk.num_gprs = bcr.num_gprs;
            bk.launch.grid[0] = c.grid;
            bk.launch.grid[1] = 1;
            bk.launch.grid[2] = 1;
            bk.launch.block[0] = bcr.local_size[0];
            bk.launch.block[1] = 1;
            bk.launch.block[2] = 1;
            bk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            put(&bk.constants, aurora::abi::HEADER_GRID, bk.launch.grid[0]);
            put(&bk.constants, aurora::abi::HEADER_GRID + 4, 1u);
            put(&bk.constants, aurora::abi::HEADER_GRID + 8, 1u);
            put(&bk.constants, aurora::abi::HEADER_BLOCK, bk.launch.block[0]);
            put(&bk.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
            put(&bk.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
            put(&bk.constants, aurora::abi::HEADER_SMEM, bk.smem_bytes);
            put(&bk.constants, bcr.bindings[0].const_bank_offset, bbuf);
            uint64_t range = c.bytes;
            put(&bk.constants, bcr.bindings[0].const_bank_offset + 8, range);
            aurora::DispatchResult br = backend->dispatch(bk, bmem);
            CHECK(br.ok);
            if (!br.ok) {
                std::fprintf(stderr, "test_sim_backend: %s dispatch: %s\n",
                             c.name, br.fault.message.c_str());
                continue;
            }
            std::vector<uint8_t> bout(c.bytes, 0);
            CHECK(bmem.read(bbuf, bout.data(), bout.size(), &err));
            uint32_t bad = 0;
            for (uint32_t i = 0; i < c.bytes / 4; ++i) {
                if (std::strcmp(c.name, "glsl_math_rtl.spv") == 0) {
                    float x = 0.0f, got = 0.0f;
                    std::memcpy(&x, input.data() + 4 * i, 4);
                    std::memcpy(&got, bout.data() + 4 * i, 4);
                    const float clamped = std::fmax(-2.0f, std::fmin(x, 3.0f));
                    const float rooted =
                        std::fmin(clamped, std::fabs(clamped));
                    const float y = std::fmax(rooted, std::floor(clamped));
                    const float expect = y + (x - std::floor(x)) +
                                         std::ceil(x * 0.5f) +
                                         std::trunc(x * 0.5f);
                    if (got != expect) ++bad;
                } else if (std::strcmp(c.name, "glsl_int.spv") == 0) {
                    int32_t x = 0, got = 0;
                    std::memcpy(&x, input.data() + 4 * i, 4);
                    std::memcpy(&got, bout.data() + 4 * i, 4);
                    const int32_t expect = std::min(std::abs(x), 1000);
                    if (got != expect) ++bad;
                } else if (std::strcmp(c.name, "nonuniform_switch.spv") ==
                           0) {
                    int32_t got = 0;
                    std::memcpy(&got, bout.data() + 4 * i, 4);
                    const uint32_t s = (i % 32u) & 3u;
                    const int32_t expect =
                        s == 0 ? 10 : (s == 1 ? 30 : (s == 2 ? -20 : 99));
                    if (got != expect) ++bad;
                } else {
                    int32_t got = 0;
                    std::memcpy(&got, bout.data() + 4 * i, 4);
                    const int32_t group = static_cast<int32_t>(i / 32);
                    const int32_t expect = group < 5 ? 10 + group : 99;
                    if (got != expect) ++bad;
                }
            }
            CHECK(bad == 0);
            if (bad)
                std::fprintf(stderr, "test_sim_backend: %s: %u mismatches\n",
                             c.name, bad);
        }
    }

    // 64-bit integer ALU breadth: a compiled int64 kernel (widen, add/sub,
    // bitwise, shifts, signed/unsigned compares and select) on the RTL model.
    {
        std::vector<uint8_t> i64spv;
        const std::string ipath =
            std::string(AURORA_SPV_DIR) + "/int64_alu.spv";
        CHECK(read_file(ipath.c_str(), &i64spv));
        if (!i64spv.empty()) {
            aurora::CompileResult icr =
                aurora::compile_spirv(i64spv.data(), i64spv.size(), opts);
            CHECK(icr.ok);
            if (icr.ok) {
                CHECK(icr.bindings.size() == 1);
                aurora::Memory imem;
                const uint64_t ibuf = imem.allocate(128, 16, &err);
                CHECK(ibuf != 0);
                uint32_t input[20] = {0xFFFFFFFEu, 5u, 0x80000000u, 7u};
                std::vector<uint8_t> init(128, 0);
                std::memcpy(init.data(), input, sizeof input);
                CHECK(imem.write(ibuf, init.data(), init.size(), &err));
                aurora::Kernel ik;
                ik.name = "int64_alu";
                ik.code = icr.code;
                ik.entry_pc = icr.entry_pc[0];
                ik.smem_bytes = icr.smem_bytes;
                ik.num_gprs = icr.num_gprs;
                ik.launch.grid[0] = 1;
                ik.launch.grid[1] = 1;
                ik.launch.grid[2] = 1;
                ik.launch.block[0] = icr.local_size[0];
                ik.launch.block[1] = 1;
                ik.launch.block[2] = 1;
                ik.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                put(&ik.constants, icr.bindings[0].const_bank_offset, ibuf);
                const uint64_t range = 128;
                put(&ik.constants,
                    icr.bindings[0].const_bank_offset + 8, range);
                aurora::DispatchResult ir = backend->dispatch(ik, imem);
                CHECK(ir.ok);
                if (ir.ok) {
                    std::vector<uint8_t> out(128, 0);
                    CHECK(imem.read(ibuf, out.data(), out.size(), &err));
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
                    const uint64_t sel_u =
                        (uxor < ub) ? uxor : static_cast<uint64_t>(bits);
                    const struct { int64_t v; size_t lo; } sc[] = {
                        {add, 4}, {sub, 6}, {bits, 8}, {shl, 10},
                        {sar, 12}, {sel_s, 16},
                    };
                    uint32_t bad = 0;
                    for (const auto& c : sc) {
                        const uint64_t u = static_cast<uint64_t>(c.v);
                        if (u32(c.lo) != static_cast<uint32_t>(u)) ++bad;
                        if (u32(c.lo + 1) !=
                            static_cast<uint32_t>(u >> 32)) ++bad;
                    }
                    if (u32(14) != static_cast<uint32_t>(shr)) ++bad;
                    if (u32(15) != static_cast<uint32_t>(shr >> 32)) ++bad;
                    if (u32(18) != static_cast<uint32_t>(sel_u)) ++bad;
                    if (u32(19) != static_cast<uint32_t>(sel_u >> 32)) ++bad;
                    const uint64_t usum = ua + ub;
                    if (u32(20) != static_cast<uint32_t>(usum)) ++bad;
                    if (u32(21) != static_cast<uint32_t>(usum >> 32)) ++bad;
                    CHECK(bad == 0);
                    if (bad)
                        std::fprintf(stderr,
                                     "test_sim_backend: int64_alu: %u "
                                     "mismatches\n", bad);
                    CHECK(ir.cycles > 0);
                    std::printf("  int64_alu: %llu cycles, %u mismatches\n",
                                static_cast<unsigned long long>(ir.cycles),
                                bad);
                }
            }
        }
    }

    // 64-bit wide ALU breadth: multiply/divide/remainder/negate/not and a
    // loop with 64-bit phis on the RTL model.
    {
        std::vector<uint8_t> wspv;
        const std::string wpath =
            std::string(AURORA_SPV_DIR) + "/int64_wide.spv";
        CHECK(read_file(wpath.c_str(), &wspv));
        if (!wspv.empty()) {
            aurora::CompileResult wcr =
                aurora::compile_spirv(wspv.data(), wspv.size(), opts);
            CHECK(wcr.ok);
            if (!wcr.ok) {
                std::fprintf(stderr, "test_sim_backend: int64_wide: %s\n",
                             wcr.error.c_str());
            } else {
                CHECK(wcr.bindings.size() == 1);
                aurora::Memory wmem;
                const uint64_t wbuf = wmem.allocate(256, 16, &err);
                CHECK(wbuf != 0);
                const uint64_t ua = 0xFFFFFFFFFFFFFFF9ull;  // -7
                const uint64_t ub = 3ull;
                uint32_t win[4] = {
                    static_cast<uint32_t>(ua),
                    static_cast<uint32_t>(ua >> 32),
                    static_cast<uint32_t>(ub),
                    static_cast<uint32_t>(ub >> 32)};
                std::vector<uint8_t> winit(256, 0);
                std::memcpy(winit.data(), win, sizeof win);
                CHECK(wmem.write(wbuf, winit.data(), winit.size(), &err));
                aurora::Kernel wk;
                wk.name = "int64_wide";
                wk.code = wcr.code;
                wk.entry_pc = wcr.entry_pc[0];
                wk.smem_bytes = wcr.smem_bytes;
                wk.num_gprs = wcr.num_gprs;
                wk.launch.grid[0] = 1;
                wk.launch.grid[1] = 1;
                wk.launch.grid[2] = 1;
                wk.launch.block[0] = wcr.local_size[0];
                wk.launch.block[1] = 1;
                wk.launch.block[2] = 1;
                wk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                put(&wk.constants, wcr.bindings[0].const_bank_offset, wbuf);
                put(&wk.constants,
                    wcr.bindings[0].const_bank_offset + 8, 256ull);
                put(&wk.constants, aurora::abi::HEADER_GRID, 1u);
                put(&wk.constants, aurora::abi::HEADER_GRID + 4, 1u);
                put(&wk.constants, aurora::abi::HEADER_GRID + 8, 1u);
                put(&wk.constants, aurora::abi::HEADER_BLOCK,
                    wk.launch.block[0]);
                put(&wk.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                put(&wk.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                put(&wk.constants, aurora::abi::HEADER_SMEM,
                    wk.smem_bytes);
                aurora::DispatchResult wd = backend->dispatch(wk, wmem);
                CHECK(wd.ok);
                if (wd.ok) {
                    std::vector<uint8_t> wout(256, 0);
                    CHECK(wmem.read(wbuf, wout.data(), wout.size(), &err));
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
                    CHECK(wbad == 0);
                    if (wbad)
                        std::fprintf(stderr,
                                     "test_sim_backend: int64_wide: %u "
                                     "mismatches\n", wbad);
                    std::printf("  int64_wide: %llu cycles, %u mismatches\n",
                                static_cast<unsigned long long>(wd.cycles),
                                wbad);
                }
            }
        }
    }

    // G2.8 bounded narrow-address 64-bit global memory on the RTL model:
    // int64_t/uint64_t storage-buffer loads/stores with dynamic and constant
    // indices and a per-lane divergent branch.  The compiled kernel uses
    // scalar LDG.U64/STG.U64 word-split transactions.
    {
        std::vector<uint8_t> mspv;
        const std::string ipath =
            std::string(AURORA_SPV_DIR) + "/int64_mem.spv";
        CHECK(read_file(ipath.c_str(), &mspv));
        if (!mspv.empty()) {
            aurora::CompileResult mcr =
                aurora::compile_spirv(mspv.data(), mspv.size(), opts);
            CHECK(mcr.ok);
            if (!mcr.ok) {
                std::fprintf(stderr, "test_sim_backend: int64_mem: %s\n",
                             mcr.error.c_str());
            } else {
                CHECK(mcr.bindings.size() == 3);
                bool saw_u64_ldg = false, saw_u64_stg = false;
                for (uint64_t w : mcr.code) {
                    const aurora::aisa::Instr in =
                        aurora::aisa::Instr::decode(w);
                    if (in.cls != aurora::aisa::CLS_MEM ||
                        in.typ != aurora::aisa::TYP_U64)
                        continue;
                    if (in.op_base() == aurora::aisa::mem::LDG)
                        saw_u64_ldg = true;
                    if (in.op_base() == aurora::aisa::mem::STG)
                        saw_u64_stg = true;
                }
                CHECK(saw_u64_ldg);
                CHECK(saw_u64_stg);
                if (mcr.bindings.size() == 3) {
                    constexpr uint32_t kWords = 40;
                    constexpr size_t kBytes = kWords * 8;
                    aurora::Memory imem;
                    const uint64_t ubuf = imem.allocate(kBytes, 16, &err);
                    const uint64_t sbuf = imem.allocate(kBytes, 16, &err);
                    const uint64_t obuf = imem.allocate(kBytes, 16, &err);
                    CHECK(ubuf && sbuf && obuf);
                    std::vector<uint8_t> hu(kBytes, 0), hs(kBytes, 0),
                        ho(kBytes, 0x5A);
                    const uint64_t corners[] = {
                        0x0000000000000000ull, 0xFFFFFFFFFFFFFFFFull,
                        0x8000000000000000ull, 0x7FFFFFFFFFFFFFFFull,
                        0x0123456789ABCDEFull, 0xFEDCBA9876543210ull};
                    uint64_t uv[kWords] = {}, sv[kWords] = {};
                    for (uint32_t i = 0; i < kWords; ++i) {
                        uv[i] = (i < 6) ? corners[i]
                                        : ((0x9E3779B97F4A7C15ull * (i + 1)) ^
                                           (static_cast<uint64_t>(i) << 33));
                        sv[i] = (i < 6) ? corners[5 - i]
                                        : ((0xBF58476D1CE4E5B9ull * (i + 3)) ^
                                           (static_cast<uint64_t>(i) << 29));
                        if (i >= 32) {
                            uv[i] = 0;
                            sv[i] = 0;
                        }
                        std::memcpy(hu.data() + 8 * i, &uv[i], 8);
                        std::memcpy(hs.data() + 8 * i, &sv[i], 8);
                    }
                    CHECK(imem.write(ubuf, hu.data(), hu.size(), &err));
                    CHECK(imem.write(sbuf, hs.data(), hs.size(), &err));
                    CHECK(imem.write(obuf, ho.data(), ho.size(), &err));
                    aurora::Kernel ik;
                    ik.name = "int64_mem";
                    ik.code = mcr.code;
                    ik.entry_pc = mcr.entry_pc[0];
                    ik.smem_bytes = mcr.smem_bytes;
                    ik.num_gprs = mcr.num_gprs;
                    ik.launch.grid[0] = 1;
                    ik.launch.grid[1] = 1;
                    ik.launch.grid[2] = 1;
                    ik.launch.block[0] = 32;
                    ik.launch.block[1] = 1;
                    ik.launch.block[2] = 1;
                    ik.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                    const uint64_t bases[3] = {ubuf, sbuf, obuf};
                    for (size_t i = 0; i < 3; ++i) {
                        put(&ik.constants,
                            mcr.bindings[i].const_bank_offset, bases[i]);
                        const uint64_t range = kBytes;
                        put(&ik.constants,
                            mcr.bindings[i].const_bank_offset + 8, range);
                    }
                    aurora::DispatchResult ir = backend->dispatch(ik, imem);
                    CHECK(ir.ok);
                    if (!ir.ok) {
                        std::fprintf(stderr,
                                     "test_sim_backend: int64_mem: %s\n",
                                     ir.fault.message.c_str());
                    } else {
                        std::vector<uint8_t> got(kBytes, 0);
                        CHECK(imem.read(obuf, got.data(), got.size(), &err));
                        uint32_t bad = 0;
                        for (uint32_t i = 0; i < 32; ++i) {
                            const uint64_t y = sv[i ^ 3u];
                            const uint64_t expect =
                                (i & 1u) == 0u ? (uv[i] + y) : (uv[i] - y);
                            uint64_t g = 0;
                            std::memcpy(&g, got.data() + 8 * i, 8);
                            if (g != expect) {
                                if (bad < 4)
                                    std::fprintf(stderr,
                                                 "int64_mem RTL elem %u: "
                                                 "got 0x%016llx want "
                                                 "0x%016llx\n",
                                                 i,
                                                 static_cast<unsigned long long>(
                                                     g),
                                                 static_cast<unsigned long long>(
                                                     expect));
                                ++bad;
                            }
                        }
                        uint64_t tail = 0;
                        std::memcpy(&tail, got.data() + 8 * 32, 8);
                        if (tail != sv[0]) ++bad;
                        for (uint32_t i = 33; i < kWords; ++i) {
                            uint64_t g = 0;
                            std::memcpy(&g, got.data() + 8 * i, 8);
                            if (g != 0x5A5A5A5A5A5A5A5Aull) ++bad;
                        }
                        CHECK(bad == 0);
                        if (bad)
                            std::fprintf(stderr,
                                         "test_sim_backend: int64_mem: %u "
                                         "mismatches\n", bad);
                        std::printf("  int64_mem: %llu cycles, %u mismatches "
                                    "(%zu AISA words)\n",
                                    static_cast<unsigned long long>(ir.cycles),
                                    bad, mcr.code.size());
                    }
                }
            }
        }
    }

    // G2.10 bounded 128-bit vector global memory: compiled vec4/uvec4
    // storage-buffer loads/stores (LDG.128/STG.128) execute on the RTL model
    // and match the CPU reference byte-for-byte.
    {
        std::vector<uint8_t> vspv;
        const std::string vpath =
            std::string(AURORA_SPV_DIR) + "/vec128_mem.spv";
        CHECK(read_file(vpath.c_str(), &vspv));
        if (!vspv.empty()) {
            aurora::CompileResult vcr =
                aurora::compile_spirv(vspv.data(), vspv.size(), opts);
            CHECK(vcr.ok);
            if (!vcr.ok) {
                std::fprintf(stderr, "test_sim_backend: vec128_mem: %s\n",
                             vcr.error.c_str());
            } else {
                CHECK(vcr.bindings.size() == 4);
                uint32_t ldg128 = 0, stg128 = 0;
                for (uint64_t w : vcr.code) {
                    const aurora::aisa::Instr in =
                        aurora::aisa::Instr::decode(w);
                    if (in.cls == aurora::aisa::CLS_MEM &&
                        in.typ == aurora::aisa::TYP_128) {
                        if (in.op_base() == aurora::aisa::mem::LDG) ++ldg128;
                        if (in.op_base() == aurora::aisa::mem::STG) ++stg128;
                    }
                }
                CHECK(ldg128 == 2 && stg128 == 2);
                if (vcr.bindings.size() == 4) {
                    constexpr uint32_t kLanes = 64;
                    constexpr size_t kBytes = kLanes * 16;
                    aurora::Memory vmem;
                    const uint64_t fin = vmem.allocate(kBytes, 16, &err);
                    const uint64_t fout = vmem.allocate(kBytes, 16, &err);
                    const uint64_t uin = vmem.allocate(kBytes, 16, &err);
                    const uint64_t uout = vmem.allocate(kBytes, 16, &err);
                    CHECK(fin && fout && uin && uout);
                    std::vector<uint8_t> hfin(kBytes), huin(kBytes),
                        hfout(kBytes, 0xEE), huout(kBytes, 0xEE);
                    for (uint32_t i = 0; i < kLanes * 4; ++i) {
                        const float f = static_cast<float>(i) * 0.5f - 3.0f;
                        const uint32_t u = 0x89ABCDEFu ^ (i * 2654435761u);
                        std::memcpy(hfin.data() + 4 * i, &f, 4);
                        std::memcpy(huin.data() + 4 * i, &u, 4);
                    }
                    CHECK(vmem.write(fin, hfin.data(), kBytes, &err));
                    CHECK(vmem.write(uin, huin.data(), kBytes, &err));
                    CHECK(vmem.write(fout, hfout.data(), kBytes, &err));
                    CHECK(vmem.write(uout, huout.data(), kBytes, &err));
                    aurora::Kernel vk;
                    vk.name = "vec128_mem";
                    vk.code = vcr.code;
                    vk.entry_pc = vcr.entry_pc[0];
                    vk.smem_bytes = vcr.smem_bytes;
                    vk.num_gprs = vcr.num_gprs;
                    vk.launch.grid[0] = kLanes / vcr.local_size[0];
                    vk.launch.grid[1] = 1;
                    vk.launch.grid[2] = 1;
                    vk.launch.block[0] = vcr.local_size[0];
                    vk.launch.block[1] = 1;
                    vk.launch.block[2] = 1;
                    vk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                    const uint64_t vbases[4] = {fin, fout, uin, uout};
                    for (size_t i = 0; i < 4; ++i) {
                        put(&vk.constants,
                            vcr.bindings[i].const_bank_offset, vbases[i]);
                        const uint64_t range = kBytes;
                        put(&vk.constants,
                            vcr.bindings[i].const_bank_offset + 8, range);
                    }
                    const aurora::DispatchResult vr =
                        backend->dispatch(vk, vmem);
                    CHECK(vr.ok);
                    if (!vr.ok) {
                        std::fprintf(stderr, "test_sim_backend: vec128_mem: "
                                             "%s\n",
                                     vr.fault.message.c_str());
                    } else {
                        std::vector<uint8_t> of(kBytes, 0), ou(kBytes, 0);
                        CHECK(vmem.read(fout, of.data(), kBytes, &err));
                        CHECK(vmem.read(uout, ou.data(), kBytes, &err));
                        int bad = 0;
                        for (uint32_t i = 0; i < kLanes * 4; ++i) {
                            float in_f = 0, got_f = 0;
                            uint32_t in_u = 0, got_u = 0;
                            std::memcpy(&in_f, hfin.data() + 4 * i, 4);
                            std::memcpy(&got_f, of.data() + 4 * i, 4);
                            std::memcpy(&in_u, huin.data() + 4 * i, 4);
                            std::memcpy(&got_u, ou.data() + 4 * i, 4);
                            const float want_f =
                                in_f + static_cast<float>(1 + (i & 3u));
                            const uint32_t want_u = in_u ^ (1u + (i & 3u));
                            if (std::memcmp(&got_f, &want_f, 4) != 0) ++bad;
                            if (got_u != want_u) ++bad;
                        }
                        CHECK(bad == 0);
                        std::printf("  vec128_mem RTL: %llu cycles, %u "
                                    "mismatches (%u LDG.128 / %u STG.128)\n",
                                    static_cast<unsigned long long>(vr.cycles),
                                    bad, ldg128, stg128);
                    }
                }
            }
        }
    }

    // Raw AISA 128-bit global load/store on the RTL model and malformed
    // windows/shared forms rejected before launch; a runtime misaligned
    // address faults with code 2.
    {
        aurora::Memory rmem;
        const uint64_t src = rmem.allocate(64, 16, &err);
        const uint64_t dst = rmem.allocate(64, 16, &err);
        CHECK(src && dst);
        std::vector<uint8_t> pat(64), zero(64, 0);
        for (size_t i = 0; i < pat.size(); ++i)
            pat[i] = static_cast<uint8_t>(0x80 + i);
        CHECK(rmem.write(src, pat.data(), pat.size(), &err));
        CHECK(rmem.write(dst, zero.data(), zero.size(), &err));
        aurora::Kernel rk;
        rk.name = "raw_vec128_copy";
        rk.code = {aurora::aisa::make_ldc(10, 0x100).encode(),
                   aurora::aisa::make_ldc(11, 0x104).encode(),
                   aurora::aisa::make_ldc(12, 0x110).encode(),
                   aurora::aisa::make_ldc(13, 0x114).encode(),
                   aurora::aisa::make_ldg(4, 10, 0,
                                          aurora::aisa::TYP_128).encode(),
                   aurora::aisa::make_stg(12, 4, 0,
                                          aurora::aisa::TYP_128).encode(),
                   aurora::aisa::make_exit().encode()};
        rk.entry_pc = 0;
        rk.smem_bytes = 0;
        rk.num_gprs = 32;
        rk.launch.grid[0] = rk.launch.grid[1] = rk.launch.grid[2] = 1;
        rk.launch.block[0] = rk.launch.block[1] = rk.launch.block[2] = 1;
        rk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
        put(&rk.constants, 0x100u, src);
        put(&rk.constants, 0x108u, uint64_t(64));
        put(&rk.constants, 0x110u, dst);
        put(&rk.constants, 0x118u, uint64_t(64));
        const aurora::DispatchResult rr = backend->dispatch(rk, rmem);
        CHECK(rr.ok);
        if (rr.ok) {
            std::vector<uint8_t> got(64, 0);
            CHECK(rmem.read(dst, got.data(), got.size(), &err));
            int bad = 0;
            for (size_t i = 0; i < 16; ++i)
                if (got[i] != pat[i]) ++bad;
            for (size_t i = 16; i < 64; ++i)
                if (got[i] != 0) ++bad;
            CHECK(bad == 0);
            std::printf("  raw_vec128_copy RTL: %llu cycles, %d mismatches\n",
                        static_cast<unsigned long long>(rr.cycles), bad);
        }

        // Misaligned runtime address (base aligned, immediate offset 8):
        // RTL faults code 2 and the SimBackend reports MisalignedAccess.
        aurora::Kernel mk = rk;
        mk.code = {aurora::aisa::make_ldc(10, 0x100).encode(),
                   aurora::aisa::make_ldc(11, 0x104).encode(),
                   aurora::aisa::make_ldg(4, 10, 8,
                                          aurora::aisa::TYP_128).encode(),
                   aurora::aisa::make_exit().encode()};
        const aurora::DispatchResult mr = backend->dispatch(mk, rmem);
        CHECK(!mr.ok);
        CHECK(mr.fault.code == aurora::FaultCode::MisalignedAccess);
    }

    // Malformed 128-bit forms and reserved signed modifiers reject loudly
    // before launching the simulator.
    {
        auto expect_reject = [&](const char* label,
                                 const std::vector<uint64_t>& code,
                                 const char* needle) {
            aurora::Kernel nk;
            nk.name = label;
            nk.code = code;
            nk.entry_pc = 0;
            nk.smem_bytes = 0;
            nk.num_gprs = 32;
            nk.launch.grid[0] = 1;
            nk.launch.grid[1] = 1;
            nk.launch.grid[2] = 1;
            nk.launch.block[0] = 1;
            nk.launch.block[1] = 1;
            nk.launch.block[2] = 1;
            nk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            aurora::Memory nmem;
            aurora::DispatchResult nr = backend->dispatch(nk, nmem);
            CHECK(!nr.ok);
            CHECK(nr.fault.code == aurora::FaultCode::IllegalInstruction);
            CHECK(nr.fault.message.find(needle) != std::string::npos);
        };
        expect_reject("lds128",
                      {aurora::aisa::make_lds(4, 0, 0,
                                              aurora::aisa::TYP_128).encode(),
                       aurora::aisa::make_exit().encode()},
                      "128-bit");
        expect_reject("ldc128",
                      {aurora::aisa::make_ldc(4, 0x100,
                                              aurora::aisa::TYP_128).encode(),
                       aurora::aisa::make_exit().encode()},
                      "128-bit");
        expect_reject("ldg128_odd_window",
                      {aurora::aisa::make_ldg(5, 10, 0,
                                              aurora::aisa::TYP_128).encode(),
                       aurora::aisa::make_exit().encode()},
                      "128-bit");
        expect_reject("stg128_partial_window",
                      {aurora::aisa::make_stg(10, 30, 0,
                                              aurora::aisa::TYP_128).encode(),
                       aurora::aisa::make_exit().encode()},
                      "128-bit");
        expect_reject("atom64_signed_add",
                      {aurora::aisa::make_atom(4, 10, 6, 8,
                                               aurora::aisa::TYP_U64,
                                               aurora::aisa::atom::ADD, true)
                           .encode(),
                       aurora::aisa::make_exit().encode()},
                      "signed modifier");
        expect_reject("atom128",
                      {aurora::aisa::make_atom(4, 10, 6, 8,
                                               aurora::aisa::TYP_128,
                                               aurora::aisa::atom::ADD)
                           .encode(),
                       aurora::aisa::make_exit().encode()},
                      "128-bit");
    }
    // Matrix breadth: std430 mat4/mat3 storage buffers, matrix*vector,
    // vector*matrix, mat3*mat3, transpose and matrix*scalar on the RTL model.
    {
        std::vector<uint8_t> mspv;
        const std::string mpath =
            std::string(AURORA_SPV_DIR) + "/matrix_ops.spv";
        CHECK(read_file(mpath.c_str(), &mspv));
        if (!mspv.empty()) {
            aurora::CompileResult mcr =
                aurora::compile_spirv(mspv.data(), mspv.size(), opts);
            CHECK(mcr.ok);
            if (!mcr.ok) {
                std::fprintf(stderr, "test_sim_backend: matrix_ops: %s\n",
                             mcr.error.c_str());
            } else {
                CHECK(mcr.bindings.size() == 3);
                if (mcr.bindings.size() == 3) {
                    aurora::Memory mmem;
                    const uint64_t m0 = mmem.allocate(4096, 16, &err);
                    const uint64_t m1 = mmem.allocate(4096, 16, &err);
                    const uint64_t mo = mmem.allocate(4096, 16, &err);
                    CHECK(m0 && m1 && mo);
                    std::vector<uint8_t> in0(4096, 0), in1(4096, 0),
                        out(4096, 0);
                    auto fput = [](std::vector<uint8_t>& v, size_t off,
                                   float f) {
                        std::memcpy(v.data() + off, &f, 4);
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
                    auto put_mat = [&](std::vector<uint8_t>& buf, size_t base,
                                       int cols, int rows, auto fn) {
                        for (int c = 0; c < cols; ++c)
                            for (int r = 0; r < rows; ++r)
                                fput(buf, base + c * 16u + r * 4u,
                                     fn(c, r));
                    };
                    put_mat(in0, 0, 4, 4, A);
                    put_mat(in0, 64, 4, 4, B);
                    const float vv[4] = {0.25f, -1.5f, 2.0f, 0.75f};
                    for (int c = 0; c < 4; ++c)
                        fput(in0, 128 + 4u * c, vv[c]);
                    put_mat(in1, 0, 3, 3, N);
                    put_mat(in1, 48, 3, 3, Mm);
                    const float ww[3] = {1.5f, -0.5f, 2.5f};
                    for (int c = 0; c < 3; ++c)
                        fput(in1, 96 + 4u * c, ww[c]);
                    CHECK(mmem.write(m0, in0.data(), in0.size(), &err));
                    CHECK(mmem.write(m1, in1.data(), in1.size(), &err));
                    CHECK(mmem.write(mo, out.data(), out.size(), &err));

                    aurora::Kernel mk;
                    mk.name = "matrix_ops";
                    mk.code = mcr.code;
                    mk.entry_pc = mcr.entry_pc[0];
                    mk.smem_bytes = mcr.smem_bytes;
                    mk.num_gprs = mcr.num_gprs;
                    mk.launch.grid[0] = 1;
                    mk.launch.grid[1] = 1;
                    mk.launch.grid[2] = 1;
                    mk.launch.block[0] = mcr.local_size[0];
                    mk.launch.block[1] = 1;
                    mk.launch.block[2] = 1;
                    mk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                    put(&mk.constants, aurora::abi::HEADER_GRID, 1u);
                    put(&mk.constants, aurora::abi::HEADER_GRID + 4, 1u);
                    put(&mk.constants, aurora::abi::HEADER_GRID + 8, 1u);
                    put(&mk.constants, aurora::abi::HEADER_BLOCK,
                        mk.launch.block[0]);
                    put(&mk.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                    put(&mk.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                    put(&mk.constants, aurora::abi::HEADER_SMEM, 0u);
                    const uint64_t maddrs[3] = {m0, m1, mo};
                    for (size_t i = 0; i < 3; ++i) {
                        put(&mk.constants,
                            mcr.bindings[i].const_bank_offset, maddrs[i]);
                        const uint64_t range = 4096;
                        put(&mk.constants,
                            mcr.bindings[i].const_bank_offset + 8, range);
                    }
                    aurora::DispatchResult mr =
                        backend->dispatch(mk, mmem);
                    CHECK(mr.ok);
                    if (mr.ok) {
                        CHECK(mmem.read(mo, out.data(), out.size(), &err));
                        auto fget = [&](size_t word) {
                            float f = 0.0f;
                            std::memcpy(&f, out.data() + word * 4, 4);
                            return f;
                        };
                        uint32_t bad = 0;
                        // transpose(A)
                        for (int r = 0; r < 4; ++r)
                            for (int c = 0; c < 4; ++c)
                                if (fget(r * 4u + c) != A(c, r)) ++bad;
                        // N*M
                        for (int c = 0; c < 3; ++c)
                            for (int r = 0; r < 3; ++r) {
                                float want = 0.0f;
                                for (int k = 0; k < 3; ++k)
                                    want = k == 0
                                               ? N(k, r) * Mm(c, k)
                                               : want + N(k, r) * Mm(c, k);
                                if (fget(16 + c * 4u + r) != want) ++bad;
                            }
                        // A*v
                        for (int r = 0; r < 4; ++r) {
                            float want = 0.0f;
                            for (int c = 0; c < 4; ++c) {
                                const float term = A(c, r) * vv[c];
                                want = c == 0 ? term : want + term;
                            }
                            if (fget(28 + r) != want) ++bad;
                        }
                        // v*A
                        for (int c = 0; c < 4; ++c) {
                            float want = 0.0f;
                            for (int r = 0; r < 4; ++r) {
                                const float term = vv[r] * A(c, r);
                                want = r == 0 ? term : want + term;
                            }
                            if (fget(32 + c) != want) ++bad;
                        }
                        // N*w and transpose(N)*w
                        for (int r = 0; r < 3; ++r) {
                            float want = 0.0f;
                            for (int c = 0; c < 3; ++c) {
                                const float term = N(c, r) * ww[c];
                                want = c == 0 ? term : want + term;
                            }
                            if (fget(36 + r) != want) ++bad;
                            want = 0.0f;
                            for (int c = 0; c < 3; ++c) {
                                const float term = N(r, c) * ww[c];
                                want = c == 0 ? term : want + term;
                            }
                            if (fget(40 + r) != want) ++bad;
                        }
                        // (A*2)*v
                        for (int r = 0; r < 4; ++r) {
                            float want = 0.0f;
                            for (int c = 0; c < 4; ++c) {
                                const float term = (A(c, r) * 2.0f) * vv[c];
                                want = c == 0 ? term : want + term;
                            }
                            if (fget(44 + r) != want) ++bad;
                        }
                        if (fget(48) != N(0, 0) + N(1, 1) + N(2, 2))
                            ++bad;
                        CHECK(bad == 0);
                        if (bad)
                            std::fprintf(stderr,
                                         "test_sim_backend: matrix_ops: %u "
                                         "mismatches\n",
                                         bad);
                        std::printf("matrix RTL: mat4/mat3 breadth, %llu "
                                    "cycles\n",
                                    static_cast<unsigned long long>(
                                        mr.cycles));
                    }
                }
            }
        }
    }

    // Vertex-stage matrix lowering on the RTL: push-constant mat3 * vec3
    // through the graphics staging ABI (no rasterizer involved).
    {
        std::vector<uint8_t> vspv;
        const std::string vpath =
            std::string(AURORA_SPV_DIR) + "/mat_transform.vert.spv";
        CHECK(read_file(vpath.c_str(), &vspv));
        if (!vspv.empty()) {
            aurora::CompileResult vcr =
                aurora::compile_spirv(vspv.data(), vspv.size(), opts);
            CHECK(vcr.ok);
            if (!vcr.ok) {
                std::fprintf(stderr, "test_sim_backend: mat_transform: %s\n",
                             vcr.error.c_str());
            } else {
                constexpr uint32_t kThreads = 64;
                constexpr uint32_t kRecord = 32;
                aurora::Memory vmem;
                const uint64_t vin = vmem.allocate(kThreads * kRecord, 16, &err);
                const uint64_t vout = vmem.allocate(kThreads * kRecord, 16, &err);
                CHECK(vin && vout);
                std::vector<uint8_t> staged(kThreads * kRecord, 0);
                for (uint32_t tid = 0; tid < kThreads; ++tid) {
                    const float pos[3] = {
                        static_cast<float>(tid % 5) - 2.0f,
                        static_cast<float>(tid % 7) - 3.0f, 0.5f};
                    const float col[3] = {0.25f * static_cast<float>(tid % 3),
                                          0.5f * static_cast<float>(tid % 4),
                                          1.0f -
                                              0.125f *
                                                  static_cast<float>(tid % 5)};
                    for (int i = 0; i < 3; ++i) {
                        std::memcpy(staged.data() + tid * kRecord + 4 * i,
                                    &pos[i], 4);
                        std::memcpy(staged.data() + tid * kRecord + 16 + 4 * i,
                                    &col[i], 4);
                    }
                }
                CHECK(vmem.write(vin, staged.data(), staged.size(), &err));
                std::fill(staged.begin(), staged.end(), 0);
                CHECK(vmem.write(vout, staged.data(), staged.size(), &err));

                aurora::Kernel vk;
                vk.name = "mat_transform.vert";
                vk.code = vcr.code;
                vk.entry_pc = vcr.entry_pc[0];
                vk.smem_bytes = vcr.smem_bytes;
                vk.num_gprs = vcr.num_gprs;
                vk.launch.grid[0] = 1;
                vk.launch.grid[1] = 1;
                vk.launch.grid[2] = 1;
                vk.launch.block[0] = kThreads;
                vk.launch.block[1] = 1;
                vk.launch.block[2] = 1;
                vk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                put(&vk.constants, aurora::abi::GRAPHICS_IN_BASE, vin);
                put(&vk.constants, aurora::abi::GRAPHICS_IN_STRIDE, kRecord);
                put(&vk.constants, aurora::abi::GRAPHICS_OUT_BASE, vout);
                put(&vk.constants, aurora::abi::GRAPHICS_OUT_STRIDE, kRecord);
                put(&vk.constants, aurora::abi::GRAPHICS_INVOCATION_COUNT,
                    kThreads);
                put(&vk.constants, aurora::abi::GRAPHICS_VERTEX_INDEX_BASE, 0u);
                put(&vk.constants, aurora::abi::HEADER_GRID, 1u);
                put(&vk.constants, aurora::abi::HEADER_GRID + 4, 1u);
                put(&vk.constants, aurora::abi::HEADER_GRID + 8, 1u);
                put(&vk.constants, aurora::abi::HEADER_BLOCK, kThreads);
                put(&vk.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                put(&vk.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                put(&vk.constants, aurora::abi::HEADER_SMEM, 0u);
                for (int c = 0; c < 3; ++c)
                    for (int r = 0; r < 3; ++r) {
                        const float m =
                            static_cast<float>(0.5 + c * 0.1 + r * 0.25);
                        const uint32_t off = aurora::abi::PUSH_CONSTANT +
                                             c * 16u + r * 4u;
                        std::memcpy(vk.constants.data() + off, &m, 4);
                    }
                aurora::DispatchResult vr = backend->dispatch(vk, vmem);
                CHECK(vr.ok);
                if (vr.ok) {
                    std::vector<uint8_t> out(kThreads * kRecord, 0);
                    CHECK(vmem.read(vout, out.data(), out.size(), &err));
                    uint32_t bad = 0;
                    for (uint32_t tid = 0; tid < kThreads; ++tid) {
                        const float pos[3] = {
                            static_cast<float>(tid % 5) - 2.0f,
                            static_cast<float>(tid % 7) - 3.0f, 0.5f};
                        for (int r = 0; r < 3; ++r) {
                            float want = 0.0f;
                            for (int c = 0; c < 3; ++c) {
                                const float m = static_cast<float>(
                                    0.5 + c * 0.1 + r * 0.25);
                                const float term = m * pos[c];
                                want = c == 0 ? term : want + term;
                            }
                            float got = 0.0f;
                            std::memcpy(&got,
                                        out.data() + tid * kRecord + 4 * r,
                                        4);
                            if (got != want) ++bad;
                        }
                        const float col[3] = {
                            0.25f * static_cast<float>(tid % 3),
                            0.5f * static_cast<float>(tid % 4),
                            1.0f - 0.125f * static_cast<float>(tid % 5)};
                        for (int i = 0; i < 3; ++i) {
                            float got = 0.0f;
                            std::memcpy(
                                &got,
                                out.data() + tid * kRecord + 16 + 4 * i, 4);
                            if (got != col[i]) ++bad;
                        }
                    }
                    CHECK(bad == 0);
                    if (bad)
                        std::fprintf(stderr,
                                     "test_sim_backend: mat_transform: %u "
                                     "mismatches\n",
                                     bad);
                    std::printf("mat_transform RTL: 64 vertex records, %llu "
                                "cycles\n",
                                static_cast<unsigned long long>(vr.cycles));
                }
            }
        }
    }

    // Helper-function and specialization-constant breadth on the RTL model.
    {
        struct Case {
            const char* name;
        } cases[] = {{"helper_functions.spv"}, {"spec_const.spv"}};
        const float values[8] = {-2.0f, -1.5f, -0.75f, 0.0f,
                                 0.25f, 0.5f,  1.0f,  2.0f};
        for (const Case& c : cases) {
            std::vector<uint8_t> spv;
            const std::string path =
                std::string(AURORA_SPV_DIR) + "/" + c.name;
            CHECK(read_file(path.c_str(), &spv));
            if (spv.empty()) continue;
            aurora::CompileResult cr =
                aurora::compile_spirv(spv.data(), spv.size(), opts);
            CHECK(cr.ok);
            if (!cr.ok) {
                std::fprintf(stderr, "test_sim_backend: %s: %s\n", c.name,
                             cr.error.c_str());
                continue;
            }
            CHECK(cr.bindings.size() == 1);
            if (cr.bindings.size() != 1) continue;
            std::vector<uint8_t> input(128, 0);
            for (uint32_t i = 0; i < 32; ++i)
                std::memcpy(input.data() + 4 * i, &values[i % 8], 4);
            aurora::Memory mem;
            const uint64_t buf = mem.allocate(128, 16, &err);
            CHECK(buf != 0);
            CHECK(mem.write(buf, input.data(), input.size(), &err));
            aurora::Kernel k;
            k.name = c.name;
            k.code = cr.code;
            k.entry_pc = cr.entry_pc[0];
            k.smem_bytes = cr.smem_bytes;
            k.num_gprs = cr.num_gprs;
            k.launch.grid[0] = 1;
            k.launch.grid[1] = 1;
            k.launch.grid[2] = 1;
            k.launch.block[0] = cr.local_size[0];
            k.launch.block[1] = 1;
            k.launch.block[2] = 1;
            k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            put(&k.constants, aurora::abi::HEADER_GRID, 1u);
            put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
            put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
            put(&k.constants, aurora::abi::HEADER_BLOCK, k.launch.block[0]);
            put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
            put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
            put(&k.constants, aurora::abi::HEADER_SMEM, k.smem_bytes);
            put(&k.constants, cr.bindings[0].const_bank_offset, buf);
            const uint64_t range = 128;
            put(&k.constants, cr.bindings[0].const_bank_offset + 8, range);
            aurora::DispatchResult r = backend->dispatch(k, mem);
            CHECK(r.ok);
            if (!r.ok) {
                std::fprintf(stderr, "test_sim_backend: %s dispatch: %s\n",
                             c.name, r.fault.message.c_str());
                continue;
            }
            std::vector<uint8_t> out(128, 0);
            CHECK(mem.read(buf, out.data(), out.size(), &err));
            uint32_t bad = 0;
            for (uint32_t i = 0; i < 32; ++i) {
                const float x = values[i % 8];
                float got = 0.0f;
                std::memcpy(&got, out.data() + 4 * i, 4);
                float want = 0.0f;
                if (std::strcmp(c.name, "spec_const.spv") == 0) {
                    want = x * 3.0f + 1.25f;
                } else {
                    const float s = std::fmin(1.0f, std::fmax(0.0f, x));
                    const float c0 = x * s + s;
                    const float c1 = 1.0f * s + s;
                    const float c2 = -3.0f * s + s;
                    const float sat0 = std::fmin(1.0f, std::fmax(0.0f, c0));
                    want = sat0 + c1 * 0.5f + c2 * 0.25f;
                }
                if (got != want) ++bad;
            }
            CHECK(bad == 0);
            if (bad)
                std::fprintf(stderr, "test_sim_backend: %s: %u mismatches\n",
                             c.name, bad);
            std::printf("%s RTL: %llu cycles\n", c.name,
                        static_cast<unsigned long long>(r.cycles));
        }
    }

    // Atomics: the same 128-invocation atomic kernel on the RTL model.  The
    // RTL implements 32-bit ATOM (global) with all eight selectors, returns the
    // pre-update word and serialises each lane's RMW through the LSU.
    {
        std::vector<uint8_t> aspv;
        const std::string apath = std::string(AURORA_SPV_DIR) + "/atomic.spv";
        CHECK(read_file(apath.c_str(), &aspv));
        if (!aspv.empty()) {
            aurora::CompileResult acr =
                aurora::compile_spirv(aspv.data(), aspv.size(), opts);
            CHECK(acr.ok);
            if (!acr.ok) {
                std::fprintf(stderr, "test_sim_backend: atomic.spv: %s\n",
                             acr.error.c_str());
            } else {
                CHECK(acr.bindings.size() == 3);
                if (acr.bindings.size() == 3) {
                    aurora::Memory amem;
                    const uint64_t adata = amem.allocate(8192, 64, &err);
                    const uint64_t asdata = amem.allocate(8192, 64, &err);
                    const uint64_t aout = amem.allocate(8192, 64, &err);
                    CHECK(adata && asdata && aout);
                    std::vector<uint32_t> dw(2048, 0), sw(2048, 0),
                        ow(2048, 0);
                    dw[1] = 0xFFFFFFFFu;
                    dw[3] = 0xFFFFFFFFu;
                    dw[6] = 1000;
                    dw[7] = 11;
                    sw[0] = 0x7FFFFFFFu;
                    sw[1] = 0x80000000u;
                    CHECK(amem.write(adata, dw.data(), dw.size() * 4, &err));
                    CHECK(amem.write(asdata, sw.data(), sw.size() * 4, &err));
                    CHECK(amem.write(aout, ow.data(), ow.size() * 4, &err));

                    aurora::Kernel ak;
                    ak.name = "atomic";
                    ak.code = acr.code;
                    ak.entry_pc = acr.entry_pc[0];
                    ak.smem_bytes = acr.smem_bytes;
                    ak.num_gprs = acr.num_gprs;
                    ak.launch.grid[0] = 2;
                    ak.launch.grid[1] = 1;
                    ak.launch.grid[2] = 1;
                    ak.launch.block[0] = acr.local_size[0];
                    ak.launch.block[1] = 1;
                    ak.launch.block[2] = 1;
                    CHECK(acr.local_size[0] == 64);
                    ak.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                    put(&ak.constants, aurora::abi::HEADER_GRID,
                        ak.launch.grid[0]);
                    put(&ak.constants, aurora::abi::HEADER_GRID + 4, 1u);
                    put(&ak.constants, aurora::abi::HEADER_GRID + 8, 1u);
                    put(&ak.constants, aurora::abi::HEADER_BLOCK,
                        ak.launch.block[0]);
                    put(&ak.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                    put(&ak.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                    put(&ak.constants, aurora::abi::HEADER_SMEM,
                        ak.smem_bytes);
                    const uint64_t aaddrs[3] = {adata, asdata, aout};
                    for (size_t i = 0; i < 3; ++i) {
                        put(&ak.constants, acr.bindings[i].const_bank_offset,
                            aaddrs[i]);
                        const uint64_t range = 8192;
                        put(&ak.constants,
                            acr.bindings[i].const_bank_offset + 8, range);
                    }
                    aurora::DispatchResult ar = backend->dispatch(ak, amem);
                    CHECK(ar.ok);
                    if (!ar.ok) {
                        std::fprintf(stderr,
                                     "test_sim_backend: atomic dispatch: %s\n",
                                     ar.fault.message.c_str());
                    } else {
                        CHECK(amem.read(adata, dw.data(), dw.size() * 4, &err));
                        CHECK(amem.read(asdata, sw.data(), sw.size() * 4, &err));
                        CHECK(amem.read(aout, ow.data(), ow.size() * 4, &err));
                        CHECK(dw[0] == 128u);
                        CHECK(dw[1] == 1u);
                        CHECK(dw[2] == 128u);
                        CHECK(dw[3] == 0xFFFFFF00u);
                        CHECK(dw[4] == 0xFFu);
                        CHECK(dw[5] == 0u);
                        CHECK(dw[6] < 128u);
                        CHECK(dw[7] == 22u);
                        CHECK(dw[8] == 64u);
                        uint32_t add_bad = 0, cas11 = 0, cas22 = 0,
                                 exch_init = 0;
                        std::vector<uint32_t> add_old(ow.begin(),
                                                      ow.begin() + 128);
                        std::sort(add_old.begin(), add_old.end());
                        for (uint32_t i = 0; i < 128; ++i)
                            if (add_old[i] != i) ++add_bad;
                        for (uint32_t i = 896; i < 1024; ++i) {
                            if (ow[i] == 11u) ++cas11;
                            if (ow[i] == 22u) ++cas22;
                        }
                        for (uint32_t i = 768; i < 896; ++i)
                            if (ow[i] == 1000u) ++exch_init;
                        CHECK(add_bad == 0);
                        CHECK(cas11 == 1u);
                        CHECK(cas22 == 127u);
                        CHECK(exch_init == 1u);
                        CHECK(sw[0] == 1);
                        CHECK(sw[1] == 128);
                        CHECK(sw[2] == 0xFFFFFF80u);
                        std::vector<uint32_t> shared_old(ow.begin() + 1408,
                                                         ow.begin() + 1536);
                        std::sort(shared_old.begin(), shared_old.end());
                        uint32_t shared_bad = 0;
                        for (uint32_t i = 0; i < 128; ++i)
                            if (shared_old[i] != i / 2) ++shared_bad;
                        CHECK(shared_bad == 0);
                        std::printf("atomic RTL: 2x64 threads, %llu cycles\n",
                                    static_cast<unsigned long long>(
                                        ar.cycles));
                    }
                }
            }
        }
    }

    // Bounded 64-bit global atomics (G2.9): ATOM.ADD/EXCH/CAS.U64 and
    // RED.ADD/EXCH.U64 run through SIMTCore -> L1D -> L2 -> backing RMW with
    // little-endian word-pair semantics and exact old-value returns.
    {
        std::vector<uint8_t> aspv64;
        const std::string apath64 =
            std::string(AURORA_SPV_DIR) + "/atomic64.spv";
        CHECK(read_file(apath64.c_str(), &aspv64));
        if (!aspv64.empty()) {
            aurora::CompileResult acr64 =
                aurora::compile_spirv(aspv64.data(), aspv64.size(), opts);
            CHECK(acr64.ok);
            if (!acr64.ok) {
                std::fprintf(stderr, "test_sim_backend: atomic64.spv: %s\n",
                             acr64.error.c_str());
            } else {
                CHECK(acr64.bindings.size() == 2);
                aurora::Memory amem64;
                const uint64_t b64 = amem64.allocate(4096, 64, &err);
                const uint64_t o64 = amem64.allocate(4096, 64, &err);
                CHECK(b64 && o64);
                if (b64 && o64 && acr64.bindings.size() == 2) {
                    std::vector<uint8_t> bi(4096, 0), bo(4096, 0);
                    const uint64_t sentinel = 0xFEDCBA9876543210ull;
                    const uint64_t five = 5;
                    std::memcpy(bi.data() + 8, &sentinel, 8);
                    std::memcpy(bi.data() + 16, &five, 8);
                    CHECK(amem64.write(b64, bi.data(), bi.size(), &err));
                    CHECK(amem64.write(o64, bo.data(), bo.size(), &err));
                    aurora::Kernel ak64;
                    ak64.name = "atomic64";
                    ak64.code = acr64.code;
                    ak64.entry_pc = acr64.entry_pc[0];
                    ak64.smem_bytes = acr64.smem_bytes;
                    ak64.num_gprs = acr64.num_gprs;
                    ak64.launch.grid[0] = 1;
                    ak64.launch.grid[1] = 1;
                    ak64.launch.grid[2] = 1;
                    ak64.launch.block[0] = acr64.local_size[0];
                    ak64.launch.block[1] = 1;
                    ak64.launch.block[2] = 1;
                    CHECK(acr64.local_size[0] == 32u);
                    ak64.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                    put(&ak64.constants, aurora::abi::HEADER_GRID, 1u);
                    put(&ak64.constants, aurora::abi::HEADER_GRID + 4, 1u);
                    put(&ak64.constants, aurora::abi::HEADER_GRID + 8, 1u);
                    put(&ak64.constants, aurora::abi::HEADER_BLOCK, 32u);
                    put(&ak64.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                    put(&ak64.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                    put(&ak64.constants, aurora::abi::HEADER_SMEM,
                        ak64.smem_bytes);
                    const uint64_t abases[2] = {b64, o64};
                    for (size_t i = 0; i < 2; ++i) {
                        put(&ak64.constants,
                            acr64.bindings[i].const_bank_offset, abases[i]);
                        const uint64_t range = 4096;
                        put(&ak64.constants,
                            acr64.bindings[i].const_bank_offset + 8, range);
                    }
                    aurora::DispatchResult ar64 =
                        backend->dispatch(ak64, amem64);
                    CHECK(ar64.ok);
                    if (!ar64.ok) {
                        std::fprintf(stderr,
                                     "test_sim_backend: atomic64 dispatch: "
                                     "%s\n", ar64.fault.message.c_str());
                    } else {
                        CHECK(amem64.read(b64, bi.data(), bi.size(), &err));
                        CHECK(amem64.read(o64, bo.data(), bo.size(), &err));
                        auto r64 = [](const std::vector<uint8_t>& v,
                                      size_t off) -> uint64_t {
                            uint64_t x = 0;
                            std::memcpy(&x, v.data() + off, 8);
                            return x;
                        };
                        CHECK(r64(bi, 0) == 528ull);
                        CHECK(r64(bi, 8) == 0x11Full);
                        CHECK(r64(bi, 16) == 0x1000ull);
                        uint32_t bad = 0;
                        for (uint32_t i = 0; i < 32; ++i) {
                            const uint64_t want_add =
                                static_cast<uint64_t>(i) * (i + 1u) / 2u;
                            const uint64_t want_exch =
                                i == 0 ? sentinel : (0x100ull + i - 1u);
                            const uint64_t want_cas =
                                i == 0 ? 5ull : 0x1000ull;
                            if (r64(bo, 8 * i) != want_add) ++bad;
                            if (r64(bo, 8 * (32 + i)) != want_exch) ++bad;
                            if (r64(bo, 8 * (64 + i)) != want_cas) ++bad;
                        }
                        CHECK(bad == 0);
                        std::printf("atomic64 RTL: 1x32 threads, %llu cycles, "
                                    "%u old-value mismatches\n",
                                    static_cast<unsigned long long>(
                                        ar64.cycles), bad);
                    }
                }
            }
        }
    }

    // Bounded 64-bit shared-memory compiler lowering (G2.9): dynamic-index
    // STS.64/LDS.64 with divergence/barrier executes on the RTL model.
    {
        std::vector<uint8_t> shspv;
        const std::string shpath =
            std::string(AURORA_SPV_DIR) + "/int64_shared.spv";
        CHECK(read_file(shpath.c_str(), &shspv));
        if (!shspv.empty()) {
            aurora::CompileResult shcr =
                aurora::compile_spirv(shspv.data(), shspv.size(), opts);
            CHECK(shcr.ok);
            if (!shcr.ok) {
                std::fprintf(stderr, "test_sim_backend: int64_shared.spv: "
                                     "%s\n", shcr.error.c_str());
            } else {
                CHECK(shcr.bindings.size() == 2);
                aurora::Memory shmem;
                const uint64_t sin = shmem.allocate(256, 64, &err);
                const uint64_t sout = shmem.allocate(256, 64, &err);
                CHECK(sin && sout);
                if (sin && sout && shcr.bindings.size() == 2) {
                    std::vector<uint8_t> hi(256, 0), ho(256, 0);
                    uint64_t in64[32];
                    for (uint32_t i = 0; i < 32; ++i) {
                        in64[i] = (0x9E3779B97F4A7C15ull * (i + 1)) ^
                                  (static_cast<uint64_t>(i) << 29);
                        std::memcpy(hi.data() + 8 * i, &in64[i], 8);
                    }
                    CHECK(shmem.write(sin, hi.data(), hi.size(), &err));
                    CHECK(shmem.write(sout, ho.data(), ho.size(), &err));
                    aurora::Kernel shk;
                    shk.name = "int64_shared";
                    shk.code = shcr.code;
                    shk.entry_pc = shcr.entry_pc[0];
                    shk.smem_bytes = shcr.smem_bytes;
                    shk.num_gprs = shcr.num_gprs;
                    shk.launch.grid[0] = 1;
                    shk.launch.grid[1] = 1;
                    shk.launch.grid[2] = 1;
                    shk.launch.block[0] = shcr.local_size[0];
                    shk.launch.block[1] = 1;
                    shk.launch.block[2] = 1;
                    CHECK(shcr.local_size[0] == 32u);
                    shk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                    put(&shk.constants, aurora::abi::HEADER_GRID, 1u);
                    put(&shk.constants, aurora::abi::HEADER_GRID + 4, 1u);
                    put(&shk.constants, aurora::abi::HEADER_GRID + 8, 1u);
                    put(&shk.constants, aurora::abi::HEADER_BLOCK, 32u);
                    put(&shk.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                    put(&shk.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                    put(&shk.constants, aurora::abi::HEADER_SMEM,
                        shk.smem_bytes);
                    const uint64_t shbases[2] = {sin, sout};
                    for (size_t i = 0; i < 2; ++i) {
                        put(&shk.constants,
                            shcr.bindings[i].const_bank_offset, shbases[i]);
                        const uint64_t range = 256;
                        put(&shk.constants,
                            shcr.bindings[i].const_bank_offset + 8, range);
                    }
                    aurora::DispatchResult shr =
                        backend->dispatch(shk, shmem);
                    CHECK(shr.ok);
                    if (!shr.ok) {
                        std::fprintf(stderr,
                                     "test_sim_backend: int64_shared dispatch:"
                                     " %s\n", shr.fault.message.c_str());
                    } else {
                        CHECK(shmem.read(sout, ho.data(), ho.size(), &err));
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
                        CHECK(sbad == 0);
                        std::printf("int64_shared RTL: 1x32 threads, %llu "
                                    "cycles, %u mismatches (smem=%u B)\n",
                                    static_cast<unsigned long long>(
                                        shr.cycles), sbad, shk.smem_bytes);
                    }
                }
            }
        }
    }

    // All-selector 64-bit global/shared atomics (G2.9 continuation):
    // atomic64_breadth.spv exercises every selector, signed .S64 MIN/MAX,
    // shared ATOMS and shared 32-lane contention on the RTL model.
    {
        std::vector<uint8_t> bspv;
        const std::string bpath =
            std::string(AURORA_SPV_DIR) + "/atomic64_breadth.spv";
        CHECK(read_file(bpath.c_str(), &bspv));
        if (!bspv.empty()) {
            aurora::CompileResult bcr =
                aurora::compile_spirv(bspv.data(), bspv.size(), opts);
            CHECK(bcr.ok);
            if (!bcr.ok) {
                std::fprintf(stderr, "test_sim_backend: atomic64_breadth: %s\n",
                             bcr.error.c_str());
            } else {
                CHECK(bcr.bindings.size() == 4);
                aurora::Memory bmem;
                const uint64_t bb = bmem.allocate(4096, 64, &err);
                const uint64_t sb = bmem.allocate(4096, 64, &err);
                const uint64_t ob = bmem.allocate(8192, 64, &err);
                const uint64_t oi = bmem.allocate(4096, 64, &err);
                CHECK(bb && sb && ob && oi);
                if (bb && sb && ob && oi && bcr.bindings.size() == 4) {
                    std::vector<uint8_t> vb(4096, 0), vs(4096, 0),
                        vo(8192, 0), voi(4096, 0);
                    auto put_at = [](std::vector<uint8_t>& v, size_t index,
                                     uint64_t x) {
                        std::memcpy(v.data() + 8 * index, &x, 8);
                    };
                    auto get_at = [](const std::vector<uint8_t>& v,
                                     size_t index) {
                        uint64_t x = 0;
                        std::memcpy(&x, v.data() + 8 * index, 8);
                        return x;
                    };
                    const uint64_t mask_lo =
                        (0xFFFF0000ull << 32) | 0xFFFFFFFFull;
                    const uint64_t op_and =
                        (0x00FF00FFull << 32) | 0x00FF00FFull;
                    const uint64_t op_or_hi = 0x80000000ull << 32;
                    const uint64_t op_xor =
                        (0xFFFF0000ull << 32) | 0xFFFF0000ull;
                    const uint64_t exch_mid = 0xFEDCBA98ull << 32;
                    const uint64_t new_cas = 0x200000000ull;
                    const uint64_t xor_base =
                        (0xAAAA5555ull << 32) | 0xAAAA5555ull;
                    const uint64_t one_hi = 1ull << 32;
                    for (uint32_t i = 0; i < 32; ++i) {
                        const uint64_t u = i;
                        put_at(vb, 0 * 32 + i, u * 10);
                        put_at(vb, 1 * 32 + i, u + 100);
                        put_at(vb, 2 * 32 + i, u + 100);
                        put_at(vb, 3 * 32 + i, mask_lo ^ u);
                        put_at(vb, 4 * 32 + i, one_hi + u);
                        put_at(vb, 5 * 32 + i, xor_base ^ u);
                        put_at(vb, 6 * 32 + i,
                               (0x12345678ull << 32) | u);
                        put_at(vb, 7 * 32 + i, one_hi + u);
                        const int64_t sv = static_cast<int64_t>(i);
                        put_at(vs, 0 * 32 + i,
                               static_cast<uint64_t>(sv - 100));
                        put_at(vs, 1 * 32 + i,
                               static_cast<uint64_t>(sv - 100));
                    }
                    CHECK(bmem.write(bb, vb.data(), vb.size(), &err) &&
                              bmem.write(sb, vs.data(), vs.size(), &err) &&
                              bmem.write(ob, vo.data(), vo.size(), &err) &&
                              bmem.write(oi, voi.data(), voi.size(), &err));
                    aurora::Kernel bk;
                    bk.name = "atomic64_breadth";
                    bk.code = bcr.code;
                    bk.entry_pc = bcr.entry_pc[0];
                    bk.smem_bytes = bcr.smem_bytes;
                    bk.num_gprs = bcr.num_gprs;
                    bk.launch.grid[0] = 1;
                    bk.launch.grid[1] = 1;
                    bk.launch.grid[2] = 1;
                    bk.launch.block[0] = bcr.local_size[0];
                    bk.launch.block[1] = 1;
                    bk.launch.block[2] = 1;
                    bk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                    put(&bk.constants, aurora::abi::HEADER_GRID, 1u);
                    put(&bk.constants, aurora::abi::HEADER_GRID + 4, 1u);
                    put(&bk.constants, aurora::abi::HEADER_GRID + 8, 1u);
                    put(&bk.constants, aurora::abi::HEADER_BLOCK, 32u);
                    put(&bk.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                    put(&bk.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                    put(&bk.constants, aurora::abi::HEADER_SMEM,
                        bk.smem_bytes);
                    const uint64_t baddrs[4] = {bb, sb, ob, oi};
                    const uint64_t branges[4] = {4096, 4096, 8192, 4096};
                    for (size_t i = 0; i < 4; ++i) {
                        put(&bk.constants,
                            bcr.bindings[i].const_bank_offset, baddrs[i]);
                        put(&bk.constants,
                            bcr.bindings[i].const_bank_offset + 8,
                            branges[i]);
                    }
                    aurora::DispatchResult br =
                        backend->dispatch(bk, bmem);
                    CHECK(br.ok);
                    if (!br.ok) {
                        std::fprintf(stderr,
                                     "test_sim_backend: atomic64_breadth: %s\n",
                                     br.fault.message.c_str());
                    } else {
                        CHECK(bmem.read(bb, vb.data(), vb.size(), &err) &&
                                  bmem.read(sb, vs.data(), vs.size(), &err) &&
                                  bmem.read(ob, vo.data(), vo.size(), &err) &&
                                  bmem.read(oi, voi.data(), voi.size(), &err));
                        uint32_t bad = 0;
                        auto chk = [&](size_t index, uint64_t want) {
                            if (get_at(vo, index) != want) ++bad;
                        };
                        auto chks = [&](size_t index, int64_t want) {
                            if (get_at(voi, index) !=
                                static_cast<uint64_t>(want))
                                ++bad;
                        };
                        uint64_t old_cont[32] = {};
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
                            const uint64_t exch_old =
                                (0x12345678ull << 32) | u;
                            const uint64_t exch_new = exch_mid | (u + 7);
                            const uint64_t cas_old = one_hi + u;
                            const uint64_t cas_new = new_cas | u;
                            const uint64_t cas_final =
                                (i & 1u) ? cas_old : cas_new;
                            const uint64_t old[8] = {
                                add_old, min_old, max_old, and_old,
                                or_old, xor_old, exch_old, cas_old};
                            const uint64_t fin[8] = {
                                add_final, min_final, max_final, and_final,
                                or_final, xor_final, exch_new, cas_final};
                            const int64_t smin_old =
                                static_cast<int64_t>(i) - 100;
                            const int64_t smin_op =
                                static_cast<int64_t>(i) + 50;
                            const int64_t smin_final =
                                std::min(smin_old, smin_op);
                            const int64_t smax_old =
                                static_cast<int64_t>(i) - 100;
                            const int64_t smax_final =
                                static_cast<int64_t>(i) + 40;
                            for (uint32_t g = 0; g < 8; ++g) {
                                chk(g * 32 + i, old[g]);
                                chk((8 + g) * 32 + i, old[g]);
                                chk((16 + g) * 32 + i, fin[g]);
                                if (get_at(vb, g * 32 + i) != fin[g])
                                    ++bad;
                            }
                            chks(i, smin_old);
                            chks(32 + i, smax_old);
                            chks(64 + i, smin_old);
                            chks(96 + i, smax_old);
                            chks(128 + i, smin_final);
                            chks(160 + i, smax_final);
                            if (get_at(vs, i) !=
                                static_cast<uint64_t>(smin_final))
                                ++bad;
                            if (get_at(vs, 32 + i) !=
                                static_cast<uint64_t>(smax_final))
                                ++bad;
                            old_cont[i] = get_at(vo, 24 * 32 + i);
                        }
                        std::sort(old_cont, old_cont + 32);
                        for (uint32_t i = 0; i < 32; ++i)
                            if (old_cont[i] != i) ++bad;
                        if (get_at(vo, 24 * 32 + 32) != 32) ++bad;
                        CHECK(bad == 0);
                        std::printf("atomic64_breadth RTL: 1x32 threads, "
                                    "%llu cycles, %u mismatches (smem=%u B)\n",
                                    static_cast<unsigned long long>(
                                        br.cycles), bad, bk.smem_bytes);
                    }
                }
            }
        }
    }

    // Storage images: the same RGBA8 imageLoad/imageStore kernel on the RTL
    // model.  The AISA memory path expresses the access (LDG/STG + LDC
    // descriptor fields), so no host fallback is involved.
    {
        std::vector<uint8_t> spv;
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/storage_image_rtl.spv";
        CHECK(read_file(path.c_str(), &spv));
        if (!spv.empty()) {
            aurora::CompileResult scr =
                aurora::compile_spirv(spv.data(), spv.size(), opts);
            CHECK(scr.ok);
            if (!scr.ok) {
                std::fprintf(stderr, "test_sim_backend: storage_image.spv: %s\n",
                             scr.error.c_str());
            } else {
                CHECK(scr.bindings.size() == 2);
                CHECK(scr.bindings[0].kind ==
                      aurora::BindingSlot::Kind::StorageImage);
                CHECK(scr.bindings[1].kind ==
                      aurora::BindingSlot::Kind::StorageImage);
                if (scr.bindings.size() == 2) {
                    constexpr uint32_t kW = 8, kH = 8;
                    constexpr size_t kBytes = kW * kH * 4;
                    aurora::Memory smem;
                    const uint64_t ssrc = smem.allocate(kBytes, 16, &err);
                    const uint64_t sdst = smem.allocate(kBytes, 16, &err);
                    CHECK(ssrc && sdst);
                    if (ssrc && sdst) {
                        std::vector<uint8_t> pattern(kBytes), dst0(kBytes, 0);
                        for (size_t i = 0; i < kBytes; ++i)
                            pattern[i] =
                                static_cast<uint8_t>((i * 29 + 7) & 0xFF);
                        CHECK(smem.write(ssrc, pattern.data(), kBytes, &err));
                        CHECK(smem.write(sdst, dst0.data(), kBytes, &err));
                        aurora::Kernel sk;
                        sk.name = "storage_image";
                        sk.code = scr.code;
                        sk.entry_pc = scr.entry_pc[0];
                        sk.smem_bytes = scr.smem_bytes;
                        sk.num_gprs = scr.num_gprs;
                        sk.launch.grid[0] = 1;
                        sk.launch.grid[1] = 1;
                        sk.launch.grid[2] = 1;
                        sk.launch.block[0] = scr.local_size[0];
                        sk.launch.block[1] = scr.local_size[1];
                        sk.launch.block[2] = scr.local_size[2];
                        CHECK(scr.local_size[0] == 64u);
                        CHECK(scr.local_size[1] == 1u);
                        sk.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
                        put(&sk.constants, aurora::abi::HEADER_GRID,
                            sk.launch.grid[0]);
                        put(&sk.constants, aurora::abi::HEADER_GRID + 4, 1u);
                        put(&sk.constants, aurora::abi::HEADER_GRID + 8, 1u);
                        put(&sk.constants, aurora::abi::HEADER_BLOCK,
                            sk.launch.block[0]);
                        put(&sk.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
                        put(&sk.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
                        put(&sk.constants, aurora::abi::HEADER_SMEM,
                            sk.smem_bytes);
                        const uint64_t sbases[2] = {ssrc, sdst};
                        for (size_t i = 0; i < 2; ++i) {
                            const aurora::BindingSlot& b = scr.bindings[i];
                            put(&sk.constants, b.const_bank_offset, sbases[i]);
                            const uint64_t range = kBytes;
                            put(&sk.constants, b.const_bank_offset + 8, range);
                            const uint32_t d =
                                aurora::abi::storage_image_descriptor_offset(
                                    b.const_bank_offset);
                            put(&sk.constants,
                                d + aurora::abi::STORAGE_IMAGE_BASE,
                                sbases[i]);
                            put(&sk.constants,
                                d + aurora::abi::STORAGE_IMAGE_WIDTH, kW);
                            put(&sk.constants,
                                d + aurora::abi::STORAGE_IMAGE_HEIGHT, kH);
                            put(&sk.constants,
                                d + aurora::abi::STORAGE_IMAGE_ROW_PITCH,
                                kW * 4u);
                        }
                        aurora::DispatchResult sr =
                            backend->dispatch(sk, smem);
                        CHECK(sr.ok);
                        if (sr.ok) {
                            std::vector<uint8_t> out(kBytes);
                            CHECK(smem.read(sdst, out.data(), kBytes, &err));
                            CHECK(out == pattern);
                            std::printf(
                                "storage image RTL: 8x8 RGBA8 copy, %llu "
                                "cycles\n",
                                static_cast<unsigned long long>(sr.cycles));
                        } else {
                            std::fprintf(stderr,
                                         "test_sim_backend: storage image "
                                         "dispatch: %s\n",
                                         sr.fault.message.c_str());
                        }
                    }
                }
            }
        }
    }

    // SPIR-V subgroup lowering on the RTL model: compile the same wave32
    // kernels as the host test with the RTL narrow-address subset, execute on
    // both SimBackend and RefBackend, and require byte-identical output words.
    {
        struct SubgroupCase {
            const char* name;
            uint32_t block;
            size_t words;
            int input_kind;  // 0 zero, 1 int pattern, 2 float pattern, 3 lane values
        } cases[] = {
            {"subgroup_vote.spv", 32, 4096, 0},
            {"subgroup_arith.spv", 32, 4096, 1},
            {"subgroup_float.spv", 32, 4096, 2},
            {"subgroup_shuffle.spv", 32, 4096, 3},
            {"subgroup_divergent.spv", 32, 4096, 0},
            {"subgroup_workgroup48.spv", 48, 2048, 0},
            {"subgroup_ext64.spv", 32, 2176, 4},
            {"subgroup_f16.spv", 32, 416, 5},
            {"subgroup_rotate.spv", 32, 1184, 6},
        };
        auto run_one = [&](aurora::AuroraBackend* be,
                           const aurora::CompileResult& cr,
                           const std::vector<uint32_t>& input, uint32_t block,
                           size_t words, std::vector<uint32_t>* out,
                           uint64_t* cycles, const char* label) -> bool {
            aurora::Memory mem;
            std::string lerr;
            const uint64_t buf = mem.allocate(words * 4, 16, &lerr);
            if (!buf) return false;
            std::vector<uint8_t> bytes(words * 4, 0);
            for (size_t i = 0; i < input.size() && (i + 1) * 4 <= bytes.size();
                 ++i)
                std::memcpy(bytes.data() + i * 4, &input[i], 4);
            if (!mem.write(buf, bytes.data(), bytes.size(), &lerr)) return false;
            aurora::Kernel k;
            k.name = label;
            k.code = cr.code;
            k.entry_pc = cr.entry_pc[0];
            k.smem_bytes = cr.smem_bytes;
            k.num_gprs = cr.num_gprs;
            k.launch.grid[0] = 1;
            k.launch.grid[1] = 1;
            k.launch.grid[2] = 1;
            k.launch.block[0] = block;
            k.launch.block[1] = 1;
            k.launch.block[2] = 1;
            k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
            put(&k.constants, aurora::abi::HEADER_GRID, 1u);
            put(&k.constants, aurora::abi::HEADER_GRID + 4, 1u);
            put(&k.constants, aurora::abi::HEADER_GRID + 8, 1u);
            put(&k.constants, aurora::abi::HEADER_BLOCK, block);
            put(&k.constants, aurora::abi::HEADER_BLOCK + 4, 1u);
            put(&k.constants, aurora::abi::HEADER_BLOCK + 8, 1u);
            put(&k.constants, aurora::abi::HEADER_SMEM, k.smem_bytes);
            CHECK(cr.bindings.size() == 1);
            if (cr.bindings.size() != 1) return false;
            put(&k.constants, cr.bindings[0].const_bank_offset, buf);
            const uint64_t range = words * 4;
            put(&k.constants, cr.bindings[0].const_bank_offset + 8, range);
            aurora::DispatchResult r = be->dispatch(k, mem);
            if (!r.ok) {
                std::fprintf(stderr, "test_sim_backend: subgroup %s: %s\n",
                             label, r.fault.message.c_str());
                return false;
            }
            if (cycles) *cycles = r.cycles;
            std::vector<uint8_t> got(words * 4, 0);
            if (!mem.read(buf, got.data(), got.size(), &lerr)) return false;
            out->assign(words, 0);
            for (size_t i = 0; i < words; ++i)
                std::memcpy(&(*out)[i], got.data() + i * 4, 4);
            return true;
        };
        auto ref = aurora::make_ref_backend();
        for (const SubgroupCase& c : cases) {
            std::vector<uint8_t> spv;
            const std::string path = std::string(AURORA_SPV_DIR) + "/" + c.name;
            CHECK(read_file(path.c_str(), &spv));
            if (spv.empty()) continue;
            aurora::CompileResult cr =
                aurora::compile_spirv(spv.data(), spv.size(), opts);
            CHECK(cr.ok);
            if (!cr.ok) {
                std::fprintf(stderr, "test_sim_backend: subgroup %s compile: %s\n",
                             c.name, cr.error.c_str());
                continue;
            }
            std::vector<uint32_t> input(c.words, 0);
            if (c.input_kind == 1) {
                for (int i = 0; i < 32; ++i) {
                    const int32_t v =
                        ((i % 5) - 2) * 37 + i * 3 + 1;
                    std::memcpy(&input[i], &v, 4);
                }
            } else if (c.input_kind == 2) {
                for (int i = 0; i < 32; ++i) {
                    const float f = static_cast<float>(i) * 0.25f - 2.0f;
                    std::memcpy(&input[i], &f, 4);
                }
            } else if (c.input_kind == 3) {
                for (uint32_t i = 0; i < 32; ++i) input[i] = 1000u + 7u * i;
            } else if (c.input_kind == 4) {
                for (int l = 0; l < 32; ++l) {
                    const int64_t sv =
                        static_cast<int64_t>(l - 16) * 0x100000001ll +
                        static_cast<int64_t>(l * 3 - 40);
                    const uint64_t uv =
                        0x8000000000000000ull +
                        static_cast<uint64_t>(l) * 0x100000003ull +
                        static_cast<uint64_t>(l * 7);
                    std::memcpy(reinterpret_cast<uint8_t*>(input.data()) +
                                    8192 + 8 * l,
                                &sv, 8);
                    std::memcpy(reinterpret_cast<uint8_t*>(input.data()) +
                                    8448 + 8 * l,
                                &uv, 8);
                }
            } else if (c.input_kind == 5) {
                auto half_bits = [](float v) -> uint16_t {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &v, 4);
                    const uint32_t sign = (bits >> 16) & 0x8000u;
                    const int32_t exp =
                        static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
                    uint32_t mant = bits & 0x7FFFFFu;
                    if (exp > 15)
                        return static_cast<uint16_t>(sign | 0x7C00u);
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
                        if (hm == 0x400u)
                            return static_cast<uint16_t>(sign | 0x7C00u);
                    }
                    return static_cast<uint16_t>(
                        sign | ((exp + 15) << 10) | hm);
                };
                for (int l = 0; l < 32; ++l) {
                    const float fv =
                        0.5f + 0.0625f * static_cast<float>(l % 4) -
                        0.25f * static_cast<float>((l >> 2) % 2);
                    const uint16_t h = half_bits(fv);
                    std::memcpy(reinterpret_cast<uint8_t*>(input.data()) +
                                    1600 + 2 * l,
                                &h, 2);
                }
            } else if (c.input_kind == 6) {
                auto half_bits = [](float v) -> uint16_t {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &v, 4);
                    const uint32_t sign = (bits >> 16) & 0x8000u;
                    const int32_t exp =
                        static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
                    uint32_t mant = bits & 0x7FFFFFu;
                    if (exp > 15)
                        return static_cast<uint16_t>(sign | 0x7C00u);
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
                        if (hm == 0x400u)
                            return static_cast<uint16_t>(sign | 0x7C00u);
                    }
                    return static_cast<uint16_t>(
                        sign | ((exp + 15) << 10) | hm);
                };
                uint8_t* raw = reinterpret_cast<uint8_t*>(input.data());
                for (int l = 0; l < 32; ++l) {
                    const int64_t sv =
                        static_cast<int64_t>(l - 16) * 0x100000001ll +
                        static_cast<int64_t>(l * 3 - 40);
                    const uint64_t uv =
                        0x8000000000000000ull +
                        static_cast<uint64_t>(l) * 0x100000003ull +
                        static_cast<uint64_t>(l * 7);
                    const int16_t s16v =
                        static_cast<int16_t>(l * 37 - 500);
                    const uint16_t u16v =
                        static_cast<uint16_t>(l * 100u + 1u);
                    const int8_t s8v = static_cast<int8_t>(l * 7 - 100);
                    const uint8_t u8v = static_cast<uint8_t>(l * 5u + 3u);
                    const float fv =
                        0.5f + 0.0625f * static_cast<float>(l % 4) -
                        0.25f * static_cast<float>((l >> 2) % 2);
                    const uint16_t hv = half_bits(fv);
                    std::memcpy(raw + 3968 + 8 * l, &sv, 8);
                    std::memcpy(raw + 4224 + 8 * l, &uv, 8);
                    std::memcpy(raw + 4480 + 2 * l, &s16v, 2);
                    std::memcpy(raw + 4544 + 2 * l, &u16v, 2);
                    std::memcpy(raw + 4608 + l, &s8v, 1);
                    std::memcpy(raw + 4640 + l, &u8v, 1);
                    std::memcpy(raw + 4672 + 2 * l, &hv, 2);
                }
            }
            std::vector<uint32_t> rtl, cpu;
            uint64_t cycles = 0, ref_cycles = 0;
            const bool rtl_ok = run_one(backend.get(), cr, input, c.block,
                                        c.words, &rtl, &cycles, c.name);
            CHECK(rtl_ok);
            const bool ref_ok = run_one(ref.get(), cr, input, c.block,
                                        c.words, &cpu, &ref_cycles, c.name);
            CHECK(ref_ok);
            if (!rtl_ok || !ref_ok) continue;
            uint32_t bad = 0;
            for (size_t i = 0; i < c.words; ++i)
                if (rtl[i] != cpu[i]) {
                    if (bad < 8)
                        std::fprintf(stderr,
                                     "test_sim_backend: subgroup %s word %zu: "
                                     "RTL %#x Ref %#x\n",
                                     c.name, i, rtl[i], cpu[i]);
                    ++bad;
                }
            CHECK(bad == 0);
            if (bad == 0)
                std::printf("subgroup RTL %s: %llu cycles, %zu words, "
                            "RefBackend byte-identical\n",
                            c.name,
                            static_cast<unsigned long long>(cycles), c.words);
        }
    }

    run_i64_breadth_rtl(backend.get(), opts, &err);
    run_int16_rtl(backend.get(), opts, &err);
    run_glsl_ops_rtl(backend.get(), opts, &err);
    run_shader_feature_rtl(backend.get(), opts, &err);

    if (failures) {
        std::fprintf(stderr, "test_sim_backend: FAIL (%d/%d checks)\n",
                     failures, checks);
        return 1;
    }
    std::printf("test_sim_backend: PASS (%d checks, %u workgroups, "
                "%llu cycles, %d/%u elements)\n",
                checks, r.workgroups,
                static_cast<unsigned long long>(r.cycles), kN, kN);
    return 0;
}
