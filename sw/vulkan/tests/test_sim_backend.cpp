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

#include "aurora/backend.hpp"
#include "aurora/compiler.hpp"
#include "aurora/compiler_llvm.hpp"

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

}  // namespace

int main() {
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

    aurora::Kernel two_d = kernel;
    two_d.launch.grid[1] = 2;
    bad = backend->dispatch(two_d, memory);
    CHECK(!bad.ok);
    CHECK(bad.fault.message.find("1-D") != std::string::npos);

    // The default (64-bit addressing) compilation contains IMAD.WIDE, which the
    // RTL does not implement: reject it up front with a useful diagnostic
    // instead of letting the device fault.
    aurora::CompileOptions wide_opts;
    aurora::CompileResult wide = aurora::compile_spirv(spv.data(), spv.size(),
                                                       wide_opts);
    CHECK(wide.ok);
    aurora::Kernel wide_kernel = kernel;
    wide_kernel.code = wide.code;
    wide_kernel.entry_pc = wide.entry_pc[0];
    bad = backend->dispatch(wide_kernel, memory);
    CHECK(!bad.ok);
    CHECK(bad.fault.message.find("IMAD.WIDE") != std::string::npos);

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
                     {"switch.spv", 6 * 32 * 4, 6}};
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
