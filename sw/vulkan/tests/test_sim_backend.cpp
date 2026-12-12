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
