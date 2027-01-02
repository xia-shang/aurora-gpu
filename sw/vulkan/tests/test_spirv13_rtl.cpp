// Host RefBackend vs RTL SimBackend execution of the SPIR-V 1.3/1.4
// constructs added in this slice: OpCopyLogical (SPIR-V 1.4) and BuiltIn
// DeviceIndex (SPV_KHR_device_group).  Skips (77) when aurora_sim is absent.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "aurora/aisa.hpp"
#include "aurora/backend.hpp"
#include "aurora/compiler.hpp"
#include "aurora/compiler_llvm.hpp"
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

bool run_kernel(aurora::AuroraBackend* backend,
                const aurora::CompileResult& cr, uint32_t* out_word) {
    if (!cr.ok || cr.bindings.size() != 1) return false;
    aurora::Memory mem;
    std::string err;
    const uint64_t buf = mem.allocate(64, 16, &err);
    if (!buf) return false;
    std::vector<uint8_t> zero(64, 0);
    if (!mem.write(buf, zero.data(), zero.size(), &err)) return false;
    aurora::Kernel k;
    k.name = "spirv13_rtl";
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = cr.local_size[0];
    k.launch.block[1] = cr.local_size[1];
    k.launch.block[2] = cr.local_size[2];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    auto put = [&](uint32_t off, const auto& v) {
        std::memcpy(k.constants.data() + off, &v, sizeof v);
    };
    put(aurora::abi::HEADER_GRID, k.launch.grid[0]);
    put(aurora::abi::HEADER_GRID + 4, k.launch.grid[1]);
    put(aurora::abi::HEADER_GRID + 8, k.launch.grid[2]);
    put(aurora::abi::HEADER_BLOCK, k.launch.block[0]);
    put(aurora::abi::HEADER_BLOCK + 4, k.launch.block[1]);
    put(aurora::abi::HEADER_BLOCK + 8, k.launch.block[2]);
    put(aurora::abi::HEADER_SMEM, k.smem_bytes);
    const aurora::BindingSlot& slot = cr.bindings[0];
    put(slot.const_bank_offset, buf);
    const uint64_t range = 64;
    put(slot.const_bank_offset + 8, range);
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "dispatch failed: %s\n", r.fault.message.c_str());
        return false;
    }
    std::vector<uint8_t> result(64, 0);
    if (!mem.read(buf, result.data(), result.size(), &err)) return false;
    std::memcpy(out_word, result.data(), 4);
    return true;
}

}  // namespace

int main() {
    std::string err;
    std::unique_ptr<aurora::AuroraBackend> sim = aurora::make_sim_backend(&err);
    if (!sim) {
        std::printf("test_spirv13_rtl: SKIP: %s\n", err.c_str());
        return 77;
    }
    auto ref = aurora::make_ref_backend();
    aurora::CompileOptions opts;
    opts.narrow_addresses = sim->requires_narrow_addresses();

    struct Case {
        const char* name;
        std::vector<uint8_t> blob;
        uint32_t expect;
    };
    std::vector<Case> cases;
    cases.push_back({"copy_logical",
                     aurora_spirv13_test::copy_logical_module(), 42u});
    cases.push_back({"device_index",
                     aurora_spirv13_test::device_index_module(), 0u});
    cases.push_back({"subgroup_uniform_control_flow",
                     aurora_spirv13_test::subgroup_uniform_control_flow_module(),
                     496u});
    cases.push_back({"maximal_reconvergence",
                     aurora_spirv13_test::maximal_reconvergence_module(),
                     5296u});
    cases.push_back({"shader_expect_assume",
                     aurora_spirv13_test::shader_expect_assume_module(),
                     7u});
    cases.push_back(
        {"shader_relaxed_extended_instruction",
         aurora_spirv13_test::shader_relaxed_extended_instruction_module(),
         7u});
    cases.push_back(
        {"shader_replicated_composites",
         aurora_spirv13_test::shader_replicated_composites_module(),
         291u});
    cases.push_back(
        {"shader_float_controls2",
         aurora_spirv13_test::shader_float_controls2_module(), 3u});
    cases.push_back({"workgroup_explicit_layout",
                     aurora_spirv13_test::workgroup_explicit_layout_module(),
                     11u});
    cases.push_back({"workgroup_explicit_layout_alias",
                     aurora_spirv13_test::workgroup_explicit_layout_alias_module(),
                     10u});
    for (const Case& c : cases) {
        aurora::CompileResult cr =
            aurora::compile_spirv(c.blob.data(), c.blob.size(), opts);
        CHECK(cr.ok, (std::string(c.name) + ": " + cr.error).c_str());
        if (!cr.ok) continue;
        uint32_t rtl = 0xFFFFFFFFu, cpu = 0xFFFFFFFFu;
        CHECK(run_kernel(sim.get(), cr, &rtl), "RTL dispatch");
        CHECK(run_kernel(ref.get(), cr, &cpu), "RefBackend dispatch");
        CHECK(rtl == cpu, "RTL and RefBackend results match");
        CHECK(rtl == c.expect, "result value matches expected");
        std::printf("spirv13 RTL %s: %u\n", c.name, rtl);
    }
    if (g_failures) {
        std::fprintf(stderr, "test_spirv13_rtl: FAIL (%d failures)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_spirv13_rtl: PASS\n");
    return 0;
}
