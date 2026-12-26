// Direct backend protected-memory enforcement test.
//
// Exercises the Vulkan 1.1 protected-memory access rules at the device memory
// operation boundary in both backends:
//   * RefBackend checks each shader memory access in Memory/check_protected_access;
//   * SimBackend programs the RTL top-level ProtectedMemory hardware range
//     table and filter (MMIO 0x2f00..0x2f3f) and checks the RTL fault count.
//
// A tiny raw AISA kernel copies one word from a descriptor-buffer source to a
// descriptor-buffer destination.  The protected-memory matrix covers:
//   unprotected op reading protected memory           -> fault
//   unprotected op writing protected memory           -> fault
//   unprotected op touching unprotected memory        -> success
//   protected op reading unprotected, writing protected -> success
//   protected op reading/writing protected            -> success
//   protected op writing unprotected                  -> fault
//   protected op reading unprotected + writing unprotected -> fault
//
// Exit 0 PASS, 1 FAIL, 77 SKIP (--rtl requested without a simulator).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "aurora/aisa.hpp"
#include "aurora/backend.hpp"

namespace {

int checks = 0;
int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++checks;                                                            \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         #cond);                                             \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

template <typename T>
void put(std::vector<uint8_t>* bank, uint32_t offset, const T& value) {
    std::memcpy(bank->data() + offset, &value, sizeof value);
}

aurora::Kernel make_copy_kernel(uint64_t src, uint64_t dst, bool write_dst,
                                bool protected_operation) {
    aurora::Kernel k;
    k.name = "protected_copy";
    k.code.push_back(aurora::aisa::make_ldc(10, 0x100).encode());
    k.code.push_back(aurora::aisa::make_ldc(11, 0x104).encode());
    k.code.push_back(aurora::aisa::make_ldg(4, 10, 0,
                                            aurora::aisa::TYP_U32).encode());
    if (write_dst) {
        k.code.push_back(aurora::aisa::make_ldc(12, 0x110).encode());
        k.code.push_back(aurora::aisa::make_ldc(13, 0x114).encode());
        k.code.push_back(aurora::aisa::make_stg(12, 4, 0,
                                                aurora::aisa::TYP_U32).encode());
    }
    k.code.push_back(aurora::aisa::make_exit().encode());
    k.entry_pc = 0;
    k.smem_bytes = 0;
    k.num_gprs = 32;
    k.launch.grid[0] = k.launch.grid[1] = k.launch.grid[2] = 1;
    k.launch.block[0] = k.launch.block[1] = k.launch.block[2] = 1;
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    put(&k.constants, aurora::abi::HEADER_GRID, uint32_t{1});
    put(&k.constants, aurora::abi::HEADER_GRID + 4, uint32_t{1});
    put(&k.constants, aurora::abi::HEADER_GRID + 8, uint32_t{1});
    put(&k.constants, aurora::abi::HEADER_BLOCK, uint32_t{1});
    put(&k.constants, aurora::abi::HEADER_BLOCK + 4, uint32_t{1});
    put(&k.constants, aurora::abi::HEADER_BLOCK + 8, uint32_t{1});
    put(&k.constants, aurora::abi::HEADER_SMEM, uint32_t{0});
    put(&k.constants, aurora::abi::DESCRIPTOR_TABLE + 0, src);
    put(&k.constants, aurora::abi::DESCRIPTOR_TABLE + 8, uint64_t{4096});
    put(&k.constants, aurora::abi::DESCRIPTOR_TABLE + 16, dst);
    put(&k.constants, aurora::abi::DESCRIPTOR_TABLE + 24, uint64_t{4096});
    k.protected_operation = protected_operation;
    return k;
}

bool run_case(aurora::AuroraBackend* backend, const char* backend_name,
              const char* name, uint64_t src, uint64_t dst, bool write_dst,
              bool protected_operation, bool expect_ok) {
    aurora::Memory mem;
    std::string err;
    const uint64_t p_src = mem.allocate(4096, 64, &err,
                                        true, false);   // protected source
    const uint64_t p_dst = mem.allocate(4096, 64, &err,
                                        true, false);   // protected dest
    const uint64_t u_src = mem.allocate(4096, 64, &err,
                                        false, false);  // unprotected src
    const uint64_t u_dst = mem.allocate(4096, 64, &err,
                                        false, false);  // unprotected dst
    CHECK(p_src && p_dst && u_src && u_dst);
    if (!p_src || !p_dst || !u_src || !u_dst) return false;
    auto region = [&](uint64_t which) -> uint64_t {
        if (which == 0) return p_src;
        if (which == 1) return p_dst;
        if (which == 2) return u_src;
        return u_dst;
    };
    const uint64_t s = region(src);
    const uint64_t d = region(dst);
    const uint32_t pattern = 0xA5C35A17u;
    const uint32_t prior = 0x11223344u;
    CHECK(mem.write(s, &pattern, sizeof pattern, &err));
    CHECK(mem.write(d, &prior, sizeof prior, &err));
    aurora::Kernel k = make_copy_kernel(s, d, write_dst, protected_operation);
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (expect_ok) {
        bool ok = r.ok;
        if (!ok)
            std::fprintf(stderr, "%s %s expected success: %s\n", backend_name,
                         name, r.fault.message.c_str());
        CHECK(ok);
        if (ok && write_dst) {
            uint32_t got = 0;
            CHECK(mem.read(d, &got, sizeof got, &err));
            if (got != pattern)
                std::fprintf(stderr, "%s %s dst=%08x want=%08x\n", backend_name,
                             name, got, pattern);
            CHECK(got == pattern);
        }
        if (ok)
            std::printf("%s protected %s: OK\n", backend_name, name);
        return ok;
    }
    bool failed_loudly = !r.ok &&
                         r.fault.code == aurora::FaultCode::ProtectedMemory;
    if (!failed_loudly)
        std::fprintf(stderr, "%s %s expected ProtectedMemory failure, got ok=%d "
                             "code=%u msg=%s\n",
                     backend_name, name, r.ok ? 1 : 0,
                     static_cast<unsigned>(r.fault.code),
                     r.fault.message.c_str());
    CHECK(failed_loudly);
    if (write_dst) {
        uint32_t got = 0;
        CHECK(mem.read(d, &got, sizeof got, &err));
        CHECK(got == prior);
    }
    return failed_loudly;
}

void run_matrix(aurora::AuroraBackend* backend, const char* name) {
    // src/dst: 0=protected source, 1=protected dest, 2=unprotected source,
    // 3=unprotected dest.
    // A blocked hardware load returns synthetic zero and does not stop the
    // kernel, so omit the follow-up store for this negative to keep the
    // test independent of whether an unrelated store after the fault runs.
    run_case(backend, name, "unprotected_read_protected",
             0, 3, false, false, false);
    run_case(backend, name, "unprotected_write_protected",
             2, 1, true, false, false);
    run_case(backend, name, "unprotected_unprotected",
             2, 3, true, false, true);
    run_case(backend, name, "protected_read_unprotected_write_protected",
             2, 1, true, true, true);
    run_case(backend, name, "protected_protected",
             0, 1, true, true, true);
    run_case(backend, name, "protected_write_unprotected",
             0, 3, true, true, false);
    run_case(backend, name, "protected_unprotected_write_unprotected",
             2, 3, true, true, false);
    run_case(backend, name, "protected_read_protected_only",
             0, 1, false, false, false);
}

}  // namespace

int main(int argc, char** argv) {
    bool want_rtl = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--rtl") == 0) want_rtl = true;

    std::unique_ptr<aurora::AuroraBackend> ref = aurora::make_ref_backend();
    CHECK(ref != nullptr);
    if (ref) run_matrix(ref.get(), "ref");

    if (want_rtl) {
        std::string err;
        std::unique_ptr<aurora::AuroraBackend> sim =
            aurora::make_sim_backend(&err);
        if (!sim) {
            std::printf("skip: simulator backend unavailable: %s\n",
                        err.c_str());
            return 77;
        }
        run_matrix(sim.get(), "rtl");
    }

    if (failures) {
        std::fprintf(stderr, "test_protected_memory_backend: FAIL (%d/%d)\n",
                     failures, checks);
        return 1;
    }
    std::printf("test_protected_memory_backend: PASS (%d checks%s)\n", checks,
                want_rtl ? ", RefBackend+RTL" : ", RefBackend");
    return 0;
}
