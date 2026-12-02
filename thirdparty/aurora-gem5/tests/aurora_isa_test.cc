/*
 * Standalone host harness for the AISA interpreter used by AuroraGPU.
 *
 * This is a development aid: it compiles aurora_isa.cc without gem5 and runs
 * the same code/data/gold files the gem5 arch gate embeds.  It catches ISA
 * semantic errors before a gem5 rebuild.
 *
 * Build and run from the repository root:
 *   g++ -std=c++20 -O2 -Ithirdparty/aurora-gem5/src \
 *       thirdparty/aurora-gem5/src/dev/aurora/aurora_isa.cc \
 *       thirdparty/aurora-gem5/tests/aurora_isa_test.cc -o build/gem5/aurora_isa_test
 *   for m in build/gem5/isa_debug/*.meta; do ...
 */
#include "dev/aurora/aurora_isa.hh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace
{

constexpr uint64_t kMemoryBytes = 0x80000;

class HostMemory : public aurora::GuestMem
{
  public:
    std::vector<uint8_t> bytes = std::vector<uint8_t>(kMemoryBytes, 0);

    bool read(uint64_t addr, unsigned size, void *data) override
    {
        if (!contains(addr, size))
            return false;
        std::memcpy(data, bytes.data() + addr, size);
        return true;
    }

    bool write(uint64_t addr, unsigned size, const void *data) override
    {
        if (!contains(addr, size))
            return false;
        std::memcpy(bytes.data() + addr, data, size);
        return true;
    }

    bool contains(uint64_t addr, unsigned size) const override
    {
        return size != 0 && addr + size <= bytes.size();
    }
};

std::vector<uint8_t>
readFile(const char *path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path);
        std::exit(2);
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

} // namespace

int
main(int argc, char **argv)
{
    if (argc != 10) {
        std::fprintf(stderr,
                     "usage: %s code data gold data_base gold_base grid block "
                     "data_bytes gold_bytes\n", argv[0]);
        return 2;
    }
    const std::vector<uint8_t> code = readFile(argv[1]);
    const std::vector<uint8_t> data = readFile(argv[2]);
    const std::vector<uint8_t> gold = readFile(argv[3]);
    const uint64_t dataBase = std::strtoull(argv[4], nullptr, 0);
    const uint64_t goldBase = std::strtoull(argv[5], nullptr, 0);
    const uint32_t grid = std::strtoul(argv[6], nullptr, 0);
    const uint32_t block = std::strtoul(argv[7], nullptr, 0);
    const size_t dataBytes = std::strtoull(argv[8], nullptr, 0);
    const size_t goldBytes = std::strtoull(argv[9], nullptr, 0);
    if (data.size() != dataBytes || gold.size() != goldBytes) {
        std::fprintf(stderr, "size mismatch\n");
        return 2;
    }

    HostMemory memory;
    std::memcpy(memory.bytes.data() + 0x40000, code.data(), code.size());
    std::memcpy(memory.bytes.data() + dataBase, data.data(), data.size());

    aurora::LaunchConfig cfg;
    cfg.codeAddr = 0x40000;
    cfg.codeSize = code.size();
    cfg.entry = 0;
    cfg.grid[0] = grid;
    cfg.block[0] = block;

    aurora::KernelOptions opt;
    opt.numCus = 4;
    opt.smemBytes = 32 * 1024;
    opt.constBytes = 64 * 1024;

    aurora::Kernel kernel(memory, cfg, opt);
    const aurora::KernelStats result = kernel.run();
    if (!result.ok) {
        std::fprintf(stderr, "FAIL core: %s\n", result.fault.str().c_str());
        return 1;
    }

    for (size_t i = 0; i < goldBytes; i++) {
        const uint8_t got = memory.bytes[goldBase + i];
        if (got != gold[i]) {
            std::fprintf(stderr,
                         "FAIL mismatch @0x%llx byte %zu: got 0x%02x want "
                         "0x%02x (word %zu)\n",
                         (unsigned long long)(goldBase + i), i, got, gold[i],
                         i / 4);
            const size_t first = (i / 4) >= 8 ? (i / 4) - 8 : 0;
            for (size_t w = first; w < first + 16 && 4 * w < goldBytes; w++) {
                uint32_t g, x;
                std::memcpy(&g, memory.bytes.data() + goldBase + 4 * w, 4);
                std::memcpy(&x, gold.data() + 4 * w, 4);
                std::fprintf(stderr, "  word[%zu] got=0x%08x want=0x%08x\n",
                             w, g, x);
            }
            return 1;
        }
    }
    std::printf("PASS %s (%s)\n", argv[1], result.summary().c_str());
    return 0;
}
