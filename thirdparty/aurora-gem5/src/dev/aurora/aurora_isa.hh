/*
 * Aurora AISA v1 functional interpreter used by the gem5 AuroraGPU SimObject.
 *
 * This file is deliberately independent of gem5 so the semantics can be
 * unit-tested against the Python reference emulator (sw/aurora_asm/emu.py).
 * The gem5 device supplies a GuestMem implementation that routes every read
 * and write through gem5's memory system.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef __DEV_AURORA_AURORA_ISA_HH__
#define __DEV_AURORA_AURORA_ISA_HH__

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aurora
{

constexpr uint32_t kLanes = 32;
constexpr uint32_t kMaxWarps = 4;      // AISA v1: at most 128 threads/workgroup
constexpr uint32_t kMaxRegs = 64;      // AISA v2: R0..R63 via v2-L fields
constexpr uint32_t kMaxUniform = 16;
constexpr uint32_t kMaxPreds = 8;
constexpr uint32_t kMaxMaskDepth = 8;  // AISA v2 reconvergence stack depth

// ISA capability descriptor (docs/16-aisa-v2.md §3.4, §8.3), mirrored by
// aurora_asm.isa.ISA_VERSION/ISA_FEATURES.
constexpr uint32_t kIsaVersion = 0x00020000;  // AISA v2.0
constexpr uint32_t kIsaFeatures = 0x000001ff;  // every implemented slice
constexpr uint32_t kIsaFeatureSubgroup = 1u << 8;

// AISA v2-L 128-bit word (docs/16-aisa-v2.md §7.4).
constexpr uint8_t kV2LClassEscape = 7;
constexpr uint8_t kV2LMarker = 0x3f;
constexpr uint8_t kV2LClassAlu = 0;
constexpr uint8_t kV2LClassMem = 2;
constexpr uint8_t kV2LClassVector = 9;
constexpr uint8_t kTyp128 = 7;

enum class FaultCode : uint8_t
{
    NONE = 0,
    ILLEGAL_INSTRUCTION = 1,
    MISALIGNED_ACCESS = 2,
    PAGE_FAULT = 3,
    DIVERGENT_BRANCH = 4,
    BARRIER_DEADLOCK = 5,
    TRAP = 6,
    WATCHDOG_TIMEOUT = 7,
};

const char *faultName(FaultCode code);

/** Device memory interface used by the interpreter. */
class GuestMem
{
  public:
    virtual ~GuestMem() = default;

    /** Read `size` bytes from a device physical address. */
    virtual bool read(uint64_t addr, unsigned size, void *data) = 0;

    /** Write `size` bytes to a device physical address. */
    virtual bool write(uint64_t addr, unsigned size, const void *data) = 0;

    /** Address range accepted by the device, used for diagnostics. */
    virtual bool contains(uint64_t addr, unsigned size) const = 0;
};

struct Fault
{
    FaultCode code = FaultCode::NONE;
    std::string message;
    int workgroup = -1;
    int warp = -1;
    int lane = -1;
    uint32_t pc = 0;
    uint32_t word = 0;

    std::string str() const;
};

struct LaunchConfig
{
    uint64_t codeAddr = 0;
    uint32_t codeSize = 0;
    uint64_t constAddr = 0;
    uint32_t constSize = 0;
    uint32_t entry = 0;
    uint32_t grid[3] = {1, 1, 1};
    uint32_t block[3] = {32, 1, 1};
    uint32_t smemBytes = 0;
    uint64_t argsAddr = 0;

    uint64_t totalWorkgroups() const;
    uint32_t totalThreads() const;
};

struct KernelOptions
{
    uint32_t numCus = 1;
    uint32_t warpsPerCu = 4;
    uint32_t lanes = kLanes;
    uint32_t maxSteps = 50000000;
    uint32_t smemBytes = 32 * 1024;
    uint32_t constBytes = 64 * 1024;
    /** Modeled issue cost of a warp instruction, in GPU cycles. */
    uint32_t issueCost = 1;
    /** Additional modeled cost for a global memory instruction. */
    uint32_t memCost = 24;
    /** Additional modeled cost for a shared-memory instruction. */
    uint32_t smemCost = 8;
    /** Additional modeled cost for an FP instruction. */
    uint32_t fpCost = 4;
    /** Additional modeled cost for a control-flow instruction. */
    uint32_t branchCost = 6;
    /** Additional modeled cost of BAR.SYNC. */
    uint32_t barrierCost = 20;
    /** Base for the S2R clock registers. */
    uint64_t clockBase = 0;
};

struct KernelStats
{
    bool ok = false;
    Fault fault;
    uint64_t workgroups = 0;
    uint64_t threads = 0;
    uint64_t instructions = 0;       // warp instructions
    uint64_t laneInstructions = 0;
    uint64_t cycles = 0;             // max modeled CU cycles
    uint64_t busyCycles = 0;         // sum over CUs
    uint64_t memReads = 0;
    uint64_t memWrites = 0;
    uint64_t memReadBytes = 0;
    uint64_t memWriteBytes = 0;
    uint64_t sharedOps = 0;

    std::string summary() const;
};

/** One AISA v2 reconvergence region (docs/16-aisa-v2.md §4.1). */
struct MaskRegion
{
    uint32_t reconvPc = 0;   // byte address of the region's BSYNC
    uint32_t savedMask = 0;  // active mask at BSSY
    uint32_t waitMask = 0;   // lanes parked at the region boundary
    // LIFO continuations (mask, pc) for paths that have not arrived yet.
    std::vector<std::pair<uint32_t, uint32_t>> pending;
};

/** One workgroup's warp state. */
struct Warp
{
    uint32_t warpId = 0;
    uint32_t laneBase = 0;
    uint32_t nlanes = 0;
    uint32_t mask = 0;
    uint32_t pc = 0;
    uint32_t vmcnt = 0;
    bool done = false;
    bool waiting = false;
    std::array<std::array<uint32_t, kMaxRegs>, kLanes> gpr{};
    std::array<uint8_t, kLanes> pred{};   // bit i = P[i]
    std::array<uint32_t, kMaxUniform> ur{};
    std::array<MaskRegion, kMaxMaskDepth> maskStack{};
    uint32_t maskDepth = 0;
    uint32_t exitedMask = 0;
};

class Kernel
{
  public:
    Kernel(GuestMem &mem, const LaunchConfig &config,
           const KernelOptions &options);

    KernelStats run();

  private:
    struct Inst
    {
        uint8_t cls;
        uint8_t op;        // 6-bit encoded opcode
        bool pe;
        bool pi;
        uint8_t pred;
        bool rdUni;
        uint8_t rd;
        bool raUni;
        uint8_t ra;
        bool rbUni;
        uint8_t rb;
        uint8_t rc;
        uint32_t imm18;
        uint8_t typ;
        bool sat;
        bool absA, negA, absB, negB;

        uint8_t opBase() const { return op & 0x1f; }
        bool immForm() const { return (op & 0x20) != 0; }
        int64_t simm18() const;
    };

    /** A decoded AISA v2-L 128-bit instruction. */
    struct LongInst
    {
        uint8_t vcls;
        uint8_t vop;
        uint8_t rd;
        uint8_t ra;
        uint8_t rb;
        uint8_t rc;
        uint8_t typ;
        uint32_t imm32;
        bool pe;
        bool pi;
        uint8_t pred;
        uint8_t scope;
        uint8_t round;
        uint8_t cacheop;
        uint8_t flags;
        uint8_t absneg;
        uint8_t aux;

        int64_t simm32() const;
    };

    static Inst decode(uint64_t word);
    static bool isLongWord(uint64_t lo);
    LongInst decodeLong(uint64_t lo, uint64_t hi);

    GuestMem &mem;
    LaunchConfig cfg;
    KernelOptions opt;

    std::array<uint64_t, 64> cuCycles{};
    std::unordered_map<uint32_t, uint64_t> codeCache;

    // Per-workgroup state.
    uint32_t wg = 0;
    std::vector<Warp> warps;
    std::vector<uint8_t> shared;
    std::unordered_map<uint32_t, uint32_t> arrived;  // warp -> 1
    std::unordered_map<uint32_t, uint32_t> waiting;  // warp -> resume PC
    uint32_t steps = 0;
    uint32_t exitCode = 0;

    KernelStats stats;
    std::vector<uint32_t> pcHistogram;

    // Fault context.
    int curWarp = -1;
    int curLane = -1;
    uint32_t curPc = 0;
    uint32_t curWord = 0;

    // Helpers.
    [[noreturn]] void fault(FaultCode code, const std::string &msg,
                            int lane = -1);
    uint64_t fetchWord(uint32_t pc);
    uint64_t constByte(uint32_t offset);
    uint64_t constLoad(uint64_t offset, unsigned size);
    bool guestRead(uint64_t addr, unsigned size, uint8_t *out);
    bool guestWrite(uint64_t addr, unsigned size, const uint8_t *in);

    uint64_t loadLE(uint64_t addr, unsigned size, bool signExtend);
    void storeLE(uint64_t addr, unsigned size, uint64_t value);
    void checkGlobal(uint64_t addr, unsigned size, const char *what);
    void checkShared(uint32_t addr, unsigned size, const char *what);

    Warp &warp() { return warps[curWarp]; }
    uint32_t readReg(int lane, uint32_t index, bool uniform);
    void writeReg(int lane, uint32_t index, uint32_t value,
                  bool uniform = false);
    uint64_t readPair(int lane, uint32_t index, bool uniform);
    void writePair(int lane, uint32_t index, uint64_t value,
                   bool uniform = false);
    bool getPred(int lane, uint32_t index);
    void setPred(int lane, uint32_t index, bool value);

    uint32_t execMask(const Inst &inst, bool predWriter);
    bool isPredWriter(const Inst &inst) const;
    bool isUniform(const Inst &inst) const;

    uint32_t special(int lane, uint32_t sr);
    uint64_t clock64() const;

    void checkRegionTarget(uint32_t target);
    void addWaiters(Warp &w, uint32_t lanes);
    void pathDone(Warp &w);
    void requireConvergent(Warp &w, const char *mnemonic);

    uint32_t step(Warp &w, uint32_t &maskOut);
    uint32_t execAlu(Warp &w, const Inst &inst, uint32_t mask);
    uint32_t execFp(Warp &w, const Inst &inst, uint32_t mask);
    uint32_t execMem(Warp &w, const Inst &inst, uint32_t mask);
    uint32_t execMma(Warp &w, const Inst &inst, uint32_t mask);
    uint32_t execScopedMem(Warp &w, const Inst &inst, uint32_t mask);
    uint32_t execSys(Warp &w, const Inst &inst, uint32_t mask);
    uint32_t execLong(Warp &w, const LongInst &inst, uint32_t mask);
    uint32_t execMaskLong(const LongInst &inst);
    void checkLongReserved(const LongInst &inst);
    void readVec(int lane, uint32_t index, uint64_t &lo, uint64_t &hi);
    void writeVec(int lane, uint32_t index, uint64_t lo, uint64_t hi);
    uint64_t longAddress(int lane, const LongInst &inst);
    uint32_t execCtrl(Warp &w, const Inst &inst, uint32_t mask,
                      uint32_t pcBefore);
    uint32_t execMisc(Warp &w, const Inst &inst, uint32_t mask);

    void releaseBarrier();
    void runWorkgroup(uint32_t wgId);
    void resetWorkgroup(uint32_t wgId);
    void jumpTo(Warp &w, uint32_t target);
};

} // namespace aurora

#endif // __DEV_AURORA_AURORA_ISA_HH__
