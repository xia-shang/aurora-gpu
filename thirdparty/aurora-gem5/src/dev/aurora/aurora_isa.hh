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

/**
 * Timing-model selector (docs/10-gem5.md §5).
 *
 * Functional keeps the original L0 behavior byte-for-byte (semantics plus the
 * coarse fixed adders) so the architecture gate remains reproducible.
 * Analytical is the structural issue/class/memory model, and Calibrated is the
 * same model with the RTL-calibrated parameter set.
 */
enum class TimingMode : uint8_t
{
    Functional = 0,
    Analytical = 1,
    Calibrated = 2,
    /**
     * Queued memory hierarchy (V3/P5): the calibrated instruction/class terms
     * plus an explicit L1/L2/MSHR/queue/DRAM pipeline.  Memory cost comes from
     * the modeled outstanding requests instead of a fitted per-instruction
     * adder.  Selected with ``--gpu-timing queued``; functional and the
     * v1/v2 calibrated paths are untouched.
     */
    Queued = 3,
};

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

    /**
     * Latency of the most recent device access in host ticks.  The gem5
     * device returns the atomic-DMA latency reported by the memory system;
     * standalone users return 0 and the interpreter then falls back to its
     * configured latency.
     */
    virtual uint64_t lastAccessTicks() const { return 0; }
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

    // ------------------------------------------------------ timing selector
    TimingMode timing = TimingMode::Functional;

    /**
     * Kernel cycles per warp instruction for the analytical/calibrated model.
     * The measured RTL retires one warp instruction in two SM cycles
     * (issue + execute), so the calibrated default is 2.
     */
    uint32_t timingInstCost = 2;

    /** Extra cycles per MMA instruction (MMA unit stall). */
    uint32_t timingMmaCost = 16;

    /** Extra cycles per BAR.SYNC in the workgroup (charged once). */
    uint32_t timingBarrierCost = 20;

    /**
     * Global-memory line cost in GPU cycles.  A value of 0 makes the model use
     * the latency returned by the gem5 memory system for a miss.
     */
    uint32_t timingGlobalMissCost = 0;
    uint32_t timingGlobalHitCost = 4;
    /** Fixed cost per global-memory instruction (LSU/scoreboard pipeline). */
    uint32_t timingGlobalMemCost = 0;
    /** Cost per 32-bit lane word of global traffic. */
    uint32_t timingGlobalWordCost = 0;
    /** Same, in thousandths of a cycle (v2 sub-cycle coefficient). */
    uint32_t timingGlobalWordMilli = 0;
    /** Cost per 32-bit lane word of a 128-bit (16-byte) global store. */
    uint32_t timingWideStoreWordCost = 0;
    /** Same, in thousandths of a cycle (calibrated sub-cycle coefficients). */
    uint32_t timingWideStoreWordMilli = 0;

    /** Cost per unique 64-byte shared-memory line touched by an instruction. */
    uint32_t timingSharedLineCost = 40;
    /** Cost per 32-bit lane word of shared-memory traffic. */
    uint32_t timingSharedWordCost = 0;
    /** Same, in thousandths of a cycle. */
    uint32_t timingSharedWordMilli = 0;

    /** Fixed launch overhead added once per kernel (0 = kernel only). */
    uint32_t timingLaunchOverhead = 0;

    /** Issue slots consumed by one warp instruction in the per-CU model. */
    uint32_t timingIssueSlotCost = 1;

    /** Per-CU direct-mapped L1 tag model (0 lines disables hit modeling). */
    uint32_t timingL1Lines = 256;
    uint32_t timingL1LineBytes = 64;
    bool timingL1WriteAllocate = false;

    /**
     * Instruction-fetch model (g8timing-v2).  Every executed warp
     * instruction is one fetch request to a per-CU direct-mapped L1I; a hit
     * pays `timingFetchCost` and a line miss pays an extra
     * `timingIcMissCost`.  The RTL core has no fetch/execute overlap, so the
     * fetch cost is a real per-instruction term even when the line is
     * resident.
     */
    uint32_t timingFetchCost = 0;
    uint32_t timingIcMissCost = 0;
    /** L1I geometry: 128 lines x 64 B (8 KiB) in the RTL SIMTCore. */
    uint32_t timingILines = 128;
    uint32_t timingILineBytes = 64;
    /** Extra cycles charged per control-flow warp instruction. */
    uint32_t timingCtrlCost = 0;
    /** Extra cycles per uncached global atomic instruction (ATOM/ATOMS/RED). */
    uint32_t timingGlobalAtomicCost = 0;
    /**
     * g8timing-v2 request model: instead of one charge per global warp
     * instruction/unique line, count the L1 requests the RTL would issue
     * (conservative 64-byte-line coalescing for 32-bit accesses, per-word
     * otherwise) and charge the memory terms per request.  Left disabled for
     * g8timing-v1 so the v1 coefficients keep their recorded meaning.
     */
    bool timingGlobalRequestModel = false;
    /** Extra cost per global store request in the request model. */
    uint32_t timingGlobalStoreCost = 0;
    /**
     * Extra shared-memory bank-conflict cost, in thousandths of a cycle per
     * conflict cycle reported by the warp bank probe.  The current RTL
     * shared port is single-word and does not charge conflicts, so the
     * calibrated value is expected to be zero; the term keeps the probe
     * visible for the banked-array G3.6 follow-up.
     */
    uint32_t timingSharedBankMilli = 0;
    uint32_t timingSharedBanks = 32;

    // -------------------------------------------------- V3 queued hierarchy
    /**
     * The queued model builds on the calibrated terms but derives the memory
     * stall from an explicit per-CU request pipeline: L1 hit latency, L2
     * hit/miss latency, finite L1/L2 MSHRs, a request queue and a
     * latency/bandwidth/concurrency DRAM model.  The per-instruction
     * ``timingGlobalMemCost`` and ``timingGlobalMissCost`` fixed adders are
     * disabled in this mode (see docs/10-gem5.md §5.5).
     */
    uint32_t timingL1HitLatency = 4;
    uint32_t timingL2HitLatency = 12;
    /** Shared L2 geometry (4-way, 64 B lines by default). */
    uint32_t timingL2Lines = 1024;
    uint32_t timingL2Assoc = 4;
    uint32_t timingL2LineBytes = 64;
    bool timingL2WriteAllocate = true;
    /** Outstanding line fills an L1/L2 MSHR file can track. */
    uint32_t timingL1Mshrs = 8;
    uint32_t timingL2Mshrs = 4;
    /** Per-CU request queue depth (queued behind the MSHRs). */
    uint32_t timingQueueDepth = 16;
    /** DRAM latency and streaming bandwidth (bytes per GPU cycle). */
    uint32_t timingDramLatency = 60;
    uint32_t timingDramBandwidth = 32;
    /** Independent DRAM requests that can be serviced concurrently. */
    uint32_t timingDramConcurrency = 4;

    /** GPU cycle period in host ticks, used to convert gem5 DMA latency. */
    uint64_t cycleTicks = 1;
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

    // ---- timing-model counters (also exposed through the gem5 device) ----
    uint64_t aluInsts = 0;
    uint64_t fpInsts = 0;
    uint64_t lsuInsts = 0;
    uint64_t ctrlInsts = 0;
    uint64_t mmaInsts = 0;
    uint64_t miscInsts = 0;
    uint64_t globalMemInsts = 0;
    uint64_t globalAtomicInsts = 0;
    uint64_t globalRequests = 0;
    uint64_t globalRequestHits = 0;
    uint64_t globalRequestMisses = 0;
    uint64_t globalStoreRequests = 0;
    uint64_t globalLineOps = 0;
    uint64_t globalLineHits = 0;
    uint64_t globalLineMisses = 0;
    uint64_t globalLoadLines = 0;
    uint64_t globalStoreLines = 0;
    uint64_t globalLaneWords = 0;
    uint64_t globalStoreLaneWords = 0;
    uint64_t globalWideStoreLaneWords = 0;
    uint64_t sharedMemInsts = 0;
    uint64_t sharedLineOps = 0;
    uint64_t sharedLaneWords = 0;
    uint64_t barrierOps = 0;
    uint64_t codeLines = 0;
    uint64_t codeFetches = 0;
    uint64_t icacheHits = 0;
    uint64_t icacheMisses = 0;
    uint64_t fetchCycles = 0;
    uint64_t sharedBankCycles = 0;
    uint64_t sharedBankConflicts = 0;
    uint64_t memoryStallCycles = 0;
    uint64_t gem5MissCycles = 0;
    uint64_t launchCycles = 0;
    // ---- V3 queued-hierarchy counters (docs/10-gem5.md §5.5) ----
    uint64_t l1Hits = 0;
    uint64_t l1Misses = 0;
    uint64_t l2Hits = 0;
    uint64_t l2Misses = 0;
    uint64_t dramRequests = 0;
    uint64_t l1MshrStallCycles = 0;
    uint64_t l2MshrStallCycles = 0;
    uint64_t queueStallCycles = 0;
    uint64_t scoreboardStallCycles = 0;
    uint64_t dramBusyCycles = 0;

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

    // Timing-model state (docs/10-gem5.md §5).
    struct L1Line
    {
        uint64_t tag = ~0ull;
        bool valid = false;
    };
    /**
     * Per-CU queued-memory state for the V3 model.  Completion times are
     * absolute GPU cycles.  The interpreter retires one workgroup at a time,
     * but this state persists across the workgroups assigned to a CU so the
     * MSHR/queue occupancy carries over as it does in hardware.
     */
    struct MemPipe
    {
        uint64_t l1MshrStall = 0;
        uint64_t l2MshrStall = 0;
        uint64_t queueStall = 0;
    };
    std::vector<L1Line> l1;
    /** Shared L2 tags (set-associative; one array per kernel launch). */
    std::vector<L1Line> l2;
    std::vector<uint32_t> l2NextWay;
    std::vector<MemPipe> memPipes;
    std::vector<uint64_t> warpCycles;
    std::vector<uint64_t> curGlobalLines;
    std::vector<std::pair<uint64_t, uint32_t>> curGlobalAccesses;
    std::vector<uint64_t> curSharedLines;
    std::vector<uint64_t> codeLineCache;
    std::vector<uint64_t> icacheTags;    // per CU: line tag, ~0 = empty
    std::vector<uint8_t> icacheValid;    // per CU, per line
    std::vector<uint32_t> curSharedBanks;
    std::vector<uint64_t> curSharedSeen;
    uint32_t curGlobalWords = 0;
    uint32_t curGlobalStoreWords = 0;
    uint32_t curGlobalWideStoreWords = 0;
    uint32_t curSharedWords = 0;
    uint32_t curFetchCost = 0;
    uint32_t curMemElemSize = 4;
    bool curStore = false;
    bool curWideStore = false;
    bool inCodeFetch = false;
    bool curBarrier = false;
    bool curAtomic = false;
    uint64_t wgInsts = 0;
    uint64_t wgBarriers = 0;
    uint64_t lastAccessTicks = 0;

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

    void noteGlobalAccess(uint64_t addr, unsigned size);
    void noteSharedAccess(uint64_t addr, unsigned size);
    void noteInstructionFetch(uint32_t cu, uint32_t pc);
    bool l1Lookup(uint64_t line, bool store);
    bool l2Lookup(uint64_t line, bool store);
    uint32_t calibratedMemCost();
    uint32_t queuedMemCost();
    uint32_t calibratedInstructionCost(uint8_t cls);

    void releaseBarrier();
    void runWorkgroup(uint32_t wgId);
    void resetWorkgroup(uint32_t wgId);
    void jumpTo(Warp &w, uint32_t target);
};

} // namespace aurora

#endif // __DEV_AURORA_AURORA_ISA_HH__
