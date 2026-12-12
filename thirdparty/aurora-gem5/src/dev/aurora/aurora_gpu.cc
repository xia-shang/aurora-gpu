/*
 * Aurora GPU gem5 device model.
 *
 * The device exposes the Aurora BAR0 register file (legacy launch registers
 * and the command-processor window) and runs AISA kernels natively inside
 * gem5.  Device-initiated memory traffic is issued through the DmaDevice's
 * DMA port using gem5's atomic memory protocol, so every code fetch, descriptor
 * read, kernel load/store and result write visits gem5's memory system.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dev/aurora/aurora_gpu.hh"

#include <algorithm>
#include <cstring>
#include <sstream>

#include "base/addr_range.hh"
#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/AuroraGPU.hh"
#include "mem/packet.hh"
#include "mem/packet_access.hh"
#include "mem/request.hh"
#include "sim/core.hh"
#include "sim/system.hh"

namespace gem5
{

namespace
{

constexpr uint32_t LEGACY_MAGIC = 0x4155524fu;   // "AURO"
constexpr uint32_t LEGACY_VERSION = 0x00010000u;

constexpr uint32_t REG_MAGIC = 0x000;
constexpr uint32_t REG_VERSION = 0x004;
constexpr uint32_t REG_STATUS = 0x008;
constexpr uint32_t REG_CONTROL = 0x00c;
constexpr uint32_t REG_CODE_ADDR = 0x010;
constexpr uint32_t REG_CONST_ADDR = 0x014;
constexpr uint32_t REG_GRID = 0x018;
constexpr uint32_t REG_BLOCK = 0x01c;
constexpr uint32_t REG_ENTRY = 0x020;
constexpr uint32_t REG_FENCE_SEQ = 0x024;
constexpr uint32_t REG_FENCE_ACK = 0x028;
constexpr uint32_t REG_IRQ_STATUS = 0x02c;
constexpr uint32_t REG_SCRATCH0 = 0x040;

constexpr uint32_t REG_CP_ENABLE = 0x180;
constexpr uint32_t REG_CP_RING_BASE = 0x184;
constexpr uint32_t REG_CP_RING_SIZE = 0x188;
constexpr uint32_t REG_CP_RING_TAIL = 0x18c;
constexpr uint32_t REG_CP_RING_HEAD = 0x190;
constexpr uint32_t REG_CP_FENCE_SEQ_LO = 0x194;
constexpr uint32_t REG_CP_FENCE_SEQ_HI = 0x198;
constexpr uint32_t REG_CP_FENCE_ACK_LO = 0x19c;
constexpr uint32_t REG_CP_FENCE_ACK_HI = 0x1a0;
constexpr uint32_t REG_CP_IRQ_STATUS = 0x1a4;
constexpr uint32_t REG_CP_IRQ_MASK = 0x1a8;
constexpr uint32_t REG_CP_IRQ_CLEAR = 0x1ac;
constexpr uint32_t REG_CP_STATUS = 0x1b0;
constexpr uint32_t REG_CP_FAULT = 0x1b4;
constexpr uint32_t REG_CP_CLEAR_FAULT = 0x1b8;
constexpr uint32_t REG_CP_ROP_PASSED = 0x1bc;
constexpr uint32_t REG_PERF_CTL = 0x200;
constexpr uint32_t REG_PERF_NUM_CU = 0x250;
constexpr uint32_t REG_PERF_WARPS_PER_CU = 0x254;
constexpr uint32_t REG_PERF_LANES = 0x258;

// GPU firmware/front-end MCU window (mirrors the RTL host map,
// docs/11-gpu-mcu.md). The functional model boots instantly, processes the
// mailbox synchronously and exposes context/CP state; it does not execute the
// RV32I firmware image.
constexpr uint32_t REG_MCU_CTL = 0x2c0;
constexpr uint32_t REG_MCU_STATUS = 0x2c4;
constexpr uint32_t REG_MCU_HEARTBEAT = 0x2c8;
constexpr uint32_t REG_MCU_MBOX_IN = 0x2cc;
constexpr uint32_t REG_MCU_MBOX_IN_CTL = 0x2d0;
constexpr uint32_t REG_MCU_MBOX_OUT = 0x2d4;
constexpr uint32_t REG_MCU_MBOX_OUT_CTL = 0x2d8;
constexpr uint32_t REG_MCU_IRQ_STATUS = 0x2dc;
constexpr uint32_t REG_MCU_IRQ_MASK = 0x2e0;
constexpr uint32_t REG_MCU_RAM_ADDR = 0x2e4;
constexpr uint32_t REG_MCU_RAM_DATA = 0x2e8;
constexpr uint32_t REG_MCU_RAM_WE = 0x2ec;
constexpr uint32_t REG_MCU_MEM_BASE_LO = 0x2f0;
constexpr uint32_t REG_MCU_MEM_BASE_HI = 0x2f4;
constexpr uint32_t REG_MCU_CONTEXT = 0x2f8;
constexpr uint32_t REG_MCU_PREEMPT = 0x2fc;

constexpr uint32_t MCU_STATUS_ENABLED = 1u << 0;
constexpr uint32_t MCU_STATUS_FW_READY = 1u << 1;
constexpr uint32_t MCU_STATUS_TRAP = 1u << 2;
constexpr uint32_t MCU_STATUS_CMD_PENDING = 1u << 3;
constexpr uint32_t MCU_STATUS_REPLY_PENDING = 1u << 4;
constexpr uint32_t MCU_STATUS_HOST_IRQ = 1u << 5;
constexpr uint32_t MCU_STATUS_MCU_IRQ = 1u << 6;
constexpr uint32_t MCU_STATUS_CP_OWNER = 1u << 7;

constexpr uint32_t MCU_CMD_PING = 0x01;
constexpr uint32_t MCU_CMD_HEARTBEAT = 0x02;
constexpr uint32_t MCU_CMD_GPU_STATUS = 0x03;
constexpr uint32_t MCU_CMD_MEM_READ = 0x04;
constexpr uint32_t MCU_CMD_CTX_CONFIG = 0x10;
constexpr uint32_t MCU_CMD_DOORBELL = 0x11;
constexpr uint32_t MCU_CMD_FENCE_WAIT = 0x12;
constexpr uint32_t MCU_CMD_CP_STATUS = 0x13;
constexpr uint32_t MCU_CMD_CP_HEAD = 0x14;
constexpr uint32_t MCU_CMD_PREEMPT = 0x15;
constexpr uint32_t MCU_CMD_CTX_SWITCH = 0x16;
constexpr uint32_t MCU_CMD_LAUNCH = 0x17;
constexpr uint32_t MCU_CMD_IRQ_MODE = 0x18;
constexpr uint32_t MCU_CMD_IRQ_STATS = 0x19;

constexpr uint32_t REG_DBG_PC = 0x060;
constexpr uint32_t REG_DBG_STATE = 0x064;
constexpr uint32_t REG_DBG_FAULT = 0x068;

// gem5-only diagnostics (not part of the RTL BAR0 map).
constexpr uint32_t REG_GEM5_CYCLES_LO = 0x400;
constexpr uint32_t REG_GEM5_CYCLES_HI = 0x404;
constexpr uint32_t REG_GEM5_INSTS_LO = 0x408;
constexpr uint32_t REG_GEM5_INSTS_HI = 0x40c;
constexpr uint32_t REG_GEM5_WORKGROUPS = 0x410;
constexpr uint32_t REG_GEM5_FAULT = 0x414;
constexpr uint32_t REG_GEM5_DMA_READS = 0x418;
constexpr uint32_t REG_GEM5_DMA_WRITES = 0x41c;
constexpr uint32_t REG_GEM5_LANE_INSTS_LO = 0x420;
constexpr uint32_t REG_GEM5_LANE_INSTS_HI = 0x424;

// Last-kernel timing-model diagnostics (docs/10-gem5.md §5).
constexpr uint32_t REG_GEM5_TIMING_MODE = 0x428;
constexpr uint32_t REG_GEM5_LAST_CYCLES_LO = 0x42c;
constexpr uint32_t REG_GEM5_LAST_CYCLES_HI = 0x430;
constexpr uint32_t REG_GEM5_LAST_INSTS_LO = 0x434;
constexpr uint32_t REG_GEM5_LAST_INSTS_HI = 0x438;
constexpr uint32_t REG_GEM5_LAST_ALU = 0x43c;
constexpr uint32_t REG_GEM5_LAST_FP = 0x440;
constexpr uint32_t REG_GEM5_LAST_LSU = 0x444;
constexpr uint32_t REG_GEM5_LAST_CTRL = 0x448;
constexpr uint32_t REG_GEM5_LAST_MMA = 0x44c;
constexpr uint32_t REG_GEM5_LAST_GMEM_INSTS = 0x450;
constexpr uint32_t REG_GEM5_LAST_GLINES = 0x454;
constexpr uint32_t REG_GEM5_LAST_GHITS = 0x458;
constexpr uint32_t REG_GEM5_LAST_GMISSES = 0x45c;
constexpr uint32_t REG_GEM5_LAST_GWORDS = 0x460;
constexpr uint32_t REG_GEM5_LAST_GSTORE_WORDS = 0x464;
constexpr uint32_t REG_GEM5_LAST_GWIDE_STORE_WORDS = 0x468;
constexpr uint32_t REG_GEM5_LAST_SMEM_INSTS = 0x46c;
constexpr uint32_t REG_GEM5_LAST_SLINES = 0x470;
constexpr uint32_t REG_GEM5_LAST_SWORDS = 0x474;
constexpr uint32_t REG_GEM5_LAST_BARRIERS = 0x478;
constexpr uint32_t REG_GEM5_LAST_CODE_LINES = 0x47c;
constexpr uint32_t REG_GEM5_LAST_MEM_STALL_LO = 0x480;
constexpr uint32_t REG_GEM5_LAST_MEM_STALL_HI = 0x484;
constexpr uint32_t REG_GEM5_LAST_GEM5_MISS_LO = 0x488;
constexpr uint32_t REG_GEM5_LAST_GEM5_MISS_HI = 0x48c;
constexpr uint32_t REG_GEM5_LAST_LAUNCH = 0x490;
constexpr uint32_t REG_GEM5_LAST_GLOAD_LINES = 0x494;
constexpr uint32_t REG_GEM5_LAST_GSTORE_LINES = 0x498;
constexpr uint32_t REG_GEM5_LAST_CODE_FETCHES = 0x49c;
constexpr uint32_t REG_GEM5_LAST_ICACHE_HITS = 0x4a0;
constexpr uint32_t REG_GEM5_LAST_ICACHE_MISSES = 0x4a4;
constexpr uint32_t REG_GEM5_LAST_FETCH_CYCLES = 0x4a8;
constexpr uint32_t REG_GEM5_LAST_SHARED_BANK_CYCLES = 0x4ac;
constexpr uint32_t REG_GEM5_LAST_SHARED_BANK_CONFLICTS = 0x4b0;
constexpr uint32_t REG_GEM5_LAST_GLOBAL_ATOMICS = 0x4b4;
constexpr uint32_t REG_GEM5_LAST_GLOBAL_REQUESTS = 0x4b8;
constexpr uint32_t REG_GEM5_LAST_GLOBAL_REQUEST_HITS = 0x4bc;
constexpr uint32_t REG_GEM5_LAST_GLOBAL_REQUEST_MISSES = 0x4c0;
constexpr uint32_t REG_GEM5_LAST_GLOBAL_STORE_REQUESTS = 0x4c4;

// V3 queued-hierarchy diagnostics (docs/10-gem5.md §5.5).
constexpr uint32_t REG_GEM5_LAST_L1_HITS = 0x4c8;
constexpr uint32_t REG_GEM5_LAST_L1_MISSES = 0x4cc;
constexpr uint32_t REG_GEM5_LAST_L2_HITS = 0x4d0;
constexpr uint32_t REG_GEM5_LAST_L2_MISSES = 0x4d4;
constexpr uint32_t REG_GEM5_LAST_DRAM_REQUESTS = 0x4d8;
constexpr uint32_t REG_GEM5_LAST_L1_MSHR_STALL_LO = 0x4dc;
constexpr uint32_t REG_GEM5_LAST_L1_MSHR_STALL_HI = 0x4e0;
constexpr uint32_t REG_GEM5_LAST_L2_MSHR_STALL_LO = 0x4e4;
constexpr uint32_t REG_GEM5_LAST_L2_MSHR_STALL_HI = 0x4e8;
constexpr uint32_t REG_GEM5_LAST_QUEUE_STALL_LO = 0x4ec;
constexpr uint32_t REG_GEM5_LAST_QUEUE_STALL_HI = 0x4f0;
constexpr uint32_t REG_GEM5_LAST_SCOREBOARD_STALL_LO = 0x4f4;
constexpr uint32_t REG_GEM5_LAST_SCOREBOARD_STALL_HI = 0x4f8;
constexpr uint32_t REG_GEM5_LAST_DRAM_BUSY = 0x4fc;

enum CpOpcode : uint32_t
{
    CP_NOP = 0,
    CP_DISPATCH = 1,
    CP_DRAW = 2,
    CP_COPY = 3,
    CP_FILL = 4,
    CP_FENCE = 5,
    CP_WAIT = 6,
    CP_TIMESTAMP = 7,
    CP_WRITE_REG = 8,
};

constexpr uint32_t CP_IRQ_DONE = 1u << 0;
constexpr uint32_t CP_IRQ_FAULT = 1u << 1;
constexpr uint32_t CP_IRQ_FENCE = 1u << 2;

constexpr uint32_t STATUS_BUSY = 1u << 0;
constexpr uint32_t STATUS_DONE = 1u << 1;
constexpr uint32_t STATUS_FAULT = 1u << 2;

} // namespace

AuroraGPU::AuroraGPU(const Params &p)
    : DmaDevice(p),
      pioAddr(p.pio_addr),
      pioSize(p.pio_size),
      pioDelay(p.pio_delay),
      platform(p.platform),
      interruptId(p.interrupt_id),
      gpuCycle(p.gpu_cycle),
      launchEvent([this] { processLaunch(); }, name() + ".launch"),
      doneEvent([this] { processDone(); }, name() + ".done"),
      stats(this)
{
    kernelOptions.numCus = p.num_cus;
    kernelOptions.warpsPerCu = p.warps_per_cu;
    kernelOptions.lanes = p.lanes;
    kernelOptions.maxSteps = p.max_steps;
    kernelOptions.smemBytes = p.smem_bytes;
    kernelOptions.constBytes = p.const_bytes;
    kernelOptions.issueCost = p.issue_cost;
    kernelOptions.memCost = p.mem_cost;
    kernelOptions.smemCost = p.smem_cost;
    kernelOptions.fpCost = p.fp_cost;
    kernelOptions.branchCost = p.branch_cost;
    kernelOptions.barrierCost = p.barrier_cost;

    applyTimingOptions(p);

    // Statistics are registered by AuroraGPUStats' constructor.

    if (pioSize < 0x500)
        fatal("AuroraGPU BAR0 must be at least 0x500 bytes (got 0x%x)",
              pioSize);
}

void
AuroraGPU::applyTimingOptions(const Params &p)
{
    timingModeName = p.timing_mode;
    if (timingModeName == "functional") {
        kernelOptions.timing = aurora::TimingMode::Functional;
        return;
    }

    kernelOptions.timing = aurora::TimingMode::Analytical;
    kernelOptions.timingInstCost = p.timing_inst_cost;
    kernelOptions.timingMmaCost = p.timing_mma_cost;
    kernelOptions.timingBarrierCost = p.timing_barrier_cost;
    kernelOptions.timingGlobalMissCost = p.timing_global_miss;
    kernelOptions.timingGlobalHitCost = p.timing_global_hit;
    kernelOptions.timingGlobalMemCost = p.timing_global_mem;
    kernelOptions.timingGlobalWordCost = p.timing_global_word;
    kernelOptions.timingGlobalWordMilli = p.timing_global_word_milli;
    kernelOptions.timingWideStoreWordCost = p.timing_wide_store_word;
    kernelOptions.timingWideStoreWordMilli = p.timing_wide_store_word_milli;
    kernelOptions.timingSharedLineCost = p.timing_shared_line;
    kernelOptions.timingSharedWordCost = p.timing_shared_word;
    kernelOptions.timingSharedWordMilli = p.timing_shared_word_milli;
    kernelOptions.timingLaunchOverhead = p.timing_launch_overhead;
    kernelOptions.timingIssueSlotCost = p.timing_issue_slot_cost;
    kernelOptions.timingL1Lines = p.timing_l1_lines;
    kernelOptions.timingL1LineBytes = p.timing_l1_line_bytes;
    kernelOptions.timingL1WriteAllocate = p.timing_l1_write_allocate;
    kernelOptions.timingFetchCost = p.timing_fetch_cost;
    kernelOptions.timingIcMissCost = p.timing_ic_miss_cost;
    kernelOptions.timingILines = p.timing_i_lines;
    kernelOptions.timingILineBytes = p.timing_i_line_bytes;
    kernelOptions.timingCtrlCost = p.timing_ctrl_cost;
    kernelOptions.timingGlobalAtomicCost = p.timing_global_atomic;
    kernelOptions.timingGlobalRequestModel = p.timing_global_request_model;
    kernelOptions.timingGlobalStoreCost = p.timing_global_store;
    kernelOptions.timingSharedBankMilli = p.timing_shared_bank_milli;
    kernelOptions.timingSharedBanks = p.timing_shared_banks;
    kernelOptions.timingL1HitLatency = p.timing_l1_hit_latency;
    kernelOptions.timingL2HitLatency = p.timing_l2_hit_latency;
    kernelOptions.timingL2Lines = p.timing_l2_lines;
    kernelOptions.timingL2Assoc = p.timing_l2_assoc;
    kernelOptions.timingL2LineBytes = p.timing_l2_line_bytes;
    kernelOptions.timingL2WriteAllocate = p.timing_l2_write_allocate;
    kernelOptions.timingL1Mshrs = p.timing_l1_mshrs;
    kernelOptions.timingL2Mshrs = p.timing_l2_mshrs;
    kernelOptions.timingQueueDepth = p.timing_queue_depth;
    kernelOptions.timingDramLatency = p.timing_dram_latency;
    kernelOptions.timingDramBandwidth = p.timing_dram_bandwidth;
    kernelOptions.timingDramConcurrency = p.timing_dram_concurrency;
    kernelOptions.cycleTicks = gpuCycle ? gpuCycle : 1;

    if (timingModeName == "calibrated") {
        kernelOptions.timing = aurora::TimingMode::Calibrated;
    } else if (timingModeName == "queued") {
        kernelOptions.timing = aurora::TimingMode::Queued;
    } else if (timingModeName == "analytical") {
        // First-principles defaults: one issue+execute cycle pair per warp
        // instruction, the gem5 DMA latency for a miss, and a cheap
        // conflict-free shared-memory line.  Calibrated mode uses the
        // SimObject parameters instead (docs/10-gem5.md §5).
        kernelOptions.timing = aurora::TimingMode::Analytical;
        kernelOptions.timingInstCost = 2;
        kernelOptions.timingMmaCost = 8;
        kernelOptions.timingBarrierCost = 20;
        kernelOptions.timingGlobalMissCost = 0;
        kernelOptions.timingGlobalHitCost = 2;
        kernelOptions.timingGlobalMemCost = 0;
        kernelOptions.timingGlobalWordCost = 0;
        kernelOptions.timingGlobalWordMilli = 0;
        kernelOptions.timingWideStoreWordCost = 0;
        kernelOptions.timingWideStoreWordMilli = 0;
        kernelOptions.timingSharedLineCost = 8;
        kernelOptions.timingSharedWordCost = 0;
        kernelOptions.timingSharedWordMilli = 0;
        kernelOptions.timingLaunchOverhead = 0;
        kernelOptions.timingIssueSlotCost = 1;
        kernelOptions.timingL1Lines = 256;
        kernelOptions.timingL1LineBytes = 64;
        kernelOptions.timingL1WriteAllocate = false;
        kernelOptions.timingFetchCost = 0;
        kernelOptions.timingIcMissCost = 0;
        kernelOptions.timingILines = 128;
        kernelOptions.timingILineBytes = 64;
        kernelOptions.timingCtrlCost = 0;
        kernelOptions.timingGlobalAtomicCost = 0;
        kernelOptions.timingGlobalRequestModel = false;
        kernelOptions.timingGlobalStoreCost = 0;
        kernelOptions.timingSharedBankMilli = 0;
        kernelOptions.timingSharedBanks = 32;
        kernelOptions.timingL1HitLatency = 4;
        kernelOptions.timingL2HitLatency = 12;
        kernelOptions.timingL2Lines = 1024;
        kernelOptions.timingL2Assoc = 4;
        kernelOptions.timingL2LineBytes = 64;
        kernelOptions.timingL2WriteAllocate = true;
        kernelOptions.timingL1Mshrs = 8;
        kernelOptions.timingL2Mshrs = 4;
        kernelOptions.timingQueueDepth = 16;
        kernelOptions.timingDramLatency = 60;
        kernelOptions.timingDramBandwidth = 32;
        kernelOptions.timingDramConcurrency = 4;
    } else {
        fatal("AuroraGPU: timing_mode must be functional, analytical, "
              "calibrated or queued (got '%s')", timingModeName);
    }
}

AuroraGPU::AuroraGPUStats::AuroraGPUStats(AuroraGPU *parent)
    : statistics::Group(parent, "auroraGPU"),
      ADD_STAT(launches, statistics::units::Count::get(),
               "AISA kernels launched by the gem5 model"),
      ADD_STAT(kernelFaults, statistics::units::Count::get(),
               "AISA kernels that raised a fault"),
      ADD_STAT(workgroups, statistics::units::Count::get(),
               "Workgroups executed"),
      ADD_STAT(warpInstructions, statistics::units::Count::get(),
               "Warp instructions retired"),
      ADD_STAT(laneInstructions, statistics::units::Count::get(),
               "Active-lane instructions retired"),
      ADD_STAT(modeledCycles, statistics::units::Tick::get(),
               "Modeled GPU cycles (max over CUs, per launch)"),
      ADD_STAT(busyCycles, statistics::units::Tick::get(),
               "Modeled GPU busy cycles (sum over CUs)"),
      ADD_STAT(dmaReads, statistics::units::Count::get(),
               "Device DMA read transactions"),
      ADD_STAT(dmaWrites, statistics::units::Count::get(),
               "Device DMA write transactions"),
      ADD_STAT(dmaReadBytes, statistics::units::Byte::get(),
               "Bytes read through the device DMA port"),
      ADD_STAT(dmaWriteBytes, statistics::units::Byte::get(),
               "Bytes written through the device DMA port"),
      ADD_STAT(dmaLatency, statistics::units::Tick::get(),
               "Cumulative atomic DMA latency observed"),
      ADD_STAT(cpCommands, statistics::units::Count::get(),
               "Command-processor ring commands retired"),
      ADD_STAT(aluInstructions, statistics::units::Count::get(),
               "Timing model: ALU warp instructions"),
      ADD_STAT(fpInstructions, statistics::units::Count::get(),
               "Timing model: FP warp instructions"),
      ADD_STAT(lsuInstructions, statistics::units::Count::get(),
               "Timing model: LSU warp instructions"),
      ADD_STAT(ctrlInstructions, statistics::units::Count::get(),
               "Timing model: control-flow warp instructions"),
      ADD_STAT(mmaInstructions, statistics::units::Count::get(),
               "Timing model: MMA warp instructions"),
      ADD_STAT(globalMemInstructions, statistics::units::Count::get(),
               "Timing model: global-memory warp instructions"),
      ADD_STAT(globalLineOps, statistics::units::Count::get(),
               "Timing model: unique global L1 lines touched"),
      ADD_STAT(globalLineHits, statistics::units::Count::get(),
               "Timing model: global L1 line hits"),
      ADD_STAT(globalLineMisses, statistics::units::Count::get(),
               "Timing model: global L1 line misses"),
      ADD_STAT(globalWideStoreWords, statistics::units::Count::get(),
               "Timing model: 32-bit words in 128-bit global stores"),
      ADD_STAT(sharedMemInstructions, statistics::units::Count::get(),
               "Timing model: shared-memory warp instructions"),
      ADD_STAT(sharedLineOps, statistics::units::Count::get(),
               "Timing model: unique shared-memory lines touched"),
      ADD_STAT(barrierOps, statistics::units::Count::get(),
               "Timing model: BAR.SYNC operations"),
      ADD_STAT(codeLines, statistics::units::Count::get(),
               "Timing model: unique instruction-cache lines fetched"),
      ADD_STAT(memoryStallCycles, statistics::units::Tick::get(),
               "Timing model: memory stall cycles attributed"),
      ADD_STAT(gem5MissCycles, statistics::units::Tick::get(),
               "Timing model: miss cycles taken from gem5 DMA latency"),
      ADD_STAT(launchCycles, statistics::units::Tick::get(),
               "Timing model: fixed launch overhead attributed"),
      ADD_STAT(l1Hits, statistics::units::Count::get(),
               "Queued model: L1 data hits"),
      ADD_STAT(l1Misses, statistics::units::Count::get(),
               "Queued model: L1 data misses"),
      ADD_STAT(l2Hits, statistics::units::Count::get(),
               "Queued model: L2 hits"),
      ADD_STAT(l2Misses, statistics::units::Count::get(),
               "Queued model: L2 misses (DRAM requests)"),
      ADD_STAT(dramRequests, statistics::units::Count::get(),
               "Queued model: DRAM line requests"),
      ADD_STAT(l1MshrStallCycles, statistics::units::Tick::get(),
               "Queued model: L1 MSHR backpressure cycles"),
      ADD_STAT(l2MshrStallCycles, statistics::units::Tick::get(),
               "Queued model: L2 MSHR backpressure cycles"),
      ADD_STAT(queueStallCycles, statistics::units::Tick::get(),
               "Queued model: DRAM request queue stall cycles"),
      ADD_STAT(scoreboardStallCycles, statistics::units::Tick::get(),
               "Queued model: per-warp memory scoreboard stall cycles"),
      ADD_STAT(dramBusyCycles, statistics::units::Tick::get(),
               "Queued model: DRAM channel busy cycles")
{
}

void
AuroraGPU::init()
{
    DmaDevice::init();
    requestorId = sys->getRequestorId(this, "aurora-gpu");
}

AddrRangeList
AuroraGPU::getAddrRanges() const
{
    return {AddrRange(pioAddr, pioSize)};
}

bool
AuroraGPU::contains(uint64_t addr, unsigned size) const
{
    if (size == 0)
        return false;
    if (addr + size - 1 < addr)
        return false;
    return sys->isMemAddr(addr) && sys->isMemAddr(addr + size - 1);
}

bool
AuroraGPU::read(uint64_t addr, unsigned size, void *data)
{
    if (!contains(addr, size))
        return false;
    Request::Flags flags = Request::UNCACHEABLE;
    auto req = std::make_shared<Request>(addr, size, flags, requestorId);
    PacketPtr pkt = new Packet(req, MemCmd::ReadReq);
    pkt->dataStatic(static_cast<uint8_t *>(data));
    const Tick latency = dmaPort.sendAtomic(pkt);
    const bool ok = !pkt->isError();
    delete pkt;

    lastDmaAccessTicks = static_cast<uint64_t>(latency);
    dmaReadsTotal++;
    dmaReadBytesTotal += size;
    dmaLatencyTicks += latency;
    return ok;
}

bool
AuroraGPU::write(uint64_t addr, unsigned size, const void *data)
{
    if (!contains(addr, size))
        return false;
    Request::Flags flags = Request::UNCACHEABLE;
    auto req = std::make_shared<Request>(addr, size, flags, requestorId);
    PacketPtr pkt = new Packet(req, MemCmd::WriteReq);
    pkt->dataStatic(static_cast<uint8_t *>(const_cast<void *>(data)));
    const Tick latency = dmaPort.sendAtomic(pkt);
    const bool ok = !pkt->isError();
    delete pkt;

    lastDmaAccessTicks = static_cast<uint64_t>(latency);
    dmaWritesTotal++;
    dmaWriteBytesTotal += size;
    dmaLatencyTicks += latency;
    return ok;
}

bool
AuroraGPU::readGuest(uint64_t addr, unsigned size, void *data)
{
    return read(addr, size, data);
}

bool
AuroraGPU::writeGuest(uint64_t addr, unsigned size, const void *data)
{
    return write(addr, size, data);
}

bool
AuroraGPU::readGuest32(uint64_t addr, uint32_t &value)
{
    uint8_t buf[4];
    if (!read(addr, 4, buf))
        return false;
    value = le32(buf);
    return true;
}

bool
AuroraGPU::readGuest64(uint64_t addr, uint64_t &value)
{
    uint8_t buf[8];
    if (!read(addr, 8, buf))
        return false;
    value = le64(buf);
    return true;
}

bool
AuroraGPU::writeGuest64(uint64_t addr, uint64_t value)
{
    uint8_t buf[8];
    for (unsigned i = 0; i < 8; i++)
        buf[i] = (value >> (8 * i)) & 0xff;
    return write(addr, 8, buf);
}

uint32_t
AuroraGPU::le32(const uint8_t *p)
{
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t
AuroraGPU::le64(const uint8_t *p)
{
    return static_cast<uint64_t>(le32(p)) |
           (static_cast<uint64_t>(le32(p + 4)) << 32);
}

// ------------------------------------------------------------ register file
uint32_t
AuroraGPU::readReg32(uint32_t offset)
{
    switch (offset) {
      case REG_MAGIC: return LEGACY_MAGIC;
      case REG_VERSION: return LEGACY_VERSION;
      case REG_STATUS: return status;
      case REG_CONTROL: return control;
      case REG_CODE_ADDR: return codeAddr;
      case REG_CONST_ADDR: return constAddr;
      case REG_GRID: return grid;
      case REG_BLOCK: return block;
      case REG_ENTRY: return entry;
      case REG_FENCE_SEQ: return fenceSeq;
      case REG_FENCE_ACK: return fenceAck;
      case REG_IRQ_STATUS: return irqStatus;
      case REG_SCRATCH0: return scratch;

      case REG_DBG_PC: return lastFaultPc;
      case REG_DBG_STATE: return status;
      case REG_DBG_FAULT: return lastFaultCode;

      case REG_CP_ENABLE: return cpEnabled;
      case REG_CP_RING_BASE: return cpRingBase;
      case REG_CP_RING_SIZE: return cpRingSize;
      case REG_CP_RING_TAIL: return cpRingTail;
      case REG_CP_RING_HEAD: return cpRingHead;
      case REG_CP_FENCE_SEQ_LO: return static_cast<uint32_t>(cpFenceSeq);
      case REG_CP_FENCE_SEQ_HI: return static_cast<uint32_t>(cpFenceSeq >> 32);
      case REG_CP_FENCE_ACK_LO: return static_cast<uint32_t>(cpFenceAck);
      case REG_CP_FENCE_ACK_HI: return static_cast<uint32_t>(cpFenceAck >> 32);
      case REG_CP_IRQ_STATUS: return cpIrqStatus;
      case REG_CP_IRQ_MASK: return cpIrqMask;
      case REG_CP_STATUS:
        return (busy ? 1u : 0u) | (cpFaultCode ? 2u : 0u) |
               (cpEnabled ? 4u : 0u);
      case REG_CP_FAULT: return cpFaultCode;
      case REG_CP_ROP_PASSED: return cpRopPassed;
      case REG_PERF_NUM_CU: return kernelOptions.numCus;
      case REG_PERF_WARPS_PER_CU: return kernelOptions.warpsPerCu;
      case REG_PERF_LANES: return kernelOptions.lanes;

      case REG_MCU_CTL: return mcuEnabled | (mcuCpOwner ? (1u << 3) : 0u);
      case REG_MCU_STATUS:
        return (mcuEnabled ? MCU_STATUS_ENABLED : 0u) |
               (mcuFwReady ? MCU_STATUS_FW_READY : 0u) |
               (mcuTrap ? MCU_STATUS_TRAP : 0u) |
               (mcuMboxInValid ? MCU_STATUS_CMD_PENDING : 0u) |
               (mcuMboxOutValid ? MCU_STATUS_REPLY_PENDING : 0u) |
               ((mcuMboxOutValid && (mcuIrqMask & 2)) ?
                    MCU_STATUS_HOST_IRQ : 0u) |
               ((mcuMboxInValid && (mcuIrqMask & 1)) ?
                    MCU_STATUS_MCU_IRQ : 0u) |
               (mcuCpOwner ? MCU_STATUS_CP_OWNER : 0u);
      case REG_MCU_HEARTBEAT: return mcuHeartbeat;
      case REG_MCU_MBOX_IN: return mcuMboxIn;
      case REG_MCU_MBOX_IN_CTL:
        return (mcuMboxInValid ? 1u : 0u) | (mcuMboxOpcode << 8);
      case REG_MCU_MBOX_OUT: return mcuMboxOut;
      case REG_MCU_MBOX_OUT_CTL:
        return (mcuMboxOutValid ? 1u : 0u) | (mcuMboxOutError ? 2u : 0u) |
               (mcuMboxOutStatus << 8);
      case REG_MCU_IRQ_STATUS:
        return (mcuMboxInValid ? 1u : 0u) |
               ((mcuMboxOutValid && (mcuIrqMask & 2)) ? 2u : 0u) |
               (mcuTrap ? 4u : 0u);
      case REG_MCU_IRQ_MASK: return mcuIrqMask;
      case REG_MCU_RAM_ADDR: return mcuRamAddr;
      case REG_MCU_RAM_DATA: return mcuRamData;
      case REG_MCU_MEM_BASE_LO: return mcuMemBaseLo;
      case REG_MCU_MEM_BASE_HI: return mcuMemBaseHi;
      case REG_MCU_CONTEXT:
        return (mcuContext & 0xffffu) | (mcuContextSwitches << 16);
      case REG_MCU_PREEMPT: return mcuPreempt;

      case REG_GEM5_CYCLES_LO: return static_cast<uint32_t>(gpuCyclesTotal);
      case REG_GEM5_CYCLES_HI: return static_cast<uint32_t>(gpuCyclesTotal >> 32);
      case REG_GEM5_INSTS_LO:
        return static_cast<uint32_t>(gpuInstructionsTotal);
      case REG_GEM5_INSTS_HI:
        return static_cast<uint32_t>(gpuInstructionsTotal >> 32);
      case REG_GEM5_LANE_INSTS_LO:
        return static_cast<uint32_t>(gpuLaneInstructionsTotal);
      case REG_GEM5_LANE_INSTS_HI:
        return static_cast<uint32_t>(gpuLaneInstructionsTotal >> 32);
      case REG_GEM5_WORKGROUPS:
        return static_cast<uint32_t>(gpuWorkgroupsTotal);
      case REG_GEM5_FAULT: return lastFaultCode;
      case REG_GEM5_DMA_READS: return static_cast<uint32_t>(dmaReadsTotal);
      case REG_GEM5_DMA_WRITES: return static_cast<uint32_t>(dmaWritesTotal);

      case REG_GEM5_TIMING_MODE:
        return static_cast<uint32_t>(kernelOptions.timing);
      case REG_GEM5_LAST_CYCLES_LO:
        return static_cast<uint32_t>(lastKernelStats.cycles);
      case REG_GEM5_LAST_CYCLES_HI:
        return static_cast<uint32_t>(lastKernelStats.cycles >> 32);
      case REG_GEM5_LAST_INSTS_LO:
        return static_cast<uint32_t>(lastKernelStats.instructions);
      case REG_GEM5_LAST_INSTS_HI:
        return static_cast<uint32_t>(lastKernelStats.instructions >> 32);
      case REG_GEM5_LAST_ALU: return lastKernelStats.aluInsts;
      case REG_GEM5_LAST_FP: return lastKernelStats.fpInsts;
      case REG_GEM5_LAST_LSU: return lastKernelStats.lsuInsts;
      case REG_GEM5_LAST_CTRL: return lastKernelStats.ctrlInsts;
      case REG_GEM5_LAST_MMA: return lastKernelStats.mmaInsts;
      case REG_GEM5_LAST_GMEM_INSTS: return lastKernelStats.globalMemInsts;
      case REG_GEM5_LAST_GLINES: return lastKernelStats.globalLineOps;
      case REG_GEM5_LAST_GHITS: return lastKernelStats.globalLineHits;
      case REG_GEM5_LAST_GMISSES: return lastKernelStats.globalLineMisses;
      case REG_GEM5_LAST_GWORDS: return lastKernelStats.globalLaneWords;
      case REG_GEM5_LAST_GSTORE_WORDS:
        return lastKernelStats.globalStoreLaneWords;
      case REG_GEM5_LAST_GWIDE_STORE_WORDS:
        return lastKernelStats.globalWideStoreLaneWords;
      case REG_GEM5_LAST_SMEM_INSTS: return lastKernelStats.sharedMemInsts;
      case REG_GEM5_LAST_SLINES: return lastKernelStats.sharedLineOps;
      case REG_GEM5_LAST_SWORDS: return lastKernelStats.sharedLaneWords;
      case REG_GEM5_LAST_BARRIERS: return lastKernelStats.barrierOps;
      case REG_GEM5_LAST_CODE_LINES: return lastKernelStats.codeLines;
      case REG_GEM5_LAST_MEM_STALL_LO:
        return static_cast<uint32_t>(lastKernelStats.memoryStallCycles);
      case REG_GEM5_LAST_MEM_STALL_HI:
        return static_cast<uint32_t>(lastKernelStats.memoryStallCycles >> 32);
      case REG_GEM5_LAST_GEM5_MISS_LO:
        return static_cast<uint32_t>(lastKernelStats.gem5MissCycles);
      case REG_GEM5_LAST_GEM5_MISS_HI:
        return static_cast<uint32_t>(lastKernelStats.gem5MissCycles >> 32);
      case REG_GEM5_LAST_LAUNCH:
        return static_cast<uint32_t>(lastKernelStats.launchCycles);
      case REG_GEM5_LAST_GLOAD_LINES:
        return static_cast<uint32_t>(lastKernelStats.globalLoadLines);
      case REG_GEM5_LAST_GSTORE_LINES:
        return static_cast<uint32_t>(lastKernelStats.globalStoreLines);
      case REG_GEM5_LAST_CODE_FETCHES:
        return static_cast<uint32_t>(lastKernelStats.codeFetches);
      case REG_GEM5_LAST_ICACHE_HITS:
        return static_cast<uint32_t>(lastKernelStats.icacheHits);
      case REG_GEM5_LAST_ICACHE_MISSES:
        return static_cast<uint32_t>(lastKernelStats.icacheMisses);
      case REG_GEM5_LAST_FETCH_CYCLES:
        return static_cast<uint32_t>(lastKernelStats.fetchCycles);
      case REG_GEM5_LAST_SHARED_BANK_CYCLES:
        return static_cast<uint32_t>(lastKernelStats.sharedBankCycles);
      case REG_GEM5_LAST_SHARED_BANK_CONFLICTS:
        return static_cast<uint32_t>(lastKernelStats.sharedBankConflicts);
      case REG_GEM5_LAST_GLOBAL_ATOMICS:
        return static_cast<uint32_t>(lastKernelStats.globalAtomicInsts);
      case REG_GEM5_LAST_GLOBAL_REQUESTS:
        return static_cast<uint32_t>(lastKernelStats.globalRequests);
      case REG_GEM5_LAST_GLOBAL_REQUEST_HITS:
        return static_cast<uint32_t>(lastKernelStats.globalRequestHits);
      case REG_GEM5_LAST_GLOBAL_REQUEST_MISSES:
        return static_cast<uint32_t>(lastKernelStats.globalRequestMisses);
      case REG_GEM5_LAST_GLOBAL_STORE_REQUESTS:
        return static_cast<uint32_t>(lastKernelStats.globalStoreRequests);
      case REG_GEM5_LAST_L1_HITS:
        return static_cast<uint32_t>(lastKernelStats.l1Hits);
      case REG_GEM5_LAST_L1_MISSES:
        return static_cast<uint32_t>(lastKernelStats.l1Misses);
      case REG_GEM5_LAST_L2_HITS:
        return static_cast<uint32_t>(lastKernelStats.l2Hits);
      case REG_GEM5_LAST_L2_MISSES:
        return static_cast<uint32_t>(lastKernelStats.l2Misses);
      case REG_GEM5_LAST_DRAM_REQUESTS:
        return static_cast<uint32_t>(lastKernelStats.dramRequests);
      case REG_GEM5_LAST_L1_MSHR_STALL_LO:
        return static_cast<uint32_t>(lastKernelStats.l1MshrStallCycles);
      case REG_GEM5_LAST_L1_MSHR_STALL_HI:
        return static_cast<uint32_t>(lastKernelStats.l1MshrStallCycles >> 32);
      case REG_GEM5_LAST_L2_MSHR_STALL_LO:
        return static_cast<uint32_t>(lastKernelStats.l2MshrStallCycles);
      case REG_GEM5_LAST_L2_MSHR_STALL_HI:
        return static_cast<uint32_t>(lastKernelStats.l2MshrStallCycles >> 32);
      case REG_GEM5_LAST_QUEUE_STALL_LO:
        return static_cast<uint32_t>(lastKernelStats.queueStallCycles);
      case REG_GEM5_LAST_QUEUE_STALL_HI:
        return static_cast<uint32_t>(lastKernelStats.queueStallCycles >> 32);
      case REG_GEM5_LAST_SCOREBOARD_STALL_LO:
        return static_cast<uint32_t>(lastKernelStats.scoreboardStallCycles);
      case REG_GEM5_LAST_SCOREBOARD_STALL_HI:
        return static_cast<uint32_t>(lastKernelStats.scoreboardStallCycles >>
                                     32);
      case REG_GEM5_LAST_DRAM_BUSY:
        return static_cast<uint32_t>(lastKernelStats.dramBusyCycles);
      default: return 0;
    }
}

void
AuroraGPU::writeReg32(uint32_t offset, uint32_t value)
{
    switch (offset) {
      case REG_CONTROL: {
        const bool start = (value & 1) && !(control & 1);
        control = value;
        if (start)
            kickLegacy();
        break;
      }
      case REG_CODE_ADDR: codeAddr = value; break;
      case REG_CONST_ADDR: constAddr = value; break;
      case REG_GRID: grid = value; break;
      case REG_BLOCK: block = value; break;
      case REG_ENTRY: entry = value; break;
      case REG_FENCE_SEQ: fenceSeq = value; break;
      case REG_IRQ_STATUS: irqStatus &= ~value; break;
      case REG_SCRATCH0: scratch = value; break;

      case REG_CP_ENABLE:
        cpEnabled = value & 1;
        if (!cpEnabled)
            pendingRing = false;
        break;
      case REG_CP_RING_BASE: cpRingBase = value & ~0x3fu; break;
      case REG_CP_RING_SIZE: cpRingSize = value; break;
      case REG_CP_RING_TAIL:
        cpRingTail = value & ~0xfu;
        if (cpEnabled)
            kickRing();
        break;
      case REG_CP_FENCE_SEQ_LO:
        cpFenceSeq = (cpFenceSeq & 0xffffffff00000000ull) | value;
        break;
      case REG_CP_FENCE_SEQ_HI:
        cpFenceSeq = (cpFenceSeq & 0x00000000ffffffffull) |
                     (static_cast<uint64_t>(value) << 32);
        break;
      case REG_CP_IRQ_MASK: cpIrqMask = value & 0x7; break;
      case REG_CP_IRQ_CLEAR:
        if (value & 1)
            cpIrqStatus = 0;
        raiseInterrupt();
        break;
      case REG_CP_CLEAR_FAULT:
        if (value & 1) {
            cpFaultCode = 0;
            lastFaultCode = 0;
            clearLegacyStatus(STATUS_FAULT);
        }
        break;
      case REG_PERF_CTL:
        if (value & 1) {
            gpuCyclesTotal = gpuInstructionsTotal = 0;
            gpuLaneInstructionsTotal = gpuWorkgroupsTotal = 0;
            gpuBusyCyclesTotal = 0;
        }
        break;

      case REG_MCU_CTL:
        mcuEnabled = value & 1;
        mcuCpOwner = (value >> 3) & 1;
        if (value & 1) {
            // The functional model boots the firmware instantly.
            mcuFwReady = 1;
            if (mcuHeartbeat == 0)
                mcuHeartbeat = 1;
        }
        if (value & 2) {
            mcuEnabled = mcuFwReady = mcuTrap = 0;
            mcuHeartbeat = 0;
            mcuMboxInValid = mcuMboxOutValid = 0;
            mcuMboxOutError = mcuMboxOutStatus = 0;
            mcuCpOwner = 0;
            mcuContext = mcuContextSwitches = 0;
            mcuPreempt = 0;
        }
        if (value & 4)
            mcuTrap = 0;
        break;
      case REG_MCU_MBOX_IN: mcuMboxIn = value; break;
      case REG_MCU_MBOX_IN_CTL:
        mcuMboxInValid = value & 1;
        mcuMboxOpcode = (value >> 8) & 0xff;
        if (mcuMboxInValid)
            mcuProcessCommand();
        break;
      case REG_MCU_MBOX_OUT_CTL:
        if (value & 1) {
            mcuMboxOutValid = 0;
            mcuMboxOutError = 0;
            mcuMboxOutStatus = 0;
        }
        break;
      case REG_MCU_IRQ_MASK: mcuIrqMask = value & 3; break;
      case REG_MCU_RAM_ADDR: mcuRamAddr = value & ~0x3u; break;
      case REG_MCU_RAM_DATA: mcuRamData = value; break;
      case REG_MCU_RAM_WE: mcuRamAddr += 4; break;
      case REG_MCU_MEM_BASE_LO: mcuMemBaseLo = value; break;
      case REG_MCU_MEM_BASE_HI: mcuMemBaseHi = value & 0xff; break;
      case REG_MCU_PREEMPT:
        if (value & 1) {
            mcuPreempt = 1;
            mcuContext = (mcuContext + 1) & 3;
            mcuContextSwitches++;
            mcuPreempt = 0;
        }
        break;
      default:
        break;
    }
}

void
AuroraGPU::mcuProcessCommand()
{
    const uint32_t arg = mcuMboxIn;
    mcuMboxOutError = 0;
    mcuMboxOutStatus = 0;

    switch (mcuMboxOpcode) {
      case MCU_CMD_PING:
        mcuMboxOut = arg;
        break;
      case MCU_CMD_HEARTBEAT:
        // The RTL firmware increments first and replies with the new value;
        // the common increment below makes the reply equal to MCU_HEARTBEAT.
        mcuMboxOut = mcuHeartbeat + 1;
        break;
      case MCU_CMD_GPU_STATUS:
        mcuMboxOut = status;
        break;
      case MCU_CMD_MEM_READ:
        // Guest-memory reads from a PIO callback would need an event; the RTL
        // path is the authoritative aperture implementation.
        mcuMboxOut = 0;
        mcuMboxOutError = 1;
        mcuMboxOutStatus = 1;
        break;
      case MCU_CMD_CTX_CONFIG:
        // Functional approximation: the descriptor fetch itself is RTL-only.
        mcuContext = arg & 3;
        mcuMboxOut = 0;
        break;
      case MCU_CMD_DOORBELL:
        cpRingTail = arg & ~0xfu;
        mcuMboxOut = cpRingTail;
        break;
      case MCU_CMD_FENCE_WAIT:
        mcuMboxOut = static_cast<uint32_t>(cpFenceAck);
        break;
      case MCU_CMD_CP_STATUS:
        mcuMboxOut = (busy ? 1u : 0u) | (cpFaultCode ? 2u : 0u) |
                     (cpEnabled ? 4u : 0u);
        break;
      case MCU_CMD_CP_HEAD:
        mcuMboxOut = cpRingHead;
        break;
      case MCU_CMD_PREEMPT:
      case MCU_CMD_CTX_SWITCH:
        mcuContext = arg & 3;
        mcuContextSwitches++;
        mcuMboxOut = mcuContext;
        break;
      case MCU_CMD_LAUNCH:
        // Firmware-driven DISPATCH is an RTL-firmware path: this model does
        // not execute RV32I or kick the CP ring, so report the same explicit
        // unsupported error as MEM_READ instead of pretending to launch.
        mcuMboxOut = 0xffffffffu;
        mcuMboxOutError = 1;
        mcuMboxOutStatus = 1;
        break;
      case MCU_CMD_IRQ_MODE:
        // Commands are processed synchronously in this model; there is no
        // asynchronous mailbox IRQ to switch.  Report the requested mode.
        mcuMboxOut = arg & 1u;
        break;
      case MCU_CMD_IRQ_STATS:
        mcuMboxOut = 0;
        break;
      default:
        mcuMboxOut = 0xdead0000u | (mcuMboxOpcode << 8) | (arg & 0xff);
        mcuMboxOutError = 1;
        mcuMboxOutStatus = 1;
        break;
    }

    mcuHeartbeat++;
    mcuMboxInValid = 0;
    mcuMboxOutValid = 1;
}

Tick
AuroraGPU::read(PacketPtr pkt)
{
    const Addr offset = pkt->getAddr() - pioAddr;
    const unsigned size = pkt->getSize();
    if (size == 4) {
        const uint32_t value = readReg32(static_cast<uint32_t>(offset));
        pkt->makeResponse();
        pkt->setLE<uint32_t>(value);
    } else if (size == 8) {
        const uint64_t lo = readReg32(static_cast<uint32_t>(offset));
        const uint64_t hi = readReg32(static_cast<uint32_t>(offset + 4));
        pkt->makeResponse();
        pkt->setLE<uint64_t>(lo | (hi << 32));
    } else {
        pkt->makeResponse();
    }
    DPRINTF(AuroraGPU, "BAR0 read 0x%x size %u\n", offset, size);
    return pioDelay;
}

Tick
AuroraGPU::write(PacketPtr pkt)
{
    const Addr offset = pkt->getAddr() - pioAddr;
    const unsigned size = pkt->getSize();
    if (size == 4) {
        const uint32_t value = pkt->getLE<uint32_t>();
        pkt->makeResponse();
        writeReg32(static_cast<uint32_t>(offset), value);
        DPRINTF(AuroraGPU, "BAR0 write 0x%x = 0x%x\n", offset, value);
    } else if (size == 8) {
        const uint64_t value = pkt->getLE<uint64_t>();
        pkt->makeResponse();
        writeReg32(static_cast<uint32_t>(offset),
                   static_cast<uint32_t>(value));
        writeReg32(static_cast<uint32_t>(offset + 4),
                   static_cast<uint32_t>(value >> 32));
        DPRINTF(AuroraGPU, "BAR0 write 0x%x = 0x%llx\n", offset,
                (unsigned long long)value);
    } else {
        pkt->makeResponse();
    }
    return pioDelay;
}

void
AuroraGPU::clearLegacyStatus(uint32_t bits)
{
    status &= ~bits;
}

void
AuroraGPU::setLegacyDone()
{
    status |= STATUS_DONE;
    fenceAck = fenceSeq;
    irqStatus |= CP_IRQ_DONE;
}

void
AuroraGPU::kickLegacy()
{
    if (busy) {
        pendingLegacy = true;
        return;
    }
    pendingLegacy = false;
    busy = true;
    status = (status | STATUS_BUSY) & ~(STATUS_DONE | STATUS_FAULT);
    irqStatus = 0;
    if (!launchEvent.scheduled())
        schedule(launchEvent, curTick() + pioDelay);
}

void
AuroraGPU::kickRing()
{
    if (busy) {
        pendingRing = true;
        return;
    }
    pendingRing = false;
    busy = true;
    status = (status | STATUS_BUSY) & ~(STATUS_DONE | STATUS_FAULT);
    if (!launchEvent.scheduled())
        schedule(launchEvent, curTick() + pioDelay);
}

void
AuroraGPU::processLaunch()
{
    if (!busy)
        return;

    completion = Completion();
    if (cpEnabled) {
        completion.cp = true;
        processRing();
    } else {
        processLegacyLaunch();
    }

    const uint64_t cycles = std::max<uint64_t>(completion.cycles, 1);
    const Tick delay = std::max<Tick>(static_cast<Tick>(cycles * gpuCycle),
                                      static_cast<Tick>(1));
    schedule(doneEvent, curTick() + delay);
}

void
AuroraGPU::processLegacyLaunch()
{
    completion.cp = false;
    aurora::LaunchConfig cfg;
    cfg.codeAddr = codeAddr;
    cfg.constAddr = constAddr;
    cfg.constSize = kernelOptions.constBytes;
    cfg.entry = entry;
    cfg.grid[0] = grid;
    cfg.grid[1] = 1;
    cfg.grid[2] = 1;
    cfg.block[0] = block;
    cfg.block[1] = 1;
    cfg.block[2] = 1;
    cfg.smemBytes = 0;
    runKernel(cfg);
}

void
AuroraGPU::runKernel(const aurora::LaunchConfig &config)
{
    aurora::Kernel kernel(*this, config, kernelOptions);
    const aurora::KernelStats ks = kernel.run();
    recordKernel(ks);
    completion.cycles += ks.cycles;
    if (!ks.ok) {
        completion.fault = true;
        completion.faultCode =
            ks.fault.code == aurora::FaultCode::NONE
                ? 1
                : static_cast<uint32_t>(ks.fault.code);
        completion.faultPc = ks.fault.pc;
        lastFaultCode = completion.faultCode;
        lastFaultPc = ks.fault.pc;
        DPRINTF(AuroraGPU, "kernel fault: %s\n", ks.fault.str());
    }
}

void
AuroraGPU::recordKernel(const aurora::KernelStats &ks)
{
    lastKernelStats = ks;
    stats.launches++;
    stats.workgroups += ks.workgroups;
    stats.warpInstructions += ks.instructions;
    stats.laneInstructions += ks.laneInstructions;
    stats.modeledCycles += ks.cycles;
    stats.busyCycles += ks.busyCycles;
    stats.dmaReads = dmaReadsTotal;
    stats.dmaWrites = dmaWritesTotal;
    stats.dmaReadBytes = dmaReadBytesTotal;
    stats.dmaWriteBytes = dmaWriteBytesTotal;
    stats.dmaLatency = dmaLatencyTicks;

    stats.aluInstructions += ks.aluInsts;
    stats.fpInstructions += ks.fpInsts;
    stats.lsuInstructions += ks.lsuInsts;
    stats.ctrlInstructions += ks.ctrlInsts;
    stats.mmaInstructions += ks.mmaInsts;
    stats.globalMemInstructions += ks.globalMemInsts;
    stats.globalLineOps += ks.globalLineOps;
    stats.globalLineHits += ks.globalLineHits;
    stats.globalLineMisses += ks.globalLineMisses;
    stats.globalWideStoreWords += ks.globalWideStoreLaneWords;
    stats.sharedMemInstructions += ks.sharedMemInsts;
    stats.sharedLineOps += ks.sharedLineOps;
    stats.barrierOps += ks.barrierOps;
    stats.codeLines += ks.codeLines;
    stats.memoryStallCycles += ks.memoryStallCycles;
    stats.gem5MissCycles += ks.gem5MissCycles;
    stats.launchCycles += ks.launchCycles;
    stats.l1Hits += ks.l1Hits;
    stats.l1Misses += ks.l1Misses;
    stats.l2Hits += ks.l2Hits;
    stats.l2Misses += ks.l2Misses;
    stats.dramRequests += ks.dramRequests;
    stats.l1MshrStallCycles += ks.l1MshrStallCycles;
    stats.l2MshrStallCycles += ks.l2MshrStallCycles;
    stats.queueStallCycles += ks.queueStallCycles;
    stats.scoreboardStallCycles += ks.scoreboardStallCycles;
    stats.dramBusyCycles += ks.dramBusyCycles;

    gpuCyclesTotal += ks.cycles;
    gpuInstructionsTotal += ks.instructions;
    gpuLaneInstructionsTotal += ks.laneInstructions;
    gpuWorkgroupsTotal += ks.workgroups;
    gpuBusyCyclesTotal += ks.busyCycles;

    if (!ks.ok)
        stats.kernelFaults++;
}

bool
AuroraGPU::readRingHeader(uint32_t head, uint64_t &word0, uint64_t &word1)
{
    if (cpRingSize < 64 || (cpRingSize & (cpRingSize - 1)) != 0 ||
        (cpRingBase & 0x3f) != 0)
        return false;
    const uint32_t offset = head & (cpRingSize - 1);
    const uint64_t addr = static_cast<uint64_t>(cpRingBase) + offset;
    return readGuest64(addr, word0) && readGuest64(addr + 8, word1);
}

void
AuroraGPU::cpFault(uint32_t code, const std::string &message)
{
    if (completion.cpFaultCode != 0)
        return;
    completion.cpFaultCode = code;
    completion.fault = true;
    lastFaultCode = code;
    DPRINTF(AuroraGPU, "CP fault 0x%x: %s\n", code, message);
}

void
AuroraGPU::runDispatch(uint64_t descAddr, uint32_t descSize, uint32_t flags)
{
    if (descSize != 64) {
        cpFault(0x40, "DISPATCH descriptor size is not 64");
        return;
    }
    uint8_t desc[64];
    for (unsigned i = 0; i < 64; i += 8) {
        uint64_t word = 0;
        if (!readGuest64(descAddr + i, word)) {
            cpFault(0x41, "DISPATCH descriptor read failed");
            return;
        }
        for (unsigned b = 0; b < 8; b++)
            desc[i + b] = (word >> (8 * b)) & 0xff;
    }

    aurora::LaunchConfig cfg;
    const uint64_t code = le64(desc + 0x00);
    cfg.codeAddr = code & 0xffffffffull;
    cfg.codeSize = le32(desc + 0x08);
    cfg.entry = le32(desc + 0x0c);
    cfg.constAddr = le64(desc + 0x10) & 0xffffffffffull;
    cfg.constSize = le32(desc + 0x18);
    cfg.smemBytes = le32(desc + 0x1c);
    cfg.grid[0] = le32(desc + 0x20);
    cfg.grid[1] = le32(desc + 0x24);
    cfg.grid[2] = le32(desc + 0x28);
    cfg.block[0] = le32(desc + 0x2c);
    cfg.block[1] = le32(desc + 0x30);
    cfg.block[2] = le32(desc + 0x34);

    if ((code >> 32) != 0) {
        cpFault(0x41, "DISPATCH code address does not fit in 32 bits");
        return;
    }
    const uint64_t totalWg = cfg.totalWorkgroups();
    if (totalWg == 0 || totalWg > 65535) {
        cpFault(0x41, "DISPATCH workgroup count is outside 1..65535");
        return;
    }
    const uint32_t totalThreads = cfg.totalThreads();
    if (totalThreads == 0 || totalThreads > 128) {
        cpFault(0x41, "DISPATCH thread count is outside 1..128");
        return;
    }
    (void)flags;
    runKernel(cfg);
}

void
AuroraGPU::processRing()
{
    completion.cp = true;
    if (!cpEnabled) {
        cpFault(0x42, "command ring is not enabled");
        return;
    }
    if (cpRingSize < 64 || (cpRingSize & (cpRingSize - 1)) != 0 ||
        (cpRingBase & 0x3f) != 0) {
        cpFault(0x42, "invalid ring base/size");
        return;
    }
    if (static_cast<uint32_t>(cpRingTail - cpRingHead) > cpRingSize) {
        cpFault(0x42, "ring overrun");
        return;
    }

    uint32_t head = cpRingHead;
    uint32_t commands = 0;
    while (head != cpRingTail && commands < 4096) {
        uint64_t word0 = 0, word1 = 0;
        if (!readRingHeader(head, word0, word1)) {
            cpFault(0x43, "ring header read failed");
            break;
        }
        uint8_t hdr[16];
        for (unsigned b = 0; b < 8; b++) {
            hdr[b] = (word0 >> (8 * b)) & 0xff;
            hdr[8 + b] = (word1 >> (8 * b)) & 0xff;
        }
        const uint32_t opcode = le32(hdr + 0);
        const uint16_t flags = static_cast<uint16_t>(
            hdr[4] | (hdr[5] << 8));
        const uint16_t size = static_cast<uint16_t>(
            hdr[6] | (hdr[7] << 8));
        const uint64_t payload = le64(hdr + 8);

        bool retired = true;
        switch (opcode) {
          case CP_NOP:
            break;
          case CP_DISPATCH:
            if (size != 64) {
                cpFault(0x40, "DISPATCH size is not 64");
                retired = false;
            } else {
                runDispatch(payload, size, flags);
                if (completion.cpFaultCode)
                    retired = false;
            }
            break;
          case CP_FENCE:
            cpFenceAck = std::max(cpFenceAck, payload);
            cpIrqStatus |= CP_IRQ_FENCE;
            break;
          case CP_WAIT:
            if (cpFenceAck < payload) {
                cpFault(0x44, "WAIT sequence cannot be satisfied");
                retired = false;
            }
            break;
          case CP_TIMESTAMP:
            if (!writeGuest64(payload, gpuCyclesTotal + completion.cycles)) {
                cpFault(0x43, "TIMESTAMP write failed");
                retired = false;
            }
            break;
          case CP_WRITE_REG: {
            const uint32_t offset = static_cast<uint32_t>(payload >> 32);
            if (offset < cpScratch.size())
                cpScratch[offset] = static_cast<uint32_t>(payload);
            break;
          }
          case CP_DRAW:
          case CP_COPY:
          case CP_FILL:
            cpFault(0x40, "command is not modeled by the gem5 GPU device");
            retired = false;
            break;
          default:
            cpFault(0x40, "unknown command opcode");
            retired = false;
            break;
        }

        stats.cpCommands += 1;
        if (!retired)
            break;
        head += 16;
        if (flags & 1) {
            cpFenceAck = std::max(cpFenceAck, cpFenceSeq);
            cpIrqStatus |= CP_IRQ_FENCE;
        }
        if (flags & 2)
            cpIrqStatus |= CP_IRQ_DONE;
    }

    completion.cpHead = head;
    completion.cpFenceAck = cpFenceAck;
    completion.cpIrqStatus = cpIrqStatus;
}

void
AuroraGPU::raiseInterrupt()
{
    if (!platform)
        return;
    const bool legacyPending = (irqStatus & irqMask & 0x7) != 0;
    const bool cpPending = (cpIrqStatus & cpIrqMask & 0x7) != 0;
    if (legacyPending || cpPending)
        platform->postPciInt(interruptId);
    else
        platform->clearPciInt(interruptId);
}

void
AuroraGPU::processDone()
{
    busy = false;
    status &= ~STATUS_BUSY;
    if (completion.fault) {
        status |= STATUS_FAULT;
        irqStatus |= CP_IRQ_FAULT;
        lastFaultCode = completion.faultCode ? completion.faultCode
                                             : completion.cpFaultCode;
        lastFaultPc = completion.faultPc;
    } else {
        setLegacyDone();
    }

    if (completion.cp) {
        cpRingHead = completion.cpHead;
        cpFenceAck = completion.cpFenceAck;
        cpIrqStatus |= completion.cpIrqStatus;
        if (completion.cpFaultCode)
            cpFaultCode = completion.cpFaultCode;
        else if (completion.fault)
            cpFaultCode = completion.faultCode ? completion.faultCode : 0x46;
    }

    raiseInterrupt();

    if (pendingLegacy) {
        pendingLegacy = false;
        kickLegacy();
    } else if (pendingRing) {
        pendingRing = false;
        kickRing();
    }
}

} // namespace gem5
