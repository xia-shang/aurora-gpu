/*
 * Aurora GPU gem5 device model.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef __DEV_AURORA_AURORA_GPU_HH__
#define __DEV_AURORA_AURORA_GPU_HH__

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "dev/aurora/aurora_isa.hh"
#include "dev/dma_device.hh"
#include "dev/platform.hh"
#include "params/AuroraGPU.hh"
#include "sim/eventq.hh"

namespace gem5
{

class AuroraGPU : public DmaDevice, public aurora::GuestMem
{
  public:
    PARAMS(AuroraGPU);
    AuroraGPU(const Params &p);
    ~AuroraGPU() override = default;

    void init() override;

    // PioDevice
    Tick read(PacketPtr pkt) override;
    Tick write(PacketPtr pkt) override;
    AddrRangeList getAddrRanges() const override;

    // aurora::GuestMem
    bool read(uint64_t addr, unsigned size, void *data) override;
    bool write(uint64_t addr, unsigned size, const void *data) override;
    bool contains(uint64_t addr, unsigned size) const override;
    uint64_t lastAccessTicks() const override { return lastDmaAccessTicks; }

  private:
    // ---------------------------------------------------------------- state
    const Addr pioAddr;
    const Addr pioSize;
    const Tick pioDelay;
    Platform *const platform;
    const int interruptId;
    RequestorID requestorId = 0;

    // Latency of the most recent atomic-DMA access, in host ticks.  The
    // calibrated timing model converts this to GPU cycles for memory stalls.
    uint64_t lastDmaAccessTicks = 0;

    // Model knobs.
    aurora::KernelOptions kernelOptions;
    std::string timingModeName;

    // Legacy host register file.
    uint32_t status = 0;          // bit0 busy, bit1 done, bit2 fault
    uint32_t control = 0;
    uint32_t codeAddr = 0;
    uint32_t constAddr = 0;
    uint32_t grid = 1;
    uint32_t block = 32;
    uint32_t entry = 0;
    uint32_t fenceSeq = 0;
    uint32_t fenceAck = 0;
    uint32_t irqStatus = 0;
    uint32_t irqMask = 0;
    uint32_t scratch = 0;

    // Command processor window.
    uint32_t cpEnabled = 0;
    uint32_t cpRingBase = 0;
    uint32_t cpRingSize = 0;
    uint32_t cpRingTail = 0;
    uint32_t cpRingHead = 0;
    uint64_t cpFenceSeq = 0;
    uint64_t cpFenceAck = 0;
    uint32_t cpIrqStatus = 0;
    uint32_t cpIrqMask = 0;
    uint32_t cpFaultCode = 0;
    uint32_t cpRopPassed = 0;
    std::array<uint32_t, 8> cpScratch{};

    // GPU firmware/front-end MCU (PicoRV32 in RTL). The gem5 model provides a
    // functional view of the firmware-visible control plane: boot/reset,
    // heartbeat, mailbox command/reply, context state, and the host-visible
    // MCU window. Ring execution itself is delegated to the existing CP path;
    // the RTL firmware is the end-to-end MCU->CP implementation.
    uint32_t mcuEnabled = 0;
    uint32_t mcuFwReady = 0;
    uint32_t mcuTrap = 0;
    uint32_t mcuHeartbeat = 0;
    uint32_t mcuMboxIn = 0;
    uint32_t mcuMboxOpcode = 0;
    uint32_t mcuMboxInValid = 0;
    uint32_t mcuMboxOut = 0;
    uint32_t mcuMboxOutValid = 0;
    uint32_t mcuMboxOutError = 0;
    uint32_t mcuMboxOutStatus = 0;
    uint32_t mcuIrqMask = 0;
    uint32_t mcuContext = 0;
    uint32_t mcuContextSwitches = 0;
    uint32_t mcuPreempt = 0;
    uint32_t mcuCpOwner = 0;
    uint32_t mcuRamAddr = 0;
    uint32_t mcuRamData = 0;
    uint32_t mcuMemBaseLo = 0;
    uint32_t mcuMemBaseHi = 0;

    // Completion bookkeeping.
    bool busy = false;
    bool pendingLegacy = false;
    bool pendingRing = false;

    struct Completion
    {
        bool cp = false;
        bool fault = false;
        uint64_t cycles = 0;
        uint32_t cpHead = 0;
        uint64_t cpFenceAck = 0;
        uint32_t cpIrqStatus = 0;
        uint32_t cpFaultCode = 0;
        uint32_t faultCode = 0;
        uint32_t faultPc = 0;
        std::string message;
    } completion;

    // Interface clock: one GPU cycle in host ticks.
    Tick gpuCycle;

    // Cumulative counters exposed through the gem5-only MMIO diagnostic window.
    uint64_t gpuCyclesTotal = 0;
    uint64_t gpuInstructionsTotal = 0;
    uint64_t gpuLaneInstructionsTotal = 0;
    uint64_t gpuWorkgroupsTotal = 0;
    uint64_t gpuBusyCyclesTotal = 0;
    uint64_t dmaReadsTotal = 0;
    uint64_t dmaWritesTotal = 0;
    uint64_t dmaReadBytesTotal = 0;
    uint64_t dmaWriteBytesTotal = 0;
    uint64_t dmaLatencyTicks = 0;
    uint32_t lastFaultCode = 0;
    uint32_t lastFaultPc = 0;
    aurora::KernelStats lastKernelStats;

    EventFunctionWrapper launchEvent;
    EventFunctionWrapper doneEvent;

    // ------------------------------------------------------------- helpers
    uint32_t readReg32(uint32_t offset);
    void writeReg32(uint32_t offset, uint32_t value);
    bool readGuest(uint64_t addr, unsigned size, void *data);
    bool writeGuest(uint64_t addr, unsigned size, const void *data);
    bool readGuest32(uint64_t addr, uint32_t &value);
    bool readGuest64(uint64_t addr, uint64_t &value);
    bool writeGuest64(uint64_t addr, uint64_t value);

    void kickLegacy();
    void kickRing();
    void processLaunch();
    void processLegacyLaunch();
    void processRing();
    void processDone();

    void recordKernel(const aurora::KernelStats &stats);
    void applyTimingOptions(const Params &p);
    void raiseInterrupt();
    void clearLegacyStatus(uint32_t bits);
    void setLegacyDone();

    void cpFault(uint32_t code, const std::string &message);
    void mcuProcessCommand();
    void runDispatch(uint64_t descAddr, uint32_t descSize, uint32_t flags);
    void runKernel(const aurora::LaunchConfig &config);

    bool readRingHeader(uint32_t head, uint64_t &word0, uint64_t &word1);
    static uint32_t le32(const uint8_t *p);
    static uint64_t le64(const uint8_t *p);

    // ---------------------------------------------------------------- stats
    struct AuroraGPUStats : public statistics::Group
    {
        AuroraGPUStats(AuroraGPU *parent);

        statistics::Scalar launches;
        statistics::Scalar kernelFaults;
        statistics::Scalar workgroups;
        statistics::Scalar warpInstructions;
        statistics::Scalar laneInstructions;
        statistics::Scalar modeledCycles;
        statistics::Scalar busyCycles;
        statistics::Scalar dmaReads;
        statistics::Scalar dmaWrites;
        statistics::Scalar dmaReadBytes;
        statistics::Scalar dmaWriteBytes;
        statistics::Scalar dmaLatency;
        statistics::Scalar cpCommands;

        // Timing-model counters (docs/10-gem5.md §5).
        statistics::Scalar aluInstructions;
        statistics::Scalar fpInstructions;
        statistics::Scalar lsuInstructions;
        statistics::Scalar ctrlInstructions;
        statistics::Scalar mmaInstructions;
        statistics::Scalar globalMemInstructions;
        statistics::Scalar globalLineOps;
        statistics::Scalar globalLineHits;
        statistics::Scalar globalLineMisses;
        statistics::Scalar globalWideStoreWords;
        statistics::Scalar sharedMemInstructions;
        statistics::Scalar sharedLineOps;
        statistics::Scalar barrierOps;
        statistics::Scalar codeLines;
        statistics::Scalar memoryStallCycles;
        statistics::Scalar gem5MissCycles;
        statistics::Scalar launchCycles;
        // V3 queued-hierarchy counters.
        statistics::Scalar l1Hits;
        statistics::Scalar l1Misses;
        statistics::Scalar l2Hits;
        statistics::Scalar l2Misses;
        statistics::Scalar dramRequests;
        statistics::Scalar l1MshrStallCycles;
        statistics::Scalar l2MshrStallCycles;
        statistics::Scalar queueStallCycles;
        statistics::Scalar scoreboardStallCycles;
        statistics::Scalar dramBusyCycles;
    };

    AuroraGPUStats stats;
};

} // namespace gem5

#endif // __DEV_AURORA_AURORA_GPU_HH__
