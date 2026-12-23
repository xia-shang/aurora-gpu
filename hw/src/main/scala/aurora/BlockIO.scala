package aurora

import chisel3._
import chisel3.experimental.ExtModule
import chisel3.util.Decoupled

/** G4.2b ECC fault-injection control.
  *
  * `valid` arms the injection for the line at `addr`; the next L2 read of
  * that line flips `bit` (and `bit + 1` when `double` is set) of the stored
  * 64-byte ECC codeword before decode. A single flip is a correctable error
  * (logged, data returned corrected); a double flip is uncorrectable (the
  * line is dropped and the sticky fault is set). Injection never changes the
  * ECC code itself, so the decoder observes a real syndrome.
  */
class L2EccInject(c: AuroraConfig) extends Bundle {
  val valid = Bool()
  val double = Bool()
  val addr = UInt(c.addrBits.W)
  val bit = UInt(10.W)         // bit index within the 64/128-byte line
}

/** Named IO of the shared [[L2]] cache.
  *
  * The real module and the [[L2BlackBox]] stub both declare exactly this
  * bundle, so the top-level port list of the separately elaborated block
  * (`build/rtl-blocks/L2.sv`) is the ABI the `AuroraTop` blackbox instance
  * connects to. Extract the fields here instead of in an anonymous `IO(...)`
  * so the two declarations cannot drift.
  */
class L2IO(c: AuroraConfig) extends Bundle {
  val in = Flipped(new AuroraMemPort(c))
  val mem = new AuroraMemPort(c)
  /** One-cycle perf-counter clear pulse (host `PERF_CTL`). */
  val perfClear = Input(Bool())
  /** Pulse: write dirty lines back, then assert `flushDone`. */
  val flushStart = Input(Bool())
  /** Pulse: drop every cached line (dirty data is discarded). */
  val invalidate = Input(Bool())
  val flushBusy = Output(Bool())
  val flushDone = Output(Bool())
  /** G4.3 coherent host-write aperture: the host holds `valid`/`addr` while
    * the L2 writes back a dirty line (if any) and invalidates the matching
    * line, then asserts `done`. Device requests are not accepted from the
    * cycle `valid` rises until it falls, so a fill cannot race the host
    * store into the same line. */
  val coh = Flipped(new HostCohPort(c))
  /** G4.3 host-coherence FSM state, for integration debug/tests. */
  val dbgCohState = Output(UInt(3.W))
  /** G4.2b SECDED fault injection (host `L2_ECC_*` window). */
  val eccInject = Input(new L2EccInject(c))
  /** Clear the sticky ECC fault and (re)arm injection from host control. */
  val eccClearFault = Input(Bool())
  /** A3b external-port FR-FCFS-like scheduler enable (host `L2_QOS_CTL`). */
  val qosEnable = Input(Bool())
  /** G4.2f cache-policy hints (validated host `L2_POLICY_CTL` [1:0]):
    * 0 = default write-back/allocate-on-read, 1 = streaming/evict-first,
    * 2 = no-allocate/write-through. Reserved value 3 is rejected by the host
    * validation block and never reaches the cache. */
  val policy = Input(UInt(2.W))
  /** Clear the sticky sideband rejection fault (host `L2X_CTL` bit6). */
  val sidebandClear = Input(Bool())
  /** Clear the per-request sideband request/reject counters (bits [7]). */
  val sidebandClearCounters = Input(Bool())
  /** G4.2f ECC scrub-on-read enable (host `L2_SCRUB_CTL` bit0, reset 1). */
  val scrubEnable = Input(Bool())
  /** G4.2f test/integration fault indication for the next scrub writeback. */
  val scrubFaultInject = Input(Bool())
  /** Clear the sticky scrub-fault latch (host `L2_SCRUB_CTL` bit1). */
  val scrubClearFault = Input(Bool())
  /** Cycle-accurate counters for the perf window (docs/perf.md). */
  val stats = Output(new L2Stats)
}

/** L2 performance/geometry counters (the `0x1300`/`0x13b0` host windows). */
class L2Stats extends Bundle {
  val requests = UInt(32.W)
  val reads = UInt(32.W)
  val readHits = UInt(32.W)
  val readMisses = UInt(32.W)
  val writes = UInt(32.W)
  val writeHits = UInt(32.W)
  val writeMisses = UInt(32.W)
  val atomics = UInt(32.W)
  val writebacks = UInt(32.W)
  val memReqs = UInt(32.W)
  val memReads = UInt(32.W)
  val memWrites = UInt(32.W)
  val memReadBytes = UInt(32.W)
  val memWriteBytes = UInt(32.W)
  val flushCycles = UInt(32.W)
  // G4.2 geometry and cache-structure counters.
  val sets = UInt(32.W)
  val ways = UInt(32.W)
  val mshrEntries = UInt(32.W)
  val evictions = UInt(32.W)
  val mshrAllocs = UInt(32.W)
  val mshrMerges = UInt(32.W)
  val mshrFull = UInt(32.W)
  val hitUnderMiss = UInt(32.W)
  // Documented stubs: no ECC and no banking in this slice.
  val eccCorrected = UInt(32.W)
  val eccUncorrected = UInt(32.W)
  val banks = UInt(32.W)
  // G4.2b sectors and SECDED ECC.
  val sectorBytes = UInt(32.W)
  val sectorWritebacks = UInt(32.W)
  val sectorPartialWrites = UInt(32.W)
  val eccFault = UInt(32.W)
  // G4.2b zero/constant sector compression.
  val compSectors = UInt(32.W)
  val compLines = UInt(32.W)
  val compDecompressions = UInt(32.W)
  val compAvoidedWrites = UInt(32.W)
  val compAvoidedReads = UInt(32.W)
  // G4.3 host-coherence counters.
  val cohWrites = UInt(32.W)
  val cohHits = UInt(32.W)
  val cohWritebacks = UInt(32.W)
  val cohInvalidations = UInt(32.W)
  val cohWaitCycles = UInt(32.W)
  // G4.2c hashed slices. `slices` is the configured slice count (1/2/4/8/16);
  // the per-slice counter vectors cover all 16 slots (unused slots read zero).
  // The wrapper sums the scalar counters above.
  val slices = UInt(32.W)
  val sliceRequests = Vec(16, UInt(32.W))
  val sliceHits = Vec(16, UInt(32.W))
  val sliceMisses = Vec(16, UInt(32.W))
  val sliceFills = Vec(16, UInt(32.W))
  val sliceEvictions = Vec(16, UInt(32.W))
  // A3b pipelined fabric counters. `maxOutstanding`/`busyCycles`/etc. are
  // cache-wide in a sliced wrapper; the last three vectors are per slice.
  val pipeEnabled = UInt(32.W)
  val pipeDepth = UInt(32.W)
  val maxOutstanding = UInt(32.W)
  val busyCycles = UInt(32.W)
  val respCycles = UInt(32.W)
  val respCount = UInt(32.W)
  val inflightCycles = UInt(32.W)
  val conflictStalls = UInt(32.W)
  val depthStalls = UInt(32.W)
  val sliceBusyCycles = Vec(16, UInt(32.W))
  val sliceMaxOutstanding = Vec(16, UInt(32.W))
  val sliceRespCycles = Vec(16, UInt(32.W))
  // A3b external-port scheduler (FR-FCFS-like row/priority/age) counters and
  // banked-slice concurrency evidence.
  val qosEnabled = UInt(32.W)
  val qosGrants = UInt(32.W)
  val qosRowHits = UInt(32.W)
  val qosRowMisses = UInt(32.W)
  val qosReadPicks = UInt(32.W)
  val qosWritePicks = UInt(32.W)
  val qosAtomicPicks = UInt(32.W)
  val qosAgePicks = UInt(32.W)
  val bankParallelCycles = UInt(32.W)
  val bankConflictCycles = UInt(32.W)
  // G4.2f cache-policy hints and ECC scrub-on-read evidence.
  val policyEvictFirst = UInt(32.W)
  val policyBypass = UInt(32.W)
  // G4.2g.2 per-request cache-policy sideband evidence.
  val policySidebandReqs = UInt(32.W)
  val policySidebandRejects = UInt(32.W)
  val policySidebandFault = UInt(32.W)
  // G4.2g.2 L2 line geometry (64/128 B) and 128 B external beat count.
  val lineBytes = UInt(32.W)
  val lineBeats = UInt(32.W)
  val eccScrubsScheduled = UInt(32.W)
  val eccScrubsCompleted = UInt(32.W)
  val eccScrubArrayRepairs = UInt(32.W)
  val eccScrubFaults = UInt(32.W)
  val eccScrubPending = UInt(32.W)
  val eccScrubFault = UInt(32.W)
  // G3.5d opt-in sector-fill MSHR evidence (zero when sectorFill=false).
  val sectorReads = UInt(32.W)
  val sectorHits = UInt(32.W)
  val sectorMisses = UInt(32.W)
  val sectorFillReqs = UInt(32.W)
  val sectorFillRequested = UInt(32.W)
  val sectorInstalls = UInt(32.W)
  val sectorReplays = UInt(32.W)
  val sectorPartialFills = UInt(32.W)
  val sectorPartialInstalls = UInt(32.W)
  val sectorUpgrades = UInt(32.W)
  val sectorMaskMerges = UInt(32.W)
}

/** Named IO of the [[GpuMcu]] firmware/front-end processor. */
class GpuMcuIO(c: AuroraConfig) extends Bundle {
  /** Host CSR window (top gates it to the MCU address range). */
  val host = Flipped(new HostBus)
  /** Aperture into GPU/system memory, joined to the top-level arbiter. */
  val mem = new AuroraMemPort(c)
  /** Device-IOMMU page walker (one extra top-level master). */
  val iommuMem = new AuroraMemPort(c)
  /** Device-IOMMU PASID-table loader (one extra top-level master). */
  val iommuPtMem = new AuroraMemPort(c)
  /** CP configuration shadow (used when `cpOwner` is set). */
  val cp = Output(new McuCpCtrl(c))
  /** CP status observed by the firmware. */
  val cpStatus = Input(new McuCpStatus(c))
  /** MCU is the CP configuration owner. */
  val cpOwner = Output(Bool())
  /** Interrupt to the host (mailbox reply / trap; gated by IRQ_MASK). */
  val irq = Output(Bool())
  /** One-cycle legacy direct-launch doorbell (bring-up path). */
  val gpuLaunch = Output(Bool())
  /** AuroraTop legacy STATUS register (busy/done/fault). */
  val gpuStatus = Input(UInt(32.W))
  /** Sticky trap for debug visibility. */
  val dbgTrap = Output(Bool())
  /** External remote/device-TLB invalidation inputs for the MCU aperture
    * device IOMMU (from the opt-in [[TlbInvalidation]] protocol). */
  val iommuInvAll = Input(Bool())
  val iommuInvPasid = Input(Bool())
  val iommuInvPasidVal = Input(UInt(DeviceIommu.PASID_BITS.W))
  /** One-cycle acknowledge after the device IOMMU applied the invalidation. */
  val iommuInvAck = Output(Bool())
  /** G4.4.4b opt-in MCU shared-MMU path (only with `c.mcuSharedMmu`):
    * the MCU aperture borrows a tagged port of the top-level [[SharedMmu]]
    * service and forwards local table-reload/IOMMU flush requests into the
    * shared shootdown controller. */
  val iommuSharedReq =
    if (c.mcuSharedMmu) Some(Decoupled(new SharedMmuReq)) else None
  val iommuSharedResp =
    if (c.mcuSharedMmu) Some(Flipped(Decoupled(new SharedMmuResp))) else None
  val iommuSharedFlush =
    if (c.mcuSharedMmu) Some(Output(Bool())) else None
  val iommuSharedFlushAsid =
    if (c.mcuSharedMmu) Some(Output(Bool())) else None
  val iommuSharedFlushAsidVal =
    if (c.mcuSharedMmu) Some(Output(UInt(MMU.ASID_BITS.W))) else None
}

/** Common port surface of the real [[L2]] and its [[L2BlackBox]] stub.
  *
  * `AuroraTop` is generic over this trait so `--monolithic` can swap the
  * blackbox for the real module without touching the wiring.
  */
trait L2Ports {
  def io: L2IO
}

/** Common port surface of the real [[GpuMcu]] and its [[GpuMcuBlackBox]]. */
trait GpuMcuPorts {
  def io: GpuMcuIO
}

/** Separately elaborated L2 stub for block-level top elaboration.
  *
  * The real `build/rtl-blocks/L2.sv` (from [[GenBlocks]]) defines a module of
  * the same name and port list, so simulation and synthesis must be handed
  * both files. `desiredName` is the name the top instantiates.
  */
class L2BlackBox(c: AuroraConfig) extends ExtModule with L2Ports {
  override def desiredName = "L2"
  // The real L2 is a Module, so firtool gives it the implicit `clock`/`reset`
  // ports. An ExtModule has no implicit clock/reset, so declare them; without
  // these two ports the blackbox instance would leave the cache unclocked.
  val clock = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val io = IO(new L2IO(c))
}

/** Separately elaborated [[GpuMcu]] stub, same contract as [[L2BlackBox]]. */
class GpuMcuBlackBox(c: AuroraConfig) extends ExtModule with GpuMcuPorts {
  override def desiredName = "GpuMcu"
  val clock = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val io = IO(new GpuMcuIO(c))
}

// ===========================================================================
// Block elaboration, phase 2: the same contract for the CP, the ROP and the CU.
//
// The three blocks below follow the L2/GpuMcu pattern exactly: the real module
// and its ExtModule stub declare one named IO bundle, the top is generic over
// the port trait, and `--monolithic` swaps the real module back in. See
// docs/20-block-elaboration.md §2 and §7.
// ===========================================================================

/** Named IO of the fixed-function [[ROP]].
  *
  * `ROP` itself declares `IO(new ROPIO(c))`; [[ROPBlackBox]] declares the same
  * bundle. `cfg` is a `Record` (see [[RopConfig]]) whose hardware port names
  * are `fragBase`/`width`/`height`/... so the flattened port list is
  * `io_cfg_fragBase`, `io_cfg_width`, `io_cfg_height`, ...
  */
class ROPIO(c: AuroraConfig) extends Bundle {
  val start = Input(Bool())
  val cfg = Input(new RopConfig(c))
  val busy = Output(Bool())
  /** One-cycle completion pulse. */
  val done = Output(Bool())
  val passed = Output(UInt(32.W))
  /** 0 none, 1 bad config, 2 out-of-range fragment, 3 unsupported config,
    * 4 graphics memory translation fault. */
  val fault = Output(UInt(8.W))
  /** Graphics translation fault from the top-level memory translator (0 none,
    * 4 = Sv39 translation fault). Checked while busy in any wait state. */
  val memFault = Input(UInt(8.W))
  /** Pixels filled by the last fast-clear job (0 for fragment jobs). */
  val cleared = Output(UInt(32.W))
  /** 64-byte line writes issued by the last fast-clear job. */
  val clearLines = Output(UInt(32.W))
  /** Clock cycles from `start` to `done` for the last job. */
  val cycles = Output(UInt(32.W))
  /** G6.3 early-Z: fragments tested / rejected / shaded by the last pass. */
  val zTested = Output(UInt(32.W))
  val zRejected = Output(UInt(32.W))
  val zShaded = Output(UInt(32.W))
  /** G6.3 early-Z: clock cycles of the last early-Z pass (0 for other jobs). */
  val zCycles = Output(UInt(32.W))
  /** G6.3b Hi-Z: tiles built, distinct tiles rejected, fragments skipped by a
    * tile rejection, and the early-Z pass cycles (0 when Hi-Z is disabled). */
  val zHzTiles = Output(UInt(32.W))
  val zHzTilesRejected = Output(UInt(32.W))
  val zHzFragsSkipped = Output(UInt(32.W))
  val zHzCycles = Output(UInt(32.W))
  /** G6.3c multi-level Hi-Z: tiles built and distinct tiles rejected at the
    * 16x16 (L1) and 32x32 (L2) pyramid levels, plus the number of levels
    * built (0 when Hi-Z is disabled, 3 when enabled). */
  val zHzL1Tiles = Output(UInt(32.W))
  val zHzL1TilesRejected = Output(UInt(32.W))
  val zHzL2Tiles = Output(UInt(32.W))
  val zHzL2TilesRejected = Output(UInt(32.W))
  val zHzLevels = Output(UInt(32.W))
  /** G6.9b occlusion query: count added by the last normal ROP job (0 when no
    * query address was armed or on an early-Z/clear job). */
  val queryLast = Output(UInt(32.W))
  /** G6.5j opt-in wide profile per-job evidence counters. */
  val wideJobs = Output(UInt(32.W))
  val wideFastJobs = Output(UInt(32.W))
  val widePairs = Output(UInt(32.W))
  val wideFastFrags = Output(UInt(32.W))
  val wideFallbackFrags = Output(UInt(32.W))
  val wideHazardPairs = Output(UInt(32.W))
  val wideCollisions = Output(UInt(32.W))
  val wideColorSkips = Output(UInt(32.W))
  /** G6.5j continuation quad-group (wideGroup=1) per-job evidence counters. */
  val wide2FastJobs = Output(UInt(32.W))
  val wide2Quads = Output(UInt(32.W))
  val wide2FastFrags = Output(UInt(32.W))
  val wide2FallbackFrags = Output(UInt(32.W))
  val wide2HazardQuads = Output(UInt(32.W))
  val wide2Collisions = Output(UInt(32.W))
  /** G6.5j.3 opt-in wide early-Z pairing per-job evidence counters. */
  val wide3Jobs = Output(UInt(32.W))
  val wide3FastJobs = Output(UInt(32.W))
  val wide3Groups = Output(UInt(32.W))
  val wide3FastFrags = Output(UInt(32.W))
  val wide3PassedFrags = Output(UInt(32.W))
  val wide3FallbackFrags = Output(UInt(32.W))
  val wide3HazardGroups = Output(UInt(32.W))
  val wide3Collisions = Output(UInt(32.W))
  /** G6.5j.4a opt-in wide 4x MSAA early-Z/Hi-Z grouping evidence. Only
    * present in the opt-in AURORA_ROP_WIDE profile so the default block
    * port list and checked-in ABI stay unchanged. */
  val wide4Jobs = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val wide4FastJobs = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val wide4Groups = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val wide4FastFrags = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val wide4PassedFrags = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val wide4RejectedFrags = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val wide4FallbackFrags = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val wide4HazardGroups = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val wide4Collisions = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val wide4HzSkips = if (c.ropWide) Some(Output(UInt(32.W))) else None
  /** Batch 13 G6 full-width ROP breadth per-job evidence (opt-in wide profile). */
  val fullJobs = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val fullGroups = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val fullFastFrags = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val fullFallbackFrags = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val fullHazards = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val fullCollisions = if (c.ropWide) Some(Output(UInt(32.W))) else None
  val fullRejects = if (c.ropWide) Some(Output(UInt(32.W))) else None
  /** G6.5j.4b opt-in per-fragment colour-atomic RMW per-job evidence.
    * Present only in the opt-in AURORA_ROP_ATOM profile so the default ROP
    * block port list and checked-in ABI stay unchanged. */
  val atomJobs = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomFastJobs = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomGroups = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomFastFrags = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomSerialFrags = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomFallbackJobs = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomFallbackFrags = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomLineLoads = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomLineHits = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomLineWrites = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomHazardGroups = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomCollisions = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomUpdates = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomMaskSkips = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomCasOk = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomCasFail = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val atomRejects = if (c.ropAtom) Some(Output(UInt(32.W))) else None
  val mem = new AuroraMemPort(c)
}

/** Per-CU MMU configuration, broadcast from `AuroraTop`'s MMU CSR window.
  *
  * Only present when `c.useMmu`; the stub and the real CU both instantiate it
  * from the same config so the port list cannot drift.
  */
class CuMmuConfig extends Bundle {
  val enable = Input(Bool())
  val satp = Input(UInt(64.W))
  val flush = Input(Bool())
  /** MMU v2: U/S mode (bit0), sstatus.SUM (bit1) and MXR (bit2). */
  val user = Input(Bool())
  val sum = Input(Bool())
  val mxr = Input(Bool())
  /** SFENCE.VMA-with-ASID style flush, pulsed for one cycle. */
  val flushAsid = Input(Bool())
  val flushAsidVal = Input(UInt(MMU.ASID_BITS.W))
  /** Shared-hierarchy cache/fault tags: VMID and the engine context id. */
  val vmid = Input(UInt(8.W))
  val context = Input(UInt(8.W))
}

/** Per-CU cycle counters for the perf window (`docs/perf.md`). */
class CuPerfCounters(c: AuroraConfig) extends Bundle {
  val cyclesActive = UInt(32.W)
  val warpsActiveCycles = UInt(32.W)
  val issued = UInt(32.W)
  val issueSlots = UInt(32.W)
  val schedBubble = UInt(32.W)
  val memStall = UInt(32.W)
  val barStall = UInt(32.W)
  val fetchStall = UInt(32.W)
  val execCycles = UInt(32.W)
  val aluInsts = UInt(32.W)
  val fpInsts = UInt(32.W)
  val memInsts = UInt(32.W)
  val ctrlInsts = UInt(32.W)
  val miscInsts = UInt(32.W)
  val mmaInsts = UInt(32.W)
  val texInsts = UInt(32.W)
  val sysInsts = UInt(32.W)
  // G3.1/G3.6 counters.
  val sbDispatches = UInt(32.W)
  val sbCompletes = UInt(32.W)
  val sbPendingCycles = UInt(32.W)
  val sbMaxPending = UInt(8.W)
  val schedEligible = UInt(32.W)
  val schedGrants = UInt(32.W)
  val smemBankConflicts = UInt(32.W)
  val smemBankAccesses = UInt(32.W)
  val smemBankCycles = UInt(32.W)
  val smemWarpAccesses = UInt(32.W)
  // G3.2/G3.1b opt-in banked RF / operand-collector evidence.
  val rfReads = UInt(32.W)
  val rfUniformReads = UInt(32.W)
  val rfBankConflicts = UInt(32.W)
  val rfConflictCycles = UInt(32.W)
  val rfCollectCycles = UInt(32.W)
  val rfCollectorEntered = UInt(32.W)
  val rfCollectorIssued = UInt(32.W)
  val rfCollectorBypass = UInt(32.W)
  val rfCollectorStalls = UInt(32.W)
  val rfCollectorDiscards = UInt(32.W)
  val rfBankedWrites = UInt(32.W)
  val rfLastInfo = UInt(32.W)
  val warpIssued = Vec(c.warpsPerCU, UInt(32.W))
  val wgDone = UInt(32.W)
  val traceCount = UInt(16.W)
  val traceCap = UInt(16.W)
  val traceOverflow = Bool()
  val traceWg = UInt(32.W)
  val traceKernel = UInt(8.W)
  val traceFlags = UInt(8.W)
  val traceStart = UInt(48.W)
  val traceEnd = UInt(48.W)
  val pcTag = UInt(32.W)
  val pcCount = UInt(32.W)
  val pcEntries = UInt(8.W)
  val l1ReadReqs = UInt(32.W)
  val l1ReadHits = UInt(32.W)
  val l1WriteReqs = UInt(32.W)
  val l1AtomicReqs = UInt(32.W)
  val l1MemReqs = UInt(32.W)
  val l1MemBytes = UInt(32.W)
  // G3.5 v2 L1D sector/MSHR counters.
  val l1ReadMisses = UInt(32.W)
  val l1WriteHits = UInt(32.W)
  val l1SectorReads = UInt(32.W)
  val l1SectorHits = UInt(32.W)
  val l1SectorMisses = UInt(32.W)
  val l1Evictions = UInt(32.W)
  val l1MshrAllocs = UInt(32.W)
  val l1MshrMerges = UInt(32.W)
  val l1MshrFull = UInt(32.W)
  val l1HitUnderMiss = UInt(32.W)
  val l1Sets = UInt(32.W)
  val l1Ways = UInt(32.W)
  val l1MshrEntries = UInt(32.W)
  val l1SectorBytes = UInt(32.W)
  val l1LineBytes = UInt(32.W)
  // G3.5d opt-in L1D sector-fill evidence.
  val l1SectorFillReqs = UInt(32.W)
  val l1SectorFillRequested = UInt(32.W)
  val l1SectorInstalls = UInt(32.W)
  val l1SectorReplays = UInt(32.W)
  val l1SectorPartialFills = UInt(32.W)
  val iReqs = UInt(32.W)
  val iHits = UInt(32.W)
  val iMemReqs = UInt(32.W)
  val iMemBytes = UInt(32.W)
  // G3.5 v2 L1I counters/geometry (aggregate 0x15b0 window).
  val iMisses = UInt(32.W)
  val iLineFills = UInt(32.W)
  val iEvictions = UInt(32.W)
  val iMshrAllocs = UInt(32.W)
  val iMshrMerges = UInt(32.W)
  val iMshrFull = UInt(32.W)
  val iHitUnderMiss = UInt(32.W)
  val iSets = UInt(32.W)
  val iWays = UInt(32.W)
  val iMshrEntries = UInt(32.W)
  val iLineBytes = UInt(32.W)
  // G6.6b texture-unit counters (per-CU window 0x00f0..0x00fc).
  val tmuReqs = UInt(32.W)
  val tmuHits = UInt(32.W)
  val tmuMisses = UInt(32.W)
  val tmuTexels = UInt(32.W)
}

/** G6.6s per-slot texture requester scheduler evidence (opt-in profile).
  *
  * Indexed by requester slot id 0..tmuSlices-1 (round-robin assigned to
  * texture instructions), aggregated over the CUs.
  * `reqs` counts requests accepted from the core's requester slot,
  * `resps` counts responses delivered back to that slot, `texels` counts
  * sampler texel fetches attributed to that slot, and `faults` counts fault
  * responses on that slot.
  */
class TmuSliceSchedStats(c: AuroraConfig) extends Bundle {
  val reqs = Vec(c.tmuSlices, UInt(32.W))
  val resps = Vec(c.tmuSlices, UInt(32.W))
  val texels = Vec(c.tmuSlices, UInt(32.W))
  val faults = Vec(c.tmuSlices, UInt(32.W))
  val reqStallCycles = UInt(32.W)
  val respStallCycles = UInt(32.W)
  val issueWaitCycles = UInt(32.W)
}

/** A3.4a opt-in multi-scheduler warp shell per-CU evidence (only present
  * when `c.schedulers > 1`). Four fixed slots are carried so the optional
  * CU/top port shape does not depend on the configured scheduler count; slots
  * at or above `c.schedulers` are tied to zero.
  */
class SchedShellCuStats extends Bundle {
  val eligible = Vec(4, UInt(32.W))
  val grants = Vec(4, UInt(32.W))
  val issues = Vec(4, UInt(32.W))
  val stalls = Vec(4, UInt(32.W))
}

/** Per-CU post-mortem/debug registers (`DBG_*` host window). */
class CuDebug extends Bundle {
  val pc = UInt(32.W)
  val state = UInt(3.W)
  val inst = UInt(64.W)
  val active = UInt(32.W)
  val flags = UInt(8.W)
  val gpr1 = UInt(32.W)
  val gpr2 = UInt(32.W)
  val gpr8 = UInt(32.W)
  val gpr10 = UInt(32.W)
  val retired = UInt(32.W)
  val storeAddr = UInt(40.W)
  val storeData = UInt(32.W)
  val storeInst = UInt(64.W)
  val pcHist = Vec(8, UInt(32.W))
  val instHist = Vec(8, UInt(64.W))
}

/** Per-CU first-fault record (G7.6b).
  *
  * The CU latches the first fault of a launch and holds it until the next
  * launch. `pc` is the faulting instruction's virtual PC, `lane`/`warp` name
  * the first faulting thread, `addr` is the faulting virtual address (0 when
  * the fault has no memory operand) and `access` is 0 none / 1 load / 2 store
  * / 3 fetch. `code` is the existing ISA/WgDone fault code; no code changes.
  */
class CuFaultRecord extends Bundle {
  val valid = Bool()
  val code = UInt(8.W)
  val pc = UInt(32.W)
  val lane = UInt(6.W)
  val warp = UInt(4.W)
  val addr = UInt(64.W)
  val access = UInt(2.W)
}

/** Named IO of the [[ComputeUnit]].
  *
  * One CU is one top-level block: it contains `SIMTCore` (scheduler, ALU, FPU,
  * MMA), the L1D/L1I caches, the shared memory and its own two-input
  * `MemArbiter`. Those submodules are emitted inside `CU.sv`, never in the
  * top, and are named so they cannot collide with a top-level module of the
  * same class (the top has its own, wider `MemArbiter`).
  *
  * `mmuMem`/`mmuCfg`/`mmuFault` exist only with `c.useMmu`: then `CU.sv`
  * contains an `MMU` instance and `GpuMcu.sv` contains another one, which
  * Verilator rejects as a duplicate definition. The block flow is therefore
  * restricted to `useMmu = false` (the Verilator system model); a SoC block
  * flow must emit `MMU` once (docs/20-block-elaboration.md §7).
  */
class ComputeUnitIO(c: AuroraConfig) extends Bundle {
  val launch = Flipped(Decoupled(new KernelLaunch(c)))
  val done = Decoupled(new WgDone)
  /** Sticky first-fault record for this CU (G7.6b). */
  val faultRecord = Output(new CuFaultRecord)
  val mem = new AuroraMemPort(c)
  /** A2f checkpoint spill/restore stream: a real 64-byte-line memory master
    * joined to the top-level arbiter/L2 path so spill state lives in GPU/system
    * memory and is visible to the CP and the host. */
  val spill = new AuroraMemPort(c)
  /** A2f mid-workgroup checkpoint request and configuration from the CP. */
  val ckptReq = Input(Bool())
  val ckptSpillBase = Input(UInt(c.addrBits.W))
  val ckptSpillSize = Input(UInt(32.W))
  val ckptCtx = Input(UInt(4.W))
  val ckptBusy = Output(Bool())
  val ckptDone = Output(Bool())
  val ckptAccept = Output(Bool())
  val ckptFaultCode = Output(UInt(8.W))
  val ckptMetaWg = Output(UInt(32.W))
  val ckptMetaPc = Output(UInt(32.W))
  val ckptMetaActive = Output(UInt(32.W))
  val ckptMetaWarps = Output(UInt(4.W))
  val ckptMetaStateWords = Output(UInt(32.W))
  val ckptMetaSmemWords = Output(UInt(32.W))
  val ckptMetaBytes = Output(UInt(32.W))
  val ckptMetaCycles = Output(UInt(32.W))
  val ckptRestoreDone = Output(Bool())
  val ckptRestoreFault = Output(Bool())
  val ckptRestoreFaultCode = Output(UInt(8.W))
  val ckptRestoreBytes = Output(UInt(32.W))
  val ckptRestoreWg = Output(UInt(32.W))
  val ckptRestorePc = Output(UInt(32.W))
  // Page-table walk port (only with c.useMmu): one more single-outstanding
  // master, joined into the top-level arbiter so no top-level port is added.
  val mmuMem = if (c.useMmu) Some(new AuroraMemPort(c)) else None
  val mmuCfg = if (c.useMmu) Some(new CuMmuConfig) else None
  val mmuFault = if (c.useMmu) Some(Output(new MmuFault)) else None
  /** Shared GPU translation-service client ports (only with c.sharedMmu). */
  val sharedMmuReq = if (c.sharedMmu) Some(Decoupled(new SharedMmuReq)) else None
  val sharedMmuResp =
    if (c.sharedMmu) Some(Flipped(Decoupled(new SharedMmuResp))) else None
  /** G6.6q shared L1T texture-cache client ports (only with c.sharedL1t).
    * The default single-TMU profile keeps the original singular CU port
    * shape; the opt-in physical 4-TMU profile adds one tagged shared port per
    * physical TMU instead (`physSharedTex*`, absent from default ABIs). */
  val sharedTexReq =
    if (c.sharedL1t && c.physicalTmus == 1)
      Some(Decoupled(new SharedTexReq(c))) else None
  val sharedTexResp =
    if (c.sharedL1t && c.physicalTmus == 1)
      Some(Flipped(Decoupled(new SharedTexResp(c)))) else None
  val sharedTexStats =
    if (c.sharedL1t && c.physicalTmus == 1)
      Some(Input(new SharedTexPortStats)) else None
  val physSharedTexReq =
    if (c.sharedL1t && c.physicalTmus > 1)
      Some(Vec(c.physicalTmus, Decoupled(new SharedTexReq(c)))) else None
  val physSharedTexResp =
    if (c.sharedL1t && c.physicalTmus > 1)
      Some(Vec(c.physicalTmus, Flipped(Decoupled(new SharedTexResp(c))))) else None
  val physSharedTexStats =
    if (c.sharedL1t && c.physicalTmus > 1)
      Some(Vec(c.physicalTmus, Input(new SharedTexPortStats))) else None
  /** G6.6q.4a shared L0 instruction-cache client ports (only with c.sharedL0i). */
  val sharedL0iReq =
    if (c.sharedL0i) Some(Decoupled(new SharedL0IReq(c))) else None
  val sharedL0iResp =
    if (c.sharedL0i) Some(Flipped(Decoupled(new SharedL0IResp(c)))) else None
  val sharedL0iStats =
    if (c.sharedL0i) Some(Input(new SharedL0IPortStats)) else None
  /** G6.6q.4c private-L1I-over-shared-L0I hierarchy invalidation control
    * (only with `c.sharedL0iHier`; default and flat shared-L0I CU ABIs stay
    * unchanged). */
  val sharedL0iL1InvalidateGlobal =
    if (c.sharedL0iHier) Some(Input(Bool())) else None
  val sharedL0iL1InvalidateAddr =
    if (c.sharedL0iHier) Some(Input(UInt(c.addrBits.W))) else None
  val sharedL0iL1InvalidateAddrValid =
    if (c.sharedL0iHier) Some(Input(Bool())) else None
  val sharedL0iInvalidateDrop =
    if (c.sharedL0iHier) Some(Input(Bool())) else None
  /** G6.6q.4b opt-in texture-address MMU control/evidence (only with
    * `textureMmu`). */
  val texMmuCtl = if (c.textureMmu) Some(Input(new TexMmuCtl)) else None
  val texMmuStats =
    if (c.textureMmu) Some(Output(new TexMmuStats)) else None
  /** Global shared-MMU counters for texture TLB hit/walk attribution when
    * both `sharedMmu` and `textureMmu` are enabled. */
  val sharedMmuStats =
    if (c.sharedMmu && c.textureMmu) Some(Input(new SharedMmuStats))
    else None
  /** G6.6s opt-in multi-slice texture requester evidence. */
  val tmuSliceStats =
    if (c.tmuSlices > 1) Some(Output(new TmuSliceSchedStats(c))) else None
  /** G6.9g/rptmux physical 4-TMU/SM memory-arbitration evidence. */
  val physTmuStats =
    if (c.physicalTmus > 1) Some(Output(new TmuPhysicalArbStats)) else None
  val clockCount = Input(UInt(64.W))
  /** Lane-coalescer enable, broadcast from the host CSR file. */
  val coalesceEn = Input(Bool())
  /** G3.2/G3.1b opt-in RF collector runtime enable and clear pulse. */
  val rfCollectorEn = Input(Bool())
  val rfClear = Input(Bool())
  /** A3.2 opt-in scalar/uniform datapath and export-bus ports (only with
    * `c.scalarOn`). The default CU port list is unchanged. */
  val scalarExportReq =
    if (c.scalarOn) Some(Decoupled(new ScalarExportReq)) else None
  val scalarExportEnable =
    if (c.scalarOn) Some(Input(Bool())) else None
  val scalarClear = if (c.scalarOn) Some(Input(Bool())) else None
  val scalarPerf =
    if (c.scalarOn) Some(Output(new ScalarCuCounters)) else None
  /** A3.4a opt-in multi-scheduler warp shell per-CU evidence (only with
    * `schedulers > 1`). The default block ABI is unchanged. */
  val schedShellPerf =
    if (c.schedulers > 1) Some(Output(new SchedShellCuStats)) else None
  /** A3.4b opt-in extended 64-GPR/wave64 RF evidence (only with
    * `c.rfExtended`). The default CU block ABI is unchanged. */
  val rfWavePerf =
    if (c.rfExtended) Some(Output(new RfWaveCuCounters)) else None
  /** One-cycle perf-counter clear pulse (host `PERF_CTL`). */
  val perfClear = Input(Bool())
  /** One-cycle texture-cache invalidate pulse (host `TMU_CTL`). */
  val tmuInvalidate = Input(Bool())
  /** G4.3 GPU-scope fence handshake: request from the core, ack from the top
    * after the L2 drain/writeback and the L1D invalidate have completed. */
  val gpuFenceReq = Output(Bool())
  val gpuFenceAck = Input(Bool())
  /** One-cycle L1D invalidate pulse (the top broadcasts it on a GPU fence). */
  val l1Invalidate = Input(Bool())
  /** G4.4.4a opt-in coherent-I/O invalidation input and one-cycle
    * acknowledgement (only with `c.cohIo`). The pulse flushes L1D, L1I and
    * the texture cache; the default CU port list is unchanged. */
  val cohInvalidate = if (c.cohIo) Some(Input(Bool())) else None
  val cohAck = if (c.cohIo) Some(Output(Bool())) else None
  /** S5.4 opt-in write-back L1D evidence (ports only with l1WriteBack). */
  val l1WbStats = if (c.l1WriteBack) Some(Output(new L1WbStats)) else None
  /** Kernel sequence number, so a trace entry can be grouped into a kernel. */
  val kernelId = Input(UInt(8.W))
  /** Trace-ring read index selected by `PERF_CU_TRACE_INDEX`. */
  val perfTraceIndex = Input(UInt(9.W))
  /** PC-hotspot read index selected by `PERF_CU_PC_INDEX`. */
  val perfPcIndex = Input(UInt(6.W))
  val perf = Output(new CuPerfCounters(c))
  /** Coalescer diagnostics: L1D data requests, of which line requests, and
    * the L1D -> L2 memory requests they produced (free-running counters). */
  val l1Req = Output(UInt(32.W))
  val l1Line = Output(UInt(32.W))
  val l1Mem = Output(UInt(32.W))
  val dbg = Output(new CuDebug)
}

/** Common port surface of the real [[CommandProcessor]] and its stub. */
trait CommandProcessorPorts {
  def io: CommandProcessorIO
}

/** Common port surface of the real [[ROP]] and its stub. */
trait ROPPorts {
  def io: ROPIO
}

/** Common port surface of the real [[ComputeUnit]] and its stub. */
trait ComputeUnitPorts {
  def io: ComputeUnitIO
}

/** Separately elaborated [[CommandProcessor]] stub (`CP.sv`).
  *
  * The block module is named `CP` (not `CommandProcessor`) so its file name
  * matches the module name, like `L2.sv`/`GpuMcu.sv`. [[GenBlocks]] emits the
  * real body through the `CPBlock` subclass, which only overrides
  * `desiredName`; the monolithic build keeps emitting `CommandProcessor`.
  */
class CommandProcessorBlackBox(c: AuroraConfig)
    extends ExtModule with CommandProcessorPorts {
  override def desiredName = "CP"
  val clock = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val io = IO(new CommandProcessorIO(c))
}

/** Separately elaborated [[ROP]] stub (`ROP.sv`). */
class ROPBlackBox(c: AuroraConfig) extends ExtModule with ROPPorts {
  override def desiredName = "ROP"
  val clock = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val io = IO(new ROPIO(c))
}

/** Separately elaborated [[ComputeUnit]] stub (`CU.sv`).
  *
  * The module is named `CU` so the file name matches; the monolithic build
  * keeps emitting `ComputeUnit`.
  */
class ComputeUnitBlackBox(c: AuroraConfig)
    extends ExtModule with ComputeUnitPorts {
  override def desiredName = "CU"
  val clock = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val io = IO(new ComputeUnitIO(c))
}
