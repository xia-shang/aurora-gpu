package aurora

import chisel3._
import chisel3.experimental.ExtModule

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
  // G4.3 host-coherence counters.
  val cohWrites = UInt(32.W)
  val cohHits = UInt(32.W)
  val cohWritebacks = UInt(32.W)
  val cohInvalidations = UInt(32.W)
  val cohWaitCycles = UInt(32.W)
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
