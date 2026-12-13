package aurora

import chisel3._
import chisel3.util._

/** One independent L2 slice under a distinct module name.
  *
  * The visual difference from a monolithic [[L2]] is only the name and the
  * slice id: state (tags, data array, MSHRs, compression values and ECC) is
  * wholly private to the instance. Keeping the body in [[L2]] means the 1-slice
  * build and every slice of a sliced build run exactly the same controller.
  */
class L2Slice(c: AuroraConfig, sliceIdx: Int) extends L2(c, sliceIdx) {
  override def desiredName = "L2Slice"
}

/** Hashed, sliced shared L2 (G4.2c).
  *
  * `AuroraConfig.l2Slices` selects 2 or 4 independent [[L2Slice]] cores. A line
  * address selects its slice from the low line-index bits (above the byte
  * offset); the per-slice set index uses the next bits, and the tag carries all
  * remaining high bits. Consequently:
  *
  *  - `l2Bytes` is split evenly, the number of lines is unchanged, and every
  *    address still maps to exactly one `(slice, set, tag)`;
  *  - a slice reconstructs the full external address from its own tag, set and
  *    fixed slice id, so evictions, flushes and atomic clean-writebacks need no
  *    extra sideband;
  *  - tag lookup, 4-way replacement, MSHR merge/hit-under-miss, ECC, sector
  *    compression and the atomic/coherence sequencer are per-slice and
  *    unchanged.
  *
  * The wrapper keeps the external ABI identical to the monolithic cache. It
  * dispatches `io.in` requests to the owning slice, arbitrates the slices'
  * memory transactions onto one external port (the integration stream is
  * single-outstanding), routes memory responses back to the issuing slice, and
  * combines the counters. `flush`/`invalidate` are broadcast and a flush
  * acknowledges only after every slice has written its dirty lines back. A
  * host-coherent write and ECC fault injection are delivered only to the
  * owning slice: lines are disjoint across slices, so quiescing one slice is
  * sufficient for that line's coherence. Scalar counters are summed; the
  * per-slice request/hit/miss/fill/eviction counters are exposed separately.
  *
  * This is deliberately not a banked multi-ported SRAM or a memory controller:
  * the external stream remains one request at a time, so two slices do not by
  * themselves reduce top-level cycles. See docs/13-real-gpu-roadmap.md G4.2c.
  */
class L2Sliced(c: AuroraConfig) extends Module with L2Ports {
  override def desiredName = "L2"
  val io = IO(new L2IO(c))

  val slices = c.l2Slices
  require(slices == 2 || slices == 4, "L2Sliced requires l2Slices of 2 or 4")
  val lineBytes = c.dataBits / 8
  val ways = c.l2Ways
  val offBits = log2Ceil(lineBytes)
  val logSlices = log2Ceil(slices)
  val sliceBits = log2Ceil(slices)
  val totalSets = c.l2Bytes / (lineBytes * ways)

  /** Slice id for a full byte address (matches [[L2.sliceOf]]). */
  def sliceOf(a: UInt): UInt =
    a(offBits + logSlices - 1, offBits)

  val cores = Seq.tabulate(slices) { i =>
    Module(new L2Slice(c, i))
  }

  // --------------------------------------------------------- input dispatch
  val reqSlice = sliceOf(io.in.req.bits.addr)

  // A flush is a boundary operation over the whole cache, so stop accepting
  // new requests until every slice has acknowledged. Invalidate is broadcast;
  // each slice already gates its own accept path while it drops lines.
  val flushPend = RegInit(false.B)
  val flushMask = RegInit(0.U(slices.W))
  val flushGate = io.flushStart || flushPend
  val flushDoneVec = VecInit(cores.map(_.io.flushDone)).asUInt
  val flushRemain = flushMask & ~flushDoneVec
  when(io.flushStart) {
    flushPend := true.B
    flushMask := Fill(slices, 1.U(1.W))
  }.elsewhen(flushPend) {
    flushMask := flushRemain
    when(flushRemain === 0.U) { flushPend := false.B }
  }
  io.flushBusy := flushGate || cores.map(_.io.flushBusy).reduce(_ || _)
  // Pulse only after a real flush operation has seen every slice acknowledge.
  io.flushDone := flushPend && flushRemain === 0.U

  for (i <- 0 until slices) {
    val core = cores(i)
    val mine = reqSlice === i.U
    // Request channel: the selected slice sees the request; all others idle.
    core.io.in.req.valid := io.in.req.valid && mine
    core.io.in.req.bits := io.in.req.bits
    core.io.flushStart := io.flushStart
    core.io.invalidate := io.invalidate
    core.io.perfClear := io.perfClear
    core.io.eccClearFault := io.eccClearFault

    // Host-coherence aperture and ECC injection are per line, hence per slice.
    core.io.coh.valid := io.coh.valid && (sliceOf(io.coh.addr) === i.U)
    core.io.coh.addr := io.coh.addr
    core.io.eccInject.valid := io.eccInject.valid &&
      (sliceOf(io.eccInject.addr) === i.U)
    core.io.eccInject.double := io.eccInject.double
    core.io.eccInject.addr := io.eccInject.addr
    core.io.eccInject.bit := io.eccInject.bit
  }
  io.in.req.ready := !flushGate &&
    VecInit(cores.map(_.io.in.req.ready))(reqSlice)

  // -------------------------------------------------------- response routing
  val respVec = VecInit(cores.map(_.io.in.resp.valid))
  val respSel = PriorityEncoder(respVec).pad(sliceBits)
  io.in.resp.valid := respVec.asUInt.orR
  io.in.resp.bits := VecInit(cores.map(_.io.in.resp.bits))(respSel)
  for (i <- 0 until slices) {
    cores(i).io.in.resp.ready := io.in.resp.ready && (respSel === i.U)
  }

  // ------------------------------------------- external memory arbitration
  // The external port is single-outstanding. A slice may present a fill,
  // writeback, write-through or atomic request; the wrapper forwards one at a
  // time and routes the response back to the same slice. No register is added
  // in the response path, so a sliced build has the same external-memory
  // latency as a monolithic one.
  val memBusy = RegInit(false.B)
  val memOwner = RegInit(0.U(sliceBits.W))
  val memReqVec = VecInit(cores.map(_.io.mem.req.valid))
  val memSel = PriorityEncoder(memReqVec).pad(sliceBits)
  io.mem.req.valid := !memBusy && memReqVec.asUInt.orR
  io.mem.req.bits := VecInit(cores.map(_.io.mem.req.bits))(memSel)
  for (i <- 0 until slices) {
    val core = cores(i)
    core.io.mem.req.ready := !memBusy && (memSel === i.U) && io.mem.req.ready
    core.io.mem.resp.valid := io.mem.resp.valid && (memOwner === i.U)
    core.io.mem.resp.bits := io.mem.resp.bits
  }
  io.mem.resp.ready :=
    VecInit(cores.map(_.io.mem.resp.ready))(memOwner)
  when(io.mem.req.valid && io.mem.req.ready) {
    memBusy := true.B
    memOwner := memSel
  }
  when(io.mem.resp.valid && io.mem.resp.ready) {
    memBusy := false.B
  }

  // Coherence is delivered to one slice; its debug state is the only active
  // one, so an OR is a safe read-only view for the host.
  io.coh.done := VecInit(cores.map(_.io.coh.done))(sliceOf(io.coh.addr))
  io.dbgCohState := cores.map(_.io.dbgCohState).reduce(_ | _)

  // -------------------------------------------------------------- counters
  def sumField(f: L2Stats => UInt): UInt =
    cores.map(core => f(core.io.stats))
      .foldLeft(0.U(32.W))((a, b) => (a +& b)(31, 0))

  // The flush counter keeps its original wall-clock meaning: count cycles the
  // sliced cache is flushing, not the sum of each slice's busy cycles (both
  // slices flush concurrently). Event counters below are true sums.
  val stFlushCycles = RegInit(0.U(32.W))
  when(io.perfClear) {
    stFlushCycles := 0.U
  }.elsewhen(io.flushBusy) {
    stFlushCycles := stFlushCycles + 1.U
  }

  io.stats.requests := sumField(_.requests)
  io.stats.reads := sumField(_.reads)
  io.stats.readHits := sumField(_.readHits)
  io.stats.readMisses := sumField(_.readMisses)
  io.stats.writes := sumField(_.writes)
  io.stats.writeHits := sumField(_.writeHits)
  io.stats.writeMisses := sumField(_.writeMisses)
  io.stats.atomics := sumField(_.atomics)
  io.stats.writebacks := sumField(_.writebacks)
  io.stats.memReqs := sumField(_.memReqs)
  io.stats.memReads := sumField(_.memReads)
  io.stats.memWrites := sumField(_.memWrites)
  io.stats.memReadBytes := sumField(_.memReadBytes)
  io.stats.memWriteBytes := sumField(_.memWriteBytes)
  io.stats.flushCycles := stFlushCycles
  // The ABI reports the global set geometry (per-slice sets x slices) so a
  // sliced build keeps the same `L2_SETS` line count; each slice owns
  // `totalSets / slices`.
  io.stats.sets := totalSets.U(32.W)
  io.stats.ways := ways.U(32.W)
  io.stats.mshrEntries := c.l2MshrEntries.U(32.W)
  io.stats.evictions := sumField(_.evictions)
  io.stats.mshrAllocs := sumField(_.mshrAllocs)
  io.stats.mshrMerges := sumField(_.mshrMerges)
  io.stats.mshrFull := sumField(_.mshrFull)
  io.stats.hitUnderMiss := sumField(_.hitUnderMiss)
  io.stats.eccCorrected := sumField(_.eccCorrected)
  io.stats.eccUncorrected := sumField(_.eccUncorrected)
  io.stats.banks := 0.U(32.W)
  io.stats.sectorBytes := 32.U(32.W)
  io.stats.sectorWritebacks := sumField(_.sectorWritebacks)
  io.stats.sectorPartialWrites := sumField(_.sectorPartialWrites)
  io.stats.eccFault := Cat(0.U(31.W),
    cores.map(_.io.stats.eccFault(0)).reduce(_ || _))
  io.stats.compSectors := sumField(_.compSectors)
  io.stats.compLines := sumField(_.compLines)
  io.stats.compDecompressions := sumField(_.compDecompressions)
  io.stats.compAvoidedWrites := sumField(_.compAvoidedWrites)
  io.stats.compAvoidedReads := sumField(_.compAvoidedReads)
  io.stats.cohWrites := sumField(_.cohWrites)
  io.stats.cohHits := sumField(_.cohHits)
  io.stats.cohWritebacks := sumField(_.cohWritebacks)
  io.stats.cohInvalidations := sumField(_.cohInvalidations)
  io.stats.cohWaitCycles := sumField(_.cohWaitCycles)

  io.stats.slices := slices.U(32.W)
  for (i <- 0 until 4) {
    if (i < slices) {
      val s = cores(i).io.stats
      io.stats.sliceRequests(i) := s.requests
      io.stats.sliceHits(i) := (s.readHits +& s.writeHits)(31, 0)
      io.stats.sliceMisses(i) := (s.readMisses +& s.writeMisses)(31, 0)
      io.stats.sliceFills(i) := s.mshrAllocs
      io.stats.sliceEvictions(i) := s.evictions
    } else {
      io.stats.sliceRequests(i) := 0.U(32.W)
      io.stats.sliceHits(i) := 0.U(32.W)
      io.stats.sliceMisses(i) := 0.U(32.W)
      io.stats.sliceFills(i) := 0.U(32.W)
      io.stats.sliceEvictions(i) := 0.U(32.W)
    }
  }
}
