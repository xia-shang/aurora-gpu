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
  // With l2Pipe off the external port is single-outstanding: the wrapper
  // forwards one slice transaction at a time and routes the response back to
  // the same slice. With l2Pipe on the wrapper accepts pipelined requests from
  // different slices (round-robin) and tags each external request with
  // {slice[1:0], core_tag[1:0]} in the 4-bit memory id; responses are routed
  // back by the id so slices overlap their external latency.
  val memBusy = RegInit(false.B)
  val memOwner = RegInit(0.U(sliceBits.W))
  val memReqVec = VecInit(cores.map(_.io.mem.req.valid))
  val memAny = memReqVec.asUInt.orR
  val memSel = PriorityEncoder(memReqVec).pad(sliceBits)
  val rr = RegInit(0.U(sliceBits.W))
  val pipeSel = Wire(UInt(sliceBits.W))
  pipeSel := rr
  // Rotate the request vector so slot 0 is `rr`; pick the first requester in
  // that priority order. The conditions read only memReqVec/rr so there is no
  // combinational path from pipeSel back into its own select.
  val pipeReqOrder = VecInit(Seq.tabulate(slices) { i =>
    val idx = ((rr +& i.U) % slices.U)(sliceBits - 1, 0)
    memReqVec(idx)
  })
  for (i <- 0 until slices) {
    val idx = ((rr +& i.U) % slices.U)(sliceBits - 1, 0)
    val first = if (i == 0) true.B
      else !pipeReqOrder.asUInt(i - 1, 0).orR
    when(pipeReqOrder(i) && first) { pipeSel := idx }
  }
  val arbSel = if (c.l2Pipe) pipeSel else memSel
  io.mem.req.valid := (if (c.l2Pipe) memAny else (!memBusy && memAny))
  val selBits = VecInit(cores.map(_.io.mem.req.bits))(arbSel)
  val pipeBits = WireDefault(0.U.asTypeOf(new AuroraMemReq(c)))
  pipeBits := selBits
  pipeBits.id := Cat(arbSel.pad(2), selBits.id(1, 0))
  io.mem.req.bits := (if (c.l2Pipe) pipeBits else selBits)

  val respOwnerBits = io.mem.resp.bits.id(3, 2)
  val respCoreBits = Cat(0.U(2.W), io.mem.resp.bits.id(1, 0))
  for (i <- 0 until slices) {
    val core = cores(i)
    core.io.mem.req.ready := (if (c.l2Pipe)
      (arbSel === i.U) && io.mem.req.ready
    else !memBusy && (arbSel === i.U) && io.mem.req.ready)
    core.io.mem.resp.valid := (if (c.l2Pipe)
      io.mem.resp.valid && (respOwnerBits === i.U)
    else io.mem.resp.valid && (memOwner === i.U))
    core.io.mem.resp.bits := io.mem.resp.bits
    if (c.l2Pipe) { core.io.mem.resp.bits.id := respCoreBits }
  }
  val respReadyVec = VecInit(Seq.tabulate(4) { i =>
    if (i < slices) cores(i).io.mem.resp.ready else false.B
  })
  io.mem.resp.ready := (if (c.l2Pipe) respReadyVec(respOwnerBits)
    else VecInit(cores.map(_.io.mem.resp.ready))(memOwner))
  when(io.mem.req.valid && io.mem.req.ready) {
    if (c.l2Pipe) {
      rr := Mux(arbSel === (slices - 1).U, 0.U, arbSel + 1.U)
    } else {
      memBusy := true.B
      memOwner := memSel
    }
  }
  when(io.mem.resp.valid && io.mem.resp.ready) {
    if (!c.l2Pipe) { memBusy := false.B }
  }

  // Wrapper-level external pipeline counters (peak/busy/inflight).
  val extOutstanding = RegInit(0.U(5.W))
  val extMaxOutstanding = RegInit(0.U(32.W))
  val extBusyCycles = RegInit(0.U(32.W))
  val extInflightCycles = RegInit(0.U(32.W))
  val extReqFire = io.mem.req.valid && io.mem.req.ready
  val extRespFire = io.mem.resp.valid && io.mem.resp.ready
  val extNext = extOutstanding + Mux(extReqFire, 1.U, 0.U) -
    Mux(extRespFire, 1.U, 0.U)
  val extPeak = Mux(extNext > extOutstanding, extNext, extOutstanding)
  when(io.perfClear) {
    extOutstanding := 0.U
    extMaxOutstanding := 0.U
    extBusyCycles := 0.U
    extInflightCycles := 0.U
  }.otherwise {
    extOutstanding := extNext
    when(extPeak.pad(32) > extMaxOutstanding) {
      extMaxOutstanding := extPeak.pad(32)
    }
    when(extOutstanding =/= 0.U || extReqFire) {
      extBusyCycles := extBusyCycles + 1.U
    }
    extInflightCycles := extInflightCycles + extNext.pad(32)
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
  // A3b pipelined external-port counters: global occupancy from the wrapper
  // (all slices share the external port), latency/stall sums across cores.
  io.stats.pipeEnabled := (if (c.l2Pipe) 1 else 0).U(32.W)
  io.stats.pipeDepth := (if (c.l2Pipe) c.l2PipeDepth else 1).U(32.W)
  io.stats.maxOutstanding := extMaxOutstanding
  io.stats.busyCycles := extBusyCycles
  io.stats.respCycles := sumField(_.respCycles)
  io.stats.respCount := sumField(_.respCount)
  io.stats.inflightCycles := extInflightCycles
  io.stats.conflictStalls := sumField(_.conflictStalls)
  io.stats.depthStalls := sumField(_.depthStalls)

  io.stats.slices := slices.U(32.W)
  for (i <- 0 until 4) {
    if (i < slices) {
      val s = cores(i).io.stats
      io.stats.sliceRequests(i) := s.requests
      io.stats.sliceHits(i) := (s.readHits +& s.writeHits)(31, 0)
      io.stats.sliceMisses(i) := (s.readMisses +& s.writeMisses)(31, 0)
      io.stats.sliceFills(i) := s.mshrAllocs
      io.stats.sliceEvictions(i) := s.evictions
      io.stats.sliceBusyCycles(i) := s.sliceBusyCycles(i)
      io.stats.sliceMaxOutstanding(i) := s.sliceMaxOutstanding(i)
      io.stats.sliceRespCycles(i) := s.sliceRespCycles(i)
    } else {
      io.stats.sliceRequests(i) := 0.U(32.W)
      io.stats.sliceHits(i) := 0.U(32.W)
      io.stats.sliceMisses(i) := 0.U(32.W)
      io.stats.sliceFills(i) := 0.U(32.W)
      io.stats.sliceEvictions(i) := 0.U(32.W)
      io.stats.sliceBusyCycles(i) := 0.U(32.W)
      io.stats.sliceMaxOutstanding(i) := 0.U(32.W)
      io.stats.sliceRespCycles(i) := 0.U(32.W)
    }
  }
}
