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
  * `AuroraConfig.l2Slices` selects a power of two in 2..16 independent
  * [[L2Slice]] cores. A line address selects its slice from the low line-index
  * bits (above the byte offset); the per-slice set index uses the next bits,
  * and the tag carries all remaining high bits. Consequently:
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
  * memory transactions onto one external port (single-outstanding with
  * `l2Pipe` off; a 16-entry 4-bit external-id table with `l2Pipe` on),
  * routes memory responses back to the issuing slice/core slot, and combines
  * the counters. With `l2Pipe` and `io.qosEnable` set it schedules slice heads
  * with a bounded FR-FCFS-like row/priority/age policy. `flush`/`invalidate`
  * are broadcast and a flush acknowledges only after every slice has written
  * its dirty lines back. A host-coherent write and ECC fault injection are
  * delivered only to the owning slice: lines are disjoint across slices, so
  * quiescing one slice is sufficient for that line's coherence. Scalar
  * counters are summed; the per-slice request/hit/miss/fill/eviction counters
  * are exposed separately for all 16 slots.
  *
  * The external stream is still one request per cycle at the port; `l2Pipe`
  * overlaps the latency of up to 16 slice transactions and banked slice
  * storage (`l2Banked`) adds independent even/odd bank ports inside a slice.
  * This is not a full DRAM controller (no refresh/bank timing); see
  * docs/13-real-gpu-roadmap.md G4.2c and docs/03-memory-model.md §3.
  */
class L2Sliced(c: AuroraConfig) extends Module with L2Ports {
  override def desiredName = "L2"
  val io = IO(new L2IO(c))

  val slices = c.l2Slices
  require(slices >= 2 && slices <= 16 && (slices & (slices - 1)) == 0,
    "L2Sliced requires a power-of-two l2Slices in 2..16")
  val lineBytes = c.l2LineBytes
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
    core.io.qosEnable := io.qosEnable

    // Host-coherence aperture and ECC injection are per line, hence per slice.
    core.io.coh.valid := io.coh.valid && (sliceOf(io.coh.addr) === i.U)
    core.io.coh.addr := io.coh.addr
    core.io.eccInject.valid := io.eccInject.valid &&
      (sliceOf(io.eccInject.addr) === i.U)
    core.io.eccInject.double := io.eccInject.double
    core.io.eccInject.addr := io.eccInject.addr
    core.io.eccInject.bit := io.eccInject.bit
    // G4.2f policy/scrub controls apply to every slice (one global policy).
    core.io.policy := io.policy
    core.io.sidebandClear := io.sidebandClear
    core.io.sidebandClearCounters := io.sidebandClearCounters
    core.io.scrubEnable := io.scrubEnable
    core.io.scrubFaultInject := io.scrubFaultInject
    core.io.scrubClearFault := io.scrubClearFault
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
  // different slices (round-robin) and allocates a unique 4-bit external
  // transaction id from a 16-entry wrapper table; the table records the slice
  // and the slice's own core tag so up to 16 external transactions can be in
  // flight across 2/4/8/16 slices and out-of-order responses route back to the
  // right slice and core slot.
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

  // Bounded FR-FCFS-like external-port scheduler (A3b opt-in via
  // `io.qosEnable`/`L2_QOS_CTL`). Candidates are the per-slice external
  // request heads; the policy prefers (1) an open-row hit (row = 1 KiB
  // address bits above the byte offset), (2) priority class atomic > read
  // (fill) > write (writeback/write-through), (3) oldest waiting slice age,
  // then (4) the round-robin pointer. Same-line and atomic ordering is
  // preserved inside each slice (all lines of one address hash to one slice)
  // and the wrapper never splits a slice's request stream; flush/fence drains
  // still wait for every slice.
  val qosActive = if (c.l2Pipe) io.qosEnable else false.B
  val rowOffset = 10
  val rowBits = c.addrBits - rowOffset
  def rowOf(a: UInt): UInt = a(c.addrBits - 1, rowOffset)
  val rowValid = RegInit(false.B)
  val openRow = RegInit(0.U(rowBits.W))
  val waitAge = RegInit(VecInit(Seq.fill(slices)(0.U(8.W))))
  val memReqBitsVec = VecInit(cores.map(_.io.mem.req.bits))
  val rowHitVec = VecInit(Seq.tabulate(slices) { i =>
    rowValid && rowOf(memReqBitsVec(i).addr) === openRow
  })
  val prioVec = VecInit(Seq.tabulate(slices) { i =>
    val b = memReqBitsVec(i)
    Mux(b.atomic, 3.U(2.W), Mux(b.write, 1.U(2.W), 2.U(2.W)))
  })
  val rrRankVec = VecInit(Seq.tabulate(slices) { i =>
    val diff = (i.U(sliceBits.W) - rr)(sliceBits - 1, 0)
    diff
  })
  // Build the priority chain as immutable Scala expressions (a mutable Wire
  // chain would close a combinational loop through Chisel last-connect).
  var bestIdx = rr
  var bestValid = false.B
  var bestHit = false.B
  var bestPrio = 0.U(2.W)
  var bestAge = 0.U(8.W)
  var bestRank = 0.U(sliceBits.W)
  for (i <- 0 until slices) {
    val v = memReqVec(i)
    val h = rowHitVec(i)
    val p = prioVec(i)
    val a = waitAge(i)
    val rk = rrRankVec(i)
    val better = v && (!bestValid ||
      (h && !bestHit) ||
      (h === bestHit && (p > bestPrio ||
        (p === bestPrio && (a > bestAge ||
          (a === bestAge && rk < bestRank))))))
    bestIdx = Mux(better, i.U(sliceBits.W), bestIdx)
    bestValid = bestValid || v
    bestHit = Mux(better, h, bestHit)
    bestPrio = Mux(better, p, bestPrio)
    bestAge = Mux(better, a, bestAge)
    bestRank = Mux(better, rk, bestRank)
  }
  val qosPick = bestIdx
  val arbSel = if (c.l2Pipe) Mux(io.qosEnable, qosPick, pipeSel)
    else memSel

  // Wrapper-level 4-bit external-id table for the pipelined port. The core
  // tag has at most 2 bits (pipe depth 2/4) and we keep 4 bits for clarity;
  // the external memory id is allocated from the 16 unique slots.
  val extIdEntries = 16
  val extIdBits = 4
  val extValid = RegInit(VecInit(Seq.fill(extIdEntries)(false.B)))
  val extSlice = RegInit(VecInit(Seq.fill(extIdEntries)(0.U(sliceBits.W))))
  val extCoreId = RegInit(VecInit(Seq.fill(extIdEntries)(0.U(4.W))))
  val freeExtVec = VecInit(extValid.map(!_))
  val freeExtAny = freeExtVec.asUInt.orR
  val allocExtId = PriorityEncoder(freeExtVec).pad(extIdBits)

  io.mem.req.valid := (if (c.l2Pipe) memAny && freeExtAny
    else !memBusy && memAny)
  val selBits = VecInit(cores.map(_.io.mem.req.bits))(arbSel)
  val pipeBits = WireDefault(0.U.asTypeOf(new AuroraMemReq(c)))
  pipeBits := selBits
  pipeBits.id := allocExtId
  io.mem.req.bits := (if (c.l2Pipe) pipeBits else selBits)

  for (i <- 0 until slices) {
    val core = cores(i)
    core.io.mem.req.ready := (if (c.l2Pipe)
      freeExtAny && (arbSel === i.U) && io.mem.req.ready
    else !memBusy && (arbSel === i.U) && io.mem.req.ready)
    core.io.mem.resp.bits := io.mem.resp.bits
    if (c.l2Pipe) {
      val respId = io.mem.resp.bits.id
      val respHit = extValid(respId) && (extSlice(respId) === i.U)
      core.io.mem.resp.valid := io.mem.resp.valid && respHit
      core.io.mem.resp.bits.id := extCoreId(respId)
    } else {
      core.io.mem.resp.valid := io.mem.resp.valid && (memOwner === i.U)
    }
  }
  val respReadyVec = VecInit(Seq.tabulate(16) { i =>
    if (i < slices) cores(i).io.mem.resp.ready else false.B
  })
  val respId = io.mem.resp.bits.id
  val respEntryValid = extValid(respId)
  val respSlice = extSlice(respId)
  io.mem.resp.ready := (if (c.l2Pipe)
    !respEntryValid || respReadyVec(respSlice.pad(extIdBits))
  else respReadyVec(memOwner.pad(extIdBits)))
  val reqFire = io.mem.req.valid && io.mem.req.ready
  val respFire = io.mem.resp.valid && io.mem.resp.ready
  when(reqFire) {
    if (c.l2Pipe) {
      rr := Mux(arbSel === (slices - 1).U, 0.U, arbSel + 1.U)
      extValid(allocExtId) := true.B
      extSlice(allocExtId) := arbSel
      extCoreId(allocExtId) := selBits.id
    } else {
      memBusy := true.B
      memOwner := memSel
    }
  }
  if (c.l2Pipe) {
    when(respFire && respEntryValid) {
      extValid(respId) := false.B
    }
  } else {
    when(respFire) { memBusy := false.B }
  }

  // Scheduler state/counters: open-row tracking, per-slice wait age and
  // FR-FCFS pick evidence (cleared by PERF_CTL.clear).
  val qosGrants = RegInit(0.U(32.W))
  val qosRowHits = RegInit(0.U(32.W))
  val qosRowMisses = RegInit(0.U(32.W))
  val qosReadPicks = RegInit(0.U(32.W))
  val qosWritePicks = RegInit(0.U(32.W))
  val qosAtomicPicks = RegInit(0.U(32.W))
  val qosAgePicks = RegInit(0.U(32.W))
  val grantedVec = VecInit(Seq.tabulate(slices)(i =>
    reqFire && (arbSel === i.U)))
  for (i <- 0 until slices) {
    when(!memReqVec(i) || grantedVec(i)) {
      waitAge(i) := 0.U
    }.elsewhen(waitAge(i) =/= 255.U) {
      waitAge(i) := waitAge(i) + 1.U
    }
  }
  when(reqFire) {
    rowValid := true.B
    openRow := rowOf(memReqBitsVec(arbSel).addr)
  }
  val selRowHit = rowHitVec(arbSel)
  val selPrio = prioVec(arbSel)
  val selAge = waitAge(arbSel)
  val ageDecided = qosActive && reqFire &&
    VecInit(Seq.tabulate(slices) { j =>
      memReqVec(j) && (j.U(sliceBits.W) =/= arbSel) &&
        (rowHitVec(j) === selRowHit) && (prioVec(j) === selPrio) &&
        (waitAge(j) < selAge)
    }).asUInt.orR
  when(io.perfClear) {
    qosGrants := 0.U
    qosRowHits := 0.U
    qosRowMisses := 0.U
    qosReadPicks := 0.U
    qosWritePicks := 0.U
    qosAtomicPicks := 0.U
    qosAgePicks := 0.U
  }.otherwise {
    when(qosActive && reqFire) {
      qosGrants := qosGrants + 1.U
      when(selRowHit) { qosRowHits := qosRowHits + 1.U }
        .otherwise { qosRowMisses := qosRowMisses + 1.U }
      when(selPrio === 3.U) { qosAtomicPicks := qosAtomicPicks + 1.U }
        .elsewhen(selPrio === 2.U) { qosReadPicks := qosReadPicks + 1.U }
        .otherwise { qosWritePicks := qosWritePicks + 1.U }
      when(ageDecided) { qosAgePicks := qosAgePicks + 1.U }
    }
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
  io.stats.banks := (if (c.l2Banked) 2 else 0).U(32.W)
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
  io.stats.policyEvictFirst := sumField(_.policyEvictFirst)
  io.stats.policyBypass := sumField(_.policyBypass)
  io.stats.policySidebandReqs := sumField(_.policySidebandReqs)
  io.stats.policySidebandRejects := sumField(_.policySidebandRejects)
  io.stats.policySidebandFault := Cat(0.U(31.W),
    cores.map(_.io.stats.policySidebandFault(0)).reduce(_ || _))
  io.stats.lineBytes := lineBytes.U(32.W)
  io.stats.lineBeats := (lineBytes / (c.dataBits / 8)).U(32.W)
  io.stats.eccScrubsScheduled := sumField(_.eccScrubsScheduled)
  io.stats.eccScrubsCompleted := sumField(_.eccScrubsCompleted)
  io.stats.eccScrubArrayRepairs := sumField(_.eccScrubArrayRepairs)
  io.stats.eccScrubFaults := sumField(_.eccScrubFaults)
  io.stats.eccScrubPending := sumField(_.eccScrubPending)
  io.stats.eccScrubFault := Cat(0.U(31.W),
    cores.map(_.io.stats.eccScrubFault(0)).reduce(_ || _))
  io.stats.sectorReads := sumField(_.sectorReads)
  io.stats.sectorHits := sumField(_.sectorHits)
  io.stats.sectorMisses := sumField(_.sectorMisses)
  io.stats.sectorFillReqs := sumField(_.sectorFillReqs)
  io.stats.sectorFillRequested := sumField(_.sectorFillRequested)
  io.stats.sectorInstalls := sumField(_.sectorInstalls)
  io.stats.sectorReplays := sumField(_.sectorReplays)
  io.stats.sectorPartialFills := sumField(_.sectorPartialFills)
  io.stats.sectorPartialInstalls := sumField(_.sectorPartialInstalls)
  io.stats.sectorUpgrades := sumField(_.sectorUpgrades)
  io.stats.sectorMaskMerges := sumField(_.sectorMaskMerges)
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
  io.stats.qosEnabled := (if (c.l2Pipe) Cat(0.U(31.W), io.qosEnable) else 0.U(32.W))
  io.stats.qosGrants := qosGrants
  io.stats.qosRowHits := qosRowHits
  io.stats.qosRowMisses := qosRowMisses
  io.stats.qosReadPicks := qosReadPicks
  io.stats.qosWritePicks := qosWritePicks
  io.stats.qosAtomicPicks := qosAtomicPicks
  io.stats.qosAgePicks := qosAgePicks
  io.stats.bankParallelCycles := sumField(_.bankParallelCycles)
  io.stats.bankConflictCycles := sumField(_.bankConflictCycles)
  for (i <- 0 until 16) {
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
