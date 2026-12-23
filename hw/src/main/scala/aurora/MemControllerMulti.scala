package aurora

import chisel3._
import chisel3.util._

/** Geometry/timing constants for the opt-in S5.1 multi-outstanding
  * bank-aware memory controller.  The controller is a deterministic bounded
  * model (not a vendor DRAM protocol): an 8-entry request table, four banks
  * with one open row each, up to four external transactions in flight across
  * different banks, row-hit/row-miss bank service time, periodic refresh with
  * drain-before-refresh and bounded deferral, aging promotion, priority and
  * round-robin fairness, and backpressure through the bounded table/slots.
  */
object MemCtlMultiConfig {
  val QueueDepth = 8
  val QueueIdxBits = 3
  val MaxOutstanding = 4
  val OutIdxBits = 2
  val Banks = 4
  val BankBits = 2
  val ColLineBits = 2
  val LinesPerBankRow = 1 << ColLineBits
  val ColumnCycles = 2
  val RowMissPenalty = 4
  val RefreshInterval = 64
  val RefreshCycles = 4
  val AgingThreshold = 8
  /** Capability word: [0] built, [7:4] queue, [11:8] banks,
    * [15:12] lines/row, [19:16] hit cycles, [23:20] miss penalty,
    * [27:24] max outstanding, [31:28] line bytes / 16. */
  val Capability: BigInt =
    (BigInt(1) << 0) |
      (BigInt(QueueDepth) << 4) |
      (BigInt(Banks) << 8) |
      (BigInt(LinesPerBankRow) << 12) |
      (BigInt(ColumnCycles) << 16) |
      (BigInt(RowMissPenalty) << 20) |
      (BigInt(MaxOutstanding) << 24) |
      (BigInt(4) << 28)
}

/** One queued request. */
class MemCtlMultiEntry(c: AuroraConfig) extends Bundle {
  val valid = Bool()
  val req = new AuroraMemReq(c)
  val age = UInt(32.W)
}

/** One in-flight external transaction slot. */
class MemCtlMultiSlot(c: AuroraConfig) extends Bundle {
  val valid = Bool()
  val sent = Bool()
  val origId = UInt(4.W)
  val req = new AuroraMemReq(c)
  val respHave = Bool()
  val resp = new AuroraMemResp(c)
  val serviceCnt = UInt(4.W)
  val done = Bool()
}

/** S5.1 multi-outstanding bank-aware controller behind the L2/backing port.
  *
  * Contract:
  *  - up to eight queued requests (bucket/table backpressure via ready);
  *  - four outbound transaction slots and four independent banks, each with
  *    one latched open row; same-bank requests wait for the bank timer while
  *    different banks issue back-to-back;
  *  - deterministic scheduler: aged requests first (oldest age), otherwise
  *    open-row hit, class priority (atomic > read > write), oldest age, then
  *    rotating round-robin pointer for fairness; same-line requests keep
  *    arrival order;
  *  - row hit = 2 cycles, row miss = 6 cycles, measured from grant to
  *    response eligibility; out-of-order response return is allowed (and is
  *    tagged by the original upstream id);
  *  - refresh is due every 64 cycles, blocks new grants, drains in-flight
  *    slots, closes all rows for 4 cycles and counts deferral cycles;
  *  - when disabled and quiescent the port is a transparent combinational
  *    bypass with no counter updates.
  */
class MemControllerMulti(c: AuroraConfig) extends MemControllerBase(c) {
  import MemCtlMultiConfig._
  override def desiredName = "MemControllerMulti"
  require(c.dataBits / 8 == 64,
    "MemControllerMulti requires the 64-byte line ABI")

  val lineBytes = c.dataBits / 8
  val lineOffBits = log2Ceil(lineBytes)
  val bankShift = lineOffBits + ColLineBits
  val rowShift = bankShift + BankBits
  val rowBits = c.addrBits - rowShift
  def lineOf(a: UInt): UInt = a(c.addrBits - 1, lineOffBits)
  def bankOf(a: UInt): UInt = a(bankShift + BankBits - 1, bankShift)
  def rowOf(a: UInt): UInt = a(c.addrBits - 1, rowShift)

  // ------------------------------------------------------------- request table
  val q = RegInit(VecInit(Seq.fill(QueueDepth)(
    0.U.asTypeOf(new MemCtlMultiEntry(c)))))
  val qValid = VecInit((0 until QueueDepth).map(i => q(i).valid))
  val freeVec = VecInit((0 until QueueDepth).map(i => !q(i).valid))
  val freeAny = freeVec.asUInt.orR
  val freeIdx = PriorityEncoder(freeVec).pad(QueueIdxBits)
  val qCount = PopCount(qValid)
  val qEmpty = !qValid.asUInt.orR

  // ------------------------------------------------------------ open rows/banks
  val openRowValid = RegInit(VecInit(Seq.fill(Banks)(false.B)))
  val openRow = RegInit(VecInit(Seq.fill(Banks)(0.U(rowBits.W))))
  // Countdown until a bank can accept another grant. 0 means ready.
  val bankBusy = RegInit(VecInit(Seq.fill(Banks)(0.U(3.W))))

  // --------------------------------------------------------------- slots
  val slots = RegInit(VecInit(Seq.fill(MaxOutstanding)(
    0.U.asTypeOf(new MemCtlMultiSlot(c)))))
  val slotValid = VecInit((0 until MaxOutstanding).map(i => slots(i).valid))
  val slotAny = slotValid.asUInt.orR
  val slotFreeVec = VecInit((0 until MaxOutstanding).map(i => !slots(i).valid))
  val slotFreeAny = slotFreeVec.asUInt.orR
  val slotFreeIdx = PriorityEncoder(slotFreeVec).pad(OutIdxBits)
  val activeCount = PopCount(slotValid)

  // ------------------------------------------------ output request assembly
  val outReqValid = RegInit(false.B)
  val outReqSlot = RegInit(0.U(OutIdxBits.W))
  val outReqBits = RegInit(0.U.asTypeOf(new AuroraMemReq(c)))

  // ----------------------------------------------------------- refresh state
  val refreshTimer = RegInit((RefreshInterval - 1).U(7.W))
  val refreshDue = RegInit(false.B)
  val refreshActive = RegInit(false.B)
  val refreshCnt = RegInit(0.U(3.W))

  // ---------------------------------------------------------- bypass/quiesce
  val noInflight = !slotAny && !outReqValid
  val bypass = !io.enable && qEmpty && noInflight && !refreshActive
  val acceptActive = !bypass && io.enable && freeAny

  // ------------------------------------------------------------- scheduler
  val bankReadyVec = VecInit((0 until QueueDepth).map { i =>
    val bidx = bankOf(q(i).req.addr)
    bankBusy(bidx) === 0.U
  })
  val eligVec = Wire(Vec(QueueDepth, Bool()))
  val agedVec = Wire(Vec(QueueDepth, Bool()))
  val rowHitVec = Wire(Vec(QueueDepth, Bool()))
  val prioVec = Wire(Vec(QueueDepth, UInt(2.W)))
  for (i <- 0 until QueueDepth) {
    val v = q(i).valid
    val lineI = lineOf(q(i).req.addr)
    val olderSameLine = (0 until QueueDepth).filter(_ != i).map { j =>
      q(j).valid && (lineOf(q(j).req.addr) === lineI) &&
        (q(j).age > q(i).age)
    }.foldLeft(false.B)(_ || _)
    eligVec(i) := v && !olderSameLine
    agedVec(i) := io.agingEnable && (q(i).age >= AgingThreshold.U)
    val bidx = bankOf(q(i).req.addr)
    val ridx = rowOf(q(i).req.addr)
    rowHitVec(i) := openRowValid(bidx) && (openRow(bidx) === ridx)
    prioVec(i) := Mux(q(i).req.atomic, 3.U(2.W),
      Mux(q(i).req.write, 1.U(2.W), 2.U(2.W)))
  }
  val anyQueued = qValid.asUInt.orR
  val anyElig = eligVec.asUInt.orR

  // Rotating fairness pointer. It rotates after each grant so equal-class,
  // equal-age, equal-row requests are served round-robin.
  val rrPtr = RegInit(0.U(QueueIdxBits.W))
  val rrMask = (QueueDepth - 1).U(QueueIdxBits.W)
  val rrDist = VecInit((0 until QueueDepth).map(i =>
    ((i.U(QueueIdxBits.W) - rrPtr) & rrMask)))

  var bestValid = false.B
  var bestAged = false.B
  var bestRowHit = false.B
  var bestPrio = 0.U(2.W)
  var bestAge = 0.U(32.W)
  var bestIdx = 0.U(QueueIdxBits.W)
  var bestDist = 0.U(QueueIdxBits.W)
  var tieExists = false.B
  for (i <- 0 until QueueDepth) {
    val idx = i.U(QueueIdxBits.W)
    val v = eligVec(i) && bankReadyVec(i)
    val ai = agedVec(i)
    val hi = rowHitVec(i)
    val pi = prioVec(i)
    val agi = q(i).age
    val cmpAged = ai && !bestAged
    val cmpSameAged = ai === bestAged
    val bothAged = ai && bestAged
    val cmpHi = hi && !bestRowHit
    val cmpPrio = pi > bestPrio
    val cmpAge = agi > bestAge
    val eqHi = hi === bestRowHit
    val eqPrio = pi === bestPrio
    val eqAge = agi === bestAge
    // Round-robin tie-break: prefer the candidate at/after rrPtr, then
    // lowest rotated distance.
    val rrdBest = rrDist(i)
    val betterAged = Mux(cmpAge, true.B,
      Mux(!eqAge, false.B,
        Mux(cmpHi, true.B,
          Mux(!eqHi, false.B,
            Mux(cmpPrio, true.B,
              Mux(!eqPrio, false.B, rrdBest < bestDist))))))
    val betterYoung = Mux(cmpHi, true.B,
      Mux(!eqHi, false.B,
        Mux(cmpPrio, true.B,
          Mux(!eqPrio, false.B, rrdBest < bestDist))))
    val betterSame = Mux(bothAged, betterAged, betterYoung)
    val better = v && (!bestValid || cmpAged ||
      (cmpSameAged && betterSame))
    // Mark that a tie on aged/class/row (and age within the aged group)
    // exists for fairness evidence.
    val tieAgeKey = Mux(ai, agi, 0.U(32.W))
    val bestTieAgeKey = Mux(bestAged, bestAge, 0.U(32.W))
    val tied = v && bestValid && (ai === bestAged) && (hi === bestRowHit) &&
      (pi === bestPrio) && (tieAgeKey === bestTieAgeKey)
    when(tied) { tieExists = true.B }
    bestIdx = Mux(better, idx, bestIdx)
    bestDist = Mux(better, rrdBest, bestDist)
    bestValid = bestValid || v
    bestAged = Mux(better, ai, bestAged)
    bestRowHit = Mux(better, hi, bestRowHit)
    bestPrio = Mux(better, pi, bestPrio)
    bestAge = Mux(better, agi, bestAge)
  }
  val selIdx = bestIdx
  val anySelectable = bestValid
  val someBankBlocked = anyQueued && anyElig && !anySelectable

  // Check whether any queued request is older than the selected one
  // (reordering evidence).
  val maxAge = VecInit((0 until QueueDepth).map(i =>
    Mux(q(i).valid, q(i).age, 0.U(32.W)))).reduce((a, b) => Mux(a >= b, a, b))
  val selReordered = q(selIdx).age < maxAge

  val selReq = q(selIdx).req
  val selBank = bankOf(selReq.addr)
  val selRow = rowOf(selReq.addr)
  val selRowHit = rowHitVec(selIdx)
  val selAged = agedVec(selIdx)
  val selLatency = Mux(selRowHit, ColumnCycles.U(4.W),
    (ColumnCycles + RowMissPenalty).U(4.W))

  val sameBankOther = VecInit((0 until QueueDepth).map { j =>
    q(j).valid && (j.U(QueueIdxBits.W) =/= selIdx) &&
      (bankOf(q(j).req.addr) === selBank)
  })
  val bankConflictInc = PopCount(sameBankOther)

  // Grant only while enabled, not refreshing/due, a slot is free, the
  // outbound request register is free and the scheduler found a ready request.
  val canGrant = !bypass && io.enable && !refreshActive && !refreshDue &&
    slotFreeAny && !outReqValid && anySelectable
  val grant = canGrant

  // ------------------------------------------------------------- memory port
  io.out.req.valid := Mux(bypass, io.in.req.valid,
    outReqValid)
  io.out.req.bits := Mux(bypass, io.in.req.bits, outReqBits)
  val anyWaitResp = VecInit((0 until MaxOutstanding).map(i =>
    slots(i).valid && slots(i).sent && !slots(i).respHave)).asUInt.orR
  io.out.resp.ready := Mux(bypass, io.in.resp.ready, anyWaitResp)

  val outReqFire = io.out.req.valid && io.out.req.ready
  val outRespFire = io.out.resp.valid && io.out.resp.ready

  // Response selection: deterministic lowest completed slot index.
  val doneVec = VecInit((0 until MaxOutstanding).map(i =>
    slots(i).valid && slots(i).done))
  val respAny = doneVec.asUInt.orR
  val respSel = PriorityEncoder(doneVec).pad(OutIdxBits)
  io.in.resp.valid := Mux(bypass, io.out.resp.valid, respAny)
  io.in.resp.bits := Mux(bypass, io.out.resp.bits, slots(respSel).resp)
  val inRespFire = io.in.resp.valid && io.in.resp.ready

  // Inbound request acceptance / bypass handshake.
  io.in.req.ready := Mux(bypass, io.out.req.ready, acceptActive)
  val qEnqFire = !bypass && acceptActive && io.in.req.valid

  // ------------------------------------------------------------- sequential
  for (i <- 0 until QueueDepth) {
    when(q(i).valid && q(i).age =/= 0xffffffffL.U) {
      q(i).age := q(i).age + 1.U
    }
  }
  for (b <- 0 until Banks) {
    when(bankBusy(b) =/= 0.U) { bankBusy(b) := bankBusy(b) - 1.U }
  }
  for (s <- 0 until MaxOutstanding) {
    when(slots(s).valid && !slots(s).done) {
      when(slots(s).serviceCnt =/= 0.U) {
        slots(s).serviceCnt := slots(s).serviceCnt - 1.U
      }
      when(slots(s).serviceCnt === 0.U && slots(s).respHave) {
        slots(s).done := true.B
      }
    }
  }

  when(qEnqFire) {
    q(freeIdx).valid := true.B
    q(freeIdx).req := io.in.req.bits
    q(freeIdx).age := 0.U
  }

  when(grant) {
    val free = slotFreeIdx
    q(selIdx).valid := false.B
    q(selIdx).age := 0.U
    slots(free).valid := true.B
    slots(free).sent := false.B
    slots(free).origId := selReq.id
    slots(free).req := selReq
    slots(free).respHave := false.B
    slots(free).resp := 0.U.asTypeOf(new AuroraMemResp(c))
    slots(free).serviceCnt := selLatency
    slots(free).done := false.B
    outReqValid := true.B
    outReqSlot := free
    outReqBits := selReq
    outReqBits.id := free.pad(4)
    openRowValid(selBank) := true.B
    openRow(selBank) := selRow
    bankBusy(selBank) := selLatency
    rrPtr := (selIdx + 1.U)(QueueIdxBits - 1, 0)
  }

  when(outReqFire && !bypass) {
    outReqValid := false.B
    slots(outReqSlot).sent := true.B
  }

  when(outRespFire && !bypass) {
    val ridx = io.out.resp.bits.id(OutIdxBits - 1, 0)
    for (s <- 0 until MaxOutstanding) {
      when(slots(s).valid && s.U === ridx && slots(s).sent && !slots(s).respHave) {
        val r = Wire(new AuroraMemResp(c))
        r := io.out.resp.bits
        r.id := slots(s).origId
        slots(s).resp := r
        slots(s).respHave := true.B
        when(slots(s).serviceCnt === 0.U) { slots(s).done := true.B }
      }
    }
  }

  when(inRespFire && !bypass) {
    slots(respSel).valid := false.B
    slots(respSel).done := false.B
    slots(respSel).sent := false.B
    slots(respSel).respHave := false.B
  }

  // Refresh: due pulses while enabled; new grants stop, in-flight drains,
  // then four refresh cycles close every bank row.
  val inFlightNonEmpty = slotAny || outReqValid
  val startRefresh = !bypass && io.enable && !refreshActive &&
    refreshDue && !inFlightNonEmpty
  when(io.refreshEnable && !refreshActive && !refreshDue) {
    when(refreshTimer === 0.U) {
      refreshDue := true.B
    }.otherwise {
      refreshTimer := refreshTimer - 1.U
    }
  }
  when(io.forceRefresh && !refreshActive) { refreshDue := true.B }
  when(refreshActive) {
    when(refreshCnt === 0.U) {
      refreshActive := false.B
      refreshTimer := (RefreshInterval - 1).U
    }.otherwise {
      refreshCnt := refreshCnt - 1.U
    }
  }.elsewhen(startRefresh) {
    refreshActive := true.B
    refreshDue := false.B
    refreshCnt := (RefreshCycles - 1).U
    refreshTimer := (RefreshInterval - 1).U
    for (b <- 0 until Banks) { openRowValid(b) := false.B }
  }
  when(!io.enable && !refreshActive) {
    refreshDue := false.B
    refreshTimer := (RefreshInterval - 1).U
  }

  // ------------------------------------------------------------ statistics
  val requests = RegInit(0.U(32.W))
  val rowHits = RegInit(0.U(32.W))
  val rowMisses = RegInit(0.U(32.W))
  val bankConflicts = RegInit(0.U(32.W))
  val refreshes = RegInit(0.U(32.W))
  val refreshDeferred = RegInit(0.U(32.W))
  val agingPicks = RegInit(0.U(32.W))
  val readGrants = RegInit(0.U(32.W))
  val writeGrants = RegInit(0.U(32.W))
  val atomicGrants = RegInit(0.U(32.W))
  val queueCycles = RegInit(0.U(32.W))
  val maxQueue = RegInit(0.U(32.W))
  val activeCycles = RegInit(0.U(32.W))
  val refreshActiveCycles = RegInit(0.U(32.W))
  val lastAddrLo = RegInit(0.U(32.W))
  val peakOut = RegInit(0.U(32.W))
  val fairnessPicks = RegInit(0.U(32.W))
  val reorderedGrants = RegInit(0.U(32.W))
  val bankReadyWaits = RegInit(0.U(32.W))

  when(io.clearCounters) {
    requests := 0.U; rowHits := 0.U; rowMisses := 0.U
    bankConflicts := 0.U; refreshes := 0.U; refreshDeferred := 0.U
    agingPicks := 0.U; readGrants := 0.U; writeGrants := 0.U
    atomicGrants := 0.U; queueCycles := 0.U; maxQueue := 0.U
    activeCycles := 0.U; refreshActiveCycles := 0.U
    lastAddrLo := 0.U; peakOut := 0.U; fairnessPicks := 0.U
    reorderedGrants := 0.U; bankReadyWaits := 0.U
  }.otherwise {
    when(qEnqFire) { requests := requests + 1.U }
    when(grant) {
      when(selRowHit) { rowHits := rowHits + 1.U }
        .otherwise { rowMisses := rowMisses + 1.U }
      bankConflicts := bankConflicts + bankConflictInc
      when(selAged) { agingPicks := agingPicks + 1.U }
      when(tieExists) { fairnessPicks := fairnessPicks + 1.U }
      when(selReordered) { reorderedGrants := reorderedGrants + 1.U }
      when(selReq.atomic) { atomicGrants := atomicGrants + 1.U }
        .elsewhen(selReq.write) { writeGrants := writeGrants + 1.U }
        .otherwise { readGrants := readGrants + 1.U }
      lastAddrLo := selReq.addr(31, 0)
    }
    when(slotAny) { activeCycles := activeCycles + 1.U }
    when(slotAny && activeCount > peakOut) { peakOut := activeCount.pad(32) }
    when(io.enable && refreshDue && inFlightNonEmpty) {
      refreshDeferred := refreshDeferred + 1.U
    }
    when(startRefresh) { refreshes := refreshes + 1.U }
    when(refreshActive) {
      refreshActiveCycles := refreshActiveCycles + 1.U
    }
    when(io.enable && someBankBlocked && !refreshDue && !refreshActive) {
      bankReadyWaits := bankReadyWaits + 1.U
    }
    queueCycles := queueCycles + qCount
    when(qCount > maxQueue) { maxQueue := qCount }
  }

  io.stats.busy := slotAny || outReqValid || refreshActive
  io.stats.refreshActive := refreshActive
  io.stats.refreshDue := refreshDue
  io.stats.queueCount := qCount
  io.stats.openRowMask := openRowValid.asUInt
  io.stats.requests := requests
  io.stats.rowHits := rowHits
  io.stats.rowMisses := rowMisses
  io.stats.bankConflicts := bankConflicts
  io.stats.refreshes := refreshes
  io.stats.refreshDeferred := refreshDeferred
  io.stats.agingPicks := agingPicks
  io.stats.readGrants := readGrants
  io.stats.writeGrants := writeGrants
  io.stats.atomicGrants := atomicGrants
  io.stats.queueCycles := queueCycles
  io.stats.maxQueue := maxQueue
  io.stats.activeCycles := activeCycles
  io.stats.refreshActiveCycles := refreshActiveCycles
  io.stats.lastAddrLo := lastAddrLo
  io.stats.maxOutstanding := MaxOutstanding.U
  io.stats.peakOutstanding := peakOut
  io.stats.fairnessPicks := fairnessPicks
  io.stats.reorderedGrants := reorderedGrants
  io.stats.bankReadyWait := bankReadyWaits
}
