package aurora

import chisel3._
import chisel3.util._

/** Shared geometry/timing constants for the G4.2g bounded memory controller.
  *
  * The controller is a deterministic, bounded, opt-in model of an external
  * 64-byte-line memory controller behind the L2 external port. It is not a
  * full DRAM protocol: it models an open row per bank, a fixed row-hit/row-miss
  * service time, periodic refresh with bounded deferral, and a small
  * priority/row/age scheduler. All constants are compile-time fixed so the
  * default build keeps every checked-in cycle contract and an opted-in build
  * is cycle-deterministic.
  */
object MemCtlConfig {
  /** Input request table entries (bounded). */
  val QueueDepth = 4
  val QueueIdxBits = 2
  /** External banks. */
  val Banks = 4
  val BankBits = 2
  /** 64-byte lines per bank open row (10-bit row: 4 banks x 4 lines). */
  val ColLineBits = 2
  val LinesPerBankRow = 1 << ColLineBits
  /** Service cycles for a row hit (column access) and extra cost for a row
    * miss (precharge + activate) before the column access. */
  val ColumnCycles = 2
  val RowMissPenalty = 4
  /** Refresh timing: interval between refresh events and refresh busy cycles. */
  val RefreshInterval = 64
  val RefreshCycles = 4
  /** Waiting-request age (cycles) at which aging promotion applies. */
  val AgingThreshold = 8
  /** The external transfer ABI stays one 64-byte line; 128 B lines are not
    * supported by this increment and an attempt to select them is rejected by
    * the validated host control register rather than silently changing ABI. */
  val LineBytesUpperBound = 64
  /** Capability word layout (see docs/perf.md):
    *   [0] compiled/enabled, [7:4] queue entries, [11:8] banks,
    *   [15:12] lines per bank row, [19:16] row-hit cycles,
    *   [23:20] row-miss extra cycles, [27:24] reserved 0,
    *   [31:28] line bytes / 16 (4 = 64 B). */
  val Capability: BigInt =
    (BigInt(1) << 0) |
      (BigInt(QueueDepth) << 4) |
      (BigInt(Banks) << 8) |
      (BigInt(LinesPerBankRow) << 12) |
      (BigInt(ColumnCycles) << 16) |
      (BigInt(RowMissPenalty) << 20) |
      (BigInt(LineBytesUpperBound / 16) << 28)
}

/** Named IO for [[MemController]]. */
class MemControllerIO(c: AuroraConfig) extends Bundle {
  /** Upstream (L2 external port / pre-L2 bypass master) side. */
  val in = Flipped(new AuroraMemPort(c))
  /** Downstream backing-store side. */
  val out = new AuroraMemPort(c)
  /** Runtime enable; reset value is owned by the host control register. When
    * clear and quiescent, requests pass combinationally to `out` with no
    * queueing/timing and no counter updates. */
  val enable = Input(Bool())
  val refreshEnable = Input(Bool())
  val agingEnable = Input(Bool())
  val forceRefresh = Input(Bool())
  val clearCounters = Input(Bool())
  val stats = Output(new Bundle {
    val busy = Bool()
    val refreshActive = Bool()
    val refreshDue = Bool()
    val queueCount = UInt(4.W)
    val openRowMask = UInt(MemCtlConfig.Banks.W)
    val requests = UInt(32.W)
    val rowHits = UInt(32.W)
    val rowMisses = UInt(32.W)
    val bankConflicts = UInt(32.W)
    val refreshes = UInt(32.W)
    val refreshDeferred = UInt(32.W)
    val agingPicks = UInt(32.W)
    val readGrants = UInt(32.W)
    val writeGrants = UInt(32.W)
    val atomicGrants = UInt(32.W)
    val queueCycles = UInt(32.W)
    val maxQueue = UInt(32.W)
    val activeCycles = UInt(32.W)
    val refreshActiveCycles = UInt(32.W)
    val lastAddrLo = UInt(32.W)
    // G4.2h/S5.1 multi-outstanding evidence (all zero/1 in the single-request
    // default controller so existing counters and cycle contracts are exact).
    val maxOutstanding = UInt(4.W)
    val peakOutstanding = UInt(32.W)
    val fairnessPicks = UInt(32.W)
    val reorderedGrants = UInt(32.W)
    val bankReadyWait = UInt(32.W)
  })
}

/** One input-request table entry. */
class MemCtlEntry(c: AuroraConfig) extends Bundle {
  val valid = Bool()
  val req = new AuroraMemReq(c)
  val age = UInt(32.W)
}

/** G4.2g bounded opt-in external memory controller.
  *
  * Bounded model: 4-entry input table, 4 banks with an open-row register per
  * bank (1 KiB row: 4 lines per bank row), deterministic service latency
  * (2-cycle row hit, 6-cycle row miss), periodic refresh (64-cycle interval,
  * 4-cycle busy) with bounded deferral behind at most one active external
  * transaction, and a row/priority/age scheduler (aging threshold 8 cycles).
  * One external request is outstanding at a time; responses preserve the
  * request id. Same-line requests are granted in arrival order; atomics are
  * never reordered against an older queued request to the same line.
  */
abstract class MemControllerBase(c: AuroraConfig) extends Module {
  val io = IO(new MemControllerIO(c))
}

class MemController(c: AuroraConfig) extends MemControllerBase(c) {
  import MemCtlConfig._
  override def desiredName = "MemController"

  val lineBytes = c.dataBits / 8
  require(lineBytes == LineBytesUpperBound,
    "MemController requires the 64-byte line ABI")
  val lineOffBits = log2Ceil(lineBytes)
  val bankShift = lineOffBits + ColLineBits
  val rowShift = bankShift + BankBits
  val rowBits = c.addrBits - rowShift
  require(QueueDepth == (1 << QueueIdxBits), "queue depth must match index width")

  def lineOf(a: UInt): UInt = a(c.addrBits - 1, lineOffBits)
  def bankOf(a: UInt): UInt = a(bankShift + BankBits - 1, bankShift)
  def rowOf(a: UInt): UInt = a(c.addrBits - 1, rowShift)

  // ------------------------------------------------------------ request table
  val q = RegInit(VecInit(Seq.fill(QueueDepth)(
    0.U.asTypeOf(new MemCtlEntry(c)))))
  val qValid = VecInit((0 until QueueDepth).map(i => q(i).valid))
  val freeVec = VecInit((0 until QueueDepth).map(i => !q(i).valid))
  val freeAny = freeVec.asUInt.orR
  val freeIdx = PriorityEncoder(freeVec).pad(QueueIdxBits)
  val qCount = PopCount(qValid)
  val qEmpty = !qValid.asUInt.orR

  // --------------------------------------------------------------- row state
  val openRowValid = RegInit(VecInit(Seq.fill(Banks)(false.B)))
  val openRow = RegInit(VecInit(Seq.fill(Banks)(
    0.U(rowBits.W))))

  // --------------------------------------------------------- refresh state
  val refreshTimer = RegInit((RefreshInterval - 1).U(7.W))
  val refreshDue = RegInit(false.B)
  val refreshActive = RegInit(false.B)
  val refreshCnt = RegInit(0.U(3.W))

  // -------------------------------------------------------------- active txn
  val busy = RegInit(false.B)
  val activeReq = RegInit(0.U.asTypeOf(new AuroraMemReq(c)))
  val serviceCnt = RegInit(0.U(4.W))
  val outReqSent = RegInit(false.B)
  val respHave = RegInit(false.B)
  val respReg = RegInit(0.U.asTypeOf(new AuroraMemResp(c)))

  // Transparent bypass only when disabled and nothing is queued/active.
  val bypass = !io.enable && !busy && qEmpty

  // Upstream request acceptance.
  val qEnqFire = !bypass && io.enable && io.in.req.valid && freeAny
  io.in.req.ready := Mux(bypass, io.out.req.ready,
    io.enable && freeAny)

  // --------------------------------------------------------------- scheduler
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

  // Selection order: aged requests promote ahead of non-aged requests; both
  // aged and non-aged groups compare row-hit, priority class (atomic > read >
  // write), age (older first) and finally a stable low index.
  var bestValid = false.B
  var bestAged = false.B
  var bestRowHit = false.B
  var bestPrio = 0.U(2.W)
  var bestAge = 0.U(32.W)
  var bestIdx = 0.U(QueueIdxBits.W)
  for (i <- 0 until QueueDepth) {
    val v = eligVec(i)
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
    val cmpIdx = i.U(QueueIdxBits.W) < bestIdx
    val eqHi = hi === bestRowHit
    val eqPrio = pi === bestPrio
    val eqAge = agi === bestAge
    // Aged group: oldest first, then row hit, class, index.
    // Non-aged group: row hit, class, oldest, then index.
    val betterAged = Mux(cmpAge, true.B,
      Mux(eqAge,
        Mux(cmpHi, true.B,
          Mux(eqHi,
            Mux(cmpPrio, true.B,
              Mux(eqPrio, cmpIdx, false.B)),
            false.B)),
        false.B))
    val betterYoung = Mux(cmpHi, true.B,
      Mux(eqHi,
        Mux(cmpPrio, true.B,
          Mux(eqPrio,
            Mux(cmpAge, true.B,
              Mux(eqAge, cmpIdx, false.B)),
            false.B)),
        false.B))
    val betterSame = Mux(bothAged, betterAged, betterYoung)
    val better = v && (!bestValid || cmpAged ||
      (cmpSameAged && betterSame))
    bestIdx = Mux(better, i.U(QueueIdxBits.W), bestIdx)
    bestValid = bestValid || v
    bestAged = Mux(better, ai, bestAged)
    bestRowHit = Mux(better, hi, bestRowHit)
    bestPrio = Mux(better, pi, bestPrio)
    bestAge = Mux(better, agi, bestAge)
  }
  val selIdx = bestIdx
  val anyEligible = bestValid

  val startRefresh = !bypass && io.enable && !refreshActive &&
    refreshDue && !busy
  val grant = !bypass && !busy && !refreshActive && !refreshDue &&
    (io.enable || !qEmpty) && anyEligible

  val selReq = q(selIdx).req
  val selBank = bankOf(selReq.addr)
  val selRow = rowOf(selReq.addr)
  val selRowHit = rowHitVec(selIdx)
  val selAged = agedVec(selIdx)
  val selLatency = Mux(selRowHit, ColumnCycles.U(4.W),
    (ColumnCycles + RowMissPenalty).U(4.W))

  // Bank conflict evidence: on each grant count the other queued requests
  // addressing the same bank.
  val sameBankOther = VecInit((0 until QueueDepth).map { j =>
    q(j).valid && (j.U(QueueIdxBits.W) =/= selIdx) &&
      (bankOf(q(j).req.addr) === selBank)
  })
  val bankConflictInc = PopCount(sameBankOther)

  // ------------------------------------------------------------- memory port
  io.out.req.valid := Mux(bypass, io.in.req.valid,
    busy && !outReqSent)
  io.out.req.bits := Mux(bypass, io.in.req.bits, activeReq)
  io.out.resp.ready := Mux(bypass, io.in.resp.ready,
    busy && outReqSent && !respHave)

  val outReqFire = io.out.req.valid && io.out.req.ready
  val outRespFire = io.out.resp.valid && io.out.resp.ready
  val respDone = busy && respHave && (serviceCnt === 0.U)
  io.in.resp.valid := Mux(bypass, io.out.resp.valid, respDone)
  io.in.resp.bits := Mux(bypass, io.out.resp.bits, respReg)
  val inRespFire = io.in.resp.valid && io.in.resp.ready

  // ------------------------------------------------------------- sequential
  // Age queued entries.
  for (i <- 0 until QueueDepth) {
    when(q(i).valid) {
      when(q(i).age =/= 0xffffffffL.U) {
        q(i).age := q(i).age + 1.U
      }
    }
  }
  when(qEnqFire) {
    q(freeIdx).valid := true.B
    q(freeIdx).req := io.in.req.bits
    q(freeIdx).age := 0.U
  }
  when(grant) {
    q(selIdx).valid := false.B
    q(selIdx).age := 0.U
    activeReq := selReq
    serviceCnt := selLatency
    busy := true.B
    outReqSent := false.B
    respHave := false.B
    openRowValid(selBank) := true.B
    openRow(selBank) := selRow
  }

  when(busy) {
    when(serviceCnt =/= 0.U) {
      serviceCnt := serviceCnt - 1.U
    }
    when(outReqFire) {
      outReqSent := true.B
    }
    when(outRespFire) {
      respHave := true.B
      val r = Wire(new AuroraMemResp(c))
      r := io.out.resp.bits
      r.id := activeReq.id
      respReg := r
    }
    when(!bypass && inRespFire) {
      busy := false.B
      outReqSent := false.B
      respHave := false.B
    }
  }

  // Refresh scheduling and open-row invalidation.
  when(io.refreshEnable && !refreshActive && !refreshDue) {
    when(refreshTimer === 0.U) {
      refreshDue := true.B
    }.otherwise {
      refreshTimer := refreshTimer - 1.U
    }
  }
  when(io.forceRefresh && !refreshActive) {
    refreshDue := true.B
  }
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

  when(io.clearCounters) {
    requests := 0.U
    rowHits := 0.U
    rowMisses := 0.U
    bankConflicts := 0.U
    refreshes := 0.U
    refreshDeferred := 0.U
    agingPicks := 0.U
    readGrants := 0.U
    writeGrants := 0.U
    atomicGrants := 0.U
    queueCycles := 0.U
    maxQueue := 0.U
    activeCycles := 0.U
    refreshActiveCycles := 0.U
    lastAddrLo := 0.U
  }.otherwise {
    when(qEnqFire) { requests := requests + 1.U }
    when(grant) {
      when(selRowHit) { rowHits := rowHits + 1.U }
        .otherwise { rowMisses := rowMisses + 1.U }
      bankConflicts := bankConflicts + bankConflictInc
      when(selAged) { agingPicks := agingPicks + 1.U }
      when(selReq.atomic) { atomicGrants := atomicGrants + 1.U }
        .elsewhen(selReq.write) { writeGrants := writeGrants + 1.U }
        .otherwise { readGrants := readGrants + 1.U }
      lastAddrLo := selReq.addr(31, 0)
    }
    when(busy) { activeCycles := activeCycles + 1.U }
    when(io.enable && refreshDue && busy) {
      refreshDeferred := refreshDeferred + 1.U
    }
    when(startRefresh) { refreshes := refreshes + 1.U }
    when(refreshActive) {
      refreshActiveCycles := refreshActiveCycles + 1.U
    }
    queueCycles := queueCycles + qCount
    when(qCount > maxQueue) { maxQueue := qCount }
  }

  io.stats.busy := busy
  io.stats.refreshActive := refreshActive
  io.stats.refreshDue := refreshDue
  io.stats.queueCount := qCount.pad(4)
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
  io.stats.maxOutstanding := 1.U
  io.stats.peakOutstanding := Mux(busy, 1.U, 0.U)
  io.stats.fairnessPicks := 0.U
  io.stats.reorderedGrants := 0.U
  io.stats.bankReadyWait := 0.U
}
