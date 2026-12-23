package aurora

import chisel3._
import chisel3.util._

/** Warp scheduler policy (G3.1).
  *
  * `RoundRobin` is the v1 default and preserves the original issue order
  * exactly. `Gto` is a greedy-then-oldest approximation: a per-warp age
  * counter advances while the warp is ready but not granted, and the ready
  * warp with the largest age is granted next (ties: lowest warp index). The
  * age freezes while a warp is not ready, so a warp that is blocked on its
  * scoreboard cannot accumulate priority.
  */
sealed trait WarpSchedPolicy

object WarpSchedPolicy {
  case object RoundRobin extends WarpSchedPolicy
  case object Gto extends WarpSchedPolicy
}

/** Ready-mask warp picker with pluggable round-robin / GTO priority.
  *
  * The scheduler owns no architectural state: `enable` is the pipeline
  * "can issue now" condition and `ready` is the per-warp eligibility mask
  * (active, not at a barrier, scoreboard-clear, not parked by a busy LSU).
  * `fire` advances the round-robin pointer / GTO ages only when the issue
  * handshake completes, so a stalled instruction-cache port cannot skip a
  * warp.
  */
class WarpScheduler(val warps: Int, val policy: WarpSchedPolicy, val ageBits: Int = 16)
    extends Module {
  require(warps >= 2)
  val io = IO(new Bundle {
    val enable = Input(Bool())
    val ready = Input(UInt(warps.W))
    val fire = Input(Bool())
    val chosen = Output(UInt(log2Ceil(warps).W))
    val valid = Output(Bool())
    val perfClear = Input(Bool())
    val stats = Output(new Bundle {
      val grants = UInt(32.W)
      /** Sum of `popcount(ready)` over enabled cycles: eligible warp-cycles. */
      val eligibleWarpCycles = UInt(32.W)
      /** GTO grants that picked an older warp while a younger one was ready. */
      val gtoOverrides = UInt(32.W)
      val maxAge = UInt(ageBits.W)
    })
  })

  val rr = RegInit(0.U(log2Ceil(warps).W))
  // Rotate the ready mask so the earliest ready warp at/after `rr` wins. The
  // fixed-width add is modulo `warps` because `warps` is a power of two.
  val rrVec = VecInit((0 until warps).map(i => io.ready((rr + i.U) % warps.U)))
  val rrChosen = (rr + PriorityEncoder(rrVec)) % warps.U

  val ages = RegInit(VecInit(Seq.fill(warps)(0.U(ageBits.W))))
  val maxAgeVal = (0 until warps)
    .map(w => Mux(io.ready(w), ages(w), 0.U(ageBits.W)))
    .reduce((a, b) => Mux(a > b, a, b))
  val oldest = VecInit((0 until warps).map(w => io.ready(w) && ages(w) === maxAgeVal))
  val gtoChosen = PriorityEncoder(oldest)
  val minAgeVal = (0 until warps)
    .map(w => Mux(io.ready(w), ages(w), ((BigInt(1) << ageBits) - 1).U(ageBits.W)))
    .reduce((a, b) => Mux(a < b, a, b))

  val anyReady = io.ready.orR
  io.valid := io.enable && anyReady
  io.chosen := (if (policy == WarpSchedPolicy.Gto) gtoChosen else rrChosen)

  val maxCount = ((BigInt(1) << ageBits) - 1).U
  when(io.enable) {
    for (w <- 0 until warps) {
      when(io.ready(w)) {
        when(io.fire && io.chosen === w.U) { ages(w) := 0.U }
          .elsewhen(ages(w) =/= maxCount) { ages(w) := ages(w) + 1.U }
      }
    }
  }
  when(io.fire) {
    rr := Mux(io.chosen === (warps - 1).U, 0.U, io.chosen + 1.U)
  }

  val stGrants = RegInit(0.U(32.W))
  val stEligible = RegInit(0.U(32.W))
  val stGtoOverrides = RegInit(0.U(32.W))
  when(io.perfClear) {
    stGrants := 0.U
    stEligible := 0.U
    stGtoOverrides := 0.U
  }.otherwise {
    when(io.enable) { stEligible := stEligible + PopCount(io.ready) }
    when(io.fire) {
      stGrants := stGrants + 1.U
      if (policy == WarpSchedPolicy.Gto) {
        when(ages(io.chosen) > minAgeVal) {
          stGtoOverrides := stGtoOverrides + 1.U
        }
      }
    }
  }
  io.stats.grants := stGrants
  io.stats.eligibleWarpCycles := stEligible
  io.stats.gtoOverrides := stGtoOverrides
  io.stats.maxAge := ages.reduce((a, b) => Mux(a > b, a, b))
}

/** Per-warp long-scoreboard state (G3.1).
  *
  * `pending(w)` counts outstanding memory instructions for warp `w` (two bits,
  * saturating at three) and `ready(w)` is the issue-eligibility bit: only the
  * warp that owns an outstanding access is blocked. The v1 LSU is
  * single-outstanding, so at most one warp is pending at a time; the counter
  * is sized for the multi-outstanding LSU of G3.4. `flush` clears all state at
  * a kernel launch.
  */
class WarpScoreboard(val warps: Int, val countBits: Int = 2) extends Module {
  val maxPending = (1 << countBits) - 1
  val io = IO(new Bundle {
    val dispatch = Input(Vec(warps, Bool()))
    val complete = Input(Vec(warps, Bool()))
    val flush = Input(Bool())
    val ready = Output(Vec(warps, Bool()))
    val pending = Output(Vec(warps, UInt(countBits.W)))
    val perfClear = Input(Bool())
    val stats = Output(new Bundle {
      val dispatches = UInt(32.W)
      val completes = UInt(32.W)
      /** Sum over cycles of the number of warps with an outstanding access. */
      val pendingWarpCycles = UInt(32.W)
      val maxPending = UInt(8.W)
    })
  })

  val pending = RegInit(VecInit(Seq.fill(warps)(0.U(countBits.W))))
  val stDispatch = RegInit(0.U(32.W))
  val stComplete = RegInit(0.U(32.W))
  val stPendingCycles = RegInit(0.U(32.W))
  val stMax = RegInit(0.U(8.W))

  when(io.flush) {
    for (w <- 0 until warps) { pending(w) := 0.U }
  }.otherwise {
    for (w <- 0 until warps) {
      val inc = io.dispatch(w) && pending(w) =/= maxPending.U
      val dec = io.complete(w) && pending(w) =/= 0.U
      when(inc && !dec) { pending(w) := pending(w) + 1.U }
        .elsewhen(dec && !inc) { pending(w) := pending(w) - 1.U }
    }
  }
  for (w <- 0 until warps) { io.ready(w) := pending(w) === 0.U }
  io.pending := pending

  when(io.perfClear) {
    stDispatch := 0.U
    stComplete := 0.U
    stPendingCycles := 0.U
    stMax := 0.U
  }.otherwise {
    val dispatchCount: UInt = if (warps == 1)
      Mux(io.dispatch(0), 1.U(32.W), 0.U(32.W))
      else PopCount(io.dispatch).pad(32)
    val completeCount: UInt = if (warps == 1)
      Mux(io.complete(0), 1.U(32.W), 0.U(32.W))
      else PopCount(io.complete).pad(32)
    stDispatch := stDispatch + dispatchCount
    stComplete := stComplete + completeCount
    stPendingCycles := stPendingCycles +
      pending.map(_.pad(32)).reduce((a, b) => (a +& b)(31, 0))
    val pendingWarps: UInt = if (warps == 1)
      Mux(pending(0) =/= 0.U, 1.U(8.W), 0.U(8.W))
      else PopCount(pending.map(w => w =/= 0.U)).pad(8)
    when(pendingWarps > stMax) { stMax := pendingWarps }
  }
  io.stats.dispatches := stDispatch
  io.stats.completes := stComplete
  io.stats.pendingWarpCycles := stPendingCycles
  io.stats.maxPending := stMax
}

/** A3.4a bounded opt-in multi-scheduler warp shell.
  *
  * The shell partitions the resident warps of one CU across `schedulers`
  * contexts (1, 2 or 4). Warp `w` is owned by scheduler `w % schedulers`, so
  * every scheduler owns `warps / schedulers` resident wave32 streams. Each
  * scheduler picks one ready owned warp with the configured local policy
  * (`RoundRobin` or `Gto`), and a deterministic top-level arbiter selects one
  * scheduler candidate for the CU's single shared issue slot:
  *
  *  - `RoundRobin`: round-robin across scheduler contexts with a ready local
  *    candidate, advancing only on `fire`;
  *  - `Gto`: greedy-then-oldest across ready scheduler candidates, comparing
  *    the local winner's per-warp age (ties: lowest scheduler index).
  *
  * With `schedulers = 1` the shell is cycle- and counter-equivalent to the
  * legacy [[WarpScheduler]] for both policies. It owns no architectural state
  * and does not add issue bandwidth: `ready` is the existing eligibility mask
  * (scoreboard, barrier, LSU/TEX slots, active lanes), `enable` is the
  * pipeline issue window and `fire` is the actual issue handshake. The shell
  * exposes per-scheduler eligible (ready warp-cycles), grant (cycles with a
  * ready local candidate), issue (fired slots won) and stall (ready local
  * candidate not issued) counters alongside the legacy aggregate counters.
  */
class WarpSchedulerShell(val warps: Int, val schedulers: Int,
                         val policy: WarpSchedPolicy, val ageBits: Int = 16)
    extends Module {
  require(warps >= 1)
  require(schedulers == 1 || schedulers == 2 || schedulers == 4,
    "schedulers must be 1, 2 or 4 (bounded multi-scheduler warp shell)")
  require(warps >= schedulers && warps % schedulers == 0,
    "warpsPerCU must be a multiple of schedulers (each scheduler owns resident warps)")
  val maxSchedulers = 4
  val perSched = warps / schedulers
  val wBits = math.max(1, log2Ceil(warps))
  val sBits = math.max(1, log2Ceil(schedulers))
  val pBits = math.max(1, log2Ceil(perSched))

  val io = IO(new Bundle {
    val enable = Input(Bool())
    val ready = Input(UInt(warps.W))
    val fire = Input(Bool())
    val chosen = Output(UInt(wBits.W))
    val valid = Output(Bool())
    val chosenSched = Output(UInt(sBits.W))
    val perfClear = Input(Bool())
    val stats = Output(new Bundle {
      val grants = UInt(32.W)
      /** Sum of `popcount(ready)` over enabled cycles: eligible warp-cycles. */
      val eligibleWarpCycles = UInt(32.W)
      /** GTO grants that picked an older warp while a younger one was ready. */
      val gtoOverrides = UInt(32.W)
      val maxAge = UInt(ageBits.W)
      val perScheduler = Vec(maxSchedulers, new Bundle {
        val eligible = UInt(32.W)
        val grants = UInt(32.W)
        val issues = UInt(32.W)
        val stalls = UInt(32.W)
      })
    })
  })

  def pe1(vec: Seq[Bool], width: Int): UInt = {
    if (vec.length == 1) 0.U(width.W)
    else PriorityEncoder(VecInit(vec)).pad(width)
  }

  val maxCount = ((BigInt(1) << ageBits) - 1).U
  // Per-scheduler round-robin pointer over its owned residents (p index).
  val rr = RegInit(VecInit(Seq.fill(schedulers)(0.U(pBits.W))))
  val topRr = RegInit(0.U(sBits.W))
  val ages = RegInit(VecInit(Seq.fill(warps)(0.U(ageBits.W))))

  val localReadyVec = Wire(Vec(schedulers, UInt(perSched.W)))
  val localAny = Wire(Vec(schedulers, Bool()))
  val localChosenP = Wire(Vec(schedulers, UInt(pBits.W)))
  val localChosenW = Wire(Vec(schedulers, UInt(wBits.W)))
  val localAge = Wire(Vec(schedulers, UInt(ageBits.W)))

  for (s <- 0 until schedulers) {
    val owned = (0 until perSched).map(p => s + p * schedulers)
    localReadyVec(s) := VecInit(owned.map(w => io.ready(w))).asUInt
    localAny(s) := localReadyVec(s).orR
    val rrCur = rr(s)
    val rrVec = VecInit((0 until perSched).map { p =>
      if (perSched == 1) localReadyVec(s)(0)
      else {
        val idx = (rrCur + p.U)(pBits - 1, 0)
        localReadyVec(s)(idx)
      }
    })
    val rrP =
      if (perSched == 1) 0.U(pBits.W)
      else (rrCur + pe1(rrVec, pBits).pad(pBits))(pBits - 1, 0)
    val localAges = owned.map(w => ages(w))
    val maxAgeLocal = localAges.zipWithIndex
      .map { case (a, p) => Mux(io.ready(owned(p)), a, 0.U(ageBits.W)) }
      .reduce((a, b) => Mux(a > b, a, b))
    val oldestLocal = VecInit(localAges.zipWithIndex.map { case (a, p) =>
      io.ready(owned(p)) && a === maxAgeLocal
    })
    val gtoP = pe1(oldestLocal, pBits)
    localChosenP(s) := (if (policy == WarpSchedPolicy.Gto) gtoP else rrP)
    localChosenW(s) := (owned(0).U +&
      (localChosenP(s).pad(wBits) * schedulers.U))(wBits - 1, 0)
    val localAgeVec = VecInit(localAges)
    localAge(s) := Mux(localAny(s),
      if (perSched == 1) localAges(0)
      else localAgeVec(localChosenP(s)),
      0.U(ageBits.W))
  }

  val schedValid = VecInit((0 until schedulers).map(s => localAny(s)))
  val anySchedValid = schedValid.asUInt.orR
  val topVec = VecInit((0 until schedulers).map { off =>
    val idx = if (schedulers == 1) 0.U(sBits.W)
      else (topRr + off.U)(sBits - 1, 0)
    localAny(idx)
  })
  val topRrChosen =
    if (schedulers == 1) 0.U(sBits.W)
    else (topRr + pe1(topVec, sBits).pad(sBits))(sBits - 1, 0)
  val candAges = (0 until schedulers).map(s =>
    Mux(localAny(s), localAge(s), 0.U(ageBits.W)))
  val maxSchedAge = candAges.reduce((a, b) => Mux(a > b, a, b))
  val oldestSched = VecInit((0 until schedulers).map(s =>
    localAny(s) && localAge(s) === maxSchedAge))
  val topGtoChosen = pe1(oldestSched, sBits)
  val chosenSched = Mux(anySchedValid,
    if (policy == WarpSchedPolicy.Gto) topGtoChosen else topRrChosen,
    0.U(sBits.W))

  io.valid := io.enable && anySchedValid
  io.chosenSched := chosenSched
  io.chosen := (if (schedulers == 1) localChosenW(0)
    else VecInit((0 until schedulers).map(s => localChosenW(s)))(chosenSched))

  // Update per-warp GTO ages on every enabled cycle (legacy-equivalent for
  // schedulers = 1) and advance pointers only when an instruction fires.
  when(io.enable) {
    for (w <- 0 until warps) {
      when(io.ready(w)) {
        when(io.fire && io.chosen === w.U) { ages(w) := 0.U }
          .elsewhen(ages(w) =/= maxCount) { ages(w) := ages(w) + 1.U }
      }
    }
  }
  when(io.fire) {
    for (s <- 0 until schedulers) {
      when(chosenSched === s.U) {
        rr(s) := (if (perSched == 1) 0.U
          else Mux(localChosenP(s) === (perSched - 1).U, 0.U,
            localChosenP(s) + 1.U))
      }
    }
    topRr := (if (schedulers == 1) 0.U
      else Mux(chosenSched === (schedulers - 1).U, 0.U,
        chosenSched + 1.U))
  }

  val stGrants = RegInit(0.U(32.W))
  val stEligible = RegInit(0.U(32.W))
  val stGtoOverrides = RegInit(0.U(32.W))
  val stEligiblePS = RegInit(VecInit(Seq.fill(maxSchedulers)(0.U(32.W))))
  val stGrantsPS = RegInit(VecInit(Seq.fill(maxSchedulers)(0.U(32.W))))
  val stIssuesPS = RegInit(VecInit(Seq.fill(maxSchedulers)(0.U(32.W))))
  val stStallsPS = RegInit(VecInit(Seq.fill(maxSchedulers)(0.U(32.W))))

  val minAgeVal = (0 until warps)
    .map(w => Mux(io.ready(w), ages(w), maxCount))
    .reduce((a, b) => Mux(a < b, a, b))

  when(io.perfClear) {
    stGrants := 0.U
    stEligible := 0.U
    stGtoOverrides := 0.U
    stEligiblePS := VecInit(Seq.fill(maxSchedulers)(0.U(32.W)))
    stGrantsPS := VecInit(Seq.fill(maxSchedulers)(0.U(32.W)))
    stIssuesPS := VecInit(Seq.fill(maxSchedulers)(0.U(32.W)))
    stStallsPS := VecInit(Seq.fill(maxSchedulers)(0.U(32.W)))
  }.otherwise {
    when(io.enable) {
      val readyCount: UInt = if (warps == 1)
        Mux(io.ready(0), 1.U(32.W), 0.U(32.W))
        else PopCount(io.ready).pad(32)
      stEligible := stEligible + readyCount
      for (s <- 0 until schedulers) {
        val localCount: UInt = if (perSched == 1)
          Mux(localReadyVec(s)(0), 1.U(32.W), 0.U(32.W))
          else PopCount(localReadyVec(s)).pad(32)
        stEligiblePS(s) := stEligiblePS(s) + localCount
        when(localAny(s)) { stGrantsPS(s) := stGrantsPS(s) + 1.U }
        when(localAny(s) && !(io.fire && chosenSched === s.U)) {
          stStallsPS(s) := stStallsPS(s) + 1.U
        }
      }
    }
    when(io.fire) {
      stGrants := stGrants + 1.U
      for (s <- 0 until schedulers) {
        when(chosenSched === s.U) {
          stIssuesPS(s) := stIssuesPS(s) + 1.U
        }
      }
      if (policy == WarpSchedPolicy.Gto) {
        when(ages(io.chosen) > minAgeVal) {
          stGtoOverrides := stGtoOverrides + 1.U
        }
      }
    }
  }
  io.stats.grants := stGrants
  io.stats.eligibleWarpCycles := stEligible
  io.stats.gtoOverrides := stGtoOverrides
  io.stats.maxAge := ages.reduce((a, b) => Mux(a > b, a, b))
  for (s <- 0 until maxSchedulers) {
    if (s < schedulers) {
      io.stats.perScheduler(s).eligible := stEligiblePS(s)
      io.stats.perScheduler(s).grants := stGrantsPS(s)
      io.stats.perScheduler(s).issues := stIssuesPS(s)
      io.stats.perScheduler(s).stalls := stStallsPS(s)
    } else {
      io.stats.perScheduler(s).eligible := 0.U
      io.stats.perScheduler(s).grants := 0.U
      io.stats.perScheduler(s).issues := 0.U
      io.stats.perScheduler(s).stalls := 0.U
    }
  }
}
