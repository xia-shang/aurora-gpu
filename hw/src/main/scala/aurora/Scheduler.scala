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
    stDispatch := stDispatch + PopCount(io.dispatch)
    stComplete := stComplete + PopCount(io.complete)
    stPendingCycles := stPendingCycles +
      pending.map(_.pad(32)).reduce((a, b) => (a +& b)(31, 0))
    val pendingWarps = PopCount(pending.map(w => w =/= 0.U))
    when(pendingWarps > stMax) { stMax := pendingWarps }
  }
  io.stats.dispatches := stDispatch
  io.stats.completes := stComplete
  io.stats.pendingWarpCycles := stPendingCycles
  io.stats.maxPending := stMax
}
