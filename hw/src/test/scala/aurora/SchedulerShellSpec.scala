package aurora

import chisel3._
import chisel3.simulator.EphemeralSimulator._
import munit.FunSuite

/** Directed benches for the A3.4a bounded multi-scheduler warp shell,
  * including exact S=1 equivalence with the legacy scheduler, scoreboard
  * eligibility interaction and negative configuration rejection. */
class SchedulerShellSpec extends FunSuite {

  override def munitTimeout: scala.concurrent.duration.Duration =
    scala.concurrent.duration.Duration(300, "s")

  private def schedMask(bits: Seq[Int]): BigInt =
    bits.zipWithIndex.collect { case (b, i) if b != 0 => BigInt(1) << i }
      .foldLeft(BigInt(0))(_ | _)

  test("config validation accepts 1/2/4 and rejects unsupported combinations") {
    val base = AuroraConfig.default.copy(numCU = 1, clusterCUs = 1,
      warpsPerCU = 4)
    assert(base.copy(schedulers = 1).schedulers == 1)
    assert(base.copy(schedulers = 2).schedulers == 2)
    assert(base.copy(schedulers = 4).schedulers == 4)
    // Banked RF / operand collector is an allowed interaction.
    val rf = base.copy(schedulers = 2, rfBanks = 2,
      operandCollectorEntries = 2)
    assert(rf.schedulers == 2 && rf.rfBanks == 2)
    for (bad <- Seq(0, 3, 8, 64)) {
      intercept[IllegalArgumentException] {
        base.copy(schedulers = bad)
      }
    }
    // Each scheduler must own at least one resident warp; warps must divide.
    intercept[IllegalArgumentException] {
      base.copy(warpsPerCU = 2, schedulers = 4)
    }
    intercept[IllegalArgumentException] {
      base.copy(warpsPerCU = 8, schedulers = 3)
    }
    intercept[IllegalArgumentException] {
      base.copy(warpsPerCU = 2, schedulers = 4, scalarExport = true)
    }
    val scalar = base.copy(warpsPerCU = 2, schedulers = 1,
      scalarExport = true)
    assert(scalar.scalarExport && scalar.schedulers == 1)
  }

  test("schedulers=1 matches legacy WarpScheduler exactly (RR and GTO)") {
    for (policy <- Seq(WarpSchedPolicy.RoundRobin, WarpSchedPolicy.Gto)) {
      simulate(new SchedEquivHarness(4, policy, ageBits = 5)) { dut =>
        dut.io.perfClear.poke(false.B)
        dut.io.enable.poke(false.B)
        dut.io.fire.poke(false.B)
        dut.io.ready.poke(0.U)
        var seed = 0x12345
        def rnd(): Int = {
          seed = (seed * 1103515245 + 12345) & 0x7fffffff
          seed
        }
        for (cyc <- 0 until 160) {
          val r = rnd()
          val ready = (r % 16).U
          val enable = (r & 16) != 0
          val fire = enable && (r & 32) != 0
          val clear = (cyc % 53) == 52
          dut.io.ready.poke(ready)
          dut.io.enable.poke(enable.B)
          dut.io.fire.poke(fire.B)
          dut.io.perfClear.poke(clear.B)
          dut.io.ok.expect(true.B)
          dut.clock.step()
          dut.io.ok.expect(true.B)
        }
      }
    }
  }

  test("2-scheduler shell round-robins fairly across owned residents") {
    simulate(new WarpSchedulerShell(4, 2,
      WarpSchedPolicy.RoundRobin, ageBits = 8)) { dut =>
      dut.io.perfClear.poke(false.B)
      dut.io.enable.poke(true.B)
      dut.io.fire.poke(true.B)
      dut.io.ready.poke("b1111".U)
      val seq = (0 until 8).map { _ =>
        val c = dut.io.chosen.peek().litValue.toInt
        val s = dut.io.chosenSched.peek().litValue.toInt
        dut.io.valid.expect(true.B)
        assert(s == (c % 2), s"chosen warp $c should belong to scheduler ${c % 2}, got $s")
        dut.clock.step()
        c
      }
      assert(seq.take(4) == Seq(0, 1, 2, 3), s"sequence $seq")
      assert(seq.drop(4) == Seq(0, 1, 2, 3), s"sequence $seq")
      // All ready: every scheduler was eligible and granted every cycle.
      for (s <- 0 until 2) {
        dut.io.stats.perScheduler(s).eligible.expect(16.U)
        dut.io.stats.perScheduler(s).grants.expect(8.U)
        dut.io.stats.perScheduler(s).issues.expect(4.U)
        dut.io.stats.perScheduler(s).stalls.expect(4.U)
      }
      dut.io.stats.eligibleWarpCycles.expect(32.U)
      dut.io.stats.grants.expect(8.U)
      // Perf clear resets every aggregate and per-scheduler counter.
      dut.io.perfClear.poke(true.B)
      dut.clock.step()
      dut.io.perfClear.poke(false.B)
      dut.io.stats.eligibleWarpCycles.expect(0.U)
      for (s <- 0 until 2) {
        dut.io.stats.perScheduler(s).eligible.expect(0.U)
        dut.io.stats.perScheduler(s).grants.expect(0.U)
        dut.io.stats.perScheduler(s).issues.expect(0.U)
        dut.io.stats.perScheduler(s).stalls.expect(0.U)
      }
    }
  }

  test("4-scheduler shell rotates sparse masks and stays single-issue") {
    simulate(new WarpSchedulerShell(4, 4,
      WarpSchedPolicy.RoundRobin, ageBits = 8)) { dut =>
      dut.io.perfClear.poke(false.B)
      dut.io.enable.poke(true.B)
      dut.io.fire.poke(true.B)
      // Sparse mask: warps 1 and 3 ready, owned by schedulers 1 and 3.
      dut.io.ready.poke("b1010".U)
      dut.io.chosen.expect(1.U)
      dut.io.chosenSched.expect(1.U)
      dut.clock.step()
      dut.io.chosen.expect(3.U)
      dut.io.chosenSched.expect(3.U)
      dut.clock.step()
      dut.io.chosen.expect(1.U)
      dut.clock.step()
      // Only one shared issue per cycle: total issues equal fire count.
      dut.io.stats.grants.expect(3.U)
      val issues = (0 until 4).map(s =>
        dut.io.stats.perScheduler(s).issues.peek().litValue.toInt).sum
      assert(issues == 3, s"issues $issues")
      dut.io.stats.perScheduler(0).eligible.expect(0.U)
      dut.io.stats.perScheduler(2).eligible.expect(0.U)
      dut.io.stats.perScheduler(1).eligible.expect(3.U)
      dut.io.stats.perScheduler(3).eligible.expect(3.U)
    }
  }

  test("GTO priority is deterministic across scheduler candidates") {
    simulate(new WarpSchedulerShell(4, 2,
      WarpSchedPolicy.Gto, ageBits = 8)) { dut =>
      dut.io.perfClear.poke(false.B)
      dut.io.enable.poke(true.B)
      dut.io.fire.poke(true.B)
      dut.io.ready.poke("b1111".U)
      dut.io.chosen.expect(0.U) // all ages tie -> lowest scheduler/warp
      dut.clock.step()
      dut.io.chosen.expect(2.U) // scheduler 0 local oldest (age 1)
      dut.clock.step()
      dut.io.chosen.expect(1.U) // scheduler 1 local oldest (age 2)
      dut.clock.step()
      dut.io.chosen.expect(3.U)
      dut.clock.step()
      dut.io.stats.gtoOverrides.expect(3.U)
    }
  }

  test("GTO age saturates and counters track enable/fire gating") {
    simulate(new WarpSchedulerShell(4, 2,
      WarpSchedPolicy.Gto, ageBits = 3)) { dut =>
      dut.io.perfClear.poke(false.B)
      dut.io.ready.poke("b1111".U)
      dut.io.enable.poke(false.B)
      dut.io.fire.poke(false.B)
      dut.clock.step()
      dut.io.valid.expect(false.B)
      dut.io.stats.eligibleWarpCycles.expect(0.U)
      dut.io.stats.perScheduler(0).grants.expect(0.U)
      // Enabled cycles with no fire count grants and stalls, not issues.
      dut.io.enable.poke(true.B)
      for (_ <- 0 until 12) dut.clock.step()
      dut.io.stats.grants.expect(0.U)
      dut.io.stats.perScheduler(0).issues.expect(0.U)
      dut.io.stats.perScheduler(0).grants.expect(12.U)
      dut.io.stats.perScheduler(0).stalls.expect(12.U)
      dut.io.stats.maxAge.expect(7.U)
    }
  }

  test("scoreboard-blocked warp is excluded from its scheduler ready mask") {
    simulate(new ScoreboardShellHarness) { dut =>
      dut.io.flush.poke(false.B)
      dut.io.dispatch.foreach(_.poke(false.B))
      dut.io.complete.foreach(_.poke(false.B))
      dut.io.enable.poke(true.B)
      dut.io.fire.poke(true.B)
      dut.clock.step()
      // Warp 3 is pending: ready = 0b0111. With S=2 (interleaved),
      // scheduler 0 owns {0,2} -> local RR 0, scheduler 1 owns {1,3} -> 1.
      dut.io.dispatch(3).poke(true.B)
      dut.clock.step()
      dut.io.dispatch(3).poke(false.B)
      dut.clock.step()
      dut.io.pending(3).expect(1.U)
      // Scheduler 1 has no eligible owned warp while warp 3 is pending.
      dut.io.ready.expect("b0111".U)
      val c = dut.io.chosen.peek().litValue.toInt
      assert(c != 3, s"scoreboard-blocked warp 3 chosen: $c")
      assert(dut.io.valid.peek().litValue == 1)
      dut.io.complete(3).poke(true.B)
      dut.clock.step()
      dut.io.complete(3).poke(false.B)
      dut.clock.step()
      dut.io.ready.expect("b1111".U)
    }
  }
}

class SchedEquivHarness(val warps: Int, val policy: WarpSchedPolicy,
                        val ageBits: Int) extends Module {
  val io = IO(new Bundle {
    val enable = Input(Bool())
    val ready = Input(UInt(warps.W))
    val fire = Input(Bool())
    val perfClear = Input(Bool())
    val ok = Output(Bool())
  })
  val old = Module(new WarpScheduler(warps, policy, ageBits))
  val sh = Module(new WarpSchedulerShell(warps, 1, policy, ageBits))
  old.io.enable := io.enable
  old.io.ready := io.ready
  old.io.fire := io.fire
  old.io.perfClear := io.perfClear
  sh.io.enable := io.enable
  sh.io.ready := io.ready
  sh.io.fire := io.fire
  sh.io.perfClear := io.perfClear
  io.ok := old.io.chosen === sh.io.chosen &&
    old.io.valid === sh.io.valid &&
    old.io.stats.grants === sh.io.stats.grants &&
    old.io.stats.eligibleWarpCycles === sh.io.stats.eligibleWarpCycles &&
    old.io.stats.gtoOverrides === sh.io.stats.gtoOverrides &&
    old.io.stats.maxAge === sh.io.stats.maxAge
}

class ScoreboardShellHarness extends Module {
  val W = 4
  val io = IO(new Bundle {
    val dispatch = Input(Vec(W, Bool()))
    val complete = Input(Vec(W, Bool()))
    val flush = Input(Bool())
    val enable = Input(Bool())
    val fire = Input(Bool())
    val chosen = Output(UInt(2.W))
    val valid = Output(Bool())
    val pending = Output(Vec(W, UInt(2.W)))
    val ready = Output(UInt(W.W))
  })
  val sb = Module(new WarpScoreboard(W))
  val sh = Module(new WarpSchedulerShell(W, 2,
    WarpSchedPolicy.RoundRobin, ageBits = 8))
  sb.io.dispatch := io.dispatch
  sb.io.complete := io.complete
  sb.io.flush := io.flush
  sb.io.perfClear := false.B
  val readyMask = VecInit((0 until W).map(i => sb.io.ready(i))).asUInt
  sh.io.enable := io.enable
  sh.io.fire := io.fire
  sh.io.ready := readyMask
  sh.io.perfClear := false.B
  io.chosen := sh.io.chosen
  io.valid := sh.io.valid
  io.pending := sb.io.pending
  io.ready := readyMask
}
