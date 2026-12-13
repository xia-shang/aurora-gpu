package aurora

import chisel3._
import chisel3.simulator.EphemeralSimulator._
import munit.FunSuite

/** Directed benches for the G3.1 ready-mask scheduler and per-warp scoreboard. */
class SchedulerSpec extends FunSuite {

  override def munitTimeout: scala.concurrent.duration.Duration =
    scala.concurrent.duration.Duration(300, "s")

  test("round-robin grants ready warps in rotation") {
    simulate(new WarpScheduler(4, WarpSchedPolicy.RoundRobin)) { dut =>
      dut.io.enable.poke(true.B)
      dut.io.ready.poke("b1111".U)
      dut.io.fire.poke(true.B)
      dut.io.chosen.expect(0.U)
      dut.clock.step()
      dut.io.chosen.expect(1.U)
      dut.clock.step()
      dut.io.chosen.expect(2.U)
      dut.clock.step()
      dut.io.chosen.expect(3.U)
      dut.clock.step()
      dut.io.chosen.expect(0.U)

      // A sparse mask starts at the next ready warp at/after the pointer.
      dut.io.ready.poke("b1100".U)
      dut.io.chosen.expect(2.U)
      dut.clock.step()
      dut.io.ready.poke("b0010".U)
      dut.io.chosen.expect(1.U)
      dut.clock.step()
      dut.io.ready.poke(0.U)
      dut.io.valid.expect(false.B)
      dut.io.stats.grants.expect(6.U)
    }
  }

  test("GTO prefers the ready warp with the oldest last-issue stamp") {
    simulate(new WarpScheduler(4, WarpSchedPolicy.Gto, ageBits = 8)) { dut =>
      dut.io.enable.poke(true.B)
      // Warps 0 and 3 are ready. Warp 0 is the tie-break winner first.
      dut.io.ready.poke("b1001".U)
      dut.io.fire.poke(true.B)
      dut.io.chosen.expect(0.U)
      dut.clock.step()
      // Warp 3 has aged by one enabled cycle, warp 0 reset to zero.
      dut.io.chosen.expect(3.U)
      dut.clock.step()
      // Both ready warps are now young; warp 0 wins the tie.
      dut.io.chosen.expect(0.U)
      dut.io.stats.gtoOverrides.expect(1.U)
    }
  }

  test("scoreboard blocks only the warp with an outstanding access") {
    simulate(new WarpScoreboard(4)) { dut =>
      dut.io.flush.poke(false.B)
      dut.io.perfClear.poke(false.B)
      dut.io.dispatch.foreach(_.poke(false.B))
      dut.io.complete.foreach(_.poke(false.B))
      dut.clock.step()
      dut.io.ready(1).expect(true.B)

      dut.io.dispatch(1).poke(true.B)
      dut.clock.step()
      dut.io.dispatch(1).poke(false.B)
      dut.io.ready(1).expect(false.B)
      dut.io.ready(0).expect(true.B)
      dut.io.pending(1).expect(1.U)

      // A second outstanding access for the same warp increments the count.
      dut.io.dispatch(1).poke(true.B)
      dut.clock.step()
      dut.io.dispatch(1).poke(false.B)
      dut.io.pending(1).expect(2.U)
      dut.io.stats.maxPending.expect(1.U) // one warp, not two accesses

      dut.io.complete(1).poke(true.B)
      dut.clock.step()
      dut.io.complete(1).poke(false.B)
      dut.io.ready(1).expect(false.B)
      dut.io.pending(1).expect(1.U)

      dut.io.complete(1).poke(true.B)
      dut.clock.step()
      dut.io.complete(1).poke(false.B)
      dut.io.ready(1).expect(true.B)
      dut.io.stats.dispatches.expect(2.U)
      dut.io.stats.completes.expect(2.U)
    }
  }

  test("scoreboard maxPending counts distinct outstanding warps") {
    simulate(new WarpScoreboard(4)) { dut =>
      dut.io.flush.poke(false.B)
      dut.io.perfClear.poke(false.B)
      dut.io.dispatch.foreach(_.poke(false.B))
      dut.io.complete.foreach(_.poke(false.B))
      dut.clock.step()
      // G3.4: two LSU slots allow two warps to be pending in the same cycle.
      dut.io.dispatch(0).poke(true.B)
      dut.io.dispatch(2).poke(true.B)
      dut.clock.step()
      dut.io.dispatch.foreach(_.poke(false.B))
      dut.io.pending(0).expect(1.U)
      dut.io.pending(2).expect(1.U)
      // The max counter observes the post-edge pending mask on the next cycle.
      dut.clock.step()
      dut.io.stats.maxPending.expect(2.U)
    }
  }

  test("scoreboard flush clears every pending warp at launch") {
    simulate(new WarpScoreboard(4)) { dut =>
      dut.io.flush.poke(false.B)
      dut.io.perfClear.poke(false.B)
      dut.io.dispatch.foreach(_.poke(false.B))
      dut.io.complete.foreach(_.poke(false.B))
      dut.io.dispatch(0).poke(true.B)
      dut.io.dispatch(3).poke(true.B)
      dut.clock.step()
      dut.io.dispatch.foreach(_.poke(false.B))
      dut.io.ready(0).expect(false.B)
      dut.io.ready(3).expect(false.B)
      dut.io.flush.poke(true.B)
      dut.clock.step()
      dut.io.flush.poke(false.B)
      dut.io.ready(0).expect(true.B)
      dut.io.ready(3).expect(true.B)
    }
  }
}
