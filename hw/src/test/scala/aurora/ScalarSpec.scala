package aurora

import chisel3._
import chisel3.simulator.EphemeralSimulator._
import munit.FunSuite

/** Directed checks for the A3.2 opt-in scalar/uniform datapath and export bus. */
class ScalarSpec extends FunSuite {
  override def munitTimeout: scala.concurrent.duration.Duration =
    scala.concurrent.duration.Duration(300, "s")

  test("invalid scalar/export configurations reject at elaboration") {
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(scalarExport = true, useMmu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(scalarExport = true, rfBanks = 2)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(scalarExport = true, rfBanks = 2,
        operandCollectorEntries = 2)
    }
    val ok = AuroraConfig.default.copy(scalarExport = true, useMmu = false)
    assert(ok.scalarExport)
    val off = AuroraConfig.default
    assert(!off.scalarExport)
  }

  test("scalar uniform ALU covers all eight opcodes and rejects reserved") {
    simulate(new ScalarUniformUnit) { dut =>
      dut.io.op.poke(23.U)
      dut.io.a.poke("hffffffff".U)
      dut.io.b.poke(3.U)
      dut.io.y.expect(2.U) // UADD wraps

      dut.io.op.poke(24.U)
      dut.io.a.poke(2.U)
      dut.io.b.poke(5.U)
      dut.io.y.expect("hfffffffd".U) // USUB wraps

      dut.io.op.poke(25.U)
      dut.io.a.poke("hf0f0f0f0".U)
      dut.io.b.poke("h0f0f0fff".U)
      dut.io.y.expect("h000000f0".U)

      dut.io.op.poke(26.U)
      dut.io.y.expect("hffffffff".U)

      dut.io.op.poke(27.U)
      dut.io.y.expect("hffffff0f".U)

      dut.io.op.poke(28.U)
      dut.io.a.poke(1.U)
      dut.io.b.poke(31.U)
      dut.io.y.expect("h80000000".U)

      dut.io.op.poke(29.U)
      dut.io.a.poke("h80000000".U)
      dut.io.b.poke(31.U)
      dut.io.y.expect(1.U) // logical right shift

      dut.io.op.poke(30.U)
      dut.io.y.expect("hffffffff".U) // arithmetic right shift

      dut.io.op.poke(31.U)
      dut.io.y.expect(0.U) // reserved opcode has no ALU operation
    }
  }

  test("single-CU export bus elaborates and accepts one request") {
    val c = AuroraConfig.default.copy(numCU = 1, clusterCUs = 1,
      scalarExport = true, useMmu = false)
    simulate(new ScalarExportBus(c)) { dut =>
      dut.io.req(0).valid.poke(false.B)
      dut.io.enable.poke(true.B)
      dut.io.mode.poke(0.U)
      dut.io.clear.poke(true.B)
      dut.io.pop.poke(false.B)
      dut.io.sel.poke(0.U)
      dut.clock.step()
      dut.io.clear.poke(false.B)
      dut.io.req(0).valid.poke(true.B)
      dut.io.req(0).bits.value.poke(0x12345678L.U)
      dut.io.req(0).bits.tag.poke(0x44.U)
      dut.io.req(0).bits.warp.poke(0.U)
      dut.io.req(0).ready.expect(true.B)
      dut.clock.step()
      dut.io.req(0).valid.poke(false.B)
      dut.io.stats.accepted.expect(1.U)
      dut.io.stats.selValue.expect(0x12345678L.U)
      dut.io.stats.selMeta.expect("h00000044".U)
    }
  }

  test("export bus orders records, validates mode, back-pressures and pops") {
    val c = AuroraConfig.default.copy(numCU = 2, clusterCUs = 2,
      scalarExport = true, useMmu = false)
    simulate(new ScalarExportBus(c)) { dut =>
      for (i <- 0 until 2) { dut.io.req(i).valid.poke(false.B) }
      dut.io.enable.poke(true.B)
      dut.io.mode.poke(0.U)
      dut.io.clear.poke(true.B)
      dut.io.pop.poke(false.B)
      dut.io.sel.poke(0.U)
      dut.clock.step()
      dut.io.clear.poke(false.B)

      // Unsupported mode is rejected, never silently accepted.
      dut.io.mode.poke(1.U)
      dut.io.req(0).valid.poke(true.B)
      dut.io.req(0).bits.value.poke(0x11111111L.U)
      dut.io.req(0).bits.tag.poke(0x12.U)
      dut.io.req(0).bits.warp.poke(1.U)
      dut.io.req(0).ready.expect(false.B)
      dut.clock.step()
      dut.io.req(0).valid.poke(false.B)
      dut.io.mode.poke(0.U)
      dut.io.stats.rejects.expect(1.U)
      dut.io.stats.accepted.expect(0.U)
      dut.io.stats.empty.expect(true.B)

      // Round-robin: both CUs valid, CU0 wins first then CU1.
      dut.io.req(0).valid.poke(true.B)
      dut.io.req(1).valid.poke(true.B)
      dut.io.req(1).bits.value.poke(0x22222222L.U)
      dut.io.req(1).bits.tag.poke(0x22.U)
      dut.io.req(1).bits.warp.poke(1.U)
      dut.io.req(0).ready.expect(true.B)
      dut.io.req(1).ready.expect(false.B)
      dut.clock.step()
      dut.io.req(0).valid.poke(false.B)
      dut.io.req(0).bits.value.poke(0x11111111L.U)
      dut.io.req(0).bits.tag.poke(0x12.U)
      dut.io.req(0).bits.warp.poke(1.U)
      dut.io.stats.occupancy.expect(1.U)
      dut.io.req(0).ready.expect(false.B)
      dut.io.req(1).ready.expect(true.B)
      dut.clock.step()
      dut.io.req(1).valid.poke(false.B)
      dut.io.stats.occupancy.expect(2.U)
      dut.io.stats.accepted.expect(2.U)
      dut.io.stats.tail.expect(2.U)
      dut.io.stats.lastValue.expect(0x22222222L.U)
      // Meta = {seq8, cu4, warp4, tag16}.
      dut.io.stats.lastMeta.expect("h01110022".U)

      dut.io.sel.poke(0.U)
      dut.io.stats.selValue.expect(0x11111111L.U)
      dut.io.stats.selMeta.expect("h00010012".U)
      dut.io.sel.poke(1.U)
      dut.io.stats.selValue.expect(0x22222222L.U)

      // Pop advances the head and occupancy.
      dut.io.pop.poke(true.B)
      dut.clock.step()
      dut.io.pop.poke(false.B)
      dut.io.stats.popped.expect(1.U)
      dut.io.stats.occupancy.expect(1.U)
      dut.io.stats.head.expect(1.U)

      // Back-pressure: one request stalls when the ring is full.
      dut.io.req(0).valid.poke(true.B)
      dut.io.req(0).bits.value.poke(0x33333333L.U)
      dut.io.req(0).bits.tag.poke(0x33.U)
      dut.io.req(0).bits.warp.poke(0.U)
      // Current occupancy is 1; fill to 16 (15 cycles), then observe stall.
      for (_ <- 0 until 15) {
        dut.io.req(0).ready.expect(true.B)
        dut.clock.step()
      }
      dut.io.stats.occupancy.expect(16.U)
      dut.io.stats.full.expect(true.B)
      dut.io.req(0).ready.expect(false.B)
      dut.clock.step()
      dut.io.stats.stalls.expect(2.U)
      dut.io.req(0).valid.poke(false.B)

      // Clear resets the ring, counters, faults and selected slot storage.
      dut.io.clear.poke(true.B)
      dut.clock.step()
      dut.io.clear.poke(false.B)
      dut.io.stats.occupancy.expect(0.U)
      dut.io.stats.accepted.expect(0.U)
      dut.io.stats.popped.expect(0.U)
      dut.io.stats.stalls.expect(0.U)
      dut.io.stats.rejects.expect(0.U)
      dut.io.stats.selValue.expect(0.U)
    }
  }
}
