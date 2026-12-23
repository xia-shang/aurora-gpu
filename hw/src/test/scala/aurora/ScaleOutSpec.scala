package aurora

import chisel3._
import chisel3.simulator.EphemeralSimulator._
import munit.FunSuite

/** A3.4c scale-out configuration and dedicated scalar/uniform scheduler
  * checks: 64/128-GPR RF profile matrix, physical 4-scheduler configuration
  * rejects, uniform-register 64+ validation, RR/GTO request arbitration,
  * export-bus handshake and malformed/conflict rejection. */
class ScaleOutSpec extends FunSuite {
  override def munitTimeout: scala.concurrent.duration.Duration =
    scala.concurrent.duration.Duration(300, "s")

  test("A3.4c config matrix accepts 128-GPR and scale-out profiles; rejects bad combos") {
    val base = AuroraConfig.default.copy(numCU = 1, clusterCUs = 1,
      warpsPerCU = 4, useMMA = false)
    val g128 = base.copy(gprs = 128, rfBanks = 2)
    assert(g128.rfExtended && g128.gprs == 128)
    val w128 = base.copy(gprs = 128, lanes = 64, rfWave64 = true,
      rfBanks = 4, operandCollectorEntries = 2)
    assert(w128.rfExtended && w128.rfWave64)
    val us = base.copy(uniformScheduler = true, uregs = 64,
      warpsPerCU = 2)
    assert(us.scalarOn && us.scaleOutWrapper)
    val us128 = base.copy(uniformScheduler = true, uregs = 128,
      warpsPerCU = 2)
    assert(us128.scalarOn && us128.uregs == 128)
    val simd = base.copy(schedulerSimd = true, schedulers = 4,
      warpsPerCU = 4)
    assert(simd.scaleOutWrapper && !simd.scalarOn)
    // Physical slices may host multiple resident warps (multiple of N).
    val simd2 = base.copy(schedulerSimd = true, schedulers = 2,
      warpsPerCU = 4)
    assert(simd2.scaleOutWrapper && simd2.warpsPerCU == 4)
    val simd4x2 = base.copy(schedulerSimd = true, schedulers = 4,
      warpsPerCU = 8)
    assert(simd4x2.scaleOutWrapper && simd4x2.warpsPerCU == 8)
    val combo = base.copy(schedulerSimd = true, schedulers = 4,
      warpsPerCU = 4, uniformScheduler = true, uregs = 64,
      gprs = 64, rfBanks = 2, operandCollectorEntries = 2)
    assert(combo.scaleOutWrapper && combo.scalarOn && combo.rfExtended)
    // Unsupported combinations reject loudly.
    val bads: Seq[() => AuroraConfig] = Seq(
      () => base.copy(gprs = 96, rfBanks = 2),
      () => base.copy(gprs = 128, rfBanks = 1),
      () => base.copy(gprs = 128, rfBanks = 2, useMMA = true),
      () => base.copy(uniformScheduler = true, uregs = 16, warpsPerCU = 2),
      () => base.copy(uniformScheduler = true, uregs = 64, warpsPerCU = 2,
        schedulers = 2),
      () => base.copy(uniformScheduler = true, uregs = 64, warpsPerCU = 2,
        scalarExport = true),
      () => base.copy(uniformScheduler = true, uregs = 64, warpsPerCU = 2,
        tmuSlices = 2),
      () => base.copy(schedulerSimd = true, schedulers = 2, warpsPerCU = 1),
      () => base.copy(schedulerSimd = true, schedulers = 4, warpsPerCU = 2),
      () => base.copy(schedulerSimd = true, schedulers = 3, warpsPerCU = 3),
      () => base.copy(schedulerSimd = true, schedulers = 4, warpsPerCU = 4,
        useMmu = true),
      () => base.copy(schedulerSimd = true, schedulers = 4, warpsPerCU = 4,
        tmuSlices = 2),
      () => base.copy(schedulerSimd = true, schedulers = 4, warpsPerCU = 4,
        uniformScheduler = true, uregs = 64,
        scalarExport = true)
    )
    for (bad <- bads) intercept[IllegalArgumentException] { bad() }
  }

  test("128-GPR physical RF collector maps high 7-bit roles and bank conflicts") {
    simulate(new RfWaveCollectorUnit(2, 2, roles = 9, gprs = 128,
      lanes = 64)) { dut =>
      // Reset/launch defaults.
      dut.io.wrValid.poke(false.B)
      for (i <- 0 until 9) {
        dut.io.in.bits.addr(i).poke(0.U)
        dut.io.in.bits.uni(i).poke(false.B)
      }
      dut.io.in.bits.warp.poke(0.U)
      dut.io.in.bits.lane.poke(0.U)
      dut.io.in.bits.needed.poke(0.U)
      dut.io.in.valid.poke(false.B)
      dut.io.out.ready.poke(false.B)
      dut.clock.step(2)

      def write(lane: Int, addr: Int, value: Int): Unit = {
        dut.io.wrValid.poke(true.B)
        dut.io.wrUni.poke(false.B)
        dut.io.wrLane.poke(lane.U)
        dut.io.wrAddr.poke(addr.U)
        dut.io.wrData.poke(value.U)
        dut.clock.step()
        dut.io.wrValid.poke(false.B)
      }
      // High registers R64..R127 on lane 63.
      write(63, 64, 0x6400)
      write(63, 65, 0x6500)
      write(63, 126, 0x7e00)
      write(63, 127, 0x7f00)
      // R0 hardwired zero; a direct write must be discarded.
      write(63, 0, 0xdead)
      val addrs = Seq(64, 65, 126, 127, 0, 0, 0, 0, 0)
      for (i <- 0 until 9) {
        dut.io.in.bits.addr(i).poke(addrs(i).U)
        dut.io.in.bits.uni(i).poke(false.B)
      }
      dut.io.in.bits.needed.poke(0x0f.U)
      dut.io.in.bits.lane.poke(63.U)
      dut.io.in.bits.warp.poke(2.U)
      dut.io.in.valid.poke(true.B)
      dut.io.in.ready.expect(true.B)
      dut.clock.step()
      dut.io.in.valid.poke(false.B)
      var guard = 0
      while (!dut.io.out.valid.peek().litToBoolean && guard < 20) {
        dut.clock.step(); guard += 1
      }
      assert(dut.io.out.valid.peek().litToBoolean)
      // Bank 0: 64,126; bank 1: 65,127 => two collection cycles.
      dut.io.out.bits.values(0).expect(0x6400.U)
      dut.io.out.bits.values(1).expect(0x6500.U)
      dut.io.out.bits.values(2).expect(0x7e00.U)
      dut.io.out.bits.values(3).expect(0x7f00.U)
      dut.io.out.bits.values(4).expect(0.U)
      dut.io.out.ready.poke(true.B)
      dut.clock.step()
      dut.io.out.ready.poke(false.B)
      dut.io.stats.reads.expect(4.U)
      dut.io.stats.conflicts.expect(2.U)
      dut.io.stats.highReads.expect(4.U)
      dut.io.stats.highWrites.expect(4.U)
    }
  }

  test("dedicated UniformScheduler arbitrates RR/GTO, commits results and rejects malformed") {
    val cfg = AuroraConfig.default.copy(numCU = 1, clusterCUs = 1,
      warpsPerCU = 2, schedulers = 2, schedulerSimd = true,
      uniformScheduler = true, uregs = 64, useMMA = false)
    for (gto <- Seq(false, true)) {
      simulate(new UniformScheduler(cfg.copy(gto = gto))) { dut =>
        dut.io.clear.poke(true.B)
        dut.io.exportEnable.poke(true.B)
        dut.io.exportReq.ready.poke(false.B)
        for (i <- 0 until 2) {
          dut.io.req(i).valid.poke(false.B)
          dut.io.req(i).bits.op.poke(0.U)
          dut.io.req(i).bits.a.poke(0.U)
          dut.io.req(i).bits.b.poke(0.U)
          dut.io.req(i).bits.rd.poke(0.U)
          dut.io.req(i).bits.warp.poke(i.U)
          dut.io.req(i).bits.reads.poke(0.U)
          dut.io.req(i).bits.isExport.poke(false.B)
          dut.io.req(i).bits.tag.poke(0.U)
          dut.io.resp(i).ready.poke(true.B)
        }
        dut.clock.step()
        dut.io.clear.poke(false.B)
        // Two simultaneous uniform requests: op 23 (UADD) on requester 0,
        // op 24 (USUB) on requester 1.
        dut.io.req(0).valid.poke(true.B)
        dut.io.req(0).bits.op.poke(23.U)
        dut.io.req(0).bits.a.poke(10.U)
        dut.io.req(0).bits.b.poke(3.U)
        dut.io.req(0).bits.rd.poke(63.U)
        dut.io.req(0).bits.reads.poke(2.U)
        dut.io.req(1).valid.poke(true.B)
        dut.io.req(1).bits.op.poke(24.U)
        dut.io.req(1).bits.a.poke(9.U)
        dut.io.req(1).bits.b.poke(4.U)
        dut.io.req(1).bits.rd.poke(62.U)
        dut.io.req(1).bits.reads.poke(2.U)
        // Lowest-index (RR pointer 0) requester 0 is accepted first.
        dut.io.req(0).ready.expect(true.B)
        dut.io.req(1).ready.expect(false.B)
        dut.clock.step()
        dut.io.req(0).valid.poke(false.B)
        dut.io.resp(0).valid.expect(true.B)
        dut.io.resp(0).bits.result.expect(13.U)
        assert(!dut.io.resp(0).bits.fault.peek().litToBoolean)
        dut.clock.step()
        // Requester 1 now accepted.
        dut.io.req(1).ready.expect(true.B)
        dut.clock.step()
        dut.io.req(1).valid.poke(false.B)
        dut.io.resp(1).valid.expect(true.B)
        dut.io.resp(1).bits.result.expect(5.U)
        dut.clock.step()
        dut.io.stats.insts.expect(2.U)
        dut.io.stats.reads.expect(4.U)
        dut.io.stats.rejects.expect(0.U)

        // Malformed uniform register index (>=64) rejects with code 1.
        dut.io.req(0).valid.poke(true.B)
        dut.io.req(0).bits.rd.poke(64.U)
        dut.io.req(0).bits.op.poke(0.U)
        dut.io.req(0).bits.a.poke(0x1234.U)
        dut.clock.step()
        dut.io.req(0).valid.poke(false.B)
        dut.io.resp(0).valid.expect(true.B)
        assert(dut.io.resp(0).bits.fault.peek().litToBoolean)
        dut.io.resp(0).bits.faultCode.expect(1.U)
        dut.clock.step()
        dut.io.stats.rejects.expect(1.U)

        // Export request holds on the bus, then completes when accepted.
        dut.io.req(0).valid.poke(true.B)
        dut.io.req(0).bits.op.poke(31.U)
        dut.io.req(0).bits.a.poke(0xCAFE.U)
        dut.io.req(0).bits.rd.poke(0.U)
        dut.io.req(0).bits.isExport.poke(true.B)
        dut.io.req(0).bits.tag.poke(0x22.U)
        dut.clock.step()
        dut.io.req(0).valid.poke(false.B)
        dut.io.exportReq.valid.expect(true.B)
        dut.io.exportReq.bits.value.expect(0xCAFE.U)
        dut.io.exportReq.bits.tag.expect(0x22.U)
        dut.io.resp(0).valid.expect(false.B)
        dut.clock.step() // held one cycle with ready=false -> export stall
        dut.io.exportReq.valid.expect(true.B)
        dut.io.exportReq.ready.poke(true.B)
        dut.io.resp(0).valid.expect(true.B)
        assert(!dut.io.resp(0).bits.fault.peek().litToBoolean)
        dut.clock.step()
        dut.io.exportReq.ready.poke(false.B)
        dut.io.stats.exports.expect(1.U)
        dut.io.stats.exportStalls.expect(1.U)

        // Disabled export bus faults code 8.
        dut.io.exportEnable.poke(false.B)
        dut.io.req(0).bits.isExport.poke(true.B)
        dut.io.req(0).bits.op.poke(31.U)
        dut.io.req(0).bits.rd.poke(0.U)
        dut.io.req(0).bits.tag.poke(0x33.U)
        dut.io.req(0).valid.poke(true.B)
        dut.clock.step()
        dut.io.req(0).valid.poke(false.B)
        dut.io.resp(0).valid.expect(true.B)
        dut.io.resp(0).bits.faultCode.expect(8.U)
        dut.clock.step()
        dut.io.stats.rejects.expect(2.U)
      }
    }
  }
}
