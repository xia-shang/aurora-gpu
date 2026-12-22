package aurora

import chisel3._
import chisel3.simulator.EphemeralSimulator._
import munit.FunSuite

/** Directed config/negative-matrix and 6-bit bank policy checks for the
  * A3.4b bounded 64-GPR/lane physical RF and wave64 execution profile. */
class RfWaveSpec extends FunSuite {
  override def munitTimeout: scala.concurrent.duration.Duration =
    scala.concurrent.duration.Duration(300, "s")

  test("A3.4b profile config accepts 64-GPR wave32 and wave64 valid combinations") {
    val base = AuroraConfig.default.copy(numCU = 1, clusterCUs = 1,
      warpsPerCU = 2, useMMA = false)
    assert(!base.rfExtended)
    val g64 = base.copy(gprs = 64, rfBanks = 2)
    assert(g64.rfExtended && g64.gprs == 64 && g64.lanes == 32 && !g64.rfWave64)
    val g64c = base.copy(gprs = 64, rfBanks = 4,
      operandCollectorEntries = 2)
    assert(g64c.rfExtended && g64c.operandCollectorEntries == 2)
    val w64 = base.copy(gprs = 64, lanes = 64, rfWave64 = true,
      rfBanks = 2, operandCollectorEntries = 2)
    assert(w64.rfExtended && w64.rfWave64 && w64.lanes == 64)
    // Allowed interaction with the A3.4a multi-scheduler shell.
    val w64s = w64.copy(schedulers = 2, warpsPerCU = 2)
    assert(w64s.rfWave64 && w64s.schedulers == 2)
  }

  test("A3.4b unsupported profile combinations reject loudly") {
    val base = AuroraConfig.default.copy(numCU = 1, clusterCUs = 1,
      warpsPerCU = 2, useMMA = false)
    val bads: Seq[() => AuroraConfig] = Seq(
      () => base.copy(gprs = 48, rfBanks = 2),           // bad GPR count
      () => base.copy(lanes = 48, rfBanks = 2),          // bad lane count
      () => base.copy(lanes = 64, rfBanks = 2),          // lanes64 w/o wave64
      () => base.copy(rfWave64 = true, lanes = 32, gprs = 64,
        rfBanks = 2),                                    // wave64 w/o lanes64
      () => base.copy(rfWave64 = true, lanes = 64, gprs = 32,
        rfBanks = 2),                                    // wave64 w/o gprs64
      () => base.copy(gprs = 64, rfBanks = 1),           // unbanked 64-GPR
      () => base.copy(gprs = 64, rfBanks = 2, useMmu = true), // MMU path
      () => base.copy(rfWave64 = true, lanes = 64, gprs = 64,
        rfBanks = 2, useMMA = true),                     // 32-lane MMA unit
      () => base.copy(rfWave64 = true, lanes = 64, gprs = 64,
        rfBanks = 2, scalarExport = true),               // scalar profile split
      () => base.copy(rfWave64 = true, lanes = 64, gprs = 64,
        rfBanks = 2, schedulers = 2, warpsPerCU = 1)     // too few/odd warps
    )
    for (bad <- bads) {
      intercept[IllegalArgumentException] { bad() }
    }
  }

  test("6-bit bank scheduler maps high register addresses modulo banks") {
    simulate(new RfBankReadScheduler(6, 2, addrBits = 6)) { dut =>
      def drive(addrs: Seq[Int], pending: Int = 0x3f): Unit = {
        for (r <- 0 until 6) {
          dut.io.pending(r).poke(((pending >> r) & 1) != 0)
          dut.io.addr(r).poke(addrs(r).U)
          dut.io.banked(r).poke(true.B)
        }
      }
      // R32/R33 hit the two banks with no conflict; R34/R35 wait.
      drive(Seq(32, 33, 34, 35, 36, 37))
      dut.io.grant(0).expect(true.B)
      dut.io.grant(1).expect(true.B)
      for (r <- 2 until 6) dut.io.grant(r).expect(false.B)
      dut.io.conflict.expect(true.B)
      dut.io.done.expect(false.B)
      // Only roles 4/5 (R36/R37) pending: bank0/bank1, both grant.
      drive(Seq(0, 0, 0, 0, 36, 37), pending = 0x30)
      dut.io.grant(4).expect(true.B)
      dut.io.grant(5).expect(true.B)
      dut.io.conflict.expect(false.B)
      dut.io.done.expect(true.B)
      // R0 and uniform roles bypass banks and complete together.
      for (r <- 0 until 6) {
        dut.io.pending(r).poke(true.B)
        dut.io.addr(r).poke(if (r < 3) 0.U else 32.U)
        dut.io.banked(r).poke(r >= 3)
      }
      dut.io.grant(0).expect(true.B)
      dut.io.grant(1).expect(true.B)
      dut.io.grant(2).expect(true.B)
      dut.io.grant(3).expect(true.B)
      dut.io.grant(4).expect(false.B)
      dut.io.grant(5).expect(false.B)
      dut.io.conflict.expect(true.B)
    }
  }
}
