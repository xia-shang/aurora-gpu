package aurora

import chisel3._
import chisel3.simulator.EphemeralSimulator._
import munit.FunSuite

/** Directed checks for the G3.2/G3.1b banked RF/operand-collector policy. */
class RfSpec extends FunSuite {
  override def munitTimeout: scala.concurrent.duration.Duration =
    scala.concurrent.duration.Duration(300, "s")

  test("invalid RF/collector configurations reject at elaboration") {
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(rfBanks = 3)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(operandCollectorEntries = 3)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(rfBanks = 1, operandCollectorEntries = 2)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(rfBanks = 2, operandCollectorEntries = 2,
        useMmu = true)
    }
    // Valid opt-in combinations elaborate their configuration fields.
    val ok = AuroraConfig.default.copy(rfBanks = 4,
      operandCollectorEntries = 2)
    assert(ok.rfBanks == 4 && ok.operandCollectorEntries == 2)
    val bankOnly = AuroraConfig.default.copy(rfBanks = 2,
      operandCollectorEntries = 0)
    assert(bankOnly.rfBanks == 2 && bankOnly.operandCollectorEntries == 0)
  }

  test("bank scheduler grants one vector role per bank and reports conflicts") {
    simulate(new RfBankReadScheduler(6, 2)) { dut =>
      def drive(pending: Int, addrs: Seq[Int], banked: Seq[Boolean]): Unit = {
        for (r <- 0 until 6) {
          dut.io.pending(r).poke(((pending >> r) & 1) != 0)
          dut.io.addr(r).poke(addrs(r).U)
          dut.io.banked(r).poke(banked(r))
        }
      }
      val allBanked = Seq.fill(6)(true)
      // Conflict-free: one banked role per bank.
      drive(0x3, Seq(1, 2, 3, 4, 5, 6), allBanked)
      dut.io.grant(0).expect(true.B)
      dut.io.grant(1).expect(true.B)
      dut.io.grant(2).expect(false.B)
      dut.io.grant(3).expect(false.B)
      dut.io.grant(4).expect(false.B)
      dut.io.grant(5).expect(false.B)
      dut.io.conflict.expect(false.B)
      dut.io.done.expect(true.B)

      // All roles non-banked (uniform/R0 side path) complete in one cycle.
      drive(0x3f, Seq(1, 2, 3, 4, 5, 6), Seq.fill(6)(false))
      for (r <- 0 until 6) { dut.io.grant(r).expect(true.B) }
      dut.io.conflict.expect(false.B)
      dut.io.done.expect(true.B)

      // Three odd-bank roles: role 0 wins, roles 2 and 4 wait this cycle.
      drive(0x15, Seq(1, 2, 3, 4, 5, 6), allBanked)
      dut.io.grant(0).expect(true.B)
      dut.io.grant(1).expect(false.B)
      dut.io.grant(2).expect(false.B)
      dut.io.grant(3).expect(false.B)
      dut.io.grant(4).expect(false.B)
      dut.io.conflict.expect(true.B)
      dut.io.done.expect(false.B)

      // Non-banked roles (uniform/R0) complete immediately even with one bank.
      drive(0x3, Seq(1, 1, 0, 0, 0, 0),
        Seq(false, false, false, false, false, false))
      dut.io.grant(0).expect(true.B)
      dut.io.grant(1).expect(true.B)
      dut.io.conflict.expect(false.B)
      dut.io.done.expect(true.B)
    }
  }
}
