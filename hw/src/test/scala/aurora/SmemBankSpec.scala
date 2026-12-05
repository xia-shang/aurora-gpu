package aurora

import chisel3._
import chisel3.simulator.EphemeralSimulator._
import munit.FunSuite

/** Directed benches for the G3.6 banked shared memory and bank probe. */
class SmemBankSpec extends FunSuite {

  // Verilator compiles one model per `simulate` call; the shared-memory and
  // probe models take longer than munit's default 30 s compile window.
  override def munitTimeout: scala.concurrent.duration.Duration =
    scala.concurrent.duration.Duration(300, "s")

  private def setLanes(dut: SmemBankProbe, addrs: Seq[Int]): Unit = {
    for (l <- 0 until 32) { dut.io.laneAddr(l).poke(addrs(l).U) }
  }

  test("bank probe: conflict-free, 2-way, 32-way, broadcast and wide patterns") {
    simulate(new SmemBankProbe(32, 32, 15)) { dut =>
      dut.io.valid.poke(true.B)
      dut.io.write.poke(true.B)
      dut.io.sizeBytes.poke(4.U)
      dut.io.laneMask.poke(((BigInt(1) << 32) - 1).U)

      // Conflict-free stride: every lane hits a distinct bank.
      setLanes(dut, (0 until 32).map(_ * 4))
      dut.io.words.expect(32.U)
      dut.io.bankCycles.expect(1.U)
      dut.io.conflicts.expect(0.U)

      // Two lanes per bank.
      setLanes(dut, (0 until 32).map(l => (l / 2) * 4))
      dut.io.words.expect(32.U)
      dut.io.bankCycles.expect(2.U)
      dut.io.conflicts.expect(1.U)

      // All 32 lanes to one bank.
      setLanes(dut, Seq.fill(32)(0))
      dut.io.words.expect(32.U)
      dut.io.bankCycles.expect(32.U)
      dut.io.conflicts.expect(31.U)

      // A same-word load is one broadcast, not 32 serialised accesses.
      dut.io.write.poke(false.B)
      dut.io.words.expect(1.U)
      dut.io.bankCycles.expect(1.U)
      dut.io.conflicts.expect(0.U)

      // 64-bit stores touch two banks per lane.
      dut.io.write.poke(true.B)
      dut.io.sizeBytes.poke(8.U)
      setLanes(dut, (0 until 32).map(_ * 8))
      dut.io.words.expect(64.U)
      // Lanes 0..15 fill banks 0..31 twice over: demand 2 per bank.
      dut.io.bankCycles.expect(2.U)
      dut.io.conflicts.expect(1.U)
    }
  }

  test("banked shared memory round-trips words in different banks") {
    simulate(new SharedMem(AuroraConfig.default)) { dut =>
      dut.io.req.valid.poke(false.B)
      dut.io.resp.ready.poke(false.B)

      def write(addr: Int, data: BigInt): Unit = {
        dut.io.req.bits.write.poke(true.B)
        dut.io.req.bits.addr.poke(addr.U)
        dut.io.req.bits.data.poke(data.U(32.W))
        dut.io.req.bits.strb.poke("hf".U)
        dut.io.req.bits.atomic.poke(false.B)
        dut.io.req.valid.poke(true.B)
        dut.clock.step()
        dut.io.req.valid.poke(false.B)
        dut.io.resp.valid.expect(true.B)
        dut.io.resp.ready.poke(true.B)
        dut.clock.step()
        dut.io.resp.ready.poke(false.B)
      }

      def read(addr: Int): BigInt = {
        dut.io.req.bits.write.poke(false.B)
        dut.io.req.bits.addr.poke(addr.U)
        dut.io.req.bits.data.poke(0.U)
        dut.io.req.bits.strb.poke(0.U)
        dut.io.req.bits.atomic.poke(false.B)
        dut.io.req.valid.poke(true.B)
        dut.clock.step()
        dut.io.req.valid.poke(false.B)
        dut.io.resp.valid.expect(true.B)
        val v = dut.io.resp.bits.data.peek().litValue
        dut.io.resp.ready.poke(true.B)
        dut.clock.step()
        dut.io.resp.ready.poke(false.B)
        v
      }

      // Bank 0 / 1 / 31 (address bits [6:2] select the bank).
      write(0x000, 0x11111111L)
      write(0x004, 0x22222222L)
      write(0x07c, 0x33333333L)
      write(0x400, 0x44444444L)
      assert(read(0x000) == 0x11111111L)
      assert(read(0x004) == 0x22222222L)
      assert(read(0x07c) == 0x33333333L)
      assert(read(0x400) == 0x44444444L)
    }
  }
}
