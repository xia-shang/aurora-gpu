package aurora

import chisel3._
import chisel3.simulator.EphemeralSimulator._
import munit.FunSuite

/** Directed checks for the LSU/fetch MMU-port arbiter (G4.4b). */
class MmuArbiterSpec extends FunSuite {

  override def munitTimeout: scala.concurrent.duration.Duration =
    scala.concurrent.duration.Duration(300, "s")

  private def idle(dut: MmuPortArbiter): Unit = {
    dut.io.dataReq.valid.poke(false.B)
    dut.io.ifReq.valid.poke(false.B)
    dut.io.mmuReq.ready.poke(true.B)
    dut.io.mmuResp.valid.poke(false.B)
    dut.io.dataResp.ready.poke(true.B)
    dut.io.ifResp.ready.poke(true.B)
  }

  test("single outstanding, owner routing and round-robin") {
    simulate(new MmuPortArbiter) { dut =>
      idle(dut)
      dut.io.dataReq.bits.vaddr.poke("h1000".U)
      dut.io.dataReq.bits.write.poke(false.B)
      dut.io.dataReq.bits.exec.poke(false.B)
      dut.io.dataReq.bits.user.poke(false.B)
      dut.io.ifReq.bits.vaddr.poke("h2000".U)
      dut.io.ifReq.bits.write.poke(false.B)
      dut.io.ifReq.bits.exec.poke(true.B)
      dut.io.ifReq.bits.user.poke(false.B)

      // Both ports request; rr starts at Data.
      dut.io.dataReq.valid.poke(true.B)
      dut.io.ifReq.valid.poke(true.B)
      dut.io.mmuReq.valid.expect(true.B)
      dut.io.mmuReq.bits.exec.expect(false.B)
      dut.io.dataReq.ready.expect(true.B)
      dut.io.ifReq.ready.expect(false.B)
      dut.clock.step()

      // Busy: neither port may be accepted, and no response is visible yet.
      dut.io.mmuReq.valid.expect(false.B)
      dut.io.dataReq.ready.expect(false.B)
      dut.io.ifReq.ready.expect(false.B)
      dut.io.dataResp.valid.expect(false.B)
      dut.io.ifResp.valid.expect(false.B)

      // Response is buffered and routed only to the data owner; a ready fetch
      // port must not steal it.
      dut.io.mmuResp.bits.paddr.poke("h1234".U)
      dut.io.mmuResp.bits.fault.poke(false.B)
      dut.io.mmuResp.bits.faultCode.poke(0.U)
      dut.io.mmuResp.valid.poke(true.B)
      dut.io.dataResp.ready.poke(false.B)
      dut.io.ifResp.ready.poke(true.B)
      dut.clock.step()
      dut.io.mmuResp.valid.poke(false.B)
      dut.io.dataResp.valid.expect(true.B)
      dut.io.dataResp.bits.paddr.expect("h1234".U)
      dut.io.ifResp.valid.expect(false.B)

      // The buffered response waits for the owner, then frees the arbiter.
      dut.io.dataResp.ready.poke(true.B)
      dut.clock.step()
      dut.io.dataResp.valid.expect(false.B)

      // Round-robin now prefers fetch.
      dut.io.mmuReq.valid.expect(true.B)
      dut.io.mmuReq.bits.exec.expect(true.B)
      dut.io.ifReq.ready.expect(true.B)
      dut.io.dataReq.ready.expect(false.B)
      dut.clock.step()
      dut.io.mmuReq.valid.expect(false.B)
      dut.io.mmuResp.bits.paddr.poke("h5678".U)
      dut.io.mmuResp.valid.poke(true.B)
      dut.io.ifResp.ready.poke(true.B)
      dut.clock.step()
      dut.io.mmuResp.valid.poke(false.B)
      dut.io.ifResp.valid.expect(true.B)
      dut.io.ifResp.bits.paddr.expect("h5678".U)
      dut.io.dataResp.valid.expect(false.B)
      dut.clock.step()
      dut.io.ifResp.valid.expect(false.B)
    }
  }
}
