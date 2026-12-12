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

  /** Both ports request continuously while the MMU accepts one request at a
    * time and answers every request. Because `rr` flips on every acceptance,
    * the owner must alternate Data/If/Data/... and neither port may be skipped,
    * so over an even number of rounds the two service counts are equal (and
    * never differ by more than one for an odd count).
    */
  test("sustained both-valid requests alternate owners without starvation") {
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

      // Both requesters keep valid asserted for the whole run.
      dut.io.dataReq.valid.poke(true.B)
      dut.io.ifReq.valid.poke(true.B)

      val rounds = 128
      var dataServed = 0
      var ifServed = 0
      var lastOwner = -1
      var r = 0

      while (r < rounds) {
        // Wait until a request is on the MMU port. Both inputs stay valid, so
        // a stall longer than the documented response round-trip is a bug.
        var guard = 0
        while (!dut.io.mmuReq.valid.peek().litToBoolean) {
          dut.clock.step()
          guard += 1
          assert(guard <= 8, s"round $r: no request accepted with both ports valid")
        }

        val ownerIsIf = dut.io.mmuReq.bits.exec.peek().litToBoolean
        val dataReady = dut.io.dataReq.ready.peek().litToBoolean
        val ifReady = dut.io.ifReq.ready.peek().litToBoolean
        assert(dataReady ^ ifReady,
               s"round $r: expected one selected port, data=$dataReady if=$ifReady")
        assert(ifReady == ownerIsIf,
               s"round $r: exec=$ownerIsIf but ifReady=$ifReady")
        val owner = if (ownerIsIf) 1 else 0
        assert(owner != lastOwner, s"round $r: owner $owner repeated (starvation)")
        lastOwner = owner
        if (ownerIsIf) ifServed += 1 else dataServed += 1

        val paddr = 0x8000 + r * 16
        dut.io.mmuReq.bits.exec.expect(if (ownerIsIf) true.B else false.B)
        dut.clock.step() // accept the request

        // The MMU answers; the arbiter buffers the response in `respReg` and
        // only the selected owner may observe it.
        dut.io.mmuResp.bits.paddr.poke(paddr.U)
        dut.io.mmuResp.bits.fault.poke(false.B)
        dut.io.mmuResp.bits.faultCode.poke(0.U)
        dut.io.mmuResp.valid.poke(true.B)
        dut.io.mmuResp.ready.expect(true.B)
        dut.clock.step()
        dut.io.mmuResp.valid.poke(false.B)

        val dataResp = dut.io.dataResp.valid.peek().litToBoolean
        val ifResp = dut.io.ifResp.valid.peek().litToBoolean
        assert(dataResp ^ ifResp,
               s"round $r: response visible on data=$dataResp if=$ifResp")
        assert(ifResp == ownerIsIf,
               s"round $r: response routed to the wrong owner")
        if (ownerIsIf) {
          dut.io.ifResp.bits.paddr.expect(paddr.U)
        } else {
          dut.io.dataResp.bits.paddr.expect(paddr.U)
        }
        dut.io.dataResp.ready.poke(true.B)
        dut.io.ifResp.ready.poke(true.B)
        dut.clock.step() // owner consumes the buffered response
        r += 1
      }

      // 128 alternating rounds: exactly 64 each. The bound also holds for an
      // odd count, which is the no-starvation invariant the arbiter promises.
      assert(dataServed == rounds / 2, s"data served $dataServed of $rounds")
      assert(ifServed == rounds / 2, s"if served $ifServed of $rounds")
      assert(math.abs(dataServed - ifServed) <= 1)
      // Both ports are still valid and still being considered.
      dut.io.dataReq.valid.expect(true.B)
      dut.io.ifReq.valid.expect(true.B)
    }
  }
}
