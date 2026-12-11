package aurora

import chisel3._
import chisel3.util._

/** Single-outstanding round-robin arbiter between the LSU and instruction
  * fetch translation channels.
  *
  * The CU owns one [[MMU]]; both the per-lane LSU translator and the I-fetch
  * translator share it through this arbiter. Arbitration is strict
  * single-outstanding: once a request is accepted no other request is accepted
  * until the matching `MmuResp` has been delivered to the owner. The rotating
  * `rr` bit gives the two ports alternating priority, so a load/store burst
  * cannot starve fetch and vice versa.
  *
  * The response is buffered in `respReg` so the owner may be busy for a cycle
  * after the MMU returns. Because the MMU takes at least one cycle per request,
  * a request and a response can never be accepted in the same cycle.
  */
class MmuPortArbiter extends Module {
  val io = IO(new Bundle {
    val dataReq = Flipped(Decoupled(new MmuReq))
    val dataResp = Decoupled(new MmuResp)
    val ifReq = Flipped(Decoupled(new MmuReq))
    val ifResp = Decoupled(new MmuResp)
    val mmuReq = Decoupled(new MmuReq)
    val mmuResp = Flipped(Decoupled(new MmuResp))
    /** Debug: a translation is outstanding or its response is buffered. */
    val dbgBusy = Output(Bool())
    val dbgOwner = Output(UInt(1.W))
  })

  val Data = 0
  val Ifetch = 1

  val busy = RegInit(false.B)
  val respValid = RegInit(false.B)
  val owner = RegInit(Data.U(1.W))
  val rr = RegInit(Data.U(1.W))
  val respReg = Reg(new MmuResp)

  val reqs = VecInit(io.dataReq.valid, io.ifReq.valid)
  // Prefer the port that has not been served most recently; fall back to the
  // other one so a single active port is always selected.
  val sel = Mux(reqs(rr), rr, ~rr)
  val canAccept = !busy && !respValid

  io.mmuReq.valid := canAccept && reqs(sel)
  io.mmuReq.bits := Mux(sel === Ifetch.U, io.ifReq.bits, io.dataReq.bits)
  io.dataReq.ready := canAccept && reqs(sel) && (sel === Data.U) && io.mmuReq.ready
  io.ifReq.ready := canAccept && reqs(sel) && (sel === Ifetch.U) && io.mmuReq.ready

  // Only the owner sees the response. The response is captured first so the
  // target's ready may stay low without losing it.
  io.mmuResp.ready := busy
  io.dataResp.valid := respValid && owner === Data.U
  io.dataResp.bits := respReg
  io.ifResp.valid := respValid && owner === Ifetch.U
  io.ifResp.bits := respReg

  val targetReady = Mux(owner === Ifetch.U, io.ifResp.ready, io.dataResp.ready)

  when(io.mmuReq.fire) {
    // A request may only start when no translation is in flight and no
    // previous response is still waiting for its owner.
    assert(canAccept, "MmuPortArbiter accepted a request while busy")
    busy := true.B
    owner := sel
    rr := ~sel
  }
  when(io.mmuResp.fire) {
    busy := false.B
    respValid := true.B
    respReg := io.mmuResp.bits
  }
  when(respValid && targetReady) {
    respValid := false.B
  }

  io.dbgBusy := busy || respValid
  io.dbgOwner := owner
}
