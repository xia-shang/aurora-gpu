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

/** Opt-in third translation port request used by the texture-address path.
  * It carries the descriptor-provided Sv39 satp (root PPN + ASID), enable and
  * VMID tags alongside the guest virtual line address. */
class TexMmuReq extends Bundle {
  val vaddr = UInt(64.W)
  val satp = UInt(64.W)
  val enable = Bool()
  val vmid = UInt(8.W)
}

/** Per-request translation context presented to an MMU/SharedMmu port. */
class MmuPortCtx extends Bundle {
  val satp = UInt(64.W)
  val enable = Bool()
  val vmid = UInt(8.W)
  val sum = Bool()
  val mxr = Bool()
}

/** Single-outstanding round-robin arbiter for the data, instruction-fetch and
  * opt-in texture translation ports of one CU. Texture requests carry their own
  * descriptor-provided satp/enable/VMID context; data/fetch use the broadcast
  * CU context. The arbiter also attributes TLB hit/walk counter deltas to the
  * accepted texture request so the texture-MMU host window can report them
  * without splitting the shared per-CU MMU counters. */
class MmuPortArbiterExt extends Module {
  val io = IO(new Bundle {
    val dataReq = Flipped(Decoupled(new MmuReq))
    val dataResp = Decoupled(new MmuResp)
    val ifReq = Flipped(Decoupled(new MmuReq))
    val ifResp = Decoupled(new MmuResp)
    val texReq = Flipped(Decoupled(new TexMmuReq))
    val texResp = Decoupled(new MmuResp)
    val cfgCtx = Input(new MmuPortCtx)
    val mmuReq = Decoupled(new MmuReq)
    val mmuCtx = Output(new MmuPortCtx)
    val mmuResp = Flipped(Decoupled(new MmuResp))
    val statTlbHits = Input(UInt(32.W))
    val statWalks = Input(UInt(32.W))
    val texTlbHits = Output(UInt(32.W))
    val texWalks = Output(UInt(32.W))
  })

  val Data = 0.U(2.W)
  val Ifetch = 1.U(2.W)
  val Tex = 2.U(2.W)

  val busy = RegInit(false.B)
  val respValid = RegInit(false.B)
  val owner = RegInit(Data)
  val rr = RegInit(Data)
  val respReg = Reg(new MmuResp)
  val snapHits = RegInit(0.U(32.W))
  val snapWalks = RegInit(0.U(32.W))
  val texHitCnt = RegInit(0.U(32.W))
  val texWalkCnt = RegInit(0.U(32.W))

  def inc3(x: UInt): UInt =
    Mux(x === 2.U, 0.U(2.W), Mux(x === 1.U, 2.U(2.W), 1.U(2.W)))

  val cand0 = rr
  val cand1 = inc3(rr)
  val cand2 = inc3(cand1)
  val reqs = VecInit(io.dataReq.valid, io.ifReq.valid, io.texReq.valid)
  val v0 = reqs(cand0)
  val v1 = reqs(cand1)
  val v2 = reqs(cand2)
  val anyReq = v0 || v1 || v2
  val sel = Mux(v0, cand0, Mux(v1, cand1, cand2))
  val canAccept = !busy && !respValid

  val texReqAsMmu = Wire(new MmuReq)
  texReqAsMmu.vaddr := io.texReq.bits.vaddr
  texReqAsMmu.write := false.B
  texReqAsMmu.exec := false.B
  texReqAsMmu.user := false.B

  io.mmuReq.valid := canAccept && anyReq
  io.mmuReq.bits := Mux(sel === Tex, texReqAsMmu,
    Mux(sel === Ifetch, io.ifReq.bits, io.dataReq.bits))
  io.dataReq.ready := canAccept && anyReq && (sel === Data) && io.mmuReq.ready
  io.ifReq.ready := canAccept && anyReq && (sel === Ifetch) && io.mmuReq.ready
  io.texReq.ready := canAccept && anyReq && (sel === Tex) && io.mmuReq.ready

  io.mmuCtx.satp := Mux(sel === Tex, io.texReq.bits.satp, io.cfgCtx.satp)
  io.mmuCtx.enable := Mux(sel === Tex, io.texReq.bits.enable, io.cfgCtx.enable)
  io.mmuCtx.vmid := Mux(sel === Tex, io.texReq.bits.vmid, io.cfgCtx.vmid)
  io.mmuCtx.sum := Mux(sel === Tex, true.B, io.cfgCtx.sum)
  io.mmuCtx.mxr := Mux(sel === Tex, false.B, io.cfgCtx.mxr)

  io.mmuResp.ready := busy
  io.dataResp.valid := respValid && owner === Data
  io.dataResp.bits := respReg
  io.ifResp.valid := respValid && owner === Ifetch
  io.ifResp.bits := respReg
  io.texResp.valid := respValid && owner === Tex
  io.texResp.bits := respReg

  val targetReady = Mux(owner === Tex, io.texResp.ready,
    Mux(owner === Ifetch, io.ifResp.ready, io.dataResp.ready))

  when(io.mmuReq.fire) {
    assert(canAccept, "MmuPortArbiterExt accepted a request while busy")
    busy := true.B
    owner := sel
    rr := inc3(sel)
    when(sel === Tex) {
      snapHits := io.statTlbHits
      snapWalks := io.statWalks
    }
  }
  when(io.mmuResp.fire) {
    busy := false.B
    respValid := true.B
    respReg := io.mmuResp.bits
    when(owner === Tex) {
      texHitCnt := texHitCnt + (io.statTlbHits - snapHits)
      texWalkCnt := texWalkCnt + (io.statWalks - snapWalks)
    }
  }
  when(respValid && targetReady) {
    respValid := false.B
  }

  io.texTlbHits := texHitCnt
  io.texWalks := texWalkCnt
}
