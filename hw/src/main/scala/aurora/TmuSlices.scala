package aurora

import chisel3._
import chisel3.util._

/** G6.6s bounded multi-slice texture request scheduler (opt-in profile).
  *
  * Every requester slot `s` (bounded to 1/2/4 per CU, assigned round-robin
  * to texture instructions) owns one request buffer and one response port.
  * The scheduler accepts a slot request when its buffer is free,
  * round-robins buffered slots into the single shared [[TextureUnit]]
  * sampler/cache, tags the in-flight request with its owner slot, and returns
  * the response only to that owner with backpressure propagated to the
  * sampler.  Requests are never dropped or reordered within a slot; the
  * slots are serviced in deterministic round-robin order.
  *
  * Evidence counters are free-running (cleared by `perfClear`): per-slice
  * accepted requests, delivered responses, attributed texel fetches and fault
  * responses, plus request-stall, issue-wait and response-stall cycles.
  */
class TmuSliceScheduler(c: AuroraConfig) extends Module {
  require(c.tmuSlices >= 1 && c.tmuSlices <= 4, "tmuSlices must be 1..4")
  require((c.tmuSlices & (c.tmuSlices - 1)) == 0, "tmuSlices must be a power of two")
  val slices = c.tmuSlices
  val sliceBits = math.max(1, log2Ceil(slices))

  val io = IO(new Bundle {
    val req = Vec(slices, Flipped(Decoupled(new TexReq(c))))
    val resp = Vec(slices, Decoupled(new TexResp(c)))
    val tmuReq = Decoupled(new TexReq(c))
    val tmuResp = Flipped(Decoupled(new TexResp(c)))
    /** Current shared sampler texel-fetch count for per-slice attribution. */
    val texelsNow = Input(UInt(32.W))
    val perfClear = Input(Bool())
    val stats = Output(new TmuSliceSchedStats(c))
  })

  // One buffered request per slice: core slices stay busy until the response
  // returns, so a slice can never present a second request while its buffer is
  // occupied.  The sampler is single-outstanding by its own contract.
  val sliceReq = Reg(Vec(slices, new TexReq(c)))
  val bufValid = RegInit(VecInit(Seq.fill(slices)(false.B)))
  val inflight = RegInit(false.B)
  val ownerSlice = RegInit(0.U(sliceBits.W))
  val rr = RegInit(0.U(sliceBits.W))
  val texBase = RegInit(0.U(32.W))

  for (s <- 0 until slices) {
    io.req(s).ready := !bufValid(s)
    when(io.req(s).fire) {
      sliceReq(s) := io.req(s).bits
      bufValid(s) := true.B
    }
  }

  // Round-robin pick of a buffered slice.  The owner tag is held for the
  // duration of the sampler request and routes the response back unchanged.
  val elig = VecInit((0 until slices).map { off =>
    val idx = if (slices == 1) 0.U else (rr + off.U)(sliceBits - 1, 0)
    bufValid(idx)
  })
  val anyBuf = bufValid.asUInt.orR
  val pickOff = PriorityEncoder(elig.asUInt).pad(sliceBits)
  val pickIdx = if (slices == 1) 0.U else (rr + pickOff)(sliceBits - 1, 0)

  io.tmuReq.valid := anyBuf && !inflight
  io.tmuReq.bits := sliceReq(pickIdx)
  when(io.tmuReq.fire) {
    for (s <- 0 until slices) {
      when(pickIdx === s.U) { bufValid(s) := false.B }
    }
    inflight := true.B
    ownerSlice := pickIdx
    rr := (pickIdx + 1.U)(sliceBits - 1, 0)
    texBase := io.texelsNow
  }

  // Response owner tag: only the originating slice sees valid; other ready
  // signals are ignored.  The sampler response is backpressured if that slice
  // is not ready.
  val outValid = inflight && io.tmuResp.valid
  for (s <- 0 until slices) {
    io.resp(s).valid := outValid && ownerSlice === s.U
    io.resp(s).bits := io.tmuResp.bits
  }
  io.tmuResp.ready := inflight && io.resp(ownerSlice).ready
  val respFire = io.tmuResp.fire
  when(respFire) {
    inflight := false.B
    ownerSlice := 0.U
  }

  // -------------------------------------------------------------- evidence
  val stReqs = RegInit(VecInit(Seq.fill(slices)(0.U(32.W))))
  val stResps = RegInit(VecInit(Seq.fill(slices)(0.U(32.W))))
  val stTexels = RegInit(VecInit(Seq.fill(slices)(0.U(32.W))))
  val stFaults = RegInit(VecInit(Seq.fill(slices)(0.U(32.W))))
  val stReqStall = RegInit(0.U(32.W))
  val stRespStall = RegInit(0.U(32.W))
  val stIssueWait = RegInit(0.U(32.W))

  val anyReqStall = (0 until slices).map(s =>
    io.req(s).valid && !io.req(s).ready).reduce(_ || _)
  val issueWaitNow = anyBuf && (inflight || !io.tmuReq.ready)
  val respStallNow = outValid && !io.tmuResp.ready

  when(io.perfClear) {
    for (s <- 0 until slices) {
      stReqs(s) := 0.U; stResps(s) := 0.U
      stTexels(s) := 0.U; stFaults(s) := 0.U
    }
    stReqStall := 0.U; stRespStall := 0.U; stIssueWait := 0.U
  }.otherwise {
    for (s <- 0 until slices) {
      when(io.req(s).fire) { stReqs(s) := stReqs(s) + 1.U }
    }
    when(respFire) {
      for (s <- 0 until slices) {
        when(ownerSlice === s.U) {
          stResps(s) := stResps(s) + 1.U
          stTexels(s) := stTexels(s) + (io.texelsNow - texBase)
          when(io.tmuResp.bits.fault) { stFaults(s) := stFaults(s) + 1.U }
        }
      }
    }
    when(anyReqStall) { stReqStall := stReqStall + 1.U }
    when(respStallNow) { stRespStall := stRespStall + 1.U }
    when(issueWaitNow) { stIssueWait := stIssueWait + 1.U }
  }

  io.stats.reqs := stReqs
  io.stats.resps := stResps
  io.stats.texels := stTexels
  io.stats.faults := stFaults
  io.stats.reqStallCycles := stReqStall
  io.stats.respStallCycles := stRespStall
  io.stats.issueWaitCycles := stIssueWait
}

/** G6.6s bounded multi-slice texture unit (one shared sampler/cache).
  *
  * Wraps the existing [[TextureUnit]] behind [[TmuSliceScheduler]]: the four
  * requester contexts share one sampler datapath and its cache (the private
  * per-CU 4 KiB cache or the opt-in shared L1T service) while preserving the
  * exact texel/LOD/format/fault behavior of the single-TMU path.  The
  * optional shared-L1T ports pass through unchanged from the sampler.
  */
class TmuSliceUnit(c: AuroraConfig) extends Module {
  require(c.tmuSlices > 1, "TmuSliceUnit requires tmuSlices > 1")
  val slices = c.tmuSlices

  val io = IO(new Bundle {
    val req = Vec(slices, Flipped(Decoupled(new TexReq(c))))
    val resp = Vec(slices, Decoupled(new TexResp(c)))
    val mem = new AuroraMemPort(c)
    val invalidate = Input(Bool())
    val perfClear = Input(Bool())
    val stats = Output(new TexStats)
    val sliceStats = Output(new TmuSliceSchedStats(c))
    val sharedReq =
      if (c.sharedL1t) Some(Decoupled(new SharedTexReq(c))) else None
    val sharedResp =
      if (c.sharedL1t) Some(Flipped(Decoupled(new SharedTexResp(c)))) else None
    val sharedStats =
      if (c.sharedL1t) Some(Input(new SharedTexPortStats)) else None
    val mmuReq = if (c.textureMmu) Some(Decoupled(new TexMmuReq)) else None
    val mmuResp =
      if (c.textureMmu) Some(Flipped(Decoupled(new MmuResp))) else None
    val mmuCtl = if (c.textureMmu) Some(Input(new TexMmuCtl)) else None
    val mmuFlush = if (c.textureMmu) Some(Input(Bool())) else None
    val mmuStats = if (c.textureMmu) Some(Output(new TexMmuStats)) else None
  })

  val sched = Module(new TmuSliceScheduler(c))
  val tmu = Module(new TextureUnit(c))

  for (s <- 0 until slices) {
    sched.io.req(s).valid := io.req(s).valid
    sched.io.req(s).bits := io.req(s).bits
    io.req(s).ready := sched.io.req(s).ready
    io.resp(s).valid := sched.io.resp(s).valid
    io.resp(s).bits := sched.io.resp(s).bits
    sched.io.resp(s).ready := io.resp(s).ready
  }
  sched.io.tmuReq <> tmu.io.req
  sched.io.tmuResp <> tmu.io.resp
  sched.io.texelsNow := tmu.io.stats.texels
  sched.io.perfClear := io.perfClear

  io.mem.req.valid := tmu.io.mem.req.valid
  io.mem.req.bits := tmu.io.mem.req.bits
  tmu.io.mem.req.ready := io.mem.req.ready
  tmu.io.mem.resp.valid := io.mem.resp.valid
  tmu.io.mem.resp.bits := io.mem.resp.bits
  io.mem.resp.ready := tmu.io.mem.resp.ready

  tmu.io.invalidate := io.invalidate
  tmu.io.perfClear := io.perfClear
  if (c.sharedL1t) {
    val ur = io.sharedReq.get
    val tr = tmu.io.sharedReq.get
    ur.valid := tr.valid
    ur.bits := tr.bits
    tr.ready := ur.ready
    val uresp = io.sharedResp.get
    val tresp = tmu.io.sharedResp.get
    tresp.valid := uresp.valid
    tresp.bits := uresp.bits
    uresp.ready := tresp.ready
    tmu.io.sharedStats.get := io.sharedStats.get
  }

  if (c.textureMmu) {
    val uReq = io.mmuReq.get
    val tReq = tmu.io.mmuReq.get
    uReq.valid := tReq.valid
    uReq.bits := tReq.bits
    tReq.ready := uReq.ready
    val uResp = io.mmuResp.get
    val tResp = tmu.io.mmuResp.get
    tResp.valid := uResp.valid
    tResp.bits := uResp.bits
    uResp.ready := tResp.ready
    tmu.io.mmuCtl.get := io.mmuCtl.get
    tmu.io.mmuFlush.get := io.mmuFlush.get
    io.mmuStats.get := tmu.io.mmuStats.get
  }
  io.stats := tmu.io.stats
  io.sliceStats := sched.io.stats
}
