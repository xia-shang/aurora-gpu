package aurora

import chisel3._
import chisel3.util._

/** Per-TMU memory/shared-port arbitration evidence for physical 4-TMU
  * replication.  In the private-cache profile `grants`/`waitCycles` count
  * round-robin grants and wait cycles on the single downstream memory port;
  * in the combined shared-L0/L1T profile they count accepted and stalled
  * tagged shared-cache line lookups per physical TMU port. */
class TmuPhysicalArbStats extends Bundle {
  val grants = Vec(4, UInt(32.W))
  val waitCycles = Vec(4, UInt(32.W))
  val contentionCycles = UInt(32.W)
  val grantCycles = UInt(32.W)
  val starvationCycles = UInt(32.W)
  val maxWaitAge = UInt(32.W)
}

/** G6.9g/rptmux physical 4-TMU/SM sampler replication (opt-in profile).
  *
  * Four independent [[TextureUnit]] instances each own their own sampler
  * datapath.  With the default private-cache profile they also own private
  * 4 KiB read-only texture caches, MSHRs and request/response context, and
  * the four caches contend for one downstream memory port through a
  * deterministic round-robin arbiter with a single in-flight response owner
  * tag.  With `c.sharedL1t` (optionally layered over `c.sharedL0t`) each
  * physical TMU bypasses its private cache and exposes a tagged requester
  * port into the top-level shared L0/L1T hierarchy; all four ports still
  * measure arbitration/contention/wait evidence at the shared-port boundary.
  * No requests are dropped: non-granted TMUs stay backpressured and count
  * wait/contention cycles.
  *
  * Per-TMU request/response/texel/fault counters are exposed through the
  * existing [[TmuSliceSchedStats]] shape (slot i == physical TMU i), so the
  * existing TMU_SLICE_* host window and differential tests keep their exact
  * per-slot contract while the physical profile supplies four independent
  * samplers/caches instead of one shared sampler.
  */
class TmuPhysicalUnit(c: AuroraConfig) extends Module {
  require(c.physicalTmus == 4,
    "TmuPhysicalUnit requires c.physicalTmus == 4")
  require(c.tmuSlices == 4,
    "physical 4-TMU replication requires tmuSlices == 4 requester slots")
  require(!c.sharedL0t || c.sharedL1t,
    "physical 4-TMU shared L0T profile requires sharedL1t")
  require(!c.textureMmu,
    "physical 4-TMU replication does not support the texture-Mmu profile")
  val n = 4

  val io = IO(new Bundle {
    val req = Vec(n, Flipped(Decoupled(new TexReq(c))))
    val resp = Vec(n, Decoupled(new TexResp(c)))
    val mem = new AuroraMemPort(c)
    /** Four tagged shared-cache requester ports (only with sharedL1t). */
    val sharedReq =
      if (c.sharedL1t) Some(Vec(n, Decoupled(new SharedTexReq(c)))) else None
    val sharedResp =
      if (c.sharedL1t) Some(Vec(n, Flipped(Decoupled(new SharedTexResp(c)))))
      else None
    val sharedStats =
      if (c.sharedL1t) Some(Vec(n, Input(new SharedTexPortStats))) else None
    val invalidate = Input(Bool())
    val perfClear = Input(Bool())
    val stats = Output(new TexStats)
    val sliceStats = Output(new TmuSliceSchedStats(c))
    val arbStats = Output(new TmuPhysicalArbStats)
  })

  val tmus = (0 until n).map(_ => Module(new TextureUnit(c)))

  // ------------------------------------------------------------ requests
  for (i <- 0 until n) {
    tmus(i).io.req.valid := io.req(i).valid
    tmus(i).io.req.bits := io.req(i).bits
    io.req(i).ready := tmus(i).io.req.ready
    io.resp(i).valid := tmus(i).io.resp.valid
    io.resp(i).bits := tmus(i).io.resp.bits
    tmus(i).io.resp.ready := io.resp(i).ready
    tmus(i).io.invalidate := io.invalidate
    tmus(i).io.perfClear := io.perfClear
  }

  // Per-TMU memory-port / shared-port request handshakes.  The evidence
  // counters below observe whichever downstream fabric the profile selects.
  val reqValidVec = Wire(Vec(n, Bool()))
  val reqGrantedVec = Wire(Vec(n, Bool()))
  if (c.sharedL1t) {
    // ---------------------------------------------- shared tagged ports
    for (i <- 0 until n) {
      val tr = tmus(i).io.sharedReq.get
      val ur = io.sharedReq.get(i)
      ur.valid := tr.valid
      ur.bits := tr.bits
      tr.ready := ur.ready
      val uresp = io.sharedResp.get(i)
      val tresp = tmus(i).io.sharedResp.get
      tresp.valid := uresp.valid
      tresp.bits := uresp.bits
      uresp.ready := tresp.ready
      tmus(i).io.sharedStats.get := io.sharedStats.get(i)
      // The shared-cache profile bypasses each TMU's private cache; tie off
      // the unused private memory port inputs.
      tmus(i).io.mem.req.ready := false.B
      tmus(i).io.mem.resp.valid := false.B
      tmus(i).io.mem.resp.bits := 0.U.asTypeOf(new AuroraMemResp(c))
      reqValidVec(i) := tr.valid
      reqGrantedVec(i) := tr.valid && ur.ready
    }
    // The private-cache memory arbiter is unused in this profile.
    io.mem.req.valid := false.B
    io.mem.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
    io.mem.resp.ready := false.B
  } else {
    // -------------------------------------- private-cache memory arbiter
    for (i <- 0 until n) {
      reqValidVec(i) := tmus(i).io.mem.req.valid
      reqGrantedVec(i) := false.B
    }
    val rr = RegInit(0.U(2.W))
    val inflight = RegInit(false.B)
    val owner = RegInit(0.U(2.W))
    val anyReq = reqValidVec.asUInt.orR
    val elig = VecInit((0 until n).map { off =>
      val idx = (rr + off.U)(1, 0)
      reqValidVec(idx)
    })
    val pickOff = PriorityEncoder(elig.asUInt).pad(2)
    val pickIdx = (rr + pickOff)(1, 0)
    val grantFire = !inflight && anyReq && io.mem.req.ready
    io.mem.req.valid := !inflight && anyReq
    val selReqBits = WireDefault(tmus(0).io.mem.req.bits)
    for (i <- 0 until n) {
      when(pickIdx === i.U) { selReqBits := tmus(i).io.mem.req.bits }
    }
    io.mem.req.bits := selReqBits
    for (i <- 0 until n) {
      tmus(i).io.mem.req.ready :=
        !inflight && anyReq && pickIdx === i.U && io.mem.req.ready
      reqGrantedVec(i) := grantFire && pickIdx === i.U
    }
    when(grantFire) {
      inflight := true.B
      owner := pickIdx
      rr := (pickIdx + 1.U)(1, 0)
    }
    // Single-response owner tag: every TMU has at most one outstanding cache
    // line read, so the outstanding response is routed only to its owner.
    for (i <- 0 until n) {
      tmus(i).io.mem.resp.valid :=
        inflight && io.mem.resp.valid && owner === i.U
      tmus(i).io.mem.resp.bits := io.mem.resp.bits
    }
    val ownerReady = WireDefault(tmus(0).io.mem.resp.ready)
    for (i <- 0 until n) {
      when(owner === i.U) { ownerReady := tmus(i).io.mem.resp.ready }
    }
    io.mem.resp.ready := inflight && ownerReady
    when(inflight && io.mem.resp.valid && io.mem.resp.ready) {
      inflight := false.B
    }
  }

  // ------------------------------------------------------------ evidence
  val stReqs = RegInit(VecInit(Seq.fill(n)(0.U(32.W))))
  val stResps = RegInit(VecInit(Seq.fill(n)(0.U(32.W))))
  val stReqStall = RegInit(0.U(32.W))
  val stRespStall = RegInit(0.U(32.W))
  val stIssueWait = RegInit(0.U(32.W))

  val stGrants = RegInit(VecInit(Seq.fill(n)(0.U(32.W))))
  val stWait = RegInit(VecInit(Seq.fill(n)(0.U(32.W))))
  val stWaitAge = RegInit(VecInit(Seq.fill(n)(0.U(8.W))))
  val stContention = RegInit(0.U(32.W))
  val stGrantCycles = RegInit(0.U(32.W))
  val stStarvation = RegInit(0.U(32.W))
  val stMaxAge = RegInit(0.U(32.W))

  val anyReqNow = reqValidVec.asUInt.orR
  val anyGrantNow = reqGrantedVec.asUInt.orR
  val reqStallNow = (0 until n).map(i =>
    io.req(i).valid && !io.req(i).ready).reduce(_ || _)
  val respStallNow = (0 until n).map(i =>
    io.resp(i).valid && !io.resp(i).ready).reduce(_ || _)
  val issueWaitNow = anyReqNow && !anyGrantNow
  val pendingCount = PopCount(reqValidVec)
  val contentionNow = pendingCount >= 2.U
  val starveNow = pendingCount >= 2.U &&
    (0 until n).map(i => stWaitAge(i) >= 31.U).reduce(_ || _)
  val maxAgeNow = (0 until n).map(i => stWaitAge(i).pad(32)).reduce(_ max _)

  when(io.perfClear) {
    for (i <- 0 until n) {
      stReqs(i) := 0.U
      stResps(i) := 0.U
      stGrants(i) := 0.U
      stWait(i) := 0.U
      stWaitAge(i) := 0.U
    }
    stReqStall := 0.U
    stRespStall := 0.U
    stIssueWait := 0.U
    stContention := 0.U
    stGrantCycles := 0.U
    stStarvation := 0.U
    stMaxAge := 0.U
  }.otherwise {
    for (i <- 0 until n) {
      when(io.req(i).fire) { stReqs(i) := stReqs(i) + 1.U }
      when(io.resp(i).fire) { stResps(i) := stResps(i) + 1.U }
      val granted = reqGrantedVec(i)
      val waiting = reqValidVec(i) && !granted
      when(granted) {
        stGrants(i) := stGrants(i) + 1.U
        stWaitAge(i) := 0.U
      }.elsewhen(waiting) {
        stWait(i) := stWait(i) + 1.U
        when(stWaitAge(i) =/= 0xFF.U) {
          stWaitAge(i) := stWaitAge(i) + 1.U
        }
      }.otherwise {
        stWaitAge(i) := 0.U
      }
    }
    when(reqStallNow) { stReqStall := stReqStall + 1.U }
    when(respStallNow) { stRespStall := stRespStall + 1.U }
    when(issueWaitNow) { stIssueWait := stIssueWait + 1.U }
    when(contentionNow) { stContention := stContention + 1.U }
    when(anyGrantNow) { stGrantCycles := stGrantCycles + 1.U }
    when(starveNow) { stStarvation := stStarvation + 1.U }
    stMaxAge := stMaxAge max maxAgeNow
  }

  // Gather the four TextureUnit evidence bundles.
  val stTexels = VecInit((0 until n).map(i => tmus(i).io.stats.texels))
  val stFaults = VecInit((0 until n).map(i => tmus(i).io.stats.faults))
  io.sliceStats.reqs := stReqs
  io.sliceStats.resps := stResps
  io.sliceStats.texels := stTexels
  io.sliceStats.faults := stFaults
  io.sliceStats.reqStallCycles := stReqStall
  io.sliceStats.respStallCycles := stRespStall
  io.sliceStats.issueWaitCycles := stIssueWait

  io.arbStats.grants := stGrants
  io.arbStats.waitCycles := stWait
  io.arbStats.contentionCycles := stContention
  io.arbStats.grantCycles := stGrantCycles
  io.arbStats.starvationCycles := stStarvation
  io.arbStats.maxWaitAge := stMaxAge

  val agg = WireDefault(0.U.asTypeOf(new TexStats))
  agg.insts := (0 until n).map(i => tmus(i).io.stats.insts).reduce(_ + _)
  agg.tlds := (0 until n).map(i => tmus(i).io.stats.tlds).reduce(_ + _)
  agg.txl := (0 until n).map(i => tmus(i).io.stats.txl).reduce(_ + _)
  agg.texels := (0 until n).map(i => tmus(i).io.stats.texels).reduce(_ + _)
  agg.bilinear := (0 until n).map(i => tmus(i).io.stats.bilinear).reduce(_ + _)
  agg.trilinear := (0 until n).map(i => tmus(i).io.stats.trilinear).reduce(_ + _)
  agg.faults := (0 until n).map(i => tmus(i).io.stats.faults).reduce(_ + _)
  agg.busyCycles := (0 until n).map(i => tmus(i).io.stats.busyCycles).reduce(_ + _)
  agg.cache.reqs := (0 until n).map(i => tmus(i).io.stats.cache.reqs).reduce(_ + _)
  agg.cache.hits := (0 until n).map(i => tmus(i).io.stats.cache.hits).reduce(_ + _)
  agg.cache.misses := (0 until n).map(i => tmus(i).io.stats.cache.misses).reduce(_ + _)
  agg.cache.merges := (0 until n).map(i => tmus(i).io.stats.cache.merges).reduce(_ + _)
  agg.cache.mshrFull := (0 until n).map(i => tmus(i).io.stats.cache.mshrFull).reduce(_ + _)
  agg.cache.fills := (0 until n).map(i => tmus(i).io.stats.cache.fills).reduce(_ + _)
  agg.cache.evictions := (0 until n).map(i => tmus(i).io.stats.cache.evictions).reduce(_ + _)
  agg.cache.memReqs := (0 until n).map(i => tmus(i).io.stats.cache.memReqs).reduce(_ + _)
  agg.cache.memBytes := (0 until n).map(i => tmus(i).io.stats.cache.memBytes).reduce(_ + _)
  agg.cache.invalidations :=
    (0 until n).map(i => tmus(i).io.stats.cache.invalidations).reduce(_ + _)
  io.stats := agg
}
