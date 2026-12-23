package aurora

import chisel3._
import chisel3.util._

/** Round-robin request arbiter with in-order owner tagging and response
  * routing for one CU-level port shared by the physical scheduler slices.
  * The bounded owner queue depth covers all per-slice LSU/fetch outstanding
  * requests; back-pressure holds the selected request rather than dropping it.
  */
class CorePortRouter[T <: Data, R <: Data](reqGen: T, respGen: R, n: Int,
                                            depth: Int = 32) extends Module {
  require(n >= 1 && n <= 4, "CorePortRouter supports 1..4 requesters")
  val nBits = math.max(1, log2Ceil(n))
  val io = IO(new Bundle {
    val reqIn = Vec(n, Flipped(Decoupled(reqGen)))
    val reqOut = Decoupled(reqGen)
    val respIn = Flipped(Decoupled(respGen))
    val respOut = Vec(n, Decoupled(respGen))
  })
  val reqs = VecInit(io.reqIn.map(_.valid))
  val anyReq = reqs.asUInt.orR
  val rr = RegInit(0.U(nBits.W))
  val rrReqs = VecInit(Seq.tabulate(n) { i =>
    val idx = ((rr +& i.U) % n.U)(nBits - 1, 0)
    reqs(idx)
  })
  val sel = WireDefault(0.U(nBits.W))
  for (i <- 0 until n) {
    val idx = ((rr +& i.U) % n.U)(nBits - 1, 0)
    val earlier = if (i == 0) false.B
      else rrReqs.asUInt(i - 1, 0).orR
    when(rrReqs(i) && !earlier) { sel := idx }
  }
  val ownerQ = Module(new Queue(UInt(nBits.W), depth, flow = false,
    pipe = false))
  val canIssue = anyReq && ownerQ.io.enq.ready
  io.reqOut.valid := canIssue
  io.reqOut.bits := io.reqIn(sel).bits
  for (i <- 0 until n) {
    io.reqIn(i).ready := canIssue && sel === i.U && io.reqOut.ready
  }
  ownerQ.io.enq.valid := io.reqOut.fire
  ownerQ.io.enq.bits := sel
  when(io.reqOut.fire) {
    rr := (if (n == 1) 0.U else Mux(sel === (n - 1).U, 0.U, sel + 1.U))
  }
  val owner = ownerQ.io.deq.bits
  val readyVec = VecInit((0 until n).map(i => io.respOut(i).ready))
  for (i <- 0 until n) {
    io.respOut(i).valid := io.respIn.valid && ownerQ.io.deq.valid &&
      owner === i.U
    io.respOut(i).bits := io.respIn.bits
  }
  io.respIn.ready := ownerQ.io.deq.valid && readyVec(owner)
  ownerQ.io.deq.ready := io.respIn.valid && io.respIn.ready
}

/** A3.4c physical scale-out wrapper.
  *
  * For `schedulerSimd=true` it instantiates one physical [[SIMTCore]]
  * execution slice per scheduler (`schedulers` in {2,4}; one or more resident
  * warps per slice, interleaved as `slice = warp % schedulers`). Each slice
  * has its own fetch/decode/issue state, local warp scheduler, scoreboard,
  * banked register file/operand collector and SIMD execution datapath, so up
  * to four instructions may issue and execute in parallel.
  * The wrapper arbitrates the shared instruction/data/shared/texture ports
  * with deterministic per-port owner queues, broadcasts launches, coordinates
  * cross-slice barriers and propagates faults as a global abort.
  *
  * For `uniformScheduler=true` it also supplies one shared
  * [[UniformScheduler]] with dedicated scalar/uniform issue and export-bus
  * arbitration. When `uniformScheduler` is used alone (schedulers=1), the
  * wrapper is a one-slice container so the same protocol applies.
  */
class MultiSimtCore(c: AuroraConfig) extends Module with HasSimtCoreIO {
  require(c.scaleOutWrapper, "MultiSimtCore requires schedulerSimd or uniformScheduler")
  require(!c.useMmu, "MultiSimtCore profiles are physical-address only")
  require(c.tmuSlices == 1, "MultiSimtCore requires the single texture requester port")
  val N = if (c.schedulerSimd) c.schedulers else 1
  require(N == 1 || N == 2 || N == 4,
    "MultiSimtCore supports 1, 2 or 4 physical scheduler slices")
  val perSched = c.warpsPerCU / N
  require(perSched >= 1 && perSched * N == c.warpsPerCU,
    "warpsPerCU must divide evenly across physical scheduler slices")
  val extBar = N > 1
  val io = IO(new SimtCoreIO(c, false, false))

  val coreCfg = c.copy(warpsPerCU = perSched, schedulers = 1,
    schedulerSimd = false)
  val cores = Seq.tabulate(N) { i =>
    Module(new SIMTCore(coreCfg, warpBase = i, externalBarrier = extBar,
      warpStride = N))
  }

  // Launch broadcast: all physical slices start the same workgroup in lockstep.
  val allReady = cores.map(_.io.launch.ready).reduce(_ && _)
  io.launch.ready := allReady
  for (core <- cores) {
    core.io.launch.valid := io.launch.valid && allReady
    core.io.launch.bits := io.launch.bits
  }

  // Broadcast shared control/clock inputs.
  for (core <- cores) {
    core.io.clockCount := io.clockCount
    core.io.coalesceEn := io.coalesceEn
    core.io.rfCollectorEn := io.rfCollectorEn
    core.io.rfClear := io.rfClear
    core.io.perfClear := io.perfClear
    core.io.perfPcIndex := io.perfPcIndex
    core.io.gpuFenceAck := io.gpuFenceAck
    core.io.ckptReq := false.B
    core.io.ckptSpillBase := 0.U
    core.io.ckptSpillSize := 0.U
    core.io.ckptCtx := 0.U
    core.io.spill.req.ready := false.B
    core.io.spill.resp.valid := false.B
    core.io.spill.resp.bits := 0.U.asTypeOf(new AuroraMemResp(c))
  }
  // Checkpoint/spill interfaces are owned by slice 0; other slices tie off.
  // (The bounded scale-out profiles do not claim multi-slice checkpoint.)
  val core0 = cores(0)
  core0.io.ckptReq := io.ckptReq
  core0.io.ckptSpillBase := io.ckptSpillBase
  core0.io.ckptSpillSize := io.ckptSpillSize
  core0.io.ckptCtx := io.ckptCtx
  io.ckptBusy := core0.io.ckptBusy
  io.ckptDone := core0.io.ckptDone
  io.ckptAccept := core0.io.ckptAccept
  io.ckptFaultCode := core0.io.ckptFaultCode
  io.ckptMetaWg := core0.io.ckptMetaWg
  io.ckptMetaPc := core0.io.ckptMetaPc
  io.ckptMetaActive := core0.io.ckptMetaActive
  io.ckptMetaWarps := core0.io.ckptMetaWarps
  io.ckptMetaStateWords := core0.io.ckptMetaStateWords
  io.ckptMetaSmemWords := core0.io.ckptMetaSmemWords
  io.ckptMetaBytes := core0.io.ckptMetaBytes
  io.ckptMetaCycles := core0.io.ckptMetaCycles
  io.ckptRestoreDone := core0.io.ckptRestoreDone
  io.ckptRestoreFault := core0.io.ckptRestoreFault
  io.ckptRestoreFaultCode := core0.io.ckptRestoreFaultCode
  io.ckptRestoreBytes := core0.io.ckptRestoreBytes
  io.ckptRestoreWg := core0.io.ckptRestoreWg
  io.ckptRestorePc := core0.io.ckptRestorePc
  io.spill.req.valid := core0.io.spill.req.valid
  io.spill.req.bits := core0.io.spill.req.bits
  core0.io.spill.req.ready := io.spill.req.ready
  core0.io.spill.resp.valid := io.spill.resp.valid
  core0.io.spill.resp.bits := io.spill.resp.bits
  io.spill.resp.ready := core0.io.spill.resp.ready

  // Shared memory-port routers.
  val iRouter = Module(new CorePortRouter(new ICacheReq(c), new ICacheResp, N))
  val dRouter = Module(new CorePortRouter(new L1Req(c), new L1Resp(c), N))
  val sRouter = Module(new CorePortRouter(new SmemReq(c), new SmemResp, N))
  for (i <- 0 until N) {
    iRouter.io.reqIn(i).valid := cores(i).io.ireq.valid
    iRouter.io.reqIn(i).bits := cores(i).io.ireq.bits
    cores(i).io.ireq.ready := iRouter.io.reqIn(i).ready
    cores(i).io.iresp.valid := iRouter.io.respOut(i).valid
    cores(i).io.iresp.bits := iRouter.io.respOut(i).bits
    iRouter.io.respOut(i).ready := cores(i).io.iresp.ready

    dRouter.io.reqIn(i).valid := cores(i).io.dreq.valid
    dRouter.io.reqIn(i).bits := cores(i).io.dreq.bits
    cores(i).io.dreq.ready := dRouter.io.reqIn(i).ready
    cores(i).io.dresp.valid := dRouter.io.respOut(i).valid
    cores(i).io.dresp.bits := dRouter.io.respOut(i).bits
    dRouter.io.respOut(i).ready := cores(i).io.dresp.ready

    sRouter.io.reqIn(i).valid := cores(i).io.sreq.valid
    sRouter.io.reqIn(i).bits := cores(i).io.sreq.bits
    cores(i).io.sreq.ready := sRouter.io.reqIn(i).ready
    cores(i).io.sresp.valid := sRouter.io.respOut(i).valid
    cores(i).io.sresp.bits := sRouter.io.respOut(i).bits
    sRouter.io.respOut(i).ready := cores(i).io.sresp.ready
  }
  io.ireq.valid := iRouter.io.reqOut.valid
  io.ireq.bits := iRouter.io.reqOut.bits
  iRouter.io.reqOut.ready := io.ireq.ready
  iRouter.io.respIn.valid := io.iresp.valid
  iRouter.io.respIn.bits := io.iresp.bits
  io.iresp.ready := iRouter.io.respIn.ready
  io.dreq.valid := dRouter.io.reqOut.valid
  io.dreq.bits := dRouter.io.reqOut.bits
  dRouter.io.reqOut.ready := io.dreq.ready
  dRouter.io.respIn.valid := io.dresp.valid
  dRouter.io.respIn.bits := io.dresp.bits
  io.dresp.ready := dRouter.io.respIn.ready
  io.sreq.valid := sRouter.io.reqOut.valid
  io.sreq.bits := sRouter.io.reqOut.bits
  sRouter.io.reqOut.ready := io.sreq.ready
  sRouter.io.respIn.valid := io.sresp.valid
  sRouter.io.respIn.bits := io.sresp.bits
  io.sresp.ready := sRouter.io.respIn.ready

  // Texture request/response router (wave64 profile rejects TEX before issue).
  if (!c.rfWave64) {
    val tRouter = Module(new CorePortRouter(new TexReq(c), new TexResp(c), N))
    for (i <- 0 until N) {
      tRouter.io.reqIn(i).valid := cores(i).io.treq.valid
      tRouter.io.reqIn(i).bits := cores(i).io.treq.bits
      cores(i).io.treq.ready := tRouter.io.reqIn(i).ready
      cores(i).io.tresp.valid := tRouter.io.respOut(i).valid
      cores(i).io.tresp.bits := tRouter.io.respOut(i).bits
      tRouter.io.respOut(i).ready := cores(i).io.tresp.ready
    }
    io.treq.valid := tRouter.io.reqOut.valid
    io.treq.bits := tRouter.io.reqOut.bits
    tRouter.io.reqOut.ready := io.treq.ready
    tRouter.io.respIn.valid := io.tresp.valid
    tRouter.io.respIn.bits := io.tresp.bits
    io.tresp.ready := tRouter.io.respIn.ready
  } else {
    for (core <- cores) {
      core.io.treq.ready := false.B
      core.io.tresp.valid := false.B
      core.io.tresp.bits := 0.U.asTypeOf(new TexResp(c))
    }
    io.treq.valid := false.B
    io.treq.bits := 0.U.asTypeOf(new TexReq(c))
    io.tresp.ready := false.B
  }

  // Fences and weak-local flush broadcast/OR.
  io.gpuFenceReq := cores.map(_.io.gpuFenceReq).reduce(_ || _)
  io.weakLocalFlush := cores.map(_.io.weakLocalFlush).reduce(_ || _)

  // Cross-slice barrier coordination and global fault/abort propagation.
  val faultVec = VecInit(cores.map(_.io.fault))
  val anyFault = faultVec.asUInt.orR
  io.fault := anyFault
  val fIdx = PriorityEncoder(faultVec.asUInt).pad(math.max(1, log2Ceil(N)))
  val fCodes = VecInit(cores.map(_.io.faultCode))
  val fPcs = VecInit(cores.map(_.io.faultPc))
  val fLanes = VecInit(cores.map(_.io.faultLane))
  val fWarps = VecInit(cores.map(_.io.faultWarp))
  val fAddrs = VecInit(cores.map(_.io.faultAddr))
  val fAccess = VecInit(cores.map(_.io.faultAccess))
  io.faultCode := Mux(anyFault, fCodes(fIdx), 0.U)
  io.faultPc := Mux(anyFault, fPcs(fIdx), 0.U)
  io.faultLane := Mux(anyFault, fLanes(fIdx), 0.U)
  io.faultWarp := Mux(anyFault,
    (fWarps(fIdx) * N.U +& fIdx)(3, 0), 0.U)
  io.faultAddr := Mux(anyFault, fAddrs(fIdx), 0.U)
  io.faultAccess := Mux(anyFault, fAccess(fIdx), 0.U)
  if (extBar) {
    val waitVec = VecInit(cores.map(_.io.extBarWait.get))
    val allArrived = VecInit((0 until N).map { i =>
      cores(i).io.done || waitVec(i)
    }).asUInt.andR
    val anyWait = waitVec.asUInt.orR
    val barAck = allArrived && anyWait
    for (core <- cores) {
      core.io.extBarAck.get := barAck
      core.io.extAbort.get := anyFault
    }
  }
  io.done := cores.map(_.io.done).reduce(_ && _)

  // Dedicated scalar/uniform scheduler and export bus.
  if (c.uniformScheduler) {
    val us = Module(new UniformScheduler(c))
    for (i <- 0 until N) {
      us.io.req(i).valid := cores(i).io.uniformReq.get.valid
      us.io.req(i).bits := cores(i).io.uniformReq.get.bits
      cores(i).io.uniformReq.get.ready := us.io.req(i).ready
      cores(i).io.uniformResp.get.valid := us.io.resp(i).valid
      cores(i).io.uniformResp.get.bits := us.io.resp(i).bits
      us.io.resp(i).ready := cores(i).io.uniformResp.get.ready
    }
    us.io.exportEnable := io.scalarExportEnable.get
    us.io.clear := io.scalarClear.get
    io.scalarExportReq.get.valid := us.io.exportReq.valid
    io.scalarExportReq.get.bits := us.io.exportReq.bits
    us.io.exportReq.ready := io.scalarExportReq.get.ready
    for (core <- cores) {
      core.io.scalarExportEnable.get := io.scalarExportEnable.get
      core.io.scalarClear.get := io.scalarClear.get
      core.io.scalarExportReq.get.ready := false.B
    }
    val sp = io.scalarPerf.get
    sp.insts := us.io.stats.insts
    sp.reads := us.io.stats.reads
    sp.exports := us.io.stats.exports
    sp.exportStalls := us.io.stats.exportStalls
    sp.rejects := us.io.stats.rejects +
      cores.map(_.io.scalarPerf.get.rejects).reduce((a, b) => (a +& b)(31, 0))
    sp.lastInfo := us.io.stats.lastInfo
  }

  // Optional extended RF/wave64 evidence aggregated across slices.
  if (c.rfExtended) {
    val rw = io.rfWavePerf.get
    def sumRf(f: RfWaveCuCounters => UInt): UInt =
      cores.map(x => f(x.io.rfWavePerf.get).pad(32))
        .reduce((a, b) => (a +& b)(31, 0))
    rw.longInsts := sumRf(_.longInsts)
    rw.longAlu := sumRf(_.longAlu)
    rw.longVec := sumRf(_.longVec)
    rw.highReads := sumRf(_.highReads)
    rw.highWrites := sumRf(_.highWrites)
    rw.vecGroups := sumRf(_.vecGroups)
    rw.vecWbCycles := sumRf(_.vecWbCycles)
    rw.rejects := sumRf(_.rejects)
  }

  // Per-scheduler shell counters map one physical slice to one scheduler
  // slot (eligible = ready candidate, issues = fired slots, stalls = the
  // difference), matching the A3.4a shell evidence contract.
  if (c.schedulers > 1) {
    val sc = io.schedShellPerf.get
    for (s <- 0 until 4) {
      if (s < N) {
        val p = cores(s).io.perf
        val elig = p.schedEligible
        val iss = p.schedGrants
        sc.eligible(s) := elig
        sc.grants(s) := elig
        sc.issues(s) := iss
        sc.stalls(s) := Mux(elig > iss, (elig - iss)(31, 0), 0.U)
      } else {
        sc.eligible(s) := 0.U
        sc.grants(s) := 0.U
        sc.issues(s) := 0.U
        sc.stalls(s) := 0.U
      }
    }
  }

  // Aggregate per-CU performance evidence.
  val p0 = core0.io.perf
  def sumPerf(f: SimtCoreIO => UInt): UInt =
    cores.map(x => f(x.io).pad(32)).reduce((a, b) => (a +& b)(31, 0))
  io.perf.cyclesActive := p0.cyclesActive
  io.perf.warpsActiveCycles := sumPerf(_.perf.warpsActiveCycles)
  io.perf.issued := sumPerf(_.perf.issued)
  io.perf.issueSlots := sumPerf(_.perf.issueSlots)
  io.perf.schedBubble := sumPerf(_.perf.schedBubble)
  io.perf.memStall := sumPerf(_.perf.memStall)
  io.perf.barStall := sumPerf(_.perf.barStall)
  io.perf.fetchStall := sumPerf(_.perf.fetchStall)
  io.perf.execCycles := sumPerf(_.perf.execCycles)
  io.perf.aluInsts := sumPerf(_.perf.aluInsts)
  io.perf.fpInsts := sumPerf(_.perf.fpInsts)
  io.perf.memInsts := sumPerf(_.perf.memInsts)
  io.perf.ctrlInsts := sumPerf(_.perf.ctrlInsts)
  io.perf.miscInsts := sumPerf(_.perf.miscInsts)
  io.perf.mmaInsts := sumPerf(_.perf.mmaInsts)
  io.perf.texInsts := sumPerf(_.perf.texInsts)
  io.perf.sysInsts := sumPerf(_.perf.sysInsts)
  io.perf.sbDispatches := sumPerf(_.perf.sbDispatches)
  io.perf.sbCompletes := sumPerf(_.perf.sbCompletes)
  io.perf.sbPendingCycles := sumPerf(_.perf.sbPendingCycles)
  io.perf.sbMaxPending := cores.map(_.io.perf.sbMaxPending).reduce((a, b) =>
    Mux(a > b, a, b))
  io.perf.schedEligible := sumPerf(_.perf.schedEligible)
  io.perf.schedGrants := sumPerf(_.perf.schedGrants)
  io.perf.smemBankConflicts := sumPerf(_.perf.smemBankConflicts)
  io.perf.smemBankAccesses := sumPerf(_.perf.smemBankAccesses)
  io.perf.smemBankCycles := sumPerf(_.perf.smemBankCycles)
  io.perf.smemWarpAccesses := sumPerf(_.perf.smemWarpAccesses)
  io.perf.rfReads := sumPerf(_.perf.rfReads)
  io.perf.rfUniformReads := sumPerf(_.perf.rfUniformReads)
  io.perf.rfBankConflicts := sumPerf(_.perf.rfBankConflicts)
  io.perf.rfConflictCycles := sumPerf(_.perf.rfConflictCycles)
  io.perf.rfCollectCycles := sumPerf(_.perf.rfCollectCycles)
  io.perf.rfCollectorEntered := sumPerf(_.perf.rfCollectorEntered)
  io.perf.rfCollectorIssued := sumPerf(_.perf.rfCollectorIssued)
  io.perf.rfCollectorBypass := sumPerf(_.perf.rfCollectorBypass)
  io.perf.rfCollectorStalls := sumPerf(_.perf.rfCollectorStalls)
  io.perf.rfCollectorDiscards := sumPerf(_.perf.rfCollectorDiscards)
  io.perf.rfBankedWrites := sumPerf(_.perf.rfBankedWrites)
  io.perf.rfLastInfo := p0.rfLastInfo
  for (w <- 0 until c.warpsPerCU) {
    val cidx = w % N
    val off = w / N
    io.perf.warpIssued(w) := cores(cidx).io.perf.warpIssued(off)
  }
  io.perf.pcTag := p0.pcTag
  io.perf.pcCount := p0.pcCount
  io.perf.pcEntries := p0.pcEntries

  // Debug view mirrors slice 0 with retired instructions summed across slices.
  io.dbg := core0.io.dbg
  io.dbg.retired := cores.map(_.io.dbg.retired).reduce((a, b) =>
    (a +& b)(31, 0))
}
