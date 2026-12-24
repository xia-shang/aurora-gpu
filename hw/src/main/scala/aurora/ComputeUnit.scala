package aurora

import chisel3._
import chisel3.util._

/** One compute unit: SIMT core + private L1s + shared memory.
  *
  * With `c.useMmu` the CU also owns one [[MMU]]. The core sends every global
  * load/store virtual address through it before issuing the L1D request, and the
  * page walker gets its own single-outstanding memory master (`io.mmuMem`).
  * `satp`, `enable` and `flush` are broadcast from [[AuroraTop]]'s MMU CSR
  * window; the first page fault is exported on `io.mmuFault` and also reported
  * as ISA fault code 3 through `WgDone`.
  */
class ComputeUnit(c: AuroraConfig) extends Module with ComputeUnitPorts {
  // Named IO (BlockIO.scala): the same bundle is the ExtModule stub's port
  // list, so the separately elaborated `CU.sv` and the blackbox instance in
  // `AuroraTop` cannot drift (docs/20-block-elaboration.md).
  val io = IO(new ComputeUnitIO(c))

  val core: HasSimtCoreIO =
    if (c.scaleOutWrapper) Module(new MultiSimtCore(c))
    else Module(new SIMTCore(c))
  val l1d = Module(new L1D(c))
  val l1iOpt =
    if (!c.sharedL0i || c.sharedL0iHier) Some(Module(new L1I(c))) else None
  val smem = Module(new SharedMem(c))
  // G4.4.4a opt-in coherent-I/O invalidation: one pulse drops every local
  // read cache (L1D, L1I, private texture cache) and acks one cycle later.
  val cohInv = if (c.cohIo) io.cohInvalidate.get else false.B
  val l1iHierGlobalFlush =
    if (c.sharedL0iHier) io.sharedL0iL1InvalidateGlobal.get else false.B
  // S5.4 write-back L1D coordination: kernel-end/coherence/fence flushes must
  // complete before completion is reported or a GPU-scope fence reaches the
  // L2, and a new workgroup cannot launch while a dirty flush is running.
  val wbKernelFlushed = RegInit(false.B)
  val wbKernelFlushPend = RegInit(false.B)
  val wbCohPend = RegInit(false.B)
  val wbCohAckReg = RegInit(false.B)
  val wbFenceFlushPend = RegInit(false.B)
  val wbFenceForward = RegInit(false.B)
  val l1FlushBusyW = if (c.l1WriteBack) l1d.io.flushBusy.get else false.B
  val l1FlushDoneW = if (c.l1WriteBack) l1d.io.flushDone.get else false.B
  // `sent` is declared near the completion logic below; forward wire.
  val sentW = WireDefault(false.B)
  val wbFlushReqW = if (c.l1WriteBack) {
    !l1FlushBusyW && !l1FlushDoneW &&
      (wbCohPend || wbFenceFlushPend ||
        (core.io.done && !sentW && !wbKernelFlushed))
  } else false.B
  // Renamed module so `CU.sv` does not define a second `MemArbiter`
  // (the top has its own); see Memory.scala.
  val arb = Module(new CuMemArbiter(c))
  val tmuStats = WireDefault(0.U.asTypeOf(new TexStats))
  val cuMmuCfg = if (c.useMmu) Some(io.mmuCfg.get) else None
  val texMmuArb =
    if (c.useMmu && c.textureMmu)
      Some(Module(new MmuPortArbiterExt)) else None
  var tmuMmuReqOpt: Option[DecoupledIO[TexMmuReq]] = None
  var tmuMmuRespOpt: Option[DecoupledIO[MmuResp]] = None
  var tmuMmuStatsOpt: Option[TexMmuStats] = None

  if (c.l1WriteBack) {
    val l1BlockLaunch = wbKernelFlushPend || l1FlushBusyW
    core.io.launch.valid := io.launch.valid && !l1BlockLaunch
    core.io.launch.bits := io.launch.bits
    io.launch.ready := core.io.launch.ready && !l1BlockLaunch
  } else {
    core.io.launch <> io.launch
  }
  core.io.clockCount := io.clockCount
  core.io.coalesceEn := io.coalesceEn
  core.io.rfCollectorEn := io.rfCollectorEn
  core.io.rfClear := io.rfClear
  if (c.scalarOn) {
    io.scalarExportReq.get.valid :=
      core.io.scalarExportReq.get.valid
    io.scalarExportReq.get.bits := core.io.scalarExportReq.get.bits
    core.io.scalarExportReq.get.ready := io.scalarExportReq.get.ready
    core.io.scalarExportEnable.get := io.scalarExportEnable.get
    core.io.scalarClear.get := io.scalarClear.get
    io.scalarPerf.get := core.io.scalarPerf.get
  }
  if (c.schedulers > 1) {
    io.schedShellPerf.get := core.io.schedShellPerf.get
  }
  if (c.rfExtended) {
    io.rfWavePerf.get := core.io.rfWavePerf.get
  }
  core.io.perfClear := io.perfClear
  core.io.perfPcIndex := io.perfPcIndex
  core.io.gpuFenceAck := io.gpuFenceAck
  if (c.l1WriteBack) {
    // The core's fence request is a short pulse; hold a registered request to
    // the top until its L2 flush + invalidate acknowledgement returns.
    io.gpuFenceReq := wbFenceForward
  } else {
    io.gpuFenceReq := core.io.gpuFenceReq
  }
  io.dbg <> core.io.dbg
  core.io.spill <> io.spill
  core.io.ckptReq := io.ckptReq
  core.io.ckptSpillBase := io.ckptSpillBase
  core.io.ckptSpillSize := io.ckptSpillSize
  core.io.ckptCtx := io.ckptCtx
  io.ckptBusy := core.io.ckptBusy
  io.ckptDone := core.io.ckptDone
  io.ckptAccept := core.io.ckptAccept
  io.ckptFaultCode := core.io.ckptFaultCode
  io.ckptMetaWg := core.io.ckptMetaWg
  io.ckptMetaPc := core.io.ckptMetaPc
  io.ckptMetaActive := core.io.ckptMetaActive
  io.ckptMetaWarps := core.io.ckptMetaWarps
  io.ckptMetaStateWords := core.io.ckptMetaStateWords
  io.ckptMetaSmemWords := core.io.ckptMetaSmemWords
  io.ckptMetaBytes := core.io.ckptMetaBytes
  io.ckptMetaCycles := core.io.ckptMetaCycles
  io.ckptRestoreDone := core.io.ckptRestoreDone
  io.ckptRestoreFault := core.io.ckptRestoreFault
  io.ckptRestoreFaultCode := core.io.ckptRestoreFaultCode
  io.ckptRestoreBytes := core.io.ckptRestoreBytes
  io.ckptRestoreWg := core.io.ckptRestoreWg
  io.ckptRestorePc := core.io.ckptRestorePc
  core.io.dreq <> l1d.io.req
  core.io.dresp <> l1d.io.resp
  if (c.sharedL0i && !c.sharedL0iHier) {
    // G6.6q.4a: route this CU's instruction fetch through the top-level shared
    // L0 instruction-line cache.  The core fetches one instruction pair per
    // accepted ICacheReq and waits for its reply, so a single outstanding
    // tagged line lookup per CU preserves the exact fetch/output contract.
    val sreq = io.sharedL0iReq.get
    val sresp = io.sharedL0iResp.get
    val pending = RegInit(false.B)
    val pendingTag = RegInit(0.U(8.W))
    val pendingPair = RegInit(0.U(3.W))
    val nextTag = RegInit(0.U(8.W))
    val lineAddr = Cat(core.io.ireq.bits.paddr(c.addrBits - 1, 6),
      0.U(6.W))
    sreq.valid := core.io.ireq.valid && !pending
    sreq.bits.addr := lineAddr
    sreq.bits.tag := nextTag
    core.io.ireq.ready := !pending && sreq.ready
    when(core.io.ireq.valid && core.io.ireq.ready) {
      pending := true.B
      pendingTag := nextTag
      pendingPair := core.io.ireq.bits.paddr(5, 3)
      nextTag := nextTag + 1.U
    }
    val lineWords = VecInit((0 until 16).map(i =>
      sresp.bits.line(32 * i + 31, 32 * i)))
    val respMatch = pending && sresp.valid &&
      (sresp.bits.tag === pendingTag)
    core.io.iresp.valid := respMatch
    core.io.iresp.bits.inst := Cat(
      lineWords(Cat(pendingPair, 1.U)),
      lineWords(Cat(pendingPair, 0.U)))
    core.io.iresp.bits.fault := false.B
    sresp.ready := respMatch && core.io.iresp.ready
    when(respMatch && core.io.iresp.ready) { pending := false.B }
  } else {
    val l1i = l1iOpt.get
    core.io.ireq <> l1i.io.req
    core.io.iresp <> l1i.io.resp
    if (c.sharedL0iHier) {
      // G6.6q.4c: keep the coherent private L1I in front of the shared L0I
      // fill service. L1I line fills become tagged L0I lookups; shared-L0I
      // invalidation replays any accepted fill instead of stranding L1I.
      val ad = Module(new L1ISharedL0IAdapter(c))
      ad.io.l1Req.valid := l1i.io.mem.req.valid
      ad.io.l1Req.bits := l1i.io.mem.req.bits
      l1i.io.mem.req.ready := ad.io.l1Req.ready
      l1i.io.mem.resp.valid := ad.io.l1Resp.valid
      l1i.io.mem.resp.bits := ad.io.l1Resp.bits
      ad.io.l1Resp.ready := l1i.io.mem.resp.ready
      val creq = io.sharedL0iReq.get
      creq.valid := ad.io.l0Req.valid
      creq.bits := ad.io.l0Req.bits
      ad.io.l0Req.ready := creq.ready
      val cresp = io.sharedL0iResp.get
      ad.io.l0Resp.valid := cresp.valid
      ad.io.l0Resp.bits := cresp.bits
      cresp.ready := ad.io.l0Resp.ready
      ad.io.l0Invalidate := io.sharedL0iInvalidateDrop.get
      val linv = l1i.io.lineInvalidate.get
      linv.valid := io.sharedL0iL1InvalidateAddrValid.get
      linv.addr := io.sharedL0iL1InvalidateAddr.get
    }
  }
  core.io.sreq <> smem.io.req
  core.io.sresp <> smem.io.resp

  arb.io.in(0) <> l1d.io.mem
  if (c.sharedL0i) {
    arb.io.in(1).req.valid := false.B
    arb.io.in(1).req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
    arb.io.in(1).resp.ready := false.B
  } else {
    arb.io.in(1) <> l1iOpt.get.io.mem
  }
  if (c.physicalTmus > 1) {
    // G6.9g/rptmux opt-in physical 4-TMU/SM sampler replication: each
    // requester slot drives an independent TextureUnit sampler.  The default
    // profile uses four private caches behind a round-robin memory arbiter;
    // the shared-cache profile (`sharedL1t`/`sharedL0t`) bypasses those
    // private caches and exposes four tagged requester ports to the top-level
    // shared L0/L1T hierarchy.  The existing TMU_SLICE_* per-slot counters
    // expose exact per-TMU request/response/texel/fault totals.
    val unit = Module(new TmuPhysicalUnit(c))
    for (s <- 0 until c.tmuSlices) {
      core.io.tmuReqVec.get(s) <> unit.io.req(s)
      core.io.tmuRespVec.get(s) <> unit.io.resp(s)
    }
    core.io.treq.ready := false.B
    core.io.tresp.valid := false.B
    core.io.tresp.bits := 0.U.asTypeOf(new TexResp(c))
    if (c.sharedL1t) {
      for (s <- 0 until c.physicalTmus) {
        val creq = unit.io.sharedReq.get(s)
        val cureq = io.physSharedTexReq.get(s)
        cureq.valid := creq.valid
        cureq.bits := creq.bits
        creq.ready := cureq.ready
        val tresp = unit.io.sharedResp.get(s)
        val curesp = io.physSharedTexResp.get(s)
        tresp.valid := curesp.valid
        tresp.bits := curesp.bits
        curesp.ready := tresp.ready
        unit.io.sharedStats.get(s) := io.physSharedTexStats.get(s)
      }
      unit.io.mem.req.ready := false.B
      unit.io.mem.resp.valid := false.B
      unit.io.mem.resp.bits := 0.U.asTypeOf(new AuroraMemResp(c))
      arb.io.in(2).req.valid := false.B
      arb.io.in(2).req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
      arb.io.in(2).resp.ready := false.B
    } else {
      arb.io.in(2) <> unit.io.mem
    }
    val unitFlushNow =
      if (c.textureMmu) cuMmuCfg.get.flush || cuMmuCfg.get.flushAsid
      else false.B
    unit.io.invalidate := io.launch.fire || io.tmuInvalidate || cohInv ||
      unitFlushNow
    unit.io.perfClear := io.perfClear
    tmuStats := unit.io.stats
    io.tmuSliceStats.get := unit.io.sliceStats
    io.physTmuStats.get := unit.io.arbStats
  } else if (c.tmuSlices == 1) {
    if (c.rfWave64) {
      // Bounded wave64 profile: SIMTCore rejects texture instructions with
      // fault code 1, so omit the 64-lane sampler from this opt-in CU. Default
      // and all other profiles instantiate TextureUnit unchanged.
      core.io.treq.ready := false.B
      core.io.tresp.valid := false.B
      core.io.tresp.bits := 0.U.asTypeOf(new TexResp(c))
      arb.io.in(2).req.valid := false.B
      arb.io.in(2).req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
      arb.io.in(2).resp.ready := false.B
    } else {

    val tmu = Module(new TextureUnit(c))
    core.io.treq <> tmu.io.req
    core.io.tresp <> tmu.io.resp
    if (c.sharedL1t) {
      val creq = tmu.io.sharedReq.get
      val cureq = io.sharedTexReq.get
      cureq.valid := creq.valid
      cureq.bits := creq.bits
      creq.ready := cureq.ready
      val tresp = tmu.io.sharedResp.get
      val curesp = io.sharedTexResp.get
      tresp.valid := curesp.valid
      tresp.bits := curesp.bits
      curesp.ready := tresp.ready
      tmu.io.sharedStats.get := io.sharedTexStats.get
      // The sharedL1t TMU does not use the private cache memory port; tie off
      // its remaining inputs so the CU block has no uninitialized sinks.
      tmu.io.mem.req.ready := false.B
      tmu.io.mem.resp.valid := false.B
      tmu.io.mem.resp.bits := 0.U.asTypeOf(new AuroraMemResp(c))
      arb.io.in(2).req.valid := false.B
      arb.io.in(2).req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
      arb.io.in(2).resp.ready := false.B
    } else {
      arb.io.in(2) <> tmu.io.mem
    }
    val tmuFlushNow =
      if (c.textureMmu) cuMmuCfg.get.flush || cuMmuCfg.get.flushAsid
      else false.B
    tmu.io.invalidate := io.launch.fire || io.tmuInvalidate || cohInv ||
      tmuFlushNow
    tmu.io.perfClear := io.perfClear
    tmuStats := tmu.io.stats
    if (c.textureMmu) {
      tmu.io.mmuCtl.get := io.texMmuCtl.get
      tmu.io.mmuFlush.get := cuMmuCfg.get.flush || cuMmuCfg.get.flushAsid
      tmuMmuReqOpt = Some(tmu.io.mmuReq.get)
      tmuMmuRespOpt = Some(tmu.io.mmuResp.get)
      tmuMmuStatsOpt = Some(tmu.io.mmuStats.get)
    }
    }
  } else {
    // G6.6s opt-in bounded multi-slice texture requester contexts: four
    // per-warp request/response slices share the existing sampler/cache
    // through TmuSliceUnit (which can also forward to the shared L1T service).
    val unit = Module(new TmuSliceUnit(c))
    for (s <- 0 until c.tmuSlices) {
      core.io.tmuReqVec.get(s) <> unit.io.req(s)
      core.io.tmuRespVec.get(s) <> unit.io.resp(s)
    }
    // The legacy single-TMU core ports are unused in the opt-in profile.
    core.io.treq.ready := false.B
    core.io.tresp.valid := false.B
    core.io.tresp.bits := 0.U.asTypeOf(new TexResp(c))
    if (c.sharedL1t) {
      val creq = unit.io.sharedReq.get
      val cureq = io.sharedTexReq.get
      cureq.valid := creq.valid
      cureq.bits := creq.bits
      creq.ready := cureq.ready
      val tresp = unit.io.sharedResp.get
      val curesp = io.sharedTexResp.get
      tresp.valid := curesp.valid
      tresp.bits := curesp.bits
      curesp.ready := tresp.ready
      unit.io.sharedStats.get := io.sharedTexStats.get
      unit.io.mem.req.ready := false.B
      unit.io.mem.resp.valid := false.B
      unit.io.mem.resp.bits := 0.U.asTypeOf(new AuroraMemResp(c))
      arb.io.in(2).req.valid := false.B
      arb.io.in(2).req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
      arb.io.in(2).resp.ready := false.B
    } else {
      arb.io.in(2) <> unit.io.mem
    }
    val unitFlushNow =
      if (c.textureMmu) cuMmuCfg.get.flush || cuMmuCfg.get.flushAsid
      else false.B
    unit.io.invalidate := io.launch.fire || io.tmuInvalidate || cohInv ||
      unitFlushNow
    unit.io.perfClear := io.perfClear
    tmuStats := unit.io.stats
    io.tmuSliceStats.get := unit.io.sliceStats
    if (c.textureMmu) {
      unit.io.mmuCtl.get := io.texMmuCtl.get
      unit.io.mmuFlush.get := cuMmuCfg.get.flush || cuMmuCfg.get.flushAsid
      tmuMmuReqOpt = Some(unit.io.mmuReq.get)
      tmuMmuRespOpt = Some(unit.io.mmuResp.get)
      tmuMmuStatsOpt = Some(unit.io.mmuStats.get)
    }
  }
  io.mem <> arb.io.out

  // Coalescer counters (docs/03-memory-model.md §3.2): one L1D request per
  // line or per lane, and one L1D -> L2 request per fill/strobed write.
  val l1ReqCnt = RegInit(0.U(32.W))
  val l1LineCnt = RegInit(0.U(32.W))
  val l1MemCnt = RegInit(0.U(32.W))
  when(l1d.io.req.fire) {
    l1ReqCnt := l1ReqCnt + 1.U
    when(l1d.io.req.bits.line) { l1LineCnt := l1LineCnt + 1.U }
  }
  when(l1d.io.mem.req.fire) { l1MemCnt := l1MemCnt + 1.U }
  io.l1Req := l1ReqCnt
  io.l1Line := l1LineCnt
  io.l1Mem := l1MemCnt

  l1d.io.perfClear := io.perfClear
  if (c.l1WriteBack) {
    l1d.io.flush := wbFlushReqW
    if (c.cohIo) {
      io.cohAck.get := wbCohAckReg
    }
    if (c.l1WriteBack) {
      io.l1WbStats.get := l1d.io.wbStats.get
    }
    // Write-back coordination state machine.
    wbCohAckReg := false.B
    when(cohInv) { wbCohPend := true.B }
    when(core.io.gpuFenceReq && !wbFenceForward && !wbFenceFlushPend) {
      wbFenceFlushPend := true.B
    }
    when(core.io.done && !sentW && !wbKernelFlushed && !wbKernelFlushPend &&
         !l1FlushBusyW) {
      wbKernelFlushPend := true.B
    }
    when(l1FlushDoneW) {
      when(wbCohPend) {
        wbCohPend := false.B
        wbCohAckReg := true.B
      }
      when(wbFenceFlushPend) {
        wbFenceFlushPend := false.B
        wbFenceForward := true.B
      }
      when(wbKernelFlushPend) {
        wbKernelFlushPend := false.B
        wbKernelFlushed := true.B
      }
    }
    when(io.gpuFenceAck) {
      wbFenceForward := false.B
      wbFenceFlushPend := false.B
    }
    when(io.launch.fire || core.io.launch.fire) {
      wbKernelFlushed := false.B
    }
    // Ignore raw l1Invalidate/submission pulse in write-back mode: kernel-end
    // completion, coherence and fence flushes already write back+invalidate.
    // (core.weakLocalFlush is only for the separate weakMemory profile.)
  } else {
    l1d.io.flush := io.l1Invalidate || cohInv || core.io.weakLocalFlush
  }
  l1iOpt.foreach(_.io.perfClear := io.perfClear)
  if (c.cohIo && !c.l1WriteBack) {
    val cohAckReg = RegInit(false.B)
    cohAckReg := cohInv
    io.cohAck.get := cohAckReg
  }

  // Per-CU workgroup trace ring (docs/perf.md). One workgroup is resident per
  // CU at a time, so the dispatch records the start and stashes its slot; the
  // completion fills in the end cycle. Capacity is 512 entries; on overflow the
  // ring stops recording and sets the sticky overflow flag.
  val TraceCap = 512
  val traceWg = Reg(Vec(TraceCap, UInt(32.W)))
  val traceKernel = Reg(Vec(TraceCap, UInt(8.W)))
  val traceFlags = Reg(Vec(TraceCap, UInt(8.W)))
  val traceStart = Reg(Vec(TraceCap, UInt(48.W)))
  val traceEnd = Reg(Vec(TraceCap, UInt(48.W)))
  val traceCount = RegInit(0.U(10.W))
  val traceOverflow = RegInit(false.B)
  val traceSlot = Reg(UInt(9.W))
  val traceSlotValid = RegInit(false.B)
  val wgDoneCnt = RegInit(0.U(32.W))
  val traceWidx = traceCount(8, 0)

  when(io.perfClear) {
    traceCount := 0.U
    traceOverflow := false.B
    traceSlotValid := false.B
    wgDoneCnt := 0.U
  }.otherwise {
    when(io.launch.fire) {
      when(traceCount < TraceCap.U) {
        traceWg(traceWidx) := io.launch.bits.wgId
        traceKernel(traceWidx) := io.kernelId
        traceFlags(traceWidx) := 0.U
        traceStart(traceWidx) := io.clockCount(47, 0)
        traceEnd(traceWidx) := 0.U
        traceSlot := traceWidx
        traceSlotValid := true.B
        traceCount := traceCount + 1.U
      }.otherwise {
        traceOverflow := true.B
        traceSlotValid := false.B
      }
    }
    when(io.done.fire && traceSlotValid) {
      traceEnd(traceSlot) := io.clockCount(47, 0)
      // bit0 = entry valid, bit1 = workgroup faulted.
      traceFlags(traceSlot) := Cat(0.U(6.W), io.done.bits.fault, 1.U(1.W))
      traceSlotValid := false.B
    }
    when(io.done.fire) { wgDoneCnt := wgDoneCnt + 1.U }
  }

  io.perf.cyclesActive := core.io.perf.cyclesActive
  io.perf.warpsActiveCycles := core.io.perf.warpsActiveCycles
  io.perf.issued := core.io.perf.issued
  io.perf.issueSlots := core.io.perf.issueSlots
  io.perf.schedBubble := core.io.perf.schedBubble
  io.perf.memStall := core.io.perf.memStall
  io.perf.barStall := core.io.perf.barStall
  io.perf.fetchStall := core.io.perf.fetchStall
  io.perf.execCycles := core.io.perf.execCycles
  io.perf.aluInsts := core.io.perf.aluInsts
  io.perf.fpInsts := core.io.perf.fpInsts
  io.perf.memInsts := core.io.perf.memInsts
  io.perf.ctrlInsts := core.io.perf.ctrlInsts
  io.perf.miscInsts := core.io.perf.miscInsts
  io.perf.mmaInsts := core.io.perf.mmaInsts
  io.perf.texInsts := core.io.perf.texInsts
  io.perf.sysInsts := core.io.perf.sysInsts
  io.perf.sbDispatches := core.io.perf.sbDispatches
  io.perf.sbCompletes := core.io.perf.sbCompletes
  io.perf.sbPendingCycles := core.io.perf.sbPendingCycles
  io.perf.sbMaxPending := core.io.perf.sbMaxPending
  io.perf.schedEligible := core.io.perf.schedEligible
  io.perf.schedGrants := core.io.perf.schedGrants
  io.perf.smemBankConflicts := core.io.perf.smemBankConflicts
  io.perf.smemBankAccesses := core.io.perf.smemBankAccesses
  io.perf.smemBankCycles := core.io.perf.smemBankCycles
  io.perf.smemWarpAccesses := core.io.perf.smemWarpAccesses
  io.perf.rfReads := core.io.perf.rfReads
  io.perf.rfUniformReads := core.io.perf.rfUniformReads
  io.perf.rfBankConflicts := core.io.perf.rfBankConflicts
  io.perf.rfConflictCycles := core.io.perf.rfConflictCycles
  io.perf.rfCollectCycles := core.io.perf.rfCollectCycles
  io.perf.rfCollectorEntered := core.io.perf.rfCollectorEntered
  io.perf.rfCollectorIssued := core.io.perf.rfCollectorIssued
  io.perf.rfCollectorBypass := core.io.perf.rfCollectorBypass
  io.perf.rfCollectorStalls := core.io.perf.rfCollectorStalls
  io.perf.rfCollectorDiscards := core.io.perf.rfCollectorDiscards
  io.perf.rfBankedWrites := core.io.perf.rfBankedWrites
  io.perf.rfLastInfo := core.io.perf.rfLastInfo
  io.perf.warpIssued := core.io.perf.warpIssued
  io.perf.wgDone := wgDoneCnt
  io.perf.traceCount := traceCount.pad(16)
  io.perf.traceCap := TraceCap.U
  io.perf.traceOverflow := traceOverflow
  io.perf.traceWg := traceWg(io.perfTraceIndex)
  io.perf.traceKernel := traceKernel(io.perfTraceIndex)
  io.perf.traceFlags := traceFlags(io.perfTraceIndex)
  io.perf.traceStart := traceStart(io.perfTraceIndex)
  io.perf.traceEnd := traceEnd(io.perfTraceIndex)
  io.perf.pcTag := core.io.perf.pcTag
  io.perf.pcCount := core.io.perf.pcCount
  io.perf.pcEntries := core.io.perf.pcEntries
  io.perf.l1ReadReqs := l1d.io.stats.readReqs
  io.perf.l1ReadHits := l1d.io.stats.readHits
  io.perf.l1WriteReqs := l1d.io.stats.writeReqs
  io.perf.l1AtomicReqs := l1d.io.stats.atomicReqs
  io.perf.l1MemReqs := l1d.io.stats.memReqs
  io.perf.l1MemBytes := l1d.io.stats.memBytes
  io.perf.l1ReadMisses := l1d.io.stats.readMisses
  io.perf.l1WriteHits := l1d.io.stats.writeHits
  io.perf.l1SectorReads := l1d.io.stats.sectorReads
  io.perf.l1SectorHits := l1d.io.stats.sectorHits
  io.perf.l1SectorMisses := l1d.io.stats.sectorMisses
  io.perf.l1Evictions := l1d.io.stats.evictions
  io.perf.l1MshrAllocs := l1d.io.stats.mshrAllocs
  io.perf.l1MshrMerges := l1d.io.stats.mshrMerges
  io.perf.l1MshrFull := l1d.io.stats.mshrFull
  io.perf.l1HitUnderMiss := l1d.io.stats.hitUnderMiss
  io.perf.l1Sets := l1d.io.stats.sets
  io.perf.l1Ways := l1d.io.stats.ways
  io.perf.l1MshrEntries := l1d.io.stats.mshrEntries
  io.perf.l1SectorBytes := l1d.io.stats.sectorBytes
  io.perf.l1LineBytes := l1d.io.stats.lineBytes
  io.perf.l1SectorFillReqs := l1d.io.stats.sectorFillReqs
  io.perf.l1SectorFillRequested := l1d.io.stats.sectorFillRequested
  io.perf.l1SectorInstalls := l1d.io.stats.sectorInstalls
  io.perf.l1SectorReplays := l1d.io.stats.sectorReplays
  io.perf.l1SectorPartialFills := l1d.io.stats.sectorPartialFills
  if (c.sharedL0i && !c.sharedL0iHier) {
    val ps = io.sharedL0iStats.get
    io.perf.iReqs := ps.reqs
    io.perf.iHits := ps.hits
    io.perf.iMemReqs := 0.U
    io.perf.iMemBytes := 0.U
    io.perf.iMisses := ps.misses
    io.perf.iLineFills := 0.U
    io.perf.iEvictions := 0.U
    io.perf.iMshrAllocs := 0.U
    io.perf.iMshrMerges := ps.merges
    io.perf.iMshrFull := 0.U
    io.perf.iHitUnderMiss := 0.U
    io.perf.iSets := (c.sharedL0iBytes / (64 * c.sharedL0iWays)).U
    io.perf.iWays := c.sharedL0iWays.U
    io.perf.iMshrEntries := c.sharedL0iMshrEntries.U
    io.perf.iLineBytes := 64.U
  } else {
    val l1i = l1iOpt.get
    io.perf.iReqs := l1i.io.stats.reqs
    io.perf.iHits := l1i.io.stats.hits
    io.perf.iMemReqs := l1i.io.stats.memReqs
    io.perf.iMemBytes := l1i.io.stats.memBytes
    io.perf.iMisses := l1i.io.stats.misses
    io.perf.iLineFills := l1i.io.stats.lineFills
    io.perf.iEvictions := l1i.io.stats.evictions
    io.perf.iMshrAllocs := l1i.io.stats.mshrAllocs
    io.perf.iMshrMerges := l1i.io.stats.mshrMerges
    io.perf.iMshrFull := l1i.io.stats.mshrFull
    io.perf.iHitUnderMiss := l1i.io.stats.hitUnderMiss
    io.perf.iSets := l1i.io.stats.sets
    io.perf.iWays := l1i.io.stats.ways
    io.perf.iMshrEntries := l1i.io.stats.mshrEntries
    io.perf.iLineBytes := l1i.io.stats.lineBytes
  }
  io.perf.tmuReqs := tmuStats.cache.reqs
  io.perf.tmuHits := tmuStats.cache.hits
  io.perf.tmuMisses := tmuStats.cache.misses
  io.perf.tmuTexels := tmuStats.texels

  if (c.useMmu) {
    val cfg = cuMmuCfg.get
    core.io.mmuFlush.get := cfg.flush
    core.io.mmuUser.get := cfg.user
    core.io.mmuEnable.get := cfg.enable

    // A new kernel or a host TLB shootdown may have rewritten code or page
    // tables; drop the L1I (PA-tagged, so this is not needed for VA aliasing).
    l1iOpt.foreach(_.io.flush := cfg.flush || cfg.flushAsid ||
      io.launch.fire || cohInv || l1iHierGlobalFlush)

    if (c.textureMmu) {
      val ar = texMmuArb.get
      core.io.mmuReq.get <> ar.io.dataReq
      ar.io.dataResp <> core.io.mmuResp.get
      core.io.ifMmuReq.get <> ar.io.ifReq
      ar.io.ifResp <> core.io.ifMmuResp.get
      ar.io.texReq <> tmuMmuReqOpt.get
      ar.io.texResp <> tmuMmuRespOpt.get
      ar.io.cfgCtx.satp := cfg.satp
      ar.io.cfgCtx.enable := cfg.enable
      ar.io.cfgCtx.vmid := cfg.vmid
      ar.io.cfgCtx.sum := cfg.sum
      ar.io.cfgCtx.mxr := cfg.mxr

      if (c.sharedMmu) {
        val sreq = io.sharedMmuReq.get
        val sresp = io.sharedMmuResp.get
        sreq.valid := ar.io.mmuReq.valid
        sreq.bits.vaddr := ar.io.mmuReq.bits.vaddr
        sreq.bits.write := ar.io.mmuReq.bits.write
        sreq.bits.exec := ar.io.mmuReq.bits.exec
        sreq.bits.user := ar.io.mmuReq.bits.user
        sreq.bits.satp := ar.io.mmuCtx.satp
        sreq.bits.enable := ar.io.mmuCtx.enable
        sreq.bits.sum := ar.io.mmuCtx.sum
        sreq.bits.mxr := ar.io.mmuCtx.mxr
        sreq.bits.vmid := ar.io.mmuCtx.vmid
        sreq.bits.context := cfg.context
        sreq.bits.engine := SharedMmuEngine.CU.U(2.W)
        ar.io.mmuReq.ready := sreq.ready
        sresp.ready := ar.io.mmuResp.ready
        ar.io.mmuResp.valid := sresp.valid
        ar.io.mmuResp.bits.paddr := sresp.bits.paddr
        ar.io.mmuResp.bits.fault := sresp.bits.fault
        ar.io.mmuResp.bits.faultCode := sresp.bits.faultCode
        ar.io.statTlbHits := io.sharedMmuStats.get.tlbHits
        ar.io.statWalks := io.sharedMmuStats.get.walks
        // The shared service owns the page-table walker master.
        val walk = io.mmuMem.get
        walk.req.valid := false.B
        walk.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
        walk.resp.ready := false.B
      } else {
        val mmu = Module(new CuMmu(c, perRequestCtx = true))
        mmu.io.satp := cfg.satp
        mmu.io.enable := cfg.enable
        mmu.io.flush := cfg.flush
        mmu.io.flushAsid := cfg.flushAsid
        mmu.io.flushAsidVal := cfg.flushAsidVal
        mmu.io.sum := cfg.sum
        mmu.io.mxr := cfg.mxr
        mmu.io.ctx.get.satp := ar.io.mmuCtx.satp
        mmu.io.ctx.get.enable := ar.io.mmuCtx.enable
        mmu.io.ctx.get.vmid := ar.io.mmuCtx.vmid
        mmu.io.ctx.get.sum := ar.io.mmuCtx.sum
        mmu.io.ctx.get.mxr := ar.io.mmuCtx.mxr
        ar.io.mmuReq <> mmu.io.req
        mmu.io.resp <> ar.io.mmuResp
        ar.io.statTlbHits := mmu.io.statTlbHits
        ar.io.statWalks := mmu.io.statWalks

        // Page-table walker master. Both sides are masters, so connect field by
        // field (bulk `<>` would fight over the response direction).
        val walk = io.mmuMem.get
        walk.req.valid := mmu.io.mem.req.valid
        walk.req.bits := mmu.io.mem.req.bits
        mmu.io.mem.req.ready := walk.req.ready
        mmu.io.mem.resp.valid := walk.resp.valid
        mmu.io.mem.resp.bits := walk.resp.bits
        walk.resp.ready := mmu.io.mem.resp.ready
      }
      val st = Wire(new TexMmuStats)
      st := tmuMmuStatsOpt.get
      st.tlbHits := ar.io.texTlbHits
      st.walks := ar.io.texWalks
      io.texMmuStats.get := st
    } else {
      val mmuArb = Module(new MmuPortArbiter)
      // One MMU port, shared by the LSU and instruction fetch. Neither side has
      // unconditional priority; the arbiter is single-outstanding round-robin.
      core.io.mmuReq.get <> mmuArb.io.dataReq
      mmuArb.io.dataResp <> core.io.mmuResp.get
      core.io.ifMmuReq.get <> mmuArb.io.ifReq
      mmuArb.io.ifResp <> core.io.ifMmuResp.get

      if (c.sharedMmu) {
        val sreq = io.sharedMmuReq.get
        val sresp = io.sharedMmuResp.get
        sreq.valid := mmuArb.io.mmuReq.valid
        sreq.bits.vaddr := mmuArb.io.mmuReq.bits.vaddr
        sreq.bits.write := mmuArb.io.mmuReq.bits.write
        sreq.bits.exec := mmuArb.io.mmuReq.bits.exec
        sreq.bits.user := mmuArb.io.mmuReq.bits.user
        sreq.bits.satp := cfg.satp
        sreq.bits.enable := cfg.enable
        sreq.bits.sum := cfg.sum
        sreq.bits.mxr := cfg.mxr
        sreq.bits.vmid := cfg.vmid
        sreq.bits.context := cfg.context
        sreq.bits.engine := SharedMmuEngine.CU.U(2.W)
        mmuArb.io.mmuReq.ready := sreq.ready
        sresp.ready := mmuArb.io.mmuResp.ready
        mmuArb.io.mmuResp.valid := sresp.valid
        mmuArb.io.mmuResp.bits.paddr := sresp.bits.paddr
        mmuArb.io.mmuResp.bits.fault := sresp.bits.fault
        mmuArb.io.mmuResp.bits.faultCode := sresp.bits.faultCode
        // The shared service owns the page-table walker master.
        val walk = io.mmuMem.get
        walk.req.valid := false.B
        walk.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
        walk.resp.ready := false.B
      } else {
        val mmu = Module(new CuMmu(c))
        mmu.io.satp := cfg.satp
        mmu.io.enable := cfg.enable
        mmu.io.flush := cfg.flush
        mmu.io.flushAsid := cfg.flushAsid
        mmu.io.flushAsidVal := cfg.flushAsidVal
        mmu.io.sum := cfg.sum
        mmu.io.mxr := cfg.mxr
        mmuArb.io.mmuReq <> mmu.io.req
        mmu.io.resp <> mmuArb.io.mmuResp

        // Page-table walker master. Both sides are masters, so connect field by
        // field (bulk `<>` would fight over the response direction).
        val walk = io.mmuMem.get
        walk.req.valid := mmu.io.mem.req.valid
        walk.req.bits := mmu.io.mem.req.bits
        mmu.io.mem.req.ready := walk.req.ready
        mmu.io.mem.resp.valid := walk.resp.valid
        mmu.io.mem.resp.bits := walk.resp.bits
        walk.resp.ready := mmu.io.mem.resp.ready
      }
    }

    // Fault telemetry passthrough.
    val fault = io.mmuFault.get
    val coreFault = core.io.mmuFault.get
    fault.valid := coreFault.valid
    fault.code := coreFault.code
    fault.addr := coreFault.addr
    fault.write := coreFault.write
    fault.exec := coreFault.exec
  } else {
    l1iOpt.foreach(_.io.flush := cohInv || l1iHierGlobalFlush)
  }

  val curWg = Reg(UInt(32.W))
  val sent = RegInit(false.B)
  sentW := sent
  when(io.launch.fire) {
    curWg := io.launch.bits.wgId
    sent := false.B
  }
  io.done.valid := core.io.done && !sent &&
    (!c.l1WriteBack.B || (wbKernelFlushed && !wbKernelFlushPend))
  io.done.bits.wgId := curWg
  io.done.bits.fault := core.io.fault
  io.done.bits.faultCode := core.io.faultCode
  io.done.bits.faultPc := core.io.faultPc
  io.done.bits.faultLane := core.io.faultLane
  io.done.bits.faultWarp := core.io.faultWarp
  io.done.bits.faultAddr := core.io.faultAddr
  io.done.bits.faultAccess := core.io.faultAccess
  // G7.6b: the same record is exposed as a sticky host-visible window.
  io.faultRecord.valid := core.io.fault
  io.faultRecord.code := core.io.faultCode
  io.faultRecord.pc := core.io.faultPc
  io.faultRecord.lane := core.io.faultLane
  io.faultRecord.warp := core.io.faultWarp
  io.faultRecord.addr := core.io.faultAddr
  io.faultRecord.access := core.io.faultAccess
  when(io.done.fire) { sent := true.B }
}
