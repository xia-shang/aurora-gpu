package aurora

import chisel3._
import chisel3.util._

/** A 32-lane SIMT core: round-robin warp scheduling, in-order per-warp execution. */
class SIMTCore(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val launch = Flipped(Decoupled(new KernelLaunch(c)))
    val done = Output(Bool())
    val fault = Output(Bool())
    val faultCode = Output(UInt(8.W))
    // G7.6b precise first-fault record (sticky until the next launch).
    val faultPc = Output(UInt(32.W))
    val faultLane = Output(UInt(6.W))
    val faultWarp = Output(UInt(4.W))
    val faultAddr = Output(UInt(64.W))
    val faultAccess = Output(UInt(2.W))

    val ireq = Decoupled(new ICacheReq(c))
    val iresp = Flipped(Decoupled(new ICacheResp))
    val dreq = Decoupled(new L1Req(c))
    val dresp = Flipped(Decoupled(new L1Resp(c)))
    /** Texture-unit request/response (one warp instruction in flight). */
    val treq = Decoupled(new TexReq(c))
    val tresp = Flipped(Decoupled(new TexResp(c)))
    val sreq = Decoupled(new SmemReq(c))
    val sresp = Flipped(Decoupled(new SmemResp))

    // MMU request/response (present only with `c.useMmu`). The LSU issues one
    // translation per global lane access after the virtual address is formed
    // and before the L1D request. Shared and constant accesses stay untranslated.
    val mmuReq = if (c.useMmu) Some(Decoupled(new MmuReq)) else None
    val mmuResp = if (c.useMmu) Some(Flipped(Decoupled(new MmuResp))) else None
    /** Instruction-fetch translation channel (shares the MMU with the LSU
      * through [[MmuPortArbiter]]). */
    val ifMmuReq = if (c.useMmu) Some(Decoupled(new MmuReq)) else None
    val ifMmuResp = if (c.useMmu) Some(Flipped(Decoupled(new MmuResp))) else None
    /** MMU_ENABLE broadcast: when low, fetch bypasses translation and keeps
      * the original identity/physical path. */
    val mmuEnable = if (c.useMmu) Some(Input(Bool())) else None
    val mmuFlush = if (c.useMmu) Some(Input(Bool())) else None
    /** Requester privilege for the translation: 1 = U-mode, 0 = S-mode. */
    val mmuUser = if (c.useMmu) Some(Input(Bool())) else None
    val mmuFault = if (c.useMmu) Some(Output(new MmuFault)) else None

    // G4.3 GPU-scope fence handshake. The core asserts `gpuFenceReq` after its
    // own prior memory ops have drained; the top drains/writes back the L2,
    // invalidates the non-coherent L1Ds and pulses `gpuFenceAck`.
    val gpuFenceReq = Output(Bool())
    val gpuFenceAck = Input(Bool())

    val clockCount = Input(UInt(64.W))
    /** Runtime enable for the lane coalescer (host CSR `COALESCE_CTL`). Only
      * consulted when `c.coalesce` is true. */
    val coalesceEn = Input(Bool())
    /** Re-usable cycle-accurate performance counters (docs/perf.md). `perfClear`
      * is a one-cycle pulse from the host `PERF_CTL` register; the counters are
      * free-running between clears so a whole script (several kernels) can be
      * sampled once, exactly like a PMU snapshot. */
    val perfClear = Input(Bool())
    val perfPcIndex = Input(UInt(6.W))
    val perf = Output(new Bundle {
      val cyclesActive = UInt(32.W)
      val warpsActiveCycles = UInt(32.W)
      val issued = UInt(32.W)
      val issueSlots = UInt(32.W)
      val schedBubble = UInt(32.W)
      val memStall = UInt(32.W)
      val barStall = UInt(32.W)
      val fetchStall = UInt(32.W)
      val execCycles = UInt(32.W)
      val aluInsts = UInt(32.W)
      val fpInsts = UInt(32.W)
      val memInsts = UInt(32.W)
      val ctrlInsts = UInt(32.W)
      val miscInsts = UInt(32.W)
      val mmaInsts = UInt(32.W)
      val texInsts = UInt(32.W)
      val sysInsts = UInt(32.W)
      // G3.1 scoreboard/scheduler and G3.6 shared-memory bank counters.
      val sbDispatches = UInt(32.W)
      val sbCompletes = UInt(32.W)
      val sbPendingCycles = UInt(32.W)
      val sbMaxPending = UInt(8.W)
      val schedEligible = UInt(32.W)
      val schedGrants = UInt(32.W)
      val smemBankConflicts = UInt(32.W)
      val smemBankAccesses = UInt(32.W)
      val smemBankCycles = UInt(32.W)
      val smemWarpAccesses = UInt(32.W)
      val warpIssued = Vec(c.warpsPerCU, UInt(32.W))
      val pcTag = UInt(32.W)
      val pcCount = UInt(32.W)
      val pcEntries = UInt(8.W)
    })
    val dbg = Output(new Bundle {
      val pc = UInt(32.W)
      val state = UInt(3.W)
      val inst = UInt(64.W)
      val active = UInt(32.W)
      val flags = UInt(8.W)
      val gpr1 = UInt(32.W)
      val gpr2 = UInt(32.W)
      val gpr8 = UInt(32.W)
      val gpr10 = UInt(32.W)
      val retired = UInt(32.W)
      val storeAddr = UInt(40.W)
      val storeData = UInt(32.W)
      val storeInst = UInt(64.W)
      val pcHist = Vec(8, UInt(32.W))
      val instHist = Vec(8, UInt(64.W))
    })
  })

  val W = c.warpsPerCU
  val L = c.lanes
  val allOnes = ((BigInt(1) << L) - 1).U(L.W)

  // Architectural state ------------------------------------------------------
  val regs = RegInit(VecInit(Seq.fill(W)(
    VecInit(Seq.fill(L)(VecInit(Seq.fill(32)(0.U(32.W)))))
  )))
  val uregs = RegInit(VecInit(Seq.fill(W)(VecInit(Seq.fill(16)(0.U(32.W))))))
  val preds = RegInit(VecInit(Seq.fill(W)(VecInit(Seq.fill(8)(allOnes)))))
  val pc = RegInit(VecInit(Seq.fill(W)(0.U(32.W))))
  val active = RegInit(VecInit(Seq.fill(W)(0.U(L.W))))
  val barWait = RegInit(VecInit(Seq.fill(W)(false.B)))
  val barArrived = RegInit(VecInit(Seq.fill(W)(false.B)))

  // G3.3 mask/reconvergence stack (docs/16-aisa-v2.md §4). One stack per warp,
  // depth 8, matching the frozen reference semantics. A region entry stores the
  // reconvergence PC (`BSYNC`), the mask saved at `BSSY`, the lanes parked at
  // the region boundary, and the LIFO list of path continuations created by a
  // divergent branch. The reference list is bounded by the 32 lanes of a warp
  // (each continuation removes at least one lane from the current path), so the
  // hardware list is 32 deep too. Overflow is unreachable for a legal program
  // but is still an illegal-instruction fault, never a silent drop.
  val PendDepth = 32
  val PendBits = log2Ceil(PendDepth + 1)
  val maskDepth = RegInit(VecInit(Seq.fill(W)(0.U(4.W))))
  val msReconv = RegInit(VecInit(Seq.fill(W)(VecInit(Seq.fill(8)(0.U(32.W))))))
  val msSaved = RegInit(VecInit(Seq.fill(W)(VecInit(Seq.fill(8)(0.U(L.W))))))
  val msWait = RegInit(VecInit(Seq.fill(W)(VecInit(Seq.fill(8)(0.U(L.W))))))
  val msPendCount = RegInit(VecInit(Seq.fill(W)(
    VecInit(Seq.fill(8)(0.U(PendBits.W))))))
  val msPendMask = RegInit(VecInit(Seq.fill(W)(VecInit(Seq.fill(8)(
    VecInit(Seq.fill(PendDepth)(0.U(L.W))))))))
  val msPendPc = RegInit(VecInit(Seq.fill(W)(VecInit(Seq.fill(8)(
    VecInit(Seq.fill(PendDepth)(0.U(32.W))))))))
  // Lanes that executed EXIT/KILL; they are removed from every reconverged
  // mask and are never revived by a resumed path.
  val exited = RegInit(VecInit(Seq.fill(W)(0.U(L.W))))
  // Per-lane code recorded by EXIT (docs/01-isa.md §2.4, SR.EXITCODE=23).
  // The reference model stores only non-zero codes and reports 0 for a lane
  // with no recorded code; a running lane therefore always reads 0 through
  // S2R %exitcode (exited lanes never execute again).
  val exitCodes = RegInit(VecInit(Seq.fill(W)(
    VecInit(Seq.fill(L)(0.U(32.W))))))

  val launchReg = Reg(new KernelLaunch(c))
  val started = RegInit(false.B)
  val doneReg = RegInit(false.B)
  val faultReg = RegInit(false.B)
  val faultCodeReg = RegInit(0.U(8.W))
  // G7.6b first-fault evidence. Latched only while `!faultReg`, so the first
  // fault of a launch wins; cleared by the next launch (and by MMU_FLUSH for
  // the MMU part of the record, which shares the sticky semantics).
  val faultPcReg = RegInit(0.U(32.W))
  val faultLaneReg = RegInit(0.U(6.W))
  val faultWarpReg = RegInit(0.U(4.W))
  val faultAddrReg = RegInit(0.U(64.W))
  val faultAccessReg = RegInit(0.U(2.W))

  val instReg = Reg(UInt(64.W))
  val curWarp = Reg(UInt(log2Ceil(W).W))

  // G3.1: per-warp scoreboard and ready-mask scheduler. The scoreboard is the
  // single source of truth for "this warp has an outstanding memory access";
  // the scheduler picks among the warps whose scoreboard bit is clear.
  val sb = Module(new WarpScoreboard(W))
  val sched = Module(new WarpScheduler(W,
    if (c.gto) WarpSchedPolicy.Gto else WarpSchedPolicy.RoundRobin))
  sb.io.flush := io.launch.fire
  sb.io.perfClear := io.perfClear
  sched.io.perfClear := io.perfClear

  // G3.6: shared-memory bank probe. Purely observational; it runs once per
  // shared-memory instruction on the captured lane addresses.
  val bankProbe = Module(new SmemBankProbe(L, c.smemBanks, log2Ceil(c.smemBytes)))

  // G3.1 memory pipeline state. `memActive` is the single-outstanding LSU
  // owner; `memWarp` is the warp whose access is in flight. Instruction issue
  // proceeds independently unless `backgroundMemory` is disabled.
  val memActive = RegInit(false.B)
  val memWarp = Reg(UInt(log2Ceil(W).W))
  val memPhase = RegInit(0.U(1.W)) // 0 = access, 1 = MMU translate
  val memInst = Reg(UInt(64.W))
  val memBankCounted = RegInit(false.B)
  // Warps parked because they decoded a memory instruction while the LSU was
  // busy. Cleared when the in-flight access retires.
  val memBlocked = RegInit(VecInit(Seq.fill(W)(false.B)))
  // G6.6b: the texture unit is a second single-outstanding unit. A warp that
  // decodes TEX/TLD while it is busy is parked and re-fetched on completion.
  val texActive = RegInit(false.B)
  val texWarp = Reg(UInt(log2Ceil(W).W))
  val texIssued = RegInit(false.B)
  val texBlocked = RegInit(VecInit(Seq.fill(W)(false.B)))

  // G4.3 in-flight fence state. A MEMBAR/FENCE parks the issuing warp in
  // `sFence`; `fenceWait(w)` holds the instruction live until its scope's
  // ordering point is reached. The scope is re-decoded from the live
  // instruction word while the warp is parked.
  val fenceWait = RegInit(VecInit(Seq.fill(W)(false.B)))
  // Bounded GPU fence wait: a request pulse to the top plus a conservative
  // timeout. The top's `gpuFenceAck` normally ends the wait; the timeout is the
  // global fail-safe if the top-level sequencer is unavailable, so a fence can
  // never hang the kernel.
  val fenceReq = RegInit(VecInit(Seq.fill(W)(false.B)))
  val fenceHold = RegInit(VecInit(Seq.fill(W)(0.U(16.W))))
  val fenceDoneFlag = RegInit(VecInit(Seq.fill(W)(false.B)))
  // G4.3 post-mortem evidence, visible in `DBG_FLAGS[7:5]`: bit5 = a GPU/SYS
  // fence was decoded, bit6 = its top-level handshake request was asserted,
  // bit7 = an ack was observed. Sticky until the next launch.
  val fenceDbgSeen = RegInit(0.U(3.W))

  val sIdle :: sFetch :: sExec :: sMem :: sMma :: sXlate :: sPath :: sIFXlate :: sTex :: sFence :: Nil = Enum(10)
  // NOTE: `sXlate`, `sIFXlate`, `sTex` and now `sFence` are appended so the
  // encoding of the original states is unchanged. `sFence` waits for the
  // single-outstanding LSU/TEX units (CTA scope) and, for GPU/SYS scope, for
  // the top-level L2 flush + L1D invalidate handshake (G4.3).
  // `sPath` walks the mask stack after a path reaches its region boundary;
  // `sIFXlate` waits for the instruction-fetch translation. The new states are
  // only reachable from the G3.3 control path, the MMU fetch path and a fence.
  val state = RegInit(sIdle)
  val retired = RegInit(0.U(32.W))
  val pcHist = RegInit(VecInit(Seq.fill(8)(0.U(32.W))))
  val instHist = RegInit(VecInit(Seq.fill(8)(0.U(64.W))))

  // MMU state (only elaborated with translation enabled): one translation is in
  // flight at a time, matching the per-lane serialised LSU.
  val xlValid = RegInit(false.B)
  val xlPaddr = RegInit(0.U(c.addrBits.W))
  val memVaddr = if (c.useMmu) Some(RegInit(VecInit(Seq.fill(L)(0.U(64.W))))) else None
  val mmuFaultValid = RegInit(false.B)
  val mmuFaultCode = RegInit(0.U(8.W))
  val mmuFaultAddr = RegInit(0.U(64.W))
  val mmuFaultWrite = RegInit(false.B)
  val mmuFaultExec = RegInit(false.B)

  // Instruction-fetch translation state (only elaborated with `useMmu`). `pc`
  // stays virtual everywhere; the L1I receives the translated `ifPaddr`.
  val ifVpc = if (c.useMmu) Some(RegInit(0.U(32.W))) else None
  val ifPaddr = if (c.useMmu) Some(RegInit(0.U(c.addrBits.W))) else None
  val ifPaddrValid = if (c.useMmu) Some(RegInit(false.B)) else None

  // Launch -------------------------------------------------------------------
  io.launch.ready := !started || (state === sIdle && doneReg)
  when(io.launch.fire) {
    launchReg := io.launch.bits
    started := true.B
    doneReg := false.B
    faultReg := false.B
    faultCodeReg := 0.U
    faultPcReg := 0.U
    faultLaneReg := 0.U
    faultWarpReg := 0.U
    faultAddrReg := 0.U
    faultAccessReg := 0.U
    xlValid := false.B
    mmuFaultValid := false.B
    mmuFaultExec := false.B
    if (c.useMmu) { ifPaddrValid.get := false.B }
    memActive := false.B
    memPhase := 0.U
    memBankCounted := false.B
    texActive := false.B
    texIssued := false.B
    for (w <- 0 until W) {
      memBlocked(w) := false.B; texBlocked(w) := false.B
      fenceWait(w) := false.B
      fenceReq(w) := false.B; fenceHold(w) := 0.U
      fenceDoneFlag(w) := false.B
    }
    fenceDbgSeen := 0.U
    state := sIdle
    for (w <- 0 until W) {
      pc(w) := io.launch.bits.codeAddr + io.launch.bits.entryPc
      barWait(w) := false.B
      barArrived(w) := false.B
      maskDepth(w) := 0.U
      exited(w) := 0.U
      for (l <- 0 until L) { exitCodes(w)(l) := 0.U }
      for (e <- 0 until 8) {
        msReconv(w)(e) := 0.U
        msSaved(w)(e) := 0.U
        msWait(w)(e) := 0.U
        msPendCount(w)(e) := 0.U
        for (p <- 0 until PendDepth) {
          msPendMask(w)(e)(p) := 0.U
          msPendPc(w)(e)(p) := 0.U
        }
      }
      val base = w * L
      val mask = VecInit((0 until L).map(l => (base + l).U < io.launch.bits.blockDim)).asUInt
      active(w) := mask
      for (p <- 0 until 8) { preds(w)(p) := allOnes }
      for (l <- 0 until L) {
        for (r <- 0 until 32) { regs(w)(l)(r) := 0.U }
      }
      for (u <- 0 until 16) { uregs(w)(u) := 0.U }
    }
  }

  val allZero = VecInit((0 until W).map(w => active(w) === 0.U)).asUInt.andR
  // A warp is finished only when it has no active path *and* no open
  // reconvergence region / in-flight path walk. `sPath` can show active=0 for a
  // cycle while it unwinds a region, so it must not trip the launch-done latch.
  val noOpenRegions = VecInit((0 until W).map(w => maskDepth(w) === 0.U)).asUInt.andR
  when(started && !doneReg && !io.launch.fire && !memActive && !texActive &&
    (faultReg || (allZero && noOpenRegions && state =/= sPath))) {
    doneReg := true.B
  }
  io.done := doneReg
  io.fault := faultReg
  io.faultCode := faultCodeReg
  io.faultPc := faultPcReg
  io.faultLane := faultLaneReg
  io.faultWarp := faultWarpReg
  io.faultAddr := faultAddrReg
  io.faultAccess := faultAccessReg

  // Warp selection -----------------------------------------------------------
  // `warpEligible` is the G3.1 ready mask: active, not at a barrier, not
  // scoreboard-stalled, and not parked behind a busy LSU. The scheduler adds
  // the round-robin / GTO policy and the pipeline enable.
  val warpEligible = VecInit((0 until W).map { w =>
    started && !doneReg && !faultReg && active(w) =/= 0.U && !barWait(w) &&
      sb.io.ready(w) && !memBlocked(w) && !texBlocked(w)
  })
  sched.io.enable :=
    (if (c.backgroundMemory) state === sIdle else state === sIdle && !memActive)
  sched.io.ready := warpEligible.asUInt
  val chosen = sched.io.chosen
  val anyReady = sched.io.valid

  // Instruction fetch --------------------------------------------------------
  // With `useMmu` and runtime translation enabled, the 32-bit virtual PC is
  // translated before the L1I request. The L1I is PA-indexed/tagged, so the
  // translated address is what reaches the cache; `pc`/`pcHist` stay virtual
  // for branches, `pc+8`, debug and the perf hotspot map.
  val ifTranslate = if (c.useMmu) io.mmuEnable.get else false.B

  if (c.useMmu) {
    val ifReq = io.ifMmuReq.get
    val ifResp = io.ifMmuResp.get
    ifReq.valid := state === sIdle && anyReady && ifTranslate
    ifReq.bits.vaddr := Cat(0.U(32.W), pc(chosen))
    ifReq.bits.write := false.B
    ifReq.bits.exec := true.B
    ifReq.bits.user := io.mmuUser.get
    ifResp.ready := state === sIFXlate

    // The scheduler advances only when the instruction fetch is committed to
    // the L1I, so the round-robin pointer and the per-warp issue counters name
    // the same warp even when an MMU translation sits in between.
    sched.io.fire := io.ireq.fire

    when(state === sIdle && anyReady) {
      when(ifTranslate) {
        when(ifReq.ready) {
          curWarp := chosen
          ifVpc.get := pc(chosen)
          ifPaddrValid.get := false.B
          state := sIFXlate
        }
      }.elsewhen(io.ireq.ready) {
        // Runtime bypass (MMU_ENABLE=0): identical to the useMmu=false path.
        curWarp := chosen
        state := sFetch
      }
    }

    when(state === sIFXlate && ifResp.valid) {
      when(ifResp.bits.fault) {
        // First fault wins: abort the kernel exactly like a data fault, but
        // record the fetch access type (exec=1) and ISA code 3.
        when(!faultReg) {
          faultReg := true.B
          faultCodeReg := 3.U
          faultPcReg := ifVpc.get
          faultLaneReg := 0.U
          faultWarpReg := curWarp.pad(4)
          faultAddrReg := Cat(0.U(32.W), ifVpc.get)
          faultAccessReg := 3.U // fetch
          mmuFaultValid := true.B
          mmuFaultCode := ifResp.bits.faultCode
          mmuFaultAddr := Cat(0.U(32.W), ifVpc.get)
          mmuFaultWrite := false.B
          mmuFaultExec := true.B
        }
        for (wb <- 0 until W) {
          exited(wb) := exited(wb) | active(wb)
          active(wb) := 0.U
          maskDepth(wb) := 0.U
          memBlocked(wb) := false.B
        }
        // Abort the background LSU too: no further lane translation or memory
        // request may issue after the kernel fault, or a store could commit
        // after STATUS.FAULT (G4.4 audit).
        memActive := false.B
        memPhase := 0.U
        xlValid := false.B
        ifPaddrValid.get := false.B
        state := sIdle
      }.otherwise {
        ifPaddr.get := ifResp.bits.paddr
        ifPaddrValid.get := true.B
        state := sFetch
      }
    }

    // While translating, the L1I request waits in sFetch until `ifPaddr` is
    // valid; with translation off it is the original sIdle identity request.
    // The bypass path also drains a fetch that was already translated when the
    // host clears MMU_ENABLE, so the core cannot strand in sFetch.
    val bypassFetch = (state === sIdle && anyReady) ||
      (state === sFetch && ifPaddrValid.get)
    io.ireq.valid := Mux(ifTranslate, state === sFetch && ifPaddrValid.get,
      bypassFetch)
    io.ireq.bits.pc := Mux(ifTranslate, ifVpc.get,
      Mux(state === sFetch, ifVpc.get, pc(chosen)))
    io.ireq.bits.paddr := Mux(ifTranslate, ifPaddr.get,
      Mux(state === sFetch, ifPaddr.get,
        Cat(0.U((c.addrBits - 32).W), pc(chosen))))
    when(state === sFetch && io.ireq.fire) {
      ifPaddrValid.get := false.B
    }
  } else {
    sched.io.fire := io.ireq.fire
    io.ireq.valid := anyReady
    io.ireq.bits.pc := pc(chosen)
    io.ireq.bits.paddr := Cat(0.U((c.addrBits - 32).W), pc(chosen))
    when(state === sIdle && anyReady && io.ireq.ready) {
      curWarp := chosen
      state := sFetch
    }
  }

  io.iresp.ready := state === sFetch
  when(state === sFetch && io.iresp.valid) {
    instReg := io.iresp.bits.inst
    state := sExec
  }

  // Decode -------------------------------------------------------------------
  val d = Wire(new DecodedInst)
  d.decode(instReg)
  val w = curWarp
  val activeMask = active(w)
  val predMask = preds(w)(d.pred)
  val predVal = Mux(d.predInv, ~predMask, predMask)
  val execMask = Mux(d.predEn, predVal, allOnes) & activeMask
  val imm32 = d.imm.pad(32).asUInt

  // A memory instruction decoded while the single-outstanding LSU is busy is
  // parked (the warp is re-fetched when the LSU frees). It does not retire and
  // is not counted as an executed instruction.
  val memBusyReject = memActive && d.cls === ISA.CLS_MEM.U && isMemOp(d.opBase)
  val texBusyReject = texActive && d.cls === ISA.CLS_TEX.U
  val execValid = state === sExec && !memBusyReject && !texBusyReject
  when(execValid) {
    retired := retired + 1.U
    for (i <- 7 to 1 by -1) {
      pcHist(i) := pcHist(i - 1)
      instHist(i) := instHist(i - 1)
    }
    pcHist(0) := pc(curWarp)
    instHist(0) := instReg
  }

  val sbDispatch = WireInit(VecInit(Seq.fill(W)(false.B)))
  val sbComplete = WireInit(VecInit(Seq.fill(W)(false.B)))
  sb.io.dispatch := sbDispatch
  sb.io.complete := sbComplete

  def srcVal(addr: UInt, uni: Bool, lane: Int): UInt =
    Mux(uni, uregs(w)(addr(3, 0)), Mux(addr === 0.U, 0.U(32.W), regs(w)(lane.U)(addr)))

  val aVal = Wire(Vec(L, UInt(32.W)))
  val bVal = Wire(Vec(L, UInt(32.W)))
  val cVal = Wire(Vec(L, UInt(32.W)))
  for (l <- 0 until L) {
    aVal(l) := srcVal(d.ra, d.raUni, l)
    bVal(l) := Mux(d.immForm, imm32, srcVal(d.rb, d.rbUni, l))
    cVal(l) := srcVal(d.rc, false.B, l)
  }

  // Execution units ----------------------------------------------------------
  val alu = Seq.fill(L)(Module(new ALU))
  val fpu = Seq.fill(L)(Module(new FPU))
  val mma = if (c.useMMA) Some(Module(new MMAUnit(L))) else None
  val aluY = Wire(Vec(L, UInt(32.W)))
  val aluCmp = Wire(Vec(L, Bool()))
  val fpY = Wire(Vec(L, UInt(32.W)))
  val fpCmp = Wire(Vec(L, Bool()))
  val fpUnsupported = Wire(Vec(L, Bool()))
  for (l <- 0 until L) {
    alu(l).io.op := d.opBase
    alu(l).io.typ := d.typ
    alu(l).io.a := aVal(l)
    alu(l).io.b := bVal(l)
    alu(l).io.c := cVal(l)
    alu(l).io.lut := d.imm.asUInt(7, 0)
    aluY(l) := alu(l).io.y
    aluCmp(l) := alu(l).io.cmp

    fpu(l).io.op := d.opBase
    fpu(l).io.typ := d.typ
    fpu(l).io.a := aVal(l)
    fpu(l).io.b := bVal(l)
    fpu(l).io.c := cVal(l)
    fpu(l).io.pred := predMask(l)
    fpu(l).io.absA := d.absA
    fpu(l).io.absB := d.absB
    fpu(l).io.negA := d.negA
    fpu(l).io.negB := d.negB
    fpu(l).io.sat := d.sat
    fpY(l) := fpu(l).io.y
    fpCmp(l) := fpu(l).io.cmp
    fpUnsupported(l) := fpu(l).io.unsupported
  }

  // MMA operand wiring.  The fragment bases come from the decoded instruction;
  // all 8 A / 4 B / 4 D registers are forwarded so the unit matches the
  // documented fragment ABI (K=16 reads ra..ra+1 or ra..ra+3 and rb/rb+1).
  val mmaStarted = RegInit(false.B)
  if (c.useMMA) {
    val u = mma.get
    for (l <- 0 until L) {
      for (k <- 0 until MMA.A_BLOCK) {
        u.io.a(l)(k) := regs(w)(l)((d.ra +& k.U)(4, 0))
      }
      for (k <- 0 until MMA.B_BLOCK) {
        u.io.b(l)(k) := regs(w)(l)((d.rb +& k.U)(4, 0))
      }
      for (k <- 0 until MMA.D_BLOCK) {
        u.io.c(l)(k) := regs(w)(l)((d.rc +& k.U)(4, 0))
      }
    }
    u.io.op := d.opBase(1, 0)
    u.io.start := false.B
  }

  // Warp ops -----------------------------------------------------------------
  val ballot = activeMask & predMask
  val voteAll = ((activeMask & ~predMask) === 0.U)
  val voteAny = (activeMask & predMask).orR

  // v2 subgroup ops (docs/16-aisa-v2.md §4.5/§9.8).  They operate on the
  // instruction's execution mask; for these ops PE is reserved-zero, so it is
  // exactly the active/path mask.
  val matchMask = Wire(Vec(L, UInt(L.W)))
  for (l <- 0 until L) {
    matchMask(l) := VecInit((0 until L).map { m =>
      execMask(m) && aVal(m) === aVal(l)
    }).asUInt
  }
  val reduxAny = execMask.orR
  val reduxSum = (0 until L)
    .map(l => Mux(execMask(l), aVal(l), 0.U(32.W)))
    .reduce((x, y) => (x +& y)(31, 0))
  val reduxMin = (0 until L)
    .map(l => Mux(execMask(l), aVal(l).asSInt, "h7fffffff".U.asSInt))
    .reduce((x, y) => Mux(x < y, x, y)).asUInt
  val reduxMax = (0 until L)
    .map(l => Mux(execMask(l), aVal(l).asSInt, "h80000000".U.asSInt))
    .reduce((x, y) => Mux(x > y, x, y)).asUInt
  val reduxAnd = (0 until L)
    .map(l => Mux(execMask(l), aVal(l), allOnes))
    .reduce(_ & _)
  val reduxOr = (0 until L)
    .map(l => Mux(execMask(l), aVal(l), 0.U(32.W)))
    .reduce(_ | _)
  val reduxXor = (0 until L)
    .map(l => Mux(execMask(l), aVal(l), 0.U(32.W)))
    .reduce(_ ^ _)
  val reduxResult = MuxLookup(d.imm.asUInt(2, 0), 0.U(32.W))(Seq(
    ISA.Misc.REDUX_ADD.U -> reduxSum,
    ISA.Misc.REDUX_MIN.U -> Mux(reduxAny, reduxMin, 0.U),
    ISA.Misc.REDUX_MAX.U -> Mux(reduxAny, reduxMax, 0.U),
    ISA.Misc.REDUX_AND.U -> Mux(reduxAny, reduxAnd, 0.U),
    ISA.Misc.REDUX_OR.U -> reduxOr,
    ISA.Misc.REDUX_XOR.U -> reduxXor
  ))

  val shflVal = Wire(Vec(L, UInt(32.W)))
  for (l <- 0 until L) {
    val delta = bVal(l)(4, 0)
    val src = Wire(UInt(5.W))
    src := l.U
    switch(d.opBase) {
      is(ISA.Misc.SHFL_IDX.U) { src := delta }
      is(ISA.Misc.SHFL_UP.U) { src := Mux(l.U < delta, l.U, l.U - delta) }
      is(ISA.Misc.SHFL_DOWN.U) { src := Mux((l.U + delta) > 31.U, l.U, l.U + delta) }
      is(ISA.Misc.SHFL_XOR.U) { src := l.U ^ delta }
    }
    shflVal(l) := Mux(d.raUni, uregs(w)(d.ra(3, 0)), regs(w)(src)(d.ra))
  }

  val prmtVal = Wire(Vec(L, UInt(32.W)))
  for (l <- 0 until L) {
    val bytes = Cat(aVal(l), bVal(l))
    val n = cVal(l)
    val out = Wire(Vec(4, UInt(8.W)))
    for (i <- 0 until 4) {
      val sel = n(4 * i + 3, 4 * i)
      out(i) := MuxLookup(sel, 0.U(8.W))((0 until 8).map(j => j.U(3.W) -> bytes(8 * j + 7, 8 * j)))
    }
    prmtVal(l) := out.asUInt
  }

  // Special registers --------------------------------------------------------
  def sreg(id: UInt, l: Int): UInt = MuxLookup(id, 0.U(32.W))(
    Seq(
      ISA.SR.LANEID.U(32.W) -> l.U(32.W),
      ISA.SR.WARPGID.U(32.W) -> w.pad(32),
      ISA.SR.TID_X.U(32.W) -> (w * L.U + l.U).pad(32),
      ISA.SR.CTAID_X.U(32.W) -> launchReg.wgId,
      ISA.SR.NTID_X.U(32.W) -> launchReg.blockDim.pad(32),
      ISA.SR.NCTAID_X.U(32.W) -> launchReg.gridDim.pad(32),
      ISA.SR.CLOCK_LO.U(32.W) -> io.clockCount(31, 0),
      ISA.SR.CLOCK_HI.U(32.W) -> io.clockCount(63, 32),
      ISA.SR.GRIDID.U(32.W) -> launchReg.wgId,
      ISA.SR.VERTEXID.U(32.W) -> (launchReg.wgId * launchReg.blockDim + w * L.U + l.U),
      ISA.SR.LANEMASK.U(32.W) -> activeMask,
      ISA.SR.EXITCODE.U(32.W) -> exitCodes(w)(l)
    )
  )

  // Execute ------------------------------------------------------------------
  val wrData = Wire(Vec(L, UInt(32.W)))
  val wrEn = Wire(Bool())
  val wrAddr = d.rd
  val wrUniform = d.rdUni
  for (l <- 0 until L) { wrData(l) := 0.U }
  wrEn := false.B
  val faultThis = Wire(Bool())
  val faultCodeThis = Wire(UInt(8.W))
  faultThis := false.B
  faultCodeThis := 0.U
  // G7.6b fault evidence for a decode/execute fault. The defaults describe a
  // warp-wide non-memory fault at the current PC and the lowest active lane;
  // the memory and texture paths override the lane/address/access fields.
  val faultLaneThis = WireDefault(PriorityEncoder(execMask).pad(6))
  val faultAddrThis = WireDefault(0.U(64.W))
  val faultAccessThis = WireDefault(0.U(2.W))
  val nextPc = pc(w) + 8.U
  val immOff = (d.imm.pad(32).asUInt << 3)
  // Set by a control instruction that leaves the current path (BSYNC, or a
  // PBREAK/EXIT/KILL that removes every remaining lane). The generic control
  // epilogue then suppresses its pc-advance/state-idle defaults.
  val pathEntered = WireDefault(false.B)

  // Innermost open region of the executing warp.
  val hasRegion = maskDepth(w) =/= 0.U
  val topIdx = Mux(hasRegion, (maskDepth(w) - 1.U)(2, 0), 0.U(3.W))
  // True when any open region is split or has lanes parked at its boundary
  // (docs/16 §4.1: BAR.SYNC is illegal in that state).
  val regionSplit = (0 until 8).map { e =>
    e.U < maskDepth(w) && (msPendCount(w)(e) =/= 0.U || msWait(w)(e) =/= 0.U)
  }.reduce(_ || _)

  // Memory operation registers.
  val memExec = RegInit(VecInit(Seq.fill(L)(false.B)))
  val memOp = RegInit(ISA.Mem.LDG.U(5.W))
  val memRd = RegInit(0.U(5.W))
  val memRdUni = RegInit(false.B)
  val memTyp = RegInit(0.U(3.W))
  val memAddr = RegInit(VecInit(Seq.fill(L)(0.U(c.addrBits.W))))
  val memStore = RegInit(VecInit(Seq.fill(L)(0.U(32.W))))
  val memCmp = RegInit(VecInit(Seq.fill(L)(0.U(32.W))))
  val memLd = RegInit(VecInit(Seq.fill(L)(0.U(32.W))))
  val memLane = RegInit(0.U(6.W))
  val memBusy = RegInit(false.B)
  val memIsShared = RegInit(false.B)
  val memIsConst = RegInit(false.B)
  val memAtomic = RegInit(false.B)
  val memAtomicOp = RegInit(0.U(3.W))
  val memAtomicSigned = RegInit(false.B)
  // Lanes already covered by a line request of the current memory
  // instruction. Cleared when the instruction enters `sMem`.
  val memServed = RegInit(VecInit(Seq.fill(L)(false.B)))
  // Multiword accesses (64/128-bit LDS/STS/LDG/STG/LDC, docs/01-isa.md §6):
  // the LSU moves one 32-bit word per cycle, walking memWord 0..words-1 per
  // lane.  memStoreW holds the store source words, memLdW the loaded words.
  val memWord = RegInit(0.U(2.W))
  val memStoreW = RegInit(VecInit(Seq.fill(L)(
    VecInit(Seq.fill(4)(0.U(32.W))))))
  val memLdW = RegInit(VecInit(Seq.fill(L)(
    VecInit(Seq.fill(4)(0.U(32.W))))))

  io.dreq.valid := false.B
  io.dreq.bits.write := false.B
  io.dreq.bits.addr := 0.U
  io.dreq.bits.data := 0.U
  io.dreq.bits.strb := 0.U
  io.dreq.bits.line := false.B
  io.dreq.bits.lineData := 0.U
  io.dreq.bits.lineStrb := 0.U
  io.dreq.bits.atomic := false.B
  io.dreq.bits.atomicOp := 0.U
  io.dreq.bits.atomicData := 0.U
  io.dreq.bits.atomicCmp := 0.U
  io.dreq.bits.atomicSigned := false.B
  io.dresp.ready := false.B
  io.sreq.valid := false.B
  io.sreq.bits.write := false.B
  io.sreq.bits.addr := 0.U
  io.sreq.bits.data := 0.U
  io.sreq.bits.strb := 0.U
  io.sreq.bits.atomic := false.B
  io.sreq.bits.atomicOp := 0.U
  io.sreq.bits.atomicData := 0.U
  io.sreq.bits.atomicCmp := 0.U
  io.sreq.bits.atomicSigned := false.B
  io.sresp.ready := false.B

  // GPU-scope fence request defaults; asserted from `sFence` only.
  io.gpuFenceReq := false.B

  // MMU request/response defaults; both are driven only from sMem/sXlate.
  if (c.useMmu) {
    io.mmuReq.get.valid := false.B
    io.mmuReq.get.bits.vaddr := 0.U
    io.mmuReq.get.bits.write := false.B
    io.mmuReq.get.bits.exec := false.B
    io.mmuReq.get.bits.user := false.B
    io.mmuResp.get.ready := false.B
  }
  io.mmuFault.foreach { f =>
    f.valid := mmuFaultValid
    f.code := mmuFaultCode
    f.addr := mmuFaultAddr
    f.write := mmuFaultWrite
    f.exec := mmuFaultExec
  }

  def isMemOp(op: UInt): Bool =
    (op === ISA.Mem.LDG.U) || (op === ISA.Mem.STG.U) || (op === ISA.Mem.LD.U) ||
      (op === ISA.Mem.ST.U) || (op === ISA.Mem.LDS.U) || (op === ISA.Mem.STS.U) ||
      (op === ISA.Mem.LDS64.U) || (op === ISA.Mem.STS64.U) ||
      (op === ISA.Mem.LDC.U) || (op === ISA.Mem.RED.U) ||
      (op === ISA.Mem.ATOM.U) || (op === ISA.Mem.ATOMS.U)

  def writePred(pd: UInt, bitVal: Seq[Bool]): Unit = {
    val bits = VecInit((0 until L).map(l => Mux(execMask(l), bitVal(l), preds(w)(pd)(l))))
    preds(w)(pd) := bits.asUInt
  }

  when(state === sExec) {
    // G4.3 fence wait: the MEMBAR/FENCE instruction stays in this state and is
    // not re-decoded while `fenceWait(w)` is set. The wait ends on the top's
    // ack or on the bounded 16-bit timeout, and always after the per-CU LSU/TEX
    // path and the warp's scoreboard entry have drained.
    when(fenceWait(w)) {
      fenceDbgSeen := fenceDbgSeen | 2.U
      when(io.gpuFenceReq) { fenceDbgSeen := fenceDbgSeen | 4.U }
      val fenceDrained = !memActive && !texActive && sb.io.ready(w)
      io.gpuFenceReq := fenceReq(w)
      fenceReq(w) := fenceHold(w) > 32764.U
      when(fenceDrained && (io.gpuFenceAck || fenceHold(w) === 0.U)) {
        // Drop the request and hand the PC to the next instruction, but clear
        // `fenceWait` on the following cycle so the decode switch cannot see
        // the clear and re-enter the fence in the same cycle.
        fenceReq(w) := false.B
        fenceHold(w) := 0.U
        fenceWait(w) := false.B
        fenceDoneFlag(w) := true.B
        state := sIdle
      }.otherwise {
        fenceHold(w) := fenceHold(w) - 1.U
      }
    }
    when(!fenceWait(w)) {
    switch(d.cls) {
      is(ISA.CLS_ALU.U) {
        when(d.opBase === ISA.Alu.IMAD_WIDE.U || d.opBase === ISA.Alu.IADD64.U ||
          d.opBase === ISA.Alu.ISUB64.U || d.opBase === ISA.Alu.SETP_EQ64.U) {
          faultThis := true.B
          faultCodeThis := 1.U
        }.elsewhen(d.opBase >= ISA.Alu.SETP_EQ.U && d.opBase <= ISA.Alu.SETP_GE.U) {
          writePred(d.rd, (0 until L).map(l => aluCmp(l)))
        }.otherwise {
          wrData := aluY
          wrEn := true.B
        }
      }
      is(ISA.CLS_FP.U) {
        when(fpUnsupported.asUInt.orR) {
          faultThis := true.B
          faultCodeThis := 1.U
        }.elsewhen(d.opBase >= ISA.Fp.FSETP_LT.U && d.opBase <= ISA.Fp.FSETP_GE.U) {
          writePred(d.rd, (0 until L).map(l => fpCmp(l)))
        }.otherwise {
          wrData := fpY
          wrEn := true.B
        }
      }
      is(ISA.CLS_CTRL.U) {
        // The branch/PBREAK guard is exactly the instruction's execution mask
        // (doc 01 §predication): it already applies PE, PI and the active path
        // mask. An unpredicated instruction therefore sees execMask == active.
        val takeAll = execMask === activeMask
        val takeNone = execMask === 0.U
        def divergentBranch(): Unit = {
          when(!hasRegion) {
            faultThis := true.B
            faultCodeThis := 1.U // ILLEGAL_INSTRUCTION (docs/16 §4.1)
          }.elsewhen(msPendCount(w)(topIdx) === PendDepth.U) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.otherwise {
            val pi = msPendCount(w)(topIdx)(4, 0)
            msPendMask(w)(topIdx)(pi) := activeMask & ~execMask
            msPendPc(w)(topIdx)(pi) := nextPc
            msPendCount(w)(topIdx) := msPendCount(w)(topIdx) + 1.U
            active(w) := execMask
            pc(w) := nextPc + immOff
          }
        }
        switch(d.opBase) {
          is(ISA.Ctrl.BRA.U) {
            when(takeAll) { pc(w) := nextPc + immOff }
            .elsewhen(takeNone) { pc(w) := nextPc }
            .otherwise { divergentBranch() }
          }
          is(ISA.Ctrl.BRA_P.U) {
            when(takeAll) { pc(w) := nextPc + immOff }
            .elsewhen(takeNone) { pc(w) := nextPc }
            .otherwise { divergentBranch() }
          }
          is(ISA.Ctrl.JMP.U) {
            when(takeNone) { pc(w) := nextPc }
            .elsewhen(takeAll) { pc(w) := immOff }
            .otherwise {
              faultThis := true.B
              faultCodeThis := 4.U
            }
          }
          is(ISA.Ctrl.JMP_IND.U) {
            // The reference model only defines an indirect jump for a
            // convergent warp (docs/16 §4.2); a false predicate falls through.
            val firstLane = PriorityEncoder(activeMask)
            val refTarget = aVal(firstLane)
            val targetsDiffer = (0 until L).map(l =>
              activeMask(l) && aVal(l) =/= refTarget).reduce(_ || _)
            when(takeNone) { pc(w) := nextPc }
            .elsewhen(!takeAll || targetsDiffer) {
              faultThis := true.B
              faultCodeThis := 4.U
            }.otherwise { pc(w) := refTarget }
          }
          is(ISA.Ctrl.EXIT.U) {
            val remain = activeMask & ~execMask
            for (l <- 0 until L) {
              when(execMask(l)) {
                exitCodes(w)(l) := srcVal(d.rd, false.B, l)
              }
            }
            exited(w) := exited(w) | execMask
            active(w) := remain
            when(remain === 0.U) {
              pathEntered := true.B
              state := sPath
            }.otherwise { pc(w) := nextPc }
          }
          is(ISA.Ctrl.KILL.U) {
            val remain = activeMask & ~execMask
            exited(w) := exited(w) | execMask
            active(w) := remain
            when(remain === 0.U) {
              pathEntered := true.B
              state := sPath
            }.otherwise { pc(w) := nextPc }
          }
          is(ISA.Ctrl.BAR_SYNC.U) {
            // A barrier must be the convergent rendezvous of the whole warp.
            // A split/waited region can never satisfy it (docs/16 §4.1).
            when(regionSplit) {
              faultThis := true.B
              faultCodeThis := 5.U
            }.otherwise { barWait(w) := true.B }
          }
          is(ISA.Ctrl.BAR_ARRIVE.U) { barArrived(w) := true.B }
          is(ISA.Ctrl.TRAP.U) { faultThis := true.B; faultCodeThis := 6.U }
          is(ISA.Ctrl.BREAK.U) { faultThis := true.B; faultCodeThis := 6.U }
          is(ISA.Ctrl.NOP.U) {}
          is(ISA.Ctrl.MEMBAR.U) {
            // v2 order/scope encoding (docs/16 §7.3): imm18[2:0] is the
            // scope, imm18[4:3] the order and imm18[17:5] reserved. The legacy
            // v1 words (imm18 0/1/2) are ACQ_REL.CTA/GPU/SYS. The RTL first
            // increment conservatively implements every legal order as a full
            // fence; a stronger fence is always a permitted implementation.
            val scope = d.imm.asUInt(2, 0)
            val badMembar = d.imm.asUInt(17, 5) =/= 0.U ||
              d.typ =/= 0.U || d.sat || d.absA || d.negA || d.absB || d.negB ||
              scope > 2.U
            when(badMembar) {
              faultThis := true.B
              faultCodeThis := 1.U // ILLEGAL_INSTRUCTION (docs/16 §9.6)
            }.elsewhen(fenceDoneFlag(w)) {
              // The fence wait completed: this is the re-fetched MEMBAR, so
              // retire it now. Keeping the PC handoff on the decode path
              // avoids racing the decode switch with the wait-state clear.
              fenceDoneFlag(w) := false.B
              pc(w) := nextPc
              state := sIdle
            }.otherwise {
              // Enter the fence wait unconditionally, even when the predicate
              // masks every lane: a fence has no architectural result, and
              // performing a stronger fence is always permitted.
              fenceWait(w) := true.B
              fenceReq(w) := true.B
              fenceHold(w) := 32767.U
              fenceDbgSeen := fenceDbgSeen | 1.U
              // Stay in `sExec`: the fence-wait block above the decode switch
              // holds this instruction live until the ordering point is reached.
            }
          }
          is(ISA.Ctrl.YIELD.U) {}
          is(ISA.Ctrl.BSSY.U) {
            when(d.predEn) {
              faultThis := true.B
              faultCodeThis := 1.U
            }.elsewhen(maskDepth(w) === 8.U) {
              faultThis := true.B
              faultCodeThis := 1.U // mask-stack overflow
            }.otherwise {
              val pushIdx = maskDepth(w)(2, 0)
              msReconv(w)(pushIdx) := nextPc + immOff
              msSaved(w)(pushIdx) := activeMask
              msWait(w)(pushIdx) := 0.U
              msPendCount(w)(pushIdx) := 0.U
              maskDepth(w) := maskDepth(w) + 1.U
            }
          }
          is(ISA.Ctrl.BSYNC.U) {
            when(d.predEn) {
              faultThis := true.B
              faultCodeThis := 1.U
            }.elsewhen(!hasRegion) {
              faultThis := true.B
              faultCodeThis := 1.U // underflow
            }.elsewhen(pc(w) =/= msReconv(w)(topIdx)) {
              faultThis := true.B
              faultCodeThis := 1.U // wrong (or misnested) BSYNC
            }.elsewhen((msWait(w)(topIdx) & activeMask) =/= 0.U) {
              faultThis := true.B
              faultCodeThis := 1.U // lane arrived twice
            }.otherwise {
              msWait(w)(topIdx) := msWait(w)(topIdx) | activeMask
              active(w) := 0.U
              pathEntered := true.B
              state := sPath
            }
          }
          is(ISA.Ctrl.PBREAK.U) { // PBREAK
            when(!hasRegion) {
              faultThis := true.B
              faultCodeThis := 1.U
            }.otherwise {
              val breakers = execMask
              when(breakers =/= 0.U) {
                when((msWait(w)(topIdx) & breakers) =/= 0.U) {
                  faultThis := true.B
                  faultCodeThis := 1.U
                }.otherwise {
                  msWait(w)(topIdx) := msWait(w)(topIdx) | breakers
                  active(w) := activeMask & ~breakers
                  when((activeMask & ~breakers) === 0.U) {
                    pathEntered := true.B
                    state := sPath
                  }
                }
              }
            }
          }
          is(ISA.Ctrl.CALL.U) { faultThis := true.B; faultCodeThis := 1.U }
        }
        when(!faultThis && !pathEntered) {
          when(d.opBase =/= ISA.Ctrl.BRA.U && d.opBase =/= ISA.Ctrl.BRA_P.U &&
            d.opBase =/= ISA.Ctrl.JMP.U && d.opBase =/= ISA.Ctrl.JMP_IND.U &&
            d.opBase =/= ISA.Ctrl.EXIT.U && d.opBase =/= ISA.Ctrl.KILL.U &&
            d.opBase =/= ISA.Ctrl.BSYNC.U) {
            pc(w) := nextPc
          }
          state := sIdle
        }
      }
      is(ISA.CLS_MISC.U) {
        val op = d.opBase
        when(op === ISA.Misc.MOV.U || op === ISA.Misc.MOV_U.U) {
          for (l <- 0 until L) { wrData(l) := Mux(d.immForm, imm32, aVal(l)) }
          wrEn := true.B
        }.elsewhen(op === ISA.Misc.S2R.U) {
          for (l <- 0 until L) { wrData(l) := sreg(d.imm.asUInt(7, 0), l) }
          wrEn := true.B
        }.elsewhen(op === ISA.Misc.S2UR.U) {
          uregs(w)(d.rd(3, 0)) := sreg(d.imm.asUInt(7, 0), 0)
        }.elsewhen(op === ISA.Misc.VOTE_ALL.U) {
          writePred(d.rd, (0 until L).map(_ => voteAll))
        }.elsewhen(op === ISA.Misc.VOTE_ANY.U) {
          writePred(d.rd, (0 until L).map(_ => voteAny))
        }.elsewhen(op === ISA.Misc.VOTE_BALLOT.U) {
          for (l <- 0 until L) { wrData(l) := ballot }
          wrEn := true.B
        }.elsewhen(op === ISA.Misc.SHFL_IDX.U || op === ISA.Misc.SHFL_UP.U ||
          op === ISA.Misc.SHFL_DOWN.U || op === ISA.Misc.SHFL_XOR.U) {
          wrData := shflVal
          wrEn := true.B
        }.elsewhen(op === ISA.Misc.PRMT.U) {
          wrData := prmtVal
          wrEn := true.B
        }.elsewhen(op === ISA.Misc.R2P.U) {
          writePred(d.rd, (0 until L).map(l => aVal(l)(0)))
        }.elsewhen(op === ISA.Misc.P2R.U) {
          for (l <- 0 until L) { wrData(l) := predMask(l) }
          wrEn := true.B
        }.elsewhen(op === ISA.Misc.CS2R.U) {
          for (l <- 0 until L) { wrData(l) := Mux(d.imm.asUInt === 0.U, 0.U, io.clockCount(31, 0)) }
          wrEn := true.B
        }.elsewhen(op === ISA.Misc.BALLOT_SYNC.U ||
          op === ISA.Misc.MATCH_ANY.U || op === ISA.Misc.REDUX.U) {
          // AISA v2 subgroup/warp ops (docs/16-aisa-v2.md §4.5/§9.8).
          // Shared reserved-field contract: no immediate form and no PE/
          // sat/typ/abs/neg.  PI is not checked by the reference model.
          val badReserved = d.immForm || d.predEn || d.sat ||
            d.typ =/= 0.U || d.absA || d.negA || d.absB || d.negB
          when(op === ISA.Misc.BALLOT_SYNC.U) {
            when(badReserved || d.rdUni || d.imm.asUInt =/= 0.U) {
              faultThis := true.B
              faultCodeThis := 1.U
            }.elsewhen(regionSplit) {
              // BALLOT.SYNC requires convergent execution: any open region
              // with a pending path or parked lanes is a split warp.
              faultThis := true.B
              faultCodeThis := 1.U
            }.otherwise {
              for (l <- 0 until L) { wrData(l) := ballot }
              wrEn := true.B
            }
          }.elsewhen(op === ISA.Misc.MATCH_ANY.U) {
            when(badReserved || d.rdUni || d.imm.asUInt =/= 0.U ||
              (d.raUni && d.ra > 15.U)) {
              faultThis := true.B
              faultCodeThis := 1.U
            }.otherwise {
              wrData := matchMask
              wrEn := true.B
            }
          }.otherwise { // REDUX.<selector>
            when(badReserved || !d.rdUni || d.rd > 15.U ||
              d.imm.asUInt(17, 3) =/= 0.U ||
              d.imm.asUInt(2, 0) >= 6.U ||
              (d.raUni && d.ra > 15.U)) {
              faultThis := true.B
              faultCodeThis := 1.U
            }.otherwise {
              // REDUX never writes a per-lane register; UR0 is discarded and
              // an empty active mask reduces to zero, as in the reference.
              when(d.rd(3, 0) =/= 0.U) {
                uregs(w)(d.rd(3, 0)) := reduxResult
              }
            }
          }
        }.otherwise {
          faultThis := true.B
          faultCodeThis := 1.U
        }
      }
      is(ISA.CLS_MEM.U) {
        when(d.opBase === ISA.Mem.PREFETCH.U || d.opBase === ISA.Mem.CCTL.U) {
          pc(w) := nextPc
          state := sIdle
        }.elsewhen(isMemOp(d.opBase)) {
          val isAtomic = d.opBase === ISA.Mem.ATOM.U ||
            d.opBase === ISA.Mem.RED.U || d.opBase === ISA.Mem.ATOMS.U
          // RTL atomics are 32-bit only; the atomic selector shares imm18[2:0]
          // with the byte offset, so bits 17:3 must be zero (docs/01-isa.md §6).
          val badAtomic = isAtomic &&
            (d.typ =/= ISA.TYP_U32.U) && (d.typ =/= ISA.TYP_S32.U)
          val badAtomicOffset = isAtomic && d.imm.asUInt(17, 3) =/= 0.U
          // 64/128-bit accesses use an even register-pair / four-register
          // window and must be naturally aligned (docs/01-isa.md §6).  The
          // emulator rejects misaligned wide accesses with MISALIGNED_ACCESS;
          // narrow sub-word accesses keep the permissive RTL shift path.
          val isWide64 = d.typ === ISA.TYP_U64.U
          val isWide128 = d.typ === ISA.TYP_128.U
          // The dedicated 64-bit shared opcodes (18/19) are stores/loads just
          // like the `.U64` forms of the ordinary opcodes: they share the
          // 8-byte, even-pair and shared-space rules.
          val isStoreOp = d.opBase === ISA.Mem.STG.U || d.opBase === ISA.Mem.ST.U ||
            d.opBase === ISA.Mem.STS.U || d.opBase === ISA.Mem.STS64.U
          val loadWindowOk = Mux(isWide128, d.rd <= 28.U,
            Mux(isWide64, !d.rd(0) && d.rd <= 30.U, true.B))
          val storeWindowOk = Mux(isWide128, d.rb <= 28.U,
            Mux(isWide64, !d.rb(0) && d.rb <= 30.U, true.B))
          val windowOk = Mux(isStoreOp, storeWindowOk, loadWindowOk)
          when(!windowOk) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.elsewhen(badAtomic || badAtomicOffset) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.otherwise {
            when(memActive) {
              // The single-outstanding LSU is busy: park this warp and retry
              // the instruction once the access in flight retires.
              memBlocked(w) := true.B
              state := sIdle
            }.otherwise {
            val isStore = d.opBase === ISA.Mem.STG.U || d.opBase === ISA.Mem.ST.U ||
              d.opBase === ISA.Mem.STS.U || d.opBase === ISA.Mem.STS64.U
            val isShared = d.opBase === ISA.Mem.LDS.U || d.opBase === ISA.Mem.LDS64.U ||
              d.opBase === ISA.Mem.STS.U || d.opBase === ISA.Mem.STS64.U ||
              d.opBase === ISA.Mem.ATOMS.U
            val isConst = d.opBase === ISA.Mem.LDC.U
            val off32 = Mux(isAtomic, 0.U(32.W), imm32)
            val off64 = Mux(isAtomic, 0.U(64.W), d.imm.pad(64).asUInt)
            val badAlign = Wire(Vec(L, Bool()))
            for (l <- 0 until L) { badAlign(l) := false.B }
            for (l <- 0 until L) {
              val lo = srcVal(d.ra, d.raUni, l)
              val hi = srcVal(d.ra + 1.U, d.raUni, l)
              val addr64 = Cat(hi, lo) + off64
              val addr = Mux(isConst, launchReg.constAddr + imm32,
                Mux(isShared, lo + off32, addr64(c.addrBits - 1, 0)))
              memAddr(l) := addr
              if (c.useMmu) {
                // Keep the full 64-bit virtual address for translation. Shared
                // and constant accesses never reach the MMU, so their value
                // here is irrelevant (but defined to avoid a latch).
                memVaddr.get(l) := addr64
              }
              // Source words for a 64/128-bit store.  A 128-bit store reads
              // all four registers per lane; a 64-bit store honours rbUni.
              for (k <- 0 until 4) {
                val uni = Mux(isWide128, false.B,
                  if (k == 0) d.rbUni else Mux(isWide64, d.rbUni, false.B))
                // The index is truncated to five bits for narrow accesses,
                // where words 1..3 are don't-care; wide accesses are window
                // checked so the truncation never loses a real register.
                memStoreW(l)(k) := srcVal((d.rb +& k.U)(4, 0), uni, l)
              }
              // Narrow stores read their data combinationally from the
              // register file: `memStoreW` is a register, so reading it back
              // in the same decode would latch the previous instruction's
              // word.  Wide stores use the captured quad/pair above.
              memStore(l) := srcVal(d.rb, d.rbUni, l)
              memCmp(l) := srcVal(d.rc, false.B, l)
              badAlign(l) := execMask(l) && (
                (d.typ === ISA.TYP_U64.U && addr(2, 0) =/= 0.U) ||
                  (d.typ === ISA.TYP_128.U && addr(3, 0) =/= 0.U))
            }
            for (l <- 0 until L) { memExec(l) := execMask(l) }
            for (l <- 0 until L) { memServed(l) := false.B }
            when(badAlign.reduce(_ || _)) {
              val firstBad = PriorityEncoder(badAlign.asUInt)
              faultThis := true.B
              faultCodeThis := 2.U
              faultLaneThis := firstBad.pad(6)
              faultAddrThis := memAddr(firstBad).pad(64)
              faultAccessThis := Mux(isStore, 2.U, 1.U)
            }.otherwise {
              // Start the background access. The scoreboard marks this warp
              // (only this warp) not-ready until the response retires.
              memActive := true.B
              memWarp := w
              memPhase := 0.U
              memInst := instReg
              memBankCounted := false.B
              sbDispatch(w) := true.B
            }
            memOp := d.opBase
            memRd := d.rd
            memRdUni := d.rdUni
            memTyp := d.typ
            memIsShared := isShared
            memIsConst := isConst
            memAtomic := isAtomic
            memAtomicOp := d.imm.asUInt(2, 0)
            memAtomicSigned := d.typ(0)
            memLane := 0.U
            memWord := 0.U
            memBusy := false.B
            xlValid := false.B
            state := sIdle
            }
          }
        }.otherwise {
          faultThis := true.B
          faultCodeThis := 1.U
        }
      }
      is(ISA.CLS_TEX.U) {
        val isTex = d.opBase === ISA.Tex.TEX.U
        val isTxl = d.opBase === ISA.Tex.TXL.U
        val isTld = d.opBase === ISA.Tex.TLD.U
        val rdOk = d.rd <= 28.U && !d.rdUni
        // A TEX/TXL/TLD fault is an address-related load of the descriptor the
        // instruction names; record the descriptor address for the CU window.
        faultLaneThis := PriorityEncoder(execMask).pad(6)
        faultAddrThis := Cat(0.U((64 - c.addrBits).W),
          (launchReg.constAddr + bVal(d.rb).pad(c.addrBits)))
        faultAccessThis := 1.U
        when(!isTex && !isTxl && !isTld) {
          faultThis := true.B
          faultCodeThis := 1.U
        }.elsewhen(!rdOk) {
          faultThis := true.B
          faultCodeThis := 1.U
        }.elsewhen(execMask === 0.U) {
          pc(w) := nextPc
          state := sIdle
        }.elsewhen(c.useMmu.B) {
          // Increment 1 samples physical image addresses only. With the MMU
          // enabled the texture path would need its own translation port; fail
          // loudly instead of reading the wrong address space.
          faultThis := true.B
          faultCodeThis := 1.U
        }.elsewhen(texActive) {
          texBlocked(w) := true.B
          state := sIdle
        }.otherwise {
          val firstLane = PriorityEncoder(execMask)
          val descFirst = bVal(firstLane)
          val nonUniform = (0 until L).map(l =>
            execMask(l) && bVal(l) =/= descFirst).reduce(_ || _)
          when(nonUniform) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.otherwise {
            texActive := true.B
            texWarp := w
            texIssued := false.B
            sbDispatch(w) := true.B
            state := sTex
          }
        }
      }
      is(ISA.CLS_MMA.U) {
        if (c.useMMA) {
          // Register blocks: A ra..ra+7, B rb..rb+3, C rc..rc+3, D rd..rd+3.
          // Uniform operand bits are not defined for the warp fragment ABI.
          val blocksOk = d.ra <= (31 - MMA.A_BLOCK + 1).U &&
            d.rb <= (31 - MMA.B_BLOCK + 1).U &&
            d.rc <= (31 - MMA.D_BLOCK + 1).U &&
            d.rd <= (31 - MMA.D_BLOCK + 1).U &&
            !d.raUni && !d.rbUni && !d.rdUni
          // Both K=16 shapes share the fragment ABI; the unit selects the
          // INT8 or FP16 datapath from the opcode (docs/mma.md).
          val supportedOp = d.opBase === ISA.Mma.M16N8K16.U ||
            d.opBase === ISA.Mma.M16N8K16_F16.U
          when(!supportedOp) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.elsewhen(!blocksOk) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.otherwise {
            mmaStarted := false.B
            state := sMma
          }
        } else {
          faultThis := true.B
          faultCodeThis := 1.U
        }
      }
      is(ISA.CLS_SYS.U) { faultThis := true.B; faultCodeThis := 1.U }
    }
    }

    when(faultThis) {
      when(!faultReg) {
        faultPcReg := pc(w)
        faultLaneReg := faultLaneThis
        faultWarpReg := w.pad(4)
        faultAddrReg := faultAddrThis
        faultAccessReg := faultAccessThis
      }
      faultReg := true.B
      faultCodeReg := faultCodeThis
      // A kernel fault aborts the whole workgroup, as in the reference model;
      // no other warp may keep issuing or leave open mask-stack regions behind.
      for (wb <- 0 until W) {
        exited(wb) := exited(wb) | active(wb)
        active(wb) := 0.U
        maskDepth(wb) := 0.U
        fenceWait(wb) := false.B
        fenceReq(wb) := false.B
        fenceHold(wb) := 0.U
        fenceDoneFlag(wb) := false.B
      }
      state := sIdle
    }

    when(wrEn && !faultThis) {
      for (l <- 0 until L) {
        when(execMask(l)) {
          when(wrUniform) { uregs(w)(wrAddr(3, 0)) := wrData(l) }
            .otherwise { when(wrAddr =/= 0.U) { regs(w)(l.U)(wrAddr) := wrData(l) } }
        }
      }
      when(d.cls =/= ISA.CLS_MEM.U) {
        pc(w) := nextPc
        state := sIdle
      }
    }

    // PC advance for non-control, non-memory, non-branching instructions.
    // TEX/TLD advance in sTex when the TMU returns (or parks if it is busy);
    // advancing here would retire the instruction before sampling completes.
    when(!faultThis && d.cls =/= ISA.CLS_CTRL.U && d.cls =/= ISA.CLS_MEM.U &&
      d.cls =/= ISA.CLS_MMA.U && d.cls =/= ISA.CLS_TEX.U && !wrEn) {
      pc(w) := nextPc
      state := sIdle
    }
  }

  // G3.3 mask-stack path walk ------------------------------------------------
  // Entered when the current path arrives at its region boundary (BSYNC), or
  // loses its last lane. One stack entry is processed per cycle: resume a
  // pending continuation first (LIFO), otherwise pop a region and reconverge at
  // its BSYNC+8, or keep unwinding when every lane of the region exited. This
  // mirrors `_path_done` in the reference emulator (sw/aurora_asm/emu.py).
  when(state === sPath) {
    when(maskDepth(w) === 0.U) {
      active(w) := 0.U
      state := sIdle
    }.otherwise {
      val idx = (maskDepth(w) - 1.U)(2, 0)
      val pcnt = msPendCount(w)(idx)
      when(pcnt =/= 0.U) {
        val pi = (pcnt - 1.U)(4, 0)
        val contMask = msPendMask(w)(idx)(pi) & ~exited(w)
        msPendCount(w)(idx) := pcnt - 1.U
        when(contMask =/= 0.U) {
          active(w) := contMask
          pc(w) := msPendPc(w)(idx)(pi)
          state := sIdle
        }
      }.otherwise {
        val reconv = msSaved(w)(idx) & ~exited(w)
        when((reconv & ~msWait(w)(idx)) =/= 0.U) {
          // A lane of the region never reached the boundary: unbalanced CFG.
          when(!faultReg) {
            faultPcReg := pc(w)
            faultLaneReg := PriorityEncoder(active(w)).pad(6)
            faultWarpReg := w.pad(4)
            faultAddrReg := 0.U
            faultAccessReg := 0.U
          }
          faultReg := true.B
          faultCodeReg := 1.U
          for (wb <- 0 until W) {
            exited(wb) := exited(wb) | active(wb)
            active(wb) := 0.U
            maskDepth(wb) := 0.U
          }
          state := sIdle
        }.otherwise {
          maskDepth(w) := maskDepth(w) - 1.U
          when(reconv =/= 0.U) {
            active(w) := reconv
            pc(w) := msReconv(w)(idx) + 8.U
            state := sIdle
          }
        }
      }
    }
  }

  // Fence wait state ---------------------------------------------------------
  // A MEMBAR/FENCE is live from the cycle it decodes until its ordering point
  // is reached. CTA scope waits for the single-outstanding LSU and TEX unit to
  // drain and for this warp's scoreboard entry to clear; because every global
  // and shared access retires through that same path, prior shared-memory
  // operations are ordered at the shared-memory port as well. GPU/SYS scope
  // then requests the top-level L2 drain/writeback, waits for the matching L1D
  // invalidation, and only then releases the warp. The wait is bounded by the
  // L2 geometry (4096 lines/slots/MSHRs and one external writeback per dirty
  // line) and by the single-outstanding arbiter; there is no unbounded queue
  // or spin loop.

  // Texture execution state --------------------------------------------------
  // The TMU owns descriptor fetch, filtering and the cache. One warp
  // instruction is in flight; completion writes rd..rd+3 and advances PC.
  io.treq.valid := false.B
  io.treq.bits.tld := false.B
  io.treq.bits.txl := false.B
  io.treq.bits.descAddr := 0.U
  io.treq.bits.laneMask := 0.U
  for (l <- 0 until L) {
    io.treq.bits.u(l) := 0.U; io.treq.bits.v(l) := 0.U
    io.treq.bits.lod(l) := 0.U
  }
  io.tresp.ready := false.B
  when(state === sTex) {
    io.treq.valid := !texIssued
    io.treq.bits.tld := d.opBase === ISA.Tex.TLD.U
    io.treq.bits.txl := d.opBase === ISA.Tex.TXL.U
    io.treq.bits.descAddr := launchReg.constAddr + bVal(d.rb).pad(c.addrBits)
    io.treq.bits.laneMask := execMask
    for (l <- 0 until L) {
      io.treq.bits.u(l) := aVal(l)
      io.treq.bits.v(l) := srcVal((d.ra +& 1.U)(4, 0), d.raUni, l)
      io.treq.bits.lod(l) := srcVal((d.ra +& 2.U)(4, 0), d.raUni, l)
    }
    io.tresp.ready := true.B
    when(io.treq.fire) { texIssued := true.B }
    when(io.tresp.valid) {
      texActive := false.B
      texIssued := false.B
      sbComplete(texWarp) := true.B
      for (wb <- 0 until W) { texBlocked(wb) := false.B }
      when(io.tresp.bits.fault) {
        when(!faultReg) {
          faultPcReg := pc(texWarp)
          faultLaneReg := PriorityEncoder(execMask).pad(6)
          faultWarpReg := texWarp.pad(4)
          faultAddrReg := Cat(0.U((64 - c.addrBits).W),
            (launchReg.constAddr + bVal(d.rb).pad(c.addrBits)))
          faultAccessReg := 1.U
        }
        faultReg := true.B
        faultCodeReg := io.tresp.bits.faultCode
        for (wb <- 0 until W) {
          exited(wb) := exited(wb) | active(wb)
          active(wb) := 0.U
          maskDepth(wb) := 0.U
        }
        state := sIdle
      }.otherwise {
        for (l <- 0 until L) {
          when(execMask(l)) {
            when((d.rd +& 0.U)(4, 0) =/= 0.U) {
              regs(texWarp)(l.U)((d.rd +& 0.U)(4, 0)) := io.tresp.bits.r(l)
            }
            when((d.rd +& 1.U)(4, 0) =/= 0.U) {
              regs(texWarp)(l.U)((d.rd +& 1.U)(4, 0)) := io.tresp.bits.g(l)
            }
            when((d.rd +& 2.U)(4, 0) =/= 0.U) {
              regs(texWarp)(l.U)((d.rd +& 2.U)(4, 0)) := io.tresp.bits.b(l)
            }
            when((d.rd +& 3.U)(4, 0) =/= 0.U) {
              regs(texWarp)(l.U)((d.rd +& 3.U)(4, 0)) := io.tresp.bits.a(l)
            }
          }
        }
        pc(texWarp) := pc(texWarp) + 8.U
        state := sIdle
      }
    }
  }

  // MMA execution state ------------------------------------------------------
  // Two cycles: the first pulses start (the unit registers the fragments), the
  // second sees done and writes the 4-register D block back for every active
  // lane.  The whole warp advances PC together; there is no per-lane control.
  if (c.useMMA) {
    val u = mma.get
    when(state === sMma) {
      when(!mmaStarted) {
        u.io.start := true.B
        mmaStarted := true.B
      }.elsewhen(u.io.done) {
        for (l <- 0 until L) {
          when(execMask(l)) {
            for (k <- 0 until MMA.D_BLOCK) {
              when((d.rd +& k.U)(4, 0) =/= 0.U) {
                regs(w)(l)((d.rd +& k.U)(4, 0)) := u.io.d(l)(k)
              }
            }
          }
        }
        pc(w) := pc(w) + 8.U
        mmaStarted := false.B
        state := sIdle
      }
    }
  }

  val dbgStoreAddr = RegInit(0.U(c.addrBits.W))
  val dbgStoreData = RegInit(0.U(32.W))
  val dbgStoreInst = RegInit(0.U(64.W))
  when(io.dreq.valid && io.dreq.ready && io.dreq.bits.write) {
    // A coalesced line store reports the group leader's lane address/data so
    // the debug window keeps showing a lane-level store.
    val dbgLane = memLane(log2Ceil(L) - 1, 0)
    dbgStoreAddr := Mux(io.dreq.bits.line, memAddr(dbgLane), io.dreq.bits.addr)
    dbgStoreData := Mux(io.dreq.bits.line, memStore(dbgLane), io.dreq.bits.data)
    dbgStoreInst := memInst
  }
  io.dbg.storeAddr := dbgStoreAddr
  io.dbg.storeData := dbgStoreData
  io.dbg.storeInst := dbgStoreInst
  io.dbg.pcHist := pcHist
  io.dbg.instHist := instHist

  // Memory state machine -----------------------------------------------------
  //
  // A kernel fault (including a translated-fetch fault) freezes this FSM: no
  // new lane translation or memory request may issue after STATUS.FAULT.
  // The conservative coalescer (docs/03-memory-model.md §3.2) walks the active
  // lanes in order and, for each not-yet-served lane, forms the group of
  // remaining active lanes that share its 64-byte line. A group of two or more
  // 4-byte, 4-byte-aligned accesses is issued as one full-line L1D request;
  // every other case falls back to the original one-lane-per-request path,
  // which keeps the pre-coalescer RTL behaviour bit-identical.
  val memDone = WireDefault(false.B)
  when(memActive && !faultReg) {
    val mw = memWarp
    val lane = memLane
    val laneIdx = lane(log2Ceil(L) - 1, 0)
    val validLane = lane < L.U
    val addr = memAddr(laneIdx)
    val byteOff = addr(1, 0)
    val size = MuxLookup(memTyp, 4.U)(
      Seq(0.U -> 1.U, 1.U -> 1.U, 2.U -> 2.U, 3.U -> 2.U, 4.U -> 4.U,
        5.U -> 4.U, 6.U -> 8.U, 7.U -> 16.U)
    )
    val isStore = memOp === ISA.Mem.STG.U || memOp === ISA.Mem.ST.U ||
      memOp === ISA.Mem.STS.U || memOp === ISA.Mem.STS64.U
    val isAtomic = memAtomic
    val noReturn = memOp === ISA.Mem.RED.U
    val byteShift = byteOff * 8.U
    val maskBits = Mux(size === 1.U, "h1".U(4.W),
      Mux(size === 2.U, "h3".U(4.W), "hf".U(4.W)))
    val strb = (maskBits << byteOff)(3, 0)
    val storeData = (memStore(laneIdx) << byteShift)(31, 0)
    // 64/128-bit accesses are split into aligned 32-bit word transactions:
    // the lane is served once per word, `memWord` walking 0..words-1.
    val multiWord = size > 4.U
    val words = size >> 2
    val lastWord = memWord === (words - 1.U)
    val wordAddr = (addr + (memWord << 2.U))(c.addrBits - 1, 0)
    val wordStoreData = Mux(multiWord, memStoreW(laneIdx)(memWord), storeData)
    val wordStrb = Mux(multiWord, "hf".U(4.W), strb)

    def completeWord(idx: UInt, data: UInt): Unit = {
      when(multiWord) {
        memLdW(idx)(memWord) := data
        when(lastWord) {
          memServed(idx) := true.B
          memLane := Mux(memIsConst, L.U, lane + 1.U)
          memWord := 0.U
        }.otherwise {
          memWord := memWord + 1.U
        }
      }.otherwise {
        memLd(idx) := data
        if (c.coalesce) { memServed(idx) := true.B }
        memLane := Mux(memIsConst, L.U, lane + 1.U)
      }
      xlValid := false.B
    }

    // Active lanes of this instruction that no line request has covered yet and
    // that share the current lane's 64-byte line.
    val member = Wire(Vec(L, Bool()))
    if (c.coalesce) {
      for (l <- 0 until L) {
        member(l) := memExec(l) && !memServed(l) &&
          (memAddr(l)(c.addrBits - 1, 6) === addr(c.addrBits - 1, 6))
      }
    } else {
      for (l <- 0 until L) { member(l) := false.B }
    }

    // Group coalescing eligibility. Size is uniform for the instruction, but
    // alignment is per lane, so one unaligned member forces the group back to
    // the serialised path (the RTL has no byte-masked word loads).
    val lineGroup = if (c.coalesce) {
      val opOk = io.coalesceEn && !memIsShared && !memIsConst && !memAtomic &&
        (memTyp === ISA.TYP_U32.U || memTyp === ISA.TYP_S32.U)
      val aligned4 = (0 until L).map { l =>
        !member(l) || (memAddr(l)(1, 0) === 0.U)
      }.reduce(_ && _)
      // A masked line write cannot express "later lane wins" for two lanes
      // writing the same word, so v1 serialises such groups lane by lane.
      // Loads may share a word freely (every member reads the same data).
      val dupWord = (0 until L).map { l =>
        member(l) && (0 until l).map { m =>
          member(m) && (memAddr(m)(5, 2) === memAddr(l)(5, 2))
        }.reduceOption(_ || _).getOrElse(false.B)
      }.reduce(_ || _)
      val uniqueWords = !isStore || !dupWord
      opOk && (PopCount(member) > 1.U) && aligned4 && uniqueWords
    } else {
      false.B
    }

    // Full 512-bit data and 64-bit byte strobes of a coalesced line write.
    val (lineData, lineStrb) = if (c.coalesce) {
      val lineWords = Wire(Vec(c.dataBits / 32, UInt(32.W)))
      val lineStrbs = Wire(Vec(c.dataBits / 32, UInt(4.W)))
      for (w <- 0 until c.dataBits / 32) {
        lineWords(w) := 0.U
        lineStrbs(w) := 0.U
      }
      for (w <- 0 until c.dataBits / 32) {
        for (l <- 0 until L) {
          when(member(l) && (memAddr(l)(5, 2) === w.U)) {
            lineWords(w) := memStore(l)
            lineStrbs(w) := "hf".U(4.W)
          }
        }
      }
      (lineWords.asUInt, lineStrbs.asUInt)
    } else {
      (0.U(c.dataBits.W), 0.U((c.dataBits / 8).W))
    }

    io.dresp.ready := memBusy
    io.sresp.ready := memBusy

    when(memBusy) {
      when(memIsShared) {
        when(io.sresp.valid) {
          memBusy := false.B
          completeWord(laneIdx, io.sresp.bits.data)
        }
      }.otherwise {
        when(io.dresp.valid) {
          memBusy := false.B
          if (c.coalesce) {
            when(io.dresp.bits.line) {
              // One line covers every member lane: retire the whole group and
              // hand each lane the word at its own address offset.
              val fill = VecInit(Seq.tabulate(c.dataBits / 32) { i =>
                io.dresp.bits.lineData(32 * i + 31, 32 * i)
              })
              for (l <- 0 until L) {
                when(member(l)) {
                  memServed(l) := true.B
                  when(!isStore) { memLd(l) := fill(memAddr(l)(5, 2)) }
                }
              }
            }.otherwise {
              completeWord(laneIdx, io.dresp.bits.data)
            }
          } else {
            completeWord(laneIdx, io.dresp.bits.data)
          }
          xlValid := false.B
        }
      }
    }.elsewhen(!validLane) {
      // RED has no destination; ATOM/ATOMS return the old word in memLd.
      when(!isStore && !noReturn) {
        when(memTyp === ISA.TYP_128.U) {
          // Four destination registers per lane; writes to R0 are discarded.
          for (l <- 0 until L) {
            when(memExec(l)) {
              for (k <- 0 until 4) {
                val idx = (memRd +& k.U)(4, 0)
                val src = Mux(memIsConst, memLdW(0)(k), memLdW(l)(k))
                when(idx =/= 0.U) { regs(mw)(l.U)(idx) := src }
              }
            }
          }
        }.elsewhen(memTyp === ISA.TYP_U64.U) {
          // Even register pair per lane (window checked at decode).
          for (l <- 0 until L) {
            when(memExec(l)) {
              val lo = Mux(memIsConst, memLdW(0)(0), memLdW(l)(0))
              val hiSrc = Mux(memIsConst, memLdW(0)(1), memLdW(l)(1))
              when(memRd =/= 0.U) { regs(mw)(l.U)(memRd) := lo }
              val hi = (memRd +& 1.U)(4, 0)
              when(hi =/= 0.U) { regs(mw)(l.U)(hi) := hiSrc }
            }
          }
        }.otherwise {
          for (l <- 0 until L) {
            when(memExec(l) && memRd =/= 0.U) {
              val laddr = memAddr(l)
              val off = laddr(1, 0)
              val sh = off * 8.U
              val lsize = MuxLookup(memTyp, 4.U)(
                Seq(0.U -> 1.U, 1.U -> 1.U, 2.U -> 2.U, 3.U -> 2.U, 4.U -> 4.U, 5.U -> 4.U)
              )
              val raw = Mux(memIsConst, memLd(0), memLd(l)) >> sh
              val ext = Mux(lsize === 1.U,
                Mux(memTyp === ISA.TYP_S8.U, raw(7, 0).asSInt.pad(32).asUInt, raw(7, 0).pad(32)),
                Mux(lsize === 2.U,
                  Mux(memTyp === ISA.TYP_S16.U, raw(15, 0).asSInt.pad(32).asUInt, raw(15, 0).pad(32)),
                  raw))
              when(memRdUni) { uregs(mw)(memRd(3, 0)) := ext }
                .otherwise { regs(mw)(l.U)(memRd) := ext }
            }
          }
        }
      }
      pc(mw) := pc(mw) + 8.U
      memDone := true.B
    }.elsewhen(memIsConst) {
      io.dreq.valid := true.B
      io.dreq.bits.write := false.B
      io.dreq.bits.addr := wordAddr
      memBusy := true.B
    }.elsewhen(memExec(laneIdx) && !memServed(laneIdx)) {
      when(memIsShared) {
        io.sreq.valid := true.B
        io.sreq.bits.write := isStore
        io.sreq.bits.addr := wordAddr(14, 0)
        io.sreq.bits.data := wordStoreData
        io.sreq.bits.strb := wordStrb
        io.sreq.bits.atomic := isAtomic
        io.sreq.bits.atomicOp := memAtomicOp
        io.sreq.bits.atomicData := memStore(laneIdx)
        io.sreq.bits.atomicCmp := memCmp(laneIdx)
        io.sreq.bits.atomicSigned := memAtomicSigned
        when(io.sreq.ready) { memBusy := true.B; xlValid := false.B }
      }.otherwise {
        def issueGlobal(paddr: UInt): Unit = {
          io.dreq.valid := true.B
          io.dreq.bits.write := isStore
          io.dreq.bits.addr := (paddr + (memWord << 2.U))(c.addrBits - 1, 0)
          io.dreq.bits.data := wordStoreData
          io.dreq.bits.strb := wordStrb
          io.dreq.bits.atomic := isAtomic
          io.dreq.bits.atomicOp := memAtomicOp
          io.dreq.bits.atomicData := memStore(laneIdx)
          io.dreq.bits.atomicCmp := memCmp(laneIdx)
          io.dreq.bits.atomicSigned := memAtomicSigned
          when(io.dreq.ready) { memBusy := true.B; xlValid := false.B }
        }
        def issueGlobalLine(paddr: UInt): Unit = {
          io.dreq.valid := true.B
          io.dreq.bits.write := isStore
          io.dreq.bits.addr := Cat(paddr(c.addrBits - 1, 6), 0.U(6.W))
          io.dreq.bits.line := true.B
          io.dreq.bits.lineData := lineData
          io.dreq.bits.lineStrb := lineStrb
          io.dreq.bits.atomic := false.B
          when(io.dreq.ready) { memBusy := true.B; xlValid := false.B }
        }
        if (c.useMmu) {
          // The memory FSM stays live during translation, so issue/retry only
          // in the access phase. Re-asserting a translation request while the
          // MMU is busy would violate its single-outstanding contract.
          when(memPhase === 0.U) {
            when(!xlValid) {
              // Global lane access: translate the virtual address first. The
              // MMU accepts exactly one request; `memPhase` waits for the
              // response. A whole 64-byte line lies inside one 4 KiB page, so
              // translating the group leader covers every member.
              val req = io.mmuReq.get
              req.valid := true.B
              req.bits.vaddr := memVaddr.get(laneIdx)
              // Atomic RMW accesses need write permission even for a failed CAS.
              req.bits.write := isStore || isAtomic
              req.bits.exec := false.B
              req.bits.user := io.mmuUser.get
              when(req.ready) { memPhase := 1.U }
            }.otherwise {
              if (c.coalesce) {
                when(lineGroup) { issueGlobalLine(xlPaddr) }.otherwise { issueGlobal(xlPaddr) }
              } else {
                issueGlobal(xlPaddr)
              }
            }
          }
        } else {
          if (c.coalesce) {
            when(lineGroup) { issueGlobalLine(addr) }.otherwise { issueGlobal(addr) }
          } else {
            issueGlobal(addr)
          }
        }
      }
    }.otherwise {
      memLane := lane + 1.U
    }
  }

  // Translation state --------------------------------------------------------
  // One MMU response per global lane access. A fault maps to the ISA page fault
  // (code 3), retires every lane of the issuing warp and records the address and
  // access type for the per-CU `MMU_FAULT*` window.
  if (c.useMmu) {
    when(memActive && memPhase === 1.U && !faultReg) {
      val laneIdx = memLane(log2Ceil(L) - 1, 0)
      val isStore = memOp === ISA.Mem.STG.U || memOp === ISA.Mem.ST.U ||
        memOp === ISA.Mem.STS.U || memOp === ISA.Mem.STS64.U ||
        memOp === ISA.Mem.ATOM.U ||
        memOp === ISA.Mem.RED.U
      val resp = io.mmuResp.get
      resp.ready := true.B
      when(resp.valid) {
        when(resp.bits.fault) {
          faultReg := true.B
          faultCodeReg := 3.U
          when(!mmuFaultValid) {
            mmuFaultValid := true.B
            mmuFaultCode := resp.bits.faultCode
            mmuFaultAddr := memVaddr.get(laneIdx)
            mmuFaultWrite := isStore
            mmuFaultExec := false.B
          }
          when(!faultReg) {
            faultPcReg := pc(memWarp)
            faultLaneReg := memLane
            faultWarpReg := memWarp.pad(4)
            faultAddrReg := memVaddr.get(laneIdx)
            faultAccessReg := Mux(isStore, 2.U, 1.U)
          }
          for (wb <- 0 until W) {
            exited(wb) := exited(wb) | active(wb)
            active(wb) := 0.U
            maskDepth(wb) := 0.U
            memBlocked(wb) := false.B
          }
          xlValid := false.B
          for (l <- 0 until L) { memExec(l) := false.B }
          // A data fault also tears down a fetch that is in flight so a
          // fetched instruction cannot execute after STATUS.FAULT.
          ifPaddrValid.get := false.B
          memDone := true.B
          state := sIdle
        }.otherwise {
          xlPaddr := resp.bits.paddr
          xlValid := true.B
          memPhase := 0.U
        }
      }
    }
    // MMU_FLUSH clears the sticky fault record (the MMU itself clears its TLB
    // and page-walk cache from the same signal).
    when(io.mmuFlush.get) {
      mmuFaultValid := false.B
    }
  }

  // Retire the in-flight access: clear the owner bit, release parked warps and
  // mark the scoreboard entry complete.
  when(memDone) {
    memActive := false.B
    memPhase := 0.U
    memBankCounted := false.B
    sbComplete(memWarp) := true.B
    for (w <- 0 until W) { memBlocked(w) := false.B }
  }

  // Shared-memory bank probe: observe the warp address pattern once per
  // shared-memory instruction. The counters are updated in the perf block.
  bankProbe.io.valid := memActive && memIsShared && !memBankCounted
  bankProbe.io.write := memOp === ISA.Mem.STG.U || memOp === ISA.Mem.ST.U ||
    memOp === ISA.Mem.STS.U || memOp === ISA.Mem.STS64.U ||
    memOp === ISA.Mem.ATOMS.U
  bankProbe.io.sizeBytes := MuxLookup(memTyp, 4.U(5.W))(
    Seq(0.U -> 1.U(5.W), 1.U -> 1.U(5.W), 2.U -> 2.U(5.W), 3.U -> 2.U(5.W),
      4.U -> 4.U(5.W), 5.U -> 4.U(5.W), 6.U -> 8.U(5.W), 7.U -> 16.U(5.W)))
  bankProbe.io.laneMask := memExec.asUInt
  bankProbe.io.laneAddr := VecInit((0 until L).map { l =>
    memAddr(l)(log2Ceil(c.smemBytes) - 1, 0)
  })
  when(bankProbe.io.valid) { memBankCounted := true.B }

  io.dbg.pc := pc(0)
  io.dbg.state := state
  io.dbg.inst := instReg
  io.dbg.active := active(0)
  io.dbg.flags := Cat(0.U(5.W), fenceDbgSeen)
  io.dbg.gpr1 := regs(0)(0)(1)
  io.dbg.gpr2 := regs(0)(0)(2)
  io.dbg.gpr8 := regs(0)(0)(8)
  io.dbg.gpr10 := regs(0)(0)(10)
  io.dbg.retired := retired

  // Barrier release ----------------------------------------------------------
  val allArrived = VecInit((0 until W).map(wb =>
    barWait(wb) || barArrived(wb) ||
      (active(wb) === 0.U && maskDepth(wb) === 0.U)
  )).asUInt.andR
  when(allArrived && (barWait.asUInt.orR || barArrived.asUInt.orR)) {
    for (wb <- 0 until W) {
      barWait(wb) := false.B
      barArrived(wb) := false.B
    }
  }

  // Performance counters -----------------------------------------------------
  //
  // All counters are exact cycle counts taken from the same pipeline state that
  // gates issue, so `cyclesActive` is the number of cycles in which this CU had
  // a live workgroup and every cycle is classified into exactly one of
  // issue-slot / fetch / execute / memory / scheduler-bubble / barrier-bubble.
  //
  // The 64-entry PC table is a small tagged hotspot histogram: an executing
  // instruction either increments its exact PC's count or takes the next
  // round-robin slot. It is *not* a PMU sample: the counts are exact for the
  // PCs that remain resident, and eviction is approximate (documented in
  // docs/perf.md).
  val PerfPcEntries = 64
  val perfCyclesActive = RegInit(0.U(32.W))
  val perfWarpsActive = RegInit(0.U(32.W))
  val perfIssued = RegInit(0.U(32.W))
  val perfIssueSlots = RegInit(0.U(32.W))
  val perfSchedBubble = RegInit(0.U(32.W))
  val perfMemStall = RegInit(0.U(32.W))
  val perfBarStall = RegInit(0.U(32.W))
  val perfFetchStall = RegInit(0.U(32.W))
  val perfExecCycles = RegInit(0.U(32.W))
  val perfAluInsts = RegInit(0.U(32.W))
  val perfFpInsts = RegInit(0.U(32.W))
  val perfMemInsts = RegInit(0.U(32.W))
  val perfCtrlInsts = RegInit(0.U(32.W))
  val perfMiscInsts = RegInit(0.U(32.W))
  val perfMmaInsts = RegInit(0.U(32.W))
  val perfTexInsts = RegInit(0.U(32.W))
  val perfSysInsts = RegInit(0.U(32.W))
  val perfSmemBankConflicts = RegInit(0.U(32.W))
  val perfSmemBankAccesses = RegInit(0.U(32.W))
  val perfSmemBankCycles = RegInit(0.U(32.W))
  val perfSmemWarpAccesses = RegInit(0.U(32.W))
  val perfWarpIssued = RegInit(VecInit(Seq.fill(W)(0.U(32.W))))
  val perfPcTag = RegInit(VecInit(Seq.fill(PerfPcEntries)(0.U(32.W))))
  val perfPcCount = RegInit(VecInit(Seq.fill(PerfPcEntries)(0.U(16.W))))
  val perfPcRR = RegInit(0.U(6.W))

  val perfOn = started && !doneReg && !allZero
  // A parked memory decode is not an executed instruction; it is re-fetched
  // when the LSU frees, so counting it would double-count the instruction mix.
  val perfExec = perfOn && execValid
  val perfIssueFire = io.ireq.fire
  val activeWarps = PopCount(VecInit((0 until W).map(wb => active(wb) =/= 0.U)))

  when(io.perfClear) {
    perfCyclesActive := 0.U
    perfWarpsActive := 0.U
    perfIssued := 0.U
    perfIssueSlots := 0.U
    perfSchedBubble := 0.U
    perfMemStall := 0.U
    perfBarStall := 0.U
    perfFetchStall := 0.U
    perfExecCycles := 0.U
    perfAluInsts := 0.U
    perfFpInsts := 0.U
    perfMemInsts := 0.U
    perfCtrlInsts := 0.U
    perfMiscInsts := 0.U
    perfMmaInsts := 0.U
    perfTexInsts := 0.U
    perfSysInsts := 0.U
    perfSmemBankConflicts := 0.U
    perfSmemBankAccesses := 0.U
    perfSmemBankCycles := 0.U
    perfSmemWarpAccesses := 0.U
    for (i <- 0 until W) { perfWarpIssued(i) := 0.U }
    for (i <- 0 until PerfPcEntries) {
      perfPcTag(i) := 0.U
      perfPcCount(i) := 0.U
    }
    perfPcRR := 0.U
  }.otherwise {
    when(perfOn) {
      perfCyclesActive := perfCyclesActive + 1.U
      perfWarpsActive := perfWarpsActive + activeWarps
      when(state === sIdle && anyReady) {
        perfIssueSlots := perfIssueSlots + 1.U
      }
      when(perfIssueFire) {
        perfIssued := perfIssued + 1.U
        val issueWarp = if (c.useMmu) Mux(state === sFetch, curWarp, chosen)
          else chosen
        perfWarpIssued(issueWarp) := perfWarpIssued(issueWarp) + 1.U
      }
      when(state === sFetch || (if (c.useMmu) state === sIFXlate else false.B)) {
        perfFetchStall := perfFetchStall + 1.U
      }
      when(state === sExec || state === sMma) { perfExecCycles := perfExecCycles + 1.U }
      when(state === sIdle && !anyReady) {
        when(barWait.asUInt.orR) { perfBarStall := perfBarStall + 1.U }
          .elsewhen(sb.io.pending.asUInt.orR) {
            // Only the scoreboard-stalled warps are left: long-scoreboard.
            perfMemStall := perfMemStall + 1.U
          }.otherwise { perfSchedBubble := perfSchedBubble + 1.U }
      }
      // Shared-memory bank probe (G3.6): one observation per instruction.
      when(bankProbe.io.valid) {
        perfSmemBankConflicts := perfSmemBankConflicts + bankProbe.io.conflicts
        perfSmemBankAccesses := perfSmemBankAccesses + bankProbe.io.words
        perfSmemBankCycles := perfSmemBankCycles + bankProbe.io.bankCycles
        perfSmemWarpAccesses := perfSmemWarpAccesses + 1.U
      }
      when(perfExec) {
        switch(d.cls) {
          is(ISA.CLS_ALU.U) { perfAluInsts := perfAluInsts + 1.U }
          is(ISA.CLS_FP.U) { perfFpInsts := perfFpInsts + 1.U }
          is(ISA.CLS_MEM.U) { perfMemInsts := perfMemInsts + 1.U }
          is(ISA.CLS_CTRL.U) { perfCtrlInsts := perfCtrlInsts + 1.U }
          is(ISA.CLS_MISC.U) { perfMiscInsts := perfMiscInsts + 1.U }
          is(ISA.CLS_MMA.U) { perfMmaInsts := perfMmaInsts + 1.U }
          is(ISA.CLS_TEX.U) { perfTexInsts := perfTexInsts + 1.U }
          is(ISA.CLS_SYS.U) { perfSysInsts := perfSysInsts + 1.U }
        }
      }
    }
    when(perfExec) {
      val pcNow = pc(w)
      val pcHit = VecInit((0 until PerfPcEntries).map { i =>
        perfPcCount(i) =/= 0.U && perfPcTag(i) === pcNow
      })
      when(pcHit.asUInt.orR) {
        val hitIdx = PriorityEncoder(pcHit.asUInt)
        when(perfPcCount(hitIdx) =/= "hffff".U) {
          perfPcCount(hitIdx) := perfPcCount(hitIdx) + 1.U
        }
      }.otherwise {
        perfPcTag(perfPcRR) := pcNow
        perfPcCount(perfPcRR) := 1.U
        perfPcRR := Mux(perfPcRR === (PerfPcEntries - 1).U, 0.U, perfPcRR + 1.U)
      }
    }
  }

  io.perf.cyclesActive := perfCyclesActive
  io.perf.warpsActiveCycles := perfWarpsActive
  io.perf.issued := perfIssued
  io.perf.issueSlots := perfIssueSlots
  io.perf.schedBubble := perfSchedBubble
  io.perf.memStall := perfMemStall
  io.perf.barStall := perfBarStall
  io.perf.fetchStall := perfFetchStall
  io.perf.execCycles := perfExecCycles
  io.perf.aluInsts := perfAluInsts
  io.perf.fpInsts := perfFpInsts
  io.perf.memInsts := perfMemInsts
  io.perf.ctrlInsts := perfCtrlInsts
  io.perf.miscInsts := perfMiscInsts
  io.perf.mmaInsts := perfMmaInsts
  io.perf.texInsts := perfTexInsts
  io.perf.sysInsts := perfSysInsts
  io.perf.sbDispatches := sb.io.stats.dispatches
  io.perf.sbCompletes := sb.io.stats.completes
  io.perf.sbPendingCycles := sb.io.stats.pendingWarpCycles
  io.perf.sbMaxPending := sb.io.stats.maxPending
  io.perf.schedEligible := sched.io.stats.eligibleWarpCycles
  io.perf.schedGrants := sched.io.stats.grants
  io.perf.smemBankConflicts := perfSmemBankConflicts
  io.perf.smemBankAccesses := perfSmemBankAccesses
  io.perf.smemBankCycles := perfSmemBankCycles
  io.perf.smemWarpAccesses := perfSmemWarpAccesses
  io.perf.warpIssued := perfWarpIssued
  io.perf.pcTag := perfPcTag(io.perfPcIndex)
  io.perf.pcCount := perfPcCount(io.perfPcIndex).pad(32)
  io.perf.pcEntries := PopCount(VecInit(
    (0 until PerfPcEntries).map(i => perfPcCount(i) =/= 0.U))).pad(8)
}
