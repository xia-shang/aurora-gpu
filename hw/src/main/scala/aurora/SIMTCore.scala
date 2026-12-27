package aurora

import chisel3._
import chisel3.util._

/** Routing tag for one outstanding LSU request (G3.4).
  *
  * The request queues keep this tag beside the port payload so a response can
  * be returned to the owning slot/lane in issue order. `id` is a free-running
  * per-CU request sequence number used by assertions and debug only.
  */
class LsuReqMeta(val slots: Int, val warps: Int, val lanes: Int) extends Bundle {
  val slot = UInt(math.max(1, log2Ceil(slots)).W)
  val warp = UInt(math.max(1, log2Ceil(warps)).W)
  val lane = UInt(math.max(1, log2Ceil(lanes)).W)
  val id = UInt(16.W)
}

/** A 32-lane SIMT core: round-robin warp scheduling, in-order per-warp execution. */
class SimtCoreIO(c: AuroraConfig,
                 uniformPorts: Boolean = false,
                 externalBarrier: Boolean = false) extends Bundle {
  val launch = Flipped(Decoupled(new KernelLaunch(c)))
  /** A2f checkpoint spill/restore memory stream (64-byte lines). */
  val spill = new AuroraMemPort(c)
  /** A2f mid-workgroup checkpoint request and configuration. */
  val ckptReq = Input(Bool())
  val ckptSpillBase = Input(UInt(c.addrBits.W))
  val ckptSpillSize = Input(UInt(32.W))
  val ckptCtx = Input(UInt(4.W))
  val ckptBusy = Output(Bool())
  val ckptDone = Output(Bool())
  val ckptAccept = Output(Bool())
  val ckptFaultCode = Output(UInt(8.W))
  val ckptMetaWg = Output(UInt(32.W))
  val ckptMetaPc = Output(UInt(32.W))
  val ckptMetaActive = Output(UInt(32.W))
  val ckptMetaWarps = Output(UInt(4.W))
  val ckptMetaStateWords = Output(UInt(32.W))
  val ckptMetaSmemWords = Output(UInt(32.W))
  val ckptMetaBytes = Output(UInt(32.W))
  val ckptMetaCycles = Output(UInt(32.W))
  val ckptRestoreDone = Output(Bool())
  val ckptRestoreFault = Output(Bool())
  val ckptRestoreFaultCode = Output(UInt(8.W))
  val ckptRestoreBytes = Output(UInt(32.W))
  val ckptRestoreWg = Output(UInt(32.W))
  val ckptRestorePc = Output(UInt(32.W))
  val done = Output(Bool())
  val fault = Output(Bool())
  val faultCode = Output(UInt(8.W))
  // G7.6b precise first-fault record (sticky until the next launch).
  val faultPc = Output(UInt(32.W))
  val faultLane = Output(UInt(6.W))
  val faultWarp = Output(UInt(4.W))
  val faultAddr = Output(UInt(64.W))
  val faultAccess = Output(UInt(2.W))
  /** A3.2 opt-in scalar/uniform datapath and export-bus evidence/ports. */
  val scalarPerf = if (c.scalarOn) Some(Output(new ScalarCuCounters))
    else None
  val scalarExportReq =
    if (c.scalarOn) Some(Decoupled(new ScalarExportReq)) else None
  val scalarExportEnable =
    if (c.scalarOn) Some(Input(Bool())) else None
  val scalarClear = if (c.scalarOn) Some(Input(Bool())) else None
  /** A3.4a opt-in multi-scheduler shell per-scheduler counters. */
  val schedShellPerf =
    if (c.schedulers > 1) Some(Output(new SchedShellCuStats)) else None
  /** A3.4b opt-in extended 64-GPR/wave64 RF evidence (only when
    * `c.rfExtended`; default CU ABI unchanged). */
  val rfWavePerf =
    if (c.rfExtended) Some(Output(new RfWaveCuCounters)) else None

  val ireq = Decoupled(new ICacheReq(c))
  val iresp = Flipped(Decoupled(new ICacheResp))
  val dreq = Decoupled(new L1Req(c))
  val dresp = Flipped(Decoupled(new L1Resp(c)))
  /** Texture-unit request/response (one warp instruction in flight). */
  val treq = Decoupled(new TexReq(c))
  val tresp = Flipped(Decoupled(new TexResp(c)))
  /** G6.6s opt-in multi-slice texture request/response ports (only with
    * `c.tmuSlices > 1`); the legacy single ports above are tied off then. */
  val tmuReqVec =
    if (c.tmuSlices > 1) Some(Vec(c.tmuSlices, Decoupled(new TexReq(c))))
    else None
  val tmuRespVec =
    if (c.tmuSlices > 1) Some(Vec(c.tmuSlices, Flipped(Decoupled(new TexResp(c)))))
    else None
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
  /** G5.xd opt-in weak-memory slice: one-cycle local L1D visibility
    * invalidate for acquire operations and CTA-scope fences. Not a CU block
    * port (CU consumes it internally on the L1D flush input). */
  val weakLocalFlush = Output(Bool())

  val clockCount = Input(UInt(64.W))
  /** Runtime enable for the lane coalescer (host CSR `COALESCE_CTL`). Only
    * consulted when `c.coalesce` is true. */
  val coalesceEn = Input(Bool())
  /** G3.2/G3.1b opt-in banked RF/operand collector runtime enable and
    * evidence-clear pulse (host `RF_CTL`). Ignored by the default build. */
  val rfCollectorEn = Input(Bool())
  val rfClear = Input(Bool())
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
    // G3.2/G3.1b opt-in RF banking / operand-collector evidence.
    val rfReads = UInt(32.W)
    val rfUniformReads = UInt(32.W)
    val rfBankConflicts = UInt(32.W)
    val rfConflictCycles = UInt(32.W)
    val rfCollectCycles = UInt(32.W)
    val rfCollectorEntered = UInt(32.W)
    val rfCollectorIssued = UInt(32.W)
    val rfCollectorBypass = UInt(32.W)
    val rfCollectorStalls = UInt(32.W)
    val rfCollectorDiscards = UInt(32.W)
    val rfBankedWrites = UInt(32.W)
    val rfLastInfo = UInt(32.W)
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

  // A3.4c dedicated scalar/uniform scheduler request/response (only when
  // `uniformScheduler`; outer wrapper omits these ports).
  val uniformReq =
    if (uniformPorts) Some(Decoupled(new UniformOpReq)) else None
  val uniformResp =
    if (uniformPorts) Some(Flipped(Decoupled(new UniformOpResp))) else None
  // A3.4c cross-slice barrier and fault abort (only for inner physical
  // scheduler slices).
  val extBarWait = if (externalBarrier) Some(Output(Bool())) else None
  val extBarAck = if (externalBarrier) Some(Input(Bool())) else None
  val extAbort = if (externalBarrier) Some(Input(Bool())) else None
}

trait HasSimtCoreIO { def io: SimtCoreIO }

class SIMTCore(c: AuroraConfig, val warpBase: Int = 0,
               val externalBarrier: Boolean = false,
               val warpStride: Int = 1) extends Module
    with HasSimtCoreIO {
  require(warpBase >= 0 && warpStride >= 1,
    "SIMTCore warpBase/warpStride must be non-negative/positive")
  val io = IO(new SimtCoreIO(c, c.uniformScheduler, externalBarrier))

  /** Global warp index for local resident warp slot `w`. The default
    * single-slice profile folds to `w` with no added logic; physical
    * multi-scheduler slices use interleaved ownership (`slice = warp % N`). */
  def globalWarpOf(w: UInt): UInt = {
    val scaled = if (warpStride == 1) w else w * warpStride.U
    if (warpBase == 0) scaled else scaled +& warpBase.U
  }

  val W = c.warpsPerCU
  val L = c.lanes
  val GPR = c.gprs
  val GprBits = math.max(1, log2Ceil(GPR))
  val LaneBits = math.max(1, log2Ceil(L))
  val LaneCountBits = math.max(1, log2Ceil(L + 1))
  val RfExtended = c.rfExtended
  val Wave64On = c.rfWave64
  val LongOn = c.gprs > 32 || c.uniformScheduler
  val allOnes = ((BigInt(1) << L) - 1).U(L.W)

  // Architectural state ------------------------------------------------------
  val regs = RegInit(VecInit(Seq.fill(W)(
    VecInit(Seq.fill(L)(VecInit(Seq.fill(GPR)(0.U(32.W)))))
  )))
  val uregs = RegInit(VecInit(Seq.fill(W)(VecInit(Seq.fill(c.uregs)(0.U(32.W))))))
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
  /** High half and marker flag for the A3.4b v2-L 128-bit instruction form
    * (always zero/false for default 64-bit instructions and profiles). */
  val instHiReg = RegInit(0.U(64.W))
  val instIsLong = RegInit(false.B)
  val curWarp = Reg(UInt(math.max(1, log2Ceil(W)).W))

  // G3.2/G3.1b opt-in banked register file / operand collector. `ColOn` is a
  // compile-time switch: with the default `operandCollectorEntries=0` none of
  // the collector registers below are elaborated and the fetch/issue path is
  // byte-for-byte the legacy state machine.
  val ColEntries = c.operandCollectorEntries
  val ColOn = ColEntries > 0
  val ColRoles = 9
  val colEntryBits = math.max(1, log2Ceil(math.max(1, ColEntries)))
  val colWarpBits = math.max(1, log2Ceil(math.max(1, W)))
  val colEntries = if (ColOn) Some(RegInit(VecInit(Seq.fill(ColEntries)(
    0.U.asTypeOf(new RfCollectorEntry(L, ColRoles, colWarpBits, GprBits)))))) else None
  val colPfPending = if (ColOn) Some(RegInit(false.B)) else None
  val colPfWarp = if (ColOn) Some(RegInit(0.U(colWarpBits.W))) else None
  val colPfPc = if (ColOn) Some(RegInit(0.U(32.W))) else None
  val colPfEntry = if (ColOn) Some(RegInit(0.U(colEntryBits.W))) else None
  val colPfLo = if (ColOn) Some(RegInit(0.U(64.W))) else None
  val colPfNeedSecondReq = if (ColOn) Some(RegInit(false.B)) else None
  val colPfIsSecond = if (ColOn) Some(RegInit(false.B)) else None
  val fetchHiSent = if (LongOn) Some(RegInit(false.B)) else None
  val colExecActive = if (ColOn) Some(RegInit(false.B)) else None
  val colExecIdx = if (ColOn) Some(RegInit(0.U(colEntryBits.W))) else None
  // Role values selected from the executing collector entry (driven in the
  // opt-in fetch block and consumed by the execute/decode path below).
  val colRoleVal = if (ColOn) Some(Wire(Vec(ColRoles, Vec(L, UInt(32.W))))) else None
  val rfReadsCnt = RegInit(0.U(32.W))
  val rfUniformCnt = RegInit(0.U(32.W))
  val rfConflictCnt = RegInit(0.U(32.W))
  val rfConflictCyclesCnt = RegInit(0.U(32.W))
  val rfCollectCyclesCnt = RegInit(0.U(32.W))
  val rfEnteredCnt = RegInit(0.U(32.W))
  val rfIssuedCnt = RegInit(0.U(32.W))
  val rfBypassCnt = RegInit(0.U(32.W))
  val rfStallCnt = RegInit(0.U(32.W))
  val rfDiscardCnt = RegInit(0.U(32.W))
  val rfBankedWritesCnt = RegInit(0.U(32.W))
  val rfLastInfoReg = RegInit(0.U(32.W))
  // A3.4b optional extended-RF/wave64 evidence counters (only elaborated in
  // the opt-in profile; default hardware and ABI stay unchanged).
  val rfLongInstCnt = if (RfExtended) Some(RegInit(0.U(32.W))) else None
  val rfLongAluCnt = if (RfExtended) Some(RegInit(0.U(32.W))) else None
  val rfLongVecCnt = if (RfExtended) Some(RegInit(0.U(32.W))) else None
  val rfHighReadCnt = if (RfExtended) Some(RegInit(0.U(32.W))) else None
  val rfHighWriteCnt = if (RfExtended) Some(RegInit(0.U(32.W))) else None
  val rfVecGroupCnt = if (RfExtended) Some(RegInit(0.U(32.W))) else None
  val rfVecWbCyclesCnt = if (RfExtended) Some(RegInit(0.U(32.W))) else None
  val rfRejectCnt = if (RfExtended) Some(RegInit(0.U(32.W))) else None
  // A3.4b vector group write buffer (64 lanes x four 32-bit words) and
  // deterministic per-bank write-port schedule. Only elaborated for the
  // extended 64-GPR profile; default 32-GPR hardware is unchanged.
  val vecWbPendingOpt = if (LongOn) Some(RegInit(0.U(4.W))) else None
  val vecWbBaseOpt = if (LongOn) Some(RegInit(0.U(GprBits.W))) else None
  val vecWbMaskOpt = if (LongOn) Some(RegInit(0.U(L.W))) else None
  val vecWbWarpOpt =
    if (LongOn) Some(RegInit(0.U(math.max(1, log2Ceil(W)).W))) else None
  val vecWbNextPcOpt = if (LongOn) Some(RegInit(0.U(32.W))) else None
  val vecWbDataOpt = if (LongOn) Some(RegInit(VecInit(Seq.fill(L)(
    VecInit(Seq.fill(4)(0.U(32.W))))))) else None

  // A3.2 opt-in scalar/uniform datapath and export bus. None of these state
  // or control wires are elaborated in the default profile.
  val scalarOn = c.scalarExport || c.uniformScheduler
  val uniformDed = c.uniformScheduler
  val scalarInstsCnt = if (scalarOn) Some(RegInit(0.U(32.W))) else None
  val scalarReadsCnt = if (scalarOn) Some(RegInit(0.U(32.W))) else None
  val scalarExportsCnt = if (scalarOn) Some(RegInit(0.U(32.W))) else None
  val scalarStallsCnt = if (scalarOn) Some(RegInit(0.U(32.W))) else None
  val scalarRejectsCnt = if (scalarOn) Some(RegInit(0.U(32.W))) else None
  val scalarLastInfoReg = if (scalarOn) Some(RegInit(0.U(32.W))) else None
  val scalarReqValid = WireDefault(false.B)
  val scalarReqValue = WireDefault(0.U(32.W))
  val scalarReqTag = WireDefault(0.U(16.W))
  val scalarReqWarp = WireDefault(0.U(4.W))
  val scalarReqReady =
    if (scalarOn && !uniformDed) io.scalarExportReq.get.ready else false.B
  val scalarExportEnable =
    if (scalarOn) io.scalarExportEnable.get else false.B
  if (scalarOn && !uniformDed) {
    val req = io.scalarExportReq.get
    req.valid := scalarReqValid
    req.bits.value := scalarReqValue
    req.bits.tag := scalarReqTag
    req.bits.warp := scalarReqWarp
  } else if (scalarOn) {
    val req = io.scalarExportReq.get
    req.valid := false.B
    req.bits := 0.U.asTypeOf(req.bits)
  }
  val UniformBits = math.max(1, log2Ceil(c.uregs))
  val uniformReqValid = if (uniformDed) Some(WireDefault(false.B)) else None
  val uniformReqBits =
    if (uniformDed) Some(WireDefault(0.U.asTypeOf(new UniformOpReq))) else None
  if (uniformDed) {
    val ur = io.uniformReq.get
    ur.valid := uniformReqValid.get
    ur.bits := uniformReqBits.get
  }
  val scalarAluExec = WireDefault(false.B)
  val scalarAluReads = WireDefault(0.U(3.W))
  val scalarExportFire = WireDefault(false.B)
  val scalarExportHold = WireDefault(false.B)
  val scalarRejectEvent = WireDefault(false.B)
  val scalarLastEvent = WireDefault(false.B)
  val scalarLastKind = WireDefault(0.U(2.W))
  val scalarLastOp = WireDefault(0.U(5.W))
  val scalarLastAux = WireDefault(0.U(4.W))
  val scalarLastData = WireDefault(0.U(16.W))
  val uniformWarp = if (uniformDed) Some(RegInit(0.U(math.max(1, log2Ceil(W)).W))) else None
  val uniformRd = if (uniformDed) Some(RegInit(0.U(7.W))) else None
  val uniformNextPc = if (uniformDed) Some(RegInit(0.U(32.W))) else None
  val uniformIsExport = if (uniformDed) Some(RegInit(false.B)) else None

  // G3.1: per-warp scoreboard and ready-mask scheduler. The scoreboard is the
  // single source of truth for "this warp has an outstanding memory access";
  // the scheduler picks among the warps whose scoreboard bit is clear.
  val sb = Module(new WarpScoreboard(W))
  val sched = Module(new WarpSchedulerShell(W, c.schedulers,
    if (c.gto) WarpSchedPolicy.Gto else WarpSchedPolicy.RoundRobin))
  if (c.schedulers > 1) {
    val sc = io.schedShellPerf.get
    for (s <- 0 until 4) {
      if (s < c.schedulers) {
        sc.eligible(s) := sched.io.stats.perScheduler(s).eligible
        sc.grants(s) := sched.io.stats.perScheduler(s).grants
        sc.issues(s) := sched.io.stats.perScheduler(s).issues
        sc.stalls(s) := sched.io.stats.perScheduler(s).stalls
      } else {
        sc.eligible(s) := 0.U
        sc.grants(s) := 0.U
        sc.issues(s) := 0.U
        sc.stalls(s) := 0.U
      }
    }
  }
  sb.io.flush := io.launch.fire
  sb.io.perfClear := io.perfClear
  sched.io.perfClear := io.perfClear

  // G3.6: shared-memory bank probe. Purely observational; it runs once per
  // shared-memory instruction on the captured lane addresses.
  val bankProbe = Module(new SmemBankProbe(L, c.smemBanks, log2Ceil(c.smemBytes)))

  // G3.4: independent LSU memory-instruction slots. Each slot owns one warp
  // memory instruction from decode to retire: owner warp, opcode/width, the
  // captured per-lane addresses/data and the lane/word walk. A small in-order
  // request queue per port (below) decouples the slots from the single
  // L1D/shared-memory ports, so up to `NS` warps can have an access outstanding.
  // MMU translation and atomics keep the original single-outstanding contract,
  // so `useMmu` folds the LSU back to one slot.
  val NS = if (c.useMmu) 1 else c.lsuSlots
  val SlotIdxW = math.max(1, log2Ceil(NS))
  val reqQDepth = math.max(2, NS)

  val mValid = RegInit(VecInit(Seq.fill(NS)(false.B)))
  val mWarp = RegInit(VecInit(Seq.fill(NS)(0.U(math.max(1, log2Ceil(W)).W))))
  val mOp = RegInit(VecInit(Seq.fill(NS)(ISA.Mem.LDG.U(5.W))))
  val mRd = RegInit(VecInit(Seq.fill(NS)(0.U(GprBits.W))))
  val mRdUni = RegInit(VecInit(Seq.fill(NS)(false.B)))
  val mTyp = RegInit(VecInit(Seq.fill(NS)(0.U(3.W))))
  val mAddr = RegInit(VecInit(Seq.fill(NS)(
    VecInit(Seq.fill(L)(0.U(c.addrBits.W))))))
  val mStore = RegInit(VecInit(Seq.fill(NS)(
    VecInit(Seq.fill(L)(0.U(32.W))))))
  val mCmp = RegInit(VecInit(Seq.fill(NS)(
    VecInit(Seq.fill(L)(0.U(64.W))))))
  val mLd = RegInit(VecInit(Seq.fill(NS)(
    VecInit(Seq.fill(L)(0.U(32.W))))))
  val mExec = RegInit(VecInit(Seq.fill(NS)(
    VecInit(Seq.fill(L)(false.B)))))
  val mServed = RegInit(VecInit(Seq.fill(NS)(
    VecInit(Seq.fill(L)(false.B)))))
  val mLane = RegInit(VecInit(Seq.fill(NS)(0.U(LaneCountBits.W))))
  val mBusy = RegInit(VecInit(Seq.fill(NS)(false.B)))
  val mIsShared = RegInit(VecInit(Seq.fill(NS)(false.B)))
  val mIsConst = RegInit(VecInit(Seq.fill(NS)(false.B)))
  val mAtomic = RegInit(VecInit(Seq.fill(NS)(false.B)))
  val mAtomicOp = RegInit(VecInit(Seq.fill(NS)(0.U(3.W))))
  val mAtomicSigned = RegInit(VecInit(Seq.fill(NS)(false.B)))
  val mCachePolicy = RegInit(VecInit(Seq.fill(NS)(0.U(3.W))))
  val mWord = RegInit(VecInit(Seq.fill(NS)(0.U(2.W))))
  val mStoreW = RegInit(VecInit(Seq.fill(NS)(
    VecInit(Seq.fill(L)(VecInit(Seq.fill(4)(0.U(32.W))))))))
  val mLdW = RegInit(VecInit(Seq.fill(NS)(
    VecInit(Seq.fill(L)(VecInit(Seq.fill(4)(0.U(32.W))))))))
  val mInst = RegInit(VecInit(Seq.fill(NS)(0.U(64.W))))
  val mVaddr = RegInit(VecInit(Seq.fill(NS)(
    VecInit(Seq.fill(L)(0.U(64.W))))))
  val mPhase = RegInit(VecInit(Seq.fill(NS)(0.U(1.W))))
  val mXlValid = RegInit(VecInit(Seq.fill(NS)(false.B)))
  val mXlPaddr = RegInit(VecInit(Seq.fill(NS)(0.U(c.addrBits.W))))
  val mBankCounted = RegInit(VecInit(Seq.fill(NS)(false.B)))

  // G5.xd opt-in bounded weak-ordering/visibility slice state. None of these
  // registers (or helper state machines) are elaborated in the default build.
  val weakOn = c.weakMemory
  val WeakBufDepth = 2
  class WeakStoreEntry extends Bundle {
    val valid = Bool()
    val laneMask = UInt(L.W)
    val addr = Vec(L, UInt(c.addrBits.W))
    val data = Vec(L, UInt(32.W))
    val typ = UInt(3.W)
    val scope = UInt(2.W)
  }
  val weakBuf = if (weakOn) Some(RegInit(VecInit(Seq.fill(W)(
    VecInit(Seq.fill(WeakBufDepth)(0.U.asTypeOf(new WeakStoreEntry)))))))
    else None
  val weakDrainReq = if (weakOn) Some(RegInit(VecInit(Seq.fill(W)(false.B)))) else None
  val weakDrainActive = if (weakOn) Some(RegInit(false.B)) else None
  val weakDrainWarp = if (weakOn) Some(RegInit(0.U(math.max(1, log2Ceil(W)).W))) else None
  val weakDrainSlot = if (weakOn) Some(RegInit(0.U(SlotIdxW.W))) else None
  val weakSyncPending = if (weakOn) Some(RegInit(VecInit(Seq.fill(W)(false.B)))) else None
  val weakSyncReady = if (weakOn) Some(RegInit(VecInit(Seq.fill(W)(false.B)))) else None
  val weakSyncActive = if (weakOn) Some(RegInit(false.B)) else None
  val weakSyncWarp = if (weakOn) Some(RegInit(0.U(math.max(1, log2Ceil(W)).W))) else None
  val weakSyncHold = if (weakOn) Some(RegInit(0.U(3.W))) else None
  val weakFenceScope = if (weakOn) Some(RegInit(0.U(2.W))) else None
  val weakFenceOrder = if (weakOn) Some(RegInit(0.U(2.W))) else None
  val weakFencePhase = if (weakOn) Some(RegInit(0.U(2.W))) else None
  val weakFenceHold = if (weakOn) Some(RegInit(0.U(3.W))) else None
  val mDrain = if (weakOn) Some(RegInit(VecInit(Seq.fill(NS)(false.B)))) else None
  val weakDrainDonePulse = WireDefault(false.B)
  val weakLocalFlushWire = WireDefault(false.B)
  io.weakLocalFlush := weakLocalFlushWire
  // Bound the combined weak-control state into the generic memory admission
  // gate so drains/syncs cannot collide with a decoded memory allocation.
  val weakMemBusy = if (weakOn) {
    weakDrainReq.get.asUInt.orR || weakDrainActive.get ||
      weakSyncPending.get.asUInt.orR || weakSyncActive.get
  } else false.B
  val weakPendingAll = if (weakOn) {
    ((0 until W).map(w => weakBuf.get(w)(0).valid ||
      weakBuf.get(w)(1).valid).reduce(_ || _)) || weakDrainActive.get
  } else false.B

  // Warps parked because they decoded a memory instruction while no slot could
  // accept it. Cleared when any slot retires.
  val memBlocked = RegInit(VecInit(Seq.fill(W)(false.B)))
  // G6.6b: the texture unit is a second single-outstanding unit. A warp that
  // decodes TEX/TLD while it is busy is parked and re-fetched on completion.
  val texActive = RegInit(false.B)
  val texWarp = Reg(UInt(math.max(1, log2Ceil(W)).W))
  val texIssued = RegInit(false.B)
  val texBlocked = RegInit(VecInit(Seq.fill(W)(false.B)))
  // Descriptor-bank address captured from the uniform descriptor operand of
  // the in-flight TEX/TXL/TLD.  Indexing the operand vector by the descriptor
  // register number would accidentally read that lane's value (zero when the
  // register is outside the active lane mask), so latch the lane-selected
  // descriptor address when the instruction issues.
  val texDescAddr = RegInit(0.U(c.addrBits.W))

  // G6.6s opt-in bounded multi-slice requester contexts.  Up to four
  // requester slots per CU are assigned round-robin to texture instructions;
  // each slot owns one outstanding instruction until its tagged response
  // returns, and the metadata below routes responses, retires register
  // writeback and reports faults.
  val tmuSliceBits = math.max(1, log2Ceil(c.tmuSlices))
  val tmuBusyOpt =
    if (c.tmuSlices > 1)
      Some(RegInit(VecInit(Seq.fill(c.tmuSlices)(false.B))))
    else None
  val tmuNextSliceOpt =
    if (c.tmuSlices > 1) Some(RegInit(0.U(tmuSliceBits.W))) else None
  val tmuWarpOpt =
    if (c.tmuSlices > 1)
      Some(RegInit(VecInit(Seq.fill(c.tmuSlices)(0.U(math.max(1, log2Ceil(W)).W)))))
    else None
  val tmuRdOpt =
    if (c.tmuSlices > 1)
      Some(RegInit(VecInit(Seq.fill(c.tmuSlices)(0.U(5.W)))))
    else None
  val tmuMaskOpt =
    if (c.tmuSlices > 1)
      Some(RegInit(VecInit(Seq.fill(c.tmuSlices)(0.U(L.W)))))
    else None
  val tmuDescOpt =
    if (c.tmuSlices > 1)
      Some(RegInit(VecInit(Seq.fill(c.tmuSlices)(0.U(c.addrBits.W)))))
    else None
  val optTmuDispatch = WireDefault(false.B)
  val optTmuSlice = WireDefault(0.U(tmuSliceBits.W))
  val tmuBusyAny: Bool =
    if (c.tmuSlices > 1) tmuBusyOpt.get.asUInt.orR else texActive
  val tmuNoFree: Bool =
    if (c.tmuSlices > 1) tmuBusyOpt.get.asUInt.andR else false.B
  val tmuAllocSlice: UInt =
    if (c.tmuSlices > 1) {
      val rr = tmuNextSliceOpt.get
      val freeRot = VecInit((0 until c.tmuSlices).map { off =>
        val idx = (rr + off.U)(tmuSliceBits - 1, 0)
        !tmuBusyOpt.get(idx)
      })
      (rr + PriorityEncoder(freeRot.asUInt).pad(tmuSliceBits))(
        tmuSliceBits - 1, 0)
    } else 0.U(1.W)
  val texBusyForWarp: Bool =
    if (c.tmuSlices > 1) tmuNoFree else texActive

  // G4.3 in-flight fence state. A MEMBAR/FENCE has the whole LSU to itself
  // (all slots drained) and holds the generating warp live until the top-level
  // L2 flush + L1D invalidate handshake completes. The request is a short
  // pulse; the top's `gpuFenceAck` normally ends the wait, and a 16-bit timeout
  // is the bounded fail-safe. The PC is advanced when the fence starts, so the
  // retire releases the following instruction at the correct address without a
  // re-fetch race.
  val fenceActive = RegInit(false.B)
  val fenceWarp = Reg(UInt(math.max(1, log2Ceil(W)).W))
  val fenceReq = RegInit(VecInit(Seq.fill(W)(false.B)))
  val fenceHold = RegInit(VecInit(Seq.fill(W)(0.U(16.W))))
  // G4.3 post-mortem evidence, visible in `DBG_FLAGS[7:5]`: bit5 = a GPU/SYS
  // fence was decoded, bit6 = its top-level handshake request was asserted,
  // bit7 = an ack was observed. Sticky until the next launch.
  val fenceDbgSeen = RegInit(0.U(3.W))

  val sIdle :: sFetch :: sExec :: sMem :: sMma :: sXlate :: sPath :: sIFXlate :: sTex :: sFence :: sAluHi :: sAluIter :: sFetchHi :: sLongVecWb :: sUniformWait :: Nil = Enum(15)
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

  // ---------------------------------------------- A2f checkpoint state/FSM
  // Bounded mid-workgroup checkpoint layout in the context's spill window.
  // Every dword of architectural state is stored little-endian in the header
  // and fixed state region, followed by only the shared-memory words touched
  // by the workgroup (high-water bounded). Everything is written/read as
  // 64-byte lines through the real `spill` memory master joined to the top
  // arbiter/L2 path.
  val SmemTotalWords = c.smemBytes / 4
  val SmemWordBits = log2Ceil(SmemTotalWords + 1)
  val SmemAddrBits = log2Ceil(c.smemBytes)
  // Line-aligned state layout: every section occupies whole 64-byte lines so
  // the spill/restore engine emits/consumes one line per cycle without a giant
  // per-dword decode mux. GPRs are ordered per warp, per register index, with
  // L/16 lines of 16 lanes each; the mask-stack arrays use the same line
  // grouping (16 pending entries per line).
  val CkHeaderWords = 16
  val CkLaneLines = L / 16
  val CkWarpMetaWords = W * 4
  val CkWarpMetaLines = (CkWarpMetaWords + 15) / 16
  val CkPredWords = W * 8
  val CkPredLines = (CkPredWords + 15) / 16
  val CkURegWords = W * 16
  val CkURegLines = (CkURegWords + 15) / 16
  val CkGprLinesPerWarp = GPR * CkLaneLines
  val CkGprLines = W * CkGprLinesPerWarp
  val CkExitWords = W * L
  val CkExitLines = (CkExitWords + 15) / 16
  val CkStackWords = W * 8
  val CkStackLines = (CkStackWords + 15) / 16
  val CkPendHalves = PendDepth / 16
  val CkPendLines = W * 8 * CkPendHalves
  val LHeader = 0
  val LWarpMeta = LHeader + 1
  val LPred = LWarpMeta + CkWarpMetaLines
  val LUReg = LPred + CkPredLines
  val LGpr = LUReg + CkURegLines
  val LExit = LGpr + CkGprLines
  val LReconv = LExit + CkExitLines
  val LSaved = LReconv + CkStackLines
  val LWait = LSaved + CkStackLines
  val LPendCnt = LWait + CkStackLines
  val LPendMask = LPendCnt + CkStackLines
  val LPendPc = LPendMask + CkPendLines
  val CkStateLines = LPendPc + CkPendLines
  val CkStateWords = CkHeaderWords + CkWarpMetaWords + CkPredWords +
    CkURegWords + W * L * GPR + CkExitWords + CkStackWords * 4 +
    W * 8 * PendDepth * 2
  val CkStatePaddedWords = CkStateLines * 16
  val CkStateBytes = CkStatePaddedWords * 4
  val CkSmemOffsetBytes = CkStateLines * 64
  val CkMagic = "h41324631".U(32.W) // "A2F1" little-endian checkpoint magic
  val CkVersion = 1.U(32.W)
  val CkAllBytes = ((BigInt(1) << (c.dataBits / 8)) - 1).U((c.dataBits / 8).W)

  val cfIdle :: cfQuiesce :: cfCheck :: cfStateBuild :: cfStateWrite :: cfStateWait :: cfSmemReadReq :: cfSmemReadWait :: cfSmemWrite :: cfSmemWriteWait :: cfHalted :: cfRstHeaderReq :: cfRstHeaderWait :: cfRstLineReq :: cfRstLineWait :: cfRstCommit :: cfRstSmemLineReq :: cfRstSmemLineWait :: cfRstSmemCommit :: cfRstSmemWriteReq :: cfRstSmemWriteWait :: Nil = Enum(21)

  val ckptFsm = RegInit(cfIdle)
  val ckptActive = RegInit(false.B)
  val ckptHalted = RegInit(false.B)
  val ckptRestoreActive = RegInit(false.B)
  val ckptReqHandled = RegInit(false.B)
  val ckptBaseReg = RegInit(0.U(c.addrBits.W))
  val ckptSizeReg = RegInit(0.U(32.W))
  val ckptCtxReg = RegInit(0.U(4.W))
  val ckptSpillWgReg = RegInit(0.U(32.W))
  val ckptSpillPcReg = RegInit(0.U(32.W))
  val ckptSpillActiveReg = RegInit(0.U(32.W))
  val ckptSpillWarpsReg = RegInit(0.U(4.W))
  val ckptSpillBytesReg = RegInit(0.U(32.W))
  val ckptSpillCyclesReg = RegInit(0.U(32.W))
  val ckptSmemWordsReg = RegInit(0.U(SmemWordBits.W))
  val ckptCycleCnt = RegInit(0.U(32.W))
  val ckptLineIdx = RegInit(0.U(11.W))
  val ckptWordIdx = RegInit(0.U(16.W))
  val ckptWordInLine = RegInit(0.U(4.W))
  val ckptLineBuf = RegInit(VecInit(Seq.fill(16)(0.U(32.W))))
  val ckptDonePulse = RegInit(false.B)
  val ckptAcceptPulse = RegInit(false.B)
  val ckptFaultCodeReg = RegInit(0.U(8.W))
  val ckptRestoreDonePulse = RegInit(false.B)
  val ckptRestoreFaultPulse = RegInit(false.B)
  val ckptRestoreFaultCodeReg = RegInit(0.U(8.W))
  val ckptRestoreBytesReg = RegInit(0.U(32.W))
  val ckptRestoreWgReg = RegInit(0.U(32.W))
  val ckptRestorePcReg = RegInit(0.U(32.W))
  val ckptRestoreWordIdx = RegInit(0.U(18.W))
  val ckptRestoreLineIdx = RegInit(0.U(11.W))
  val ckptRestoreTotalWords = RegInit(0.U(18.W))
  val ckptRestoreSmemWords = RegInit(0.U(SmemWordBits.W))
  val ckptRestoreMemIssued = RegInit(false.B)
  val ckptRestoreWordInLine = RegInit(0.U(4.W))
  val smemHighWater = RegInit(0.U(SmemWordBits.W))
  val ckptSmemWordBase = CkStatePaddedWords.U(16.W)
  val ckptQuiesceLimit = 65535.U(32.W)
  val ckptSreqValid = WireDefault(false.B)
  val ckptSreqBits = WireDefault(0.U.asTypeOf(new SmemReq(c)))
  val ckptSreqReady = WireDefault(false.B)
  val ckptSspReady = WireDefault(true.B)
  val ckptSpillReqValid = WireDefault(false.B)
  val ckptSpillReqWrite = WireDefault(false.B)
  val ckptSpillReqAddr = WireDefault(0.U(c.addrBits.W))
  val ckptSpillReqStrb = WireDefault(0.U((c.dataBits / 8).W))
  val ckptSpillReqData = WireDefault(0.U(c.dataBits.W))
  val ckptSpillRespReady = WireDefault(false.B)
  val ckptFreeze = ckptActive || ckptHalted || ckptRestoreActive

  // MMU state (only elaborated with translation enabled): one translation is in
  // flight at a time, matching the per-lane serialised LSU. The per-slot
  // translation completion is held in `mXlValid`/`mXlPaddr` above.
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

  // Current LSU occupancy. `anySlotValid` is any live memory instruction;
  // `lsuBusy` also covers a live fence, which owns the whole LSU.
  val anySlotValid = mValid.asUInt.orR
  val lsuBusy = anySlotValid || fenceActive
  // Response owner state (a request leaves its queue when the port accepts it).
  // Declared here because the launch-done latch also waits for them to drain.
  val gInflight = RegInit(false.B)
  val sInflight = RegInit(false.B)

  // Launch -------------------------------------------------------------------
  io.launch.ready := !started || (state === sIdle && doneReg) ||
    (ckptHalted && state === sIdle)
  when(io.launch.fire) {
    launchReg := io.launch.bits
    started := true.B
    ckptDonePulse := false.B
    ckptAcceptPulse := false.B
    ckptRestoreDonePulse := false.B
    ckptRestoreFaultPulse := false.B
    ckptFaultCodeReg := 0.U
    ckptRestoreFaultCodeReg := 0.U
    ckptRestoreMemIssued := false.B
    ckptRestoreWordIdx := 0.U
    ckptRestoreLineIdx := 0.U
    ckptRestoreWordInLine := 0.U
    ckptRestoreSmemWords := 0.U
    ckptRestoreTotalWords := 0.U
    ckptWordIdx := 0.U
    ckptLineIdx := 0.U
    ckptWordInLine := 0.U
    ckptCycleCnt := 0.U
    when(io.launch.bits.checkpointRestore(0)) {
      ckptFsm := cfRstHeaderReq
      ckptActive := false.B
      ckptHalted := false.B
      ckptRestoreActive := true.B
      ckptRestoreBytesReg := 0.U
      ckptRestoreWgReg := io.launch.bits.wgId
      ckptRestorePcReg := io.launch.bits.codeAddr + io.launch.bits.entryPc
      ckptBaseReg := io.ckptSpillBase
      ckptSizeReg := io.ckptSpillSize
      ckptCtxReg := io.ckptCtx
      for (k <- 0 until 16) { ckptLineBuf(k) := 0.U }
    }.otherwise {
      ckptFsm := cfIdle
      ckptActive := false.B
      ckptHalted := false.B
      ckptRestoreActive := false.B
      ckptSmemWordsReg := 0.U
      smemHighWater := 0.U
      ckptBaseReg := io.ckptSpillBase
      ckptSizeReg := io.ckptSpillSize
      ckptCtxReg := io.ckptCtx
    }
    instIsLong := false.B
    instHiReg := 0.U
    if (LongOn) {
      fetchHiSent.get := false.B
      vecWbPendingOpt.get := 0.U
    }
    doneReg := false.B
    faultReg := false.B
    faultCodeReg := 0.U
    faultPcReg := 0.U
    faultLaneReg := 0.U
    faultWarpReg := 0.U
    faultAddrReg := 0.U
    faultAccessReg := 0.U
    mmuFaultValid := false.B
    mmuFaultExec := false.B
    if (c.useMmu) { ifPaddrValid.get := false.B }
    fenceActive := false.B
    for (s <- 0 until NS) {
      mValid(s) := false.B
      mBusy(s) := false.B
      mPhase(s) := 0.U
      mXlValid(s) := false.B
      mBankCounted(s) := false.B
      if (weakOn) { mDrain.get(s) := false.B }
    }
    if (weakOn) {
      for (w <- 0 until W) {
        for (d <- 0 until WeakBufDepth) {
          weakBuf.get(w)(d) := 0.U.asTypeOf(new WeakStoreEntry)
        }
        weakDrainReq.get(w) := false.B
        weakSyncPending.get(w) := false.B
        weakSyncReady.get(w) := false.B
      }
      weakDrainActive.get := false.B
      weakDrainWarp.get := 0.U
      weakDrainSlot.get := 0.U
      weakSyncActive.get := false.B
      weakSyncWarp.get := 0.U
      weakSyncHold.get := 0.U
      weakFencePhase.get := 0.U
      weakFenceHold.get := 0.U
    }
    texActive := false.B
    texIssued := false.B
    if (c.tmuSlices > 1) {
      tmuNextSliceOpt.get := 0.U
      for (s <- 0 until c.tmuSlices) {
        tmuBusyOpt.get(s) := false.B
        tmuWarpOpt.get(s) := 0.U
        tmuRdOpt.get(s) := 0.U
        tmuMaskOpt.get(s) := 0.U
        tmuDescOpt.get(s) := 0.U
      }
    }
    for (w <- 0 until W) {
      memBlocked(w) := false.B; texBlocked(w) := false.B
      fenceReq(w) := false.B; fenceHold(w) := 0.U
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
      val base = (warpBase + w * warpStride) * L
      val mask = VecInit((0 until L).map(l => (base + l).U < io.launch.bits.blockDim)).asUInt
      active(w) := mask
      for (p <- 0 until 8) { preds(w)(p) := allOnes }
      for (l <- 0 until L) {
        for (r <- 0 until GPR) { regs(w)(l)(r) := 0.U }
      }
      for (u <- 0 until c.uregs) { uregs(w)(u) := 0.U }
    }
  }

  val allZero = VecInit((0 until W).map(w => active(w) === 0.U)).asUInt.andR
  // A warp is finished only when it has no active path *and* no open
  // reconvergence region / in-flight path walk. `sPath` can show active=0 for a
  // cycle while it unwinds a region, so it must not trip the launch-done latch.
  val noOpenRegions = VecInit((0 until W).map(w => maskDepth(w) === 0.U)).asUInt.andR
  when(started && !doneReg && !io.launch.fire && !lsuBusy && !tmuBusyAny &&
    !gInflight && !sInflight && !ckptFreeze && !io.ckptReq &&
    !weakPendingAll &&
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
    started && !doneReg && !faultReg && !ckptFreeze && active(w) =/= 0.U &&
      !barWait(w) && sb.io.ready(w) && !memBlocked(w) && !texBlocked(w)
  })
  sched.io.enable :=
    (if (c.backgroundMemory) state === sIdle else state === sIdle && !lsuBusy)
  sched.io.ready := warpEligible.asUInt
  val chosen = sched.io.chosen
  val anyReady = sched.io.valid
  val colIssueEvent = WireDefault(false.B)
  val execColActive = if (ColOn) colExecActive.get && state === sExec else false.B

  // Instruction fetch --------------------------------------------------------
  // With `useMmu` and runtime translation enabled, the 32-bit virtual PC is
  // translated before the L1I request. The L1I is PA-indexed/tagged, so the
  // translated address is what reaches the cache; `pc`/`pcHist` stay virtual
  // for branches, `pc+8`, debug and the perf hotspot map.
  val ifTranslate = if (c.useMmu) io.mmuEnable.get else false.B

  if (ColOn) {
    // G3.2/G3.1b opt-in banked RF / operand collector. The default config has
    // ColEntries=0 so this whole branch is not elaborated; with the option on
    // (and useMmu=false by config validation) the fetch/issue path prefetches
    // the next ready warp during another warp's execute cycle, collects its
    // operand roles one-per-bank per cycle into the collector entry and
    // consumes ready entries directly into sExec. Fallback fetches walk the
    // legacy sIdle->sFetch->sExec states when no entry is ready. A collector
    // entry is only prefetched for a ready warp that is not currently
    // executing; its PC/active/predicate/mask state and registers therefore
    // stay stable until it is consumed, and the normal scoreboard prevents a
    // memory-pending warp from being a prefetch candidate. A stale entry
    // whose PC no longer matches is discarded. A runtime disable
    // (`RF_CTL.bit0=0`) uses the exact legacy fetch path.
    val es = colEntries.get
    val colWork = started && !doneReg && !faultReg && !ckptFreeze &&
      !io.launch.fire
    val colActive = colWork && io.rfCollectorEn

    def colIsMem(op: UInt): Bool =
      (op === ISA.Mem.LDG.U) || (op === ISA.Mem.STG.U) ||
        (op === ISA.Mem.LD.U) || (op === ISA.Mem.ST.U) ||
        (op === ISA.Mem.LDS.U) || (op === ISA.Mem.STS.U) ||
        (op === ISA.Mem.LDS64.U) || (op === ISA.Mem.STS64.U) ||
        (op === ISA.Mem.LDC.U) || (op === ISA.Mem.RED.U) ||
        (op === ISA.Mem.ATOM.U) || (op === ISA.Mem.ATOMS.U)

    def packLast(mask: UInt, cyc: UInt, conf: UInt, wp: UInt): UInt = {
      val c4 = Mux(cyc > 15.U, 15.U(4.W), cyc(3, 0))
      Cat(0.U(6.W), 1.U(1.W), wp.pad(4), conf(7, 0), c4, mask(8, 0))
    }

    // Clear collector state on a new launch, fault or completed grid. The
    // evidence counters themselves are free-running until PERF_CTL.clear or
    // RF_CTL clear (see the clear block after execution).
    when(io.launch.fire || faultReg || doneReg) {
      colPfPending.get := false.B
      colPfNeedSecondReq.get := false.B
      colPfIsSecond.get := false.B
      colPfLo.get := 0.U
      colExecActive.get := false.B
      for (e <- 0 until ColEntries) {
        es(e).state := RfCollectorState.Free.U
        es(e).needed := 0.U
        es(e).pending := 0.U
        es(e).instHi := 0.U
      }
    }

    // Release the entry used by the instruction leaving sExec.
    when(colExecActive.get && state =/= sExec) {
      colExecActive.get := false.B
      for (e <- 0 until ColEntries) {
        when(colExecIdx.get === e.U) {
          es(e).state := RfCollectorState.Free.U
          es(e).pending := 0.U
        }
      }
    }

    // Present the executing entry's captured operands to the decode path.
    for (r <- 0 until ColRoles) {
      for (l <- 0 until L) {
        colRoleVal.get(r)(l) := 0.U
        for (e <- 0 until ColEntries) {
          when(colExecIdx.get === e.U) {
            colRoleVal.get(r)(l) := es(e).cap(r)(l)
          }
        }
      }
    }

    // ---------- prefetch response decode and first bank batch ----------
    val pfd = Wire(new DecodedInst)
    val pfLoRaw = Mux(colPfIsSecond.get, colPfLo.get, io.iresp.bits.inst)
    val pfHiRaw = Mux(colPfIsSecond.get, io.iresp.bits.inst, 0.U(64.W))
    val pfLong = LongOn.B && RfLongInst.isLongWord(pfLoRaw)
    val lfd = Wire(new RfLongInst)
    lfd.decode(pfLoRaw, pfHiRaw)
    val lfdAlu = pfLong && lfd.cls === RfLongInst.CLS_ALU.U
    val lfdVec = pfLong && lfd.cls === RfLongInst.CLS_VECTOR.U
    val lfdVecB = lfdVec && lfd.op =/= RfLongInst.VEC_MOV.U
    val lfdMem = pfLong && lfd.cls === RfLongInst.CLS_MEM.U
    val lfdMemStore = lfdMem && lfd.op === RfLongInst.MEM_VST.U
    pfd.decode(pfLoRaw)
    val pfdMemOp = !pfLong && pfd.cls === ISA.CLS_MEM.U && colIsMem(pfd.opBase)
    val pfdWide128 = !pfLong && pfd.typ === ISA.TYP_128.U
    val pfdIsAlu = !pfLong && pfd.cls === ISA.CLS_ALU.U
    val pfdIsFp = !pfLong && pfd.cls === ISA.CLS_FP.U
    val pfdIsCtl = !pfLong && pfd.cls === ISA.CLS_CTRL.U
    val pfdIsMisc = !pfLong && pfd.cls === ISA.CLS_MISC.U
    val pfdIsMem = !pfLong && pfd.cls === ISA.CLS_MEM.U
    val pfdIsTex = !pfLong && pfd.cls === ISA.CLS_TEX.U
    val pfdIsMma = !pfLong && pfd.cls === ISA.CLS_MMA.U
    val pfdIsSys = !pfLong && pfd.cls === ISA.CLS_SYS.U
    val pfdIsStore = pfdIsMem && (pfd.opBase === ISA.Mem.STG.U ||
      pfd.opBase === ISA.Mem.ST.U || pfd.opBase === ISA.Mem.STS.U ||
      pfd.opBase === ISA.Mem.STS64.U)
    val pfdIsAtomic = pfdIsMem && (pfd.opBase === ISA.Mem.ATOM.U ||
      pfd.opBase === ISA.Mem.RED.U || pfd.opBase === ISA.Mem.ATOMS.U)
    val pfdAlu64 = pfdIsAlu && (pfd.opBase === ISA.Alu.IMAD_WIDE.U ||
      pfd.opBase === ISA.Alu.IADD64.U || pfd.opBase === ISA.Alu.ISUB64.U ||
      pfd.opBase === ISA.Alu.SETP_EQ64.U)
    val pfdAluC = pfdIsAlu && (pfd.opBase === ISA.Alu.IMAD.U ||
      pfd.opBase === ISA.Alu.SHF.U || pfd.opBase === ISA.Alu.LOP3.U)
    val pfdSysImm = pfdIsSys && pfd.opBase === ISA.Sys.WIDE64.U && pfd.rc(4)
    val pfdSysB = pfdIsSys && pfd.opBase =/= ISA.Sys.EXT64.U &&
      pfd.opBase =/= ISA.Sys.MOV64.U && !pfdSysImm
    val pfdSysB1 = pfdSysB && pfd.opBase =/= ISA.Sys.LEA64.U
    val pfdMiscA = pfdIsMisc && (pfd.opBase === ISA.Misc.MOV.U ||
      pfd.opBase === ISA.Misc.SHFL_IDX.U || pfd.opBase === ISA.Misc.SHFL_UP.U ||
      pfd.opBase === ISA.Misc.SHFL_DOWN.U ||
      pfd.opBase === ISA.Misc.SHFL_XOR.U ||
      pfd.opBase === ISA.Misc.PRMT.U || pfd.opBase === ISA.Misc.R2P.U ||
      pfd.opBase === ISA.Misc.MATCH_ANY.U || pfd.opBase === ISA.Misc.REDUX.U)
    val pfdMiscB = pfdIsMisc && (pfd.opBase === ISA.Misc.SHFL_IDX.U ||
      pfd.opBase === ISA.Misc.SHFL_UP.U ||
      pfd.opBase === ISA.Misc.SHFL_DOWN.U ||
      pfd.opBase === ISA.Misc.SHFL_XOR.U || pfd.opBase === ISA.Misc.PRMT.U)
    val pfdMiscC = pfdIsMisc && pfd.opBase === ISA.Misc.PRMT.U
    val pfdMemB = pfdIsMem && pfdMemOp && (pfdIsStore || pfdIsAtomic)
    val pfdMemB2 = pfdMemB && pfdIsStore && pfdWide128
    val pfdMemC = pfdIsAtomic && (pfd.opBase === ISA.Mem.ATOM.U ||
      pfd.opBase === ISA.Mem.ATOMS.U)
    val roleAddr = Wire(Vec(ColRoles, UInt(GprBits.W)))
    val roleUni = Wire(Vec(ColRoles, Bool()))
    val roleNeeded = Wire(Vec(ColRoles, Bool()))
    def aRole(base: UInt, off: Int): UInt =
      (base.pad(GprBits) +& off.U)(GprBits - 1, 0)
    // A3.4b v2-L role map: ALU uses roles 0/1 = ra/rb; vector uses roles
    // 0..3 = V(ra) and 4..7 = V(rb). v1 mapping is unchanged (roles 0/1 =
    // ra/ra+1, 2/3 = rb/rb+1, 4/5 = rc/rc+1, 6/7 = rb+2/3, 8 = EXIT rd).
    for (r <- 0 until ColRoles) {
      roleAddr(r) := 0.U
      roleUni(r) := false.B
      roleNeeded(r) := false.B
    }
    when(pfLong) {
      when(lfdAlu) {
        roleAddr(0) := lfd.ra(GprBits - 1, 0)
        roleNeeded(0) := lfd.op =/= RfLongInst.ALU_MOV_IMM.U
        roleAddr(1) := lfd.rb(GprBits - 1, 0)
        roleNeeded(1) := lfd.op =/= RfLongInst.ALU_MOV_IMM.U
      }.elsewhen(lfdVec) {
        for (k <- 0 until 4) {
          roleAddr(k) := (lfd.ra(GprBits - 1, 0) + k.U)(GprBits - 1, 0)
          roleNeeded(k) := true.B
          roleAddr(4 + k) := (lfd.rb(GprBits - 1, 0) + k.U)(GprBits - 1, 0)
          roleNeeded(4 + k) := lfdVecB
        }
      }.elsewhen(lfdMem) {
        // v2-L VLD/VST.128: roles 0/1 capture the 64-bit base pair; roles
        // 2/3/6/7 capture the four source-vector words for a store (the same
        // role slots the shared LSU path consumes when colExecActive).
        val memRaLong = lfd.ra(GprBits - 1, 0)
        val memRbLong = lfd.rb(GprBits - 1, 0)
        roleAddr(0) := memRaLong
        roleNeeded(0) := true.B
        roleAddr(1) := (memRaLong + 1.U)(GprBits - 1, 0)
        roleNeeded(1) := true.B
        roleAddr(2) := memRbLong
        roleNeeded(2) := lfdMemStore
        roleAddr(3) := (memRbLong + 1.U)(GprBits - 1, 0)
        roleNeeded(3) := lfdMemStore
        roleAddr(6) := (memRbLong + 2.U)(GprBits - 1, 0)
        roleNeeded(6) := lfdMemStore
        roleAddr(7) := (memRbLong + 3.U)(GprBits - 1, 0)
        roleNeeded(7) := lfdMemStore
      }
    }.otherwise {
      roleAddr(0) := pfd.ra.pad(GprBits)
      roleUni(0) := pfd.raUni
      roleNeeded(0) := pfdIsAlu || pfdIsFp || pfdIsSys ||
        (pfdIsCtl && pfd.opBase === ISA.Ctrl.JMP_IND.U) ||
        pfdMiscA || (pfdIsMem && pfdMemOp)
      roleAddr(1) := aRole(pfd.ra, 1)
      roleUni(1) := pfd.raUni
      roleNeeded(1) := pfdAlu64 ||
        (pfdIsSys && pfd.opBase =/= ISA.Sys.EXT64.U)
      roleAddr(2) := pfd.rb.pad(GprBits)
      roleUni(2) := pfd.rbUni
      roleNeeded(2) := pfdIsAlu || pfdIsFp ||
        (pfdIsSys && pfdSysB) ||
        pfdMiscB || (pfdIsMem && pfdMemB) ||
        pfdIsTex
      roleAddr(3) := aRole(pfd.rb, 1)
      roleUni(3) := pfd.rbUni
      roleNeeded(3) := pfdAlu64 || (pfdIsSys && pfdSysB1) ||
        (pfdIsMem && pfdMemB)
      roleAddr(4) := pfd.rc.pad(GprBits)
      roleUni(4) := false.B
      roleNeeded(4) := pfdAluC || pfdIsFp || pfdMiscC ||
        (pfdIsMem && pfdMemC)
      roleAddr(5) := aRole(pfd.rc, 1)
      roleUni(5) := false.B
      roleNeeded(5) := (pfdIsAlu && pfd.opBase === ISA.Alu.IMAD_WIDE.U) ||
        (pfdIsMem && pfdMemC)
      roleAddr(6) := aRole(pfd.rb, 2)
      roleUni(6) := Mux(pfdWide128, pfd.rbUni, false.B)
      roleNeeded(6) := pfdMemB2
      roleAddr(7) := aRole(pfd.rb, 3)
      roleUni(7) := Mux(pfdWide128, pfd.rbUni, false.B)
      roleNeeded(7) := pfdMemB2
      val pfdIsExit = pfdIsCtl && pfd.opBase === ISA.Ctrl.EXIT.U
      roleAddr(8) := pfd.rd.pad(GprBits); roleUni(8) := false.B
      roleNeeded(8) := pfdIsExit
    }

    val respPending = Wire(Vec(ColRoles, Bool()))
    val respBanked = Wire(Vec(ColRoles, Bool()))
    for (r <- 0 until ColRoles) {
      respPending(r) := colPfPending.get && roleNeeded(r)
      respBanked(r) := respPending(r) && !roleUni(r) && roleAddr(r) =/= 0.U
    }
    val respSched = Module(new RfBankReadScheduler(ColRoles, c.rfBanks, GprBits))
    respSched.io.pending := respPending
    respSched.io.addr := roleAddr
    respSched.io.banked := respBanked
    val pfRawFire = colWork && colPfPending.get &&
      !colPfNeedSecondReq.get && io.iresp.valid
    val pfLongFirst = LongOn.B && pfRawFire && !colPfIsSecond.get &&
      RfLongInst.isLongWord(io.iresp.bits.inst)
    val pfRespFire = pfRawFire && !pfLongFirst
    val respLost = PopCount(VecInit((0 until ColRoles).map(r =>
      respPending(r) && respBanked(r) && !respSched.io.grant(r)))).pad(8)
    val respReads = PopCount(VecInit((0 until ColRoles).map(r =>
      respPending(r) && respBanked(r) && respSched.io.grant(r)))).pad(32)
    val respUniform = PopCount(VecInit((0 until ColRoles).map(r =>
      respPending(r) && !respBanked(r) && respSched.io.grant(r)))).pad(32)
    val respNeeded = VecInit((0 until ColRoles).map(r =>
      Mux(respSched.io.grant(r), false.B, roleNeeded(r)))).asUInt
    // Fast path: when the response arrives while the scheduler is idle on
    // this exact warp/PC and the first bank batch already completed all
    // collected roles, consume it directly into sExec (no extra Ready cycle).
    val readyEntryForChosen = (0 until ColEntries).map(e =>
      es(e).state === RfCollectorState.Ready.U &&
        es(e).warp === chosen && es(e).pc === pc(chosen) &&
        warpEligible(chosen)).reduce(_ || _)
    val respDirect = colActive && state === sIdle && anyReady &&
      !readyEntryForChosen && chosen === colPfWarp.get &&
      pc(chosen) === colPfPc.get && respSched.io.done

    when(pfLongFirst) {
      // First 64-bit half of a v2-L instruction: issue the second fetch at
      // PC+8 before decoding/collecting roles. Keep the entry in Fetch and
      // colPfPending asserted until the second response arrives.
      colPfLo.get := io.iresp.bits.inst
      colPfNeedSecondReq.get := true.B
    }
    when(pfRespFire) {
      colPfPending.get := false.B
      colPfNeedSecondReq.get := false.B
      colPfIsSecond.get := false.B
      for (ei <- 0 until ColEntries) {
        when(colPfEntry.get === ei.U) {
          es(ei).state := Mux(respDirect, RfCollectorState.Exec.U,
            Mux(respSched.io.done,
              RfCollectorState.Ready.U, RfCollectorState.Collect.U))
          es(ei).warp := colPfWarp.get
          es(ei).pc := colPfPc.get
          es(ei).inst := pfLoRaw
          es(ei).instHi := pfHiRaw
          es(ei).needed := roleNeeded.asUInt
          es(ei).pending := respNeeded
          es(ei).cycles := 1.U
          es(ei).conflicts := respLost
          for (r <- 0 until ColRoles) {
            es(ei).addr(r) := roleAddr(r)
            es(ei).uni(r) := roleUni(r)
            for (l <- 0 until L) {
              val value = Mux(roleUni(r),
                uregs(colPfWarp.get)(roleAddr(r)(3, 0)),
                Mux(roleAddr(r) === 0.U, 0.U(32.W),
                  regs(colPfWarp.get)(l.U)(roleAddr(r))))
              es(ei).cap(r)(l) := Mux(
                roleNeeded(r) && respSched.io.grant(r), value, 0.U(32.W))
            }
            if (RfExtended) {
              when(roleNeeded(r) && respSched.io.grant(r) && !roleUni(r) &&
                   roleAddr(r) >= 32.U) {
                rfHighReadCnt.get := rfHighReadCnt.get + L.U
              }
            }
          }
          when(respSched.io.done) {
            rfLastInfoReg := packLast(roleNeeded.asUInt, 1.U, respLost,
              colPfWarp.get.asUInt)
          }
        }
      }
      when(respDirect) {
        instReg := pfLoRaw
        instHiReg := pfHiRaw
        instIsLong := pfLong
        curWarp := chosen
        colExecActive.get := true.B
        colExecIdx.get := colPfEntry.get
        state := sExec
        colIssueEvent := true.B
        rfIssuedCnt := rfIssuedCnt + 1.U
      }
    }

    // ---------- collection service for entries still pending ----------
    val svcVec = VecInit((0 until ColEntries).map(e =>
      es(e).state === RfCollectorState.Collect.U &&
        es(e).pending =/= 0.U))
    val svcAny = svcVec.asUInt.orR
    val svcIdx = PriorityEncoder(svcVec).pad(colEntryBits)
    val svcPending = Wire(Vec(ColRoles, Bool()))
    val svcAddr = Wire(Vec(ColRoles, UInt(GprBits.W)))
    val svcUni = Wire(Vec(ColRoles, Bool()))
    val svcBanked = Wire(Vec(ColRoles, Bool()))
    for (r <- 0 until ColRoles) {
      svcPending(r) := false.B
      svcAddr(r) := 0.U
      svcUni(r) := false.B
      for (e <- 0 until ColEntries) {
        when(svcAny && svcIdx === e.U) {
          svcPending(r) := es(e).pending(r)
          svcAddr(r) := es(e).addr(r)
          svcUni(r) := es(e).uni(r)
        }
      }
      svcBanked(r) := svcPending(r) && !svcUni(r) && svcAddr(r) =/= 0.U
    }
    val colSched = Module(new RfBankReadScheduler(ColRoles, c.rfBanks, GprBits))
    colSched.io.pending := svcPending
    colSched.io.addr := svcAddr
    colSched.io.banked := svcBanked
    val svcLost = PopCount(VecInit((0 until ColRoles).map(r =>
      svcPending(r) && svcBanked(r) && !colSched.io.grant(r)))).pad(8)
    val svcReads = PopCount(VecInit((0 until ColRoles).map(r =>
      svcPending(r) && svcBanked(r) && colSched.io.grant(r)))).pad(32)
    val svcUniform = PopCount(VecInit((0 until ColRoles).map(r =>
      svcPending(r) && !svcBanked(r) && colSched.io.grant(r)))).pad(32)

    when(svcAny) {
      for (e <- 0 until ColEntries) {
        when(svcIdx === e.U) {
          for (r <- 0 until ColRoles) {
            for (l <- 0 until L) {
              when(colSched.io.grant(r)) {
                val value = Mux(svcUni(r),
                  uregs(es(e).warp)(svcAddr(r)(3, 0)),
                  Mux(svcAddr(r) === 0.U, 0.U(32.W),
                    regs(es(e).warp)(l.U)(svcAddr(r))))
                es(e).cap(r)(l) := value
              }
            }
            if (RfExtended) {
              when(colSched.io.grant(r) && !svcUni(r) &&
                   svcAddr(r) >= 32.U) {
                rfHighReadCnt.get := rfHighReadCnt.get + L.U
              }
            }
          }
          val np = Wire(Vec(ColRoles, Bool()))
          for (r <- 0 until ColRoles) {
            np(r) := es(e).pending(r) && !colSched.io.grant(r)
          }
          val npAny = np.asUInt.orR
          es(e).pending := np.asUInt
          es(e).cycles := es(e).cycles + 1.U
          es(e).conflicts := es(e).conflicts + svcLost
          val svcDirect = colActive && state === sIdle && anyReady &&
            !readyEntryForChosen && chosen === es(e).warp &&
            pc(chosen) === es(e).pc && warpEligible(chosen)
          when(!npAny) {
            es(e).state := Mux(svcDirect, RfCollectorState.Exec.U,
              RfCollectorState.Ready.U)
            rfLastInfoReg := packLast(es(e).needed, es(e).cycles + 1.U,
              es(e).conflicts + svcLost, es(e).warp.asUInt)
            when(svcDirect) {
              instReg := es(e).inst
              instHiReg := es(e).instHi
              instIsLong := LongOn.B && RfLongInst.isLongWord(es(e).inst)
              curWarp := chosen
              colExecActive.get := true.B
              colExecIdx.get := svcIdx
              state := sExec
              colIssueEvent := true.B
              rfIssuedCnt := rfIssuedCnt + 1.U
            }
          }
        }
      }
    }

    // ---------- stall/discard and ready-entry match ----------
    val readyVec = VecInit((0 until ColEntries).map(e =>
      es(e).state === RfCollectorState.Ready.U &&
        es(e).warp === chosen && es(e).pc === pc(chosen) &&
        warpEligible(chosen)))
    val readyMatch = readyVec.asUInt.orR
    val readyIdx = PriorityEncoder(readyVec).pad(colEntryBits)
    val collectVec = VecInit((0 until ColEntries).map(e =>
      es(e).state === RfCollectorState.Collect.U &&
        es(e).warp === chosen && es(e).pc === pc(chosen)))
    val collectMatch = collectVec.asUInt.orR

    val staleVec = VecInit((0 until ColEntries).map(e =>
      (es(e).state === RfCollectorState.Ready.U ||
        es(e).state === RfCollectorState.Collect.U) &&
        es(e).pc =/= pc(es(e).warp)))
    when(colWork && staleVec.asUInt.orR) {
      for (e <- 0 until ColEntries) {
        when(staleVec(e)) {
          es(e).state := RfCollectorState.Free.U
          es(e).pending := 0.U
        }
      }
      val staleCount = if (ColEntries == 1) staleVec(0).asUInt
        else PopCount(staleVec)
      rfDiscardCnt := rfDiscardCnt + staleCount.pad(32)
    }

    // ---------- prefetch candidate and issue ----------
    val prefReadyVec = Wire(Vec(W, Bool()))
    for (wi <- 0 until W) {
      prefReadyVec(wi) := warpEligible(wi) &&
        !(state === sExec && curWarp === wi.U)
    }
    val prefReadyMask = prefReadyVec.asUInt
    val prefAny = prefReadyMask.orR
    val prefCand = Mux(prefReadyVec(chosen), chosen,
      PriorityEncoder(prefReadyMask).pad(math.max(1, log2Ceil(W))))
    val freeVec = VecInit((0 until ColEntries).map(e =>
      es(e).state === RfCollectorState.Free.U))
    val freeAny = freeVec.asUInt.orR
    val freeIdx = PriorityEncoder(freeVec).pad(colEntryBits)
    val dupEntry = (0 until ColEntries).map(e =>
      es(e).state =/= RfCollectorState.Free.U &&
        es(e).warp === prefCand && es(e).pc === pc(prefCand)).reduce(_ || _)
    val prefWant = colActive && state === sExec && !colPfPending.get &&
      prefAny && freeAny && !dupEntry
    val normalWant = state === sIdle && anyReady &&
      (!colActive || (!colPfPending.get && !readyMatch && !collectMatch))

    val colLongSecondReq = ColOn.B && colWork && colPfPending.get &&
      colPfNeedSecondReq.get
    val fetchHiReq = if (LongOn) state === sFetchHi && !fetchHiSent.get
      else false.B
    val ireqPrefetch = colActive && state === sExec && prefWant &&
      !colPfNeedSecondReq.get
    io.ireq.valid := Mux(colLongSecondReq, true.B,
      Mux(fetchHiReq, true.B, Mux(ireqPrefetch, true.B, normalWant)))
    io.ireq.bits.pc := Mux(colLongSecondReq,
      (if (ColOn) colPfPc.get else 0.U) + 8.U,
      Mux(fetchHiReq, pc(curWarp) + 8.U,
        Mux(ireqPrefetch, pc(prefCand), pc(chosen))))
    io.ireq.bits.paddr := Cat(0.U((c.addrBits - 32).W), io.ireq.bits.pc)

    val consume = colActive && state === sIdle && anyReady && readyMatch
    val normalFire = normalWant && io.ireq.fire
    sched.io.fire := colIssueEvent

    when(consume) {
      val consumeInst = WireDefault(0.U(64.W))
      val consumeInstHi = WireDefault(0.U(64.W))
      val consumeIsLong = WireDefault(false.B)
      for (e <- 0 until ColEntries) {
        when(readyIdx === e.U) {
          consumeInst := es(e).inst
          consumeInstHi := es(e).instHi
          consumeIsLong := LongOn.B && RfLongInst.isLongWord(es(e).inst)
          es(e).state := RfCollectorState.Exec.U
        }
      }
      instReg := consumeInst
      instHiReg := consumeInstHi
      instIsLong := consumeIsLong
      curWarp := chosen
      colExecActive.get := true.B
      colExecIdx.get := readyIdx
      state := sExec
      colIssueEvent := true.B
      rfIssuedCnt := rfIssuedCnt + 1.U
    }

    when(io.ireq.fire) {
      when(colLongSecondReq) {
        colPfNeedSecondReq.get := false.B
        colPfIsSecond.get := true.B
      }.elsewhen(fetchHiReq) {
        if (LongOn) { fetchHiSent.get := true.B }
      }.elsewhen(ireqPrefetch) {
        colPfPending.get := true.B
        colPfWarp.get := prefCand
        colPfPc.get := pc(prefCand)
        colPfEntry.get := freeIdx
        colPfLo.get := 0.U
        colPfNeedSecondReq.get := false.B
        colPfIsSecond.get := false.B
        for (e <- 0 until ColEntries) {
          when(freeIdx === e.U) {
            es(e).state := RfCollectorState.Fetch.U
            es(e).warp := prefCand
            es(e).pc := pc(prefCand)
            es(e).inst := 0.U
            es(e).instHi := 0.U
            es(e).needed := 0.U
            es(e).pending := 0.U
          }
        }
      }.otherwise {
        when(normalFire) {
          curWarp := chosen
          state := sFetch
          colIssueEvent := true.B
          rfBypassCnt := rfBypassCnt + 1.U
        }
      }
    }

    when(colActive && state === sIdle && anyReady && !readyMatch &&
      (colPfPending.get || collectMatch)) {
      rfStallCnt := rfStallCnt + 1.U
    }

    // ---------- response handshake and counter updates ----------
    io.iresp.ready := (colPfPending.get && !colPfNeedSecondReq.get) ||
      state === sFetch ||
      (if (LongOn) state === sFetchHi && fetchHiSent.get else false.B)
    when(!colPfPending.get && state === sFetch && io.iresp.valid) {
      when(LongOn.B && RfLongInst.isLongWord(io.iresp.bits.inst)) {
        when(pc(curWarp)(3, 0) =/= 0.U) {
          when(!faultReg) {
            faultPcReg := pc(curWarp)
            faultLaneReg := 0.U
            faultWarpReg := curWarp.pad(4)
            faultAddrReg := Cat(0.U(32.W), pc(curWarp))
            faultAccessReg := 3.U
          }
          faultReg := true.B
          faultCodeReg := 1.U
          state := sIdle
        }.otherwise {
          instReg := io.iresp.bits.inst
          instHiReg := 0.U
          instIsLong := true.B
          if (LongOn) { fetchHiSent.get := false.B }
          state := sFetchHi
        }
      }.otherwise {
        instReg := io.iresp.bits.inst
        instHiReg := 0.U
        instIsLong := false.B
        state := sExec
      }
    }
    when(LongOn.B && state === sFetchHi && io.iresp.valid) {
      instHiReg := io.iresp.bits.inst
      instIsLong := true.B
      if (LongOn) { fetchHiSent.get := false.B }
      state := sExec
    }

    val rfEvent = pfRespFire || svcAny
    when(rfEvent) {
      rfReadsCnt := rfReadsCnt + Mux(pfRespFire, respReads, 0.U(32.W)) +
        Mux(svcAny, svcReads, 0.U(32.W))
      rfUniformCnt := rfUniformCnt + Mux(pfRespFire, respUniform, 0.U(32.W)) +
        Mux(svcAny, svcUniform, 0.U(32.W))
      val respLost32 = Mux(pfRespFire, respLost.pad(32), 0.U(32.W))
      val svcLost32 = Mux(svcAny, svcLost.pad(32), 0.U(32.W))
      rfConflictCnt := rfConflictCnt + respLost32 + svcLost32
      rfConflictCyclesCnt := rfConflictCyclesCnt +
        Mux(pfRespFire && respSched.io.conflict, 1.U, 0.U) +
        Mux(svcAny && colSched.io.conflict, 1.U, 0.U)
      rfCollectCyclesCnt := rfCollectCyclesCnt +
        Mux(pfRespFire, 1.U, 0.U) + Mux(svcAny, 1.U, 0.U)
    }
    when(pfRespFire) { rfEnteredCnt := rfEnteredCnt + 1.U }
  } else {
    // Legacy default fetch path: unchanged hardware and cycle behavior.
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
          for (s <- 0 until NS) { mValid(s) := false.B; mBusy(s) := false.B }
          fenceActive := false.B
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
    } else if (LongOn) {
      // A3.4b extended-RF fetch: a v2-L prefix word issues a second 64-bit
      // fetch at PC+8 before execution. The scheduler fires only on the
      // initial fetch; the second half never counts as another instruction.
      val fetchHiReq = state === sFetchHi && !fetchHiSent.get
      val initReq = state === sIdle && anyReady
      io.ireq.valid := Mux(fetchHiReq, true.B, initReq)
      io.ireq.bits.pc := Mux(fetchHiReq, pc(curWarp) + 8.U, pc(chosen))
      io.ireq.bits.paddr := Cat(0.U((c.addrBits - 32).W), io.ireq.bits.pc)
      val initFire = initReq && io.ireq.fire
      sched.io.fire := initFire
      when(initFire) {
        curWarp := chosen
        state := sFetch
      }
      when(fetchHiReq && io.ireq.fire) { fetchHiSent.get := true.B }
      io.iresp.ready := state === sFetch ||
        (state === sFetchHi && fetchHiSent.get)
      when(state === sFetch && io.iresp.valid) {
        when(RfLongInst.isLongWord(io.iresp.bits.inst)) {
          when(pc(curWarp)(3, 0) =/= 0.U) {
            when(!faultReg) {
              faultPcReg := pc(curWarp)
              faultLaneReg := 0.U
              faultWarpReg := curWarp.pad(4)
              faultAddrReg := Cat(0.U(32.W), pc(curWarp))
              faultAccessReg := 3.U
            }
            faultReg := true.B
            faultCodeReg := 1.U
            state := sIdle
          }.otherwise {
            instReg := io.iresp.bits.inst
            instHiReg := 0.U
            instIsLong := true.B
            fetchHiSent.get := false.B
            state := sFetchHi
          }
        }.otherwise {
          instReg := io.iresp.bits.inst
          instHiReg := 0.U
          instIsLong := false.B
          state := sExec
        }
      }
      when(state === sFetchHi && io.iresp.valid) {
        instHiReg := io.iresp.bits.inst
        instIsLong := true.B
        fetchHiSent.get := false.B
        state := sExec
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

    if (!LongOn) {
      io.iresp.ready := state === sFetch
      when(state === sFetch && io.iresp.valid) {
        instReg := io.iresp.bits.inst
        state := sExec
      }
    }
  }

  val issueEvent = if (ColOn) colIssueEvent
    else if (LongOn) io.ireq.fire && state === sIdle else io.ireq.fire

  // Decode -------------------------------------------------------------------
  val d = Wire(new DecodedInst)
  d.decode(instReg)
  val longActive = if (LongOn) instIsLong else false.B
  val li = Wire(new RfLongInst)
  li.decode(instReg, instHiReg)
  val w = curWarp
  val activeMask = active(w)
  val predMask = Mux(longActive, preds(w)(li.pred), preds(w)(d.pred))
  val predInvEff = Mux(longActive, li.predInv, d.predInv)
  val predEnEff = Mux(longActive, li.predEn, d.predEn)
  val predVal = Mux(predInvEff, ~predMask, predMask)
  val execMask = Mux(predEnEff, predVal, allOnes) & activeMask
  val imm32 = d.imm.pad(32).asUInt
  val scalarUnitOpt =
    if (scalarOn) Some(Module(new ScalarUniformUnit)) else None
  val scalarResult = WireDefault(0.U(32.W))
  val scalarAVal = WireDefault(0.U(32.W))
  val scalarBVal = WireDefault(0.U(32.W))
  if (scalarOn) {
    val su = scalarUnitOpt.get
    su.io.op := d.opBase
    su.io.a := scalarAVal
    su.io.b := scalarBVal
    scalarResult := su.io.y
    scalarAVal := Mux(d.ra === 0.U, 0.U(32.W),
      uregs(w)(d.ra(3, 0)))
    scalarBVal := Mux(d.immForm, imm32,
      Mux(d.rb === 0.U, 0.U(32.W), uregs(w)(d.rb(3, 0))))
  }

  // G5.xd opt-in class-7 scoped-memory decode normalization. The default
  // build keeps these opcodes decoded as SYS/illegal (fault code 1); the
  // weakMemory profile maps ops 16..20 onto the existing memory execution
  // path with explicit scope/order metadata.
  val scopedMemDecode = if (weakOn) {
    d.cls === ISA.CLS_SYS.U &&
      d.opBase >= ISA.Sys.SCOPED_LDG.U &&
      d.opBase <= ISA.Sys.SCOPED_ATOMS.U
  } else false.B
  val scopedScope = Cat(d.absA, d.negA)
  val scopedOrder = Cat(d.absB, d.negB)
  val scopedMappedOp = MuxLookup(d.opBase, 0.U(5.W))(Seq(
    ISA.Sys.SCOPED_LDG.U -> ISA.Mem.LDG.U(5.W),
    ISA.Sys.SCOPED_STG.U -> ISA.Mem.STG.U(5.W),
    ISA.Sys.SCOPED_ATOM.U -> ISA.Mem.ATOM.U(5.W),
    ISA.Sys.SCOPED_RED.U -> ISA.Mem.RED.U(5.W),
    ISA.Sys.SCOPED_ATOMS.U -> ISA.Mem.ATOMS.U(5.W)))
  val longMem = LongOn.B && longActive &&
    li.cls === RfLongInst.CLS_MEM.U && !weakOn.B
  val execCls = Mux(longMem, ISA.CLS_MEM.U,
    Mux(scopedMemDecode, ISA.CLS_MEM.U, d.cls))
  val execOpBase = Mux(longMem,
    Mux(li.op === RfLongInst.MEM_VST.U, ISA.Mem.STG.U, ISA.Mem.LDG.U),
    Mux(scopedMemDecode, scopedMappedOp, d.opBase))
  // A memory instruction decoded while no LSU slot can accept it is parked
  // (the warp is re-fetched when a slot frees). It does not retire and is not
  // counted as an executed instruction. Admission is also blocked while a
  // fence owns the LSU, while an atomic is live, and for a new atomic unless
  // every slot has drained (atomics keep single-outstanding semantics).
  val memAtomicDecode = execCls === ISA.CLS_MEM.U &&
    (execOpBase === ISA.Mem.ATOM.U || execOpBase === ISA.Mem.RED.U ||
      execOpBase === ISA.Mem.ATOMS.U)
  val memAtomicActive = (0 until NS).map(s => mValid(s) && mAtomic(s))
    .reduce(_ || _)
  val memSlotFull = mValid.asUInt.andR
  val memAdmitBlocked = fenceActive || memSlotFull || memAtomicActive ||
    (memAtomicDecode && anySlotValid) || weakMemBusy
  val memBusyReject = memAdmitBlocked && execCls === ISA.CLS_MEM.U &&
    isMemOp(execOpBase)
  val texBusyReject = texBusyForWarp && d.cls === ISA.CLS_TEX.U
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

  def uniSrc(addr: UInt): UInt =
    uregs(w)(addr(UniformBits - 1, 0))

  def colRole(r: Int, lane: Int): UInt =
    if (ColOn) colRoleVal.get(r)(lane) else 0.U(32.W)

  val aVal = Wire(Vec(L, UInt(32.W)))
  val bVal = Wire(Vec(L, UInt(32.W)))
  val cVal = Wire(Vec(L, UInt(32.W)))
  val aPairVal = Wire(Vec(L, UInt(64.W)))
  val bPairVal = Wire(Vec(L, UInt(64.W)))
  val cPairVal = Wire(Vec(L, UInt(64.W)))
  for (l <- 0 until L) {
    aVal(l) := Mux(execColActive, colRole(0, l), srcVal(d.ra, d.raUni, l))
    bVal(l) := Mux(d.immForm, imm32, Mux(execColActive, colRole(2, l),
      srcVal(d.rb, d.rbUni, l)))
    cVal(l) := Mux(execColActive, colRole(4, l), srcVal(d.rc, false.B, l))
    aPairVal(l) := Cat(Mux(execColActive, colRole(1, l),
      srcVal((d.ra +& 1.U)(4, 0), d.raUni, l)), aVal(l))
    bPairVal(l) := Cat(Mux(execColActive, colRole(3, l),
      srcVal((d.rb +& 1.U)(4, 0), d.rbUni, l)),
      Mux(execColActive, colRole(2, l), srcVal(d.rb, d.rbUni, l)))
    cPairVal(l) := Cat(Mux(execColActive, colRole(5, l),
      srcVal((d.rc +& 1.U)(4, 0), false.B, l)), cVal(l))
  }

  // A3.4b bounded v2-L scalar/vector operand read and result computation.
  // R0 stays hardwired zero in both direct and collected paths; vector ops
  // alias aligned four-register groups V0..V15 (R4n..R4n+3).
  val longRes = Wire(Vec(L, UInt(32.W)))
  val longVecWords = Wire(Vec(L, Vec(4, UInt(32.W))))
  for (l <- 0 until L) {
    val aScalar = Mux(execColActive, colRole(0, l),
      srcVal(li.ra(GprBits - 1, 0), false.B, l))
    val bScalar = Mux(execColActive, colRole(1, l),
      srcVal(li.rb(GprBits - 1, 0), false.B, l))
    longRes(l) := MuxLookup(li.op, 0.U(32.W))(Seq(
      RfLongInst.ALU_ADD.U -> (aScalar +& bScalar)(31, 0),
      RfLongInst.ALU_SUB.U -> (aScalar -& bScalar)(31, 0),
      RfLongInst.ALU_MUL.U -> (aScalar * bScalar)(31, 0),
      RfLongInst.ALU_MOV_IMM.U -> li.imm32
    ))
    val raBase = li.ra(GprBits - 1, 0)
    val rbBase = li.rb(GprBits - 1, 0)
    val aWords = Wire(Vec(4, UInt(32.W)))
    val bWords = Wire(Vec(4, UInt(32.W)))
    for (k <- 0 until 4) {
      val ai = (raBase +& k.U)(GprBits - 1, 0)
      val bi = (rbBase +& k.U)(GprBits - 1, 0)
      aWords(k) := Mux(execColActive, colRole(k, l),
        srcVal(ai, false.B, l))
      bWords(k) := Mux(execColActive, colRole(4 + k, l),
        srcVal(bi, false.B, l))
      longVecWords(l)(k) := MuxLookup(li.op, 0.U(32.W))(Seq(
        RfLongInst.VEC_MOV.U -> aWords(k),
        RfLongInst.VEC_ADD.U -> (aWords(k) +& bWords(k))(31, 0),
        RfLongInst.VEC_SUB.U -> (aWords(k) -& bWords(k))(31, 0),
        RfLongInst.VEC_AND.U -> (aWords(k) & bWords(k)),
        RfLongInst.VEC_OR.U -> (aWords(k) | bWords(k)),
        RfLongInst.VEC_XOR.U -> (aWords(k) ^ bWords(k))
      ))
    }
  }

  // Execution units ----------------------------------------------------------
  val alu = Seq.fill(L)(Module(new ALU))
  val alu64 = Seq.fill(L)(Module(new ALU64))
  // Signed 18-bit class-7 immediate widened to 64 bits for the 64-bit ALU.
  val alu64Imm64 = Cat(Fill(46, d.imm(17)), d.imm.asUInt)
  val alu64IterStart = WireDefault(false.B)
  val alu64IterSel = d.immForm ||
    (d.cls === ISA.CLS_SYS.U && d.opBase === ISA.Sys.WIDE64.U && d.rc(4))
  // The bounded wave64 profile does not instantiate 64 FP datapaths: FP
  // instructions reject loudly (fault code 1) without changing default RTL.
  val fpuOpt =
    if (!Wave64On) Some(Seq.fill(L)(Module(new FPU))) else None
  val mma = if (c.useMMA) Some(Module(new MMAUnit(L))) else None
  val aluY = Wire(Vec(L, UInt(32.W)))
  val aluCmp = Wire(Vec(L, Bool()))
  val alu64Y = Wire(Vec(L, UInt(64.W)))
  val alu64Cmp = Wire(Vec(L, Bool()))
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

    alu64(l).io.isSys := d.cls === ISA.CLS_SYS.U
    alu64(l).io.op := d.opBase
    alu64(l).io.typ := d.typ
    alu64(l).io.sel3 := d.imm.asUInt(2, 0)
    alu64(l).io.rc := d.rc
    alu64(l).io.imm64 := alu64Imm64
    alu64(l).io.immSel := alu64IterSel
    alu64(l).io.a := aVal(l)
    alu64(l).io.b := bVal(l)
    alu64(l).io.aPair := aPairVal(l)
    alu64(l).io.bPair := bPairVal(l)
    alu64(l).io.cPair := cPairVal(l)
    alu64(l).io.predSel := predMask(l)
    alu64(l).io.iterStart := alu64IterStart
    alu64Y(l) := alu64(l).io.y
    alu64Cmp(l) := alu64(l).io.cmp

    if (Wave64On) {
      fpY(l) := 0.U
      fpCmp(l) := false.B
      fpUnsupported(l) := true.B
    } else {
      val fp = fpuOpt.get(l)
      fp.io.op := d.opBase
      fp.io.typ := d.typ
      fp.io.a := aVal(l)
      fp.io.b := bVal(l)
      fp.io.c := cVal(l)
      fp.io.pred := predMask(l)
      fp.io.absA := d.absA
      fp.io.absB := d.absB
      fp.io.negA := d.negA
      fp.io.negB := d.negB
      fp.io.sat := d.sat
      fpY(l) := fp.io.y
      fpCmp(l) := fp.io.cmp
      fpUnsupported(l) := fp.io.unsupported
    }
  }

  val alu64Busy = (0 until L).map(l => alu64(l).io.busy).reduce(_ || _)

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
    .map(l => Mux(execMask(l), aVal(l).asSInt, "h7fffffff".U(32.W).asSInt))
    .reduce((x, y) => Mux(x < y, x, y)).asUInt
  val reduxMax = (0 until L)
    .map(l => Mux(execMask(l), aVal(l).asSInt, "h80000000".U(32.W).asSInt))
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
    val delta = bVal(l)(LaneBits - 1, 0)
    val downSum = l.U((LaneBits + 1).W) +& delta
    val src = Wire(UInt(LaneBits.W))
    src := l.U
    switch(d.opBase) {
      is(ISA.Misc.SHFL_IDX.U) { src := delta }
      is(ISA.Misc.SHFL_UP.U) { src := Mux(l.U < delta, l.U, l.U - delta) }
      is(ISA.Misc.SHFL_DOWN.U) {
        src := Mux(downSum > (L - 1).U, l.U, downSum(LaneBits - 1, 0))
      }
      is(ISA.Misc.SHFL_XOR.U) { src := l.U ^ delta }
    }
    // The reference semantics keep the source-lane-valid check on the current
    // active (path) mask: an inactive or out-of-range source reads the
    // issuing lane's own value.
    val srcActive = (0 until L).map(i =>
      src === i.U && activeMask(i)).reduce(_ || _)
    val ownVal = Mux(d.raUni, uregs(w)(d.ra(3, 0)), regs(w)(l)(d.ra))
    val fromSrc = Mux(d.raUni, uregs(w)(d.ra(3, 0)), regs(w)(src)(d.ra))
    shflVal(l) := Mux(srcActive, fromSrc, ownVal)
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
  // 3-D workgroup and local invocation IDs. The launch order is linear with
  // x fastest, then y, then z, matching the reference emulator, RefBackend
  // and CP workgroup cursor. For a legacy 1-D launch the y/z axes are 1 and
  // these reduce to the original values (and the original cycle behavior).
  val sregGridX = Mux(launchReg.gridX === 0.U, 1.U(32.W), launchReg.gridX.pad(32))
  val sregGridY = Mux(launchReg.gridY === 0.U, 1.U(32.W), launchReg.gridY.pad(32))
  val sregGridZ = Mux(launchReg.gridZ === 0.U, 1.U(32.W), launchReg.gridZ.pad(32))
  val sregBlockX = Mux(launchReg.blockX === 0.U, 1.U(32.W), launchReg.blockX.pad(32))
  val sregBlockY = Mux(launchReg.blockY === 0.U, 1.U(32.W), launchReg.blockY.pad(32))
  val sregBlockZ = Mux(launchReg.blockZ === 0.U, 1.U(32.W), launchReg.blockZ.pad(32))
  val sregWg = launchReg.wgId
  val sregWgOverX = sregWg / sregGridX
  val sregCtaX = sregWg % sregGridX
  val sregCtaY = sregWgOverX % sregGridY
  val sregCtaZ = sregWgOverX / sregGridY
  def sreg(id: UInt, l: Int): UInt = {
    val globalWarp = globalWarpOf(w).pad(32)
    val linTid = (globalWarp * L.U + l.U).pad(32)
    val tidOverX = linTid / sregBlockX
    val tidX = linTid % sregBlockX
    val tidY = tidOverX % sregBlockY
    val tidZ = tidOverX / sregBlockY
    MuxLookup(id, 0.U(32.W))(
      Seq(
        ISA.SR.LANEID.U(32.W) -> l.U(32.W),
        ISA.SR.WARPGID.U(32.W) -> globalWarp,
        ISA.SR.TID_X.U(32.W) -> tidX,
        ISA.SR.TID_Y.U(32.W) -> tidY,
        ISA.SR.TID_Z.U(32.W) -> tidZ,
        ISA.SR.CTAID_X.U(32.W) -> sregCtaX,
        ISA.SR.CTAID_Y.U(32.W) -> sregCtaY,
        ISA.SR.CTAID_Z.U(32.W) -> sregCtaZ,
        ISA.SR.NTID_X.U(32.W) -> sregBlockX,
        ISA.SR.NTID_Y.U(32.W) -> sregBlockY,
        ISA.SR.NTID_Z.U(32.W) -> sregBlockZ,
        ISA.SR.NCTAID_X.U(32.W) -> sregGridX,
        ISA.SR.NCTAID_Y.U(32.W) -> sregGridY,
        ISA.SR.NCTAID_Z.U(32.W) -> sregGridZ,
        ISA.SR.CLOCK_LO.U(32.W) -> io.clockCount(31, 0),
        ISA.SR.CLOCK_HI.U(32.W) -> io.clockCount(63, 32),
        ISA.SR.GRIDID.U(32.W) -> sregWg,
        ISA.SR.VERTEXID.U(32.W) -> (launchReg.wgId * launchReg.blockDim + globalWarp * L.U + l.U),
        ISA.SR.LANEMASK.U(32.W) ->
          (if (L > 32) activeMask(31, 0) else activeMask),
        ISA.SR.EXITCODE.U(32.W) -> exitCodes(w)(l)
      )
    )
  }

  // Execute ------------------------------------------------------------------
  val wrData = Wire(Vec(L, UInt(32.W)))
  val wrDataHi = Wire(Vec(L, UInt(32.W)))
  val wrEn = Wire(Bool())
  val wrPair = WireDefault(false.B)
  val wrAddr = Wire(UInt(GprBits.W))
  wrAddr := Mux(longActive, li.rd(GprBits - 1, 0), d.rd.pad(GprBits))
  val wrUniform = Mux(longActive, false.B, d.rdUni)
  for (l <- 0 until L) { wrData(l) := 0.U; wrDataHi(l) := 0.U }
  wrEn := false.B
  val longVecStart = WireDefault(false.B)
  // 64-bit pair writeback uses the single ALU register write port over two
  // cycles (low word in sExec, high word in sAluHi) so the register-file write
  // tree stays bounded.
  val pairHiAddr = RegInit(0.U(GprBits.W))
  val pairHiData = RegInit(VecInit(Seq.fill(L)(0.U(32.W))))
  val pairHiAddrNext = (wrAddr +& 1.U)(GprBits - 1, 0)

  def writeAlu64Pair(): Unit = {
    for (l <- 0 until L) {
      wrData(l) := alu64Y(l)(31, 0)
      wrDataHi(l) := alu64Y(l)(63, 32)
    }
    wrPair := true.B
    wrEn := true.B
  }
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
  val nextPc = pc(w) + (if (LongOn) Mux(instIsLong, 16.U, 8.U) else 8.U)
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

  // G3.4 request queues. Each slot can have at most one request outstanding
  // per port (it waits for the response before walking to its next lane), and
  // the L1D/shared ports retire requests in order. The queue tag carries the
  // owner slot/warp/lane/id; the response is routed to that slot and only that
  // slot's scoreboard entry is released. Global and shared requests use
  // independent queues, so a shared access and a global access can overlap.
  val slotDreqValid = WireInit(VecInit(Seq.fill(NS)(false.B)))
  val slotDreqBits = Wire(Vec(NS, new L1Req(c)))
  val slotSreqValid = WireInit(VecInit(Seq.fill(NS)(false.B)))
  val slotSreqBits = Wire(Vec(NS, new SmemReq(c)))
  for (s <- 0 until NS) {
    slotDreqBits(s) := 0.U.asTypeOf(new L1Req(c))
    slotSreqBits(s) := 0.U.asTypeOf(new SmemReq(c))
  }

  // Flow-through queues: when empty, a slot request reaches the port in the
  // same cycle (no added per-lane latency); when a request is already queued or
  // in flight the queue buffers the next one, preserving multi-outstanding.
  val gReqQ = Module(new Queue(new L1Req(c), reqQDepth, flow = true, hasFlush = true))
  val gMetaQ = Module(new Queue(new LsuReqMeta(NS, W, L), reqQDepth, flow = true, hasFlush = true))
  val sReqQ = Module(new Queue(new SmemReq(c), reqQDepth, flow = true, hasFlush = true))
  val sMetaQ = Module(new Queue(new LsuReqMeta(NS, W, L), reqQDepth, flow = true, hasFlush = true))
  val reqId = RegInit(0.U(16.W))
  val lsuQueueFlush = WireDefault(false.B)
  lsuQueueFlush := io.launch.fire || faultReg
  gReqQ.io.flush.foreach(_ := lsuQueueFlush)
  gMetaQ.io.flush.foreach(_ := lsuQueueFlush)
  sReqQ.io.flush.foreach(_ := lsuQueueFlush)
  sMetaQ.io.flush.foreach(_ := lsuQueueFlush)

  val gSel = PriorityEncoder(slotDreqValid).pad(SlotIdxW)
  val sSel = PriorityEncoder(slotSreqValid).pad(SlotIdxW)
  val gWant = slotDreqValid.asUInt.orR
  val sWant = slotSreqValid.asUInt.orR
  val gMeta = WireDefault(0.U.asTypeOf(new LsuReqMeta(NS, W, L)))
  val sMeta = WireDefault(0.U.asTypeOf(new LsuReqMeta(NS, W, L)))
  gMeta.slot := gSel
  gMeta.warp := mWarp(gSel)
  gMeta.lane := mLane(gSel)(log2Ceil(L) - 1, 0)
  gMeta.id := reqId
  sMeta.slot := sSel
  sMeta.warp := mWarp(sSel)
  sMeta.lane := mLane(sSel)(log2Ceil(L) - 1, 0)

  gReqQ.io.enq.valid := gWant && gMetaQ.io.enq.ready && !faultReg && !lsuQueueFlush
  gReqQ.io.enq.bits := slotDreqBits(gSel)
  gMetaQ.io.enq.valid := gReqQ.io.enq.valid
  gMetaQ.io.enq.bits := gMeta
  sMeta.id := reqId
  sReqQ.io.enq.valid := sWant && sMetaQ.io.enq.ready && !faultReg && !lsuQueueFlush
  sReqQ.io.enq.bits := slotSreqBits(sSel)
  sMetaQ.io.enq.valid := sReqQ.io.enq.valid
  sMetaQ.io.enq.bits := sMeta
  val gEnq = gReqQ.io.enq.fire
  val sEnq = sReqQ.io.enq.fire

  val sOwner = Reg(new LsuReqMeta(NS, W, L))
  val dRespSlot = WireInit(VecInit(Seq.fill(NS)(false.B)))
  val sRespSlot = WireInit(VecInit(Seq.fill(NS)(false.B)))

  if (c.l2Pipe) {
    // A3b: multiple L1D requests may be in flight concurrently. The L1D
    // returns line/word replies strictly in request order, so a small FIFO
    // of response owners replaces the single gInflight owner register and
    // wakes the matching slot on each in-order response.
    val gOwnerQ = Module(new Queue(new LsuReqMeta(NS, W, L), reqQDepth,
      flow = true, hasFlush = false))
    val gOutCnt = RegInit(0.U(log2Ceil(reqQDepth + 1).W))
    io.dreq.valid := gReqQ.io.deq.valid && !faultReg &&
      gOwnerQ.io.enq.ready
    io.dreq.bits := gReqQ.io.deq.bits
    gReqQ.io.deq.ready := !faultReg && gOwnerQ.io.enq.ready && io.dreq.ready
    gMetaQ.io.deq.ready := gReqQ.io.deq.ready
    val gDreqFire = io.dreq.valid && io.dreq.ready
    gOwnerQ.io.enq.valid := gDreqFire
    gOwnerQ.io.enq.bits := gMetaQ.io.deq.bits
    io.dresp.ready := gOwnerQ.io.deq.valid
    val gDrespFire = io.dresp.valid && io.dresp.ready
    gOwnerQ.io.deq.ready := gDrespFire
    when(gDrespFire) { dRespSlot(gOwnerQ.io.deq.bits.slot) := true.B }
    val gOutNext = gOutCnt + Mux(gDreqFire, 1.U, 0.U) -
      Mux(gDrespFire, 1.U, 0.U)
    gOutCnt := gOutNext
    gInflight := gOutNext =/= 0.U
  } else {
    val gInflightOwner = Reg(new LsuReqMeta(NS, W, L))
    io.dreq.valid := gReqQ.io.deq.valid && !gInflight && !faultReg
    io.dreq.bits := gReqQ.io.deq.bits
    gReqQ.io.deq.ready := !gInflight && !faultReg && io.dreq.ready
    gMetaQ.io.deq.ready := gReqQ.io.deq.ready
    io.dresp.ready := gInflight
    when(io.dreq.fire) {
      gInflight := true.B
      gInflightOwner := gMetaQ.io.deq.bits
    }
    when(gInflight && io.dresp.valid) {
      dRespSlot(gInflightOwner.slot) := true.B
      gInflight := false.B
    }
  }

  val ckptSmemOwn = (ckptFsm === cfSmemReadReq) ||
    (ckptFsm === cfSmemReadWait) ||
    (ckptFsm === cfRstSmemWriteReq) ||
    (ckptFsm === cfRstSmemWriteWait)
  val normSreqValid = sReqQ.io.deq.valid && !sInflight && !faultReg &&
    !ckptSmemOwn
  io.sreq.valid := Mux(ckptSmemOwn, ckptSreqValid, normSreqValid)
  io.sreq.bits := Mux(ckptSmemOwn, ckptSreqBits, sReqQ.io.deq.bits)
  sReqQ.io.deq.ready := !ckptSmemOwn && !sInflight && !faultReg &&
    io.sreq.ready
  ckptSreqReady := ckptSmemOwn && io.sreq.ready
  sMetaQ.io.deq.ready := sReqQ.io.deq.ready
  io.sresp.ready := Mux(ckptSmemOwn, ckptSspReady, sInflight)
  when(io.sreq.fire && !ckptSmemOwn) {
    sInflight := true.B
    sOwner := sMetaQ.io.deq.bits
  }
  when(!ckptSmemOwn && sInflight && io.sresp.valid) {
    sRespSlot(sOwner.slot) := true.B
    sInflight := false.B
  }

  when(gEnq || sEnq) { reqId := reqId + 1.U }

  // -------------------------------------------- A2f checkpoint/restore engine
  // Default pulse/response values.
  ckptDonePulse := false.B
  ckptAcceptPulse := false.B
  ckptRestoreDonePulse := false.B
  ckptRestoreFaultPulse := false.B
  ckptSpillRespReady := false.B
  ckptSspReady := true.B
  io.spill.req.valid := ckptSpillReqValid
  io.spill.req.bits.write := ckptSpillReqWrite
  io.spill.req.bits.addr := ckptSpillReqAddr
  io.spill.req.bits.data := ckptSpillReqData
  io.spill.req.bits.strb := ckptSpillReqStrb
  io.spill.req.bits.id := 0.U
  io.spill.req.bits.atomic := false.B
  io.spill.req.bits.atomicOp := 0.U
  io.spill.req.bits.atomicSize := 0.U
  io.spill.req.bits.atomicData := 0.U
  io.spill.req.bits.atomicCmp := 0.U
  io.spill.req.bits.atomicSigned := false.B
  io.spill.req.bits.sectorMask := MemSector.full(c)
  io.spill.req.bits.cachePolicy := 0.U
  io.spill.resp.ready := ckptSpillRespReady

  io.ckptBusy := ckptActive || ckptRestoreActive
  io.ckptDone := ckptDonePulse
  io.ckptAccept := ckptAcceptPulse
  io.ckptFaultCode := ckptFaultCodeReg
  io.ckptMetaWg := ckptSpillWgReg
  io.ckptMetaPc := ckptSpillPcReg
  io.ckptMetaActive := ckptSpillActiveReg
  io.ckptMetaWarps := ckptSpillWarpsReg
  io.ckptMetaStateWords := CkStateWords.U(32.W)
  io.ckptMetaSmemWords := ckptSmemWordsReg.pad(32)
  io.ckptMetaBytes := ckptSpillBytesReg
  io.ckptMetaCycles := ckptSpillCyclesReg
  io.ckptRestoreDone := ckptRestoreDonePulse
  io.ckptRestoreFault := ckptRestoreFaultPulse
  io.ckptRestoreFaultCode := ckptRestoreFaultCodeReg
  io.ckptRestoreBytes := ckptRestoreBytesReg
  io.ckptRestoreWg := ckptRestoreWgReg
  io.ckptRestorePc := ckptRestorePcReg

  // Unsupported-state detector sampled while quiescing. Atomics, active
  // barriers/fences, texture/gradient ops and multi-cycle fragment-unit state
  // are rejected loudly instead of being checkpointed inconsistently.
  val atomicSlotLive = (0 until NS).map(s => mValid(s) && mAtomic(s))
    .reduceOption(_ || _).getOrElse(false.B)
  val barInstrNow = state === sExec && d.cls === ISA.CLS_CTRL.U &&
    (d.opBase === ISA.Ctrl.BAR_SYNC.U || d.opBase === ISA.Ctrl.BAR_ARRIVE.U ||
      d.opBase === ISA.Ctrl.MEMBAR.U)
  val texInstrNow = state === sExec && d.cls === ISA.CLS_TEX.U
  val gradInstrNow = texInstrNow &&
    (d.opBase === ISA.Tex.TEX_GRAD.U || d.opBase === ISA.Tex.TEX_CUBE.U)
  val ckptUnsupportedNow = WireDefault(false.B)
  val ckptUnsupportedCode = WireDefault(0.U(8.W))
  when(c.rfWave64.B) {
    ckptUnsupportedNow := true.B
    ckptUnsupportedCode := 7.U
  }.elsewhen(memAtomicActive || atomicSlotLive || memAtomicDecode) {
    ckptUnsupportedNow := true.B
    ckptUnsupportedCode := 1.U
  }.elsewhen(barWait.asUInt.orR || barArrived.asUInt.orR || barInstrNow ||
             fenceActive || fenceReq.asUInt.orR || state === sFence) {
    ckptUnsupportedNow := true.B
    ckptUnsupportedCode := 2.U
  }.elsewhen(gradInstrNow ||
             (tmuBusyAny && (d.opBase === ISA.Tex.TEX_GRAD.U ||
               d.opBase === ISA.Tex.TEX_CUBE.U))) {
    ckptUnsupportedNow := true.B
    ckptUnsupportedCode := 4.U
  }.elsewhen(tmuBusyAny || texBlocked.asUInt.orR || texInstrNow ||
             state === sTex) {
    ckptUnsupportedNow := true.B
    ckptUnsupportedCode := 3.U
  }.elsewhen(state === sMma || mmaStarted) {
    ckptUnsupportedNow := true.B
    ckptUnsupportedCode := 5.U
  }

  // Safe instruction boundary: no instruction mid-execution, no live LSU slot,
  // no outstanding response, no texture/fence activity. Completed stores have
  // already committed and no partially executed instruction is captured.
  val ckptQueuesEmpty = !gReqQ.io.deq.valid && !sReqQ.io.deq.valid
  val ckptSafe = state === sIdle && !lsuBusy && !tmuBusyAny && !fenceActive &&
    !gInflight && !sInflight && !anySlotValid && ckptQueuesEmpty &&
    !memBlocked.asUInt.orR && !texBlocked.asUInt.orR && !fenceReq.asUInt.orR

  val ckptSmemLinesNow = ((smemHighWater + 15.U) >> 4)
  val ckptSmemPaddedBytesNow = (ckptSmemLinesNow << 6).pad(32)
  val ckptBaseAligned = ckptBaseReg(5, 0) === 0.U
  val ckptRangeEnd = ckptBaseReg.pad(c.addrBits + 1) +
    ckptSizeReg.pad(c.addrBits + 1)
  val ckptRangeOk = ckptRangeEnd <= (BigInt(1) << c.addrBits).U((c.addrBits + 1).W)
  val ckptConfigOk = ckptBaseAligned && ckptSizeReg =/= 0.U && ckptRangeOk
  val ckptStateBudgetOk = ckptSizeReg >= CkStateBytes.U(32.W)
  val ckptTotalBudgetOk = ckptSizeReg >=
    (CkStateBytes.U(32.W) + ckptSmemPaddedBytesNow)
  val ckptActiveWarpsNow = (0 until W).map(w =>
    Mux(active(w).orR, 1.U(4.W), 0.U(4.W)))
    .reduce((a, b) => (a + b)(3, 0))

  // Capture metadata and start quiesce on a fresh request.
  when(!io.ckptReq) { ckptReqHandled := false.B }
  when(io.ckptReq && !ckptReqHandled && !io.launch.fire && started &&
       !doneReg && !faultReg && !ckptActive && !ckptHalted &&
       !ckptRestoreActive) {
    ckptReqHandled := true.B
    ckptActive := true.B
    ckptFsm := cfQuiesce
    ckptCycleCnt := 0.U
    ckptBaseReg := io.ckptSpillBase
    ckptSizeReg := io.ckptSpillSize
    ckptCtxReg := io.ckptCtx
    ckptSpillWgReg := launchReg.wgId
    ckptSpillPcReg := pc(0)
    ckptSpillActiveReg := active(0).pad(32)
    ckptSpillWarpsReg := ckptActiveWarpsNow
    ckptSpillBytesReg := 0.U
    ckptSpillCyclesReg := 0.U
    ckptWordIdx := 0.U
    ckptLineIdx := 0.U
    ckptWordInLine := 0.U
    ckptSmemWordsReg := 0.U
    for (k <- 0 until 16) { ckptLineBuf(k) := 0.U }
  }
  when(ckptActive) {
    ckptCycleCnt := ckptCycleCnt + 1.U
    // Keep the evidence metadata aligned with the exact quiesce point (not
    // the request-arrival cycle) for both accepted spills and rejections.
    ckptSpillWgReg := launchReg.wgId
    ckptSpillPcReg := pc(0)
    ckptSpillActiveReg := active(0).pad(32)
    ckptSpillWarpsReg := ckptActiveWarpsNow
  }

  // Combinational view of one 16-word state line for spill.
  val ckptHdr = Wire(Vec(16, UInt(32.W)))
  ckptHdr(0) := CkMagic
  ckptHdr(1) := CkVersion
  ckptHdr(2) := launchReg.wgId
  ckptHdr(3) := ckptCtxReg.pad(32)
  ckptHdr(4) := launchReg.codeAddr
  ckptHdr(5) := launchReg.entryPc
  ckptHdr(6) := launchReg.constAddr(31, 0)
  ckptHdr(7) := (launchReg.constAddr >> 32).pad(32)
  ckptHdr(8) := launchReg.gridDim.pad(32)
  ckptHdr(9) := launchReg.blockDim.pad(32)
  ckptHdr(10) := Cat(launchReg.gridY, launchReg.gridX)
  ckptHdr(11) := Cat(launchReg.blockX, launchReg.gridZ)
  ckptHdr(12) := Cat(launchReg.blockZ, launchReg.blockY)
  ckptHdr(13) := ckptSmemWordsReg.pad(32)
  ckptHdr(14) := CkStateWords.U(32.W)
  ckptHdr(15) := 0.U

  val ckptWarpMetaFlat = VecInit((0 until W).flatMap(w => Seq(
    pc(w), active(w).pad(32), exited(w).pad(32),
    Cat(0.U(26.W), barArrived(w), barWait(w), maskDepth(w)))))
  val ckptPredFlat = VecInit((0 until W).flatMap(w =>
    (0 until 8).map(p => preds(w)(p).pad(32))))
  val ckptReconvFlat = VecInit((0 until W).flatMap(w =>
    (0 until 8).map(e => msReconv(w)(e))))
  val ckptSavedFlat = VecInit((0 until W).flatMap(w =>
    (0 until 8).map(e => msSaved(w)(e).pad(32))))
  val ckptWaitFlat = VecInit((0 until W).flatMap(w =>
    (0 until 8).map(e => msWait(w)(e).pad(32))))
  val ckptPendCntFlat = VecInit((0 until W).flatMap(w =>
    (0 until 8).map(e => msPendCount(w)(e).pad(32))))
  val CkWarpBits = math.max(1, log2Ceil(W))
  val CkLaneHalfBits = math.max(1, log2Ceil(CkLaneLines))
  val CkPredIdxBits = math.max(1, log2Ceil(CkPredWords))
  val CkStackIdxBits = math.max(1, log2Ceil(CkStackWords))

  val ckptLineWords = Wire(Vec(16, UInt(32.W)))
  for (k <- 0 until 16) { ckptLineWords(k) := 0.U }
  when(ckptLineIdx === LHeader.U) {
    for (k <- 0 until 16) { ckptLineWords(k) := ckptHdr(k) }
  }.elsewhen(ckptLineIdx === LWarpMeta.U) {
    for (k <- 0 until CkWarpMetaWords) {
      ckptLineWords(k) := ckptWarpMetaFlat(k)
    }
  }.elsewhen(ckptLineIdx >= LPred.U &&
             ckptLineIdx < (LPred + CkPredLines).U) {
    val base = Cat(ckptLineIdx - LPred.U, 0.U(4.W))
    for (k <- 0 until 16) {
      val wi = base + k.U
      when(wi < CkPredWords.U) {
        ckptLineWords(k) := ckptPredFlat(wi(CkPredIdxBits - 1, 0))
      }
    }
  }.elsewhen(ckptLineIdx >= LUReg.U &&
             ckptLineIdx < (LUReg + CkURegLines).U) {
    val lw = ckptLineIdx - LUReg.U
    for (w <- 0 until W) {
      when(lw === w.U) {
        for (k <- 0 until 16) { ckptLineWords(k) := uregs(w)(k) }
      }
    }
  }.elsewhen(ckptLineIdx >= LGpr.U && ckptLineIdx < LExit.U) {
    val gLocal = ckptLineIdx - LGpr.U
    val gWarp = Wire(UInt(CkWarpBits.W))
    gWarp := (gLocal / CkGprLinesPerWarp.U)(CkWarpBits - 1, 0)
    val gRem = Wire(UInt(16.W))
    gRem := gLocal % CkGprLinesPerWarp.U
    val gReg = Wire(UInt(GprBits.W))
    gReg := (gRem / CkLaneLines.U)(GprBits - 1, 0)
    val gHalf = Wire(UInt(CkLaneHalfBits.W))
    gHalf := (gRem % CkLaneLines.U)(CkLaneHalfBits - 1, 0)
    for (k <- 0 until 16) {
      for (chunk <- 0 until CkLaneLines) {
        when(gHalf === chunk.U) {
          ckptLineWords(k) := regs(gWarp)((chunk * 16 + k).U)(gReg)
        }
      }
    }
  }.elsewhen(ckptLineIdx >= LExit.U && ckptLineIdx < LReconv.U) {
    val eLocal = ckptLineIdx - LExit.U
    val eWarp = Wire(UInt(CkWarpBits.W))
    eWarp := (eLocal / CkLaneLines.U)(CkWarpBits - 1, 0)
    val eChunk = Wire(UInt(CkLaneHalfBits.W))
    eChunk := (eLocal % CkLaneLines.U)(CkLaneHalfBits - 1, 0)
    for (k <- 0 until 16) {
      for (chunk <- 0 until CkLaneLines) {
        when(eChunk === chunk.U) {
          ckptLineWords(k) := exitCodes(eWarp)((chunk * 16 + k).U)
        }
      }
    }
  }.elsewhen(ckptLineIdx >= LReconv.U &&
             ckptLineIdx < (LReconv + CkStackLines).U) {
    val base = Cat(ckptLineIdx - LReconv.U, 0.U(4.W))
    for (k <- 0 until 16) {
      val wi = base + k.U
      when(wi < CkStackWords.U) {
        ckptLineWords(k) := ckptReconvFlat(wi(CkStackIdxBits - 1, 0))
      }
    }
  }.elsewhen(ckptLineIdx >= LSaved.U &&
             ckptLineIdx < (LSaved + CkStackLines).U) {
    val base = Cat(ckptLineIdx - LSaved.U, 0.U(4.W))
    for (k <- 0 until 16) {
      val wi = base + k.U
      when(wi < CkStackWords.U) {
        ckptLineWords(k) := ckptSavedFlat(wi(CkStackIdxBits - 1, 0))
      }
    }
  }.elsewhen(ckptLineIdx >= LWait.U &&
             ckptLineIdx < (LWait + CkStackLines).U) {
    val base = Cat(ckptLineIdx - LWait.U, 0.U(4.W))
    for (k <- 0 until 16) {
      val wi = base + k.U
      when(wi < CkStackWords.U) {
        ckptLineWords(k) := ckptWaitFlat(wi(CkStackIdxBits - 1, 0))
      }
    }
  }.elsewhen(ckptLineIdx >= LPendCnt.U &&
             ckptLineIdx < (LPendCnt + CkStackLines).U) {
    val base = Cat(ckptLineIdx - LPendCnt.U, 0.U(4.W))
    for (k <- 0 until 16) {
      val wi = base + k.U
      when(wi < CkStackWords.U) {
        ckptLineWords(k) := ckptPendCntFlat(wi(CkStackIdxBits - 1, 0))
      }
    }
  }.elsewhen(ckptLineIdx >= LPendMask.U && ckptLineIdx < LPendPc.U) {
    val pLocal = ckptLineIdx - LPendMask.U
    val pLinesPerWarp = Wire(UInt(8.W))
    pLinesPerWarp := (8 * CkPendHalves).U
    val pWarp = Wire(UInt(CkWarpBits.W))
    pWarp := (pLocal / pLinesPerWarp)(CkWarpBits - 1, 0)
    val pRem = Wire(UInt(8.W))
    pRem := pLocal % pLinesPerWarp
    val pEntry = Wire(UInt(3.W))
    pEntry := (pRem / CkPendHalves.U)(2, 0)
    val pHalf = Wire(UInt(1.W))
    pHalf := (pRem % CkPendHalves.U)(0)
    for (k <- 0 until 16) {
      val pIdx = Cat(pHalf, k.U(4.W))
      ckptLineWords(k) := msPendMask(pWarp)(pEntry)(pIdx)
    }
  }.elsewhen(ckptLineIdx >= LPendPc.U && ckptLineIdx < CkStateLines.U) {
    val pLocal = ckptLineIdx - LPendPc.U
    val pLinesPerWarp = Wire(UInt(8.W))
    pLinesPerWarp := (8 * CkPendHalves).U
    val pWarp = Wire(UInt(CkWarpBits.W))
    pWarp := (pLocal / pLinesPerWarp)(CkWarpBits - 1, 0)
    val pRem = Wire(UInt(8.W))
    pRem := pLocal % pLinesPerWarp
    val pEntry = Wire(UInt(3.W))
    pEntry := (pRem / CkPendHalves.U)(2, 0)
    val pHalf = Wire(UInt(1.W))
    pHalf := (pRem % CkPendHalves.U)(0)
    for (k <- 0 until 16) {
      val pIdx = Cat(pHalf, k.U(4.W))
      ckptLineWords(k) := msPendPc(pWarp)(pEntry)(pIdx)
    }
  }

  // Restore apply: write one decoded state line into the architectural state.
  // A2f checkpoints store 32-bit lane-mask words; wave64 rejects checkpoint
  // requests at runtime, and this zero-extending view keeps the unused restore
  // logic well-typed for L=64.
  def ckptMaskWord(x: UInt): UInt =
    if (L <= 32) x(L - 1, 0) else Cat(0.U((L - 32).W), x(31, 0))
  when(ckptFsm === cfRstCommit) {
    when(ckptLineIdx === LWarpMeta.U) {
      for (w <- 0 until W) {
        pc(w) := ckptLineBuf(w * 4 + 0)
        active(w) := ckptMaskWord(ckptLineBuf(w * 4 + 1))
        exited(w) := ckptMaskWord(ckptLineBuf(w * 4 + 2))
        maskDepth(w) := ckptLineBuf(w * 4 + 3)(3, 0)
        barWait(w) := ckptLineBuf(w * 4 + 3)(4)
        barArrived(w) := ckptLineBuf(w * 4 + 3)(5)
      }
    }
    for (i <- 0 until CkPredWords) {
      val line = LPred + i / 16
      val pos = i % 16
      when(ckptLineIdx === line.U) {
        preds(i / 8)(i % 8) := ckptMaskWord(ckptLineBuf(pos))
      }
    }
    for (w <- 0 until W) {
      when(ckptLineIdx === (LUReg + w).U) {
        for (k <- 0 until 16) { uregs(w)(k) := ckptLineBuf(k) }
      }
    }
    when(ckptLineIdx >= LGpr.U && ckptLineIdx < LExit.U) {
      val gLocal = ckptLineIdx - LGpr.U
      val gWarp = Wire(UInt(CkWarpBits.W))
      gWarp := (gLocal / CkGprLinesPerWarp.U)(CkWarpBits - 1, 0)
      val gRem = Wire(UInt(16.W))
      gRem := gLocal % CkGprLinesPerWarp.U
      val gReg = Wire(UInt(GprBits.W))
      gReg := (gRem / CkLaneLines.U)(GprBits - 1, 0)
      val gHalf = Wire(UInt(CkLaneHalfBits.W))
      gHalf := (gRem % CkLaneLines.U)(CkLaneHalfBits - 1, 0)
      for (chunk <- 0 until CkLaneLines) {
        when(gHalf === chunk.U) {
          for (k <- 0 until 16) {
            regs(gWarp)((chunk * 16 + k).U)(gReg) := ckptLineBuf(k)
          }
        }
      }
    }
    when(ckptLineIdx >= LExit.U && ckptLineIdx < LReconv.U) {
      val eLocal = ckptLineIdx - LExit.U
      val eWarp = Wire(UInt(CkWarpBits.W))
      eWarp := (eLocal / CkLaneLines.U)(CkWarpBits - 1, 0)
      val eChunk = Wire(UInt(CkLaneHalfBits.W))
      eChunk := (eLocal % CkLaneLines.U)(CkLaneHalfBits - 1, 0)
      for (chunk <- 0 until CkLaneLines) {
        when(eChunk === chunk.U) {
          for (k <- 0 until 16) {
            exitCodes(eWarp)((chunk * 16 + k).U) := ckptLineBuf(k)
          }
        }
      }
    }
    for (i <- 0 until CkStackWords) {
      val lineR = LReconv + i / 16
      val posR = i % 16
      when(ckptLineIdx === lineR.U) {
        msReconv(i / 8)(i % 8) := ckptLineBuf(posR)
      }
      val lineS = LSaved + i / 16
      when(ckptLineIdx === lineS.U) {
        msSaved(i / 8)(i % 8) := ckptMaskWord(ckptLineBuf(posR))
      }
      val lineW = LWait + i / 16
      when(ckptLineIdx === lineW.U) {
        msWait(i / 8)(i % 8) := ckptMaskWord(ckptLineBuf(posR))
      }
      val lineC = LPendCnt + i / 16
      when(ckptLineIdx === lineC.U) {
        msPendCount(i / 8)(i % 8) := ckptLineBuf(posR)(PendBits - 1, 0)
      }
    }
    when(ckptLineIdx >= LPendMask.U && ckptLineIdx < LPendPc.U) {
      val pLocal = ckptLineIdx - LPendMask.U
      val pLinesPerWarp = Wire(UInt(8.W))
      pLinesPerWarp := (8 * CkPendHalves).U
      val pWarp = Wire(UInt(CkWarpBits.W))
      pWarp := (pLocal / pLinesPerWarp)(CkWarpBits - 1, 0)
      val pRem = Wire(UInt(8.W))
      pRem := pLocal % pLinesPerWarp
      val pEntry = Wire(UInt(3.W))
      pEntry := (pRem / CkPendHalves.U)(2, 0)
      val pHalf = Wire(UInt(1.W))
      pHalf := (pRem % CkPendHalves.U)(0)
      for (k <- 0 until 16) {
        val pIdx = Cat(pHalf, k.U(4.W))
        msPendMask(pWarp)(pEntry)(pIdx) := ckptMaskWord(ckptLineBuf(k))
      }
    }
    when(ckptLineIdx >= LPendPc.U && ckptLineIdx < CkStateLines.U) {
      val pLocal = ckptLineIdx - LPendPc.U
      val pLinesPerWarp = Wire(UInt(8.W))
      pLinesPerWarp := (8 * CkPendHalves).U
      val pWarp = Wire(UInt(CkWarpBits.W))
      pWarp := (pLocal / pLinesPerWarp)(CkWarpBits - 1, 0)
      val pRem = Wire(UInt(8.W))
      pRem := pLocal % pLinesPerWarp
      val pEntry = Wire(UInt(3.W))
      pEntry := (pRem / CkPendHalves.U)(2, 0)
      val pHalf = Wire(UInt(1.W))
      pHalf := (pRem % CkPendHalves.U)(0)
      for (k <- 0 until 16) {
        val pIdx = Cat(pHalf, k.U(4.W))
        msPendPc(pWarp)(pEntry)(pIdx) := ckptLineBuf(k)
      }
    }
  }

  // Main checkpoint/restore FSM.
  switch(ckptFsm) {
    is(cfIdle) {}
    is(cfHalted) {}
    is(cfQuiesce) {
      when(ckptUnsupportedNow) {
        ckptActive := false.B
        ckptFsm := cfIdle
        ckptDonePulse := true.B
        ckptAcceptPulse := false.B
        ckptFaultCodeReg := ckptUnsupportedCode
        ckptSpillCyclesReg := ckptCycleCnt
        ckptSpillBytesReg := 0.U
      }.elsewhen(ckptSafe) {
        ckptFsm := cfCheck
      }.elsewhen(ckptCycleCnt >= ckptQuiesceLimit) {
        ckptActive := false.B
        ckptFsm := cfIdle
        ckptDonePulse := true.B
        ckptAcceptPulse := false.B
        ckptFaultCodeReg := 9.U
        ckptSpillCyclesReg := ckptCycleCnt
        ckptSpillBytesReg := 0.U
      }
    }
    is(cfCheck) {
      when(!ckptConfigOk) {
        ckptActive := false.B
        ckptFsm := cfIdle
        ckptDonePulse := true.B
        ckptAcceptPulse := false.B
        ckptFaultCodeReg := 8.U
        ckptSpillCyclesReg := ckptCycleCnt
        ckptSpillBytesReg := 0.U
      }.elsewhen(!ckptStateBudgetOk) {
        ckptActive := false.B
        ckptFsm := cfIdle
        ckptDonePulse := true.B
        ckptAcceptPulse := false.B
        ckptFaultCodeReg := 6.U
        ckptSpillCyclesReg := ckptCycleCnt
        ckptSpillBytesReg := 0.U
      }.elsewhen(!ckptTotalBudgetOk) {
        ckptActive := false.B
        ckptFsm := cfIdle
        ckptDonePulse := true.B
        ckptAcceptPulse := false.B
        ckptFaultCodeReg := 7.U
        ckptSpillCyclesReg := ckptCycleCnt
        ckptSpillBytesReg := 0.U
      }.otherwise {
        ckptSmemWordsReg := smemHighWater
        ckptLineIdx := 0.U
        ckptWordIdx := 0.U
        ckptWordInLine := 0.U
        for (k <- 0 until 16) { ckptLineBuf(k) := 0.U }
        ckptFsm := cfStateBuild
      }
    }
    is(cfStateBuild) {
      // The whole 16-word line is selected combinationally by ckptLineIdx;
      // capture it and write it as one real 64-byte memory request.
      for (k <- 0 until 16) { ckptLineBuf(k) := ckptLineWords(k) }
      ckptFsm := cfStateWrite
    }
    is(cfStateWrite) {
      ckptSpillReqValid := true.B
      ckptSpillReqWrite := true.B
      ckptSpillReqAddr := ckptBaseReg +
        Cat(ckptLineIdx, 0.U(6.W)).pad(c.addrBits)
      ckptSpillReqData := ckptLineBuf.asUInt
      ckptSpillReqStrb := CkAllBytes
      when(io.spill.req.ready) { ckptFsm := cfStateWait }
    }
    is(cfStateWait) {
      ckptSpillRespReady := true.B
      when(io.spill.resp.valid) {
        when(ckptLineIdx === (CkStateLines - 1).U) {
          when(ckptSmemWordsReg === 0.U) {
            ckptActive := false.B
            ckptHalted := true.B
            ckptFsm := cfHalted
            ckptDonePulse := true.B
            ckptAcceptPulse := true.B
            ckptFaultCodeReg := 0.U
            ckptSpillCyclesReg := ckptCycleCnt
            ckptSpillBytesReg := CkStateBytes.U(32.W) +
              ckptSmemPaddedBytesNow
          }.otherwise {
            ckptLineIdx := 0.U
            ckptWordIdx := 0.U
            ckptWordInLine := 0.U
            for (k <- 0 until 16) { ckptLineBuf(k) := 0.U }
            ckptFsm := cfSmemReadReq
          }
        }.otherwise {
          ckptLineIdx := ckptLineIdx + 1.U
          ckptWordInLine := 0.U
          for (k <- 0 until 16) { ckptLineBuf(k) := 0.U }
          ckptFsm := cfStateBuild
        }
      }
    }
    is(cfSmemReadReq) {
      ckptSreqValid := true.B
      ckptSreqBits := 0.U.asTypeOf(new SmemReq(c))
      ckptSreqBits.write := false.B
      ckptSreqBits.addr := Cat(ckptWordIdx(SmemAddrBits - 3, 0), 0.U(2.W))
      ckptSreqBits.data := 0.U
      ckptSreqBits.strb := 0.U
      when(io.sreq.ready) { ckptFsm := cfSmemReadWait }
    }
    is(cfSmemReadWait) {
      when(io.sresp.valid) {
        ckptLineBuf(ckptWordIdx(3, 0)) := io.sresp.bits.data
        when(ckptWordIdx(3, 0) === 15.U ||
             ckptWordIdx === (ckptSmemWordsReg - 1.U).pad(16)) {
          ckptFsm := cfSmemWrite
        }.otherwise {
          ckptWordIdx := ckptWordIdx + 1.U
          ckptFsm := cfSmemReadReq
        }
      }
    }
    is(cfSmemWrite) {
      val lineStart = ckptWordIdx & ~15.U
      val validWords = ckptSmemWordsReg.pad(16) - lineStart
      val shiftAmt = ((16.U - validWords) << 2)(6, 0)
      val smemStrb = Mux(validWords >= 16.U, CkAllBytes,
        CkAllBytes >> shiftAmt)
      ckptSpillReqValid := true.B
      ckptSpillReqWrite := true.B
      ckptSpillReqAddr := ckptBaseReg + CkSmemOffsetBytes.U(c.addrBits.W) +
        Cat(ckptLineIdx, 0.U(6.W)).pad(c.addrBits)
      ckptSpillReqData := ckptLineBuf.asUInt
      ckptSpillReqStrb := smemStrb
      when(io.spill.req.ready) { ckptFsm := cfSmemWriteWait }
    }
    is(cfSmemWriteWait) {
      ckptSpillRespReady := true.B
      when(io.spill.resp.valid) {
        when(ckptWordIdx === (ckptSmemWordsReg - 1.U).pad(16)) {
          ckptActive := false.B
          ckptHalted := true.B
          ckptFsm := cfHalted
          ckptDonePulse := true.B
          ckptAcceptPulse := true.B
          ckptFaultCodeReg := 0.U
          ckptSpillCyclesReg := ckptCycleCnt
          ckptSpillBytesReg := CkStateBytes.U(32.W) + ckptSmemPaddedBytesNow
        }.otherwise {
          ckptLineIdx := ckptLineIdx + 1.U
          ckptWordIdx := ckptWordIdx + 1.U
          for (k <- 0 until 16) { ckptLineBuf(k) := 0.U }
          ckptFsm := cfSmemReadReq
        }
      }
    }
    is(cfRstHeaderReq) {
      ckptSpillReqValid := true.B
      ckptSpillReqWrite := false.B
      ckptSpillReqAddr := ckptBaseReg
      ckptSpillReqData := 0.U
      ckptSpillReqStrb := 0.U
      when(io.spill.req.ready) { ckptFsm := cfRstHeaderWait }
    }
    is(cfRstHeaderWait) {
      ckptSpillRespReady := true.B
      when(io.spill.resp.valid) {
        val hdr = io.spill.resp.bits.data
        val hw = (0 until 16).map(k => hdr(32 * k + 31, 32 * k))
        val hdrMagic = hw(0) === CkMagic
        val hdrVersion = hw(1) === CkVersion
        val hdrWg = hw(2) === launchReg.wgId
        val hdrCtx = hw(3)(7, 0) === ckptCtxReg.pad(8)
        val hdrCode = hw(4) === launchReg.codeAddr
        val hdrEntry = hw(5) === launchReg.entryPc
        val hdrStateWords = hw(14) === CkStateWords.U(32.W)
        val hdrSmemWords = hw(13)(SmemWordBits - 1, 0)
        val hdrSmemOk = hw(13)(31, SmemWordBits) === 0.U &&
          hdrSmemWords <= SmemTotalWords.U
        val hdrLines = ((hdrSmemWords + 15.U) >> 4)
        val hdrRequired = CkStateBytes.U(32.W) +
          Cat(hdrLines, 0.U(6.W)).pad(32)
        val hdrBudgetOk = ckptBaseAligned && ckptRangeOk &&
          ckptSizeReg =/= 0.U && ckptSizeReg >= hdrRequired
        when(hdrMagic && hdrVersion && hdrWg && hdrCtx && hdrCode &&
             hdrEntry && hdrStateWords && hdrSmemOk && hdrBudgetOk) {
          ckptRestoreSmemWords := hdrSmemWords
          smemHighWater := hdrSmemWords
          ckptRestoreLineIdx := 1.U
          ckptRestoreWordIdx := 0.U
          ckptRestoreWordInLine := 0.U
          ckptRestoreMemIssued := false.B
          ckptRestoreBytesReg := 0.U
          for (k <- 0 until 16) { ckptLineBuf(k) := 0.U }
          ckptFsm := cfRstLineReq
        }.otherwise {
          ckptRestoreActive := false.B
          ckptFsm := cfIdle
          ckptRestoreFaultPulse := true.B
          ckptRestoreFaultCodeReg := Mux(hdrMagic && hdrVersion,
            Mux(hdrBudgetOk, 2.U, 4.U), 1.U)
          faultReg := true.B
          faultCodeReg := 0x5e.U
          faultPcReg := ckptRestorePcReg
          faultLaneReg := 0.U
          faultWarpReg := 0.U
          faultAddrReg := 0.U
          faultAccessReg := 0.U
          for (wb <- 0 until W) {
            exited(wb) := exited(wb) | active(wb)
            active(wb) := 0.U
            maskDepth(wb) := 0.U
            barWait(wb) := false.B
            barArrived(wb) := false.B
          }
        }
      }
    }
    is(cfRstLineReq) {
      ckptSpillReqValid := true.B
      ckptSpillReqWrite := false.B
      ckptSpillReqAddr := ckptBaseReg +
        Cat(ckptRestoreLineIdx, 0.U(6.W)).pad(c.addrBits)
      ckptSpillReqData := 0.U
      ckptSpillReqStrb := 0.U
      when(io.spill.req.ready) { ckptFsm := cfRstLineWait }
    }
    is(cfRstLineWait) {
      ckptSpillRespReady := true.B
      when(io.spill.resp.valid) {
        val ld = io.spill.resp.bits.data
        for (k <- 0 until 16) {
          ckptLineBuf(k) := ld(32 * k + 31, 32 * k)
        }
        ckptRestoreWordInLine := 0.U
        ckptRestoreMemIssued := false.B
        ckptFsm := cfRstCommit
      }
    }
    is(cfRstCommit) {
      // The combinational restore-apply block above writes this line's 16
      // dwords into the architectural state in this cycle.
      when(ckptRestoreLineIdx === (CkStateLines - 1).U) {
        when(ckptRestoreSmemWords === 0.U) {
          ckptRestoreActive := false.B
          ckptFsm := cfIdle
          ckptRestoreDonePulse := true.B
          ckptRestoreBytesReg := CkStateBytes.U(32.W)
        }.otherwise {
          ckptRestoreLineIdx := 0.U
          ckptRestoreWordInLine := 0.U
          ckptRestoreMemIssued := false.B
          for (k <- 0 until 16) { ckptLineBuf(k) := 0.U }
          ckptFsm := cfRstSmemLineReq
        }
      }.otherwise {
        ckptRestoreLineIdx := ckptRestoreLineIdx + 1.U
        ckptRestoreWordInLine := 0.U
        for (k <- 0 until 16) { ckptLineBuf(k) := 0.U }
        ckptFsm := cfRstLineReq
      }
    }
    is(cfRstSmemLineReq) {
      ckptSpillReqValid := true.B
      ckptSpillReqWrite := false.B
      ckptSpillReqAddr := ckptBaseReg + CkSmemOffsetBytes.U(c.addrBits.W) +
        Cat(ckptRestoreLineIdx, 0.U(6.W)).pad(c.addrBits)
      ckptSpillReqData := 0.U
      ckptSpillReqStrb := 0.U
      when(io.spill.req.ready) { ckptFsm := cfRstSmemLineWait }
    }
    is(cfRstSmemLineWait) {
      ckptSpillRespReady := true.B
      when(io.spill.resp.valid) {
        val ld = io.spill.resp.bits.data
        for (k <- 0 until 16) {
          ckptLineBuf(k) := ld(32 * k + 31, 32 * k)
        }
        ckptRestoreWordInLine := 0.U
        ckptRestoreMemIssued := false.B
        ckptFsm := cfRstSmemCommit
      }
    }
    is(cfRstSmemCommit) {
      val wordNow = Cat(ckptRestoreLineIdx, ckptRestoreWordInLine)
      when(wordNow < ckptRestoreSmemWords.pad(15)) {
        ckptFsm := cfRstSmemWriteReq
      }.otherwise {
        ckptRestoreActive := false.B
        ckptFsm := cfIdle
        ckptRestoreDonePulse := true.B
        ckptRestoreBytesReg := CkStateBytes.U(32.W) +
          (ckptRestoreLineIdx << 6).pad(32)
      }
    }
    is(cfRstSmemWriteReq) {
      val wordNow = Cat(ckptRestoreLineIdx, ckptRestoreWordInLine)
      ckptSreqValid := true.B
      ckptSreqBits := 0.U.asTypeOf(new SmemReq(c))
      ckptSreqBits.write := true.B
      ckptSreqBits.addr := Cat(wordNow(SmemAddrBits - 3, 0), 0.U(2.W))
      ckptSreqBits.data := ckptLineBuf(ckptRestoreWordInLine)
      ckptSreqBits.strb := "hf".U(4.W)
      when(io.sreq.ready) { ckptFsm := cfRstSmemWriteWait }
    }
    is(cfRstSmemWriteWait) {
      when(io.sresp.valid) {
        val lastInLine = ckptRestoreWordInLine === 15.U

        when(lastInLine) {
          val smemLines = ((ckptRestoreSmemWords + 15.U) >> 4)
          when(ckptRestoreLineIdx + 1.U >= smemLines.pad(11)) {
            ckptRestoreActive := false.B
            ckptFsm := cfIdle
            ckptRestoreDonePulse := true.B
            ckptRestoreBytesReg := CkStateBytes.U(32.W) +
              (smemLines << 6).pad(32)
          }.otherwise {
            ckptRestoreLineIdx := ckptRestoreLineIdx + 1.U
            ckptRestoreWordInLine := 0.U
            for (k <- 0 until 16) { ckptLineBuf(k) := 0.U }
            ckptFsm := cfRstSmemLineReq
          }
        }.otherwise {
          val nextWord = Cat(ckptRestoreLineIdx, ckptRestoreWordInLine) + 1.U
          when(nextWord >= ckptRestoreSmemWords.pad(15)) {
            ckptRestoreActive := false.B
            ckptFsm := cfIdle
            ckptRestoreDonePulse := true.B
            ckptRestoreBytesReg := CkStateBytes.U(32.W) +
              (ckptRestoreLineIdx << 6).pad(32) + 64.U
          }.otherwise {
            ckptRestoreWordInLine := ckptRestoreWordInLine + 1.U
            ckptFsm := cfRstSmemCommit
          }
        }
      }
    }
  }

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

  // 64-bit integer ALU operand checks. Pair bases are even; uniform pairs
  // must fit UR0..UR15 (base <= 14) and uniform scalars UR0..UR15.
  def pairOk(addr: UInt, uni: Bool): Bool =
    !addr(0) && Mux(uni, addr <= 14.U, addr <= 30.U)
  // G2.10: 128-bit operands are even-base four-register GPR/UR windows
  // (GPR base <= 28, UR base <= 12).
  def quadOk(addr: UInt, uni: Bool): Bool =
    !addr(0) && Mux(uni, addr <= 12.U, addr <= 28.U)
  def scalarOk(addr: UInt, uni: Bool): Bool = !uni || addr <= 15.U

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

  /** Assemble the decoded texture request payload for the current warp.
    * Shared by the default single-TMU path and the opt-in multi-slice path so
    * both drive identical texel/LOD/format/fault semantics. */
  def assembleTexReq(bits: TexReq, descAddr: UInt): Unit = {
    bits.tld := d.opBase === ISA.Tex.TLD.U
    bits.txl := d.opBase === ISA.Tex.TXL.U
    bits.grad := d.opBase === ISA.Tex.TEX_GRAD.U ||
      d.opBase === ISA.Tex.TEX_CUBE.U
    bits.cubeGrad := d.opBase === ISA.Tex.TEX_CUBE.U
    bits.descAddr := descAddr
    bits.laneMask := execMask
    for (l <- 0 until L) {
      bits.u(l) := aVal(l)
      bits.v(l) := srcVal((d.ra +& 1.U)(4, 0), d.raUni, l)
      // G6.6k cube direction Z component: additive slot ra+6.  Ignored by
      // non-cube descriptors (where TEX.GRAD compare still uses ra+6 as dref).
      bits.z(l) := srcVal((d.ra +& 6.U)(4, 0), d.raUni, l)
      bits.lod(l) := srcVal((d.ra +& 2.U)(4, 0), d.raUni, l)
      bits.dxu(l) := srcVal((d.ra +& 2.U)(4, 0), d.raUni, l)
      bits.dxv(l) := srcVal((d.ra +& 3.U)(4, 0), d.raUni, l)
      bits.dyu(l) := srcVal((d.ra +& 4.U)(4, 0), d.raUni, l)
      bits.dyv(l) := srcVal((d.ra +& 5.U)(4, 0), d.raUni, l)
      // G6.6p volume W gradients: TEX.GRAD's rc names the first of two F32
      // registers (ddx_w, ddy_w); non-volume paths ignore these fields.
      bits.dxw(l) := Mux(d.opBase === ISA.Tex.TEX_GRAD.U,
        srcVal(d.rc, false.B, l), 0.U)
      bits.dyw(l) := Mux(d.opBase === ISA.Tex.TEX_GRAD.U,
        srcVal((d.rc +& 1.U)(4, 0), false.B, l), 0.U)
      // Compare reference: ra+6 for TEX.GRAD (ra+2..ra+5 are gradients),
      // ra+3 for TXL (ra+2 is the LOD), ra+2 for TEX.
      bits.dref(l) := MuxLookup(d.opBase, srcVal((d.ra +& 2.U)(4, 0),
        d.raUni, l))(Seq(
          ISA.Tex.TXL.U -> srcVal((d.ra +& 3.U)(4, 0), d.raUni, l),
          ISA.Tex.TEX_GRAD.U -> srcVal((d.ra +& 6.U)(4, 0), d.raUni, l),
          ISA.Tex.TEX_CUBE.U -> srcVal(d.rc, false.B, l)))
      bits.drefRc(l) := srcVal(d.rc, false.B, l)
      // G6.6j array layer coordinate: additive slot ra+7 (F32 for TEX/TXL/
      // TEX.GRAD, signed i32 for TLD).  Non-arrayed descriptors ignore it.
      bits.layer(l) := srcVal((d.ra +& 7.U)(4, 0), d.raUni, l)
      val texImm = d.imm.asUInt
      bits.bias(l) := Mux(texImm(5),
        srcVal(texImm(4, 0), false.B, l), 0.U(32.W))
    }
    bits.cachePolicy := (if (c.shaderCachePolicy) {
      Cat(d.sat, d.absA, d.negA)
    } else 0.U(3.W))
  }

  when(state === sExec) {
    when(!longActive || longMem) {
    switch(execCls) {
      is(ISA.CLS_ALU.U) {
        when(d.opBase === ISA.Alu.IMAD_WIDE.U) {
          val bad = d.immForm || d.rdUni || !pairOk(d.rd, false.B) ||
            !pairOk(d.rc, false.B) || !scalarOk(d.ra, d.raUni) ||
            !scalarOk(d.rb, d.rbUni)
          when(bad) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.otherwise { writeAlu64Pair() }
        }.elsewhen(d.opBase === ISA.Alu.IADD64.U ||
          d.opBase === ISA.Alu.ISUB64.U) {
          val bad = d.immForm || d.rdUni || !pairOk(d.rd, false.B) ||
            !pairOk(d.ra, d.raUni) || !pairOk(d.rb, d.rbUni)
          when(bad) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.otherwise { writeAlu64Pair() }
        }.elsewhen(d.opBase === ISA.Alu.SETP_EQ64.U) {
          val bad = d.immForm || d.rdUni || d.rd >= 8.U ||
            !pairOk(d.ra, d.raUni) || !pairOk(d.rb, d.rbUni)
          when(bad) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.otherwise {
            writePred(d.rd, (0 until L).map(l => alu64Cmp(l)))
          }
        }.elsewhen(d.opBase >= ISA.Alu.SETP_EQ.U && d.opBase <= ISA.Alu.SETP_GE.U) {
          writePred(d.rd, (0 until L).map(l => aluCmp(l)))
        }.otherwise {
          wrData := aluY
          wrEn := true.B
        }
      }
      is(ISA.CLS_FP.U) {
        if (Wave64On) {
          faultThis := true.B
          faultCodeThis := 1.U
        } else {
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
                exitCodes(w)(l) := Mux(execColActive, colRole(8, l),
                  srcVal(d.rd, false.B, l))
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
            }.otherwise {
              // A fence owns the whole LSU: it waits until every wiring slot
              // has drained. If another access is in flight, park this warp and
              // retry; otherwise start the bounded ordering point. The weak
              // profile makes RELAXED a no-op, implements one-sided ACQ/REL,
              // drains the issuing warp's store buffer for release, pulses a
              // local L1D visibility invalidate for CTA-acquire, and uses the
              // top-level L2 flush + L1D invalidate handshake for GPU/SYS.
              val fenceLsuBusy =
                if (c.tmuSlices > 1) lsuBusy || tmuBusyAny else lsuBusy
              if (weakOn) {
                val fenceOrder = d.imm.asUInt(4, 3)
                when(fenceLsuBusy) {
                  memBlocked(w) := true.B
                  state := sIdle
                }.elsewhen(fenceOrder === 1.U) {
                  // MEMBAR.RELAXED.<scope>: legal, orders nothing.
                  pc(w) := nextPc
                  state := sIdle
                }.otherwise {
                  fenceActive := true.B
                  fenceWarp := w
                  fenceReq(w) := false.B
                  fenceHold(w) := 32767.U
                  weakFenceScope.get := scope
                  weakFenceOrder.get := fenceOrder
                  weakFencePhase.get := 0.U
                  weakFenceHold.get := 0.U
                  fenceDbgSeen := fenceDbgSeen | 1.U
                  sbDispatch(w) := true.B
                  pc(w) := nextPc
                  state := sIdle
                }
              } else {
                when(fenceLsuBusy) {
                  memBlocked(w) := true.B
                  state := sIdle
                }.otherwise {
                  fenceActive := true.B
                  fenceWarp := w
                  fenceReq(w) := true.B
                  fenceHold(w) := 32767.U
                  fenceDbgSeen := fenceDbgSeen | 1.U
                  sbDispatch(w) := true.B
                  pc(w) := nextPc
                  state := sIdle
                }
              }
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
            d.opBase =/= ISA.Ctrl.BSYNC.U && d.opBase =/= ISA.Ctrl.MEMBAR.U) {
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
        }.elsewhen(scalarOn.B && op >= 23.U && op <= 31.U) {
          // A3.2 bounded scalar/uniform datapath and export instruction.
          // Uniform ops execute once per warp with reserved fields checked;
          // only the opt-in profile decodes them (otherwise the default
          // `otherwise` branch faults code 1 exactly as before).
          val isExport = op === 31.U
          val commonBad = d.predEn || d.predInv || d.pred =/= 0.U ||
            d.sat || d.typ =/= 0.U || d.absA || d.negA || d.absB ||
            d.negB || d.rc =/= 0.U
          val aluBad = commonBad || !d.rdUni || d.rd > 15.U ||
            !d.raUni || d.ra > 15.U ||
            Mux(d.immForm, d.rb =/= 0.U || d.rbUni,
              !d.rbUni || d.rb > 15.U)
          val expBad = commonBad || d.immForm || !d.raUni || d.ra > 15.U ||
            d.rd =/= 0.U || d.rdUni || d.rb =/= 0.U || d.rbUni ||
            d.imm.asUInt > 0xFFFF.U
          if (uniformDed) {
            // Dedicated uniform scheduler: present the pre-read operands on
            // the per-slice request port; the response writes URd and advances
            // the PC.
            val uBad = Mux(isExport, expBad, aluBad)
            when(uBad) {
              faultThis := true.B
              faultCodeThis := 1.U
              scalarRejectEvent := true.B
              scalarLastEvent := true.B
              scalarLastKind := 2.U
              scalarLastOp := op
              scalarLastData := d.imm.asUInt(15, 0)
            }.otherwise {
              uniformReqValid.get := true.B
              val urq = uniformReqBits.get
              urq.op := op
              urq.a := scalarAVal
              urq.b := scalarBVal
              urq.rd := (Mux(isExport, 0.U, d.rd(3, 0))).pad(7)
              urq.warp := globalWarpOf(w).pad(4)
              urq.reads := (Mux(!isExport && d.ra =/= 0.U, 1.U(2.W), 0.U) +
                Mux(!isExport && !d.immForm && d.rb =/= 0.U, 1.U(2.W), 0.U))
              urq.isExport := isExport
              urq.tag := d.imm.asUInt(15, 0)
            }
          } else {
          when(isExport) {
            when(expBad) {
              faultThis := true.B
              faultCodeThis := 1.U
              scalarRejectEvent := true.B
              scalarLastEvent := true.B
              scalarLastKind := 2.U
              scalarLastOp := op
              scalarLastData := d.imm.asUInt(15, 0)
            }.elsewhen(!scalarExportEnable) {
              faultThis := true.B
              faultCodeThis := 8.U
              scalarRejectEvent := true.B
              scalarLastEvent := true.B
              scalarLastKind := 2.U
              scalarLastOp := op
              scalarLastData := d.imm.asUInt(15, 0)
            }.otherwise {
              scalarReqValid := true.B
              scalarReqValue := scalarAVal
              scalarReqTag := d.imm.asUInt(15, 0)
              scalarReqWarp := w.pad(4)
              when(scalarReqReady) {
                scalarExportFire := true.B
                scalarLastEvent := true.B
                scalarLastKind := 1.U
                scalarLastOp := op
                scalarLastAux := w.pad(4)
                scalarLastData := d.imm.asUInt(15, 0)
              }.otherwise {
                scalarExportHold := true.B
              }
            }
          }.otherwise {
            when(aluBad) {
              faultThis := true.B
              faultCodeThis := 1.U
              scalarRejectEvent := true.B
              scalarLastEvent := true.B
              scalarLastKind := 2.U
              scalarLastOp := op
              scalarLastData := d.imm.asUInt(15, 0)
            }.otherwise {
              when(d.rd =/= 0.U) {
                uregs(w)(d.rd(3, 0)) := scalarResult
              }
              scalarAluExec := true.B
              scalarAluReads := Mux(d.ra =/= 0.U, 1.U(3.W), 0.U) +
                Mux(!d.immForm && d.rb =/= 0.U, 1.U(3.W), 0.U)
              scalarLastEvent := true.B
              scalarLastKind := 0.U
              scalarLastOp := op
              scalarLastAux := d.rd(3, 0)
              scalarLastData := scalarResult(15, 0)
            }
          }
          }
        }.otherwise {
          faultThis := true.B
          faultCodeThis := 1.U
        }
      }
      is(ISA.CLS_MEM.U) {
        when(execOpBase === ISA.Mem.PREFETCH.U || execOpBase === ISA.Mem.CCTL.U) {
          pc(w) := nextPc
          state := sIdle
        }.elsewhen(isMemOp(execOpBase)) {
          val memRa = Mux(longMem, li.ra(GprBits - 1, 0), d.ra.pad(GprBits))
          val memRaUni = Mux(longMem, false.B, d.raUni)
          val memRb = Mux(longMem, li.rb(GprBits - 1, 0), d.rb.pad(GprBits))
          val memRbUni = Mux(longMem, false.B, d.rbUni)
          val memRc = Mux(longMem, 0.U(GprBits.W), d.rc.pad(GprBits))
          val memRd = Mux(longMem, li.rd(GprBits - 1, 0), d.rd.pad(GprBits))
          val memRdUni = Mux(longMem, false.B, d.rdUni)
          val memTyp = Mux(longMem, ISA.TYP_128.U, d.typ)
          val memImm32 = Mux(longMem, li.imm32, d.imm.pad(32).asUInt)
          val memImm64 = Mux(longMem, li.imm32.asSInt.pad(64).asUInt,
            d.imm.pad(64).asUInt)
          val isAtomic = execOpBase === ISA.Mem.ATOM.U ||
            execOpBase === ISA.Mem.RED.U || execOpBase === ISA.Mem.ATOMS.U
          // The atomic selector shares imm18[2:0] with the byte offset, so
          // bits 17:3 must be zero (docs/01-isa.md §6).  Global 32-bit
          // ATOM/RED/ATOMS support every selector; the bounded 64-bit global
          // subset is ADD/EXCH/CAS for ATOM and ADD/EXCH for RED.  Shared
          // 64-bit atomics and other widths/selectors fault loudly (code 1).
          val isAtomic32 = isAtomic &&
            (memTyp === ISA.TYP_U32.U || memTyp === ISA.TYP_S32.U)
          val isAtomic64 = isAtomic && memTyp === ISA.TYP_U64.U
          val atomicSel = d.imm.asUInt(2, 0)
          // All eight selectors are implemented for 64-bit ATOM/RED/ATOMS;
          // the `.S64` signed modifier (sat bit) is defined for MIN/MAX only.
          val sel64SignedOk = atomicSel === AtomOp.MIN.U ||
            atomicSel === AtomOp.MAX.U
          val badAtomic = isAtomic && !isAtomic32 && !isAtomic64
          val badAtomic64 = isAtomic64 && d.sat && !sel64SignedOk
          val badAtomicOffset = isAtomic && d.imm.asUInt(17, 3) =/= 0.U
          // 64/128-bit accesses use an even register-pair / four-register
          // window and must be naturally aligned (docs/01-isa.md §6).  The
          // emulator rejects misaligned wide accesses with MISALIGNED_ACCESS;
          // narrow sub-word accesses keep the permissive RTL shift path.
          val isWide64 = memTyp === ISA.TYP_U64.U
          val isWide128 = memTyp === ISA.TYP_128.U
          // The dedicated 64-bit shared opcodes (18/19) are stores/loads just
          // like the `.U64` forms of the ordinary opcodes: they share the
          // 8-byte, even-pair and shared-space rules.
          val isStoreOp = execOpBase === ISA.Mem.STG.U || execOpBase === ISA.Mem.ST.U ||
            execOpBase === ISA.Mem.STS.U || execOpBase === ISA.Mem.STS64.U
          val isLoadOp = execOpBase === ISA.Mem.LDG.U || execOpBase === ISA.Mem.LD.U ||
            execOpBase === ISA.Mem.LDS.U || execOpBase === ISA.Mem.LDS64.U ||
            execOpBase === ISA.Mem.LDC.U
          val isGlobalBaseOp = execOpBase === ISA.Mem.LDG.U ||
            execOpBase === ISA.Mem.STG.U || execOpBase === ISA.Mem.LD.U ||
            execOpBase === ISA.Mem.ST.U || execOpBase === ISA.Mem.ATOM.U ||
            execOpBase === ISA.Mem.RED.U
          val isScalarBaseOp = execOpBase === ISA.Mem.LDS.U ||
            execOpBase === ISA.Mem.STS.U || execOpBase === ISA.Mem.LDS64.U ||
            execOpBase === ISA.Mem.STS64.U || execOpBase === ISA.Mem.ATOMS.U
          // G2.10 bounds 128-bit memory to the global LDG/STG/LD/ST forms;
          // shared (LDS/STS), constant-bank (LDC) and async 128-bit forms
          // fault loudly with ILLEGAL_INSTRUCTION.
          val badWide128 = isWide128 && !isGlobalBaseOp
          // 64/128-bit destinations/sources are aligned GPR pairs/windows; a
          // narrow load/store/atomic destination uses a GPR or UR field. Global
          // bases are always aligned even pairs (GPR or uniform); shared bases
          // are scalar GPR/UR operands.
          val loadWindowOk = Mux(isWide128,
            !d.rdUni && quadOk(d.rd, false.B),
            Mux(isWide64, !d.rdUni && !d.rd(0) && d.rd <= 30.U,
              !isLoadOp || Mux(d.rdUni, d.rd <= 15.U, true.B)))
          val storeWindowOk = Mux(isWide128,
            quadOk(d.rb, d.rbUni),
            Mux(isWide64, pairOk(d.rb, d.rbUni),
              scalarOk(d.rb, d.rbUni)))
          val longVecOkRd = li.rd(1, 0) === 0.U &&
            li.rd <= (GPR - 4).U(8.W)
          val longVecOkRb = li.rb(1, 0) === 0.U &&
            li.rb <= (GPR - 4).U(8.W)
          val longPairOk = li.ra(0) === 0.U &&
            li.ra <= (GPR - 2).U(8.W)
          val longWinOk = longPairOk &&
            Mux(li.op === RfLongInst.MEM_VLD.U, longVecOkRd, longVecOkRb)
          val longFlagsOk = Mux(li.op === RfLongInst.MEM_VLD.U,
            (li.flags === RfLongInst.MEM_ORDER_RELAXED.U ||
              li.flags === RfLongInst.MEM_ORDER_ACQ.U) &&
              li.rb === 0.U && li.rc === 0.U,
            Mux(li.op === RfLongInst.MEM_VST.U,
              (li.flags === RfLongInst.MEM_ORDER_RELAXED.U ||
                li.flags === RfLongInst.MEM_ORDER_REL.U) &&
                li.rd === 0.U && li.rc === 0.U,
              false.B))
          val longMemBad = longMem && (
            li.typ =/= ISA.TYP_128.U || li.op > RfLongInst.MEM_VST.U ||
              li.scope > 2.U || li.rd >= GPR.U || li.ra >= GPR.U ||
              li.rb >= GPR.U || li.rc >= GPR.U ||
              li.round =/= 0.U || li.cacheop =/= 0.U ||
              li.aux =/= 0.U || li.absneg =/= 0.U ||
              !longWinOk || !longFlagsOk)
          val windowOk = Mux(longMem, longWinOk,
            Mux(isStoreOp, storeWindowOk,
              Mux(isLoadOp, loadWindowOk, true.B)))
          val baseOk = Mux(longMem, longPairOk,
            (!isGlobalBaseOp || pairOk(d.ra, d.raUni)) &&
              (!isScalarBaseOp || !d.raUni || d.ra <= 15.U))
          // 64-bit atomics use aligned even pairs: destination old value for
          // ATOM/ATOMS, operand for every form, and CAS compare value.
          val atomicHasRd = execOpBase === ISA.Mem.ATOM.U ||
            execOpBase === ISA.Mem.ATOMS.U
          val atomicWideOk = !isAtomic64 || (
            (!atomicHasRd ||
              (!d.rdUni && !d.rd(0) && d.rd <= 30.U)) &&
            pairOk(d.rb, d.rbUni) &&
            (!(atomicSel === AtomOp.CAS.U) || pairOk(d.rc, false.B)))
          val scopedLoadOp = scopedMemDecode &&
            d.opBase === ISA.Sys.SCOPED_LDG.U
          val scopedStoreOp = scopedMemDecode &&
            d.opBase === ISA.Sys.SCOPED_STG.U
          val scopedAtomicOp = scopedMemDecode && (
            d.opBase === ISA.Sys.SCOPED_ATOM.U ||
              d.opBase === ISA.Sys.SCOPED_RED.U ||
              d.opBase === ISA.Sys.SCOPED_ATOMS.U)
          val scopedLoadStore = scopedMemDecode &&
            (scopedLoadOp || scopedStoreOp)
          // The bounded slice supports 32-bit scoped loads/stores and the
          // existing 32/64-bit scoped atomics; other widths/scopes/orders
          // fault loudly (code 1).
          val scopedWidthOk = !scopedLoadStore ||
            d.typ === ISA.TYP_U32.U || d.typ === ISA.TYP_S32.U
          val scopedOrderOk = !scopedLoadOp && !scopedStoreOp ||
            (scopedLoadOp && scopedOrder <= 1.U) ||
            (scopedStoreOp && (scopedOrder === 0.U || scopedOrder === 2.U))
          val scopedFieldBad = scopedMemDecode && (
            d.sat || d.immForm || scopedScope > 2.U || !scopedOrderOk)
          val scopedLoadStoreBad = scopedLoadStore && (
            !scopedWidthOk || d.rdUni || d.rc =/= 0.U ||
              (scopedStoreOp && d.rd =/= 0.U) || !scopedOrderOk)
          val scopedAtomicBad = scopedAtomicOp && (
            ((d.opBase === ISA.Sys.SCOPED_ATOM.U ||
              d.opBase === ISA.Sys.SCOPED_ATOMS.U) && d.rdUni) ||
              (d.opBase === ISA.Sys.SCOPED_RED.U &&
                (d.rd =/= 0.U || d.rdUni)))
          val scopedBad = scopedMemDecode &&
            (scopedFieldBad || scopedLoadStoreBad || scopedAtomicBad)
          // S5.3: in-instruction cache-policy sideband. Logical global
          // non-atomic LDG/STG/LD/ST carry it in rc[2:0] (rc[4:3] reserved
          // zero); TEX/TLD/TXL/TEX.GRAD/TEX.CUBE carry it in
          // {sat, absA, negA} with {absB, negB} reserved zero. Only the
          // opt-in shaderCachePolicy profile decodes these bits; reserved
          // encodings/fields fault loudly code 1.
          val isGlobalLogical = !isAtomic && (
            execOpBase === ISA.Mem.LDG.U || execOpBase === ISA.Mem.STG.U ||
              execOpBase === ISA.Mem.LD.U || execOpBase === ISA.Mem.ST.U ||
              execOpBase === ISA.Mem.LDG128.U || execOpBase === ISA.Mem.STG128.U)
          val memPolicyRaw = if (c.shaderCachePolicy) {
            Mux(isGlobalLogical, d.rc(2, 0), 0.U(3.W))
          } else 0.U(3.W)
          val memPolicyBad = if (c.shaderCachePolicy) {
            isGlobalLogical && (d.rc(4, 3) =/= 0.U || d.rc(2, 0) >= 4.U)
          } else false.B
          val weakBaseFault = !windowOk || !baseOk || !atomicWideOk ||
            badWide128 || scopedBad || longMemBad
          val weakAtomicFault = badAtomic || badAtomic64 || badAtomicOffset ||
            memPolicyBad
          // The opt-in weak profile inserts buffered-store / release-drain /
          // acquire-visibility steps before the shared memory-slot path.
          val scopedRelaxedStore = if (weakOn) {
            scopedStoreOp && scopedOrder === 0.U
          } else false.B
          val scopedNeedsRelease = if (weakOn) {
            scopedMemDecode && (scopedOrder === 2.U || scopedOrder === 3.U)
          } else false.B
          val scopedNeedsAcquire = if (weakOn) {
            scopedMemDecode && (scopedOrder === 1.U || scopedOrder === 3.U)
          } else false.B
          val weakBufEmptyW = if (weakOn) {
            !weakBuf.get(w)(0).valid && !weakBuf.get(w)(1).valid
          } else true.B
          val weakBufFullW = if (weakOn) {
            weakBuf.get(w)(0).valid && weakBuf.get(w)(1).valid
          } else false.B
          val weakAcqReadyW = if (weakOn) weakSyncReady.get(w) else true.B
          val weakDrainActiveW = if (weakOn) weakDrainActive.get else false.B
          val weakDrainReqW = if (weakOn) weakDrainReq.get(w) else false.B
          def normalMemPath(): Unit = {
            when(memAdmitBlocked) {
              // No slot can take this access (or atomics/fences need the whole
              // LSU): park this warp and retry once a slot retires.
              memBlocked(w) := true.B
              state := sIdle
            }.otherwise {
            val allocSlot = PriorityEncoder(
              VecInit((0 until NS).map(s => !mValid(s)))).pad(SlotIdxW)
            val isStore = execOpBase === ISA.Mem.STG.U || execOpBase === ISA.Mem.ST.U ||
              execOpBase === ISA.Mem.STS.U || execOpBase === ISA.Mem.STS64.U
            val isShared = execOpBase === ISA.Mem.LDS.U || execOpBase === ISA.Mem.LDS64.U ||
              execOpBase === ISA.Mem.STS.U || execOpBase === ISA.Mem.STS64.U ||
              execOpBase === ISA.Mem.ATOMS.U
            val isConst = execOpBase === ISA.Mem.LDC.U
            val off32 = Mux(isAtomic, 0.U(32.W), memImm32)
            val off64 = Mux(isAtomic, 0.U(64.W), memImm64)
            val badAlign = Wire(Vec(L, Bool()))
            val addrNow = Wire(Vec(L, UInt(c.addrBits.W)))
            for (l <- 0 until L) { badAlign(l) := false.B }
            for (l <- 0 until L) {
              val lo = Mux(execColActive, colRole(0, l),
                srcVal(memRa, memRaUni, l))
              val hi = Mux(execColActive, colRole(1, l),
                srcVal((memRa +& 1.U)(GprBits - 1, 0), memRaUni, l))
              val addr64 = Cat(hi, lo) + off64
              val addr = Mux(isConst, launchReg.constAddr + memImm32,
                Mux(isShared, lo + off32, addr64(c.addrBits - 1, 0)))
              addrNow(l) := addr
              mAddr(allocSlot)(l) := addr
              // Keep the full 64-bit virtual address for translation. Shared
              // and constant accesses never reach the MMU, so their value
              // here is irrelevant (but defined to avoid a latch).
              mVaddr(allocSlot)(l) := addr64
              // Source words for a 64/128-bit store.  A 128-bit store reads
              // all four registers per lane; a 64-bit store honours rbUni.
              for (k <- 0 until 4) {
                val uni = Mux(longMem, false.B,
                  Mux(isWide128, d.rbUni,
                    if (k == 0) d.rbUni else Mux(isWide64, d.rbUni, false.B)))
                val colBRole = if (k == 0) 2 else if (k == 1) 3 else if (k == 2) 6 else 7
                mStoreW(allocSlot)(l)(k) := Mux(execColActive,
                  colRole(colBRole, l),
                  srcVal((memRb +& k.U)(GprBits - 1, 0), uni, l))
              }
              // Narrow stores read their data combinationally from the
              // register file: `mStoreW` is a register, so reading it back
              // in the same decode would latch the previous instruction's
              // word.  Wide stores use the captured quad/pair above.
              mStore(allocSlot)(l) := Mux(execColActive, colRole(2, l),
                srcVal(memRb, memRbUni, l))
              // 64-bit CAS compares an aligned pair; the low word is all a
              // 32-bit CAS consumes.
              mCmp(allocSlot)(l) := Mux(execColActive,
                Cat(colRole(5, l), colRole(4, l)),
                Cat(srcVal((memRc +& 1.U)(GprBits - 1, 0), false.B, l),
                  srcVal(memRc, false.B, l)))
              mExec(allocSlot)(l) := execMask(l)
              mServed(allocSlot)(l) := false.B
              mLd(allocSlot)(l) := 0.U
              for (k <- 0 until 4) { mLdW(allocSlot)(l)(k) := 0.U }
              badAlign(l) := execMask(l) && (
                (memTyp === ISA.TYP_U64.U && addr(2, 0) =/= 0.U) ||
                  (memTyp === ISA.TYP_128.U && addr(3, 0) =/= 0.U))
            }
            // Same-word own-store coherence: a load from this warp that
            // overlaps a buffered relaxed store drains that store first (a
            // per-warp FIFO, so all older entries drain ahead of it).
            val weakLoadWordHit = if (weakOn) {
              val hitByEntry = (0 until WeakBufDepth).map { di =>
                val ent = weakBuf.get(w)(di)
                val entAny = (0 until L).map { j =>
                  ent.laneMask(j) && (0 until L).map { l =>
                    execMask(l) &&
                      ent.addr(j)(c.addrBits - 1, 2) ===
                        addrNow(l)(c.addrBits - 1, 2)
                  }.reduce(_ || _)
                }.reduce(_ || _)
                ent.valid && entAny
              }.reduce(_ || _)
              isLoadOp && !isAtomic && !isShared && !isConst && hitByEntry
            } else false.B
            if (c.smemBytes >= 4) {
              val smemWordsTouched = MuxLookup(memTyp, 1.U(3.W))(
                Seq(6.U -> 2.U(3.W), 7.U -> 4.U(3.W)))
              val smemEnd = Wire(Vec(L, UInt(SmemWordBits.W)))
              for (l <- 0 until L) {
                val widx = addrNow(l)(SmemAddrBits - 1, 2)
                val end = widx.pad(SmemWordBits) + smemWordsTouched.pad(SmemWordBits)
                smemEnd(l) := Mux(execMask(l) && isShared, end,
                  smemHighWater)
              }
              val maxEnd = smemEnd.reduce((a, b) => Mux(a > b, a, b))
              val capped = Mux(maxEnd > SmemTotalWords.U(SmemWordBits.W),
                SmemTotalWords.U(SmemWordBits.W), maxEnd)
              when(isShared && execMask.orR && !faultThis &&
                   !memAdmitBlocked) {
                when(capped > smemHighWater) { smemHighWater := capped }
              }
            }
            mOp(allocSlot) := execOpBase
            mRd(allocSlot) := memRd
            mRdUni(allocSlot) := memRdUni
            mTyp(allocSlot) := memTyp
            mIsShared(allocSlot) := isShared
            mIsConst(allocSlot) := isConst
            mAtomic(allocSlot) := isAtomic
            mAtomicOp(allocSlot) := d.imm.asUInt(2, 0)
            mAtomicSigned(allocSlot) := memTyp(0) || (isWide64 && d.sat)
            mCachePolicy(allocSlot) := memPolicyRaw
            mLane(allocSlot) := 0.U
            mWord(allocSlot) := 0.U
            when(weakLoadWordHit) {
              if (weakOn) {
                when(!weakDrainActive.get && !weakDrainReq.get(w)) {
                  weakDrainReq.get(w) := true.B
                }
              }
              memBlocked(w) := true.B
              state := sIdle
            }.elsewhen(badAlign.reduce(_ || _)) {
              val firstBad = PriorityEncoder(badAlign.asUInt)
              faultThis := true.B
              faultCodeThis := 2.U
              faultLaneThis := firstBad.pad(6)
              faultAddrThis := addrNow(firstBad).pad(64)
              faultAccessThis := Mux(isStore, 2.U, 1.U)
            }.otherwise {
              // Allocate the slot. Only this warp's scoreboard entry becomes
              // pending; other warps stay eligible.
              mValid(allocSlot) := true.B
              mWarp(allocSlot) := w
              mBusy(allocSlot) := false.B
              mInst(allocSlot) := instReg
              mPhase(allocSlot) := 0.U
              mXlValid(allocSlot) := false.B
              mXlPaddr(allocSlot) := 0.U
              mBankCounted(allocSlot) := false.B
              if (weakOn) {
                mDrain.get(allocSlot) := false.B
                when(scopedNeedsAcquire) { weakSyncReady.get(w) := false.B }
              }
              sbDispatch(w) := true.B
            }
            state := sIdle
            }
          }
          if (weakOn) {
            when(weakBaseFault) {
              faultThis := true.B
              faultCodeThis := 1.U
            }.elsewhen(weakAtomicFault) {
              faultThis := true.B
              faultCodeThis := 1.U
            }.elsewhen(scopedRelaxedStore) {
              when(execMask === 0.U) {
                pc(w) := nextPc
                state := sIdle
              }.elsewhen(memAdmitBlocked) {
                memBlocked(w) := true.B
                state := sIdle
              }.elsewhen(weakBufFullW) {
                when(!weakDrainActiveW && !weakDrainReqW) {
                  weakDrainReq.get(w) := true.B
                }
                memBlocked(w) := true.B
                state := sIdle
              }.otherwise {
                val entryWire = Wire(new WeakStoreEntry)
                entryWire.valid := true.B
                entryWire.laneMask := execMask
                entryWire.typ := memTyp
                entryWire.scope := scopedScope
                val bufOff64 = memImm64
                for (l <- 0 until L) {
                  val lo = Mux(execColActive, colRole(0, l),
                    srcVal(memRa, memRaUni, l))
                  val hi = Mux(execColActive, colRole(1, l),
                    srcVal((memRa +& 1.U)(GprBits - 1, 0), memRaUni, l))
                  val a64 = Cat(hi, lo) + bufOff64
                  entryWire.addr(l) := a64(c.addrBits - 1, 0)
                  entryWire.data(l) := Mux(execColActive, colRole(2, l),
                    srcVal(memRb, memRbUni, l))
                }
                when(!weakBuf.get(w)(0).valid) {
                  weakBuf.get(w)(0) := entryWire
                }.otherwise {
                  weakBuf.get(w)(1) := entryWire
                }
                pc(w) := nextPc
                state := sIdle
              }
            }.elsewhen(scopedNeedsRelease && !weakBufEmptyW) {
              when(!weakDrainActiveW && !weakDrainReqW) {
                weakDrainReq.get(w) := true.B
              }
              memBlocked(w) := true.B
              state := sIdle
            }.elsewhen(scopedNeedsAcquire && !weakAcqReadyW) {
              weakSyncPending.get(w) := true.B
              memBlocked(w) := true.B
              state := sIdle
            }.otherwise {
              normalMemPath()
            }
          } else {
            when(weakBaseFault) {
              faultThis := true.B
              faultCodeThis := 1.U
            }.elsewhen(weakAtomicFault) {
              faultThis := true.B
              faultCodeThis := 1.U
            }.otherwise {
              normalMemPath()
            }
          }
        }.otherwise {
          faultThis := true.B
          faultCodeThis := 1.U
        }
      }
      is(ISA.CLS_TEX.U) {
        if (Wave64On) {
          // The texture sampler's per-lane walk is a bounded 32-lane path;
          // wave64 texture instructions reject loudly rather than truncating
          // lanes 32..63.
          faultThis := true.B
          faultCodeThis := 1.U
        } else {
        val isTex = d.opBase === ISA.Tex.TEX.U
        val isTxl = d.opBase === ISA.Tex.TXL.U
        val isTld = d.opBase === ISA.Tex.TLD.U
        val isGrad = d.opBase === ISA.Tex.TEX_GRAD.U ||
          d.opBase === ISA.Tex.TEX_CUBE.U
        val rdOk = d.rd <= 28.U && !d.rdUni
        val texPolicyRaw = if (c.shaderCachePolicy) {
          Cat(d.sat, d.absA, d.negA)
        } else 0.U(3.W)
        val texPolicyBad = if (c.shaderCachePolicy) {
          d.absB || d.negB || texPolicyRaw >= 4.U
        } else false.B
        val firstLane = PriorityEncoder(execMask)
        val descFirst = bVal(firstLane)
        val descAddr = launchReg.constAddr + descFirst.pad(c.addrBits)
        // A TEX/TXL/TLD fault is an address-related load of the descriptor the
        // instruction names; record the descriptor address for the CU window.
        faultLaneThis := firstLane.pad(6)
        faultAddrThis := Cat(0.U((64 - c.addrBits).W), descAddr)
        faultAccessThis := 1.U
        val texImmRaw = d.imm.asUInt
        val texBiasBad = texImmRaw(17, 6).orR ||
          (!texImmRaw(5) && texImmRaw(4, 0).orR)
        when(!isTex && !isTxl && !isTld && !isGrad) {
          faultThis := true.B
          faultCodeThis := 1.U
        }.elsewhen(!rdOk || texPolicyBad || texBiasBad) {
          faultThis := true.B
          faultCodeThis := 1.U
        }.elsewhen(execMask === 0.U) {
          pc(w) := nextPc
          state := sIdle
        }.elsewhen(c.useMmu.B && !c.textureMmu.B) {
          // Without the opt-in texture-address translation port (`textureMmu`),
          // a useMmu build must fail loudly instead of reading the wrong
          // address space. With `textureMmu` the descriptor is parsed and the
          // tap line addresses are translated by the TextureUnit/MMU path.
          faultThis := true.B
          faultCodeThis := 1.U
        }.elsewhen(texBusyForWarp) {
          texBlocked(w) := true.B
          state := sIdle
        }.otherwise {
          val nonUniform = (0 until L).map(l =>
            execMask(l) && bVal(l) =/= descFirst).reduce(_ || _)
          when(nonUniform) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.otherwise {
            if (c.tmuSlices > 1) {
              // Opt-in multi-slice requester context pool: assign the next
              // free slot round-robin, present the request this cycle and
              // let the scheduler buffer/tag it.  The warp retires via its
              // scoreboard entry without stalling the whole core.
              val slice = tmuAllocSlice
              optTmuDispatch := true.B
              optTmuSlice := slice
              val sliceReady = io.tmuReqVec.get(slice).ready
              when(sliceReady) {
                for (s <- 0 until c.tmuSlices) {
                  when(slice === s.U) {
                    tmuBusyOpt.get(s) := true.B
                    tmuWarpOpt.get(s) := w
                    tmuRdOpt.get(s) := d.rd
                    tmuMaskOpt.get(s) := execMask
                    tmuDescOpt.get(s) := descAddr
                  }
                }
                tmuNextSliceOpt.get := (slice + 1.U)(tmuSliceBits - 1, 0)
                sbDispatch(w) := true.B
                state := sIdle
              }.otherwise {
                // Buffer full (bounded retry; no drop).
                state := sIdle
              }
            } else {
              texActive := true.B
              texWarp := w
              texDescAddr := descAddr
              texIssued := false.B
              sbDispatch(w) := true.B
              state := sTex
            }
          }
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
      is(ISA.CLS_SYS.U) {
        val op = d.opBase
        val rawImm = d.imm.asUInt(17, 0)
        val selUpper = d.imm.asUInt(17, 3) =/= 0.U
        val sel3 = d.imm.asUInt(2, 0)
        when(op === ISA.Sys.LEA64.U) {
          val bad = d.immForm || d.rdUni || d.sat || d.typ =/= 0.U ||
            d.absA || d.negA || d.absB || d.negB ||
            !pairOk(d.rd, false.B) || !pairOk(d.ra, d.raUni) ||
            !scalarOk(d.rb, d.rbUni)
          when(bad) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.otherwise { writeAlu64Pair() }
        }.elsewhen(op >= ISA.Sys.AND64.U && op <= ISA.Sys.MOV64.U) {
          val isCmp = op === ISA.Sys.SETP64.U
          val isSel = op === ISA.Sys.SEL64.U
          val isExt = op === ISA.Sys.EXT64.U
          val isMov = op === ISA.Sys.MOV64.U
          val isShift = op === ISA.Sys.SHL64.U ||
            op === ISA.Sys.SHR64.U || op === ISA.Sys.SAR64.U
          val isBits = op >= ISA.Sys.AND64.U && op <= ISA.Sys.XOR64.U
          val allowImm = isBits || isShift
          val immOk = Mux(isCmp, !selUpper && sel3 <= ISA.Sys.CMP_GE.U,
            Mux(isExt, !selUpper && sel3 <= ISA.Sys.EXT_NOT.U,
              Mux(allowImm && d.immForm, true.B, rawImm === 0.U)))
          val immFormOk = Mux(d.immForm, allowImm, true.B)
          val typOk = Mux(isCmp, d.typ <= 1.U, d.typ === 0.U)
          val rbUnusedOk = Mux(isExt || isMov || (allowImm && d.immForm),
            d.rb === 0.U && !d.rbUni, true.B)
          val peOk = Mux(isSel, !d.predEn && !d.predInv, true.B)
          val rdOk = Mux(isCmp, d.rd < 8.U, pairOk(d.rd, false.B))
          val raOk = Mux(isExt && sel3 <= ISA.Sys.EXT_ZEXT.U,
            scalarOk(d.ra, d.raUni), pairOk(d.ra, d.raUni))
          val rbOk = Mux(isBits || isCmp || isSel || isMov,
            pairOk(d.rb, d.rbUni),
            Mux(isShift, scalarOk(d.rb, d.rbUni), true.B))
          val bad = !immFormOk || d.rdUni || d.sat || d.absA || d.negA ||
            d.absB || d.negB || d.rc =/= 0.U || !immOk || !typOk ||
            !rbUnusedOk || !peOk || !rdOk || !raOk || !rbOk
          when(bad) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.elsewhen(isCmp) {
            writePred(d.rd, (0 until L).map(l => alu64Cmp(l)))
          }.otherwise { writeAlu64Pair() }
        }.elsewhen(op === ISA.Sys.WIDE64.U) {
          val wideKind = d.rc(3, 0)
          val wideImm = d.rc(4)
          val isWideIter = wideKind <= ISA.Sys.WIDE_REM.U
          val wideRbOk = Mux(wideImm,
            d.rb === 0.U && !d.rbUni,
            rawImm === 0.U && pairOk(d.rb, d.rbUni))
          val bad = d.immForm || d.rdUni || d.sat || d.absA || d.negA ||
            d.absB || d.negB || d.typ > 1.U ||
            wideKind > ISA.Sys.WIDE_MAX.U ||
            !pairOk(d.rd, false.B) || !pairOk(d.ra, d.raUni) || !wideRbOk
          when(bad) {
            faultThis := true.B
            faultCodeThis := 1.U
          }.elsewhen(isWideIter) {
            alu64IterStart := true.B
            state := sAluIter
          }.otherwise { writeAlu64Pair() }
        }.otherwise {
          faultThis := true.B
          faultCodeThis := 1.U
        }
      }
    }
    }

    // A3.4b bounded v2-L 128-bit scalar/vector execution. R0 is hardwired
    // zero on reads and writes; vector groups V0..V15 alias R4n..R4n+3 and
    // commit their four words through the deterministic per-bank write-port
    // schedule in sLongVecWb.
    if (LongOn) {
      when(longActive) {
        val gprLimit = GPR.U(8.W)
        // v2-L UNIFORM addresses the uniform file (UR0..UR63/127), not the
        // per-lane GPR file; its indices are validated by uniBase below.
        val baseOk = li.cls === RfLongInst.CLS_UNIFORM.U ||
          (li.rd < gprLimit && li.ra < gprLimit &&
            li.rb < gprLimit && li.rc < gprLimit)
        val commonBad = li.reservedLo =/= 0.U || li.reservedHi =/= 0.U ||
          li.round =/= 0.U || li.cacheop =/= 0.U || li.absneg =/= 0.U ||
          li.aux =/= 0.U || !baseOk
        val badAlu = commonBad || li.cls =/= RfLongInst.CLS_ALU.U ||
          li.op > RfLongInst.ALU_MOV_IMM.U || li.typ =/= 0.U ||
          li.scope =/= 0.U || li.flags =/= 0.U ||
          Mux(li.op === RfLongInst.ALU_MOV_IMM.U,
            li.ra =/= 0.U || li.rb =/= 0.U || li.rc =/= 0.U,
            li.rc =/= 0.U)
        val vBase = li.rd(1, 0) === 0.U && li.ra(1, 0) === 0.U &&
          li.rb(1, 0) === 0.U && li.rd <= (GPR - 4).U(8.W) &&
          li.ra <= (GPR - 4).U(8.W) && li.rb <= (GPR - 4).U(8.W)
        val vTypOk = Mux(li.op === RfLongInst.VEC_ADD.U ||
            li.op === RfLongInst.VEC_SUB.U, li.typ === 0.U,
            li.typ === ISA.TYP_128.U)
        val badVec = commonBad || li.cls =/= RfLongInst.CLS_VECTOR.U ||
          li.op > RfLongInst.VEC_XOR.U || li.rc =/= 0.U ||
          li.scope =/= 0.U || li.flags =/= 0.U || !vBase || !vTypOk
        val uniBase = li.rd < c.uregs.U && li.ra < c.uregs.U &&
          li.rb < c.uregs.U && li.rc < c.uregs.U
        val badUni = commonBad || li.cls =/= RfLongInst.CLS_UNIFORM.U ||
          !uniBase || li.typ =/= 0.U || li.scope =/= 0.U ||
          li.flags =/= 0.U || li.predEn || li.predInv || li.pred =/= 0.U ||
          li.op > RfLongInst.UNI_COPY.U || li.rc =/= 0.U ||
          Mux(li.op === RfLongInst.UNI_MOV.U,
            li.ra =/= 0.U || li.rb =/= 0.U || li.rc =/= 0.U,
            Mux(li.op === RfLongInst.UNI_COPY.U,
              li.rb =/= 0.U || li.rc =/= 0.U, false.B))
        val isAluLong = li.cls === RfLongInst.CLS_ALU.U
        val isVecLong = li.cls === RfLongInst.CLS_VECTOR.U
        val isUniLong = uniformDed.B && li.cls === RfLongInst.CLS_UNIFORM.U
        val isMemLong = (!weakOn).B && li.cls === RfLongInst.CLS_MEM.U
        val bad = !isMemLong &&
          !(isAluLong && !badAlu) && !(isVecLong && !badVec) &&
          !(isUniLong && !badUni)
        when(bad) {
          faultThis := true.B
          faultCodeThis := 1.U
          if (RfExtended) { rfRejectCnt.get := rfRejectCnt.get + 1.U }
        }.elsewhen(isMemLong) {
          // v2-L VLD.128/VST.128 use the shared LSU slot path (CLS_MEM).
        }.elsewhen(isUniLong) {
          if (uniformDed) {
            val uniA = Mux(li.op === RfLongInst.UNI_MOV.U, li.imm32,
              uniSrc(li.ra))
            val uniB = Mux(li.op === RfLongInst.UNI_MOV.U ||
              li.op === RfLongInst.UNI_COPY.U, 0.U(32.W), uniSrc(li.rb))
            uniformReqValid.get := true.B
            val urq = uniformReqBits.get
            urq.op := Mux(li.op === RfLongInst.UNI_MOV.U, 0.U,
              Mux(li.op === RfLongInst.UNI_COPY.U, 22.U,
                (li.op + 22.U)(5, 0)))
            urq.a := uniA
            urq.b := uniB
            urq.rd := li.rd.pad(7)
            urq.warp := globalWarpOf(w).pad(4)
            urq.reads := Mux(li.op === RfLongInst.UNI_MOV.U, 0.U(2.W),
              (Mux(li.ra =/= 0.U, 1.U(2.W), 0.U) +
                Mux(li.op === RfLongInst.UNI_COPY.U, 0.U(2.W),
                  Mux(li.rb =/= 0.U, 1.U(2.W), 0.U))))
            urq.isExport := false.B
            urq.tag := 0.U
            if (RfExtended) {
              rfLongInstCnt.get := rfLongInstCnt.get + 1.U
              when(li.ra >= 32.U || li.rb >= 32.U) {
                rfHighReadCnt.get := rfHighReadCnt.get + 1.U
              }
            }
          } else {
            faultThis := true.B
            faultCodeThis := 1.U
          }
        }.elsewhen(isAluLong) {
          wrData := longRes
          wrEn := true.B
          if (RfExtended) {
            rfLongInstCnt.get := rfLongInstCnt.get + 1.U
            rfLongAluCnt.get := rfLongAluCnt.get + 1.U
            when(!execColActive) {
              val hiA = (li.ra >= 32.U).asUInt
              val hiB = (li.rb >= 32.U).asUInt
              val hiOps = Mux(li.op === RfLongInst.ALU_MOV_IMM.U, 0.U,
                hiA +& hiB)
              rfHighReadCnt.get := rfHighReadCnt.get +
                (hiOps * PopCount(execMask).pad(32))
            }
          }
        }.otherwise {
          longVecStart := true.B
          for (l <- 0 until L) {
            for (k <- 0 until 4) {
              vecWbDataOpt.get(l)(k) := longVecWords(l)(k)
            }
          }
          vecWbBaseOpt.get := li.rd(GprBits - 1, 0)
          vecWbMaskOpt.get := execMask
          vecWbWarpOpt.get := w
          vecWbNextPcOpt.get := (pc(w) + 16.U)(31, 0)
          vecWbPendingOpt.get := 15.U(4.W)
          if (RfExtended) {
            rfLongInstCnt.get := rfLongInstCnt.get + 1.U
            rfLongVecCnt.get := rfLongVecCnt.get + 1.U
            rfVecGroupCnt.get := rfVecGroupCnt.get + 1.U
            when(!execColActive) {
              val hiA = PopCount(VecInit((0 until 4).map(k =>
                (li.ra +& k.U) >= 32.U))).pad(32)
              val hiB = Mux(li.op === RfLongInst.VEC_MOV.U, 0.U(32.W),
                PopCount(VecInit((0 until 4).map(k =>
                  (li.rb +& k.U) >= 32.U))).pad(32))
              rfHighReadCnt.get := rfHighReadCnt.get +
                ((hiA +& hiB) * PopCount(execMask).pad(32))
            }
          }
          state := sLongVecWb
        }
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
        fenceReq(wb) := false.B
        fenceHold(wb) := 0.U
      }
      // Abort every live slot and the fence hold. No further lane request may
      // issue after STATUS.FAULT; in-flight responses are drained and dropped
      // because their slots are no longer valid.
      for (s <- 0 until NS) { mValid(s) := false.B; mBusy(s) := false.B }
      fenceActive := false.B
      if (weakOn) {
        for (w <- 0 until W) {
          for (d <- 0 until WeakBufDepth) {
            weakBuf.get(w)(d).valid := false.B
          }
          weakDrainReq.get(w) := false.B
          weakSyncPending.get(w) := false.B
          weakSyncReady.get(w) := false.B
        }
        weakDrainActive.get := false.B
        weakSyncActive.get := false.B
        weakSyncHold.get := 0.U
        weakFencePhase.get := 0.U
        weakFenceHold.get := 0.U
        for (s <- 0 until NS) { mDrain.get(s) := false.B }
      }
      if (LongOn) { vecWbPendingOpt.get := 0.U }
      state := sIdle
    }

    if (uniformDed) {
      when(uniformReqValid.get && io.uniformReq.get.ready && !faultThis) {
        uniformWarp.get := w
        uniformRd.get := uniformReqBits.get.rd
        uniformNextPc.get := nextPc
        uniformIsExport.get := uniformReqBits.get.isExport
        state := sUniformWait
      }
    }

    when(wrEn && !faultThis && execCls =/= ISA.CLS_MEM.U) {
      when(wrPair) {
        if (c.rfBanks > 1) {
          // Banked RF: even/odd pair words are different banks, so both
          // commit through their bank write ports in this cycle.
          pc(w) := nextPc
          state := sIdle
        } else {
          pairHiAddr := pairHiAddrNext
          for (l <- 0 until L) { pairHiData(l) := wrDataHi(l) }
          state := sAluHi
        }
      }.otherwise {
        pc(w) := nextPc
        state := sIdle
      }
    }

    // PC advance for non-control, non-memory, non-branching instructions.
    // TEX/TLD advance in sTex when the TMU returns (or parks if it is busy);
    // advancing here would retire the instruction before sampling completes.
    val holdUniform = if (uniformDed) uniformReqValid.get else false.B
    when(!faultThis && execCls =/= ISA.CLS_CTRL.U && execCls =/= ISA.CLS_MEM.U &&
      execCls =/= ISA.CLS_MMA.U && execCls =/= ISA.CLS_TEX.U && !wrEn &&
      !alu64IterStart && !scalarExportHold && !longVecStart && !holdUniform) {
      pc(w) := nextPc
      state := sIdle
    }
  }

  if (uniformDed) {
    io.uniformResp.get.ready := false.B
    when(state === sUniformWait) {
      io.uniformResp.get.ready := true.B
      when(io.uniformResp.get.valid) {
        when(io.uniformResp.get.bits.fault) {
          when(!faultReg) {
            faultPcReg := pc(uniformWarp.get)
            faultLaneReg := 0.U
            faultWarpReg := uniformWarp.get.pad(4)
            faultAddrReg := 0.U
            faultAccessReg := 0.U
          }
          faultReg := true.B
          faultCodeReg := io.uniformResp.get.bits.faultCode
          for (wb <- 0 until W) {
            exited(wb) := exited(wb) | active(wb)
            active(wb) := 0.U
            maskDepth(wb) := 0.U
            fenceReq(wb) := false.B
            fenceHold(wb) := 0.U
          }
          for (s <- 0 until NS) { mValid(s) := false.B; mBusy(s) := false.B }
          fenceActive := false.B
          state := sIdle
        }.otherwise {
          when(!uniformIsExport.get && uniformRd.get =/= 0.U) {
            uregs(uniformWarp.get)(uniformRd.get(UniformBits - 1, 0)) :=
              io.uniformResp.get.bits.result
          }
          pc(uniformWarp.get) := uniformNextPc.get
          state := sIdle
        }
      }
    }
  }

  // A3.4b vector group writeback: commit one word per bank per cycle
  // (lowest word index wins within a bank), so four registers take one cycle
  // with >=4 banks and two cycles with 2 banks; R0 writes are discarded.
  if (LongOn) {
    when(state === sLongVecWb) {
      val vp = vecWbPendingOpt.get
      val vb = vecWbBaseOpt.get
      val vmask = vecWbMaskOpt.get
      val vwarp = vecWbWarpOpt.get
      val bankBits = math.max(1, log2Ceil(c.rfBanks))
      val grantW = Wire(Vec(4, Bool()))
      for (k <- 0 until 4) {
        val blocked = if (k == 0) false.B else {
          (0 until k).map { j =>
            vp(j) && (vb + j.U)(bankBits - 1, 0) ===
              (vb + k.U)(bankBits - 1, 0)
          }.reduce(_ || _)
        }
        grantW(k) := vp(k) && !blocked
      }
      when(vp =/= 0.U) {
        for (k <- 0 until 4) {
          when(grantW(k)) {
            val addr = (vb + k.U)(GprBits - 1, 0)
            when(addr =/= 0.U) {
              for (l <- 0 until L) {
                when(vmask(l)) {
                  regs(vwarp)(l.U)(addr) := vecWbDataOpt.get(l)(k)
                }
              }
            }
            if (RfExtended) {
              when(addr >= 32.U) {
                rfHighWriteCnt.get := rfHighWriteCnt.get +
                  PopCount(vmask).pad(32)
              }
            }
          }
        }
        val nextP = Wire(Vec(4, Bool()))
        for (k <- 0 until 4) { nextP(k) := vp(k) && !grantW(k) }
        vecWbPendingOpt.get := nextP.asUInt
        rfBankedWritesCnt := rfBankedWritesCnt + PopCount(grantW).pad(32)
        if (RfExtended) {
          rfVecWbCyclesCnt.get := rfVecWbCyclesCnt.get + 1.U
        }
        when(nextP.asUInt === 0.U) {
          pc(vwarp) := vecWbNextPcOpt.get
          state := sIdle
        }
      }
    }
  }

  // Bounded multi-cycle 64-bit multiply/divide/remainder.  ALU64 runs 64
  // lockstep steps (busy high), then this cycle commits the low word and
  // captures the high word for the existing sAluHi writeback cycle.
  when(state === sAluIter) {
    when(!alu64Busy) {
      if (c.rfBanks > 1) {
        pc(w) := nextPc
        state := sIdle
      } else {
        pairHiAddr := pairHiAddrNext
        for (l <- 0 until L) { pairHiData(l) := alu64Y(l)(63, 32) }
        state := sAluHi
      }
    }
  }

  // 64-bit pair second writeback cycle (single register write port).  The
  // high word was captured in pairHiData when sExec wrote the low word; the
  // instruction's PC advances only after this cycle completes.
  when(state === sAluHi) {
    pc(w) := nextPc
    state := sIdle
  }

  val wbHigh = state === sAluHi
  val wbAluIter = state === sAluIter && !alu64Busy && !faultThis
  val wbDo = (state === sExec && wrEn && !faultThis) || wbHigh ||
    wbAluIter
  val wbAddr = Mux(wbHigh, pairHiAddr, wrAddr)
  val wbData = Wire(Vec(L, UInt(32.W)))
  for (l <- 0 until L) {
    wbData(l) := Mux(wbHigh, pairHiData(l),
      Mux(wbAluIter, alu64Y(l)(31, 0), wrData(l)))
  }
  when(wbDo) {
    for (l <- 0 until L) {
      when(execMask(l)) {
        when(!wbHigh && wrUniform) {
          uregs(w)(wrAddr(3, 0)) := wrData(l)
        }.otherwise {
          when(wbAddr =/= 0.U) { regs(w)(l.U)(wbAddr) := wbData(l) }
        }
      }
    }
    if (RfExtended) {
      when(!wrUniform && wbAddr >= 32.U && wbAddr =/= 0.U) {
        rfHighWriteCnt.get := rfHighWriteCnt.get +
          PopCount(execMask).pad(32)
      }
    }
  }
  if (c.rfBanks > 1) {
    // Opt-in banked second write port: commit the odd-bank high word in the
    // same cycle as the low word (both the sExec 64-bit result and the
    // sAluIter wide-arithmetic result), eliminating the legacy sAluHi cycle.
    val bankedPairWb = (state === sExec && wrEn && wrPair && !faultThis) ||
      (state === sAluIter && !alu64Busy && !faultThis)
    when(bankedPairWb) {
      for (l <- 0 until L) {
        when(execMask(l)) {
          when(pairHiAddrNext =/= 0.U) {
            regs(w)(l.U)(pairHiAddrNext) :=
              Mux(state === sAluIter, alu64Y(l)(63, 32), wrDataHi(l))
          }
        }
      }
      rfBankedWritesCnt := rfBankedWritesCnt + 1.U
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
  io.treq.bits.grad := false.B
  io.treq.bits.cubeGrad := false.B
  io.treq.bits.descAddr := 0.U
  io.treq.bits.laneMask := 0.U
  io.treq.bits.cachePolicy := 0.U(3.W)
  for (l <- 0 until L) {
    io.treq.bits.u(l) := 0.U; io.treq.bits.v(l) := 0.U
    io.treq.bits.z(l) := 0.U
    io.treq.bits.lod(l) := 0.U; io.treq.bits.dref(l) := 0.U
    io.treq.bits.drefRc(l) := 0.U
    io.treq.bits.dxu(l) := 0.U; io.treq.bits.dxv(l) := 0.U
    io.treq.bits.dyu(l) := 0.U; io.treq.bits.dyv(l) := 0.U
    io.treq.bits.dxw(l) := 0.U; io.treq.bits.dyw(l) := 0.U
    io.treq.bits.layer(l) := 0.U
    io.treq.bits.bias(l) := 0.U
  }
  io.tresp.ready := false.B
  if (c.tmuSlices == 1) {
  when(state === sTex) {
    io.treq.valid := !texIssued
    assembleTexReq(io.treq.bits, texDescAddr)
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
          faultAddrReg := Cat(0.U((64 - c.addrBits).W), texDescAddr)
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
  } else {
    // G6.6s opt-in multi-slice requester contexts.  Each slice has its own
    // request/response port; the scheduler buffers/arbitrates into the single
    // shared sampler.  The response carries the owner slice tag, so routing
    // back to the owning warp is deterministic and drops are impossible.
    // Build the decoded request payload once and broadcast it to the port
    // selected by optTmuSlice; only that slice's valid is asserted.  This
    // avoids replicating the wide per-lane operand network across slices.
    val optTexReq = Wire(new TexReq(c))
    optTexReq := 0.U.asTypeOf(new TexReq(c))
    when(optTmuDispatch) {
      assembleTexReq(optTexReq,
        launchReg.constAddr + bVal(PriorityEncoder(execMask)).pad(c.addrBits))
    }
    for (k <- 0 until c.tmuSlices) {
      val req = io.tmuReqVec.get(k)
      req.valid := optTmuDispatch && optTmuSlice === k.U
      req.bits := optTexReq
    }
    val respVec = io.tmuRespVec.get
    val respValidVec = VecInit((0 until c.tmuSlices).map(k => respVec(k).valid))
    val respAny = respValidVec.asUInt.orR
    val respSel = PriorityEncoder(respValidVec.asUInt).pad(tmuSliceBits)
    for (k <- 0 until c.tmuSlices) {
      respVec(k).ready := respAny && respSel === k.U
    }
    val respBits = Wire(new TexResp(c))
    respBits := respVec(respSel).bits
    val selWarp = WireDefault(0.U(math.max(1, log2Ceil(W)).W))
    val selRd = WireDefault(0.U(5.W))
    val selMask = WireDefault(0.U(L.W))
    val selDesc = WireDefault(0.U(c.addrBits.W))
    for (s <- 0 until c.tmuSlices) {
      when(respSel === s.U) {
        selWarp := tmuWarpOpt.get(s)
        selRd := tmuRdOpt.get(s)
        selMask := tmuMaskOpt.get(s)
        selDesc := tmuDescOpt.get(s)
      }
    }
    when(respAny) {
      for (s <- 0 until c.tmuSlices) {
        when(respSel === s.U) { tmuBusyOpt.get(s) := false.B }
      }
      when(!faultReg && !faultThis) {
        when(respBits.fault) {
          faultPcReg := pc(selWarp)
          faultLaneReg := PriorityEncoder(selMask).pad(6)
          faultWarpReg := selWarp.pad(4)
          faultAddrReg := Cat(0.U((64 - c.addrBits).W), selDesc)
          faultAccessReg := 1.U
          faultReg := true.B
          faultCodeReg := respBits.faultCode
          sbComplete(selWarp) := true.B
          for (wb <- 0 until W) {
            exited(wb) := exited(wb) | active(wb)
            active(wb) := 0.U
            maskDepth(wb) := 0.U
            fenceReq(wb) := false.B
            fenceHold(wb) := 0.U
            texBlocked(wb) := false.B
          }
          for (s <- 0 until NS) { mValid(s) := false.B; mBusy(s) := false.B }
          fenceActive := false.B
          if (c.useMmu) { ifPaddrValid.get := false.B }
          state := sIdle
        }.otherwise {
          for (l <- 0 until L) {
            when(selMask(l)) {
              when((selRd +& 0.U)(4, 0) =/= 0.U) {
                regs(selWarp)(l.U)((selRd +& 0.U)(4, 0)) := respBits.r(l)
              }
              when((selRd +& 1.U)(4, 0) =/= 0.U) {
                regs(selWarp)(l.U)((selRd +& 1.U)(4, 0)) := respBits.g(l)
              }
              when((selRd +& 2.U)(4, 0) =/= 0.U) {
                regs(selWarp)(l.U)((selRd +& 2.U)(4, 0)) := respBits.b(l)
              }
              when((selRd +& 3.U)(4, 0) =/= 0.U) {
                regs(selWarp)(l.U)((selRd +& 3.U)(4, 0)) := respBits.a(l)
              }
            }
          }
          pc(selWarp) := pc(selWarp) + 8.U
          sbComplete(selWarp) := true.B
          for (wb <- 0 until W) { texBlocked(wb) := false.B }
        }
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
  when(gEnq && gReqQ.io.enq.bits.write) {
    // A coalesced line store reports the group leader's lane address/data so
    // the debug window keeps showing a lane-level store.
    val dbgLane = mLane(gSel)(log2Ceil(L) - 1, 0)
    dbgStoreAddr := Mux(gReqQ.io.enq.bits.line, mAddr(gSel)(dbgLane),
      gReqQ.io.enq.bits.addr)
    dbgStoreData := Mux(gReqQ.io.enq.bits.line, mStore(gSel)(dbgLane),
      gReqQ.io.enq.bits.data)
    dbgStoreInst := mInst(gSel)
  }
  io.dbg.storeAddr := dbgStoreAddr
  io.dbg.storeData := dbgStoreData
  io.dbg.storeInst := dbgStoreInst
  io.dbg.pcHist := pcHist
  io.dbg.instHist := instHist

  // Fence wait state ---------------------------------------------------------
  // A MEMBAR/FENCE owns the whole LSU (no slot may start while it is live) and
  // waits for its top-level L2 flush + L1D invalidate handshake. CTA scope also
  // waits for every slot and the generating warp's scoreboard entry to drain;
  // the shared-memory port is part of the same slot path, so prior shared
  // operations are ordered too. The wait is bounded by the 16-bit timeout and
  // by the L2 geometry (docs/13 G4.3).
  val fenceDone = WireDefault(false.B)
  if (weakOn) {
    val fw = fenceWarp
    val fScope = weakFenceScope.get
    val fOrder = weakFenceOrder.get
    val fRelease = fOrder === 0.U || fOrder === 3.U
    val fAcquire = fOrder === 0.U || fOrder === 2.U
    val ownBufEmpty = !weakBuf.get(fw)(0).valid &&
      !weakBuf.get(fw)(1).valid
    val timeout = fenceHold(fw) === 0.U
    val weakFenceFinish = WireDefault(false.B)
    when(fenceActive && !faultReg) {
      fenceDbgSeen := fenceDbgSeen | 2.U
      when(!timeout) { fenceHold(fw) := fenceHold(fw) - 1.U }
      switch(weakFencePhase.get) {
        is(0.U) {
          when(fRelease && !ownBufEmpty) {
            when(!weakDrainActive.get && !weakDrainReq.get(fw)) {
              weakDrainReq.get(fw) := true.B
            }
          }.otherwise {
            weakFencePhase.get := 1.U
            weakFenceHold.get := 3.U
          }
        }
        is(1.U) {
          when(fScope === 0.U && fAcquire) {
            when(weakFenceHold.get === 3.U) {
              weakLocalFlushWire := true.B
              weakFenceHold.get := weakFenceHold.get - 1.U
            }.elsewhen(weakFenceHold.get === 0.U) {
              weakFencePhase.get := 2.U
            }.otherwise {
              weakFenceHold.get := weakFenceHold.get - 1.U
            }
          }.otherwise {
            weakFencePhase.get := 2.U
          }
        }
        is(2.U) {
          when(fScope === 0.U) {
            weakFenceFinish := true.B
          }.otherwise {
            io.gpuFenceReq := true.B
            fenceDbgSeen := fenceDbgSeen | 4.U
            when(io.gpuFenceAck) { weakFenceFinish := true.B }
          }
        }
      }
      when(timeout || weakFenceFinish) {
        fenceReq(fw) := false.B
        fenceHold(fw) := 0.U
        fenceActive := false.B
        weakFencePhase.get := 0.U
        weakFenceHold.get := 0.U
        fenceDone := true.B
      }
    }
  } else {
  when(fenceActive && !faultReg) {
    val mw = fenceWarp
    io.gpuFenceReq := fenceReq(mw)
    fenceReq(mw) := fenceHold(mw) > 32764.U
    fenceDbgSeen := fenceDbgSeen | 2.U
    when(io.gpuFenceReq) { fenceDbgSeen := fenceDbgSeen | 4.U }
    when(io.gpuFenceAck || fenceHold(mw) === 0.U) {
      fenceReq(mw) := false.B
      fenceHold(mw) := 0.U
      fenceActive := false.B
      fenceDone := true.B
    }.otherwise {
      fenceHold(mw) := fenceHold(mw) - 1.U
    }
  }
  }

  // Memory state machines ----------------------------------------------------
  //
  // One independent copy per LSU slot. A kernel fault (including a
  // translated-fetch fault) freezes every slot: no new lane translation or
  // memory request may issue after STATUS.FAULT. The conservative coalescer
  // (docs/03-memory-model.md §3.2) walks each slot's active lanes in order and,
  // for each not-yet-served lane, forms the group of remaining active lanes
  // that share its 64-byte line. A group of two or more 4-byte,
  // 4-byte-aligned accesses is issued as one full-line L1D request; every other
  // case falls back to the original one-lane-per-request path, which keeps the
  // pre-coalescer RTL behaviour bit-identical.
  val slotRetire = Wire(Vec(NS, Bool()))
  for (s <- 0 until NS) { slotRetire(s) := false.B }
  val slotFinishWanted = VecInit((0 until NS).map(s =>
    mValid(s) && !mBusy(s) && mLane(s) >= L.U))
  val finishGrant = Wire(Vec(NS, Bool()))
  for (s <- 0 until NS) { finishGrant(s) := false.B }
  {
    var found: Bool = false.B
    for (s <- 0 until NS) {
      finishGrant(s) := slotFinishWanted(s) && !found
      found = found || slotFinishWanted(s)
    }
  }

  if (weakOn) {
    // Bounded weak-memory store-buffer drain engine: moves the oldest
    // buffered store instruction into a free LSU slot and runs the normal
    // per-lane store lane walk to the L1D/L2 path. Completion shifts the
    // per-warp FIFO and releases parked warps/fences.
    val drainReqVec = weakDrainReq.get
    val freeSlotVec = VecInit((0 until NS).map(s => !mValid(s)))
    val freeSlotAny = freeSlotVec.asUInt.orR
    val freeSlotSel = PriorityEncoder(freeSlotVec.asUInt).pad(SlotIdxW)
    val wSel = PriorityEncoder(drainReqVec.asUInt).pad(math.max(1, log2Ceil(W)))
    val ent = weakBuf.get(wSel)(0)
    when(!weakDrainActive.get && drainReqVec.asUInt.orR &&
      freeSlotAny && !faultReg) {
      when(ent.valid) {
        mValid(freeSlotSel) := true.B
        mWarp(freeSlotSel) := wSel
        mOp(freeSlotSel) := ISA.Mem.STG.U
        mRd(freeSlotSel) := 0.U
        mRdUni(freeSlotSel) := false.B
        mTyp(freeSlotSel) := ent.typ
        mAddr(freeSlotSel) := ent.addr
        mStore(freeSlotSel) := ent.data
        for (l <- 0 until L) {
          for (k <- 0 until 4) {
            mStoreW(freeSlotSel)(l)(k) := 0.U
            mLdW(freeSlotSel)(l)(k) := 0.U
          }
          mStoreW(freeSlotSel)(l)(0) := ent.data(l)
          mCmp(freeSlotSel)(l) := 0.U
          mLd(freeSlotSel)(l) := 0.U
          mExec(freeSlotSel)(l) := ent.laneMask(l)
          mServed(freeSlotSel)(l) := false.B
        }
        mLane(freeSlotSel) := 0.U
        mWord(freeSlotSel) := 0.U
        mBusy(freeSlotSel) := false.B
        mIsShared(freeSlotSel) := false.B
        mIsConst(freeSlotSel) := false.B
        mAtomic(freeSlotSel) := false.B
        mAtomicOp(freeSlotSel) := 0.U
        mAtomicSigned(freeSlotSel) := false.B
        mCachePolicy(freeSlotSel) := 0.U
        mInst(freeSlotSel) := 0.U
        mPhase(freeSlotSel) := 0.U
        mXlValid(freeSlotSel) := false.B
        mXlPaddr(freeSlotSel) := 0.U
        mBankCounted(freeSlotSel) := false.B
        mDrain.get(freeSlotSel) := true.B
        weakDrainReq.get(wSel) := false.B
        weakDrainActive.get := true.B
        weakDrainWarp.get := wSel
        weakDrainSlot.get := freeSlotSel
      }.otherwise {
        weakDrainReq.get(wSel) := false.B
      }
    }
    val drainSlot = weakDrainSlot.get
    val drainSlotDone = weakDrainActive.get && mValid(drainSlot) &&
      mDrain.get(drainSlot) && finishGrant(drainSlot)
    when(drainSlotDone) {
      val dw = weakDrainWarp.get
      weakBuf.get(dw)(0) := weakBuf.get(dw)(1)
      weakBuf.get(dw)(1) := 0.U.asTypeOf(new WeakStoreEntry)
      weakDrainActive.get := false.B
      weakDrainDonePulse := true.B
    }
    // Bounded acquire local-L1D visibility sync: pulse the CU-local L1D
    // invalidate, wait a small fixed drain window, then mark the requesting
    // warp ready to re-execute its acquire operation.
    when(!weakSyncActive.get && weakSyncPending.get.asUInt.orR) {
      val sw = PriorityEncoder(weakSyncPending.get.asUInt)
        .pad(math.max(1, log2Ceil(W)))
      weakSyncActive.get := true.B
      weakSyncWarp.get := sw
      weakSyncHold.get := 3.U
      weakLocalFlushWire := true.B
    }
    when(weakSyncActive.get) {
      when(weakSyncHold.get === 0.U) {
        weakSyncActive.get := false.B
        weakSyncWarp.get := 0.U
        weakSyncReady.get(weakSyncWarp.get) := true.B
        weakSyncPending.get(weakSyncWarp.get) := false.B
        memBlocked(weakSyncWarp.get) := false.B
      }.otherwise {
        weakSyncHold.get := weakSyncHold.get - 1.U
      }
    }
    // Kernel-end drain: once every warp is finished, flush remaining buffered
    // stores so the backing image reflects all completed program stores.
    when(started && !doneReg && !faultReg && allZero && noOpenRegions &&
      state =/= sPath) {
      for (w <- 0 until W) {
        when(weakBuf.get(w)(0).valid &&
          !(weakDrainActive.get && weakDrainWarp.get === w.U) &&
          !weakDrainReq.get(w)) {
          weakDrainReq.get(w) := true.B
        }
      }
    }
  }

  // A single register-file write port: at most one slot retires per cycle, so
  // the selected slot captures its destination words here and the writes are
  // emitted once outside the per-slot block. Keeping one write site is also
  // what keeps the elaborated RTL bounded (two independent dynamic writes into
  // the 32x32 register file expand the write muxes super-linearly).
  val wbValid = WireDefault(false.B)
  val wbWarp = WireDefault(0.U(math.max(1, log2Ceil(W)).W))
  val wbTyp = WireDefault(0.U(3.W))
  val wbRd = WireDefault(0.U(GprBits.W))
  val wbRdUni = WireDefault(false.B)
  val wbLaneMask = WireDefault(0.U(L.W))
  val wbWords = WireInit(VecInit(Seq.fill(L)(
    VecInit(Seq.fill(4)(0.U(32.W))))))

  val probeWanted = VecInit((0 until NS).map(s =>
    mValid(s) && mIsShared(s) && !mBankCounted(s)))
  val probeValid = probeWanted.asUInt.orR
  val probeSel = PriorityEncoder(probeWanted).pad(SlotIdxW)

  for (s <- 0 until NS) {
    when(mValid(s) && !faultReg) {
      val mw = mWarp(s)
      val isDrainSlot = if (weakOn) mDrain.get(s) else false.B
      val lane = mLane(s)
      val laneIdx = lane(log2Ceil(L) - 1, 0)
      val validLane = lane < L.U
      val addr = mAddr(s)(laneIdx)
      val byteOff = addr(1, 0)
      val size = MuxLookup(mTyp(s), 4.U)(
        Seq(0.U -> 1.U, 1.U -> 1.U, 2.U -> 2.U, 3.U -> 2.U, 4.U -> 4.U,
          5.U -> 4.U, 6.U -> 8.U, 7.U -> 16.U)
      )
      val isStore = mOp(s) === ISA.Mem.STG.U || mOp(s) === ISA.Mem.ST.U ||
        mOp(s) === ISA.Mem.STS.U || mOp(s) === ISA.Mem.STS64.U
      val isAtomic = mAtomic(s)
      val isAtomic64 = isAtomic && size === 8.U
      val noReturn = mOp(s) === ISA.Mem.RED.U
      val byteShift = byteOff * 8.U
      val maskBits = Mux(size === 1.U, "h1".U(4.W),
        Mux(size === 2.U, "h3".U(4.W), "hf".U(4.W)))
      val strb = (maskBits << byteOff)(3, 0)
      val storeData = (mStore(s)(laneIdx) << byteShift)(31, 0)
      // 64/128-bit loads/stores are split into aligned 32-bit word
      // transactions: the lane is served once per word, `mWord` walking
      // 0..words-1.  A 64-bit atomic is a single 8-byte RMW transaction.
      val multiWord = size > 4.U && !isAtomic
      val words = size >> 2
      val lastWord = mWord(s) === (words - 1.U)
      val wordAddr = Mux(isAtomic64, addr,
        (addr + (mWord(s) << 2.U))(c.addrBits - 1, 0))
      val wordStoreData = Mux(multiWord, mStoreW(s)(laneIdx)(mWord(s)), storeData)
      val wordStrb = Mux(multiWord, "hf".U(4.W), strb)
      // Global word-mode requests use the L1D/L2 convention: byte address plus
      // a word-relative 4-bit strobe/data (the L2 shifts it by addr[5:0] for
      // line merges, and the backing store applies it at the unaligned byte
      // address on write-through misses).  The shifted form above is for
      // SharedMem, whose word array ignores byte strobes.
      val globalStoreData =
        Mux(multiWord, mStoreW(s)(laneIdx)(mWord(s)), mStore(s)(laneIdx))
      val globalStrb = Mux(multiWord, "hf".U(4.W), maskBits)

      def completeWord(idx: UInt, data: UInt, dataHi: UInt = 0.U): Unit = {
        when(isAtomic64) {
          mLdW(s)(idx)(0) := data
          mLdW(s)(idx)(1) := dataHi
          mServed(s)(idx) := true.B
          mLane(s) := lane + 1.U
          mWord(s) := 0.U
        }.elsewhen(multiWord) {
          mLdW(s)(idx)(mWord(s)) := data
          when(lastWord) {
            mServed(s)(idx) := true.B
            mLane(s) := Mux(mIsConst(s), L.U, lane + 1.U)
            mWord(s) := 0.U
          }.otherwise {
            mWord(s) := mWord(s) + 1.U
          }
        }.otherwise {
          mLd(s)(idx) := data
          if (c.coalesce) { mServed(s)(idx) := true.B }
          mLane(s) := Mux(mIsConst(s), L.U, lane + 1.U)
        }
        mXlValid(s) := false.B
        mBusy(s) := false.B
      }

      // Active lanes of this instruction that no line request has covered yet
      // and that share the current lane's 64-byte line.
      val member = Wire(Vec(L, Bool()))
      if (c.coalesce) {
        for (l <- 0 until L) {
          member(l) := mExec(s)(l) && !mServed(s)(l) &&
            (mAddr(s)(l)(c.addrBits - 1, 6) === addr(c.addrBits - 1, 6))
        }
      } else {
        for (l <- 0 until L) { member(l) := false.B }
      }

      // Group coalescing eligibility. Size is uniform for the instruction, but
      // alignment is per lane, so one unaligned member forces the group back to
      // the serialised path (the RTL has no byte-masked word loads). 32-bit,
      // aligned 64-bit and aligned 16-byte (G2.10) global accesses line-coalesce;
      // a 64-bit group spans two adjacent 32-bit words per lane and a 128-bit
      // group four words. A naturally 16-byte-aligned 128-bit access never
      // crosses a 64-byte line.
      val wide64Group = mTyp(s) === ISA.TYP_U64.U
      val wide128Group = mTyp(s) === ISA.TYP_128.U
      val lineGroup = if (c.coalesce) {
        val opOk = io.coalesceEn && !mIsShared(s) && !mIsConst(s) && !mAtomic(s) &&
          (mTyp(s) === ISA.TYP_U32.U || mTyp(s) === ISA.TYP_S32.U ||
            mTyp(s) === ISA.TYP_U64.U || mTyp(s) === ISA.TYP_128.U)
        val aligned = (0 until L).map { l =>
          !member(l) || Mux(wide128Group, mAddr(s)(l)(3, 0) === 0.U,
            Mux(wide64Group, mAddr(s)(l)(2, 0) === 0.U,
              mAddr(s)(l)(1, 0) === 0.U))
        }.reduce(_ && _)
        // A masked line write cannot express "later lane wins" for two lanes
        // writing the same word. For naturally aligned 64/128-bit accesses two
        // lanes overlap iff their aligned start word matches, so the same start
        // check covers every width. Loads may share words freely.
        val dupWord = (0 until L).map { l =>
          member(l) && (0 until l).map { m =>
            member(m) && (mAddr(s)(m)(5, 2) === mAddr(s)(l)(5, 2))
          }.reduceOption(_ || _).getOrElse(false.B)
        }.reduce(_ || _)
        val uniqueWords = !isStore || !dupWord
        opOk && (PopCount(member) > 1.U) && aligned && uniqueWords
      } else {
        false.B
      }

      // Full 512-bit data and 64-bit byte strobes of a coalesced line write.
      // A 64-bit lane contributes its low word at addr[5:2] and high word at
      // addr[5:2]+1; a 128-bit lane contributes four contiguous words from
      // addr[5:2] (little-endian, register window low word first).
      val (lineData, lineStrb) = if (c.coalesce) {
        val lineWords = Wire(Vec(c.dataBits / 32, UInt(32.W)))
        val lineStrbs = Wire(Vec(c.dataBits / 32, UInt(4.W)))
        for (w <- 0 until c.dataBits / 32) {
          lineWords(w) := 0.U
          lineStrbs(w) := 0.U
        }
        for (w <- 0 until c.dataBits / 32) {
          for (l <- 0 until L) {
            val laneWord = mAddr(s)(l)(5, 2)
            val hits = member(l) && Mux(wide128Group,
              (0 until 4).map(k =>
                (laneWord +& k.U)(3, 0) === w.U).reduce(_ || _),
              Mux(wide64Group,
                laneWord === w.U || (laneWord +& 1.U)(3, 0) === w.U,
                laneWord === w.U))
            when(hits) {
              lineWords(w) := Mux(wide128Group,
                Mux(laneWord === w.U, mStoreW(s)(l)(0),
                  Mux((laneWord +& 1.U)(3, 0) === w.U, mStoreW(s)(l)(1),
                    Mux((laneWord +& 2.U)(3, 0) === w.U,
                      mStoreW(s)(l)(2), mStoreW(s)(l)(3)))),
                Mux(wide64Group,
                  Mux(laneWord === w.U, mStoreW(s)(l)(0),
                    mStoreW(s)(l)(1)),
                  mStore(s)(l)))
              lineStrbs(w) := "hf".U(4.W)
            }
          }
        }
        (lineWords.asUInt, lineStrbs.asUInt)
      } else {
        (0.U(c.dataBits.W), 0.U((c.dataBits / 8).W))
      }

      when(mBusy(s)) {
        when(mIsShared(s)) {
          when(sRespSlot(s)) {
            completeWord(laneIdx, io.sresp.bits.data,
                         io.sresp.bits.dataHi)
          }
        }.otherwise {
          when(dRespSlot(s)) {
            if (c.coalesce) {
              when(io.dresp.bits.line) {
                // One line covers every member lane: retire the whole group and
                // hand each lane the word at its own address offset.
                val fill = VecInit(Seq.tabulate(c.dataBits / 32) { i =>
                  io.dresp.bits.lineData(32 * i + 31, 32 * i)
                })
                for (l <- 0 until L) {
                  when(member(l)) {
                    mServed(s)(l) := true.B
                    when(!isStore) {
                      val laneWord = mAddr(s)(l)(5, 2)
                      when(wide128Group) {
                        for (k <- 0 until 4) {
                          mLdW(s)(l)(k) := fill((laneWord +& k.U)(3, 0))
                        }
                      }.elsewhen(wide64Group) {
                        mLdW(s)(l)(0) := fill(laneWord)
                        mLdW(s)(l)(1) := fill((laneWord +& 1.U)(3, 0))
                      }.otherwise {
                        mLd(s)(l) := fill(laneWord)
                      }
                    }
                  }
                }
                mXlValid(s) := false.B
                mBusy(s) := false.B
              }.otherwise {
                completeWord(laneIdx, io.dresp.bits.data,
                             io.dresp.bits.dataHi)
              }
            } else {
              completeWord(laneIdx, io.dresp.bits.data,
                           io.dresp.bits.dataHi)
            }
          }
        }
      }.elsewhen(!validLane) {
        // Retire one slot per cycle so a single register-file write port is
        // never driven by two instructions at once.
        when(finishGrant(s)) {
          // RED has no destination; ATOM/ATOMS return the old word in mLd.
          wbValid := !isDrainSlot && !isStore && !noReturn
          when(!isStore && !noReturn) {
            wbWarp := mw
            wbTyp := mTyp(s)
            wbRd := mRd(s)
            wbRdUni := mRdUni(s)
            wbLaneMask := mExec(s).asUInt
            for (l <- 0 until L) {
              for (k <- 0 until 4) { wbWords(l)(k) := 0.U }
              val laddr = mAddr(s)(l)
              val off = laddr(1, 0)
              val sh = off * 8.U
              val lsize = MuxLookup(mTyp(s), 4.U)(
                Seq(0.U -> 1.U, 1.U -> 1.U, 2.U -> 2.U, 3.U -> 2.U,
                  4.U -> 4.U, 5.U -> 4.U))
              val raw = Mux(mIsConst(s), mLd(s)(0), mLd(s)(l)) >> sh
              val ext = Mux(lsize === 1.U,
                Mux(mTyp(s) === ISA.TYP_S8.U, raw(7, 0).asSInt.pad(32).asUInt,
                  raw(7, 0).pad(32)),
                Mux(lsize === 2.U,
                  Mux(mTyp(s) === ISA.TYP_S16.U,
                    raw(15, 0).asSInt.pad(32).asUInt, raw(15, 0).pad(32)),
                  raw))
              when(mTyp(s) === ISA.TYP_128.U) {
                for (k <- 0 until 4) {
                  wbWords(l)(k) := Mux(mIsConst(s), mLdW(s)(0)(k), mLdW(s)(l)(k))
                }
              }.elsewhen(mTyp(s) === ISA.TYP_U64.U) {
                wbWords(l)(0) := Mux(mIsConst(s), mLdW(s)(0)(0), mLdW(s)(l)(0))
                wbWords(l)(1) := Mux(mIsConst(s), mLdW(s)(0)(1), mLdW(s)(l)(1))
              }.otherwise {
                wbWords(l)(0) := ext
              }
            }
          }
          when(!isDrainSlot) {
            pc(mw) := pc(mw) + Mux(RfLongInst.isLongWord(mInst(s)), 16.U, 8.U)
          }
          mValid(s) := false.B
          mBusy(s) := false.B
          mPhase(s) := 0.U
          mXlValid(s) := false.B
          mBankCounted(s) := false.B
          slotRetire(s) := !isDrainSlot
          if (weakOn) { when(isDrainSlot) { mDrain.get(s) := false.B } }
        }
      }.elsewhen(mIsConst(s)) {
        slotDreqValid(s) := true.B
        slotDreqBits(s).write := false.B
        slotDreqBits(s).addr := wordAddr
        slotDreqBits(s).cachePolicy := mCachePolicy(s)
        when(gEnq && gSel === s.U) {
          mBusy(s) := true.B
          mXlValid(s) := false.B
        }
      }.elsewhen(mExec(s)(laneIdx) && !mServed(s)(laneIdx)) {
        when(mIsShared(s)) {
          slotSreqValid(s) := true.B
          slotSreqBits(s).write := isStore
          slotSreqBits(s).addr := wordAddr(14, 0)
          slotSreqBits(s).data := wordStoreData
          slotSreqBits(s).strb := wordStrb
          slotSreqBits(s).atomic := isAtomic
          slotSreqBits(s).atomicOp := mAtomicOp(s)
          slotSreqBits(s).atomicSize := Mux(mTyp(s) === ISA.TYP_U64.U,
            3.U(2.W), 2.U(2.W))
          slotSreqBits(s).atomicData := Cat(
            mStoreW(s)(laneIdx)(1), mStoreW(s)(laneIdx)(0))
          slotSreqBits(s).atomicCmp := mCmp(s)(laneIdx)
          slotSreqBits(s).atomicSigned := mAtomicSigned(s)
          when(sEnq && sSel === s.U) {
            mBusy(s) := true.B
            mXlValid(s) := false.B
          }
        }.otherwise {
          def issueGlobal(paddr: UInt): Unit = {
            slotDreqValid(s) := true.B
            slotDreqBits(s).write := isStore
            slotDreqBits(s).addr := (paddr + (mWord(s) << 2.U))(c.addrBits - 1, 0)
            slotDreqBits(s).data := globalStoreData
            slotDreqBits(s).strb := globalStrb
            slotDreqBits(s).atomic := isAtomic
            slotDreqBits(s).atomicOp := mAtomicOp(s)
            slotDreqBits(s).atomicSize := Mux(mTyp(s) === ISA.TYP_U64.U,
              3.U(2.W), 2.U(2.W))
            slotDreqBits(s).atomicData := Cat(
              mStoreW(s)(laneIdx)(1), mStoreW(s)(laneIdx)(0))
            slotDreqBits(s).atomicCmp := mCmp(s)(laneIdx)
            slotDreqBits(s).atomicSigned := mAtomicSigned(s)
            slotDreqBits(s).cachePolicy := mCachePolicy(s)
            when(gEnq && gSel === s.U) {
              mBusy(s) := true.B
              mXlValid(s) := false.B
            }
          }
          def issueGlobalLine(paddr: UInt): Unit = {
            slotDreqValid(s) := true.B
            slotDreqBits(s).write := isStore
            slotDreqBits(s).addr := Cat(paddr(c.addrBits - 1, 6), 0.U(6.W))
            slotDreqBits(s).line := true.B
            slotDreqBits(s).lineData := lineData
            slotDreqBits(s).lineStrb := lineStrb
            slotDreqBits(s).atomic := false.B
            slotDreqBits(s).cachePolicy := mCachePolicy(s)
            when(gEnq && gSel === s.U) {
              mBusy(s) := true.B
              mXlValid(s) := false.B
            }
          }
          if (c.useMmu) {
            // The slot stays live during translation, so issue/retry only in
            // the access phase. Re-asserting a translation request while the
            // MMU is busy would violate its single-outstanding contract.
            when(mPhase(s) === 0.U) {
              when(!mXlValid(s)) {
                // Global lane access: translate the virtual address first. A
                // whole 64-byte line lies inside one 4 KiB page, so translating
                // the group leader covers every member.
                val req = io.mmuReq.get
                req.valid := true.B
                req.bits.vaddr := mVaddr(s)(laneIdx)
                // Atomic RMW accesses need write permission even for a failed CAS.
                req.bits.write := isStore || isAtomic
                req.bits.exec := false.B
                req.bits.user := io.mmuUser.get
                when(req.ready) { mPhase(s) := 1.U }
              }.otherwise {
                if (c.coalesce) {
                  when(lineGroup) { issueGlobalLine(mXlPaddr(s)) }
                    .otherwise { issueGlobal(mXlPaddr(s)) }
                } else {
                  issueGlobal(mXlPaddr(s))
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
        mLane(s) := lane + 1.U
      }
    }
  }

  // Single register-file writeback for the slot granted above.
  when(wbValid) {
    for (l <- 0 until L) {
      when(wbLaneMask(l)) {
        when(wbTyp === ISA.TYP_128.U) {
          // Four destination registers per lane; writes to R0 are discarded.
          for (k <- 0 until 4) {
            val idx = (wbRd +& k.U)(GprBits - 1, 0)
            when(idx =/= 0.U) { regs(wbWarp)(l.U)(idx) := wbWords(l)(k) }
          }
        }.elsewhen(wbTyp === ISA.TYP_U64.U) {
          // Even register pair per lane (window checked at decode).
          when(wbRd =/= 0.U) { regs(wbWarp)(l.U)(wbRd) := wbWords(l)(0) }
          val hi = (wbRd +& 1.U)(GprBits - 1, 0)
          when(hi =/= 0.U) { regs(wbWarp)(l.U)(hi) := wbWords(l)(1) }
        }.otherwise {
          when(wbRd =/= 0.U) {
            when(wbRdUni) { uregs(wbWarp)(wbRd(3, 0)) := wbWords(l)(0) }
              .otherwise { regs(wbWarp)(l.U)(wbRd) := wbWords(l)(0) }
          }
        }
      }
    }
  }

  // Translation state --------------------------------------------------------
  // One MMU response per global lane access (translation is single-outstanding,
  // so `useMmu` folds the LSU to one slot). A fault maps to the ISA page fault
  // (code 3), retires every lane of the issuing warp and records the address and
  // access type for the per-CU `MMU_FAULT*` window.
  if (c.useMmu) {
    when(mValid(0) && mPhase(0) === 1.U && !faultReg) {
      val laneIdx = mLane(0)(log2Ceil(L) - 1, 0)
      val isStore = mOp(0) === ISA.Mem.STG.U || mOp(0) === ISA.Mem.ST.U ||
        mOp(0) === ISA.Mem.STS.U || mOp(0) === ISA.Mem.STS64.U ||
        mOp(0) === ISA.Mem.ATOM.U ||
        mOp(0) === ISA.Mem.RED.U
      val resp = io.mmuResp.get
      resp.ready := true.B
      when(resp.valid) {
        when(resp.bits.fault) {
          faultReg := true.B
          faultCodeReg := 3.U
          when(!mmuFaultValid) {
            mmuFaultValid := true.B
            mmuFaultCode := resp.bits.faultCode
            mmuFaultAddr := mVaddr(0)(laneIdx)
            mmuFaultWrite := isStore
            mmuFaultExec := false.B
          }
          when(!faultReg) {
            faultPcReg := pc(mWarp(0))
            faultLaneReg := mLane(0)(5, 0)
            faultWarpReg := mWarp(0).pad(4)
            faultAddrReg := mVaddr(0)(laneIdx)
            faultAccessReg := Mux(isStore, 2.U, 1.U)
          }
          for (wb <- 0 until W) {
            exited(wb) := exited(wb) | active(wb)
            active(wb) := 0.U
            maskDepth(wb) := 0.U
            memBlocked(wb) := false.B
          }
          for (s <- 0 until NS) { mValid(s) := false.B; mBusy(s) := false.B }
          sbComplete(mWarp(0)) := true.B
          fenceActive := false.B
          // A data fault also tears down a fetch that is in flight so a
          // fetched instruction cannot execute after STATUS.FAULT.
          ifPaddrValid.get := false.B
          state := sIdle
        }.otherwise {
          mXlPaddr(0) := resp.bits.paddr
          mXlValid(0) := true.B
          mPhase(0) := 0.U
        }
      }
    }
    // MMU_FLUSH clears the sticky fault record (the MMU itself clears its TLB
    // and page-walk cache from the same signal).
    when(io.mmuFlush.get) {
      mmuFaultValid := false.B
    }
  }

  // Retire: mark the owning warp's scoreboard entry complete and release any
  // warp parked because no slot could accept it. In-flight responses for an
  // aborted slot are drained by the queue path and dropped (the slot is no
  // longer valid), so no stale store or register write can commit.
  for (s <- 0 until NS) {
    when(slotRetire(s)) { sbComplete(mWarp(s)) := true.B }
  }
  when(slotRetire.asUInt.orR || fenceDone || weakDrainDonePulse) {
    for (w <- 0 until W) { memBlocked(w) := false.B }
  }
  when(fenceDone) { sbComplete(fenceWarp) := true.B }

  // Shared-memory bank probe: observe the warp address pattern once per
  // shared-memory instruction. At most one slot is probed per cycle; the
  // counters are updated in the perf block.
  bankProbe.io.valid := probeValid
  bankProbe.io.write := mOp(probeSel) === ISA.Mem.STG.U ||
    mOp(probeSel) === ISA.Mem.ST.U || mOp(probeSel) === ISA.Mem.STS.U ||
    mOp(probeSel) === ISA.Mem.STS64.U || mOp(probeSel) === ISA.Mem.ATOMS.U
  bankProbe.io.sizeBytes := MuxLookup(mTyp(probeSel), 4.U(5.W))(
    Seq(0.U -> 1.U(5.W), 1.U -> 1.U(5.W), 2.U -> 2.U(5.W), 3.U -> 2.U(5.W),
      4.U -> 4.U(5.W), 5.U -> 4.U(5.W), 6.U -> 8.U(5.W), 7.U -> 16.U(5.W)))
  bankProbe.io.laneMask := mExec(probeSel).asUInt
  bankProbe.io.laneAddr := VecInit((0 until L).map { l =>
    mAddr(probeSel)(l)(log2Ceil(c.smemBytes) - 1, 0)
  })
  when(probeValid) { mBankCounted(probeSel) := true.B }

  io.dbg.pc := pc(0)
  io.dbg.state := state
  io.dbg.inst := instReg
  io.dbg.active := active(0)
  io.dbg.flags := Cat(started, doneReg, faultReg, io.launch.ready, barWait(0), fenceDbgSeen)
  io.dbg.gpr1 := regs(0)(0)(1)
  io.dbg.gpr2 := regs(0)(0)(2)
  io.dbg.gpr8 := regs(0)(0)(8)
  io.dbg.gpr10 := regs(0)(0)(10)
  io.dbg.retired := retired

  // Barrier release ----------------------------------------------------------
  if (externalBarrier) {
    io.extBarWait.get := barWait.asUInt.orR || barArrived.asUInt.orR
    when(io.extBarAck.get) {
      for (wb <- 0 until W) {
        barWait(wb) := false.B
        barArrived(wb) := false.B
      }
    }
  } else {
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
  }

  if (externalBarrier) {
    when(io.extAbort.get && !faultReg) {
      for (wb <- 0 until W) {
        exited(wb) := exited(wb) | active(wb)
        active(wb) := 0.U
        maskDepth(wb) := 0.U
        memBlocked(wb) := false.B
        fenceReq(wb) := false.B
        fenceHold(wb) := 0.U
      }
      for (s <- 0 until NS) { mValid(s) := false.B; mBusy(s) := false.B }
      fenceActive := false.B
      state := sIdle
    }
  }

  // G3.2/G3.1b RF evidence clear: host RF_CTL bit1 or the global PERF_CTL.
  when(io.perfClear || io.rfClear) {
    rfReadsCnt := 0.U
    rfUniformCnt := 0.U
    rfConflictCnt := 0.U
    rfConflictCyclesCnt := 0.U
    rfCollectCyclesCnt := 0.U
    rfEnteredCnt := 0.U
    rfIssuedCnt := 0.U
    rfBypassCnt := 0.U
    rfStallCnt := 0.U
    rfDiscardCnt := 0.U
    rfBankedWritesCnt := 0.U
    rfLastInfoReg := 0.U
    if (RfExtended) {
      rfLongInstCnt.get := 0.U
      rfLongAluCnt.get := 0.U
      rfLongVecCnt.get := 0.U
      rfHighReadCnt.get := 0.U
      rfHighWriteCnt.get := 0.U
      rfVecGroupCnt.get := 0.U
      rfVecWbCyclesCnt.get := 0.U
      rfRejectCnt.get := 0.U
    }
  }

  // A3.2 scalar/uniform datapath evidence. Cleared by PERF_CTL.clear or the
  // opt-in SCALAR_CTL clear bit (bridged through `scalarClear`).
  if (scalarOn) {
    val si = scalarInstsCnt.get
    val sr = scalarReadsCnt.get
    val se = scalarExportsCnt.get
    val ss = scalarStallsCnt.get
    val sj = scalarRejectsCnt.get
    val sl = scalarLastInfoReg.get
    when(io.perfClear || io.scalarClear.get) {
      si := 0.U
      sr := 0.U
      se := 0.U
      ss := 0.U
      sj := 0.U
      sl := 0.U
    }.otherwise {
      when(scalarAluExec) {
        si := si + 1.U
        sr := sr + scalarAluReads.pad(32)
      }
      when(scalarExportFire) { se := se + 1.U }
      when(scalarExportHold) { ss := ss + 1.U }
      when(scalarRejectEvent) { sj := sj + 1.U }
      when(scalarLastEvent) {
        sl := Cat(1.U(1.W), w.pad(4), scalarLastKind, scalarLastOp,
          scalarLastAux, scalarLastData)
      }
    }
    val sp = io.scalarPerf.get
    sp.insts := si
    sp.reads := sr
    sp.exports := se
    sp.exportStalls := ss
    sp.rejects := sj
    sp.lastInfo := sl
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
  val perfIssueFire = issueEvent
  val activeWarps = (0 until W).map(wb =>
    Mux(active(wb).orR, 1.U(32.W), 0.U(32.W)))
    .reduce((a, b) => (a + b)(31, 0))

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
  io.perf.rfReads := rfReadsCnt
  io.perf.rfUniformReads := rfUniformCnt
  io.perf.rfBankConflicts := rfConflictCnt
  io.perf.rfConflictCycles := rfConflictCyclesCnt
  io.perf.rfCollectCycles := rfCollectCyclesCnt
  io.perf.rfCollectorEntered := rfEnteredCnt
  io.perf.rfCollectorIssued := rfIssuedCnt
  io.perf.rfCollectorBypass := rfBypassCnt
  io.perf.rfCollectorStalls := rfStallCnt
  io.perf.rfCollectorDiscards := rfDiscardCnt
  io.perf.rfBankedWrites := rfBankedWritesCnt
  io.perf.rfLastInfo := rfLastInfoReg
  if (RfExtended) {
    val rw = io.rfWavePerf.get
    rw.longInsts := rfLongInstCnt.get
    rw.longAlu := rfLongAluCnt.get
    rw.longVec := rfLongVecCnt.get
    rw.highReads := rfHighReadCnt.get
    rw.highWrites := rfHighWriteCnt.get
    rw.vecGroups := rfVecGroupCnt.get
    rw.vecWbCycles := rfVecWbCyclesCnt.get
    rw.rejects := rfRejectCnt.get
  }
  io.perf.warpIssued := perfWarpIssued
  io.perf.pcTag := perfPcTag(io.perfPcIndex)
  io.perf.pcCount := perfPcCount(io.perfPcIndex).pad(32)
  io.perf.pcEntries := PopCount(VecInit(
    (0 until PerfPcEntries).map(i => perfPcCount(i) =/= 0.U))).pad(8)
}
