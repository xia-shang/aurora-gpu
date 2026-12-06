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
class ComputeUnit(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val launch = Flipped(Decoupled(new KernelLaunch(c)))
    val done = Decoupled(new WgDone)
    val mem = new AuroraMemPort(c)
    // Page-table walk port (only with c.useMmu): one more single-outstanding
    // master, joined into the top-level arbiter so no top-level port is added.
    val mmuMem = if (c.useMmu) Some(new AuroraMemPort(c)) else None
    val mmuCfg = if (c.useMmu) Some(new Bundle {
      val enable = Input(Bool())
      val satp = Input(UInt(64.W))
      val flush = Input(Bool())
      /** MMU v2: U/S mode (bit0), sstatus.SUM (bit1) and MXR (bit2). */
      val user = Input(Bool())
      val sum = Input(Bool())
      val mxr = Input(Bool())
      /** SFENCE.VMA-with-ASID style flush, pulsed for one cycle. */
      val flushAsid = Input(Bool())
      val flushAsidVal = Input(UInt(MMU.ASID_BITS.W))
    }) else None
    val mmuFault = if (c.useMmu) Some(Output(new MmuFault)) else None
    val clockCount = Input(UInt(64.W))
    /** Lane-coalescer enable, broadcast from the host CSR file. */
    val coalesceEn = Input(Bool())
    /** One-cycle perf-counter clear pulse (host `PERF_CTL`). */
    val perfClear = Input(Bool())
    /** Kernel sequence number, so a trace entry can be grouped into a kernel. */
    val kernelId = Input(UInt(8.W))
    /** Trace-ring read index selected by `PERF_CU_TRACE_INDEX`. */
    val perfTraceIndex = Input(UInt(9.W))
    /** PC-hotspot read index selected by `PERF_CU_PC_INDEX`. */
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
      // G3.1/G3.6 counters.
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
      val wgDone = UInt(32.W)
      val traceCount = UInt(16.W)
      val traceCap = UInt(16.W)
      val traceOverflow = Bool()
      val traceWg = UInt(32.W)
      val traceKernel = UInt(8.W)
      val traceFlags = UInt(8.W)
      val traceStart = UInt(48.W)
      val traceEnd = UInt(48.W)
      val pcTag = UInt(32.W)
      val pcCount = UInt(32.W)
      val pcEntries = UInt(8.W)
      val l1ReadReqs = UInt(32.W)
      val l1ReadHits = UInt(32.W)
      val l1WriteReqs = UInt(32.W)
      val l1AtomicReqs = UInt(32.W)
      val l1MemReqs = UInt(32.W)
      val l1MemBytes = UInt(32.W)
      val iReqs = UInt(32.W)
      val iHits = UInt(32.W)
      val iMemReqs = UInt(32.W)
      val iMemBytes = UInt(32.W)
    })
    /** Coalescer diagnostics: L1D data requests, of which line requests, and
      * the L1D -> L2 memory requests they produced (free-running counters). */
    val l1Req = Output(UInt(32.W))
    val l1Line = Output(UInt(32.W))
    val l1Mem = Output(UInt(32.W))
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

  val core = Module(new SIMTCore(c))
  val l1d = Module(new L1D(c))
  val l1i = Module(new L1I(c))
  val smem = Module(new SharedMem(c))
  val arb = Module(new MemArbiter(c, 2))

  core.io.launch <> io.launch
  core.io.clockCount := io.clockCount
  core.io.coalesceEn := io.coalesceEn
  core.io.perfClear := io.perfClear
  core.io.perfPcIndex := io.perfPcIndex
  io.dbg <> core.io.dbg
  core.io.dreq <> l1d.io.req
  core.io.dresp <> l1d.io.resp
  core.io.ireq <> l1i.io.req
  core.io.iresp <> l1i.io.resp
  core.io.sreq <> smem.io.req
  core.io.sresp <> smem.io.resp

  arb.io.in(0) <> l1d.io.mem
  arb.io.in(1) <> l1i.io.mem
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
  l1i.io.perfClear := io.perfClear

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
  io.perf.iReqs := l1i.io.stats.reqs
  io.perf.iHits := l1i.io.stats.hits
  io.perf.iMemReqs := l1i.io.stats.memReqs
  io.perf.iMemBytes := l1i.io.stats.memBytes

  if (c.useMmu) {
    val mmu = Module(new MMU(c))
    val cfg = io.mmuCfg.get
    mmu.io.satp := cfg.satp
    mmu.io.enable := cfg.enable
    mmu.io.flush := cfg.flush
    mmu.io.flushAsid := cfg.flushAsid
    mmu.io.flushAsidVal := cfg.flushAsidVal
    mmu.io.sum := cfg.sum
    mmu.io.mxr := cfg.mxr
    core.io.mmuFlush.get := cfg.flush
    core.io.mmuUser.get := cfg.user

    // LSU translation channel.
    core.io.mmuReq.get <> mmu.io.req
    mmu.io.resp <> core.io.mmuResp.get

    // Page-table walker master. Both sides are masters, so connect field by
    // field (bulk `<>` would fight over the response-channel direction).
    val walk = io.mmuMem.get
    walk.req.valid := mmu.io.mem.req.valid
    walk.req.bits := mmu.io.mem.req.bits
    mmu.io.mem.req.ready := walk.req.ready
    mmu.io.mem.resp.valid := walk.resp.valid
    mmu.io.mem.resp.bits := walk.resp.bits
    walk.resp.ready := mmu.io.mem.resp.ready

    // Fault telemetry passthrough.
    val fault = io.mmuFault.get
    val coreFault = core.io.mmuFault.get
    fault.valid := coreFault.valid
    fault.code := coreFault.code
    fault.addr := coreFault.addr
    fault.write := coreFault.write
  }

  val curWg = Reg(UInt(32.W))
  val sent = RegInit(false.B)
  when(io.launch.fire) {
    curWg := io.launch.bits.wgId
    sent := false.B
  }
  io.done.valid := core.io.done && !sent
  io.done.bits.wgId := curWg
  io.done.bits.fault := core.io.fault
  io.done.bits.faultCode := core.io.faultCode
  when(io.done.fire) { sent := true.B }
}
