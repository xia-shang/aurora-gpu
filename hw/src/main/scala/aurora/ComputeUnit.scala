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
    }) else None
    val mmuFault = if (c.useMmu) Some(Output(new MmuFault)) else None
    val clockCount = Input(UInt(64.W))
    /** Lane-coalescer enable, broadcast from the host CSR file. */
    val coalesceEn = Input(Bool())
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

  if (c.useMmu) {
    val mmu = Module(new MMU(c))
    val cfg = io.mmuCfg.get
    mmu.io.satp := cfg.satp
    mmu.io.enable := cfg.enable
    mmu.io.flush := cfg.flush
    core.io.mmuFlush.get := cfg.flush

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
