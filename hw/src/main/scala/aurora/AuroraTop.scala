package aurora

import chisel3._
import chisel3.util._

/** Aurora GPU top level: host register file, command processor, workgroup
  * scheduler, CUs, rasterizer, ROP and L2.
  *
  * Two launch paths share one workgroup scheduler and one set of graphics
  * blocks:
  *
  *  - the legacy host path, where firmware programs the launch/raster/ROP
  *    registers and starts a grid with `CONTROL.start`;
  *  - the command-ring path, where [[CommandProcessor]] fetches DISPATCH and
  *    DRAW commands and drives launches, rasterizer and ROP itself.
  *
  * `CP_ENABLE` selects exactly one path. When it is clear the legacy register
  * semantics are unchanged (old firmware and tests keep working); when it is
  * set the CP owns launch, raster and ROP control, and the host-visible CP
  * registers report ring/fence/IRQ/fault state.
  */
class AuroraTop(c: AuroraConfig = AuroraConfig.default) extends Module {
  val io = IO(new Bundle {
    val host = Flipped(new HostBus)
    val mem = new AuroraMemPort(c)
    val mem2 = new AuroraMemPort(c)
    val irq = Output(Bool())
  })

  val cus = Seq.fill(c.numCU)(Module(new ComputeUnit(c)))
  val raster = Module(new Rasterizer(c))
  val rop = Module(new ROP(c))
  val cp = Module(new CommandProcessor(c))
  // The CP memory master joins the CU request stream on the primary GPU port.
  // Keeping it on the existing port avoids changing the top-level interface.
  // Each CU contributes up to two masters: its L1 data/instruction port and,
  // when `useMmu`, its page-table walk port. Both join this arbiter, so the
  // walker traffic stays on the existing `io.mem` interface.
  val cuMasters = if (c.useMmu) 2 * c.numCU else c.numCU
  val arb = Module(new MemArbiter(c, cuMasters + 1))
  for (i <- 0 until c.numCU) {
    arb.io.in(i) <> cus(i).io.mem
    if (c.useMmu) { arb.io.in(c.numCU + i) <> cus(i).io.mmuMem.get }
  }
  arb.io.in(cuMasters) <> cp.io.mem
  io.mem <> arb.io.out
  // The fixed-function rasterizer and the ROP share the graphics memory
  // master. In silicon this joins the L2 crossbar; in the Verilator harness it
  // is the second external port. A 2-input round-robin arbiter is enough
  // because both blocks hold at most one request in flight, and the ROP only
  // starts after the rasterizer has finished.
  val gfxArb = Module(new MemArbiter(c, 2))
  gfxArb.io.in(0) <> raster.io.mem
  gfxArb.io.in(1) <> rop.io.mem
  // Connect fields explicitly: both sides are masters, so <> would fight over
  // the response-channel directions.
  io.mem2.req.valid := gfxArb.io.out.req.valid
  io.mem2.req.bits := gfxArb.io.out.req.bits
  gfxArb.io.out.req.ready := io.mem2.req.ready
  io.mem2.resp.ready := gfxArb.io.out.resp.ready
  gfxArb.io.out.resp.valid := io.mem2.resp.valid
  gfxArb.io.out.resp.bits := io.mem2.resp.bits

  val cycle = RegInit(0.U(64.W))
  cycle := cycle + 1.U
  for (i <- 0 until c.numCU) { cus(i).io.clockCount := cycle }

  // Host-visible registers.
  val codeAddr = RegInit(0.U(32.W))
  val constAddr = RegInit(0.U(32.W))
  val gridReg = RegInit(0.U(32.W))
  val blockReg = RegInit(32.U(32.W))
  val entryReg = RegInit(0.U(32.W))
  val fenceSeq = RegInit(0.U(32.W))
  val fenceAck = RegInit(0.U(32.W))
  val fbBase = RegInit(0.U(32.W))
  val fbWidth = RegInit(256.U(32.W))
  val fbHeight = RegInit(256.U(32.W))
  val scratch = RegInit(VecInit(Seq.fill(8)(0.U(32.W))))
  val rVBase = RegInit(0.U(32.W))
  val rTris = RegInit(0.U(32.W))
  val rFBase = RegInit(0.U(32.W))
  val rCountAddr = RegInit(0.U(32.W))
  val rWidth = RegInit(128.U(32.W))
  val rHeight = RegInit(128.U(32.W))
  val rasterStart = RegInit(false.B)
  rasterStart := false.B
  val rasterDone = RegInit(false.B)
  val rasterFault = RegInit(0.U(8.W))

  // ROP configuration, start pulse and completion.
  val ropFragBase = RegInit(0.U(32.W))
  val ropColorBase = RegInit(0.U(32.W))
  val ropDepthBase = RegInit(0.U(32.W))
  val ropFragCount = RegInit(0.U(32.W))
  val ropWidth = RegInit(128.U(32.W))
  val ropHeight = RegInit(128.U(32.W))
  val ropDepthEnable = RegInit(false.B)
  val ropDepthWrite = RegInit(false.B)
  val ropDepthFunc = RegInit(0.U(2.W))
  val ropBlendMode = RegInit(0.U(2.W))
  val ropWriteMask = RegInit(0xF.U(4.W))
  val ropStart = RegInit(false.B)
  ropStart := false.B
  val ropDone = RegInit(false.B)
  val ropFault = RegInit(0.U(8.W))
  val ropPassed = RegInit(0.U(32.W))

  // Command-processor configuration and status (CP MMIO window 0x0180..).
  val cpEnable = RegInit(false.B)
  val cpRingBase = RegInit(0.U(c.addrBits.W))
  val cpRingSize = RegInit(256.U(32.W))
  val cpRingTail = RegInit(0.U(32.W))
  val cpFenceSeq = RegInit(0.U(64.W))
  val cpIrqMask = RegInit(0.U(4.W))
  val cpIrqClear = RegInit(false.B)
  cpIrqClear := false.B
  val cpClearFault = RegInit(false.B)
  cpClearFault := false.B

  cp.io.ringBase := cpRingBase
  cp.io.ringSize := cpRingSize
  cp.io.ringTail := cpRingTail
  cp.io.enable := cpEnable
  cp.io.fenceSeq := cpFenceSeq
  cp.io.irqMask := cpIrqMask
  cp.io.irqClear := cpIrqClear
  cp.io.clearFault := cpClearFault
  cp.io.clockCount := cycle

  // MMU configuration (MMIO window 0x01e0..0x01f8), broadcast to every CU's
  // MMU and fault record. The host must only write these while the GPU is
  // quiescent; MMU_FLUSH is a one-cycle pulse and does not abort an in-flight
  // page walk (docs/mmu-integration.md §2.6).
  val mmuEnable = RegInit(false.B)
  val mmuSatpLo = RegInit(0.U(32.W))
  val mmuSatpHi = RegInit(0.U(32.W))
  val mmuFlush = RegInit(false.B)
  mmuFlush := false.B
  val mmuSatp = Cat(mmuSatpHi, mmuSatpLo)

  // Sticky first page fault (cleared by MMU_FLUSH).
  val mmuFaultValid = RegInit(false.B)
  val mmuFaultCode = RegInit(0.U(8.W))
  val mmuFaultAddr = RegInit(0.U(64.W))
  val mmuFaultWrite = RegInit(false.B)

  val cuMmuFaultValid = VecInit(
    if (c.useMmu) cus.map(_.io.mmuFault.get.valid) else Seq.fill(c.numCU)(false.B))
  val cuMmuFaultCode = VecInit(
    if (c.useMmu) cus.map(_.io.mmuFault.get.code) else Seq.fill(c.numCU)(0.U(8.W)))
  val cuMmuFaultAddr = VecInit(
    if (c.useMmu) cus.map(_.io.mmuFault.get.addr) else Seq.fill(c.numCU)(0.U(64.W)))
  val cuMmuFaultWrite = VecInit(
    if (c.useMmu) cus.map(_.io.mmuFault.get.write) else Seq.fill(c.numCU)(false.B))
  val anyCuMmuFault = cuMmuFaultValid.asUInt.orR
  val cuMmuFaultSel = PriorityEncoder(cuMmuFaultValid.asUInt)
  when(!mmuFaultValid && anyCuMmuFault) {
    mmuFaultValid := true.B
    mmuFaultCode := cuMmuFaultCode(cuMmuFaultSel)
    mmuFaultAddr := cuMmuFaultAddr(cuMmuFaultSel)
    mmuFaultWrite := cuMmuFaultWrite(cuMmuFaultSel)
  }
  when(mmuFlush) { mmuFaultValid := false.B }

  for (i <- 0 until c.numCU) {
    if (c.useMmu) {
      val cfg = cus(i).io.mmuCfg.get
      cfg.enable := mmuEnable
      cfg.satp := mmuSatp
      cfg.flush := mmuFlush
    }
  }

  // Lane coalescer control and diagnostics (docs/03-memory-model.md §3.2),
  // broadcast to every CU. The counters are free-running since reset; the host
  // samples them around a kernel to compare the serialised and coalesced
  // transaction counts.
  val coalesceEn = RegInit(c.coalesce.B)
  for (i <- 0 until c.numCU) { cus(i).io.coalesceEn := coalesceEn }
  val coalesceL1Req = (cus.map(_.io.l1Req).reduce(_ + _))(31, 0)
  val coalesceL1Line = (cus.map(_.io.l1Line).reduce(_ + _))(31, 0)
  val coalesceL1Mem = (cus.map(_.io.l1Mem).reduce(_ + _))(31, 0)

  val running = RegInit(false.B)
  val doneReg = RegInit(false.B)
  val faultReg = RegInit(false.B)
  val faultCode = RegInit(0.U(8.W))
  val irqEnable = RegInit(false.B)
  val nextWg = RegInit(0.U(32.W))
  val doneCnt = RegInit(0.U(32.W))
  val cuBusy = RegInit(VecInit(Seq.fill(c.numCU)(false.B)))

  val launchCode = RegInit(0.U(32.W))
  val launchConst = RegInit(0.U(32.W))
  val launchGrid = RegInit(0.U(32.W))
  val launchBlock = RegInit(32.U(32.W))
  val launchEntry = RegInit(0.U(32.W))

  // Host register read mux.
  io.host.rdata := MuxLookup(io.host.addr, 0.U(32.W))(
    Seq(
      HostRegs.MAGIC.U(16.W) -> HostRegs.MAGIC_VALUE.U(32.W),
      HostRegs.VERSION.U(16.W) -> HostRegs.VERSION_VALUE.U(32.W),
      HostRegs.STATUS.U(16.W) -> Cat(0.U(29.W), faultReg, doneReg, running),
      HostRegs.CODE_ADDR.U(16.W) -> codeAddr,
      HostRegs.CONST_ADDR.U(16.W) -> constAddr,
      HostRegs.GRID.U(16.W) -> gridReg,
      HostRegs.BLOCK.U(16.W) -> blockReg,
      HostRegs.ENTRY.U(16.W) -> entryReg,
      HostRegs.FENCE_SEQ.U(16.W) -> fenceSeq,
      HostRegs.FENCE_ACK.U(16.W) -> fenceAck,
      HostRegs.IRQ_STATUS.U(16.W) -> Cat(0.U(30.W), faultReg, doneReg),
      HostRegs.FB_BASE.U(16.W) -> fbBase,
      HostRegs.FB_WIDTH.U(16.W) -> fbWidth,
      HostRegs.FB_HEIGHT.U(16.W) -> fbHeight,
      HostRegs.RASTER_VBASE.U(16.W) -> rVBase,
      HostRegs.RASTER_TRIS.U(16.W) -> rTris,
      HostRegs.RASTER_FBASE.U(16.W) -> rFBase,
      HostRegs.RASTER_COUNTADDR.U(16.W) -> rCountAddr,
      HostRegs.RASTER_WIDTH.U(16.W) -> rWidth,
      HostRegs.RASTER_HEIGHT.U(16.W) -> rHeight,
      HostRegs.RASTER_STATUS.U(16.W) -> Cat(0.U(29.W), rasterFault =/= 0.U, rasterDone, raster.io.busy),
      HostRegs.RASTER_COUNT.U(16.W) -> raster.io.fragCount,
      HostRegs.RASTER_DBG0.U(16.W) -> Cat(0.U(10.W), raster.io.dbgPending, raster.io.dbgState, 0.U(1.W)),
      HostRegs.RASTER_DBG1.U(16.W) -> Cat(raster.io.dbgCurY, raster.io.dbgCurX),
      HostRegs.RASTER_DBG2.U(16.W) -> Cat(raster.io.dbgMaxY, raster.io.dbgMaxX),
      HostRegs.RASTER_DBG3.U(16.W) -> raster.io.fragCount,
      HostRegs.ARB_DBG.U(16.W) ->
        Cat(0.U(8.W), arb.io.dbgRespValid, arb.io.dbgOwner, arb.io.dbgBusy).pad(32),
      HostRegs.ROP_STATUS.U(16.W) -> Cat(0.U(29.W), ropFault =/= 0.U, ropDone, rop.io.busy),
      HostRegs.ROP_PASSED.U(16.W) -> ropPassed,
      HostRegs.ROP_FAULT.U(16.W) -> Cat(0.U(24.W), ropFault),
      HostRegs.CP_ENABLE.U(16.W) -> Cat(0.U(31.W), cpEnable),
      HostRegs.CP_RING_BASE.U(16.W) -> cpRingBase(31, 0),
      HostRegs.CP_RING_SIZE.U(16.W) -> cpRingSize,
      HostRegs.CP_RING_TAIL.U(16.W) -> cpRingTail,
      HostRegs.CP_RING_HEAD.U(16.W) -> cp.io.ringHead,
      HostRegs.CP_FENCE_SEQ_LO.U(16.W) -> cpFenceSeq(31, 0),
      HostRegs.CP_FENCE_SEQ_HI.U(16.W) -> cpFenceSeq(63, 32),
      HostRegs.CP_FENCE_ACK_LO.U(16.W) -> cp.io.fenceAck(31, 0),
      HostRegs.CP_FENCE_ACK_HI.U(16.W) -> cp.io.fenceAck(63, 32),
      HostRegs.CP_IRQ_STATUS.U(16.W) -> Cat(0.U(28.W), cp.io.irqStatus),
      HostRegs.CP_IRQ_MASK.U(16.W) -> Cat(0.U(28.W), cpIrqMask),
      HostRegs.CP_STATUS.U(16.W) -> Cat(0.U(29.W), cpEnable, cp.io.fault, cp.io.busy),
      HostRegs.CP_FAULT.U(16.W) -> Cat(0.U(24.W), cp.io.faultCode),
      HostRegs.CP_ROP_PASSED.U(16.W) -> cp.io.ropPassed,
      HostRegs.MMU_ENABLE.U(16.W) -> Cat(0.U(31.W), mmuEnable),
      HostRegs.MMU_SATP_LO.U(16.W) -> mmuSatpLo,
      HostRegs.MMU_SATP_HI.U(16.W) -> mmuSatpHi,
      HostRegs.MMU_FLUSH.U(16.W) -> 0.U(32.W),
      HostRegs.MMU_FAULT.U(16.W) ->
        Cat(faultCode, 0.U(7.W), mmuFaultWrite, mmuFaultCode, 0.U(7.W), mmuFaultValid),
      HostRegs.MMU_FAULT_ADDR_LO.U(16.W) -> mmuFaultAddr(31, 0),
      HostRegs.MMU_FAULT_ADDR_HI.U(16.W) -> mmuFaultAddr(63, 32),
      HostRegs.SCRATCH0.U(16.W) -> scratch(0),
      (HostRegs.SCRATCH0 + 4).U(16.W) -> scratch(1),
      (HostRegs.SCRATCH0 + 8).U(16.W) -> scratch(2),
      (HostRegs.SCRATCH0 + 12).U(16.W) -> scratch(3),
      (HostRegs.SCRATCH0 + 16).U(16.W) -> scratch(4),
      (HostRegs.SCRATCH0 + 20).U(16.W) -> scratch(5),
      (HostRegs.SCRATCH0 + 24).U(16.W) -> scratch(6),
      (HostRegs.SCRATCH0 + 28).U(16.W) -> scratch(7),
      HostRegs.DBG_PC.U(16.W) -> cus(0).io.dbg.pc,
      HostRegs.DBG_STATE.U(16.W) -> cus(0).io.dbg.state,
      HostRegs.DBG_INST_LO.U(16.W) -> cus(0).io.dbg.inst(31, 0),
      HostRegs.DBG_INST_HI.U(16.W) -> cus(0).io.dbg.inst(63, 32),
      HostRegs.DBG_ACTIVE.U(16.W) -> cus(0).io.dbg.active,
      HostRegs.DBG_FLAGS.U(16.W) -> cus(0).io.dbg.flags,
      HostRegs.DBG_SCHED0.U(16.W) -> Cat(nextWg(15, 0), doneCnt(15, 0)),
      HostRegs.DBG_SCHED1.U(16.W) -> Cat(launchGrid(15, 0), cuBusy(0), cus(0).io.done.valid, cus(0).io.done.fire, running, doneReg, faultReg, 0.U(1.W)),
      HostRegs.DBG_GPR1.U(16.W) -> cus(0).io.dbg.gpr1,
      HostRegs.DBG_GPR2.U(16.W) -> cus(0).io.dbg.gpr2,
      HostRegs.DBG_RETIRED.U(16.W) -> cus(0).io.dbg.retired,
      HostRegs.DBG_GPR8.U(16.W) -> cus(0).io.dbg.gpr8,
      HostRegs.DBG_GPR10.U(16.W) -> cus(0).io.dbg.gpr10,
      HostRegs.DBG_STORE_ADDR.U(16.W) -> cus(0).io.dbg.storeAddr(31, 0),
      HostRegs.DBG_STORE_DATA.U(16.W) -> cus(0).io.dbg.storeData,
      HostRegs.DBG_STORE_INST_LO.U(16.W) -> cus(0).io.dbg.storeInst(31, 0),
      HostRegs.DBG_STORE_INST_HI.U(16.W) -> cus(0).io.dbg.storeInst(63, 32),
      HostRegs.COALESCE_CTL.U(16.W) -> Cat(0.U(31.W), coalesceEn),
      HostRegs.COALESCE_L1_REQ.U(16.W) -> coalesceL1Req,
      HostRegs.COALESCE_L1_LINE.U(16.W) -> coalesceL1Line,
      HostRegs.COALESCE_L1_MEM.U(16.W) -> coalesceL1Mem,
      (HostRegs.DBG_PC_HIST + 0).U(16.W) -> cus(0).io.dbg.pcHist(0),
      (HostRegs.DBG_PC_HIST + 4).U(16.W) -> cus(0).io.dbg.pcHist(1),
      (HostRegs.DBG_PC_HIST + 8).U(16.W) -> cus(0).io.dbg.pcHist(2),
      (HostRegs.DBG_PC_HIST + 12).U(16.W) -> cus(0).io.dbg.pcHist(3),
      (HostRegs.DBG_PC_HIST + 16).U(16.W) -> cus(0).io.dbg.pcHist(4),
      (HostRegs.DBG_PC_HIST + 20).U(16.W) -> cus(0).io.dbg.pcHist(5),
      (HostRegs.DBG_PC_HIST + 24).U(16.W) -> cus(0).io.dbg.pcHist(6),
      (HostRegs.DBG_PC_HIST + 28).U(16.W) -> cus(0).io.dbg.pcHist(7),
      (HostRegs.DBG_INST_HIST + 0).U(16.W) -> cus(0).io.dbg.instHist(0)(31, 0),
      (HostRegs.DBG_INST_HIST + 4).U(16.W) -> cus(0).io.dbg.instHist(0)(63, 32),
      (HostRegs.DBG_INST_HIST + 8).U(16.W) -> cus(0).io.dbg.instHist(1)(31, 0),
      (HostRegs.DBG_INST_HIST + 12).U(16.W) -> cus(0).io.dbg.instHist(1)(63, 32),
      (HostRegs.DBG_INST_HIST + 16).U(16.W) -> cus(0).io.dbg.instHist(2)(31, 0),
      (HostRegs.DBG_INST_HIST + 20).U(16.W) -> cus(0).io.dbg.instHist(2)(63, 32),
      (HostRegs.DBG_INST_HIST + 24).U(16.W) -> cus(0).io.dbg.instHist(3)(31, 0),
      (HostRegs.DBG_INST_HIST + 28).U(16.W) -> cus(0).io.dbg.instHist(3)(63, 32),
      (HostRegs.DBG_INST_HIST + 32).U(16.W) -> cus(0).io.dbg.instHist(4)(31, 0),
      (HostRegs.DBG_INST_HIST + 36).U(16.W) -> cus(0).io.dbg.instHist(4)(63, 32),
      (HostRegs.DBG_INST_HIST + 40).U(16.W) -> cus(0).io.dbg.instHist(5)(31, 0),
      (HostRegs.DBG_INST_HIST + 44).U(16.W) -> cus(0).io.dbg.instHist(5)(63, 32),
      (HostRegs.DBG_INST_HIST + 48).U(16.W) -> cus(0).io.dbg.instHist(6)(31, 0),
      (HostRegs.DBG_INST_HIST + 52).U(16.W) -> cus(0).io.dbg.instHist(6)(63, 32),
      (HostRegs.DBG_INST_HIST + 56).U(16.W) -> cus(0).io.dbg.instHist(7)(31, 0),
      (HostRegs.DBG_INST_HIST + 60).U(16.W) -> cus(0).io.dbg.instHist(7)(63, 32)
    )
  )
  io.host.ready := true.B

  when(io.host.valid && io.host.write) {
    switch(io.host.addr) {
      is(HostRegs.CONTROL.U(16.W)) {
        when(io.host.wdata(0)) {
          running := true.B
          doneReg := false.B
          faultReg := false.B
          faultCode := 0.U
          nextWg := 0.U
          doneCnt := 0.U
          for (i <- 0 until c.numCU) { cuBusy(i) := false.B }
          launchCode := codeAddr
          launchConst := constAddr
          launchGrid := gridReg
          launchBlock := blockReg
          launchEntry := entryReg
        }
        irqEnable := io.host.wdata(1)
        when(io.host.wdata(2)) {
          doneReg := false.B
          faultReg := false.B
        }
      }
      is(HostRegs.CODE_ADDR.U(16.W)) { codeAddr := io.host.wdata }
      is(HostRegs.CONST_ADDR.U(16.W)) { constAddr := io.host.wdata }
      is(HostRegs.GRID.U(16.W)) { gridReg := io.host.wdata }
      is(HostRegs.BLOCK.U(16.W)) { blockReg := io.host.wdata }
      is(HostRegs.ENTRY.U(16.W)) { entryReg := io.host.wdata }
      is(HostRegs.FENCE_SEQ.U(16.W)) { fenceSeq := io.host.wdata }
      is(HostRegs.COALESCE_CTL.U(16.W)) { coalesceEn := io.host.wdata(0) }
      is(HostRegs.FB_BASE.U(16.W)) { fbBase := io.host.wdata }
      is(HostRegs.FB_WIDTH.U(16.W)) { fbWidth := io.host.wdata }
      is(HostRegs.FB_HEIGHT.U(16.W)) { fbHeight := io.host.wdata }
      is(HostRegs.RASTER_VBASE.U(16.W)) { rVBase := io.host.wdata }
      is(HostRegs.RASTER_TRIS.U(16.W)) { rTris := io.host.wdata }
      is(HostRegs.RASTER_FBASE.U(16.W)) { rFBase := io.host.wdata }
      is(HostRegs.RASTER_COUNTADDR.U(16.W)) { rCountAddr := io.host.wdata }
      is(HostRegs.RASTER_WIDTH.U(16.W)) { rWidth := io.host.wdata }
      is(HostRegs.RASTER_HEIGHT.U(16.W)) { rHeight := io.host.wdata }
      is(HostRegs.RASTER_START.U(16.W)) {
        when(io.host.wdata(0)) {
          rasterStart := true.B
          rasterDone := false.B
          rasterFault := 0.U
        }
      }
      is(HostRegs.ROP_FRAG_BASE.U(16.W)) { ropFragBase := io.host.wdata }
      is(HostRegs.ROP_COLOR_BASE.U(16.W)) { ropColorBase := io.host.wdata }
      is(HostRegs.ROP_DEPTH_BASE.U(16.W)) { ropDepthBase := io.host.wdata }
      is(HostRegs.ROP_FRAG_COUNT.U(16.W)) { ropFragCount := io.host.wdata }
      is(HostRegs.ROP_WIDTH.U(16.W)) { ropWidth := io.host.wdata }
      is(HostRegs.ROP_HEIGHT.U(16.W)) { ropHeight := io.host.wdata }
      is(HostRegs.ROP_DEPTH_ENABLE.U(16.W)) { ropDepthEnable := io.host.wdata(0) }
      is(HostRegs.ROP_DEPTH_WRITE.U(16.W)) { ropDepthWrite := io.host.wdata(0) }
      is(HostRegs.ROP_DEPTH_FUNC.U(16.W)) { ropDepthFunc := io.host.wdata(1, 0) }
      is(HostRegs.ROP_BLEND_MODE.U(16.W)) { ropBlendMode := io.host.wdata(1, 0) }
      is(HostRegs.ROP_WRITE_MASK.U(16.W)) { ropWriteMask := io.host.wdata(3, 0) }
      is(HostRegs.ROP_START.U(16.W)) {
        when(io.host.wdata(0)) {
          ropStart := true.B
          ropDone := false.B
          ropFault := 0.U
        }
      }
      is(HostRegs.CP_ENABLE.U(16.W)) { cpEnable := io.host.wdata(0) }
      is(HostRegs.CP_RING_BASE.U(16.W)) {
        cpRingBase := Cat(0.U((c.addrBits - 32).W), io.host.wdata)
      }
      is(HostRegs.CP_RING_SIZE.U(16.W)) { cpRingSize := io.host.wdata }
      is(HostRegs.CP_RING_TAIL.U(16.W)) { cpRingTail := io.host.wdata }
      is(HostRegs.CP_FENCE_SEQ_LO.U(16.W)) {
        cpFenceSeq := Cat(cpFenceSeq(63, 32), io.host.wdata)
      }
      is(HostRegs.CP_FENCE_SEQ_HI.U(16.W)) {
        cpFenceSeq := Cat(io.host.wdata, cpFenceSeq(31, 0))
      }
      is(HostRegs.CP_IRQ_MASK.U(16.W)) { cpIrqMask := io.host.wdata(3, 0) }
      is(HostRegs.CP_IRQ_CLEAR.U(16.W)) {
        when(io.host.wdata(0)) { cpIrqClear := true.B }
      }
      is(HostRegs.CP_CLEAR_FAULT.U(16.W)) {
        when(io.host.wdata(0)) { cpClearFault := true.B }
      }
      is(HostRegs.MMU_ENABLE.U(16.W)) { mmuEnable := io.host.wdata(0) }
      is(HostRegs.MMU_SATP_LO.U(16.W)) { mmuSatpLo := io.host.wdata }
      is(HostRegs.MMU_SATP_HI.U(16.W)) { mmuSatpHi := io.host.wdata }
      is(HostRegs.MMU_FLUSH.U(16.W)) {
        // One-cycle flush pulse, delivered to every CU's TLB/page-walk cache.
        when(io.host.wdata(0)) { mmuFlush := true.B }
      }
      is(HostRegs.SCRATCH0.U(16.W)) { scratch(0) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 4).U(16.W)) { scratch(1) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 8).U(16.W)) { scratch(2) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 12).U(16.W)) { scratch(3) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 16).U(16.W)) { scratch(4) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 20).U(16.W)) { scratch(5) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 24).U(16.W)) { scratch(6) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 28).U(16.W)) { scratch(7) := io.host.wdata }
    }
  }

  // ---------------------------------------------------------- launch source
  // Exactly one source feeds the scheduler. With CP_ENABLE clear the legacy
  // host path generates `launchGrid` workgroups from the launch registers.
  val hostLaunch = Wire(Decoupled(new KernelLaunch(c)))
  hostLaunch.valid := !cpEnable && running && (nextWg < launchGrid)
  hostLaunch.bits.codeAddr := launchCode
  hostLaunch.bits.constAddr := launchConst
  hostLaunch.bits.wgId := nextWg
  hostLaunch.bits.gridDim := launchGrid(15, 0)
  hostLaunch.bits.blockDim := launchBlock(9, 0)
  hostLaunch.bits.entryPc := launchEntry

  val launchSrc = Wire(Decoupled(new KernelLaunch(c)))
  launchSrc.valid := Mux(cpEnable, cp.io.launch.valid, hostLaunch.valid)
  launchSrc.bits.codeAddr := Mux(cpEnable, cp.io.launch.bits.codeAddr, hostLaunch.bits.codeAddr)
  launchSrc.bits.constAddr := Mux(cpEnable, cp.io.launch.bits.constAddr, hostLaunch.bits.constAddr)
  launchSrc.bits.wgId := Mux(cpEnable, cp.io.launch.bits.wgId, hostLaunch.bits.wgId)
  launchSrc.bits.gridDim := Mux(cpEnable, cp.io.launch.bits.gridDim, hostLaunch.bits.gridDim)
  launchSrc.bits.blockDim := Mux(cpEnable, cp.io.launch.bits.blockDim, hostLaunch.bits.blockDim)
  launchSrc.bits.entryPc := Mux(cpEnable, cp.io.launch.bits.entryPc, hostLaunch.bits.entryPc)

  // Workgroup dispatch: at most one new workgroup per cycle, lowest idle CU.
  val idle = VecInit((0 until c.numCU).map(i => !cuBusy(i)))
  val sel = PriorityEncoder(idle)
  val canLaunch = launchSrc.valid && idle.asUInt.orR
  for (i <- 0 until c.numCU) {
    cus(i).io.launch.valid := canLaunch && (sel === i.U)
    cus(i).io.launch.bits := launchSrc.bits
  }
  val launchReady = VecInit((0 until c.numCU).map(i => cus(i).io.launch.ready))(sel)
  val launchFire = canLaunch && launchReady
  launchSrc.ready := launchFire
  cp.io.launch.ready := cpEnable && launchFire
  hostLaunch.ready := !cpEnable && launchFire
  when(launchFire) {
    cuBusy(sel) := true.B
    when(!cpEnable) { nextWg := nextWg + 1.U }
  }

  // ------------------------------------------------------------ completions
  // Every WgDone feeds the completion counter. When the ring is enabled it is
  // also handed to the CP (which is single-outstanding, so at most one CU can
  // complete per CP launch); when the ring is disabled the counter alone
  // drives the host STATUS register. No event is counted twice and the host
  // completion path is gated off in CP mode.
  // Select on `valid`, not `fire`: `fire` depends on `ready`, which in CP mode
  // depends on the selected completion, so deriving the select from `fire`
  // would close a combinational loop.
  val doneValids = VecInit((0 until c.numCU).map(i => cus(i).io.done.valid))
  val doneSel = PriorityEncoder(doneValids)
  val doneAny = doneValids.asUInt.orR
  val doneFires = VecInit((0 until c.numCU).map(i => cus(i).io.done.fire))
  for (i <- 0 until c.numCU) {
    cus(i).io.done.ready := Mux(cpEnable,
      cp.io.wgDone.ready && (doneSel === i.U),
      true.B)
    when(cus(i).io.done.fire) {
      cuBusy(i) := false.B
      when(cus(i).io.done.bits.fault) {
        faultReg := true.B
        faultCode := cus(i).io.done.bits.faultCode
      }
    }
  }
  cp.io.wgDone.valid := cpEnable && doneAny
  val doneBits = VecInit((0 until c.numCU).map(i => cus(i).io.done.bits))
  cp.io.wgDone.bits := doneBits(doneSel)

  val doneNow = PopCount(doneFires)
  when(doneNow =/= 0.U) { doneCnt := doneCnt + doneNow }

  when(!cpEnable && running && (nextWg >= launchGrid) &&
       (doneCnt + doneNow === launchGrid)) {
    running := false.B
    doneReg := true.B
    fenceAck := fenceSeq
  }

  // ------------------------------------------------------ graphics control
  // The CP drives the rasterizer and ROP while the ring is enabled; the host
  // MMIO path is unchanged otherwise.
  raster.io.start := Mux(cpEnable, cp.io.raster.start, rasterStart)
  raster.io.vertexBase :=
    Mux(cpEnable, cp.io.raster.vertexBase, Cat(0.U((c.addrBits - 32).W), rVBase))
  raster.io.triCount := Mux(cpEnable, cp.io.raster.triCount, rTris)
  raster.io.fragBase :=
    Mux(cpEnable, cp.io.raster.fragBase, Cat(0.U((c.addrBits - 32).W), rFBase))
  raster.io.countAddr :=
    Mux(cpEnable, cp.io.raster.countAddr, Cat(0.U((c.addrBits - 32).W), rCountAddr))
  raster.io.widthIn := Mux(cpEnable, cp.io.raster.widthIn, rWidth(15, 0))
  raster.io.heightIn := Mux(cpEnable, cp.io.raster.heightIn, rHeight(15, 0))
  cp.io.raster.busy := raster.io.busy
  cp.io.raster.done := raster.io.done
  cp.io.raster.fragCount := raster.io.fragCount
  cp.io.raster.fault := raster.io.fault
  when(raster.io.done) {
    rasterDone := true.B
    when(raster.io.fault =/= 0.U) { rasterFault := raster.io.fault }
  }

  rop.io.start := Mux(cpEnable, cp.io.rop.start, ropStart)
  rop.io.cfg.fragBase :=
    Mux(cpEnable, cp.io.rop.fragBase, Cat(0.U((c.addrBits - 32).W), ropFragBase))
  rop.io.cfg.colorBase :=
    Mux(cpEnable, cp.io.rop.colorBase, Cat(0.U((c.addrBits - 32).W), ropColorBase))
  rop.io.cfg.depthBase :=
    Mux(cpEnable, cp.io.rop.depthBase, Cat(0.U((c.addrBits - 32).W), ropDepthBase))
  rop.io.cfg.fragCount := Mux(cpEnable, cp.io.rop.fragCount, ropFragCount)
  rop.io.cfg.widthIn := Mux(cpEnable, cp.io.rop.widthIn, ropWidth(15, 0))
  rop.io.cfg.heightIn := Mux(cpEnable, cp.io.rop.heightIn, ropHeight(15, 0))
  rop.io.cfg.depthEnable := Mux(cpEnable, cp.io.rop.depthEnable, ropDepthEnable)
  rop.io.cfg.depthWrite := Mux(cpEnable, cp.io.rop.depthWrite, ropDepthWrite)
  rop.io.cfg.depthFunc := Mux(cpEnable, cp.io.rop.depthFunc, ropDepthFunc)
  rop.io.cfg.blendMode := Mux(cpEnable, cp.io.rop.blendMode, ropBlendMode)
  rop.io.cfg.writeMask := Mux(cpEnable, cp.io.rop.writeMask, ropWriteMask)
  cp.io.rop.busy := rop.io.busy
  cp.io.rop.done := rop.io.done
  cp.io.rop.fault := rop.io.fault
  cp.io.rop.passed := rop.io.passed
  when(rop.io.done) {
    ropDone := true.B
    ropFault := rop.io.fault
    ropPassed := rop.io.passed
  }

  io.irq := (irqEnable && (doneReg || faultReg || rasterDone || ropDone)) ||
            (cpEnable && cp.io.irq)
}
