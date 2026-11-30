package aurora

import chisel3._
import chisel3.util._

/** Aurora GPU top level: host register file, workgroup scheduler, CUs and L2. */
class AuroraTop(c: AuroraConfig = AuroraConfig.default) extends Module {
  val io = IO(new Bundle {
    val host = Flipped(new HostBus)
    val mem = new AuroraMemPort(c)
    val irq = Output(Bool())
  })

  val cus = Seq.fill(c.numCU)(Module(new ComputeUnit(c)))
  val arb = Module(new MemArbiter(c, c.numCU))
  for (i <- 0 until c.numCU) {
    arb.io.in(i) <> cus(i).io.mem
    cus(i).io.done.ready := true.B
  }
  io.mem <> arb.io.out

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
      HostRegs.DBG_SCHED1.U(16.W) -> Cat(launchGrid(15, 0), cuBusy(0), cus(0).io.done.valid, cus(0).io.done.fire, running, doneReg, faultReg, 0.U(1.W))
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
      is(HostRegs.FB_BASE.U(16.W)) { fbBase := io.host.wdata }
      is(HostRegs.FB_WIDTH.U(16.W)) { fbWidth := io.host.wdata }
      is(HostRegs.FB_HEIGHT.U(16.W)) { fbHeight := io.host.wdata }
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

  // Workgroup dispatch: at most one new workgroup per cycle, lowest idle CU.
  val idle = VecInit((0 until c.numCU).map(i => !cuBusy(i)))
  val sel = PriorityEncoder(idle)
  val canLaunch = running && (nextWg < launchGrid) && idle.asUInt.orR
  for (i <- 0 until c.numCU) {
    cus(i).io.launch.valid := canLaunch && (sel === i.U)
    cus(i).io.launch.bits.codeAddr := launchCode
    cus(i).io.launch.bits.constAddr := launchConst
    cus(i).io.launch.bits.wgId := nextWg
    cus(i).io.launch.bits.gridDim := launchGrid(15, 0)
    cus(i).io.launch.bits.blockDim := launchBlock(9, 0)
    cus(i).io.launch.bits.entryPc := launchEntry
  }
  val launchReady = VecInit((0 until c.numCU).map(i => cus(i).io.launch.ready))(sel)
  when(canLaunch && launchReady) {
    cuBusy(sel) := true.B
    nextWg := nextWg + 1.U
  }

  val doneFires = VecInit((0 until c.numCU).map(i => cus(i).io.done.fire))
  for (i <- 0 until c.numCU) {
    when(cus(i).io.done.fire) {
      cuBusy(i) := false.B
      when(cus(i).io.done.bits.fault) {
        faultReg := true.B
        faultCode := cus(i).io.done.bits.faultCode
      }
    }
  }
  val doneNow = PopCount(doneFires)
  when(doneNow =/= 0.U) { doneCnt := doneCnt + doneNow }

  when(running && (nextWg >= launchGrid) && (doneCnt + doneNow === launchGrid)) {
    running := false.B
    doneReg := true.B
    fenceAck := fenceSeq
  }

  io.irq := irqEnable && (doneReg || faultReg)
}
