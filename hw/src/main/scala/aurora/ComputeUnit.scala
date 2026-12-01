package aurora

import chisel3._
import chisel3.util._

/** One compute unit: SIMT core + private L1s + shared memory. */
class ComputeUnit(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val launch = Flipped(Decoupled(new KernelLaunch(c)))
    val done = Decoupled(new WgDone)
    val mem = new AuroraMemPort(c)
    val clockCount = Input(UInt(64.W))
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
