package aurora

import chisel3._
import chisel3.util._

/** Graphics translation unit: the shared Sv39 [[MMU]] under its own block-flow
  * module name so `AuroraTop.sv` and `GpuMcu.sv` (which also emits `MMU`) do
  * not both define `module MMU`. */
class GfxVMU(c: AuroraConfig) extends MMU(c) {
  override def desiredName = "GfxVMU"
}

/** Sticky last graphics translation fault (host `GFX_VM_*` window). */
class GfxVmFaultRecord extends Bundle {
  val valid = Bool()
  /** Detailed walker code 0..8, or 9 for an unsupported graphics request
    * attribute (e.g. an atomic sideband on a graphics line port). */
  val code = UInt(8.W)
  val addr = UInt(64.W)
  val write = Bool()
  /** 0 = rasterizer, 1 = ROP, 2 = primitive assembler. */
  val engine = UInt(2.W)
  val context = UInt(8.W)
  val asid = UInt(MMU.ASID_BITS.W)
  val vmid = UInt(8.W)
}

/** Free-running graphics translation evidence. */
class GfxVmStats extends Bundle {
  val requests = UInt(32.W)
  val tlbHits = UInt(32.W)
  val tlbMisses = UInt(32.W)
  val walks = UInt(32.W)
  val walkLines = UInt(32.W)
  val faults = UInt(32.W)
  val flushAsid = UInt(32.W)
  val flushAll = UInt(32.W)
}

/** Graphics-memory Sv39 translator for the DrawEngine/ROP path.
  *
  * Three independent slave ports receive the 64-byte line requests of the
  * rasterizer (0), ROP (1) and primitive assembler (2). With `enable=0` each
  * port is a combinational pass-through to its physical master output, so the
  * legacy physical path adds no state or latency and remains bit-identical.
  * With `enable=1` the translator accepts one request at a time round-robin,
  * translates the logical address through the active context's Sv39 page
  * table (or the top-level shared GPU TLB/PWC service when `sharedMmu=true`),
  * then issues the translated physical line request on that port's master
  * output. A translation fault pulses the owning block's `portFault` output
  * (code 4: graphics translation fault), suppresses the physical request,
  * latches precise VA/access/context/ASID/VMID/detailed-code evidence, and
  * returns the FSM to idle for clear/recovery.
  *
  * All graphics memory traffic on these three ports is covered uniformly:
  * rasterizer vertex fetch, fragment and count writes; ROP fragment/colour/
  * depth/stencil/resolve/clear/early-Z/query traffic; and primitive-assembler
  * index/vertex/triangle/transformed-vertex/count traffic. There is no
  * untranslated auxiliary graphics buffer outside this enforcement point.
  */
class GfxMemTranslator(c: AuroraConfig) extends Module {
  require(c.addrBits == MMU.PA_BITS,
    s"GfxMemTranslator requires addrBits=${MMU.PA_BITS} (got ${c.addrBits})")
  require(c.dataBits == 512,
    "GfxMemTranslator expects 64-byte memory lines (512-bit port)")

  val io = IO(new Bundle {
    /** Slave request ports from rasterizer, ROP and primitive assembler. */
    val in = Vec(3, Flipped(new AuroraMemPort(c)))
    /** Physical master ports to the top-level memory arbiter. */
    val out = Vec(3, new AuroraMemPort(c))
    /** Active context translation record. */
    val enable = Input(Bool())
    val satp = Input(UInt(64.W))
    val vmid = Input(UInt(8.W))
    val context = Input(UInt(8.W))
    val flush = Input(Bool())
    val flushAsid = Input(Bool())
    val flushAsidVal = Input(UInt(MMU.ASID_BITS.W))
    val faultClear = Input(Bool())
    /** One-cycle nonzero fault code (4) to the owning graphics block. */
    val portFault = Output(Vec(3, UInt(8.W)))
    val stats = Output(new GfxVmStats)
    val fault = Output(new GfxVmFaultRecord)
    /** Internal walker master (tied off in a sharedMmu build). */
    val mmuMem = new AuroraMemPort(c)
    /** Shared-hierarchy client ports (only with c.sharedMmu). */
    val sharedMmuReq = if (c.sharedMmu) Some(Decoupled(new SharedMmuReq)) else None
    val sharedMmuResp =
      if (c.sharedMmu) Some(Flipped(Decoupled(new SharedMmuResp))) else None
    val sharedMmuStats =
      if (c.sharedMmu) Some(Input(new SharedMmuPortStats)) else None
  })

  val sIdle :: sXlateReq :: sXlateWait :: sMemReq :: sMemWait :: sResp :: Nil =
    Enum(6)
  val state = RegInit(sIdle)
  val portReg = RegInit(0.U(2.W))
  val rr = RegInit(0.U(2.W))
  val reqReg = RegInit(0.U.asTypeOf(new AuroraMemReq(c)))
  val satpReg = RegInit(0.U(64.W))
  val vmidReg = RegInit(0.U(8.W))
  val ctxReg = RegInit(0.U(8.W))
  val paddrReg = RegInit(0.U(c.addrBits.W))
  val respDataReg = RegInit(0.U(c.dataBits.W))
  val respIdReg = RegInit(0.U(4.W))
  val portFaultReg = RegInit(VecInit(Seq.fill(3)(0.U(8.W))))

  val faultValidReg = RegInit(false.B)
  val faultCodeReg = RegInit(0.U(8.W))
  val faultAddrReg = RegInit(0.U(64.W))
  val faultWriteReg = RegInit(false.B)
  val faultEngineReg = RegInit(0.U(2.W))
  val faultContextReg = RegInit(0.U(8.W))
  val faultAsidReg = RegInit(0.U(MMU.ASID_BITS.W))
  val faultVmidReg = RegInit(0.U(8.W))

  val reqCnt = RegInit(0.U(32.W))
  val faultCnt = RegInit(0.U(32.W))
  val flushAsidCnt = RegInit(0.U(32.W))
  val flushAllCnt = RegInit(0.U(32.W))
  val walkLineCnt = RegInit(0.U(32.W))

  io.portFault := portFaultReg
  io.fault.valid := faultValidReg
  io.fault.code := faultCodeReg
  io.fault.addr := faultAddrReg
  io.fault.write := faultWriteReg
  io.fault.engine := faultEngineReg
  io.fault.context := faultContextReg
  io.fault.asid := faultAsidReg
  io.fault.vmid := faultVmidReg

  // -------------------------------------------------------- default wiring
  for (i <- 0 until 3) {
    io.out(i).req.valid := false.B
    io.out(i).req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
    io.in(i).req.ready := false.B
    io.in(i).resp.valid := false.B
    io.in(i).resp.bits := 0.U.asTypeOf(new AuroraMemResp(c))
    io.out(i).resp.ready := false.B
  }
  portFaultReg := VecInit(Seq.fill(3)(0.U(8.W)))

  // Physical pass-through: no state and no added latency when translation is
  // disabled, preserving the legacy rasterizer/ROP/assembler cycle contracts.
  val idleBypass = (state === sIdle) && !io.enable
  when(idleBypass) {
    for (i <- 0 until 3) {
      io.out(i).req.valid := io.in(i).req.valid
      io.out(i).req.bits := io.in(i).req.bits
      io.in(i).req.ready := io.out(i).req.ready
      io.in(i).resp.valid := io.out(i).resp.valid
      io.in(i).resp.bits := io.out(i).resp.bits
      io.out(i).resp.ready := io.in(i).resp.ready
    }
  }

  // Round-robin selection among the three slave ports while translating.
  val rrReqs = VecInit(Seq.tabulate(3) { i =>
    val idx = ((rr +& i.U) % 3.U)(1, 0)
    io.in(idx).req.valid
  })
  val selPort = WireDefault(0.U(2.W))
  val selValid = WireDefault(false.B)
  selPort := rr
  for (i <- 0 until 3) {
    val idx = ((rr +& i.U) % 3.U)(1, 0)
    val later = if (i == 2) false.B else rrReqs.asUInt(2, i + 1).orR
    when(rrReqs(i) && !later) {
      selPort := idx
      selValid := true.B
    }
  }
  when(state === sIdle && io.enable) {
    for (i <- 0 until 3) {
      io.in(i).req.ready := selValid && (selPort === i.U)
    }
  }

  // ------------------------------------------------------- translation core
  val vmVaddr = Cat(0.U((64 - c.addrBits).W), reqReg.addr)
  val reqUnsupported = reqReg.atomic
  val xReqValid = WireDefault(false.B)
  val xReqReady = WireDefault(false.B)
  val xRespValid = WireDefault(false.B)
  val xRespFault = WireDefault(false.B)
  val xRespCode = WireDefault(0.U(8.W))
  val xRespPaddr = WireDefault(0.U(MMU.PA_BITS.W))

  if (c.sharedMmu) {
    val sreq = io.sharedMmuReq.get
    val sresp = io.sharedMmuResp.get
    val st = io.sharedMmuStats.get
    sreq.valid := (state === sXlateReq) && !reqUnsupported
    sreq.bits.vaddr := vmVaddr
    sreq.bits.write := reqReg.write
    sreq.bits.exec := false.B
    sreq.bits.user := false.B
    sreq.bits.satp := satpReg
    sreq.bits.enable := true.B
    sreq.bits.sum := true.B
    sreq.bits.mxr := false.B
    sreq.bits.vmid := vmidReg
    sreq.bits.context := ctxReg
    sreq.bits.engine := SharedMmuEngine.Graphics.U(2.W)
    sresp.ready := state === sXlateWait
    xReqValid := sreq.valid
    xReqReady := sreq.ready
    xRespValid := sresp.valid
    xRespFault := sresp.bits.fault
    xRespCode := sresp.bits.faultCode
    xRespPaddr := sresp.bits.paddr(c.addrBits - 1, 0)
    io.mmuMem.req.valid := false.B
    io.mmuMem.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
    io.mmuMem.resp.ready := false.B
    io.stats.tlbHits := st.tlbHits
    io.stats.tlbMisses := st.tlbMisses
    io.stats.walks := st.walks
    io.stats.walkLines := st.walkLines
  } else {
    val mmu = Module(new GfxVMU(c))
    mmu.io.req.valid := (state === sXlateReq) && !reqUnsupported
    mmu.io.req.bits.vaddr := vmVaddr
    mmu.io.req.bits.write := reqReg.write
    mmu.io.req.bits.exec := false.B
    mmu.io.req.bits.user := false.B
    mmu.io.resp.ready := state === sXlateWait
    mmu.io.satp := satpReg
    mmu.io.enable := true.B
    mmu.io.flush := io.flush
    mmu.io.flushAsid := io.flushAsid
    mmu.io.flushAsidVal := io.flushAsidVal
    mmu.io.sum := true.B
    mmu.io.mxr := false.B
    io.mmuMem.req.valid := mmu.io.mem.req.valid
    io.mmuMem.req.bits := mmu.io.mem.req.bits
    mmu.io.mem.req.ready := io.mmuMem.req.ready
    mmu.io.mem.resp.valid := io.mmuMem.resp.valid
    mmu.io.mem.resp.bits := io.mmuMem.resp.bits
    io.mmuMem.resp.ready := mmu.io.mem.resp.ready
    xReqValid := mmu.io.req.valid
    xReqReady := mmu.io.req.ready
    xRespValid := mmu.io.resp.valid
    xRespFault := mmu.io.resp.bits.fault
    xRespCode := mmu.io.resp.bits.faultCode
    xRespPaddr := mmu.io.resp.bits.paddr(c.addrBits - 1, 0)
    io.stats.tlbHits := mmu.io.statTlbHits
    io.stats.tlbMisses := mmu.io.statTlbMisses
    io.stats.walks := mmu.io.statWalks
    io.stats.walkLines := walkLineCnt
    when(io.mmuMem.req.fire) { walkLineCnt := walkLineCnt + 1.U }
  }

  when(io.flush) { flushAllCnt := flushAllCnt + 1.U }
  when(io.flushAsid) { flushAsidCnt := flushAsidCnt + 1.U }

  io.stats.requests := reqCnt
  io.stats.faults := faultCnt
  io.stats.flushAsid := flushAsidCnt
  io.stats.flushAll := flushAllCnt

  val clearNow = io.faultClear || io.flush
  when(clearNow) { faultValidReg := false.B }

  def latchFault(code: UInt): Unit = {
    faultCnt := faultCnt + 1.U
    for (i <- 0 until 3) {
      when(portReg === i.U) { portFaultReg(i) := 4.U }
    }
    when(clearNow || !faultValidReg) {
      faultValidReg := true.B
      faultCodeReg := code
      faultAddrReg := Cat(0.U((64 - c.addrBits).W), reqReg.addr)
      faultWriteReg := reqReg.write
      faultEngineReg := portReg
      faultContextReg := ctxReg
      faultAsidReg := satpReg(59, 44)
      faultVmidReg := vmidReg
    }
  }

  // ------------------------------------------------------------------- FSM
  switch(state) {
    is(sIdle) {
      when(io.enable && selValid) {
        reqReg := io.in(selPort).req.bits
        satpReg := io.satp
        vmidReg := io.vmid
        ctxReg := io.context
        portReg := selPort
        rr := Mux(selPort === 2.U, 0.U, selPort + 1.U)
        reqCnt := reqCnt + 1.U
        state := sXlateReq
      }
    }
    is(sXlateReq) {
      when(reqUnsupported) {
        latchFault(9.U)
        state := sIdle
      }.elsewhen(xReqValid && xReqReady) {
        state := sXlateWait
      }
    }
    is(sXlateWait) {
      when(xRespValid) {
        when(xRespFault) {
          latchFault(xRespCode)
          state := sIdle
        }.otherwise {
          paddrReg := xRespPaddr
          state := sMemReq
        }
      }
    }
    is(sMemReq) {
      for (i <- 0 until 3) {
        when(portReg === i.U) {
          io.out(i).req.valid := true.B
          io.out(i).req.bits := reqReg
          io.out(i).req.bits.addr := paddrReg
        }
      }
      when(io.out(portReg).req.ready) { state := sMemWait }
    }
    is(sMemWait) {
      for (i <- 0 until 3) {
        when(portReg === i.U) {
          io.out(i).resp.ready := true.B
          when(io.out(i).resp.valid) {
            respDataReg := io.out(i).resp.bits.data
            respIdReg := io.out(i).resp.bits.id
            state := sResp
          }
        }
      }
    }
    is(sResp) {
      for (i <- 0 until 3) {
        when(portReg === i.U) {
          io.in(i).resp.valid := true.B
          io.in(i).resp.bits.data := respDataReg
          io.in(i).resp.bits.id := respIdReg
          when(io.in(i).resp.ready) { state := sIdle }
        }
      }
    }
  }
}
