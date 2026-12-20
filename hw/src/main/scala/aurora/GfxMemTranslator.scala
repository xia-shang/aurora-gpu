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
  /** 0 = graphics-request rejection, 1 = stage-1 fault, 2 = stage-2 fault. */
  val stage = UInt(2.W)
  /** Stage-1 translated GPA for a two-stage translation fault (0 otherwise). */
  val gpa = UInt(MMU.PA_BITS.W)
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
    /** Bounded two-stage translation configuration (G4.4 slice). With
      * `s2Enable=0` (reset) the translator is the single-stage Sv39 unit. */
    val s2Enable = Input(Bool())
    val s2Satp = Input(UInt(64.W))
    /** Opt-in nested stage-1 PTE GPA->HPA walk (G4.4.3). */
    val nestedEnable = Input(Bool())
    val tsFlush = Input(Bool())
    val tsFlushAsid = Input(Bool())
    val tsFlushAsidVal = Input(UInt(MMU.ASID_BITS.W))
    val faultClear = Input(Bool())
    /** One-cycle nonzero fault code (4) to the owning graphics block. */
    val portFault = Output(Vec(3, UInt(8.W)))
    val stats = Output(new GfxVmStats)
    val fault = Output(new GfxVmFaultRecord)
    /** Internal walker master (tied off in a sharedMmu build). */
    val mmuMem = new AuroraMemPort(c)
    /** Stage-2 walker master for the bounded two-stage path (tied off in a
      * sharedMmu build, where two-stage translation is rejected loudly). */
    val mmuMemS2 = new AuroraMemPort(c)
    /** Two-stage evidence (all zeros when stage 2 is disabled/unsupported). */
    val tsStats = Output(new TwoStageMmuStats)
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
  val s2EnableReg = RegInit(false.B)
  val s2SatpReg = RegInit(0.U(64.W))
  val nestedEnableReg = RegInit(false.B)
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
  val faultStageReg = RegInit(0.U(2.W))
  val faultGpaReg = RegInit(0.U(MMU.PA_BITS.W))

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
  io.fault.stage := faultStageReg
  io.fault.gpa := faultGpaReg

  // -------------------------------------------------------- default wiring
  for (i <- 0 until 3) {
    io.out(i).req.valid := false.B
    io.out(i).req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
    io.in(i).req.ready := false.B
    io.in(i).resp.valid := false.B
    io.in(i).resp.bits := 0.U.asTypeOf(new AuroraMemResp(c))
    io.out(i).resp.ready := false.B
  }
  io.mmuMemS2.req.valid := false.B
  io.mmuMemS2.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
  io.mmuMemS2.resp.ready := false.B
  io.tsStats := 0.U.asTypeOf(new TwoStageMmuStats)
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
  val reqAtomic = reqReg.atomic
  val sharedS2Reject =
    if (c.sharedMmu) (s2EnableReg || nestedEnableReg) else false.B
  val reqUnsupported = reqAtomic || sharedS2Reject
  val xReqValid = WireDefault(false.B)
  val xReqReady = WireDefault(false.B)
  val xRespValid = WireDefault(false.B)
  val xRespFault = WireDefault(false.B)
  val xRespCode = WireDefault(0.U(8.W))
  val xRespPaddr = WireDefault(0.U(MMU.PA_BITS.W))
  val xRespStage = WireDefault(0.U(2.W))
  val xRespGpa = WireDefault(0.U(MMU.PA_BITS.W))
  val clearNow = io.faultClear || io.flush || io.tsFlush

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
    xRespStage := Mux(sresp.bits.fault, TwoStageMmu.STAGE_1.U, 0.U)
    xRespGpa := 0.U
    io.mmuMem.req.valid := false.B
    io.mmuMem.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
    io.mmuMem.resp.ready := false.B
    io.stats.tlbHits := st.tlbHits
    io.stats.tlbMisses := st.tlbMisses
    io.stats.walks := st.walks
    io.stats.walkLines := st.walkLines
  } else {
    val tsm = Module(new TwoStageMmu(c))
    tsm.io.req.valid := (state === sXlateReq) && !reqUnsupported
    tsm.io.req.bits.vaddr := vmVaddr
    tsm.io.req.bits.write := reqReg.write
    tsm.io.req.bits.exec := false.B
    tsm.io.req.bits.user := false.B
    tsm.io.resp.ready := state === sXlateWait
    tsm.io.satp := satpReg
    tsm.io.enable := true.B
    tsm.io.s2Enable := s2EnableReg
    tsm.io.s2Satp := s2SatpReg
    tsm.io.nestedEnable := nestedEnableReg
    tsm.io.flush := io.flush || io.tsFlush
    tsm.io.flushAsid := io.flushAsid || io.tsFlushAsid
    tsm.io.flushAsidVal :=
      Mux(io.tsFlushAsid, io.tsFlushAsidVal, io.flushAsidVal)
    tsm.io.s2Flush := false.B
    tsm.io.sum := true.B
    tsm.io.mxr := false.B
    tsm.io.faultClear := clearNow
    io.mmuMem.req.valid := tsm.io.memS1.req.valid
    io.mmuMem.req.bits := tsm.io.memS1.req.bits
    tsm.io.memS1.req.ready := io.mmuMem.req.ready
    tsm.io.memS1.resp.valid := io.mmuMem.resp.valid
    tsm.io.memS1.resp.bits := io.mmuMem.resp.bits
    io.mmuMem.resp.ready := tsm.io.memS1.resp.ready
    io.mmuMemS2.req.valid := tsm.io.memS2.req.valid
    io.mmuMemS2.req.bits := tsm.io.memS2.req.bits
    tsm.io.memS2.req.ready := io.mmuMemS2.req.ready
    tsm.io.memS2.resp.valid := io.mmuMemS2.resp.valid
    tsm.io.memS2.resp.bits := io.mmuMemS2.resp.bits
    io.mmuMemS2.resp.ready := tsm.io.memS2.resp.ready
    xReqValid := tsm.io.req.valid
    xReqReady := tsm.io.req.ready
    xRespValid := tsm.io.resp.valid
    xRespFault := tsm.io.resp.bits.fault
    xRespCode := tsm.io.resp.bits.faultCode
    xRespPaddr := tsm.io.resp.bits.paddr(c.addrBits - 1, 0)
    xRespStage := tsm.io.resp.bits.stage
    xRespGpa := tsm.io.resp.bits.gpa
    val s1Hits = tsm.io.stats.stage1TlbHits
    val s1Miss = tsm.io.stats.stage1TlbMisses
    val s1Walk = tsm.io.stats.stage1Walks
    io.stats.tlbHits := s1Hits + tsm.io.stats.stage2TlbHits
    io.stats.tlbMisses := s1Miss + tsm.io.stats.stage2TlbMisses
    io.stats.walks := s1Walk + tsm.io.stats.stage2Walks
    io.stats.walkLines := walkLineCnt
    io.tsStats := tsm.io.stats
    when(io.mmuMem.req.fire) { walkLineCnt := walkLineCnt + 1.U }
    when(io.mmuMemS2.req.fire) { walkLineCnt := walkLineCnt + 1.U }
  }

  when(io.flush || io.tsFlush) { flushAllCnt := flushAllCnt + 1.U }
  when((io.flushAsid || io.tsFlushAsid) && !(io.flush || io.tsFlush)) {
    flushAsidCnt := flushAsidCnt + 1.U
  }

  io.stats.requests := reqCnt
  io.stats.faults := faultCnt
  io.stats.flushAsid := flushAsidCnt
  io.stats.flushAll := flushAllCnt

  when(clearNow) { faultValidReg := false.B }

  def latchFault(code: UInt, stage: UInt, gpa: UInt): Unit = {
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
      faultStageReg := stage
      faultGpaReg := gpa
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
        s2EnableReg := io.s2Enable
        s2SatpReg := io.s2Satp
        nestedEnableReg := io.nestedEnable
        portReg := selPort
        rr := Mux(selPort === 2.U, 0.U, selPort + 1.U)
        reqCnt := reqCnt + 1.U
        state := sXlateReq
      }
    }
    is(sXlateReq) {
      when(reqUnsupported) {
        val rejectCode =
          Mux(reqAtomic, 9.U,
            Mux(nestedEnableReg, TwoStageMmu.FAULT_NESTED_CONFIG.U,
              TwoStageMmu.FAULT_S2_CONFIG.U))
        val rejectStage =
          Mux(reqAtomic, 0.U, TwoStageMmu.STAGE_2.U)
        latchFault(rejectCode, rejectStage, 0.U)
        state := sIdle
      }.elsewhen(xReqValid && xReqReady) {
        state := sXlateWait
      }
    }
    is(sXlateWait) {
      when(xRespValid) {
        when(xRespFault) {
          latchFault(xRespCode, xRespStage, xRespGpa)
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
