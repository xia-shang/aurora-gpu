package aurora

import chisel3._
import chisel3.util._

/** Bounded two-stage Sv39 translation unit (G4.4 two-stage slice).
  *
  * A request is translated by two independent Sv39 [[MMU]] instances:
  *
  *  - stage 1 translates the 64-bit virtual address through `satp` and yields
  *    a 40-bit guest physical address (GPA);
  *  - stage 2 translates that GPA (zero-extended into the Sv39 container)
  *    through `s2Satp` and yields the final 40-bit physical address (HPA).
  *
  * The stage-1 and stage-2 page tables are both physical-memory Sv39 tables.
  * Stage-1 page-table reads use `memS1`; stage-2 page-table reads use `memS2`.
  * Stage-1 PTE addresses are not themselves stage-2 translated and stage-2
  * permissions are not combined with stage-1 permissions beyond the checks
  * performed by each walker. That bounded contract is documented explicitly
  * in `docs/mmu-integration.md`.
  *
  * Disabled/default contract: when `s2Enable=0` (the reset default) requests
  * and responses pass combinationally through stage 1 only, with the exact
  * latency and fault behaviour of the existing single-stage [[MMU]]. Stage 2
  * never issues a memory request and all stage-2 counters stay zero.
  *
  * When `s2Enable=1` and `enable=1`, the stage-2 configuration must be Sv39
  * (`s2Satp.MODE=8`) with a root PPN inside the 40-bit physical space
  * (`s2Satp[43:28]==0`). Anything else is rejected loudly with
  * [[TwoStageMmu.FAULT_S2_CONFIG]] before any stage-1 or stage-2 walk, so an
  * unsupported two-stage configuration cannot alias or silently bypass.
  * A stage-1 leaf whose GPA has bit 39 set cannot be represented by the
  * bounded 39-bit stage-2 input and is rejected with
  * [[TwoStageMmu.FAULT_S2_RANGE]].
  *
  * Nested continuation (G4.4.3, `nestedEnable=1`): stage-1 page-table PTE
  * fetches are guest-physical addresses. Each stage-1 PTE line fetch is first
  * translated GPA->HPA through the same stage-2 Sv39 unit (reusing its TLB,
  * PWC, permission and epoch rules), then the line is read at the resulting
  * HPA on the stage-1 walker master. Stage-1 root/table pointers and leaf
  * outputs are therefore GPAs; stage-2 page tables remain physical. A nested
  * request requires stage 2 enabled (otherwise rejected with
  * [[TwoStageMmu.FAULT_NESTED_CONFIG]]), valid Sv39 stage-2 configuration
  * (code 10), and every stage-1 PTE fetch GPA inside the bounded 39-bit range
  * (code 11). Faults translating a stage-1 PTE fetch are attributed to stage 2
  * and report the faulting PTE GPA. Permissions are checked independently by
  * each walker; the stage-1 PTE read is a supervisor-mode read on stage 2.
  *
  * Fault attribution: `TwoStageResp.stage` is 0 on success, 1 for a stage-1
  * fault (including bad stage-1 satp/non-canonical VA), and 2 for a stage-2
  * fault or stage-2 configuration/range rejection. Fault codes 0..8 are the
  * existing Sv39 detailed codes; 10/11/12 are the explicit two-stage
  * configuration, GPA-range and nested-configuration rejections.
  */
object TwoStageMmu {
  /** Unsupported stage-2 configuration (MODE not Sv39 or root outside PA). */
  val FAULT_S2_CONFIG = 10
  /** Stage-1 GPA has bit 39 set (outside the bounded 39-bit stage-2 input). */
  val FAULT_S2_RANGE = 11
  /** Nested walk requested without an enabled stage 2 (unsupported config). */
  val FAULT_NESTED_CONFIG = 12

  val STAGE_NONE = 0
  val STAGE_1 = 1
  val STAGE_2 = 2

  val CAP_PRESENT = 0x001
  val CAP_SV39XSV39 = 0x002
  val CAP_GRAPHICS_PATH = 0x004
  val CAP_FAULT_STAGE = 0x008
  val CAP_HOST_FLUSH = 0x010
  val CAP_NESTED = 0x020
  val CAP_ASID_BITS = 9
  val CAP_VERSION = 1
  val CAP_MAX_S2_VA_BITS = 39

  /** Host capability word for `TS_MMU_CAP`. */
  val CAP_VALUE: BigInt =
    (CAP_PRESENT | CAP_SV39XSV39 | CAP_GRAPHICS_PATH | CAP_FAULT_STAGE |
      CAP_HOST_FLUSH | CAP_NESTED) |
      (CAP_ASID_BITS.toLong << 8) |
      (CAP_VERSION.toLong << 12) |
      (CAP_MAX_S2_VA_BITS.toLong << 16)
}

/** Stage-1 Sv39 unit under a distinct module name so a block-flow top and
  * the GpuMcu block do not both emit a module called `MMU`. */
class StageMmu(c: AuroraConfig) extends MMU(c) {
  override def desiredName = "StageMmu"
}

/** Nested-capable stage-1 Sv39 unit (G4.4.3): identical to [[StageMmu]] when
  * `io.nestedMode=0`; when set, PTE line fetches leave on `io.pteReq` as GPAs
  * and the translated line returns on `io.pteResp`. */
class NestedStageMmu(c: AuroraConfig) extends MMU(c, nestedCapable = true) {
  override def desiredName = "NestedStageMmu"
}

/** Response from the bounded two-stage translator. `gpa` is the stage-1
  * translated guest physical address (also valid on stage-2 faults). */
class TwoStageResp extends Bundle {
  val paddr = UInt(MMU.PA_BITS.W)
  val gpa = UInt(MMU.PA_BITS.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
  /** 0 = success, 1 = stage-1 fault, 2 = stage-2 fault/rejection. */
  val stage = UInt(2.W)
}

/** Sticky first two-stage fault record (valid until `faultClear` or
  * `flush`). Post-mortem fields are retained after `valid` clears. */
class TwoStageFault extends Bundle {
  val valid = Bool()
  val code = UInt(8.W)
  val stage = UInt(2.W)
  val addr = UInt(64.W)
  val gpa = UInt(MMU.PA_BITS.W)
  val write = Bool()
  val exec = Bool()
}

/** Free-running two-stage evidence (reset only by block reset). */
class TwoStageMmuStats extends Bundle {
  val busy = Bool()
  val requests = UInt(32.W)
  val stage1TlbHits = UInt(32.W)
  val stage1TlbMisses = UInt(32.W)
  val stage1Walks = UInt(32.W)
  val stage2TlbHits = UInt(32.W)
  val stage2TlbMisses = UInt(32.W)
  val stage2Walks = UInt(32.W)
  val walkLines = UInt(32.W)
  val translations = UInt(32.W)
  val stage1Faults = UInt(32.W)
  val stage2Faults = UInt(32.W)
  val rejects = UInt(32.W)
  val flushCount = UInt(32.W)
  val flushAsidCount = UInt(32.W)
  val lastFault = new TwoStageFault
}

class TwoStageMmu(c: AuroraConfig) extends Module {
  import TwoStageMmu._
  import MMU._

  require(c.addrBits == PA_BITS,
    s"TwoStageMmu requires addrBits=$PA_BITS (got ${c.addrBits})")
  require(c.dataBits == 512,
    "TwoStageMmu expects 64-byte memory lines (dataBits=512)")

  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new MmuReq))
    val resp = Decoupled(new TwoStageResp)
    val memS1 = new AuroraMemPort(c)
    val memS2 = new AuroraMemPort(c)
    val satp = Input(UInt(64.W))
    val enable = Input(Bool())
    val s2Enable = Input(Bool())
    val s2Satp = Input(UInt(64.W))
    /** Nested G4.4.3 stage-1 PTE GPA->HPA walk (requires s2Enable). */
    val nestedEnable = Input(Bool())
    val flush = Input(Bool())
    val flushAsid = Input(Bool())
    val flushAsidVal = Input(UInt(ASID_BITS.W))
    /** Flush stage 2 only (stage-1 entries survive). */
    val s2Flush = Input(Bool())
    val sum = Input(Bool())
    val mxr = Input(Bool())
    val faultClear = Input(Bool())
    val stats = Output(new TwoStageMmuStats)
  })

  // -------------------------------------------------------------- FSM state
  val sIdle :: sS1Wait :: sPteS2Issue :: sPteS2Wait :: sPteMemIssue :: sPteMemWait :: sS2Issue :: sS2Wait :: sResp :: Nil = Enum(9)
  val state = RegInit(sIdle)
  val reqReg = Reg(new MmuReq)
  val gpaReg = RegInit(0.U(PA_BITS.W))
  val respReg = RegInit(0.U.asTypeOf(new TwoStageResp))
  val reqNested = RegInit(false.B)
  val s2SatpReq = RegInit(0.U(64.W))
  val pteLineGpa = RegInit(0.U(PA_BITS.W))
  val pteAddrGpa = RegInit(0.U(PA_BITS.W))
  val pteHpaLine = RegInit(0.U(PA_BITS.W))
  val abortS1 = WireDefault(false.B)

  // ------------------------------------------------------ stage-1 and stage-2
  val s1 = Module(new NestedStageMmu(c))
  val s2 = Module(new StageMmu(c))

  s1.io.satp := io.satp
  s1.io.enable := io.enable
  s1.io.flush := io.flush
  s1.io.flushAsid := io.flushAsid
  s1.io.flushAsidVal := io.flushAsidVal
  s1.io.sum := io.sum
  s1.io.mxr := io.mxr
  s1.io.nestedMode.get := io.nestedEnable
  s1.io.pteResp.get.valid := false.B
  s1.io.pteResp.get.bits := 0.U.asTypeOf(new MmuPteResp)
  s1.io.abort.get := abortS1
  s1.io.pteReq.get.ready := false.B

  // Stage 2 is always enabled when invoked; unsupported configs are rejected
  // by the wrapper before a walk starts. It performs supervisor device data
  // accesses with SUM=1/MXR=0, matching the graphics/device translation path.
  // `s2SatpReq` is latched at top-level request acceptance so a multi-step
  // nested walk always uses one coherent stage-2 root.
  s2.io.satp := s2SatpReq
  s2.io.enable := true.B
  s2.io.flush := io.flush || io.s2Flush
  s2.io.flushAsid := io.flushAsid
  s2.io.flushAsidVal := io.flushAsidVal
  s2.io.sum := true.B
  s2.io.mxr := false.B

  // Stage-1 PTE memory master. Non-nested requests keep the direct
  // combinational hookup to `s1.io.mem`; nested PTE line fetches reuse the
  // same `memS1` master at the translated HPA.
  val pteMemReq = Wire(new AuroraMemReq(c))
  pteMemReq.write := false.B
  pteMemReq.addr := pteHpaLine
  pteMemReq.data := 0.U
  pteMemReq.strb := 0.U
  pteMemReq.id := 0.U
  pteMemReq.atomic := false.B
  pteMemReq.atomicOp := 0.U
  pteMemReq.atomicSize := 0.U
  pteMemReq.atomicData := 0.U
  pteMemReq.atomicCmp := 0.U
  pteMemReq.atomicSigned := false.B
  pteMemReq.sectorMask := MemSector.full(c)
  pteMemReq.cachePolicy := 0.U

  val pteMemActive = (state === sPteMemIssue) || (state === sPteMemWait)
  io.memS1.req.valid :=
    Mux(pteMemActive, state === sPteMemIssue, s1.io.mem.req.valid)
  io.memS1.req.bits := Mux(pteMemActive, pteMemReq, s1.io.mem.req.bits)
  s1.io.mem.req.ready := !pteMemActive && io.memS1.req.ready
  s1.io.mem.resp.valid := !pteMemActive && io.memS1.resp.valid
  s1.io.mem.resp.bits := io.memS1.resp.bits
  io.memS1.resp.ready :=
    Mux(pteMemActive, state === sPteMemWait, s1.io.mem.resp.ready)
  io.memS2 <> s2.io.mem

  // Stage-2 inputs. Stage-1 table pointers and leaves are guest-physical
  // 40-bit values; bit 39 is rejected loudly before translation and the lower
  // 39-bit value is sign-extended into the canonical Sv39 container (matching
  // an unsigned 39-bit VA in Sv39).
  def s2Vaddr(gpa: UInt): UInt =
    Cat(Fill(25, gpa(38)), gpa(38, 0))

  val s2Mode = io.s2Satp(63, 60)
  val s2ConfigOk = (s2Mode === 8.U) && !io.s2Satp(43, 28).orR
  val nestedWithoutS2 = io.enable && io.nestedEnable && !io.s2Enable
  val badS2Config = io.enable && io.s2Enable && !s2ConfigOk
  val precheckFail = nestedWithoutS2 || badS2Config
  val precheckCode =
    Mux(nestedWithoutS2, FAULT_NESTED_CONFIG.U, FAULT_S2_CONFIG.U)
  val directMode = (state === sIdle) &&
    (!io.enable || (!io.s2Enable && !io.nestedEnable))

  // --------------------------------------------------- stage-1 direct path
  // With stage 2 disabled (or translation bypassed) the wrapper is a purely
  // combinational pass-through for request, response and the stage-1 walker.
  s1.io.req.bits := io.req.bits
  s1.io.req.valid := io.req.valid && (state === sIdle) &&
    (!io.enable || !precheckFail)
  io.req.ready := Mux(state === sIdle,
    Mux(precheckFail, true.B, s1.io.req.ready), false.B)
  s1.io.resp.ready := Mux(directMode, io.resp.ready, state === sS1Wait)

  val directResp = WireDefault(0.U.asTypeOf(new TwoStageResp))
  directResp.paddr := s1.io.resp.bits.paddr
  directResp.gpa := s1.io.resp.bits.paddr
  directResp.fault := s1.io.resp.bits.fault
  directResp.faultCode := s1.io.resp.bits.faultCode
  directResp.stage := Mux(s1.io.resp.bits.fault, STAGE_1.U, STAGE_NONE.U)

  io.resp.valid := Mux(directMode, s1.io.resp.valid, state === sResp)
  io.resp.bits := Mux(directMode, directResp, respReg)

  // ------------------------------------------------------- stage-2 channel
  val pteS2Req = state === sPteS2Issue
  val dataS2Req = state === sS2Issue
  s2.io.req.valid := pteS2Req || dataS2Req
  s2.io.req.bits.vaddr :=
    Mux(pteS2Req, s2Vaddr(pteLineGpa), s2Vaddr(gpaReg))
  s2.io.req.bits.write := Mux(pteS2Req, false.B, reqReg.write)
  s2.io.req.bits.exec := Mux(pteS2Req, false.B, reqReg.exec)
  s2.io.req.bits.user := false.B
  s2.io.resp.ready := (state === sPteS2Wait) || (state === sS2Wait)

  // ------------------------------------------------------------- evidence
  val reqCnt = RegInit(0.U(32.W))
  val walkLinesCnt = RegInit(0.U(32.W))
  val translationsCnt = RegInit(0.U(32.W))
  val stage1FaultCnt = RegInit(0.U(32.W))
  val stage2FaultCnt = RegInit(0.U(32.W))
  val rejectCnt = RegInit(0.U(32.W))
  val flushCnt = RegInit(0.U(32.W))
  val flushAsidCnt = RegInit(0.U(32.W))

  when(io.memS1.req.fire) { walkLinesCnt := walkLinesCnt + 1.U }
  when(io.memS2.req.fire) { walkLinesCnt := walkLinesCnt + 1.U }
  when(io.flush) { flushCnt := flushCnt + 1.U }
  when(io.flushAsid && !io.flush) { flushAsidCnt := flushAsidCnt + 1.U }

  val faultValid = RegInit(false.B)
  val faultCode = RegInit(0.U(8.W))
  val faultStage = RegInit(0.U(2.W))
  val faultAddr = RegInit(0.U(64.W))
  val faultGpa = RegInit(0.U(PA_BITS.W))
  val faultWrite = RegInit(false.B)
  val faultExec = RegInit(false.B)

  val clearFault = io.faultClear || io.flush

  def latchFault(code: UInt, stage: UInt, va: UInt, gpa: UInt,
                 write: Bool, exec: Bool): Unit = {
    when(clearFault || !faultValid) {
      faultValid := true.B
      faultCode := code
      faultStage := stage
      faultAddr := va
      faultGpa := gpa
      faultWrite := write
      faultExec := exec
    }
  }

  when(clearFault) { faultValid := false.B }

  // Request acceptance and state transitions.
  when(state === sIdle && io.req.fire) {
    when(io.enable) { reqCnt := reqCnt + 1.U }
    reqReg := io.req.bits
    reqNested := io.nestedEnable
    s2SatpReq := io.s2Satp
    when(io.enable && (io.s2Enable || io.nestedEnable)) {
      gpaReg := 0.U
      pteLineGpa := 0.U
      pteAddrGpa := 0.U
      pteHpaLine := 0.U
      when(precheckFail) {
        rejectCnt := rejectCnt + 1.U
        respReg.paddr := 0.U
        respReg.gpa := 0.U
        respReg.fault := true.B
        respReg.faultCode := precheckCode
        respReg.stage := STAGE_2.U
        latchFault(precheckCode, STAGE_2.U, io.req.bits.vaddr, 0.U,
          io.req.bits.write, io.req.bits.exec)
        state := sResp
      }.otherwise {
        state := sS1Wait
      }
    }
  }

  // Single-stage direct path fault evidence (stage 2 disabled).
  when(directMode && s1.io.resp.valid && s1.io.resp.ready &&
    s1.io.resp.bits.fault) {
    stage1FaultCnt := stage1FaultCnt + 1.U
    latchFault(s1.io.resp.bits.faultCode, STAGE_1.U, reqReg.vaddr,
      s1.io.resp.bits.paddr, reqReg.write, reqReg.exec)
  }

  // Nested stage-1 PTE fetch service. While stage 1 walks with nested mode it
  // emits one PTE line GPA request at a time; each is translated through the
  // stage-2 unit (with stage-2 permissions/TLB/PWC/epoch semantics) and the
  // translated HPA line is read on the stage-1 master.
  when(state === sS1Wait) {
    when(reqNested && s1.io.pteReq.get.valid) {
      when(s1.io.pteReq.get.bits.lineAddr(PA_BITS - 1)) {
        // Guest-physical stage-1 PTE fetch address outside the bounded 39-bit
        // stage-2 input: reject loudly with the faulting PTE GPA.
        rejectCnt := rejectCnt + 1.U
        respReg.paddr := 0.U
        respReg.gpa := s1.io.pteReq.get.bits.pteAddr
        respReg.fault := true.B
        respReg.faultCode := FAULT_S2_RANGE.U
        respReg.stage := STAGE_2.U
        latchFault(FAULT_S2_RANGE.U, STAGE_2.U, reqReg.vaddr,
          s1.io.pteReq.get.bits.pteAddr, reqReg.write, reqReg.exec)
        abortS1 := true.B
        state := sResp
      }.otherwise {
        s1.io.pteReq.get.ready := true.B
        when(s1.io.pteReq.get.fire) {
          pteLineGpa := s1.io.pteReq.get.bits.lineAddr
          pteAddrGpa := s1.io.pteReq.get.bits.pteAddr
          state := sPteS2Issue
        }
      }
    }.elsewhen(s1.io.resp.valid) {
      when(s1.io.resp.bits.fault) {
        stage1FaultCnt := stage1FaultCnt + 1.U
        respReg.paddr := 0.U
        respReg.gpa := 0.U
        respReg.fault := true.B
        respReg.faultCode := s1.io.resp.bits.faultCode
        respReg.stage := STAGE_1.U
        latchFault(s1.io.resp.bits.faultCode, STAGE_1.U, reqReg.vaddr, 0.U,
          reqReg.write, reqReg.exec)
        state := sResp
      }.otherwise {
        gpaReg := s1.io.resp.bits.paddr
        when(s1.io.resp.bits.paddr(PA_BITS - 1)) {
          // GPA bit 39 set: outside the bounded 39-bit Sv39 stage-2 input.
          rejectCnt := rejectCnt + 1.U
          respReg.paddr := 0.U
          respReg.gpa := s1.io.resp.bits.paddr
          respReg.fault := true.B
          respReg.faultCode := FAULT_S2_RANGE.U
          respReg.stage := STAGE_2.U
          latchFault(FAULT_S2_RANGE.U, STAGE_2.U, reqReg.vaddr,
            s1.io.resp.bits.paddr, reqReg.write, reqReg.exec)
          state := sResp
        }.otherwise {
          state := sS2Issue
        }
      }
    }
  }

  when(state === sPteS2Issue && s2.io.req.fire) {
    state := sPteS2Wait
  }

  when(state === sPteS2Wait && s2.io.resp.valid) {
    when(s2.io.resp.bits.fault) {
      stage2FaultCnt := stage2FaultCnt + 1.U
      respReg.paddr := 0.U
      respReg.gpa := pteAddrGpa
      respReg.fault := true.B
      respReg.faultCode := s2.io.resp.bits.faultCode
      respReg.stage := STAGE_2.U
      latchFault(s2.io.resp.bits.faultCode, STAGE_2.U, reqReg.vaddr,
        pteAddrGpa, reqReg.write, reqReg.exec)
      abortS1 := true.B
      state := sResp
    }.otherwise {
      pteHpaLine := s2.io.resp.bits.paddr
      state := sPteMemIssue
    }
  }

  when(state === sPteMemIssue && io.memS1.req.fire) {
    state := sPteMemWait
  }

  when(state === sPteMemWait && io.memS1.resp.valid) {
    s1.io.pteResp.get.valid := true.B
    s1.io.pteResp.get.bits.data := io.memS1.resp.bits.data
    s1.io.pteResp.get.bits.fault := false.B
    s1.io.pteResp.get.bits.faultCode := FAULT_NONE.U
    when(s1.io.pteResp.get.ready) {
      state := sS1Wait
    }
  }

  when(state === sS2Issue && s2.io.req.fire) {
    state := sS2Wait
  }

  when(state === sS2Wait && s2.io.resp.valid) {
    when(s2.io.resp.bits.fault) {
      stage2FaultCnt := stage2FaultCnt + 1.U
      respReg.paddr := 0.U
      respReg.gpa := gpaReg
      respReg.fault := true.B
      respReg.faultCode := s2.io.resp.bits.faultCode
      respReg.stage := STAGE_2.U
      latchFault(s2.io.resp.bits.faultCode, STAGE_2.U, reqReg.vaddr,
        gpaReg, reqReg.write, reqReg.exec)
      state := sResp
    }.otherwise {
      translationsCnt := translationsCnt + 1.U
      respReg.paddr := s2.io.resp.bits.paddr
      respReg.gpa := gpaReg
      respReg.fault := false.B
      respReg.faultCode := FAULT_NONE.U
      respReg.stage := STAGE_NONE.U
      state := sResp
    }
  }

  when(state === sResp && io.resp.fire) {
    state := sIdle
  }

  io.stats.busy := state =/= sIdle
  io.stats.requests := reqCnt
  io.stats.stage1TlbHits := s1.io.statTlbHits
  io.stats.stage1TlbMisses := s1.io.statTlbMisses
  io.stats.stage1Walks := s1.io.statWalks
  io.stats.stage2TlbHits := s2.io.statTlbHits
  io.stats.stage2TlbMisses := s2.io.statTlbMisses
  io.stats.stage2Walks := s2.io.statWalks
  io.stats.walkLines := walkLinesCnt
  io.stats.translations := translationsCnt
  io.stats.stage1Faults := stage1FaultCnt
  io.stats.stage2Faults := stage2FaultCnt
  io.stats.rejects := rejectCnt
  io.stats.flushCount := flushCnt
  io.stats.flushAsidCount := flushAsidCnt
  io.stats.lastFault.valid := faultValid
  io.stats.lastFault.code := faultCode
  io.stats.lastFault.stage := faultStage
  io.stats.lastFault.addr := faultAddr
  io.stats.lastFault.gpa := faultGpa
  io.stats.lastFault.write := faultWrite
  io.stats.lastFault.exec := faultExec
}
