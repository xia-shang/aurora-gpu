package aurora

import chisel3._
import chisel3.util._

/** Opt-in G4.4.4d extension of the bounded ATS/PRI service (AtsPriVai).
  *
  * Reuses the existing 15-word `ATSPRI_*` host window and all base descriptor
  * validation, four-entry request FIFO, invalidation broadcast/ack and IRQ
  * semantics. Under the opt-in `vaiommu` profile it adds the bounded
  * PCIe-class transport/response side of the service:
  *
  *  - a four-entry ordered response FIFO between descriptor completion and
  *    the `prgValid/prgReady` transport handshake (request queue depth 4 +
  *    response queue depth 4, output order preserved by construction);
  *  - `CTL.bit3` W1P abort of the active descriptor: a held PRG gets a
  *    response with `responseCode=3` (aborted) when the response queue has
  *    space; an invalidation in dispatch/ack wait aborts without emitting a
  *    broadcast, retires as a terminal fault (`FAULT_ABORTED=12`);
  *  - high STATUS diagnostic bits [15:12] response-queue count and
  *    [23:16] response-queue peak;
  *  - capability bits 11..13 (`CAP_TRANSPORT`, `CAP_RESPONSE_QUEUE`,
  *    `CAP_ABORT`) in `ATSPRI_CAP`.
  *
  * The response queue is decoupled from the descriptor FIFO: clean PRG and
  * failed/aborted PRG completions push at most one response per cycle and
  * retire the head descriptor when the slot is available. If the response
  * queue is full the PRG active state applies the existing timeout/retry
  * budget and terminal-fault evidence; failure/abort responses are dropped
  * only when the queue is full (documented bounded behavior). No real PCIe
  * TLPs/PHY are claimed.
  */
class AtsPriVai(c: AuroraConfig) extends Module with AtsPriIoProvider {
  import AtsPri._

  require(c.addrBits == MMU.PA_BITS, s"AtsPriVai requires addrBits=${MMU.PA_BITS}")
  require(c.atsPri && c.vaiommu, "AtsPriVai requires atsPri=true, vaiommu=true")

  val io = IO(new AtsPriIo(c))

  val CAP_VALUE_VAI = CAP_VALUE | CAP_TRANSPORT | CAP_RESPONSE_QUEUE | CAP_ABORT

  // ------------------------------------------------------------- controls
  val ctlEnable = RegInit(false.B)
  val ctlHold = RegInit(false.B)
  val ctlIrqEnable = RegInit(false.B)
  val ctlTranslate = RegInit(false.B)
  val ctlEngine = RegInit(0.U(3.W))
  val descReg = RegInit(0.U(32.W))
  val vaLoReg = RegInit(0.U(32.W))
  val vaHiReg = RegInit(0.U(32.W))
  val rangeTimeoutReg = RegInit(0.U(32.W))
  val irqMask = RegInit(0.U(2.W))
  val irqPend = RegInit(0.U(2.W))

  // --------------------------------------------------------------- queue
  val qOpcode = Reg(Vec(QUEUE_DEPTH, UInt(2.W)))
  val qAccess = Reg(Vec(QUEUE_DEPTH, UInt(3.W)))
  val qPerm = Reg(Vec(QUEUE_DEPTH, UInt(4.W)))
  val qScope = Reg(Vec(QUEUE_DEPTH, UInt(2.W)))
  val qAsid = Reg(Vec(QUEUE_DEPTH, UInt(MMU.ASID_BITS.W)))
  val qVmid = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val qVa = Reg(Vec(QUEUE_DEPTH, UInt(64.W)))
  val qPages = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val qTimeout = Reg(Vec(QUEUE_DEPTH, UInt(16.W)))
  val qRetries = Reg(Vec(QUEUE_DEPTH, UInt(4.W)))
  val qGlobalEpoch = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val qTranslate = Reg(Vec(QUEUE_DEPTH, Bool()))
  val qEngine = Reg(Vec(QUEUE_DEPTH, UInt(3.W)))

  val qHeadPtr = RegInit(0.U(2.W))
  val qTailPtr = RegInit(0.U(2.W))
  val qCount = RegInit(0.U(3.W))
  val tailSeq = RegInit(0.U(8.W))
  val headSeq = RegInit(0.U(8.W))
  val peakCnt = RegInit(0.U(8.W))

  // ------------------------------------------------ response transport FIFO
  val rSeq = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val rAsid = Reg(Vec(QUEUE_DEPTH, UInt(MMU.ASID_BITS.W)))
  val rVmid = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val rVa = Reg(Vec(QUEUE_DEPTH, UInt(64.W)))
  val rPages = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val rAccess = Reg(Vec(QUEUE_DEPTH, UInt(3.W)))
  val rPerm = Reg(Vec(QUEUE_DEPTH, UInt(4.W)))
  val rResp = Reg(Vec(QUEUE_DEPTH, UInt(2.W)))
  val rPaddr = Reg(Vec(QUEUE_DEPTH, UInt(MMU.PA_BITS.W)))
  val rFaultCode = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val rPagesDone = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val rHeadPtr = RegInit(0.U(2.W))
  val rTailPtr = RegInit(0.U(2.W))
  val rCount = RegInit(0.U(3.W))
  val rPeak = RegInit(0.U(8.W))

  // ------------------------------------------------------------- evidence
  val completedCnt = RegInit(0.U(32.W))
  val prgOkCnt = RegInit(0.U(8.W))
  val prgiOkCnt = RegInit(0.U(8.W))
  val timeoutCnt = RegInit(0.U(8.W))
  val retryTotal = RegInit(0.U(8.W))
  val faultCnt = RegInit(0.U(8.W))
  val rejectCnt = RegInit(0.U(8.W))
  val backpressureCnt = RegInit(0.U(8.W))
  val staleCnt = RegInit(0.U(8.W))
  val epoch = RegInit(0.U(8.W))
  val globalEpoch = RegInit(0.U(8.W))

  val lastFaultCode = RegInit(0.U(8.W))
  val lastFaultSeq = RegInit(0.U(8.W))
  val lastFaultOpcode = RegInit(0.U(2.W))
  val lastFaultScope = RegInit(0.U(2.W))
  val lastFaultTerminal = RegInit(false.B)
  val lastFaultAttempts = RegInit(0.U(8.W))

  val lastCompSeq = RegInit(0.U(8.W))
  val lastCompOpcode = RegInit(0.U(2.W))
  val lastCompScope = RegInit(0.U(2.W))
  val lastCompResponse = RegInit(0.U(2.W))
  val lastCompStale = RegInit(false.B)
  val lastCompFault = RegInit(false.B)
  val lastCompExhausted = RegInit(false.B)
  val lastCompRetries = RegInit(0.U(4.W))
  val lastCompEpoch = RegInit(0.U(8.W))

  // ------------------------------------------------------------- FSM state
  val sIdle :: sPrgResp :: sInvDispatch :: sInvWait :: sPrgXlateReq :: sPrgXlateWait :: Nil = Enum(6)
  val state = RegInit(sIdle)
  val timer = RegInit(0.U(16.W))
  val retryCnt = RegInit(0.U(4.W))

  // Bounded PRG translation state (only used when CTL.bit7 is set).
  val xlatePageIdx = RegInit(0.U(8.W))
  val xlateFirstPaddr = RegInit(0.U(MMU.PA_BITS.W))
  val xlateDonePages = RegInit(0.U(8.W))
  val xlatePrgFault = RegInit(false.B)
  val xlatePrgFaultCode = RegInit(0.U(8.W))
  val xlatePrgPaddr = RegInit(0.U(MMU.PA_BITS.W))
  val xlatePrgPagesDone = RegInit(0.U(8.W))
  val xlateAbortPending = RegInit(false.B)

  // ------------------------------------------------------ descriptor view
  val descOpcode = descReg(1, 0)
  val descAccess = descReg(4, 2)
  val descPerm = descReg(8, 5)
  val descForm = descReg(10, 9)
  val descScope = descReg(12, 11)
  val descAsid = descReg(21, 13)
  val descVmid = descReg(29, 22)
  val descUser = descReg(30)
  val descReservedOk = descReg(31) === 0.U
  val descPermR = descPerm(0)
  val descPermW = descPerm(1)
  val descPermX = descPerm(2)
  val descPermU = descPerm(3)
  val descVa = Cat(vaHiReg, vaLoReg)
  val descPages = rangeTimeoutReg(7, 0)
  val descTimeoutRaw = rangeTimeoutReg(23, 8)
  val descMaxRetries = rangeTimeoutReg(27, 24)
  val rangeReservedOk = rangeTimeoutReg(31, 28) === 0.U

  val formOk = descForm === FORM_BOUNDED.U
  val opcodeOk = descOpcode <= OP_PRGI.U
  val accessOk = descAccess <= ACCESS_EXEC.U
  val needsVa = (descOpcode === OP_PRG.U) || (descScope === SCOPE_VA.U)
  val scopeOk = (descOpcode =/= OP_PRG.U) || (descScope === SCOPE_GLOBAL.U)
  val vaAligned = descVa(11, 0) === 0.U
  val vaCanonicalLow = descVa(63, 39) === 0.U
  val pagesOk = (descPages >= 1.U) && (descPages <= MAX_VA_PAGES.U)
  val vaEndOk = ((Cat(0.U(1.W), descVa(38, 12)) +
    Cat(0.U(20.W), descPages)) <= ((BigInt(1) << 27).U(28.W)))
  val vaDescOk = vaAligned && vaCanonicalLow && pagesOk && vaEndOk
  val descBasicOk = descReservedOk && rangeReservedOk && scopeOk &&
    (!needsVa || vaDescOk)

  val permAny = descPerm(2, 0).orR
  val permMalformed = !permAny || (descPermW && !descPermR)
  val privOk = descUser === descPermU
  val accessPermOk = Mux(descAccess === ACCESS_READ.U, descPermR,
    Mux(descAccess === ACCESS_WRITE.U, descPermW && descPermR, descPermX))
  val descFaultCode = Mux(!formOk, FAULT_UNSUPPORTED_FORM.U,
    Mux(!opcodeOk, FAULT_UNSUPPORTED_OPCODE.U,
      Mux(!accessOk, FAULT_UNSUPPORTED_ACCESS.U,
        Mux(!descBasicOk, FAULT_BAD_DESC.U,
          Mux(permMalformed, FAULT_BAD_PERMISSION.U,
            Mux(!privOk, FAULT_PRIVILEGE.U,
              Mux(!accessPermOk, FAULT_PERMISSION.U, FAULT_NONE.U)))))))
  val descXlateEngineOk = !ctlTranslate || (descOpcode =/= OP_PRG.U) ||
    (ctlEngine <= 5.U)
  val descValid = (descFaultCode === FAULT_NONE.U) && descXlateEngineOk
  val descValidCode = Mux(!descXlateEngineOk, FAULT_BAD_DESC.U, descFaultCode)

  val hOpcode = qOpcode(qHeadPtr)
  val hAccess = qAccess(qHeadPtr)
  val hPerm = qPerm(qHeadPtr)
  val hScope = qScope(qHeadPtr)
  val hAsid = qAsid(qHeadPtr)
  val hVmid = qVmid(qHeadPtr)
  val hVa = qVa(qHeadPtr)
  val hPages = qPages(qHeadPtr)
  val hTimeoutRaw = qTimeout(qHeadPtr)
  val hMaxRetries = qRetries(qHeadPtr)
  val hGlobalEpoch = qGlobalEpoch(qHeadPtr)
  val hTranslate = qTranslate(qHeadPtr)
  val hEngine = qEngine(qHeadPtr)
  val headAvail = qCount =/= 0.U
  val headStale = headAvail && (hOpcode === OP_PRGI.U) &&
    (hScope =/= SCOPE_GLOBAL.U) && (hGlobalEpoch =/= globalEpoch)
  val effTimeout = Mux(hTimeoutRaw === 0.U, 1.U(16.W), hTimeoutRaw)

  // ------------------------------------------------ combinational events
  val doorbellWrite = io.hostWr && io.hostAddr === 2.U && io.hostWdata(0)
  val enqAccept = doorbellWrite && ctlEnable && descValid &&
    (qCount < QUEUE_DEPTH.U)
  val enqFault = doorbellWrite && !enqAccept
  val enqFaultCode = Mux(!ctlEnable, FAULT_DISABLED.U,
    Mux(!descValid, descValidCode, FAULT_QUEUE_FULL.U))

  val ctlAbortPulse = io.hostWr && io.hostAddr === 1.U && io.hostWdata(3)

  val staleFire = (state === sIdle) && headAvail && headStale
  val startPrg = (state === sIdle) && headAvail && !headStale &&
    (hOpcode === OP_PRG.U)
  val startInv = (state === sIdle) && headAvail && !headStale &&
    (hOpcode === OP_PRGI.U) && !io.startBlock
  val startBlocked = (state === sIdle) && headAvail && !headStale &&
    (hOpcode === OP_PRGI.U) && io.startBlock

  // Transport output and bounded response queue.
  io.prgValid := (rCount =/= 0.U) && !ctlHold
  io.prgBits.seq := rSeq(rHeadPtr)
  io.prgBits.asid := rAsid(rHeadPtr)
  io.prgBits.vmid := rVmid(rHeadPtr)
  io.prgBits.va := rVa(rHeadPtr)
  io.prgBits.pages := rPages(rHeadPtr)
  io.prgBits.access := rAccess(rHeadPtr)
  io.prgBits.perm := rPerm(rHeadPtr)
  io.prgBits.responseCode := rResp(rHeadPtr)
  io.prgBits.paddr := rPaddr(rHeadPtr)
  io.prgBits.faultCode := rFaultCode(rHeadPtr)
  io.prgBits.pagesDone := rPagesDone(rHeadPtr)
  val respPop = io.prgValid && io.prgReady
  val respSpace = (rCount < QUEUE_DEPTH.U) || respPop

  val xlateReqFire = (state === sPrgXlateReq) && io.xlateReqValid &&
    io.xlateReqReady
  val xlateRespFire = (state === sPrgXlateWait) && io.xlateRespValid &&
    io.xlateRespReady
  val xlateUnsupportedStart = startPrg && !ctlAbortPulse && hTranslate &&
    (io.vaiCtl(5) || io.vaiCtl(6))
  val xlateRespFaultEvent = xlateRespFire && !xlateAbortPending &&
    !ctlAbortPulse && io.xlateRespBits.fault
  val xlateFaultEvent = xlateUnsupportedStart || xlateRespFaultEvent

  val prgAbortFire = (ctlAbortPulse || xlateAbortPending) &&
    (state === sPrgResp) && headAvail
  val invAbortFire = ctlAbortPulse && headAvail &&
    ((state === sInvDispatch) || (state === sInvWait))
  val abortFire = prgAbortFire || invAbortFire

  val prgClean = (state === sPrgResp) && headAvail && !ctlHold &&
    respSpace && !prgAbortFire
  val invPulse = (state === sInvDispatch) && headAvail && !io.invBusy &&
    !abortFire
  val invClean = (state === sInvWait) && headAvail && io.invAck &&
    !ctlHold && !abortFire
  val waitExpired = (timer + 1.U) >= effTimeout
  val prgTimeout = (state === sPrgResp) && headAvail && !prgClean &&
    !prgAbortFire && waitExpired
  val invTimeout = (((state === sInvDispatch) && headAvail && io.invBusy &&
    !abortFire && waitExpired) ||
    ((state === sInvWait) && headAvail && !invClean &&
      !abortFire && waitExpired))
  val timeoutEvent = prgTimeout || invTimeout
  val retryLeft = retryCnt < hMaxRetries
  val retryFire = timeoutEvent && retryLeft
  val failFire = timeoutEvent && !retryLeft
  val cleanFire = prgClean || invClean
  val retire = staleFire || cleanFire || failFire || abortFire

  // Push responses for clean/failed/aborted PRG and translated PRG results.
  val failPush = failFire && (hOpcode === OP_PRG.U) && respSpace
  val abortPush = prgAbortFire && respSpace
  val doPush = prgClean || failPush || abortPush
  val pushCode = Mux(prgAbortFire, RESP_ABORTED.U,
    Mux(failFire, RESP_FAILURE.U,
      Mux(xlatePrgFault, RESP_TRANSLATE_FAULT.U, RESP_SUCCESS.U)))
  val pushPaddr = Mux(pushCode === RESP_SUCCESS.U, xlatePrgPaddr,
    0.U(MMU.PA_BITS.W))
  val pushFaultCode = Mux(pushCode === RESP_TRANSLATE_FAULT.U,
    xlatePrgFaultCode, 0.U(8.W))
  val pushPagesDone = Mux(pushCode === RESP_SUCCESS.U && hTranslate,
    xlatePrgPagesDone,
    Mux(pushCode === RESP_TRANSLATE_FAULT.U, xlatePrgPagesDone, 0.U(8.W)))
  val doPop = respPop

  // Opt-in PRG translation handshake (uses the Vaiommu host SATP1/mode and
  // SUM/MXR controls; engine tags map CP/CU/MCU 1:1 and DMA/Raster/ROP to the
  // shared graphics class).
  val hVaWithPage = hVa + Cat(0.U(44.W), xlatePageIdx, 0.U(12.W))
  val hSatp = Cat(io.vaiSatp1(63, 53), hAsid, io.vaiSatp1(43, 0))
  val hEngineMapped = Mux(hEngine === 0.U, 0.U(2.W),
    Mux(hEngine === 1.U, 1.U(2.W),
      Mux(hEngine === 3.U, 3.U(2.W), 2.U(2.W))))
  io.xlateReqValid := state === sPrgXlateReq
  io.xlateReqBits.va := hVaWithPage
  io.xlateReqBits.write := hAccess === ACCESS_WRITE.U
  io.xlateReqBits.exec := hAccess === ACCESS_EXEC.U
  io.xlateReqBits.user := hPerm(3)
  io.xlateReqBits.satp := hSatp
  io.xlateReqBits.sum := io.vaiCtl(8)
  io.xlateReqBits.mxr := io.vaiCtl(9)
  io.xlateReqBits.vmid := hVmid
  io.xlateReqBits.context := 0.U
  io.xlateReqBits.engine := hEngineMapped
  io.xlateRespReady := state === sPrgXlateWait

  // One-cycle PRGI invalidation broadcast pulses for the active descriptor.
  io.invAll := invPulse && hScope === SCOPE_GLOBAL.U
  io.invAsid := invPulse && hScope === SCOPE_ASID.U
  io.invAsidVal := Mux(hScope === SCOPE_ASID.U, hAsid, 0.U)
  io.invVmid := invPulse && hScope === SCOPE_VMID.U
  io.invVmidVal := Mux(hScope === SCOPE_VMID.U, hVmid, 0.U)
  io.invVa := invPulse && hScope === SCOPE_VA.U
  io.invVaVal := Mux(hScope === SCOPE_VA.U, hVa, 0.U)
  io.invVaPages := Mux(hScope === SCOPE_VA.U, hPages, 0.U)
  io.invVaAsid := Mux(hScope === SCOPE_VA.U, hAsid, 0.U)
  io.invVaVmid := Mux(hScope === SCOPE_VA.U, hVmid, 0.U)
  io.invActive := (state === sInvDispatch) || (state === sInvWait)
  io.busy := (state =/= sIdle) || (qCount =/= 0.U) || (rCount =/= 0.U)

  // -------------------------------------------------------- sequential FSM
  when(startPrg && !ctlAbortPulse) {
    timer := 0.U
    retryCnt := 0.U
    xlatePageIdx := 0.U
    xlateFirstPaddr := 0.U
    xlateDonePages := 0.U
    xlatePrgFault := false.B
    xlatePrgFaultCode := 0.U
    xlatePrgPaddr := 0.U
    xlatePrgPagesDone := 0.U
    xlateAbortPending := false.B
    when(hTranslate) {
      when(io.vaiCtl(5) || io.vaiCtl(6)) {
        xlatePrgFault := true.B
        xlatePrgFaultCode := FAULT_XLATE_UNSUPPORTED.U
        state := sPrgResp
      }.otherwise {
        state := sPrgXlateReq
      }
    }.otherwise {
      state := sPrgResp
    }
  }
  when(state === sPrgXlateReq) {
    when(ctlAbortPulse) { xlateAbortPending := true.B }
    when(xlateReqFire) {
      state := sPrgXlateWait
    }.elsewhen(ctlAbortPulse) {
      state := sPrgResp
    }
  }
  when(state === sPrgXlateWait) {
    when(ctlAbortPulse) { xlateAbortPending := true.B }
    when(xlateRespFire) {
      when(xlateAbortPending || ctlAbortPulse) {
        state := sPrgResp
      }.elsewhen(io.xlateRespBits.fault) {
        xlatePrgFault := true.B
        xlatePrgFaultCode := io.xlateRespBits.faultCode
        xlatePrgPagesDone := xlateDonePages
        state := sPrgResp
      }.otherwise {
        val doneNext = xlateDonePages + 1.U
        when(xlateDonePages === 0.U) {
          xlateFirstPaddr := io.xlateRespBits.paddr
        }
        xlateDonePages := doneNext
        when(doneNext >= hPages) {
          xlatePrgPaddr := Mux(xlateDonePages === 0.U,
            io.xlateRespBits.paddr, xlateFirstPaddr)
          xlatePrgPagesDone := doneNext
          state := sPrgResp
        }.otherwise {
          xlatePageIdx := xlatePageIdx + 1.U
          state := sPrgXlateReq
        }
      }
    }
  }
  when(startInv && !ctlAbortPulse) {
    state := sInvDispatch
    timer := 0.U
    retryCnt := 0.U
  }
  when((state === sInvDispatch) && headAvail && !io.invBusy && !abortFire) {
    state := sInvWait
    timer := 0.U
  }

  // Backpressure evidence and timeout timers while waiting.
  when((state === sPrgResp) && headAvail && !abortFire) {
    when(!prgClean) {
      backpressureCnt := backpressureCnt + 1.U
      when(!prgTimeout) { timer := timer + 1.U }
    }
  }
  when((state === sInvDispatch) && headAvail && io.invBusy && !abortFire) {
    backpressureCnt := backpressureCnt + 1.U
    when(!invTimeout) { timer := timer + 1.U }
  }
  when((state === sInvWait) && headAvail && !abortFire) {
    when(!invClean) {
      backpressureCnt := backpressureCnt + 1.U
      when(!invTimeout) { timer := timer + 1.U }
    }
  }
  when(startBlocked) {
    backpressureCnt := backpressureCnt + 1.U
  }

  when(timeoutEvent && !abortFire) {
    timeoutCnt := timeoutCnt + 1.U
    when(retryFire) {
      retryCnt := retryCnt + 1.U
      retryTotal := retryTotal + 1.U
      timer := 0.U
      state := Mux(hOpcode === OP_PRG.U, sPrgResp, sInvDispatch)
    }
  }

  when(retire) {
    qHeadPtr := qHeadPtr + 1.U
    headSeq := headSeq + 1.U
    state := sIdle
    timer := 0.U
    retryCnt := 0.U
    xlateAbortPending := false.B
    xlatePrgFault := false.B
    xlatePrgFaultCode := 0.U
    xlatePrgPaddr := 0.U
    xlatePrgPagesDone := 0.U
  }

  // ------------------------------------------------------- response queue
  when(doPush) {
    rSeq(rTailPtr) := headSeq
    rAsid(rTailPtr) := hAsid
    rVmid(rTailPtr) := hVmid
    rVa(rTailPtr) := hVa
    rPages(rTailPtr) := hPages
    rAccess(rTailPtr) := hAccess
    rPerm(rTailPtr) := hPerm
    rResp(rTailPtr) := pushCode
    rPaddr(rTailPtr) := pushPaddr
    rFaultCode(rTailPtr) := pushFaultCode
    rPagesDone(rTailPtr) := pushPagesDone
    rTailPtr := rTailPtr + 1.U
  }
  when(doPop) {
    rHeadPtr := rHeadPtr + 1.U
  }
  val rCountNext = rCount + doPush.asUInt - doPop.asUInt
  rCount := rCountNext
  when(rCountNext > rPeak) { rPeak := rCountNext }

  // ----------------------------------------------------------- retire data
  when(retire) {
    completedCnt := completedCnt + 1.U
    lastCompSeq := headSeq
    lastCompOpcode := hOpcode
    lastCompScope := hScope
    lastCompResponse := Mux(abortFire, RESP_ABORTED.U,
      Mux(failFire, RESP_FAILURE.U,
        Mux(xlatePrgFault, RESP_TRANSLATE_FAULT.U, RESP_SUCCESS.U)))
    lastCompStale := staleFire
    lastCompFault := failFire || abortFire || (!staleFire && xlatePrgFault)
    lastCompExhausted := failFire
    lastCompRetries := Mux(staleFire || abortFire, 0.U, retryCnt)
    lastCompEpoch := Mux(cleanFire, epoch + 1.U, epoch)
  }

  when(staleFire) {
    staleCnt := staleCnt + 1.U
  }
  when(cleanFire) {
    epoch := epoch + 1.U
    when(prgClean) {
      when(!xlatePrgFault) { prgOkCnt := prgOkCnt + 1.U }
    }.otherwise {
      prgiOkCnt := prgiOkCnt + 1.U
      when(hScope === SCOPE_GLOBAL.U) {
        globalEpoch := globalEpoch + 1.U
      }
    }
  }

  // ----------------------------------------------------------- enqueue
  when(enqAccept) {
    qOpcode(qTailPtr) := descOpcode
    qAccess(qTailPtr) := descAccess
    qPerm(qTailPtr) := descPerm
    qScope(qTailPtr) := descScope
    qAsid(qTailPtr) := descAsid
    qVmid(qTailPtr) := descVmid
    qVa(qTailPtr) := descVa
    qPages(qTailPtr) := descPages
    qTimeout(qTailPtr) := descTimeoutRaw
    qRetries(qTailPtr) := descMaxRetries
    qGlobalEpoch(qTailPtr) := globalEpoch
    qTranslate(qTailPtr) := ctlTranslate
    qEngine(qTailPtr) := ctlEngine
    qTailPtr := qTailPtr + 1.U
    tailSeq := tailSeq + 1.U
  }

  when(enqAccept && !retire) {
    qCount := qCount + 1.U
    when(qCount + 1.U > peakCnt) { peakCnt := qCount + 1.U }
  }.elsewhen(!enqAccept && retire) {
    qCount := qCount - 1.U
  }

  // --------------------------------------------------------- fault latch
  val faultEvents = Cat(0.U(2.W), enqFault) +
    Cat(0.U(2.W), timeoutEvent) + Cat(0.U(2.W), abortFire) +
    Cat(0.U(2.W), xlateFaultEvent)
  when(faultEvents =/= 0.U) { faultCnt := faultCnt + faultEvents }
  when(enqFault) { rejectCnt := rejectCnt + 1.U }

  when(enqFault) {
    lastFaultCode := enqFaultCode
    lastFaultSeq := tailSeq
    lastFaultOpcode := descOpcode
    lastFaultScope := descScope
    lastFaultTerminal := true.B
    lastFaultAttempts := 0.U
  }
  when(timeoutEvent) {
    lastFaultCode := Mux(failFire, FAULT_RETRY_EXHAUSTED.U,
      FAULT_ACK_TIMEOUT.U)
    lastFaultSeq := headSeq
    lastFaultOpcode := hOpcode
    lastFaultScope := hScope
    lastFaultTerminal := failFire
    lastFaultAttempts := (retryCnt + 1.U).pad(8)
  }
  when(abortFire) {
    lastFaultCode := FAULT_ABORTED.U
    lastFaultSeq := headSeq
    lastFaultOpcode := hOpcode
    lastFaultScope := hScope
    lastFaultTerminal := true.B
    lastFaultAttempts := 0.U
  }
  when(xlateFaultEvent) {
    lastFaultCode := Mux(xlateUnsupportedStart,
      FAULT_XLATE_UNSUPPORTED.U, FAULT_TRANSLATION.U)
    lastFaultSeq := headSeq
    lastFaultOpcode := hOpcode
    lastFaultScope := hScope
    lastFaultTerminal := true.B
    lastFaultAttempts := 0.U
  }

  // ----------------------------------------------------------- host access
  when(io.hostWr) {
    switch(io.hostAddr) {
      is(1.U) {
        ctlEnable := io.hostWdata(0)
        ctlHold := io.hostWdata(1)
        ctlIrqEnable := io.hostWdata(2)
        ctlEngine := io.hostWdata(6, 4)
        ctlTranslate := io.hostWdata(7)
      }
      is(3.U) { descReg := io.hostWdata }
      is(4.U) { vaLoReg := io.hostWdata }
      is(5.U) { vaHiReg := io.hostWdata }
      is(6.U) { rangeTimeoutReg := io.hostWdata }
      is(14.U) { irqMask := io.hostWdata(1, 0) }
    }
  }

  // W1C clear of pending IRQ bits at [9:8]; new events in the same cycle win.
  val irqClearMask = WireDefault(0.U(2.W))
  when(io.hostWr && io.hostAddr === 14.U) {
    irqClearMask := io.hostWdata(9, 8)
  }
  val irqSetComp = staleFire || cleanFire
  val irqSetFault = enqFault || timeoutEvent || abortFire || xlateFaultEvent
  val irqSetMask = WireDefault(0.U(2.W))
  when(irqSetComp && irqSetFault) { irqSetMask := 3.U }
    .elsewhen(irqSetComp) { irqSetMask := 1.U }
    .elsewhen(irqSetFault) { irqSetMask := 2.U }
  irqPend := (irqPend & ~irqClearMask) | irqSetMask

  io.irq := ctlIrqEnable && (irqPend & irqMask).orR

  // ------------------------------------------------------------- reads
  val stateBits = Mux(state === sIdle, 0.U(4.W),
    Mux(state === sPrgResp, 1.U(4.W),
      Mux(state === sInvDispatch, 2.U(4.W),
        Mux(state === sInvWait, 3.U(4.W),
          Mux(state === sPrgXlateReq, 4.U(4.W), 5.U(4.W))))))
  val statusWord = Cat(
    0.U(8.W),
    rPeak,
    rCount.pad(4),
    stateBits,
    (state =/= sIdle) && retryCnt =/= 0.U,
    io.irq,
    irqPend(1),
    irqPend(0),
    ctlHold,
    (state === sIdle) && (qCount === 0.U) && (rCount === 0.U),
    (state =/= sIdle) || (qCount =/= 0.U) || (rCount =/= 0.U),
    ctlEnable
  )
  val queueWord = Cat(peakCnt, headSeq, tailSeq, qCount.pad(8))
  val countersWord = Cat(retryTotal, timeoutCnt, prgiOkCnt, prgOkCnt)
  val eventsWord = Cat(staleCnt, backpressureCnt, rejectCnt, faultCnt)
  val lastCompWord = Cat(
    lastCompEpoch,
    0.U(3.W),
    lastCompRetries,
    lastCompExhausted,
    lastCompFault,
    lastCompStale,
    lastCompResponse,
    lastCompScope,
    lastCompOpcode,
    lastCompSeq
  )
  val lastFaultWord = Cat(
    lastFaultAttempts,
    0.U(3.W),
    lastFaultTerminal,
    lastFaultScope,
    lastFaultOpcode,
    lastFaultSeq,
    lastFaultCode
  )
  val irqWord = Cat(0.U(22.W), irqPend, 0.U(6.W), irqMask)

  io.hostRdata := MuxLookup(io.hostAddr, 0.U(32.W))(Seq(
    0.U -> CAP_VALUE_VAI.U(32.W),
    1.U -> Cat(0.U(24.W), ctlTranslate, ctlEngine, 0.U(1.W),
      ctlIrqEnable, ctlHold, ctlEnable),
    2.U -> 0.U(32.W),
    3.U -> descReg,
    4.U -> vaLoReg,
    5.U -> vaHiReg,
    6.U -> rangeTimeoutReg,
    7.U -> statusWord,
    8.U -> queueWord,
    9.U -> completedCnt,
    10.U -> countersWord,
    11.U -> eventsWord,
    12.U -> lastCompWord,
    13.U -> lastFaultWord,
    14.U -> irqWord
  ))
}
