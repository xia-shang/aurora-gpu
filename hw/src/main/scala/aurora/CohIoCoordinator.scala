package aurora

import chisel3._
import chisel3.util._

/** Bounded cross-engine coherent I/O invalidation and fence broadcast
  * coordinator (G4.4.4a).
  *
  * This is an opt-in, clean-room bounded coherence-maintenance coordinator
  * for the CP, CU (all L1D/L1I/TMU caches), MCU (device IOMMU) and DMA
  * (copy) masters. It is not a coherent fabric, ATS/PRI endpoint or full
  * GPU IOMMU/scanout unification; it provides explicit host-ordered
  * coherence-domain commands with epochs, fixed-order participant
  * acknowledgements, L2 writeback for flush/fence, deterministic completion
  * and precise fault/timeout evidence.
  *
  * Host window (`COH_IO_*` at `0x25a0..0x25ff`, word indices below):
  *  0 CAP       RO capability/geometry (`CAP_VALUE`)
  *  1 CTL       RW bit0 enable, bit1 hold ack progression, bit2 IRQ enable
  *  2 DOORBELL  W1P bit0 enqueue the current descriptor
  *  3 DESC      RW [1:0] cmd (0 invalidate, 1 flush, 2 fence, 3 unsupported),
  *                 [5:2] domain (0..3 supported, 4..15 unsupported),
  *                 [7:6] reserved zero, [15:8] request epoch,
  *                 [23:16] master mask (bit0 CP, bit1 CU group, bit2 MCU,
  *                 bit3 DMA; mask 0 or bits [7:4] unsupported),
  *                 [31:24] reserved zero
  *  4 TIMEOUT   RW [15:0] wait cycles (0 behaves as 1), [19:16] max retries
  *  5 FENCE_SEQ RW 32-bit fence sequence captured at enqueue
  *  6 FENCE_ACK RO last cleanly completed fence sequence
  *  7 STATUS    RO [0] enabled, [1] busy, [2] idle/empty, [3] hold,
  *                 [4] completion IRQ pending, [5] fault IRQ pending,
  *                 [6] IRQ asserted, [7] retrying, [11:8] active master id
  *                 (0 none, 1 CP, 2 CU group, 3 MCU, 4 DMA, 5 L2 flush)
  *  8 QUEUE_COUNT RO pending commands (0..4)
  *  9 QUEUE_SEQ RO [7:0] next enqueue seq, [15:8] completed seq
  * 10 COMPLETED RO retired commands (clean, stale or faulted)
  * 11 INVALIDATES RO clean invalidate commands applied
  * 12 FLUSHES   RO clean flush commands applied
  * 13 FENCES    RO clean fence commands applied
  * 14 ACK_CP    RO accepted CP master acknowledgements
  * 15 ACK_CU    RO accepted CU-master-group acknowledgements
  * 16 ACK_MCU   RO accepted MCU master acknowledgements
  * 17 ACK_DMA   RO accepted DMA master acknowledgements
  * 18 TIMEOUTS  RO wait timeout events
  * 19 FAULTS    RO fault events (rejects + timeout events)
  * 20 LAST_FAULT RO [7:0] code, [15:8] seq, [19:16] master id,
  *                 [23:20] domain, [25:24] cmd, bit26 terminal,
  *                 [31:27] attempt
  * 21 LAST_COMPLETION RO [7:0] seq, [9:8] cmd, [13:10] domain,
  *                 bit14 stale, bit15 faulted, bit16 exhausted,
  *                 [20:17] retries used, [28:21] request epoch
  * 22 EPOCH     RO [7:0] applied epoch, [15:8] last request epoch,
  *                 [23:16] stale completions, [31:24] total retries
  * 23 IRQ       RW [1:0] mask, W1C [9:8] clear pending; read pending at [9:8]
  *
  * Ordering: a command executes in fixed participant order CP (0), CU group
  * (1), MCU (2), DMA (3), one participant at a time. The coordinator emits a
  * one-cycle `mstStart` pulse and holds `mstBusy`/`mstSel` until the selected
  * master returns a one-cycle `mstAck` (unless `CTL.holdAck` withholds
  * acknowledgement progression). Invalidate does not touch the L2; flush and
  * fence first request an L2 writeback flush (when `l2Active`) and wait for
  * `l2FlushAck`, then invalidate every selected participant, so dirty L2
  * lines reach the backing store before the local copies are dropped. A fence
  * additionally publishes its captured sequence on `FENCE_ACK` on clean
  * completion. Per-domain applied epochs suppress stale commands
  * (`epoch <= domainEpoch` after the domain has completed once) without
  * emitting any participant or L2 traffic.
  */
object CohIoCoordinator {
  val QUEUE_DEPTH = 4
  val NUM_MASTERS = 4
  val MAX_DOMAINS = 4

  val CMD_INVALIDATE = 0
  val CMD_FLUSH = 1
  val CMD_FENCE = 2
  val CMD_UNSUPPORTED = 3
  /** cohFabric extension: cmd 3 is line SNOOP/writeback+shootdown when the
    * runtime FABRIC_CTL fabric mode is enabled. */
  val CMD_SNOOP = 3

  val MST_CP = 0
  val MST_CU = 1
  val MST_MCU = 2
  val MST_DMA = 3

  val MST_ID_NONE = 0
  val MST_ID_CP = 1
  val MST_ID_CU = 2
  val MST_ID_MCU = 3
  val MST_ID_DMA = 4
  val MST_ID_L2 = 5
  val MST_ID_SNOOP = 6

  val FAULT_NONE = 0
  /** Malformed descriptor (reserved bits). */
  val FAULT_BAD_DESC = 1
  /** Doorbell written while CTL.enable is clear. */
  val FAULT_DISABLED = 2
  /** Doorbell rejected because the four-entry queue is full. */
  val FAULT_QUEUE_FULL = 3
  /** Descriptor command is the reserved/unsupported encoding 3. */
  val FAULT_UNSUPPORTED_CMD = 4
  /** Master mask is zero or selects a master outside the four participants. */
  val FAULT_UNSUPPORTED_MASTER = 5
  /** Participant/L2 acknowledgement wait timeout (retry scheduled if budget). */
  val FAULT_ACK_TIMEOUT = 6
  /** Command retired after its retry budget was exhausted. */
  val FAULT_RETRY_EXHAUSTED = 7
  /** Descriptor coherence domain is outside the four supported domains. */
  val FAULT_UNSUPPORTED_DOMAIN = 8
  /** cohFabric SNOOP address is not 64-byte line aligned. */
  val FAULT_SNOOP_ADDR = 9

  val CAP_PRESENT = 0x001
  val CAP_QUEUE = 0x002
  val CAP_RETRY = 0x004
  val CAP_STALE = 0x008
  val CAP_IRQ = 0x010
  val CAP_FLUSH = 0x020
  val CAP_FENCE = 0x040
  val CAP_HOLD = 0x080
  val CAP_VERSION = 1

  val CAP_VALUE: BigInt =
    (CAP_PRESENT | CAP_QUEUE | CAP_RETRY | CAP_STALE | CAP_IRQ | CAP_FLUSH |
      CAP_FENCE | CAP_HOLD) |
      (QUEUE_DEPTH.toLong << 8) |
      (0x0fL << 16) |
      (CAP_VERSION.toLong << 24)
}

class CohIoCoordinator(c: AuroraConfig) extends Module {
  import CohIoCoordinator._

  val io = IO(new Bundle {
    /** Host register write/read interface (window-local word index). */
    val hostWr = Input(Bool())
    val hostAddr = Input(UInt(5.W))
    val hostWdata = Input(UInt(32.W))
    val hostRdata = Output(UInt(32.W))
    /** One-cycle participant dispatch pulse; `mstBusy` stays high through the
      * acknowledgement wait so the top can clear stale pending state. */
    val mstStart = Output(Bool())
    val mstBusy = Output(Bool())
    val mstSel = Output(UInt(2.W))
    val mstCmd = Output(UInt(2.W))
    val mstAck = Input(Bool())
    /** L2 writeback flush handshake (used by FLUSH/FENCE). */
    val l2Active = Input(Bool())
    val l2FlushReq = Output(Bool())
    val l2FlushAck = Input(Bool())
    /** S5.2 cohFabric extension: runtime line-snoop mode, line address,
      * L2 host-coherence line clean/writeback request and completion. */
    val fabricMode = Input(Bool())
    val snoopAddr = Input(UInt(c.addrBits.W))
    val snoopAddrOut = Output(UInt(c.addrBits.W))
    val snoopReq = Output(Bool())
    val snoopAck = Input(Bool())
    val snoopCnt = Output(UInt(32.W))
    /** Level interrupt output (gated by CTL.irqEnable and IRQ mask). */
    val irq = Output(Bool())
  })

  // ------------------------------------------------------------- controls
  val ctlEnable = RegInit(false.B)
  val ctlHoldAck = RegInit(false.B)
  val ctlIrqEnable = RegInit(false.B)
  val descReg = RegInit(0.U(32.W))
  val timeoutReg = RegInit(0.U(32.W))
  val fenceSeqReg = RegInit(0.U(32.W))
  val fenceAckReg = RegInit(0.U(32.W))
  val irqMask = RegInit(0.U(2.W))
  val irqPend = RegInit(0.U(2.W))

  // --------------------------------------------------------------- queue
  val qCmd = Reg(Vec(QUEUE_DEPTH, UInt(2.W)))
  val qDomain = Reg(Vec(QUEUE_DEPTH, UInt(4.W)))
  val qEpoch = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val qMask = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val qFenceSeq = Reg(Vec(QUEUE_DEPTH, UInt(32.W)))
  val qTimeout = Reg(Vec(QUEUE_DEPTH, UInt(16.W)))
  val qRetries = Reg(Vec(QUEUE_DEPTH, UInt(4.W)))
  val qSnoopAddr = Reg(Vec(QUEUE_DEPTH, UInt(c.addrBits.W)))

  val qHeadPtr = RegInit(0.U(2.W))
  val qTailPtr = RegInit(0.U(2.W))
  val qCount = RegInit(0.U(3.W))
  val tailSeq = RegInit(0.U(8.W))
  val headSeq = RegInit(0.U(8.W))

  // --------------------------------------------------- per-domain epochs
  val domainValid = RegInit(VecInit(Seq.fill(MAX_DOMAINS)(false.B)))
  val domainEpoch = RegInit(VecInit(Seq.fill(MAX_DOMAINS)(0.U(8.W))))

  // ------------------------------------------------------------- evidence
  val completedCnt = RegInit(0.U(32.W))
  val invCnt = RegInit(0.U(32.W))
  val flushCnt = RegInit(0.U(32.W))
  val fenceCnt = RegInit(0.U(32.W))
  val snoopCnt = RegInit(0.U(32.W))
  val ackCpCnt = RegInit(0.U(32.W))
  val ackCuCnt = RegInit(0.U(32.W))
  val ackMcuCnt = RegInit(0.U(32.W))
  val ackDmaCnt = RegInit(0.U(32.W))
  val timeoutCnt = RegInit(0.U(32.W))
  val faultCnt = RegInit(0.U(32.W))
  val staleCnt = RegInit(0.U(8.W))
  val retryTotal = RegInit(0.U(8.W))
  val epoch = RegInit(0.U(8.W))
  val lastRequestEpoch = RegInit(0.U(8.W))

  val lastFaultCode = RegInit(0.U(8.W))
  val lastFaultSeq = RegInit(0.U(8.W))
  val lastFaultMaster = RegInit(0.U(4.W))
  val lastFaultDomain = RegInit(0.U(4.W))
  val lastFaultCmd = RegInit(0.U(2.W))
  val lastFaultTerminal = RegInit(false.B)
  val lastFaultAttempt = RegInit(0.U(5.W))

  val lastCompSeq = RegInit(0.U(8.W))
  val lastCompCmd = RegInit(0.U(2.W))
  val lastCompDomain = RegInit(0.U(4.W))
  val lastCompStale = RegInit(false.B)
  val lastCompFault = RegInit(false.B)
  val lastCompExhausted = RegInit(false.B)
  val lastCompAttempts = RegInit(0.U(4.W))
  val lastCompEpoch = RegInit(0.U(8.W))

  // ------------------------------------------------------------- FSM state
  val sIdle :: sL2 :: sSnoop :: sDispatch :: sWaitAck :: Nil = Enum(5)
  val state = RegInit(sIdle)
  val timer = RegInit(0.U(16.W))
  val retryCnt = RegInit(0.U(4.W))
  val remMask = RegInit(0.U(8.W))
  val activeSel = RegInit(0.U(2.W))
  // One-cycle snoopReq drop on a snoop timeout retry so the edge-triggered
  // L2 line-coherence aperture sees a fresh request edge.
  val snoopDrop = RegInit(false.B)

  // ------------------------------------------------------ descriptor view
  val descCmd = descReg(1, 0)
  val descDomain = descReg(5, 2)
  val descEpoch = descReg(15, 8)
  val descMask = descReg(23, 16)
  val descReservedBad = descReg(7, 6).orR || descReg(31, 24).orR
  val descCmdBad = descCmd === CMD_UNSUPPORTED.U && !io.fabricMode
  val descSnoopAddrBad = io.fabricMode && descCmd === CMD_SNOOP.U &&
    io.snoopAddr(5, 0) =/= 0.U
  val descMaskBad = descMask(3, 0) === 0.U || descMask(7, 4).orR
  val descDomainBad = descDomain >= MAX_DOMAINS.U
  val descFaultCode = WireDefault(FAULT_NONE.U(8.W))
  when(descReservedBad) { descFaultCode := FAULT_BAD_DESC.U }
    .elsewhen(descCmdBad) { descFaultCode := FAULT_UNSUPPORTED_CMD.U }
    .elsewhen(descSnoopAddrBad) { descFaultCode := FAULT_SNOOP_ADDR.U }
    .elsewhen(descMaskBad) { descFaultCode := FAULT_UNSUPPORTED_MASTER.U }
    .elsewhen(descDomainBad) { descFaultCode := FAULT_UNSUPPORTED_DOMAIN.U }
  val descValid = descFaultCode === FAULT_NONE.U

  // Head descriptor fields (stable while active; popped only on retire).
  val hCmd = qCmd(qHeadPtr)
  val hDomain = qDomain(qHeadPtr)
  val hEpoch = qEpoch(qHeadPtr)
  val hMask = qMask(qHeadPtr)
  val hFenceSeq = qFenceSeq(qHeadPtr)
  val hTimeoutRaw = qTimeout(qHeadPtr)
  val hRetries = qRetries(qHeadPtr)
  val hSnoopAddr = qSnoopAddr(qHeadPtr)
  val headAvail = qCount =/= 0.U
  val headDomainIdx = hDomain(1, 0)
  val headStale = headAvail && domainValid(headDomainIdx) &&
    (hEpoch <= domainEpoch(headDomainIdx))
  val effTimeout = Mux(hTimeoutRaw === 0.U, 1.U(16.W), hTimeoutRaw)

  // ------------------------------------------------ combinational events
  val doorbellWrite = io.hostWr && io.hostAddr === 2.U && io.hostWdata(0)
  val enqAccept = doorbellWrite && ctlEnable && descValid &&
    (qCount < QUEUE_DEPTH.U)
  val enqFault = doorbellWrite && !enqAccept
  val enqFaultCode = WireDefault(FAULT_NONE.U(8.W))
  when(!ctlEnable) { enqFaultCode := FAULT_DISABLED.U }
    .elsewhen(!descValid) { enqFaultCode := descFaultCode }
    .elsewhen(qCount >= QUEUE_DEPTH.U) { enqFaultCode := FAULT_QUEUE_FULL.U }

  val staleFire = (state === sIdle) && headStale
  val startExec = (state === sIdle) && headAvail && !headStale
  val needsL2 = (hCmd === CMD_FLUSH.U || hCmd === CMD_FENCE.U) && io.l2Active
  val isSnoopCmd = io.fabricMode && hCmd === CMD_SNOOP.U
  val l2AckFire = (state === sL2) && io.l2FlushAck
  val l2Timeout = (state === sL2) && io.l2Active && !io.l2FlushAck &&
    ((timer + 1.U) >= effTimeout)
  val snoopAckFire = (state === sSnoop) && io.snoopAck
  val snoopTimeout = (state === sSnoop) && !io.snoopAck &&
    ((timer + 1.U) >= effTimeout)
  val lowMask = remMask(3, 0)
  val dispSel = PriorityEncoder(lowMask)
  val dispatchFire = (state === sDispatch) && lowMask.orR
  val ackAccept = (state === sWaitAck) && io.mstAck && !ctlHoldAck
  val ackTimeout = (state === sWaitAck) && !ackAccept &&
    ((timer + 1.U) >= effTimeout)
  val timeoutEvent = l2Timeout || snoopTimeout || ackTimeout
  val activeMasterSel = (activeSel +& 1.U).pad(4)
  val timeoutMaster = Mux(l2Timeout, MST_ID_L2.U(4.W),
    Mux(snoopTimeout, MST_ID_SNOOP.U(4.W), activeMasterSel))
  val retryLeft = retryCnt < hRetries
  val retryFire = timeoutEvent && retryLeft
  val failFire = timeoutEvent && !retryLeft
  val cleanFire = ackAccept && !lowMask.orR
  val retire = staleFire || cleanFire || failFire
  val ackFire = ackAccept

  // Coordinator outputs. Dispatch is a one-cycle pulse; busy/sel stay stable
  // through the acknowledgement wait so the top can discard stale pending
  // state on abort/retry.
  io.mstStart := dispatchFire
  io.mstBusy := (state === sDispatch && lowMask.orR) || (state === sWaitAck)
  io.mstSel := Mux(state === sDispatch, dispSel, activeSel)
  io.mstCmd := hCmd
  io.l2FlushReq := (state === sL2) && io.l2Active
  io.snoopAddrOut := hSnoopAddr
  io.snoopReq := (state === sSnoop) && !snoopDrop
  io.snoopCnt := snoopCnt

  // -------------------------------------------------------- sequential FSM
  when(startExec) {
    retryCnt := 0.U
    timer := 0.U
    activeSel := 0.U
    remMask := hMask
    snoopDrop := false.B
    state := Mux(needsL2, sL2, Mux(isSnoopCmd, sSnoop, sDispatch))
  }

  when(state === sL2) {
    when(!io.l2Active) {
      // L2 was disabled at run time: no writeback is needed, go on to the
      // participant invalidations.
      state := sDispatch
      timer := 0.U
    }.elsewhen(l2AckFire) {
      state := sDispatch
      timer := 0.U
    }.elsewhen(!l2Timeout) {
      timer := timer + 1.U
    }
  }

  when(dispatchFire) {
    activeSel := dispSel
    remMask := remMask & ~(1.U << dispSel)
    state := sWaitAck
    timer := 0.U
  }

  when(snoopDrop) { snoopDrop := false.B }
  when(state === sSnoop) {
    when(snoopAckFire) {
      state := sDispatch
      timer := 0.U
    }.elsewhen(snoopDrop) {
      // Hold the timer during the request-edge reset cycle.
    }.elsewhen(!snoopTimeout) {
      timer := timer + 1.U
    }
  }

  when(state === sWaitAck) {
    when(ackAccept) {
      when(lowMask.orR) {
        state := sDispatch
        timer := 0.U
      }.otherwise {
        state := sIdle
        timer := 0.U
      }
    }.elsewhen(!ackTimeout) {
      timer := timer + 1.U
    }
  }

  when(ackFire) {
    switch(activeSel) {
      is(0.U) { ackCpCnt := ackCpCnt + 1.U }
      is(1.U) { ackCuCnt := ackCuCnt + 1.U }
      is(2.U) { ackMcuCnt := ackMcuCnt + 1.U }
      is(3.U) { ackDmaCnt := ackDmaCnt + 1.U }
    }
  }

  when(timeoutEvent) {
    timeoutCnt := timeoutCnt + 1.U
    when(retryFire) {
      retryCnt := retryCnt + 1.U
      retryTotal := retryTotal + 1.U
      timer := 0.U
      remMask := hMask
      activeSel := 0.U
      snoopDrop := isSnoopCmd && !needsL2
      state := Mux(needsL2, sL2, Mux(isSnoopCmd, sSnoop, sDispatch))
    }
  }

  when(retire) {
    qHeadPtr := qHeadPtr + 1.U
    headSeq := headSeq + 1.U
    state := sIdle
    timer := 0.U
    retryCnt := 0.U
    remMask := 0.U
    activeSel := 0.U
    completedCnt := completedCnt + 1.U
  }

  // ----------------------------------------------------------- retire data
  when(retire) {
    lastCompSeq := headSeq
    lastCompCmd := hCmd
    lastCompDomain := hDomain
    lastCompStale := staleFire
    lastCompFault := failFire
    lastCompExhausted := failFire
    lastCompAttempts := Mux(staleFire, 0.U, retryCnt)
    lastCompEpoch := hEpoch
    lastRequestEpoch := hEpoch
  }

  when(staleFire) {
    staleCnt := staleCnt + 1.U
  }

  when(cleanFire) {
    epoch := epoch + 1.U
    domainValid(hDomain(1, 0)) := true.B
    domainEpoch(hDomain(1, 0)) := hEpoch
    switch(hCmd) {
      is(CMD_INVALIDATE.U) { invCnt := invCnt + 1.U }
      is(CMD_FLUSH.U) { flushCnt := flushCnt + 1.U }
      is(CMD_FENCE.U) {
        fenceCnt := fenceCnt + 1.U
        fenceAckReg := hFenceSeq
      }
      is(CMD_SNOOP.U) {
        when(io.fabricMode) { snoopCnt := snoopCnt + 1.U }
      }
    }
  }

  // ----------------------------------------------------------- enqueue
  when(enqAccept) {
    qCmd(qTailPtr) := descCmd
    qDomain(qTailPtr) := descDomain
    qEpoch(qTailPtr) := descEpoch
    qMask(qTailPtr) := descMask
    qFenceSeq(qTailPtr) := fenceSeqReg
    qTimeout(qTailPtr) := timeoutReg(15, 0)
    qRetries(qTailPtr) := timeoutReg(19, 16)
    qSnoopAddr(qTailPtr) := io.snoopAddr
    qTailPtr := qTailPtr + 1.U
    tailSeq := tailSeq + 1.U
  }

  when(enqAccept && !retire) {
    qCount := qCount + 1.U
  }.elsewhen(!enqAccept && retire) {
    qCount := qCount - 1.U
  }

  // --------------------------------------------------------- fault latch
  val faultEvents = Cat(0.U(1.W), enqFault) + Cat(0.U(1.W), timeoutEvent)
  when(faultEvents =/= 0.U) { faultCnt := faultCnt + faultEvents }

  when(enqFault) {
    lastFaultCode := enqFaultCode
    lastFaultSeq := tailSeq
    lastFaultMaster := MST_ID_NONE.U
    lastFaultDomain := descDomain
    lastFaultCmd := descCmd
    lastFaultTerminal := true.B
    lastFaultAttempt := 0.U
  }

  when(timeoutEvent) {
    lastFaultCode := Mux(failFire, FAULT_RETRY_EXHAUSTED.U,
      FAULT_ACK_TIMEOUT.U)
    lastFaultSeq := headSeq
    lastFaultMaster := timeoutMaster
    lastFaultDomain := hDomain
    lastFaultCmd := hCmd
    lastFaultTerminal := failFire
    lastFaultAttempt := (retryCnt +& 1.U)(4, 0)
  }

  // ---------------------------------------------------------- host access
  when(io.hostWr) {
    switch(io.hostAddr) {
      is(1.U) {
        ctlEnable := io.hostWdata(0)
        ctlHoldAck := io.hostWdata(1)
        ctlIrqEnable := io.hostWdata(2)
      }
      is(3.U) { descReg := io.hostWdata }
      is(4.U) { timeoutReg := io.hostWdata }
      is(5.U) { fenceSeqReg := io.hostWdata }
      is(23.U) { irqMask := io.hostWdata(1, 0) }
    }
  }

  // W1C clear of pending IRQ bits at [9:8]; new events in the same cycle win.
  val irqClearMask = WireDefault(0.U(2.W))
  when(io.hostWr && io.hostAddr === 23.U) {
    irqClearMask := io.hostWdata(9, 8)
  }
  val irqSetComp = staleFire || cleanFire
  val irqSetFault = enqFault || timeoutEvent
  val irqSetMask = WireDefault(0.U(2.W))
  when(irqSetComp && irqSetFault) { irqSetMask := 3.U }
    .elsewhen(irqSetComp) { irqSetMask := 1.U }
    .elsewhen(irqSetFault) { irqSetMask := 2.U }
  irqPend := (irqPend & ~irqClearMask) | irqSetMask

  val irqOut = ctlIrqEnable && (irqPend & irqMask).orR
  io.irq := irqOut

  // ------------------------------------------------------------- reads
  val activeMasterId = WireDefault(0.U(4.W))
  when(state === sL2) { activeMasterId := MST_ID_L2.U }
  when(state === sSnoop) { activeMasterId := MST_ID_SNOOP.U }
  when(state === sWaitAck) { activeMasterId := activeMasterSel }
  when(state === sDispatch) {
    activeMasterId := (dispSel +& 1.U).pad(4)
  }

  val statusWord = Cat(
    0.U(20.W),
    activeMasterId,
    (state =/= sIdle) && (retryCnt =/= 0.U),
    irqOut,
    irqPend(1),
    irqPend(0),
    ctlHoldAck,
    (state === sIdle) && (qCount === 0.U),
    (state =/= sIdle) || (qCount =/= 0.U),
    ctlEnable
  )

  val lastFaultWord = Cat(
    lastFaultAttempt,
    lastFaultTerminal,
    lastFaultCmd,
    lastFaultDomain,
    lastFaultMaster,
    lastFaultSeq,
    lastFaultCode
  )
  val lastCompWord = Cat(
    0.U(3.W),
    lastCompEpoch,
    lastCompAttempts,
    lastCompExhausted,
    lastCompFault,
    lastCompStale,
    lastCompDomain,
    lastCompCmd,
    lastCompSeq
  )
  val epochWord = Cat(retryTotal, staleCnt, lastRequestEpoch, epoch)
  val queueSeqWord = Cat(0.U(16.W), headSeq, tailSeq)
  val irqWord = Cat(0.U(22.W), irqPend, 0.U(6.W), irqMask)

  io.hostRdata := MuxLookup(io.hostAddr, 0.U(32.W))(Seq(
    0.U -> CAP_VALUE.U(32.W),
    1.U -> Cat(0.U(29.W), ctlIrqEnable, ctlHoldAck, ctlEnable),
    2.U -> 0.U(32.W),
    3.U -> descReg,
    4.U -> timeoutReg,
    5.U -> fenceSeqReg,
    6.U -> fenceAckReg,
    7.U -> statusWord,
    8.U -> qCount.pad(32),
    9.U -> queueSeqWord,
    10.U -> completedCnt,
    11.U -> invCnt,
    12.U -> flushCnt,
    13.U -> fenceCnt,
    14.U -> ackCpCnt,
    15.U -> ackCuCnt,
    16.U -> ackMcuCnt,
    17.U -> ackDmaCnt,
    18.U -> timeoutCnt,
    19.U -> faultCnt,
    20.U -> lastFaultWord,
    21.U -> lastCompWord,
    22.U -> epochWord,
    23.U -> irqWord
  ))
}
