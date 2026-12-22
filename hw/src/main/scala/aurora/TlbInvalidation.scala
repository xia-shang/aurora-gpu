package aurora

import chisel3._
import chisel3.util._

/** Bounded remote/device-TLB invalidation protocol (G4.4 continuation).
  *
  * This is an opt-in, clean-room bounded address-translation invalidation
  * protocol with a host-visible capability/control/doorbell/queue/status/
  * completion/timeout/fault/counter/IRQ window (`DTLB_*` at
  * `0x2100..0x215f`). It is not a PCIe endpoint or a page-request transport;
  * the bounded slice covers host-ordered invalidation requests, a four-entry
  * FIFO, device/client acknowledgement with drain deferral, programmable
  * timeout and retry, stale-epoch suppression, and deterministic completion
  * and interrupt status.
  *
  * Register interface (word indices from `0x2100`):
  *  0 CAP       RO capability/geometry word (`CAP_VALUE`)
  *  1 CTL       RW bit0 enable, bit1 hold/defer device ack, bit2 IRQ enable
  *  2 DOORBELL  W1P bit0 enqueue the current descriptor
  *  3 TAGS      RW [1:0] scope (0 global, 1 VMID, 2 ASID, 3 VA-range),
  *                 [10:2] ASID, [18:11] VMID; [31:19] must be zero
  *  4 VA_LO     RW descriptor VA[31:0]
  *  5 VA_HI     RW descriptor VA[63:32]
  *  6 RANGE     RW [7:0] pages (1..64), [31:8] must be zero (VA scope)
  *  7 TIMEOUT   RW [15:0] timeout cycles (0 -> 1), [19:16] max retries
  *  8 STATUS    RO [0] enabled, [1] busy, [2] idle/empty, [3] hold,
  *                 [4] completion IRQ pending, [5] fault IRQ pending,
  *                 [6] IRQ asserted, [7] retrying
  *  9 QUEUE_COUNT RO pending descriptors (0..4)
  * 10 QUEUE_TAIL  RO next enqueue sequence number
  * 11 QUEUE_ACK   RO completed sequence number
  * 12 COMPLETED   RO descriptors retired (clean, stale or faulted)
  * 13 FLUSH_ALL   RO clean global invalidations applied
  * 14 FLUSH_ASID  RO clean ASID invalidations applied
  * 15 FLUSH_VMID  RO clean VMID invalidations applied
  * 16 FLUSH_VA    RO clean VA-range invalidations applied
  * 17 TIMEOUTS    RO timeout events observed
  * 18 DEFERRALS   RO active cycles waiting for drain/ack
  * 19 FAULTS      RO fault events (rejects, timeouts, exhausted retries)
  * 20 LAST_FAULT  RO [7:0] code, [15:8] seq, [17:16] scope,
  *                   bit18 terminal, [23:19] reserved, [31:24] attempt
  * 21 LAST_COMPLETION RO [7:0] seq, [9:8] scope, bit10 stale,
  *                   bit11 faulted, bit12 retries exhausted,
  *                   [16:13] retries used, [23:17] reserved,
  *                   [31:24] epoch at completion
  * 22 EPOCH       RO [7:0] current epoch, [15:8] last completion epoch,
  *                   [23:16] stale completions, [31:24] total retries
  * 23 IRQ         RW [1:0] mask (bit0 completion, bit1 fault),
  *                   W1C [9:8] clear pending; read pending at [9:8]
  *
  * Invalidation broadcast outputs are one-cycle pulses emitted for the active
  * descriptor when the local drain is idle. `localAck` is the consolidated
  * device/client acknowledgement from the top-level wiring. `holdAck` in CTL
  * withholds acknowledgement progression so a deterministic timeout/retry can
  * be exercised (it models a device that has not acknowledged yet).
  */
object TlbInvalidation {
  val QUEUE_DEPTH = 4
  val MAX_VA_PAGES = 64

  val SCOPE_GLOBAL = 0
  val SCOPE_VMID = 1
  val SCOPE_ASID = 2
  val SCOPE_VA = 3

  val FAULT_NONE = 0
  /** Malformed descriptor (reserved bits, unaligned/overflowing VA range). */
  val FAULT_BAD_DESC = 1
  /** Doorbell written while CTL.enable is clear. */
  val FAULT_DISABLED = 2
  /** Doorbell rejected because the four-entry queue is full. */
  val FAULT_QUEUE_FULL = 3
  /** Client/drain acknowledgement timeout; retry scheduled if budget remains. */
  val FAULT_ACK_TIMEOUT = 4
  /** Descriptor retired after its retry budget was exhausted. */
  val FAULT_RETRY_EXHAUSTED = 5

  val CAP_PRESENT = 0x001
  val CAP_QUEUE = 0x002
  val CAP_RETRY = 0x004
  val CAP_STALE = 0x008
  val CAP_IRQ = 0x010
  val CAP_VA_RANGE = 0x020
  val CAP_VERSION = 1

  val CAP_VALUE: BigInt =
    (CAP_PRESENT | CAP_QUEUE | CAP_RETRY | CAP_STALE | CAP_IRQ |
      CAP_VA_RANGE) |
      (QUEUE_DEPTH.toLong << 8) |
      (MAX_VA_PAGES.toLong << 16) |
      (CAP_VERSION.toLong << 24)
}

class TlbInvalidation(c: AuroraConfig) extends Module {
  import TlbInvalidation._
  import MMU._

  require(c.addrBits == PA_BITS,
    s"TlbInvalidation requires addrBits=$PA_BITS")

  val io = IO(new Bundle {
    /** Host register write/read interface (window-local word index). */
    val hostWr = Input(Bool())
    val hostAddr = Input(UInt(5.W))
    val hostWdata = Input(UInt(32.W))
    val hostRdata = Output(UInt(32.W))
    /** One-cycle invalidation broadcasts to every connected engine/device. */
    val invAll = Output(Bool())
    val invAsid = Output(Bool())
    val invAsidVal = Output(UInt(ASID_BITS.W))
    val invVmid = Output(Bool())
    val invVmidVal = Output(UInt(8.W))
    val invVa = Output(Bool())
    val invVaVal = Output(UInt(64.W))
    val invVaPages = Output(UInt(8.W))
    val invVaAsid = Output(UInt(ASID_BITS.W))
    val invVaVmid = Output(UInt(8.W))
    /** Local drain busy (e.g. shared hierarchy shootdown in progress). */
    val localBusy = Input(Bool())
    /** Consolidated one-cycle client/device acknowledgement. */
    val localAck = Input(Bool())
    /** Queue or active invalidation busy (used to serialize other services). */
    val busy = Output(Bool())
    /** Level interrupt output (gated by CTL.irqEnable and IRQ mask). */
    val irq = Output(Bool())
  })

  // ------------------------------------------------------------- controls
  val ctlEnable = RegInit(false.B)
  val ctlHoldAck = RegInit(false.B)
  val ctlIrqEnable = RegInit(false.B)
  val tagsReg = RegInit(0.U(32.W))
  val vaLoReg = RegInit(0.U(32.W))
  val vaHiReg = RegInit(0.U(32.W))
  val rangeReg = RegInit(0.U(32.W))
  val timeoutReg = RegInit(0.U(32.W))
  val irqMask = RegInit(0.U(2.W))
  val irqPend = RegInit(0.U(2.W))

  // --------------------------------------------------------------- queue
  val qScope = Reg(Vec(QUEUE_DEPTH, UInt(2.W)))
  val qAsid = Reg(Vec(QUEUE_DEPTH, UInt(ASID_BITS.W)))
  val qVmid = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val qVa = Reg(Vec(QUEUE_DEPTH, UInt(64.W)))
  val qPages = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))
  val qTimeout = Reg(Vec(QUEUE_DEPTH, UInt(16.W)))
  val qRetries = Reg(Vec(QUEUE_DEPTH, UInt(4.W)))
  val qGlobalEpoch = Reg(Vec(QUEUE_DEPTH, UInt(8.W)))

  val qHeadPtr = RegInit(0.U(2.W))
  val qTailPtr = RegInit(0.U(2.W))
  val qCount = RegInit(0.U(3.W))
  val tailSeq = RegInit(0.U(8.W))
  val headSeq = RegInit(0.U(8.W))

  // ------------------------------------------------------------- evidence
  val completedCnt = RegInit(0.U(32.W))
  val flushAllCnt = RegInit(0.U(32.W))
  val flushAsidCnt = RegInit(0.U(32.W))
  val flushVmidCnt = RegInit(0.U(32.W))
  val flushVaCnt = RegInit(0.U(32.W))
  val timeoutCnt = RegInit(0.U(32.W))
  val deferralCnt = RegInit(0.U(32.W))
  val faultCnt = RegInit(0.U(32.W))
  val staleCnt = RegInit(0.U(8.W))
  val retryTotal = RegInit(0.U(8.W))
  val epoch = RegInit(0.U(8.W))
  val globalEpoch = RegInit(0.U(8.W))
  val lastCompletionEpoch = RegInit(0.U(8.W))

  val lastFaultCode = RegInit(0.U(8.W))
  val lastFaultSeq = RegInit(0.U(8.W))
  val lastFaultScope = RegInit(0.U(2.W))
  val lastFaultTerminal = RegInit(false.B)
  val lastFaultAttempts = RegInit(0.U(8.W))

  val lastCompSeq = RegInit(0.U(8.W))
  val lastCompScope = RegInit(0.U(2.W))
  val lastCompStale = RegInit(false.B)
  val lastCompFault = RegInit(false.B)
  val lastCompExhausted = RegInit(false.B)
  val lastCompAttempts = RegInit(0.U(4.W))
  val lastCompEpoch = RegInit(0.U(8.W))

  // ------------------------------------------------------------- FSM state
  val sIdle :: sDispatch :: sWaitAck :: Nil = Enum(3)
  val state = RegInit(sIdle)
  val timer = RegInit(0.U(16.W))
  val retryCnt = RegInit(0.U(4.W))

  // ------------------------------------------------------ descriptor view
  val descScope = tagsReg(1, 0)
  val descAsid = tagsReg(10, 2)
  val descVmid = tagsReg(18, 11)
  val descVa = Cat(vaHiReg, vaLoReg)
  val descPages = rangeReg(7, 0)
  val descTimeoutRaw = timeoutReg(15, 0)
  val descMaxRetries = timeoutReg(19, 16)
  val tagsReservedOk = tagsReg(31, 19) === 0.U
  val rangeReservedOk = rangeReg(31, 8) === 0.U
  val vaAligned = descVa(11, 0) === 0.U
  val vaCanonicalLow = descVa(63, 39) === 0.U
  val pagesOk = (descPages >= 1.U) && (descPages <= MAX_VA_PAGES.U)
  // Page index plus page count must stay inside the 39-bit Sv39 VA space
  // (2^27 4 KiB pages). Computed in 28 bits so the end can equal 2^27.
  val vaEndOk = ((Cat(0.U(1.W), descVa(38, 12)) +
    Cat(0.U(20.W), descPages)) <= ((BigInt(1) << 27).U(28.W)))
  val vaDescOk = vaAligned && vaCanonicalLow && pagesOk && rangeReservedOk &&
    vaEndOk
  val descValid = tagsReservedOk &&
    Mux(descScope === SCOPE_VA.U, vaDescOk, true.B)

  // Head descriptor fields (stable while active; popped only on retire).
  val hScope = qScope(qHeadPtr)
  val hAsid = qAsid(qHeadPtr)
  val hVmid = qVmid(qHeadPtr)
  val hVa = qVa(qHeadPtr)
  val hPages = qPages(qHeadPtr)
  val hTimeoutRaw = qTimeout(qHeadPtr)
  val hMaxRetries = qRetries(qHeadPtr)
  val hGlobalEpoch = qGlobalEpoch(qHeadPtr)
  val headAvail = qCount =/= 0.U
  val headStale = headAvail && (hScope =/= SCOPE_GLOBAL.U) &&
    (hGlobalEpoch =/= globalEpoch)
  val effTimeout = Mux(hTimeoutRaw === 0.U, 1.U(16.W), hTimeoutRaw)

  // ------------------------------------------------ combinational events
  val doorbellWrite = io.hostWr && io.hostAddr === 2.U && io.hostWdata(0)
  val enqAccept = doorbellWrite && ctlEnable && descValid &&
    (qCount < QUEUE_DEPTH.U)
  val enqFault = doorbellWrite && !enqAccept
  val enqFaultCode = Mux(!ctlEnable, FAULT_DISABLED.U,
    Mux(!descValid, FAULT_BAD_DESC.U, FAULT_QUEUE_FULL.U))

  val staleFire = (state === sIdle) && headStale
  val startDispatch = (state === sIdle) && headAvail && !headStale
  val invPulse = (state === sDispatch) && headAvail && !io.localBusy
  val cleanFire = (state === sWaitAck) && headAvail && io.localAck &&
    !ctlHoldAck
  // Timeout is evaluated after an ack chance in sWaitAck and while draining
  // in sDispatch. effTimeout is at least 1.
  val waitExpired = (timer + 1.U) >= effTimeout
  val waitTimeout = (state === sWaitAck) && !cleanFire && waitExpired
  val dispTimeout = (state === sDispatch) && io.localBusy && waitExpired
  val timeoutEvent = waitTimeout || dispTimeout
  val retryLeft = retryCnt < hMaxRetries
  val retryFire = timeoutEvent && retryLeft
  val failFire = timeoutEvent && !retryLeft
  val retire = staleFire || cleanFire || failFire

  // One-cycle invalidation broadcast pulses for the active descriptor.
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

  // -------------------------------------------------------- sequential FSM
  when(startDispatch) {
    state := sDispatch
    timer := 0.U
    retryCnt := 0.U
  }

  when(state === sDispatch && !io.localBusy) {
    // invPulse was emitted this cycle; wait for the client/device ack.
    state := sWaitAck
    timer := 0.U
  }

  when(state === sDispatch && io.localBusy) {
    deferralCnt := deferralCnt + 1.U
    when(!dispTimeout) { timer := timer + 1.U }
  }

  when(state === sWaitAck) {
    when(!cleanFire) {
      deferralCnt := deferralCnt + 1.U
      when(!waitTimeout) { timer := timer + 1.U }
    }
  }

  when(timeoutEvent) {
    timeoutCnt := timeoutCnt + 1.U
    when(retryFire) {
      retryCnt := retryCnt + 1.U
      retryTotal := retryTotal + 1.U
      timer := 0.U
      state := sDispatch
    }
  }

  when(retire) {
    qHeadPtr := qHeadPtr + 1.U
    headSeq := headSeq + 1.U
    state := sIdle
    timer := 0.U
    retryCnt := 0.U
  }

  // ----------------------------------------------------------- retire data
  when(retire) {
    completedCnt := completedCnt + 1.U
    lastCompSeq := headSeq
    lastCompScope := hScope
    lastCompStale := staleFire
    lastCompFault := failFire
    lastCompExhausted := failFire
    lastCompAttempts := Mux(staleFire, 0.U, retryCnt)
    lastCompEpoch := Mux(cleanFire, epoch + 1.U, epoch)
  }

  when(staleFire) {
    staleCnt := staleCnt + 1.U
    lastCompletionEpoch := epoch
  }

  when(cleanFire) {
    epoch := epoch + 1.U
    lastCompletionEpoch := epoch + 1.U
    when(hScope === SCOPE_GLOBAL.U) {
      globalEpoch := globalEpoch + 1.U
      flushAllCnt := flushAllCnt + 1.U
    }.elsewhen(hScope === SCOPE_VMID.U) {
      flushVmidCnt := flushVmidCnt + 1.U
    }.elsewhen(hScope === SCOPE_ASID.U) {
      flushAsidCnt := flushAsidCnt + 1.U
    }.otherwise {
      flushVaCnt := flushVaCnt + 1.U
    }
  }

  // ----------------------------------------------------------- enqueue
  when(enqAccept) {
    qScope(qTailPtr) := descScope
    qAsid(qTailPtr) := descAsid
    qVmid(qTailPtr) := descVmid
    qVa(qTailPtr) := descVa
    qPages(qTailPtr) := descPages
    qTimeout(qTailPtr) := descTimeoutRaw
    qRetries(qTailPtr) := descMaxRetries
    qGlobalEpoch(qTailPtr) := globalEpoch
    qTailPtr := qTailPtr + 1.U
    tailSeq := tailSeq + 1.U
  }

  when(enqAccept && !retire) {
    qCount := qCount + 1.U
  }.elsewhen(!enqAccept && retire) {
    qCount := qCount - 1.U
  }

  // --------------------------------------------------------- fault latch
  val faultEvents = Wire(UInt(2.W))
  faultEvents := Cat(0.U(1.W), enqFault) + Cat(0.U(1.W), timeoutEvent)
  when(faultEvents =/= 0.U) { faultCnt := faultCnt + faultEvents }

  when(enqFault) {
    lastFaultCode := enqFaultCode
    lastFaultSeq := tailSeq
    lastFaultScope := descScope
    lastFaultTerminal := true.B
    lastFaultAttempts := 0.U
  }

  when(timeoutEvent) {
    lastFaultCode := Mux(failFire, FAULT_RETRY_EXHAUSTED.U,
      FAULT_ACK_TIMEOUT.U)
    lastFaultSeq := headSeq
    lastFaultScope := hScope
    lastFaultTerminal := failFire
    lastFaultAttempts := (retryCnt + 1.U).pad(8)
  }

  // ----------------------------------------------------------- host access
  when(io.hostWr) {
    switch(io.hostAddr) {
      is(1.U) {
        ctlEnable := io.hostWdata(0)
        ctlHoldAck := io.hostWdata(1)
        ctlIrqEnable := io.hostWdata(2)
      }
      is(3.U) { tagsReg := io.hostWdata }
      is(4.U) { vaLoReg := io.hostWdata }
      is(5.U) { vaHiReg := io.hostWdata }
      is(6.U) { rangeReg := io.hostWdata }
      is(7.U) { timeoutReg := io.hostWdata }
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

  io.irq := ctlIrqEnable && (irqPend & irqMask).orR
  io.busy := (state =/= sIdle) || (qCount =/= 0.U)

  // ------------------------------------------------------------- reads
  val statusWord = Cat(
    0.U(24.W),
    (state =/= sIdle) && retryCnt =/= 0.U,
    io.irq,
    irqPend(1),
    irqPend(0),
    ctlHoldAck,
    (state === sIdle) && (qCount === 0.U),
    (state =/= sIdle) || (qCount =/= 0.U),
    ctlEnable
  )
  val lastFaultWord = Cat(
    lastFaultAttempts,
    0.U(5.W),
    lastFaultTerminal,
    lastFaultScope,
    lastFaultSeq,
    lastFaultCode
  )
  val lastCompWord = Cat(
    lastCompEpoch,
    0.U(7.W),
    lastCompAttempts,
    lastCompExhausted,
    lastCompFault,
    lastCompStale,
    lastCompScope,
    lastCompSeq
  )
  val epochWord = Cat(retryTotal, staleCnt, lastCompletionEpoch, epoch)
  val irqWord = Cat(0.U(22.W), irqPend, 0.U(6.W), irqMask)

  io.hostRdata := MuxLookup(io.hostAddr, 0.U(32.W))(Seq(
    0.U -> CAP_VALUE.U(32.W),
    1.U -> Cat(0.U(29.W), ctlIrqEnable, ctlHoldAck, ctlEnable),
    2.U -> 0.U(32.W),
    3.U -> tagsReg,
    4.U -> vaLoReg,
    5.U -> vaHiReg,
    6.U -> rangeReg,
    7.U -> timeoutReg,
    8.U -> statusWord,
    9.U -> qCount.pad(32),
    10.U -> tailSeq.pad(32),
    11.U -> headSeq.pad(32),
    12.U -> completedCnt,
    13.U -> flushAllCnt,
    14.U -> flushAsidCnt,
    15.U -> flushVmidCnt,
    16.U -> flushVaCnt,
    17.U -> timeoutCnt,
    18.U -> deferralCnt,
    19.U -> faultCnt,
    20.U -> lastFaultWord,
    21.U -> lastCompWord,
    22.U -> epochWord,
    23.U -> irqWord
  ))
}
