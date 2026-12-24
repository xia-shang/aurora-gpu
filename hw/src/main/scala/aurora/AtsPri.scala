package aurora

import chisel3._
import chisel3.util._

/** Response record emitted for a completed PRG page-request descriptor.
  *
  * `responseCode` is 0 for a clean response and 2 for a terminal
  * timeout/retry-exhaustion response failure. The response is only offered
  * while `prgValid` is high; a consumer accepts it with `prgReady` unless the
  * service is held by `CTL.hold`.
  */
class AtsPriPrgResp extends Bundle {
  val seq = UInt(8.W)
  val asid = UInt(MMU.ASID_BITS.W)
  val vmid = UInt(8.W)
  val va = UInt(64.W)
  val pages = UInt(8.W)
  val access = UInt(3.W)
  val perm = UInt(4.W)
  val responseCode = UInt(2.W)
  /** Batch-15 residual PRG translation result (zero when translation is off). */
  val paddr = UInt(MMU.PA_BITS.W)
  val faultCode = UInt(8.W)
  val pagesDone = UInt(8.W)
}

/** Bounded opt-in ATS/PRI-style page-request and invalidation service (G4.4.4c).
  *
  * This is a clean-room bounded local service, not a PCIe endpoint/TLP
  * transport or a real host IOMMU. It accepts PRG page-request descriptors and
  * PRGI page-request-group invalidation descriptors through a host MMIO
  * window (`ATSPRI_*`, `0x28c4..0x28ff`, 15 words), validates ASID/VMID/VA/
  * permission/access/form/scope fields, maintains a four-entry FIFO with
  * explicit backpressure/capacity evidence, emits ordered PRG responses, and
  * emits PRGI invalidation broadcasts coordinated with the SharedMmu,
  * TlbInvalidation and graphics/device-IOMMU flush paths.
  *
  * The service is elaborated only in the opt-in `atsPri` profile (which
  * requires the shared MMU and device-TLB invalidation hierarchy). Default
  * builds instantiate nothing and the window reads zero / ignores writes.
  *
  * Register layout (word indices from `0x28c4`):
  *  0 CAP             RO capability/geometry (`CAP_VALUE`)
  *  1 CTL             RW bit0 enable, bit1 hold response/ack, bit2 IRQ enable
  *  2 DOORBELL        W1P bit0 enqueue the current descriptor
  *  3 DESC            RW [1:0] opcode (0 PRG, 1 PRGI; 2/3 unsupported),
  *                       [4:2] access (0 read, 1 write, 2 exec; 3..7
  *                       unsupported), [8:5] perm (R,W,X,U), [10:9] form
  *                       (0 bounded PRG/PRGI; 1..3 unsupported), [12:11]
  *                       scope (PRGI: 0 global, 1 VMID, 2 ASID, 3 VA-range;
  *                       PRG requires 0), [21:13] ASID, [29:22] VMID,
  *                       bit30 user, bit31 reserved zero
  *  4 VA_LO           RW descriptor VA[31:0]
  *  5 VA_HI           RW descriptor VA[63:32]
  *  6 RANGE_TIMEOUT   RW [7:0] pages (1..64 for VA/PRG), [23:8] timeout
  *                       cycles (0 behaves as 1), [27:24] max retries,
  *                       [31:28] reserved zero
  *  7 STATUS          RO [0] enabled, [1] busy, [2] idle/empty, [3] hold,
  *                       [4] completion IRQ pending, [5] fault IRQ pending,
  *                       [6] IRQ asserted, [7] retrying, [11:8] state
  *                       (0 idle, 1 PRG response, 2 invalidation dispatch,
  *                       3 invalidation wait-ack)
  *  8 QUEUE           RO [7:0] pending count (0..4), [15:8] tail seq,
  *                       [23:16] completed/head seq, [31:24] peak occupancy
  *  9 COMPLETED       RO retired descriptors (clean, stale or faulted)
  * 10 COUNTERS        RO [7:0] clean PRG responses, [15:8] clean PRGI
  *                       invalidations, [23:16] timeout events, [31:24]
  *                       retries issued (8-bit wrapping)
  * 11 EVENTS          RO [7:0] fault events (rejects + timeout events),
  *                       [15:8] enqueue rejects, [23:16] backpressure wait
  *                       cycles, [31:24] stale completions (8-bit wrapping)
  * 12 LAST_COMPLETION RO [7:0] seq, [9:8] opcode, [11:10] scope,
  *                       [13:12] response code, bit14 stale, bit15 faulted,
  *                       bit16 retry exhausted, [20:17] retries used,
  *                       [23:21] reserved, [31:24] epoch at completion
  * 13 LAST_FAULT      RO [7:0] code, [15:8] seq, [17:16] opcode,
  *                       [19:18] scope, bit20 terminal, [23:21] reserved,
  *                       [31:24] attempt
  * 14 IRQ             RW [1:0] mask (bit0 completion, bit1 fault), W1C
  *                       [9:8] clear pending; read pending at [9:8]
  *
  * Validation priority at the doorbell: disabled -> unsupported form ->
  * unsupported opcode -> unsupported access -> malformed descriptor/range ->
  * bad permission -> privilege mismatch -> access not permitted -> queue
  * full. A rejected doorbell never consumes a queue slot or sequence number.
  */
object AtsPri {
  val QUEUE_DEPTH = 4
  val MAX_VA_PAGES = 64

  val OP_PRG = 0
  val OP_PRGI = 1

  val ACCESS_READ = 0
  val ACCESS_WRITE = 1
  val ACCESS_EXEC = 2

  val FORM_BOUNDED = 0

  val SCOPE_GLOBAL = 0
  val SCOPE_VMID = 1
  val SCOPE_ASID = 2
  val SCOPE_VA = 3

  val RESP_SUCCESS = 0
  val RESP_FAILURE = 2
  /** PRG translation response failure (Batch-15 residual extension). */
  val RESP_TRANSLATE_FAULT = 1

  val FAULT_NONE = 0
  /** Reserved bits, PRG scope, unaligned/noncanonical/overflowing VA range. */
  val FAULT_BAD_DESC = 1
  /** Doorbell written while CTL.enable is clear. */
  val FAULT_DISABLED = 2
  /** Doorbell rejected because the four-entry queue is full. */
  val FAULT_QUEUE_FULL = 3
  /** Unsupported request/response form encoding. */
  val FAULT_UNSUPPORTED_FORM = 4
  /** Unsupported opcode (not PRG/PRGI). */
  val FAULT_UNSUPPORTED_OPCODE = 5
  /** Unsupported access encoding (not read/write/exec). */
  val FAULT_UNSUPPORTED_ACCESS = 6
  /** Empty permission set or W without R. */
  val FAULT_BAD_PERMISSION = 7
  /** Request privilege does not match the permission U bit. */
  val FAULT_PRIVILEGE = 8
  /** Requested access is not allowed by the permission bits. */
  val FAULT_PERMISSION = 9
  /** Response or invalidation acknowledgement wait timeout (retryable). */
  val FAULT_ACK_TIMEOUT = 10
  /** Descriptor retired after its retry budget was exhausted. */
  val FAULT_RETRY_EXHAUSTED = 11
  /** Active descriptor aborted by the opt-in VAIOM mu transport extension. */
  val FAULT_ABORTED = 12
  /** Bounded PRG translation failed (detailed code in the PRG response). */
  val FAULT_TRANSLATION = 13
  /** PRG translation requested with an unsupported nested/stage-2 profile. */
  val FAULT_XLATE_UNSUPPORTED = 14

  val RESP_ABORTED = 3
  val CAP_TRANSPORT = 0x800
  val CAP_RESPONSE_QUEUE = 0x1000
  val CAP_ABORT = 0x2000
  val CAP_PRESENT = 0x001
  val CAP_PRG = 0x002
  val CAP_PRGI = 0x004
  val CAP_RETRY = 0x008
  val CAP_TIMEOUT = 0x010
  val CAP_STALE = 0x020
  val CAP_IRQ = 0x040
  val CAP_FLUSH = 0x080
  val CAP_VERSION = 1

  val CAP_VALUE: BigInt =
    (CAP_PRESENT | CAP_PRG | CAP_PRGI | CAP_RETRY | CAP_TIMEOUT |
      CAP_STALE | CAP_IRQ | CAP_FLUSH) |
      (QUEUE_DEPTH.toLong << 8) |
      (MAX_VA_PAGES.toLong << 16) |
      (CAP_VERSION.toLong << 24)
}

/** Request/response sideband used by the opt-in AtsPriVai PRG translation
  * extension (wired to the shared GPU MMU hierarchy when `vaiommu`). */
class AtsPriXlateReq extends Bundle {
  val va = UInt(64.W)
  val write = Bool()
  val exec = Bool()
  val user = Bool()
  val satp = UInt(64.W)
  val sum = Bool()
  val mxr = Bool()
  val vmid = UInt(8.W)
  val context = UInt(8.W)
  val engine = UInt(2.W)
}

class AtsPriXlateResp extends Bundle {
  val paddr = UInt(MMU.PA_BITS.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
}

/** Shared structural port type for the base and VAIOM mu extended ATS/PRI
  * service modules. Both expose the same 15-word host window and response /
  * invalidation handshake signals. */
class AtsPriIo(c: AuroraConfig) extends Bundle {
    /** Host register write/read interface (window-local word index). */
    val hostWr = Input(Bool())
    val hostAddr = Input(UInt(5.W))
    val hostWdata = Input(UInt(32.W))
    val hostRdata = Output(UInt(32.W))
    /** Ordered PRG response output to the local requester model. */
    val prgValid = Output(Bool())
    val prgReady = Input(Bool())
    val prgBits = Output(new AtsPriPrgResp)
    /** Batch-15 residual opt-in PRG page-request translation handshake. */
    val xlateReqValid = Output(Bool())
    val xlateReqReady = Input(Bool())
    val xlateReqBits = Output(new AtsPriXlateReq)
    val xlateRespValid = Input(Bool())
    val xlateRespReady = Output(Bool())
    val xlateRespBits = Input(new AtsPriXlateResp)
    /** Vaiommu host configuration latched for PRG translation. */
    val vaiSatp1 = Input(UInt(64.W))
    val vaiCtl = Input(UInt(10.W))
    /** One-cycle PRGI invalidation broadcasts into the existing flush paths. */
    val invAll = Output(Bool())
    val invAsid = Output(Bool())
    val invAsidVal = Output(UInt(MMU.ASID_BITS.W))
    val invVmid = Output(Bool())
    val invVmidVal = Output(UInt(8.W))
    val invVa = Output(Bool())
    val invVaVal = Output(UInt(64.W))
    val invVaPages = Output(UInt(8.W))
    val invVaAsid = Output(UInt(MMU.ASID_BITS.W))
    val invVaVmid = Output(UInt(8.W))
    /** Shared-hierarchy drain busy (e.g. a pending SharedMmu shootdown). */
    val invBusy = Input(Bool())
    /** Consolidated flush acknowledgement for the current PRGI broadcast. */
    val invAck = Input(Bool())
    /** Another invalidation owner (TlbInvalidation) has priority to start. */
    val startBlock = Input(Bool())
    /** True while a PRGI invalidation owns the shared flush hierarchy. */
    val invActive = Output(Bool())
    /** Queue/active busy for top-level coordination/evidence. */
    val busy = Output(Bool())
    /** Level interrupt output (gated by CTL.irqEnable and IRQ mask). */
    val irq = Output(Bool())
}

trait AtsPriIoProvider { val io: AtsPriIo }

class AtsPri(c: AuroraConfig) extends Module with AtsPriIoProvider {
  import AtsPri._

  require(c.addrBits == MMU.PA_BITS, s"AtsPri requires addrBits=${MMU.PA_BITS}")
  require(c.atsPri, "AtsPri requires atsPri=true")

  val io = IO(new AtsPriIo(c))

  // ------------------------------------------------------------- controls
  val ctlEnable = RegInit(false.B)
  val ctlHold = RegInit(false.B)
  val ctlIrqEnable = RegInit(false.B)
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

  val qHeadPtr = RegInit(0.U(2.W))
  val qTailPtr = RegInit(0.U(2.W))
  val qCount = RegInit(0.U(3.W))
  val tailSeq = RegInit(0.U(8.W))
  val headSeq = RegInit(0.U(8.W))
  val peakCnt = RegInit(0.U(8.W))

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
  val sIdle :: sPrgResp :: sInvDispatch :: sInvWait :: Nil = Enum(4)
  val state = RegInit(sIdle)
  val timer = RegInit(0.U(16.W))
  val retryCnt = RegInit(0.U(4.W))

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
  val needsVa = (descOpcode === OP_PRG.U) ||
    (descScope === SCOPE_VA.U)
  val scopeOk = (descOpcode =/= OP_PRG.U) ||
    (descScope === SCOPE_GLOBAL.U)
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
  val descValid = descFaultCode === FAULT_NONE.U

  // Head descriptor fields (stable while active; popped only on retire).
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
    Mux(!descValid, descFaultCode, FAULT_QUEUE_FULL.U))

  val staleFire = (state === sIdle) && headAvail && headStale
  val startPrg = (state === sIdle) && headAvail && !headStale &&
    (hOpcode === OP_PRG.U)
  val startInv = (state === sIdle) && headAvail && !headStale &&
    (hOpcode === OP_PRGI.U) && !io.startBlock
  val startBlocked = (state === sIdle) && headAvail && !headStale &&
    (hOpcode === OP_PRGI.U) && io.startBlock

  val prgClean = (state === sPrgResp) && headAvail && io.prgReady &&
    !ctlHold
  val invPulse = (state === sInvDispatch) && headAvail && !io.invBusy
  val invClean = (state === sInvWait) && headAvail && io.invAck && !ctlHold
  val waitExpired = (timer + 1.U) >= effTimeout
  val prgTimeout = (state === sPrgResp) && headAvail && !prgClean &&
    waitExpired
  val invTimeout = ((state === sInvDispatch) && headAvail && io.invBusy &&
    waitExpired) || ((state === sInvWait) && headAvail && !invClean &&
    waitExpired)
  val timeoutEvent = prgTimeout || invTimeout
  val retryLeft = retryCnt < hMaxRetries
  val retryFire = timeoutEvent && retryLeft
  val failFire = timeoutEvent && !retryLeft
  val cleanFire = prgClean || invClean
  val retire = staleFire || cleanFire || failFire

  // PRG response output (ordered, head-only).
  io.prgValid := (state === sPrgResp) && headAvail
  io.prgBits.seq := headSeq
  io.prgBits.asid := hAsid
  io.prgBits.vmid := hVmid
  io.prgBits.va := hVa
  io.prgBits.pages := hPages
  io.prgBits.access := hAccess
  io.prgBits.perm := hPerm
  io.prgBits.responseCode := Mux(failFire, RESP_FAILURE.U, RESP_SUCCESS.U)
  io.prgBits.paddr := 0.U
  io.prgBits.faultCode := 0.U
  io.prgBits.pagesDone := 0.U
  io.xlateReqValid := false.B
  io.xlateReqBits := 0.U.asTypeOf(new AtsPriXlateReq)
  io.xlateRespReady := false.B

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
  io.busy := (state =/= sIdle) || (qCount =/= 0.U)

  // -------------------------------------------------------- sequential FSM
  when(startPrg) {
    state := sPrgResp
    timer := 0.U
    retryCnt := 0.U
  }
  when(startInv) {
    state := sInvDispatch
    timer := 0.U
    retryCnt := 0.U
  }
  when(state === sInvDispatch && headAvail && !io.invBusy) {
    state := sInvWait
    timer := 0.U
  }

  // Backpressure evidence and timeout timers while waiting.
  when(state === sPrgResp && headAvail) {
    when(!prgClean) {
      backpressureCnt := backpressureCnt + 1.U
      when(!prgTimeout) { timer := timer + 1.U }
    }
  }
  when(state === sInvDispatch && headAvail && io.invBusy) {
    backpressureCnt := backpressureCnt + 1.U
    when(!invTimeout) { timer := timer + 1.U }
  }
  when(state === sInvWait && headAvail) {
    when(!invClean) {
      backpressureCnt := backpressureCnt + 1.U
      when(!invTimeout) { timer := timer + 1.U }
    }
  }
  when(startBlocked) {
    backpressureCnt := backpressureCnt + 1.U
  }

  when(timeoutEvent) {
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
  }

  // ----------------------------------------------------------- retire data
  when(retire) {
    completedCnt := completedCnt + 1.U
    lastCompSeq := headSeq
    lastCompOpcode := hOpcode
    lastCompScope := hScope
    lastCompResponse := Mux(failFire, RESP_FAILURE.U, RESP_SUCCESS.U)
    lastCompStale := staleFire
    lastCompFault := failFire
    lastCompExhausted := failFire
    lastCompRetries := Mux(staleFire, 0.U, retryCnt)
    lastCompEpoch := Mux(cleanFire, epoch + 1.U, epoch)
  }

  when(staleFire) {
    staleCnt := staleCnt + 1.U
  }
  when(cleanFire) {
    epoch := epoch + 1.U
    when(prgClean) {
      prgOkCnt := prgOkCnt + 1.U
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
  val faultEvents = Wire(UInt(2.W))
  faultEvents := Cat(0.U(1.W), enqFault) + Cat(0.U(1.W), timeoutEvent)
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

  // ----------------------------------------------------------- host access
  when(io.hostWr) {
    switch(io.hostAddr) {
      is(1.U) {
        ctlEnable := io.hostWdata(0)
        ctlHold := io.hostWdata(1)
        ctlIrqEnable := io.hostWdata(2)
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
  val irqSetFault = enqFault || timeoutEvent
  val irqSetMask = WireDefault(0.U(2.W))
  when(irqSetComp && irqSetFault) { irqSetMask := 3.U }
    .elsewhen(irqSetComp) { irqSetMask := 1.U }
    .elsewhen(irqSetFault) { irqSetMask := 2.U }
  irqPend := (irqPend & ~irqClearMask) | irqSetMask

  io.irq := ctlIrqEnable && (irqPend & irqMask).orR

  // ------------------------------------------------------------- reads
  val stateBits = Mux(state === sIdle, 0.U(4.W),
    Mux(state === sPrgResp, 1.U(4.W),
      Mux(state === sInvDispatch, 2.U(4.W), 3.U(4.W))))
  val statusWord = Cat(
    0.U(20.W),
    stateBits,
    (state =/= sIdle) && retryCnt =/= 0.U,
    io.irq,
    irqPend(1),
    irqPend(0),
    ctlHold,
    (state === sIdle) && (qCount === 0.U),
    (state =/= sIdle) || (qCount =/= 0.U),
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
    0.U -> CAP_VALUE.U(32.W),
    1.U -> Cat(0.U(29.W), ctlIrqEnable, ctlHold, ctlEnable),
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
