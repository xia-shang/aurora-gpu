package aurora

import chisel3._
import chisel3.util._

/** A2h bounded hardware-protected queue doorbell and message-signalled
  * interrupt constants.
  *
  * The protected doorbell side owns an eight-slot RTL queue table. Each slot
  * stores a 40-bit ring base, power-of-two ring size (64 B..64 KiB), engine
  * class (0 shared, 1 graphics, 2 compute), write-only owner key, armed latch,
  * 4-bit generation and last accepted producer tail. Configuration writes are
  * locked while a slot is armed; a doorbell write must present the exact
  * queue index, generation, owner key and an aligned in-range tail. Rejected
  * doorbells only update the addressed slot's last-reason evidence and the
  * global first-fault record; other queues are untouched and valid doorbells
  * continue to work while a fault is latched.
  *
  * The message-interrupt side validates one 32-bit target address (4-byte
  * aligned, nonzero, below 0x1000_0000; the high word must be zero) and a
  * 32-bit data word. Sticky per-source pending bits (bit0 accepted protected
  * doorbell, bit1 fault or rising edge of the existing device IRQ line) are
  * gated by a per-source mask and issued as a real 4-byte device-memory write
  * through a dedicated 64-byte line master. Delivery is one write per pending
  * episode; pending remains until W1C acknowledge (new events before ack
  * coalesce in the sticky bit). Reserved bits and writes to busy target/data
  * or ack controls fault loudly. The default reset state has both engines
  * disabled and the mask set, so the legacy paths and every checked-in cycle
  * contract are unchanged.
  */
object ProtectedDoorbellMsi {
  val NumQueues = 8
  val MinRingBytes = 64
  val MaxRingBytes = 64 * 1024
  val MaxMsiAddress = 0x10000000L
  val Capability = 0x00070801L
  val FaultDoorbellDisabled = 0x61
  val FaultBadQueue = 0x62
  val FaultNotArmed = 0x63
  val FaultStaleGeneration = 0x64
  val FaultOwnerMismatch = 0x65
  val FaultBadTail = 0x66
  val FaultQueueConfig = 0x67
  val FaultMsiConfig = 0x68
  val SourceDoorbell = 0
  val SourceQueue = 1
  val SourceMsi = 2
  val ReasonDisabled = 1
  val ReasonBadQueue = 2
  val ReasonNotArmed = 3
  val ReasonStaleGeneration = 4
  val ReasonOwnerMismatch = 5
  val ReasonBadTail = 6
  val CfgBadSelector = 1
  val CfgReservedBits = 2
  val CfgLockedArmed = 3
  val CfgBadBase = 4
  val CfgBadSize = 5
  val CfgBadEngine = 6
  val CfgBadOwner = 7
  val CfgBadArmBits = 8
  val CfgAlreadyArmed = 9
  val MsiReservedBits = 1
  val MsiBadAddress = 2
  val MsiBusy = 3
  val MsiEnableWithoutAddress = 4

  // A2h.2 bounded multi-vector message-interrupt table constants.
  val NumVectors = 8
  val NumSources = 10
  val SourceFault = 8
  val SourceExternalIrq = 9
  val FaultMultiVectorConfig = 0x69
  val SourceMultiVector = 3
  val MvReservedBits = 1
  val MvBadAddress = 2
  val MvBusy = 3
  val MvBadVector = 4
  val MvEnableWithoutAddress = 5
}

/** Top-only A2h protected doorbell / message-signalled interrupt engine. */
class ProtectedDoorbell(c: AuroraConfig) extends Module {
  require(c.addrBits >= 33 && c.addrBits <= 40,
    "ProtectedDoorbell supports 33..40-bit physical addresses")
  require(c.dataBits == 512, "ProtectedDoorbell expects 64-byte memory lines")

  val io = IO(new Bundle {
    val host = Flipped(new HostBus)
    val mem = new AuroraMemPort(c)
    /** Rising edge of the existing device IRQ view becomes a pending event. */
    val extIrq = Input(Bool())
    /** Unmasked pending level view for existing line-IRQ consumers. */
    val irq = Output(Bool())
    /** Multi-vector unmasked pending level view. */
    val mvIrq = Output(Bool())
    /** Scatter-gather multi-ring completion-queue IRQ level view. */
    val cqIrq = Output(Bool())
  })

  private val hiCopy = ProtectedDoorbellMsi
  private val nQ = hiCopy.NumQueues
  private val nVec = hiCopy.NumVectors
  private val nSrc = hiCopy.NumSources
  private val hiWidth = c.addrBits - 32

  def zeroExt32(v: UInt): UInt =
    if (c.addrBits > 32) Cat(0.U(hiWidth.W), v) else v
  def readHi(a: UInt): UInt =
    if (c.addrBits > 32) a(c.addrBits - 1, 32).pad(32) else 0.U(32.W)

  // ------------------------------------------------------------- global state
  val enableDoorbell = RegInit(false.B)
  val enableMsi = RegInit(false.B)
  val faultLatched = RegInit(false.B)
  val faults = RegInit(0.U(32.W))
  val lastFault = RegInit(0.U(32.W))
  val faultAddr = RegInit(0.U(c.addrBits.W))
  val faultData = RegInit(0.U(32.W))

  // ------------------------------------------------------- protected queue table
  val qSel = RegInit(0.U(3.W))
  val qBase = RegInit(VecInit(Seq.fill(nQ)(0.U(c.addrBits.W))))
  val qSize = RegInit(VecInit(Seq.fill(nQ)(0.U(32.W))))
  val qOwner = RegInit(VecInit(Seq.fill(nQ)(0.U(8.W))))
  val qEngine = RegInit(VecInit(Seq.fill(nQ)(0.U(2.W))))
  val qArmed = RegInit(VecInit(Seq.fill(nQ)(false.B)))
  val qGen = RegInit(VecInit(Seq.fill(nQ)(0.U(4.W))))
  val qTail = RegInit(VecInit(Seq.fill(nQ)(0.U(16.W))))
  val qTailValid = RegInit(VecInit(Seq.fill(nQ)(false.B)))
  val qLastReason = RegInit(VecInit(Seq.fill(nQ)(0.U(8.W))))
  val dbAccepted = RegInit(0.U(32.W))

  // ---------------------------------------------------------- message interrupt
  val msiAddrLo = RegInit(0.U(32.W))
  val msiAddrHi = RegInit(0.U(32.W))
  val msiData = RegInit(0.U(32.W))
  val msiMask = RegInit(3.U(2.W))
  val msiPending = RegInit(0.U(2.W))
  val msiSent = RegInit(0.U(2.W))
  val msiDelivered = RegInit(0.U(32.W))
  val msiAddrValid = msiAddrHi === 0.U && msiAddrLo =/= 0.U &&
    msiAddrLo(1, 0) === 0.U &&
    msiAddrLo < hiCopy.MaxMsiAddress.U(32.W)

  val msiIdle :: msiReq :: msiWait :: Nil = Enum(3)
  val msiState = RegInit(msiIdle)
  val msiActiveMask = RegInit(0.U(2.W))
  val msiActiveAddr = RegInit(0.U(c.addrBits.W))
  val msiActiveData = RegInit(0.U(32.W))
  val msiBusy = msiState =/= msiIdle
  val msiEligible = msiPending & ~msiMask & ~msiSent

  // ---------------------------------------- multi-vector message interrupt table
  val mvEnable = RegInit(false.B)
  val mvFaultLatched = RegInit(false.B)
  val mvFaults = RegInit(0.U(32.W))
  val mvLastFault = RegInit(0.U(32.W))
  val mvFaultAddr = RegInit(0.U(c.addrBits.W))
  val mvFaultData = RegInit(0.U(32.W))
  val mvVecSel = RegInit(0.U(3.W))
  val mvAddrLo = RegInit(VecInit(Seq.fill(nVec)(0.U(32.W))))
  val mvData = RegInit(VecInit(Seq.fill(nVec)(0.U(32.W))))
  val mvVecEnable = RegInit(0.U(nVec.W))
  val mvVecMask = RegInit(((1 << nVec) - 1).U(nVec.W))
  val mvVecPending = RegInit(0.U(nVec.W))
  val mvVecSent = RegInit(0.U(nVec.W))
  val mvDeliveredVec = RegInit(VecInit(Seq.fill(nVec)(0.U(32.W))))
  val mvDeliveredTotal = RegInit(0.U(32.W))
  val mvLastVec = RegInit(0.U(4.W))
  val mvSrcRoute = RegInit(0.U((3 * nSrc).W))
  val mvSrcMask = RegInit(((1 << nSrc) - 1).U(nSrc.W))
  val mvLastSource = RegInit(0.U(17.W))
  val mvIdle :: mvReq :: mvWait :: Nil = Enum(3)
  val mvState = RegInit(mvIdle)
  val mvActiveVec = RegInit(0.U(3.W))
  val mvActiveAddr = RegInit(0.U(c.addrBits.W))
  val mvActiveData = RegInit(0.U(32.W))
  val mvBusy = mvState =/= mvIdle
  val mvAddrOk = Wire(Vec(nVec, Bool()))
  for (v <- 0 until nVec) {
    mvAddrOk(v) := mvAddrLo(v) =/= 0.U &&
      mvAddrLo(v)(1, 0) === 0.U &&
      mvAddrLo(v) < hiCopy.MaxMsiAddress.U(32.W)
  }
  val mvEligible = mvVecPending & mvVecEnable & ~mvVecMask & ~mvVecSent
  val legacyCanStart = enableMsi && msiAddrValid && msiEligible.orR

  // ------------------------------------------------------------- fault helpers
  val faultPulse = WireDefault(false.B)
  val mvFaultPulse = WireDefault(false.B)
  val doorbellAccept = WireDefault(false.B)
  def raiseFault(code: Int, source: Int, qid: UInt, detail: Int,
                 addr: UInt, data: UInt): Unit = {
    faults := faults + 1.U
    faultLatched := true.B
    lastFault := Cat(detail.U(8.W), qid.pad(8), source.U(8.W),
      code.U(8.W))
    faultAddr := addr
    faultData := data
    faultPulse := true.B
  }
  def raiseMvFault(code: Int, vec: UInt, detail: Int,
                   addr: UInt, data: UInt): Unit = {
    mvFaults := mvFaults + 1.U
    mvFaultLatched := true.B
    mvLastFault := Cat(detail.U(8.W), vec.pad(8),
      hiCopy.SourceMultiVector.U(8.W), code.U(8.W))
    mvFaultAddr := addr
    mvFaultData := data
    mvFaultPulse := true.B
  }

  // --------------------------------------------------------------- host decode
  val hostWr = io.host.valid && io.host.write
  val pendingClear = WireDefault(0.U(2.W))
  val sentClear = WireDefault(0.U(2.W))
  val mvPendingClear = WireDefault(0.U(nVec.W))
  val mvSentClear = WireDefault(0.U(nVec.W))

  val attrHiRaw = io.host.wdata(31, 24)
  val attrExtraHi = if (hiWidth < 8)
    io.host.wdata(31, 24 + hiWidth).orR else false.B
  val qAttrReserved = io.host.wdata(23, 2).orR || attrExtraHi
  val qAttrEngineBad = io.host.wdata(1, 0) === 3.U

  val baseEnd = qBase(qSel).pad(c.addrBits + 2) +
    qSize(qSel).pad(c.addrBits + 2)
  val addrLimit = (BigInt(1) << c.addrBits).U((c.addrBits + 2).W)
  val qBaseBad = qBase(qSel) === 0.U || qBase(qSel)(5, 0).orR ||
    baseEnd > addrLimit
  val qSizePow2 = qSize(qSel) =/= 0.U &&
    ((qSize(qSel) & (qSize(qSel) - 1.U)) === 0.U)
  val qSizeBad = qSize(qSel) < hiCopy.MinRingBytes.U(32.W) ||
    qSize(qSel) > hiCopy.MaxRingBytes.U(32.W) || !qSizePow2
  val qOwnerBad = qOwner(qSel) === 0.U

  val dbWdata = io.host.wdata
  val dbQid = dbWdata(3, 0)
  val dbQidValid = dbQid < nQ.U
  val dbQidIdx = dbQid(2, 0)
  val dbGen = dbWdata(7, 4)
  val dbOwner = dbWdata(15, 8)
  val dbTail = dbWdata(31, 16)
  val dbBase = Mux(dbQidValid, qBase(dbQidIdx), 0.U(c.addrBits.W))
  val dbTailBad = dbTail(1, 0) =/= 0.U ||
    dbTail.pad(32) >= qSize(dbQidIdx)
  val dbActive = dbQidValid && qArmed(dbQidIdx)
  val dbGenBad = dbGen =/= qGen(dbQidIdx)
  val dbOwnerBad = dbOwner =/= qOwner(dbQidIdx)

  val dbWdataAddr = zeroExt32(io.host.wdata)

  // ------------------------------------- G7.4b scatter-gather multi-ring CQ DMA
  // Four independent bounded completion rings accept 32-byte scatter-gather
  // entries from device memory (ring_id, flags, dword count, source address).
  // The engine copies the source dwords into the selected ring tail through
  // the shared ProtectedDoorbell line master. Strict SG order is preserved;
  // faults stop at the entry boundary, leaving earlier entries committed.
  val cqEnable = RegInit(false.B)
  val cqIrqEnable = RegInit(false.B)
  val cqFaultLatched = RegInit(false.B)
  val cqFaults = RegInit(0.U(32.W))
  val cqLastFault = RegInit(0.U(32.W))
  val cqFaultAddr = RegInit(0.U(c.addrBits.W))
  val cqFaultData = RegInit(0.U(32.W))
  val cqRingSel = RegInit(0.U(2.W))
  val cqBase = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val cqBaseHi = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val cqCfg = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val cqTail = RegInit(VecInit(Seq.fill(4)(0.U(17.W))))
  val cqCount = RegInit(VecInit(Seq.fill(4)(0.U(16.W))))
  val cqFull = RegInit(VecInit(Seq.fill(4)(false.B)))
  val cqRingIrq = RegInit(VecInit(Seq.fill(4)(false.B)))
  val cqSgAddrLo = RegInit(0.U(32.W))
  val cqSgAddrHi = RegInit(0.U(32.W))
  val cqSubmitted = RegInit(0.U(16.W))
  val cqLastLatency = RegInit(0.U(16.W))
  val cqListCount = RegInit(0.U(5.W))
  val cqEntryIdx = RegInit(0.U(5.W))
  val cqEntryWord = RegInit(0.U(4.W))
  val cqEntryRegs = RegInit(VecInit(Seq.fill(8)(0.U(32.W))))
  val cqCurRing = RegInit(0.U(2.W))
  val cqCurSrc = RegInit(0.U(32.W))
  val cqCurWords = RegInit(0.U(4.W))
  val cqCurIrq = RegInit(false.B)
  val cqCurAbort = RegInit(false.B)
  val cqCopyIdx = RegInit(0.U(4.W))
  val cqReadWord = RegInit(0.U(32.W))
  val cqEntryStart = RegInit(0.U(32.W))
  val cqAbortReq = RegInit(false.B)
  val cqDone = RegInit(false.B)
  val cqAborted = RegInit(false.B)
  val cqLastRing = RegInit(0.U(2.W))
  val cqLastRingValid = RegInit(false.B)
  val cqIdle :: cqEntryReq :: cqEntryWait :: cqDecode :: cqSrcReq :: cqSrcWait :: cqDstReq :: cqDstWait :: Nil = Enum(8)
  val cqState = RegInit(cqIdle)
  val cqBusy = cqState =/= cqIdle
  val cqCycleCount = RegInit(0.U(32.W))
  cqCycleCount := cqCycleCount + 1.U

  def raiseCqFault(code: Int, source: Int, ring: UInt, detail: UInt,
                    addr: UInt, data: UInt): Unit = {
    cqFaults := cqFaults + 1.U
    cqFaultLatched := true.B
    cqLastFault := Cat(detail.pad(8), ring.pad(8), source.U(8.W),
      code.U(8.W))
    cqFaultAddr := addr
    cqFaultData := data
  }
  def stopCqList(): Unit = {
    cqState := cqIdle
    cqDone := false.B
    cqAborted := false.B
    cqAbortReq := false.B
  }

  // ---------------------------------------------------------- host register writes
  when(hostWr) {
    switch(io.host.addr) {
      is(HostRegs.A2H_CTL.U(16.W)) {
        val w = io.host.wdata
        val ctlReserved = w(31, 3).orR
        val clearFault = w(2)
        when(ctlReserved) {
          raiseFault(hiCopy.FaultMsiConfig, hiCopy.SourceMsi, 0xF.U,
            hiCopy.MsiReservedBits, zeroExt32(msiAddrLo), w)
        }.elsewhen(w(1) && !msiAddrValid) {
          raiseFault(hiCopy.FaultMsiConfig, hiCopy.SourceMsi, 0xF.U,
            hiCopy.MsiEnableWithoutAddress, zeroExt32(msiAddrLo), w)
        }.otherwise {
          enableDoorbell := w(0)
          enableMsi := w(1)
          when(clearFault) {
            faultLatched := false.B
            lastFault := 0.U
            faultAddr := 0.U
            faultData := 0.U
          }
        }
      }

      is(HostRegs.A2H_Q_SEL.U(16.W)) {
        val w = io.host.wdata
        when(w(31, 4).orR || w(3, 0) >= nQ.U) {
          raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
            w(3, 0), hiCopy.CfgBadSelector, 0.U(c.addrBits.W), w)
        }.otherwise {
          qSel := w(2, 0)
        }
      }

      is(HostRegs.A2H_Q_BASE_LO.U(16.W)) {
        when(qArmed(qSel)) {
          raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
            qSel.pad(4), hiCopy.CfgLockedArmed, qBase(qSel),
            io.host.wdata)
        }.otherwise {
          qBase(qSel) := (if (c.addrBits > 32)
            Cat(qBase(qSel)(c.addrBits - 1, 32), io.host.wdata)
          else io.host.wdata)
        }
      }

      is(HostRegs.A2H_Q_SIZE.U(16.W)) {
        when(qArmed(qSel)) {
          raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
            qSel.pad(4), hiCopy.CfgLockedArmed, qBase(qSel),
            io.host.wdata)
        }.otherwise {
          qSize(qSel) := io.host.wdata
        }
      }

      is(HostRegs.A2H_Q_OWNER.U(16.W)) {
        val w = io.host.wdata
        when(qArmed(qSel)) {
          raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
            qSel.pad(4), hiCopy.CfgLockedArmed, qBase(qSel), w)
        }.elsewhen(w(31, 8).orR) {
          raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
            qSel.pad(4), hiCopy.CfgReservedBits, qBase(qSel), w)
        }.otherwise {
          qOwner(qSel) := w(7, 0)
        }
      }

      is(HostRegs.A2H_Q_ATTR.U(16.W)) {
        val w = io.host.wdata
        when(qArmed(qSel)) {
          raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
            qSel.pad(4), hiCopy.CfgLockedArmed, qBase(qSel), w)
        }.elsewhen(qAttrReserved || qAttrEngineBad) {
          val detail = Mux(qAttrReserved,
            hiCopy.CfgReservedBits.U(8.W),
            hiCopy.CfgBadEngine.U(8.W))
          faults := faults + 1.U
          faultLatched := true.B
          lastFault := Cat(detail, qSel.pad(8),
            hiCopy.SourceQueue.U(8.W), hiCopy.FaultQueueConfig.U(8.W))
          faultAddr := qBase(qSel)
          faultData := w
          faultPulse := true.B
        }.otherwise {
          qEngine(qSel) := w(1, 0)
          val hiBits = if (hiWidth >= 8) attrHiRaw
            else attrHiRaw(hiWidth - 1, 0)
          qBase(qSel) := (if (c.addrBits > 32)
            Cat(hiBits, qBase(qSel)(31, 0))
          else qBase(qSel))
        }
      }

      is(HostRegs.A2H_Q_ARM.U(16.W)) {
        val w = io.host.wdata
        val armBits = w(1, 0)
        when(w(31, 2).orR) {
          raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
            qSel.pad(4), hiCopy.CfgReservedBits, qBase(qSel), w)
        }.elsewhen(armBits === 3.U) {
          raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
            qSel.pad(4), hiCopy.CfgBadArmBits, qBase(qSel), w)
        }.elsewhen(armBits === 1.U) {
          when(qArmed(qSel)) {
            raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
              qSel.pad(4), hiCopy.CfgAlreadyArmed, qBase(qSel), w)
          }.elsewhen(qBaseBad) {
            raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
              qSel.pad(4), hiCopy.CfgBadBase, qBase(qSel), w)
          }.elsewhen(qSizeBad) {
            raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
              qSel.pad(4), hiCopy.CfgBadSize, qBase(qSel), w)
          }.elsewhen(qOwnerBad) {
            raiseFault(hiCopy.FaultQueueConfig, hiCopy.SourceQueue,
              qSel.pad(4), hiCopy.CfgBadOwner, qBase(qSel), w)
          }.otherwise {
            qArmed(qSel) := true.B
            qGen(qSel) := Mux(qGen(qSel) === 15.U, 1.U, qGen(qSel) + 1.U)
            qTail(qSel) := 0.U
            qTailValid(qSel) := false.B
            qLastReason(qSel) := 0.U
          }
        }.elsewhen(armBits === 2.U) {
          qArmed(qSel) := false.B
          qTail(qSel) := 0.U
          qTailValid(qSel) := false.B
          qLastReason(qSel) := 0.U
        }
      }

      is(HostRegs.A2H_DB_RING.U(16.W)) {
        when(!enableDoorbell) {
          raiseFault(hiCopy.FaultDoorbellDisabled, hiCopy.SourceDoorbell,
            dbQid, hiCopy.ReasonDisabled, dbBase, dbWdata)
          when(dbQidValid) { qLastReason(dbQidIdx) :=
            hiCopy.ReasonDisabled.U(8.W) }
        }.elsewhen(!dbQidValid) {
          raiseFault(hiCopy.FaultBadQueue, hiCopy.SourceDoorbell,
            dbQid, hiCopy.ReasonBadQueue, 0.U(c.addrBits.W), dbWdata)
        }.elsewhen(!dbActive) {
          raiseFault(hiCopy.FaultNotArmed, hiCopy.SourceDoorbell,
            dbQid, hiCopy.ReasonNotArmed, dbBase, dbWdata)
          qLastReason(dbQidIdx) := hiCopy.ReasonNotArmed.U(8.W)
        }.elsewhen(dbGenBad) {
          raiseFault(hiCopy.FaultStaleGeneration, hiCopy.SourceDoorbell,
            dbQid, hiCopy.ReasonStaleGeneration, dbBase, dbWdata)
          qLastReason(dbQidIdx) := hiCopy.ReasonStaleGeneration.U(8.W)
        }.elsewhen(dbOwnerBad) {
          raiseFault(hiCopy.FaultOwnerMismatch, hiCopy.SourceDoorbell,
            dbQid, hiCopy.ReasonOwnerMismatch, dbBase, dbWdata)
          qLastReason(dbQidIdx) := hiCopy.ReasonOwnerMismatch.U(8.W)
        }.elsewhen(dbTailBad) {
          raiseFault(hiCopy.FaultBadTail, hiCopy.SourceDoorbell,
            dbQid, hiCopy.ReasonBadTail, dbBase, dbWdata)
          qLastReason(dbQidIdx) := hiCopy.ReasonBadTail.U(8.W)
        }.otherwise {
          qTail(dbQidIdx) := dbTail
          qTailValid(dbQidIdx) := true.B
          qLastReason(dbQidIdx) := 0.U
          dbAccepted := dbAccepted + 1.U
          doorbellAccept := true.B
        }
      }

      is(HostRegs.A2H_MSI_ADDR_LO.U(16.W)) {
        val w = io.host.wdata
        val cand = zeroExt32(w)
        when(msiBusy) {
          raiseFault(hiCopy.FaultMsiConfig, hiCopy.SourceMsi, 0xF.U,
            hiCopy.MsiBusy, zeroExt32(msiAddrLo), w)
        }.elsewhen(w === 0.U || w(1, 0) =/= 0.U ||
            w >= hiCopy.MaxMsiAddress.U(32.W)) {
          raiseFault(hiCopy.FaultMsiConfig, hiCopy.SourceMsi, 0xF.U,
            hiCopy.MsiBadAddress, cand, w)
        }.otherwise {
          msiAddrLo := w
        }
      }

      is(HostRegs.A2H_MSI_ADDR_HI.U(16.W)) {
        val w = io.host.wdata
        val candAddr: UInt = if (c.addrBits > 32)
          Cat(w(hiWidth - 1, 0), msiAddrLo) else zeroExt32(msiAddrLo)
        when(msiBusy) {
          raiseFault(hiCopy.FaultMsiConfig, hiCopy.SourceMsi, 0xF.U,
            hiCopy.MsiBusy, zeroExt32(msiAddrLo), w)
        }.elsewhen(w =/= 0.U) {
          raiseFault(hiCopy.FaultMsiConfig, hiCopy.SourceMsi, 0xF.U,
            hiCopy.MsiBadAddress, candAddr, w)
        }.otherwise {
          msiAddrHi := 0.U
        }
      }

      is(HostRegs.A2H_MSI_DATA.U(16.W)) {
        val w = io.host.wdata
        when(msiBusy) {
          raiseFault(hiCopy.FaultMsiConfig, hiCopy.SourceMsi, 0xF.U,
            hiCopy.MsiBusy, zeroExt32(msiAddrLo), w)
        }.otherwise {
          msiData := w
        }
      }

      is(HostRegs.A2H_MSI_MASK.U(16.W)) {
        val w = io.host.wdata
        when(w(31, 2).orR) {
          raiseFault(hiCopy.FaultMsiConfig, hiCopy.SourceMsi, 0xF.U,
            hiCopy.MsiReservedBits, zeroExt32(msiAddrLo), w)
        }.otherwise {
          msiMask := w(1, 0)
        }
      }

      is(HostRegs.A2H_MSI_ACK.U(16.W)) {
        val w = io.host.wdata
        when(msiBusy) {
          raiseFault(hiCopy.FaultMsiConfig, hiCopy.SourceMsi, 0xF.U,
            hiCopy.MsiBusy, zeroExt32(msiAddrLo), w)
        }.elsewhen(w(31, 2).orR) {
          raiseFault(hiCopy.FaultMsiConfig, hiCopy.SourceMsi, 0xF.U,
            hiCopy.MsiReservedBits, zeroExt32(msiAddrLo), w)
        }.otherwise {
          pendingClear := w(1, 0)
          sentClear := w(1, 0)
        }
      }

      // ---------------------------------------- A2h.2 multi-vector registers
      is(HostRegs.A2H_MV_CTL.U(16.W)) {
        val w = io.host.wdata
        when(w(31, 2).orR) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, 0xFF.U(8.W),
            hiCopy.MvReservedBits, zeroExt32(mvAddrLo(mvVecSel)), w)
        }.otherwise {
          mvEnable := w(0)
          when(w(1)) {
            mvFaultLatched := false.B
            mvLastFault := 0.U
            mvFaultAddr := 0.U
            mvFaultData := 0.U
          }
        }
      }

      is(HostRegs.A2H_MV_VEC_SEL.U(16.W)) {
        val w = io.host.wdata
        when(w(31, 3).orR) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, w(7, 0),
            hiCopy.MvBadVector, 0.U(c.addrBits.W), w)
        }.otherwise {
          mvVecSel := w(2, 0)
        }
      }

      is(HostRegs.A2H_MV_VEC_ADDR_LO.U(16.W)) {
        val w = io.host.wdata
        when(mvBusy) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, mvVecSel,
            hiCopy.MvBusy, mvActiveAddr, w)
        }.elsewhen(w === 0.U || w(1, 0) =/= 0.U ||
            w >= hiCopy.MaxMsiAddress.U(32.W)) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, mvVecSel,
            hiCopy.MvBadAddress, zeroExt32(w), w)
        }.otherwise {
          mvAddrLo(mvVecSel) := w
        }
      }

      is(HostRegs.A2H_MV_VEC_ADDR_HI.U(16.W)) {
        val w = io.host.wdata
        val cand: UInt = if (c.addrBits > 32)
          Cat(w(hiWidth - 1, 0), mvAddrLo(mvVecSel))
        else zeroExt32(mvAddrLo(mvVecSel))
        when(mvBusy) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, mvVecSel,
            hiCopy.MvBusy, mvActiveAddr, w)
        }.elsewhen(w =/= 0.U) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, mvVecSel,
            hiCopy.MvBadAddress, cand, w)
        }
      }

      is(HostRegs.A2H_MV_VEC_DATA.U(16.W)) {
        val w = io.host.wdata
        when(mvBusy) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, mvVecSel,
            hiCopy.MvBusy, mvActiveAddr, w)
        }.otherwise {
          mvData(mvVecSel) := w
        }
      }

      is(HostRegs.A2H_MV_VEC_ENABLE.U(16.W)) {
        val w = io.host.wdata
        val req = w(nVec - 1, 0)
        val badEnable = VecInit((0 until nVec).map(i =>
          req(i) && !mvAddrOk(i))).asUInt
        when(w(31, nVec).orR) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, 0xFF.U(8.W),
            hiCopy.MvReservedBits, zeroExt32(mvAddrLo(mvVecSel)), w)
        }.elsewhen(badEnable.orR) {
          val bv = PriorityEncoder(badEnable)
          raiseMvFault(hiCopy.FaultMultiVectorConfig, bv,
            hiCopy.MvEnableWithoutAddress, zeroExt32(mvAddrLo(bv)), w)
        }.otherwise {
          mvVecEnable := req
        }
      }

      is(HostRegs.A2H_MV_VEC_MASK.U(16.W)) {
        val w = io.host.wdata
        when(w(31, nVec).orR) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, 0xFF.U(8.W),
            hiCopy.MvReservedBits, zeroExt32(mvAddrLo(mvVecSel)), w)
        }.otherwise {
          mvVecMask := w(nVec - 1, 0)
        }
      }

      is(HostRegs.A2H_MV_VEC_ACK.U(16.W)) {
        val w = io.host.wdata
        when(mvBusy) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, mvActiveVec,
            hiCopy.MvBusy, mvActiveAddr, w)
        }.elsewhen(w(31, nVec).orR) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, 0xFF.U(8.W),
            hiCopy.MvReservedBits, zeroExt32(mvAddrLo(mvVecSel)), w)
        }.otherwise {
          mvPendingClear := w(nVec - 1, 0)
          mvSentClear := w(nVec - 1, 0)
        }
      }

      is(HostRegs.A2H_MV_SRC_ROUTE.U(16.W)) {
        val w = io.host.wdata
        when(w(31, 3 * nSrc).orR) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, 0xFF.U(8.W),
            hiCopy.MvReservedBits, zeroExt32(mvAddrLo(mvVecSel)), w)
        }.otherwise {
          mvSrcRoute := w(3 * nSrc - 1, 0)
        }
      }

      is(HostRegs.A2H_MV_SRC_MASK.U(16.W)) {
        val w = io.host.wdata
        when(w(31, nSrc).orR) {
          raiseMvFault(hiCopy.FaultMultiVectorConfig, 0xFF.U(8.W),
            hiCopy.MvReservedBits, zeroExt32(mvAddrLo(mvVecSel)), w)
        }.otherwise {
          mvSrcMask := w(nSrc - 1, 0)
        }
      }

      // --------------------------------- G7.4b multi-ring CQ DMA registers
      is(HostRegs.CQ_CTL.U(16.W)) {
        val w = io.host.wdata
        when(w(31, 8).orR) {
          raiseCqFault(1, 0, 0.U, 0.U, 0.U, w)
        }.elsewhen(cqBusy) {
          when(w(7, 5).orR || w(3, 0).orR) {
            raiseCqFault(10, 0, 0.U, 0.U, 0.U, w)
          }.elsewhen(w(4)) {
            cqAbortReq := true.B
          }
        }.otherwise {
          when(w(7)) {
            cqEnable := false.B
            cqIrqEnable := false.B
            cqFaultLatched := false.B
            cqFaults := 0.U
            cqLastFault := 0.U
            cqFaultAddr := 0.U
            cqFaultData := 0.U
            cqRingSel := 0.U
            cqSgAddrLo := 0.U
            cqSgAddrHi := 0.U
            cqSubmitted := 0.U
            cqLastLatency := 0.U
            cqListCount := 0.U
            cqEntryIdx := 0.U
            cqEntryWord := 0.U
            cqDone := false.B
            cqAborted := false.B
            cqAbortReq := false.B
            cqLastRing := 0.U
            cqLastRingValid := false.B
            for (i <- 0 until 4) {
              cqBase(i) := 0.U
              cqBaseHi(i) := 0.U
              cqCfg(i) := 0.U
              cqTail(i) := 0.U
              cqCount(i) := 0.U
              cqFull(i) := false.B
              cqRingIrq(i) := false.B
            }
          }.otherwise {
            when(w(5)) {
              cqTail(cqRingSel) := 0.U
              cqCount(cqRingSel) := 0.U
              cqFull(cqRingSel) := false.B
              cqRingIrq(cqRingSel) := false.B
            }
            when(w(6)) {
              for (i <- 0 until 4) {
                cqTail(i) := 0.U
                cqCount(i) := 0.U
                cqFull(i) := false.B
                cqRingIrq(i) := false.B
              }
            }
            cqEnable := w(0)
            cqIrqEnable := w(1)
            when(w(2)) {
              cqFaultLatched := false.B
              cqLastFault := 0.U
              cqFaultAddr := 0.U
              cqFaultData := 0.U
            }
            when(w(3)) { cqRingIrq := VecInit(Seq.fill(4)(false.B)) }
          }
        }
      }

      is(HostRegs.CQ_RING_SEL.U(16.W)) {
        val w = io.host.wdata
        when(w(31, 2).orR) {
          raiseCqFault(1, 0, 0.U, 0.U, 0.U, w)
        }.otherwise { cqRingSel := w(1, 0) }
      }

      is(HostRegs.CQ_RING_BASE_LO.U(16.W)) {
        when(cqBusy) {
          raiseCqFault(10, 0, cqRingSel, 0.U, 0.U, io.host.wdata)
        }.otherwise { cqBase(cqRingSel) := io.host.wdata }
      }

      is(HostRegs.CQ_RING_BASE_HI.U(16.W)) {
        when(cqBusy) {
          raiseCqFault(10, 0, cqRingSel, 0.U, 0.U, io.host.wdata)
        }.otherwise { cqBaseHi(cqRingSel) := io.host.wdata }
      }

      is(HostRegs.CQ_RING_CFG.U(16.W)) {
        when(cqBusy) {
          raiseCqFault(10, 0, cqRingSel, 0.U, 0.U, io.host.wdata)
        }.otherwise { cqCfg(cqRingSel) := io.host.wdata }
      }

      is(HostRegs.CQ_SG_ADDR_LO.U(16.W)) {
        when(cqBusy) {
          raiseCqFault(10, 0, 0.U, 0.U, 0.U, io.host.wdata)
        }.otherwise { cqSgAddrLo := io.host.wdata }
      }

      is(HostRegs.CQ_SG_ADDR_HI.U(16.W)) {
        when(cqBusy) {
          raiseCqFault(10, 0, 0.U, 0.U, 0.U, io.host.wdata)
        }.otherwise { cqSgAddrHi := io.host.wdata }
      }

      is(HostRegs.CQ_SG_CTL.U(16.W)) {
        val w = io.host.wdata
        val cnt = w(4, 0)
        val sgEnd = (Cat(0.U(1.W), cqSgAddrLo) +
          Cat(0.U(1.W), cnt.pad(32))) << 5
        when(w(31, 5).orR) {
          raiseCqFault(1, 0, 0.U, 0.U, zeroExt32(cqSgAddrLo), w)
        }.elsewhen(cnt === 0.U || cnt > 16.U) {
          raiseCqFault(3, 2, 0.U, 0.U, zeroExt32(cqSgAddrLo), w)
        }.elsewhen(cqBusy) {
          raiseCqFault(7, 0, 0.U, 0.U, zeroExt32(cqSgAddrLo), w)
        }.elsewhen(!cqEnable) {
          raiseCqFault(8, 0, 0.U, 0.U, zeroExt32(cqSgAddrLo), w)
        }.elsewhen(cqFaultLatched) {
          raiseCqFault(11, 0, 0.U, 0.U, zeroExt32(cqSgAddrLo), w)
        }.elsewhen(cqSgAddrHi =/= 0.U || cqSgAddrLo(4, 0) =/= 0.U ||
            sgEnd > 0x10000000.U(33.W)) {
          raiseCqFault(3, 2, 0.U, 0.U, zeroExt32(cqSgAddrLo), w)
        }.otherwise {
          cqListCount := cnt
          cqEntryIdx := 0.U
          cqEntryWord := 0.U
          cqSubmitted := cqSubmitted + cnt.pad(16)
          cqLastLatency := 0.U
          cqDone := false.B
          cqAborted := false.B
          cqAbortReq := false.B
          cqState := cqEntryReq
        }
      }
    }
  }

  // ------------------------------------------- G7.4b CQ DMA engine FSM
  val cqRingId = cqEntryRegs(0)(1, 0)
  val cqWords = cqEntryRegs(0)(15, 8)
  val cqEntryReservedBad = cqEntryRegs(0)(7, 2).orR ||
    cqEntryRegs(0)(31, 18).orR || cqEntryRegs(1).orR ||
    cqEntryRegs(3).orR || cqEntryRegs(4).orR || cqEntryRegs(5).orR ||
    cqEntryRegs(6).orR || cqEntryRegs(7).orR
  val cqWordsBad = cqWords === 0.U || cqWords > 8.U
  val cqRingBaseW = Cat(0.U(1.W), cqBase(cqRingId))
  val cqRingSizeW = cqCfg(cqRingId)
  val cqRingPow2 = cqRingSizeW =/= 0.U &&
    ((cqRingSizeW & (cqRingSizeW - 1.U)) === 0.U)
  val cqRingEnd = cqRingBaseW + Cat(0.U(1.W), cqRingSizeW)
  val cqRingCfgOk = cqBaseHi(cqRingId) === 0.U &&
    cqBase(cqRingId) =/= 0.U && cqBase(cqRingId)(5, 0) === 0.U &&
    cqRingSizeW >= 64.U && cqRingSizeW <= 65536.U && cqRingPow2 &&
    cqRingEnd <= 0x10000000.U(33.W)
  val cqSrcWord = cqEntryRegs(2)
  val cqSrcEnd = Cat(0.U(1.W), cqSrcWord) +
    Cat(0.U(1.W), (cqWords << 2).pad(32))
  val cqSrcOk = cqSrcWord(1, 0) === 0.U &&
    cqSrcWord < 0x10000000.U && cqSrcEnd <= 0x10000000.U(33.W)
  val cqNeedBytes = (cqWords << 2).pad(17)
  val cqSpaceEnd = cqTail(cqRingId) + cqNeedBytes
  val cqSpaceOk = cqSpaceEnd <= cqRingSizeW.pad(18)

  val cqMemAddr = WireDefault(cqCurSrc)
  when(cqState === cqEntryReq || cqState === cqEntryWait) {
    cqMemAddr := cqSgAddrLo + (cqEntryIdx << 5) + (cqEntryWord << 2)
  }.elsewhen(cqState === cqSrcReq || cqState === cqSrcWait) {
    cqMemAddr := cqCurSrc + (cqCopyIdx << 2)
  }.elsewhen(cqState === cqDstReq || cqState === cqDstWait) {
    cqMemAddr := cqBase(cqCurRing) + cqTail(cqCurRing)(15, 0).pad(32) +
      (cqCopyIdx << 2)
  }
  val cqMemReq = cqState === cqEntryReq || cqState === cqSrcReq ||
    cqState === cqDstReq
  val cqMemWrite = cqState === cqDstReq
  val cqMemWordIdx = cqMemAddr(5, 2)
  val cqMemAddrExt = zeroExt32(cqMemAddr)
  val cqMemRespWord = VecInit((0 until 16).map(i =>
    io.mem.resp.bits.data(32 * i + 31, 32 * i)))(cqMemWordIdx)

  switch(cqState) {
    is(cqIdle) {}
    is(cqEntryReq) {
      when(io.mem.req.fire) { cqState := cqEntryWait }
    }
    is(cqEntryWait) {
      when(io.mem.resp.valid) {
        cqEntryRegs(cqEntryWord) := cqMemRespWord
        when(cqEntryWord === 7.U) {
          cqState := cqDecode
        }.otherwise {
          cqEntryWord := cqEntryWord + 1.U
          cqState := cqEntryReq
        }
      }
    }
    is(cqDecode) {
      when(cqEntryReservedBad || cqWordsBad) {
        raiseCqFault(4, 2, cqRingId, cqEntryIdx, zeroExt32(cqSrcWord),
          cqEntryRegs(0))
        stopCqList()
      }.elsewhen(!cqRingCfgOk) {
        raiseCqFault(2, 1, cqRingId, cqEntryIdx,
          zeroExt32(cqBase(cqRingId)), cqCfg(cqRingId))
        stopCqList()
      }.elsewhen(!cqSrcOk) {
        raiseCqFault(5, 2, cqRingId, cqEntryIdx, zeroExt32(cqSrcWord),
          cqSrcWord)
        stopCqList()
      }.elsewhen(!cqSpaceOk) {
        cqFull(cqRingId) := true.B
        raiseCqFault(6, 1, cqRingId, cqEntryIdx,
          zeroExt32(cqBase(cqRingId) + cqTail(cqRingId)(15, 0).pad(32)),
          cqNeedBytes.pad(32))
        stopCqList()
      }.otherwise {
        cqCurRing := cqRingId
        cqCurSrc := cqSrcWord
        cqCurWords := cqWords(3, 0)
        cqCurIrq := cqEntryRegs(0)(16)
        cqCurAbort := cqEntryRegs(0)(17)
        cqCopyIdx := 0.U
        cqEntryStart := cqCycleCount
        cqState := cqSrcReq
      }
    }
    is(cqSrcReq) {
      when(io.mem.req.fire) { cqState := cqSrcWait }
    }
    is(cqSrcWait) {
      when(io.mem.resp.valid) {
        cqReadWord := cqMemRespWord
        cqState := cqDstReq
      }
    }
    is(cqDstReq) {
      when(io.mem.req.fire) { cqState := cqDstWait }
    }
    is(cqDstWait) {
      when(io.mem.resp.valid) {
        when(cqCopyIdx + 1.U === cqCurWords) {
          val bytes = (cqCurWords << 2).pad(17)
          cqTail(cqCurRing) := cqTail(cqCurRing) + bytes
          cqCount(cqCurRing) := cqCount(cqCurRing) + 1.U
          cqLastRing := cqCurRing
          cqLastRingValid := true.B
          cqLastLatency := (cqCycleCount - cqEntryStart)(15, 0)
          when(cqCurIrq) { cqRingIrq(cqCurRing) := true.B }
          when(cqCurAbort || cqAbortReq) {
            cqAborted := true.B
            cqDone := false.B
            cqAbortReq := false.B
            cqState := cqIdle
          }.elsewhen(cqEntryIdx + 1.U >= cqListCount) {
            cqDone := true.B
            cqAborted := false.B
            cqState := cqIdle
          }.otherwise {
            cqEntryIdx := cqEntryIdx + 1.U
            cqEntryWord := 0.U
            cqState := cqEntryReq
          }
        }.otherwise {
          cqCopyIdx := cqCopyIdx + 1.U
          cqState := cqSrcReq
        }
      }
    }
  }

  // -------------------------------------------------------- pending/sent update
  val extIrqPrev = RegNext(io.extIrq, false.B)
  val extIrqRise = io.extIrq && !extIrqPrev
  val pendingSet = Cat(faultPulse || extIrqRise, doorbellAccept)
  msiPending := (msiPending & ~pendingClear) | pendingSet

  val deliveryDone = (msiState === msiWait) && io.mem.resp.valid
  val sentSet = Mux(deliveryDone, msiActiveMask, 0.U(2.W))
  msiSent := (msiSent & ~sentClear) | sentSet

  // ---------------------------------------- multi-vector event routing/pending
  val mvSrcRouteVec = Wire(Vec(nSrc, UInt(3.W)))
  for (s <- 0 until nSrc) {
    mvSrcRouteVec(s) := mvSrcRoute(3 * s + 2, 3 * s)
  }
  val mvSrcEvt = Wire(Vec(nSrc, Bool()))
  for (q <- 0 until nVec) {
    mvSrcEvt(q) := doorbellAccept && dbQidIdx === q.U
  }
  mvSrcEvt(hiCopy.SourceFault) := faultPulse || mvFaultPulse
  mvSrcEvt(hiCopy.SourceExternalIrq) := extIrqRise
  val mvSrcActive = Wire(Vec(nSrc, Bool()))
  for (s <- 0 until nSrc) {
    mvSrcActive(s) := mvSrcEvt(s) && !mvSrcMask(s)
  }
  val mvPendingSetVec = Wire(Vec(nVec, Bool()))
  for (v <- 0 until nVec) {
    mvPendingSetVec(v) := (0 until nSrc).map(s =>
      mvSrcActive(s) && mvSrcRouteVec(s) === v.U).reduce(_ || _)
  }
  val mvPendingSet = mvPendingSetVec.asUInt
  mvVecPending := (mvVecPending & ~mvPendingClear) | mvPendingSet
  val mvSrcAny = mvSrcActive.asUInt.orR
  val mvSrcIdx = PriorityEncoder(mvSrcActive.asUInt)
  when(mvSrcAny) {
    mvLastSource := Cat(1.U(1.W), 0.U(5.W), mvSrcRouteVec(mvSrcIdx),
      0.U(4.W), mvSrcIdx)
  }

  val mvDeliveryDone = (mvState === mvWait) && io.mem.resp.valid
  val mvSentSet = Mux(mvDeliveryDone, UIntToOH(mvActiveVec, nVec),
    0.U(nVec.W))
  mvVecSent := (mvVecSent & ~mvSentClear) | mvSentSet

  // ---------------------------------------------------------- message write FSM
  when(msiState === msiIdle) {
    when(legacyCanStart && !mvBusy && !cqBusy) {
      msiActiveMask := Mux(msiEligible(0), 1.U(2.W), 2.U(2.W))
      msiActiveAddr := zeroExt32(msiAddrLo)
      msiActiveData := msiData
      msiState := msiReq
    }
  }.elsewhen(msiState === msiReq) {
    when(io.mem.req.fire) { msiState := msiWait }
  }.elsewhen(msiState === msiWait) {
    when(io.mem.resp.valid) {
      msiState := msiIdle
      msiDelivered := msiDelivered + 1.U
    }
  }

  // Multi-vector delivery: lowest eligible vector, sharing the line master
  // with the legacy single-vector path (legacy wins when both are eligible).
  when(mvState === mvIdle) {
    when(mvEnable && msiState === msiIdle && !legacyCanStart &&
        !cqBusy && mvEligible.orR) {
      val v = PriorityEncoder(mvEligible)
      mvActiveVec := v
      mvActiveAddr := zeroExt32(mvAddrLo(v))
      mvActiveData := mvData(v)
      mvState := mvReq
    }
  }.elsewhen(mvState === mvReq) {
    when(io.mem.req.fire) { mvState := mvWait }
  }.elsewhen(mvState === mvWait) {
    when(io.mem.resp.valid) {
      mvState := mvIdle
      mvDeliveredVec(mvActiveVec) := mvDeliveredVec(mvActiveVec) + 1.U
      mvDeliveredTotal := mvDeliveredTotal + 1.U
      mvLastVec := Cat(1.U(1.W), mvActiveVec)
    }
  }

  // A real 64-byte line write with exactly one 4-byte word strobe. CQ DMA
  // shares the same line master with fixed priority legacy > multi-vector >
  // CQ once the legacy/multi-vector engines are idle.
  val useMvMem = mvState =/= mvIdle
  val useCqMem = cqMemReq || cqState === cqEntryWait ||
    cqState === cqSrcWait || cqState === cqDstWait
  val useMsiMem = msiState === msiReq
  val activeAddr = Mux(useMvMem, mvActiveAddr,
    Mux(useCqMem, cqMemAddrExt, msiActiveAddr))
  val activeData = Mux(useMvMem, mvActiveData,
    Mux(useCqMem, cqReadWord, msiActiveData))
  val wordIdx = activeAddr(5, 2)
  val lineAddr = Cat(activeAddr(c.addrBits - 1, 6), 0.U(6.W))
  val lineData = VecInit((0 until 16).map(i =>
    Mux(wordIdx === i.U, activeData, 0.U(32.W)))).asUInt
  val lineStrb = VecInit((0 until 16).map(i =>
    Mux(wordIdx === i.U, 15.U(4.W), 0.U(4.W)))).asUInt
  io.mem.req.valid := useMsiMem || (mvState === mvReq) || cqMemReq
  io.mem.req.bits.write := !(useCqMem && !cqMemWrite)
  io.mem.req.bits.addr := lineAddr
  io.mem.req.bits.data := Mux(useCqMem && !cqMemWrite,
    0.U.asTypeOf(lineData), lineData)
  io.mem.req.bits.strb := Mux(useCqMem && !cqMemWrite,
    0.U.asTypeOf(lineStrb), lineStrb)
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.req.bits.sectorMask := MemSector.full(c)
  io.mem.req.bits.cachePolicy := 0.U
  io.mem.resp.ready := (msiState === msiWait) || (mvState === mvWait) ||
    (cqState === cqEntryWait) || (cqState === cqSrcWait) ||
    (cqState === cqDstWait)

  // ------------------------------------------------------------- host readback
  val qStateSelected = Cat(qTail(qSel), qLastReason(qSel), qGen(qSel),
    qEngine(qSel), qTailValid(qSel), qArmed(qSel))
  val qAttrSelected = Cat(
    (if (c.addrBits > 32) qBase(qSel)(c.addrBits - 1, 32).pad(8)
     else 0.U(8.W)),
    0.U(22.W), qEngine(qSel))
  val qBaseSelected = qBase(qSel)(31, 0)
  val irqLine = (msiPending & ~msiMask).orR
  io.irq := irqLine
  val mvIrqLine = (mvVecPending & mvVecEnable & ~mvVecMask).orR
  io.mvIrq := mvIrqLine
  val cqAnyIrq = cqRingIrq.asUInt.orR
  io.cqIrq := cqEnable && cqIrqEnable && (cqAnyIrq || cqFaultLatched)
  val cqStatus = Cat(0.U(11.W), cqLastRingValid, 0.U(2.W), cqLastRing,
    cqFull.asUInt, cqRingIrq.asUInt, 0.U(2.W), cqAborted, cqDone,
    cqAnyIrq, cqFaultLatched, cqBusy, cqEnable)
  val cqRingStateSelected = Cat(cqCount(cqRingSel),
    cqTail(cqRingSel)(15, 0))
  val mvStatus = Cat(0.U(25.W), mvIrqLine, mvFaultLatched, mvBusy,
    mvEligible.orR, mvVecPending.orR, mvVecEnable.orR, mvEnable)
  val mvSelectedState = Cat(0.U(28.W), mvVecSent(mvVecSel),
    mvVecPending(mvVecSel), mvVecMask(mvVecSel), mvVecEnable(mvVecSel))

  io.host.rdata := MuxLookup(io.host.addr, 0.U(32.W))(Seq(
    HostRegs.A2H_CAP.U(16.W) -> HostRegs.A2H_CAP_VALUE.U(32.W),
    HostRegs.A2H_CTL.U(16.W) ->
      Cat(0.U(30.W), enableMsi, enableDoorbell),
    HostRegs.A2H_STATUS.U(16.W) ->
      Cat(irqLine, faultLatched, msiBusy, msiEligible.orR,
        msiPending.orR, qArmed.asUInt.orR, enableMsi, enableDoorbell),
    HostRegs.A2H_FAULTS.U(16.W) -> faults,
    HostRegs.A2H_LAST_FAULT.U(16.W) -> lastFault,
    HostRegs.A2H_FAULT_ADDR_LO.U(16.W) -> faultAddr(31, 0),
    HostRegs.A2H_FAULT_ADDR_HI.U(16.W) -> readHi(faultAddr),
    HostRegs.A2H_FAULT_DATA.U(16.W) -> faultData,
    HostRegs.A2H_Q_SEL.U(16.W) -> Cat(0.U(29.W), qSel),
    HostRegs.A2H_Q_BASE_LO.U(16.W) -> qBaseSelected,
    HostRegs.A2H_Q_SIZE.U(16.W) -> qSize(qSel),
    HostRegs.A2H_Q_OWNER.U(16.W) -> 0.U(32.W),
    HostRegs.A2H_Q_ATTR.U(16.W) -> qAttrSelected,
    HostRegs.A2H_Q_ARM.U(16.W) -> 0.U(32.W),
    HostRegs.A2H_Q_STATE.U(16.W) -> qStateSelected,
    HostRegs.A2H_DB_RING.U(16.W) -> 0.U(32.W),
    HostRegs.A2H_DB_ACCEPTED.U(16.W) -> dbAccepted,
    HostRegs.A2H_MSI_ADDR_LO.U(16.W) -> msiAddrLo,
    HostRegs.A2H_MSI_ADDR_HI.U(16.W) -> msiAddrHi,
    HostRegs.A2H_MSI_DATA.U(16.W) -> msiData,
    HostRegs.A2H_MSI_MASK.U(16.W) -> Cat(0.U(30.W), msiMask),
    HostRegs.A2H_MSI_PENDING.U(16.W) -> Cat(0.U(30.W), msiPending),
    HostRegs.A2H_MSI_ACK.U(16.W) -> 0.U(32.W),
    HostRegs.A2H_MSI_DELIVERED.U(16.W) -> msiDelivered,
    HostRegs.A2H_MV_CAP.U(16.W) -> HostRegs.A2H_MV_CAP_VALUE.U(32.W),
    HostRegs.A2H_MV_CTL.U(16.W) -> Cat(0.U(31.W), mvEnable),
    HostRegs.A2H_MV_STATUS.U(16.W) -> mvStatus,
    HostRegs.A2H_MV_FAULTS.U(16.W) -> mvFaults,
    HostRegs.A2H_MV_LAST_FAULT.U(16.W) -> mvLastFault,
    HostRegs.A2H_MV_FAULT_ADDR_LO.U(16.W) -> mvFaultAddr(31, 0),
    HostRegs.A2H_MV_FAULT_ADDR_HI.U(16.W) -> readHi(mvFaultAddr),
    HostRegs.A2H_MV_FAULT_DATA.U(16.W) -> mvFaultData,
    HostRegs.A2H_MV_VEC_SEL.U(16.W) -> Cat(0.U(29.W), mvVecSel),
    HostRegs.A2H_MV_VEC_ADDR_LO.U(16.W) -> mvAddrLo(mvVecSel),
    HostRegs.A2H_MV_VEC_ADDR_HI.U(16.W) -> 0.U(32.W),
    HostRegs.A2H_MV_VEC_DATA.U(16.W) -> mvData(mvVecSel),
    HostRegs.A2H_MV_VEC_ENABLE.U(16.W) -> Cat(0.U(24.W), mvVecEnable),
    HostRegs.A2H_MV_VEC_MASK.U(16.W) -> Cat(0.U(24.W), mvVecMask),
    HostRegs.A2H_MV_VEC_PENDING.U(16.W) -> Cat(0.U(24.W), mvVecPending),
    HostRegs.A2H_MV_VEC_ACK.U(16.W) -> 0.U(32.W),
    HostRegs.A2H_MV_VEC_DELIVERED.U(16.W) -> mvDeliveredVec(mvVecSel),
    HostRegs.A2H_MV_VEC_STATE.U(16.W) -> mvSelectedState,
    HostRegs.A2H_MV_SRC_ROUTE.U(16.W) -> Cat(0.U(2.W), mvSrcRoute),
    HostRegs.A2H_MV_SRC_MASK.U(16.W) -> Cat(0.U(22.W), mvSrcMask),
    HostRegs.A2H_MV_DELIVERED_TOTAL.U(16.W) -> mvDeliveredTotal,
    HostRegs.A2H_MV_LAST_VEC.U(16.W) -> mvLastVec.pad(32),
    HostRegs.A2H_MV_LAST_SOURCE.U(16.W) -> mvLastSource.pad(32),
    HostRegs.A2H_MV_RESERVED.U(16.W) -> 0.U(32.W),
    HostRegs.CQ_CAP.U(16.W) -> HostRegs.CQ_CAP_VALUE.U(32.W),
    HostRegs.CQ_CTL.U(16.W) -> Cat(0.U(30.W), cqIrqEnable, cqEnable),
    HostRegs.CQ_STATUS.U(16.W) -> cqStatus,
    HostRegs.CQ_FAULTS.U(16.W) -> cqFaults,
    HostRegs.CQ_LAST_FAULT.U(16.W) -> cqLastFault,
    HostRegs.CQ_FAULT_ADDR_LO.U(16.W) -> cqFaultAddr(31, 0),
    HostRegs.CQ_FAULT_ADDR_HI.U(16.W) -> readHi(cqFaultAddr),
    HostRegs.CQ_FAULT_DATA.U(16.W) -> cqFaultData,
    HostRegs.CQ_RING_SEL.U(16.W) -> Cat(0.U(30.W), cqRingSel),
    HostRegs.CQ_RING_BASE_LO.U(16.W) -> cqBase(cqRingSel),
    HostRegs.CQ_RING_BASE_HI.U(16.W) -> cqBaseHi(cqRingSel),
    HostRegs.CQ_RING_CFG.U(16.W) -> cqCfg(cqRingSel),
    HostRegs.CQ_RING_STATE.U(16.W) -> cqRingStateSelected,
    HostRegs.CQ_SG_ADDR_LO.U(16.W) -> cqSgAddrLo,
    HostRegs.CQ_SG_ADDR_HI.U(16.W) -> cqSgAddrHi,
    HostRegs.CQ_SG_CTL.U(16.W) -> Cat(cqLastLatency, cqSubmitted)
  ))
  io.host.ready := true.B
}
