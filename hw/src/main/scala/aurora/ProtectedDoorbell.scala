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
  })

  private val hiCopy = ProtectedDoorbellMsi
  private val nQ = hiCopy.NumQueues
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

  // ------------------------------------------------------------- fault helpers
  val faultPulse = WireDefault(false.B)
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

  // --------------------------------------------------------------- host decode
  val hostWr = io.host.valid && io.host.write
  val pendingClear = WireDefault(0.U(2.W))
  val sentClear = WireDefault(0.U(2.W))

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

  // ---------------------------------------------------------- message write FSM
  when(msiState === msiIdle) {
    when(enableMsi && msiAddrValid && msiEligible.orR) {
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

  // A real 64-byte line write with exactly one 4-byte word strobe.
  val wordIdx = msiActiveAddr(5, 2)
  val lineAddr = Cat(msiActiveAddr(c.addrBits - 1, 6), 0.U(6.W))
  val lineData = VecInit((0 until 16).map(i =>
    Mux(wordIdx === i.U, msiActiveData, 0.U(32.W)))).asUInt
  val lineStrb = VecInit((0 until 16).map(i =>
    Mux(wordIdx === i.U, 15.U(4.W), 0.U(4.W)))).asUInt
  io.mem.req.valid := msiState === msiReq
  io.mem.req.bits.write := true.B
  io.mem.req.bits.addr := lineAddr
  io.mem.req.bits.data := lineData
  io.mem.req.bits.strb := lineStrb
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.req.bits.sectorMask := MemSector.full(c)
  io.mem.req.bits.cachePolicy := 0.U
  io.mem.resp.ready := msiState === msiWait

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
    HostRegs.A2H_MSI_DELIVERED.U(16.W) -> msiDelivered
  ))
  io.host.ready := true.B
}
