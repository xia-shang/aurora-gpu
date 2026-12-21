package aurora

import chisel3._
import chisel3.util._

/** A5d bounded asynchronous COPY/FILL/list DMA engine constants.
  *
  * The engine consumes 64-byte descriptors from a host-configured physical
  * memory ring and writes 32-byte completion records to a completion ring.
  * Descriptor words 0..6 match the CP COPY/FILL ABI (`CopyEngine.scala`,
  * `docs/cp-abi.md` §5.1) with one additive DMA opcode field in mode bits
  * [9:8]: 0 = COPY, 1 = FILL, 2/3 reserved and rejected.  Mode bits [2:0] keep
  * the CP meaning (bit0 FILL byte pattern, bit1 scatter-gather list, bit2 COPY
  * strict no-overlap); all other mode bits are reserved zero.  List entries
  * are CP-format 64-byte descriptors (no opcode bits); nested lists, reserved
  * words, out-of-range addresses/lengths, strict overlap, entry total length
  * over 64 KiB and pairwise destination overlap are rejected before any entry
  * executes.
  *
  * Translation is deliberately not implemented: the master is physical, and
  * steering/control bits requesting translation are rejected loudly with fault
  * 0x5d rather than silently running untranslated.  The engine shares the top
  * memory arbiter/L2 path (so host-coherent writes and fenced compute/graphics
  * accesses are coherent at L2); ordering within the ring is strict FIFO, and
  * a completion record is written through the same ordered master before the
  * ring head, completion/fence ack or interrupt is released.
  */
object DmaCopy {
  val DescriptorBytes = 64
  val CompletionBytes = 32
  val ModeOpShift = 8
  val ModeOpMask = 0x300
  val OpCopy = 0
  val OpFill = 1
  val OpcodeCopy = 3
  val OpcodeFill = 4
  val CompletionMagic = 0x414D4431L // "1DMA" little-endian bytes
  val QueueContexts = 2
  val MultiQueueCap = 0x40024001L // max KiB 64, queue contexts 2, desc 64, v1
  val MaxRingBytes = 16 * 1024 * 1024
  val MaxCqBytes = 16 * 1024 * 1024
  val MaxBytes = CopyEngine.MaxBytes
  val MaxListEntries = CopyEngine.MaxListEntries
  val FaultBadDesc = 0x57
  val FaultBadArg = 0x58
  val FaultOverlap = 0x59
  val FaultVmSrc = 0x5a
  val FaultVmDst = 0x5b
  val FaultUnsupported = 0x5d
  val FaultBadConfig = 0x5e
  // Config/control fault detail field values (LAST_FAULT[23:16]).
  val CfgDetailUnsupported = 1
  val CfgDetailReservedCtl = 2
  val CfgDetailCfgBusy = 3
  val CfgDetailWipeBusy = 4
  val CfgDetailDoorbell = 5
  val CfgDetailReservedCmd = 6
}

/** Block-flow-safe name for the [[CopyEngine]] instance inside [[DmaEngine]].
  * The CP block file already defines `CopyEngine`; the top file must not
  * define a second module with that symbol (docs/20 §2.1/§2.3). */
class DmaCopyEngine(c: AuroraConfig) extends CopyEngine(c) {
  override def desiredName = "DmaCopyEngine"
}

/** A5d/A5d.3 independent bounded asynchronous COPY/FILL/list DMA queue.
  *
  * One active descriptor at a time, strict FIFO ring execution, one shared
  * 64-byte-line memory master for descriptor/list fetches, COPY/FILL data
  * lines, and completion-record stores, and a bounded CopyEngine for the
  * byte-exact single-command/list-entry execution semantics. Two instances
  * are wrapped by [[DmaEngine]] with independent rings/completion rings/
  * fences/IRQ/fault state and fair round-robin descriptor scheduling over
  * the shared serialized physical transfer path.
  */
class DmaQueueEngine(c: AuroraConfig) extends Module {
  require(c.dataBits == 512, "DmaQueueEngine expects 64-byte memory lines")

  val io = IO(new Bundle {
    val host = Flipped(new HostBus)
    val mem = new AuroraMemPort(c)
    val clockCount = Input(UInt(64.W))
    val gpuBusyCompute = Input(Bool())
    val gpuBusyGraphics = Input(Bool())
    val allowStart = Input(Bool())
    val engineBusy = Input(Bool())
    val startable = Output(Bool())
    val active = Output(Bool())
    /** G4.2g.3 COPY/FILL data-line cache-policy hints (0 inherit global). */
    val copyReadPolicy = Input(UInt(3.W))
    val copyWritePolicy = Input(UInt(3.W))
    val irq = Output(Bool())
  })

  // --------------------------------------------------------------- helpers
  def pow2(v: UInt): Bool = v =/= 0.U && ((v & (v - 1.U)) === 0.U)
  val addrLimit = (BigInt(1) << c.addrBits).U((c.addrBits + 1).W)
  def fitsAddr(v: UInt): Bool = v(63, c.addrBits) === 0.U
  def zeroExt(x: UInt): UInt = Cat(0.U((64 - c.addrBits).W), x)

  // ------------------------------------------------------------- registers
  val enable = RegInit(false.B)
  val irqMask = RegInit(0.U(4.W))
  val irqStatus = RegInit(0.U(4.W))
  val ringBase = RegInit(0.U(64.W))
  val ringSize = RegInit(0.U(32.W))
  val ringHead = RegInit(0.U(32.W))
  val ringTail = RegInit(0.U(32.W))
  val doorbells = RegInit(0.U(32.W))
  val rejects = RegInit(0.U(32.W))
  val fenceSeq = RegInit(0.U(64.W))
  val completedSeq = RegInit(0.U(64.W))
  val cqBase = RegInit(0.U(64.W))
  val cqSize = RegInit(0.U(32.W))
  val cqTail = RegInit(0.U(32.W))
  val cqCount = RegInit(0.U(32.W))
  val cqNextSeq = RegInit(1.U(32.W))
  val cqLastRecord = RegInit(0.U(32.W))
  val cqFaults = RegInit(0.U(32.W))
  val completions = RegInit(0.U(32.W))
  val aborts = RegInit(0.U(32.W))
  val faultCount = RegInit(0.U(32.W))
  val lastFault = RegInit(0.U(32.W))
  val lastFaultAddr = RegInit(0.U(64.W))
  val lastDesc = RegInit(0.U(64.W))
  val lastSrc = RegInit(0.U(64.W))
  val lastDst = RegInit(0.U(64.W))
  val lastLen = RegInit(0.U(32.W))
  val lastBytes = RegInit(0.U(32.W))
  val lastCycles = RegInit(0.U(32.W))
  val lastOp = RegInit(0.U(32.W))
  val bytesCopied = RegInit(0.U(32.W))
  val bytesFilled = RegInit(0.U(32.W))
  val lineReads = RegInit(0.U(32.W))
  val lineWrites = RegInit(0.U(32.W))
  val listCmds = RegInit(0.U(32.W))
  val listEntries = RegInit(0.U(32.W))
  val activeCycles = RegInit(0.U(32.W))
  val overlapCompute = RegInit(0.U(32.W))
  val overlapGraphics = RegInit(0.U(32.W))
  val faultSticky = RegInit(false.B)
  val abortedLast = RegInit(false.B)

  // Main FSM.
  val mIdle :: mFetchReq :: mFetchWait :: mDecode :: mListReq0 :: mListWait0 :: mListReq1 :: mListWait1 :: mListDecode :: mEntryStart :: mExec :: mOpDone :: mCQReq :: mCQWait :: mFinalize :: Nil = Enum(15)
  val state = RegInit(mIdle)

  val descWords = RegInit(VecInit(Seq.fill(16)(0.U(32.W))))
  def dword(i: Int): UInt = descWords(i)
  def du64(i: Int): UInt = Cat(descWords(i + 1), descWords(i))
  val curSlotAddr = RegInit(0.U(c.addrBits.W))

  // Active descriptor metadata/evidence.
  val opStartCycle = RegInit(0.U(64.W))
  val opIsFill = RegInit(false.B)
  val opIsList = RegInit(false.B)
  val opByteFill = RegInit(false.B)
  val opStrict = RegInit(false.B)
  val opSrc = RegInit(0.U(64.W))
  val opDst = RegInit(0.U(64.W))
  val opLen = RegInit(0.U(32.W))
  val opPattern = RegInit(0.U(32.W))
  val opMode = RegInit(0.U(32.W))
  val opListCount = RegInit(0.U(8.W))
  val opListAddr = RegInit(0.U(c.addrBits.W))
  val opListIndex = RegInit(0.U(8.W))
  val opTotalBytes = RegInit(0.U(32.W))
  val opLinesRead = RegInit(0.U(32.W))
  val opLinesWritten = RegInit(0.U(32.W))
  val opFault = RegInit(false.B)
  val opFaultCode = RegInit(0.U(8.W))
  val opFaultAddr = RegInit(0.U(64.W))
  val opFaultAccess = RegInit(0.U(2.W))
  val opFaultDetail = RegInit(0.U(8.W))
  val cqRecordFlag = RegInit(false.B)

  // Validated scatter-gather entries.
  val listSrc = RegInit(VecInit(Seq.fill(DmaCopy.MaxListEntries)(0.U(c.addrBits.W))))
  val listDst = RegInit(VecInit(Seq.fill(DmaCopy.MaxListEntries)(0.U(c.addrBits.W))))
  val listLen = RegInit(VecInit(Seq.fill(DmaCopy.MaxListEntries)(0.U(32.W))))
  val listPattern = RegInit(VecInit(Seq.fill(DmaCopy.MaxListEntries)(0.U(32.W))))
  val listByteFill = RegInit(VecInit(Seq.fill(DmaCopy.MaxListEntries)(false.B)))
  val listBackward = RegInit(VecInit(Seq.fill(DmaCopy.MaxListEntries)(false.B)))
  val listIdx = RegInit(0.U(8.W))
  val listTotalLen = RegInit(0.U(32.W))
  val execCount = RegInit(0.U(8.W))
  val execIndex = RegInit(0.U(8.W))

  // CopyEngine execution wrapper.
  val copyEng = Module(new DmaCopyEngine(c))
  val copyReqReg = RegInit(0.U.asTypeOf(new CopyEngineReq(c)))
  val adIdle :: adReq :: adWait :: adResp :: Nil = Enum(4)
  val adState = RegInit(adIdle)
  val adReqReg = RegInit(0.U.asTypeOf(new CopyLineReq(c)))
  val adRespData = RegInit(0.U(c.dataBits.W))

  // --------------------------------------------------- host write decoding
  val busy = state =/= mIdle
  val ctlWrite = io.host.valid && io.host.write &&
    io.host.addr === HostRegs.DMA_CTL.U(16.W)
  val cmdWrite = io.host.valid && io.host.write &&
    io.host.addr === HostRegs.DMA_CMD.U(16.W)
  val doorbellWrite = io.host.valid && io.host.write &&
    io.host.addr === HostRegs.DMA_DOORBELL.U(16.W)
  val wregWrite = io.host.valid && io.host.write
  val ctlReserved = io.host.wdata(31, 2) =/= 0.U
  val ctlTrans = io.host.wdata(1)
  val ctlReservedUnsupported = ctlWrite && !ctlReserved && ctlTrans
  val ctlReservedBad = ctlWrite && ctlReserved
  val cmdReserved = io.host.wdata(31, 4) =/= 0.U
  val cmdReservedFault = cmdWrite && cmdReserved
  val cmdBits = io.host.wdata & 0xF.U
  val cmdResetReq = cmdWrite && !cmdReserved && cmdBits(2)
  val cmdWipeReq = cmdWrite && !cmdReserved && !cmdBits(2) && cmdBits(1)
  val cmdAbortReq = cmdWrite && !cmdReserved && !cmdBits(2) && !cmdBits(1) &&
    cmdBits(0)
  val cmdClearFault = cmdWrite && !cmdReserved && !cmdBits(2) && !cmdBits(1) &&
    !cmdBits(0) && cmdBits(3)
  val wipeBusyFault = cmdWipeReq && busy
  val wipePulse = cmdWipeReq && !busy
  val softResetPulse = cmdResetReq
  val disableAbort = ctlWrite && !ctlReserved && !ctlTrans &&
    enable && !io.host.wdata(0) && busy
  val abortNow = (cmdAbortReq && busy) || disableAbort

  // Config register writes are only accepted while idle.
  val cfgRegAddrWrite = wregWrite &&
    (io.host.addr === HostRegs.DMA_RING_BASE_LO.U(16.W) ||
     io.host.addr === HostRegs.DMA_RING_BASE_HI.U(16.W) ||
     io.host.addr === HostRegs.DMA_RING_SIZE.U(16.W) ||
     io.host.addr === HostRegs.DMA_CQ_BASE_LO.U(16.W) ||
     io.host.addr === HostRegs.DMA_CQ_BASE_HI.U(16.W) ||
     io.host.addr === HostRegs.DMA_CQ_SIZE.U(16.W))
  val cfgBusyFault = cfgRegAddrWrite && busy

  // Doorbell validation against the currently programmed physical rings.
  val ringSizeOk = pow2(ringSize) && ringSize >= 64.U &&
    ringSize <= DmaCopy.MaxRingBytes.U
  val ringBaseOk = fitsAddr(ringBase) && ringBase(5, 0) === 0.U &&
    (ringBase + ringSize.pad(64)) <= addrLimit.pad(64)
  val cqSizeOk = cqSize === 0.U || (pow2(cqSize) && cqSize >= 32.U &&
    cqSize <= DmaCopy.MaxCqBytes.U &&
    fitsAddr(cqBase) && cqBase(4, 0) === 0.U &&
    (cqBase + cqSize.pad(64)) <= addrLimit.pad(64))
  val newTail = io.host.wdata
  val tailOk = newTail(5, 0) === 0.U &&
    newTail >= ringTail && newTail >= ringHead &&
    (newTail - ringHead) <= ringSize
  val doorbellOk = doorbellWrite && enable && !faultSticky &&
    ringSizeOk && ringBaseOk && cqSizeOk && tailOk
  val doorbellFault = doorbellWrite && !doorbellOk

  val cfgFault = ctlReservedUnsupported || ctlReservedBad ||
    cmdReservedFault || wipeBusyFault || cfgBusyFault || doorbellFault
  val cfgFaultCode = Mux(ctlReservedUnsupported,
    DmaCopy.FaultUnsupported.U(8.W), DmaCopy.FaultBadConfig.U(8.W))
  val cfgFaultDetail = Mux(ctlReservedUnsupported,
    DmaCopy.CfgDetailUnsupported.U(8.W),
    Mux(ctlReservedBad, DmaCopy.CfgDetailReservedCtl.U(8.W),
      Mux(cmdReservedFault, DmaCopy.CfgDetailReservedCmd.U(8.W),
        Mux(wipeBusyFault, DmaCopy.CfgDetailWipeBusy.U(8.W),
          Mux(cfgBusyFault, DmaCopy.CfgDetailCfgBusy.U(8.W),
            DmaCopy.CfgDetailDoorbell.U(8.W))))))

  // ------------------------------------------------------ memory master mux
  val memReqValid = WireDefault(false.B)
  val memReqWrite = WireDefault(false.B)
  val memReqAddr = WireDefault(0.U(c.addrBits.W))
  val memReqData = WireDefault(0.U(c.dataBits.W))
  val memReqStrb = WireDefault(0.U((c.dataBits / 8).W))

  io.mem.req.valid := memReqValid
  io.mem.req.bits.write := memReqWrite
  io.mem.req.bits.addr := memReqAddr
  io.mem.req.bits.data := memReqData
  io.mem.req.bits.strb := memReqStrb
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.req.bits.sectorMask := MemSector.full(c)
  // G4.2g.3: only COPY/FILL data-line requests carry the configured request
  // policy hint; descriptor/list/CQ control traffic inherits global 0.
  io.mem.req.bits.cachePolicy :=
    Mux(adState === adReq, adReqReg.policy, 0.U)
  io.mem.resp.ready := true.B

  // CopyEngine line port adapter (execution states only).
  copyEng.io.start := state === mEntryStart
  copyEng.io.req := copyReqReg
  copyEng.io.readPolicy := io.copyReadPolicy
  copyEng.io.writePolicy := io.copyWritePolicy
  copyEng.io.abort := abortNow || softResetPulse || wipePulse ||
    (state =/= mExec && state =/= mEntryStart)
  copyEng.io.lineReq.ready := state === mExec && adState === adIdle && !abortNow
  copyEng.io.lineResp.valid := adState === adResp
  copyEng.io.lineResp.bits.data := adRespData
  copyEng.io.lineResp.bits.fault := false.B
  copyEng.io.lineResp.bits.faultCode := 0.U

  when(adState === adReq && !abortNow) {
    memReqValid := true.B
    memReqWrite := adReqReg.write
    memReqAddr := adReqReg.addr
    memReqData := adReqReg.data
    memReqStrb := adReqReg.strb
  }

  // ------------------------------------------- completion-record assembly
  // Ring slot addresses for control fetches.
  val ringOff = ringHead & (ringSize - 1.U)
  val ringSlotAddr = (ringBase(c.addrBits - 1, 0) +
    ringOff.pad(c.addrBits))(c.addrBits - 1, 0)
  val listEntryAddr = (opListAddr +
    (listIdx << 6).pad(c.addrBits))(c.addrBits - 1, 0)
  val listChunk1 = (listEntryAddr.pad(c.addrBits + 1) + 32.U)
  val descAddr64 = zeroExt(curSlotAddr)
  val listEntryAddr64 = zeroExt(listEntryAddr)
  val cqOff = cqTail & (cqSize - 1.U)
  val cqRecAddr = (cqBase(c.addrBits - 1, 0) +
    cqOff.pad(c.addrBits))(c.addrBits - 1, 0)
  val cqLineAddr = Cat(cqRecAddr(c.addrBits - 1, 6), 0.U(6.W))
  val recW0 = DmaCopy.CompletionMagic.U(32.W)
  val recW1 = Cat(0.U(6.W), opFaultAccess, opListIndex, opFaultCode,
    0.U(4.W), opStrict, opIsList, opIsFill, opFault)
  val recW2 = cqNextSeq
  val recW3 = descAddr64(31, 0)
  val recW4 = descAddr64(63, 32)
  val recW5 = opTotalBytes
  val recW6 = opFaultAddr(31, 0)
  val recW7 = opFaultAddr(63, 32)
  val recWords = Cat(recW7, recW6, recW5, recW4, recW3, recW2, recW1, recW0)
  val recDataBase = Cat(0.U((c.dataBits - 256).W), recWords)
  val recDataWide = recDataBase << 256
  val recDataShifted = Mux(cqRecAddr(5),
    recDataWide(c.dataBits - 1, 0), recDataBase)
  val recStrbBase = ((BigInt(1) << 32) - 1).U((c.dataBits / 8).W)
  val recStrbWide = recStrbBase << 32
  val recStrb = Mux(cqRecAddr(5),
    recStrbWide((c.dataBits / 8) - 1, 0), recStrbBase)
  val lastOpPacked = recW1

  // ---------------------------------------------------- host register writes
  when(wregWrite) {
    switch(io.host.addr) {
      is(HostRegs.DMA_CTL.U(16.W)) {
        when(!ctlReserved && !ctlTrans) {
          enable := io.host.wdata(0)
        }
      }
      is(HostRegs.DMA_IRQ_MASK.U(16.W)) {
        irqMask := io.host.wdata(3, 0)
      }
      is(HostRegs.DMA_IRQ_CLEAR.U(16.W)) {
        irqStatus := irqStatus & ~io.host.wdata(3, 0)
      }
      is(HostRegs.DMA_RING_BASE_LO.U(16.W)) {
        when(!busy) { ringBase := Cat(ringBase(63, 32), io.host.wdata) }
      }
      is(HostRegs.DMA_RING_BASE_HI.U(16.W)) {
        when(!busy) { ringBase := Cat(io.host.wdata, ringBase(31, 0)) }
      }
      is(HostRegs.DMA_RING_SIZE.U(16.W)) {
        when(!busy) { ringSize := io.host.wdata }
      }
      is(HostRegs.DMA_DOORBELL.U(16.W)) {
        when(doorbellOk) {
          ringTail := io.host.wdata
          doorbells := doorbells + 1.U
        }.otherwise {
          when(doorbellWrite) { rejects := rejects + 1.U }
        }
      }
      is(HostRegs.DMA_FENCE_SEQ_LO.U(16.W)) {
        fenceSeq := Cat(fenceSeq(63, 32), io.host.wdata)
      }
      is(HostRegs.DMA_FENCE_SEQ_HI.U(16.W)) {
        fenceSeq := Cat(io.host.wdata, fenceSeq(31, 0))
      }
      is(HostRegs.DMA_CQ_BASE_LO.U(16.W)) {
        when(!busy) { cqBase := Cat(cqBase(63, 32), io.host.wdata) }
      }
      is(HostRegs.DMA_CQ_BASE_HI.U(16.W)) {
        when(!busy) { cqBase := Cat(io.host.wdata, cqBase(31, 0)) }
      }
      is(HostRegs.DMA_CQ_SIZE.U(16.W)) {
        when(!busy) { cqSize := io.host.wdata }
      }
      is(HostRegs.DMA_CMD.U(16.W)) {
        when(cmdClearFault) {
          faultSticky := false.B
          abortedLast := false.B
        }
      }
    }
  }

  // ------------------------------------------------------------- main FSM
  // Host config/control faults are recorded as sticky config diagnostics.
  when(cfgFault) {
    faultSticky := true.B
    faultCount := faultCount + 1.U
    when(!doorbellWrite) { rejects := rejects + 1.U }
    lastFault := Cat(0.U(8.W), cfgFaultDetail, 1.U(8.W), cfgFaultCode)
    lastFaultAddr := 0.U
    irqStatus := irqStatus | 2.U(4.W)
  }

  // Adapter FSM.
  when(state =/= mExec && adState =/= adIdle) {
    adState := adIdle
  }.otherwise {
    switch(adState) {
      is(adIdle) {
        when(state === mExec && copyEng.io.lineReq.fire) {
          adReqReg := copyEng.io.lineReq.bits
          adState := adReq
        }
      }
      is(adReq) {
        when(io.mem.req.fire) { adState := adWait }
      }
      is(adWait) {
        when(io.mem.resp.valid) {
          adRespData := io.mem.resp.bits.data
          adState := adResp
        }
      }
      is(adResp) {
        when(copyEng.io.lineResp.ready) { adState := adIdle }
      }
    }
  }

  // Busy/active accounting (activeCycles/overlap are engine-wide views in
  // the legacy queue window; per-queue data/fault counters remain isolated).
  when(io.engineBusy) {
    activeCycles := activeCycles + 1.U
    when(io.gpuBusyCompute) { overlapCompute := overlapCompute + 1.U }
    when(io.gpuBusyGraphics) { overlapGraphics := overlapGraphics + 1.U }
  }

  switch(state) {
    is(mIdle) {
      when(io.allowStart && enable && !faultSticky && !abortedLast &&
           ringHead =/= ringTail) {
        curSlotAddr := ringSlotAddr
        opStartCycle := io.clockCount
        opIsFill := false.B
        opIsList := false.B
        opByteFill := false.B
        opStrict := false.B
        opSrc := 0.U
        opDst := 0.U
        opLen := 0.U
        opPattern := 0.U
        opMode := 0.U
        opListCount := 0.U
        opListAddr := 0.U
        opListIndex := 0.U
        opTotalBytes := 0.U
        opLinesRead := 0.U
        opLinesWritten := 0.U
        opFault := false.B
        opFaultCode := 0.U
        opFaultAddr := 0.U
        opFaultAccess := 0.U
        opFaultDetail := 0.U
        state := mFetchReq
      }
    }

    is(mFetchReq) {
      memReqValid := true.B
      memReqWrite := false.B
      memReqAddr := Cat(curSlotAddr(c.addrBits - 1, 6), 0.U(6.W))
      when(io.mem.req.fire) { state := mFetchWait }
    }

    is(mFetchWait) {
      when(io.mem.resp.valid) {
        for (i <- 0 until 16) {
          descWords(i) := io.mem.resp.bits.data(32 * i + 31, 32 * i)
        }
        state := mDecode
      }
    }

    is(mDecode) {
      val src64 = du64(0)
      val dst64 = du64(2)
      val len = dword(4)
      val pattern = dword(5)
      val mode = dword(6)
      val listCount = dword(7)
      val listAddr64 = du64(8)
      val op = mode(9, 8)
      val opBad = op(1)
      val isFillNow = op === DmaCopy.OpFill.U(2.W)
      val modeList = mode(1)
      val modeReserved = mode(31, 10).orR || mode(7, 3).orR
      val modeBad = Mux(isFillNow,
        modeReserved || opBad || mode(2) || (modeList && mode(0)),
        modeReserved || opBad || mode(0) || (modeList && mode(2)))
      val listTailZero = (10 until 16)
        .map(i => dword(i) === 0.U).reduce(_ && _)
      val nonListReservedZero = (7 until 16)
        .map(i => dword(i) === 0.U).reduce(_ && _)
      val listFieldsOk = src64 === 0.U && dst64 === 0.U && len === 0.U &&
        pattern === 0.U && listTailZero
      val listEnd = listAddr64(c.addrBits - 1, 0).pad(c.addrBits + 1) +
        (listCount << 6).pad(c.addrBits + 1)
      val listAddrOk = fitsAddr(listAddr64) &&
        listAddr64(CopyEngine.DescriptorAlignBits - 1, 0) === 0.U &&
        listCount >= 1.U && listCount <= CopyEngine.MaxListEntries.U &&
        listEnd <= addrLimit
      val fieldBad = Mux(modeList,
        modeBad || !listFieldsOk || !listAddrOk,
        modeBad || !nonListReservedZero ||
          Mux(isFillNow, src64 =/= 0.U, pattern =/= 0.U))
      val srcOk = fitsAddr(src64)
      val dstOk = fitsAddr(dst64)
      val lenOk = len <= CopyEngine.MaxBytes.U
      val srcEnd = src64(c.addrBits - 1, 0).pad(c.addrBits + 1) +
        len.pad(c.addrBits + 1)
      val dstEnd = dst64(c.addrBits - 1, 0).pad(c.addrBits + 1) +
        len.pad(c.addrBits + 1)
      val rangeOk = srcEnd <= addrLimit && dstEnd <= addrLimit
      val overlap = len =/= 0.U &&
        src64(c.addrBits - 1, 0).pad(c.addrBits + 1) < dstEnd &&
        dst64(c.addrBits - 1, 0).pad(c.addrBits + 1) < srcEnd
      val rejectOverlap = !isFillNow && mode(CopyEngine.ModeRejectOverlapBit)
      val overlapFault = rejectOverlap && overlap
      val backward = !isFillNow && overlap &&
        dst64(c.addrBits - 1, 0) > src64(c.addrBits - 1, 0)

      opSrc := src64
      opDst := dst64
      opLen := len
      opPattern := pattern
      opMode := mode
      opIsFill := isFillNow
      opIsList := modeList
      opByteFill := isFillNow && mode(CopyEngine.ModeByteFillBit)
      opStrict := mode(CopyEngine.ModeRejectOverlapBit)
      opListCount := listCount(7, 0)
      opListAddr := listAddr64(c.addrBits - 1, 0)
      opListIndex := 0.U

      when(fieldBad) {
        opFault := true.B
        opFaultCode := DmaCopy.FaultBadDesc.U
        opFaultAddr := Mux(modeList, descAddr64, descAddr64)
        opFaultAccess := 1.U
        state := mOpDone
      }.elsewhen(modeList) {
        listIdx := 0.U
        listTotalLen := 0.U
        state := mListReq0
      }.elsewhen(!srcOk) {
        opFault := true.B
        opFaultCode := DmaCopy.FaultBadArg.U
        opFaultAddr := src64
        opFaultAccess := 1.U
        state := mOpDone
      }.elsewhen(!dstOk) {
        opFault := true.B
        opFaultCode := DmaCopy.FaultBadArg.U
        opFaultAddr := dst64
        opFaultAccess := 2.U
        state := mOpDone
      }.elsewhen(!lenOk || !rangeOk) {
        val badAddr = Mux(rangeOk, descAddr64,
          Mux(srcEnd > addrLimit, src64, dst64))
        val badAccess = Mux(!rangeOk && !(srcEnd > addrLimit), 2.U, 1.U)
        opFault := true.B
        opFaultCode := DmaCopy.FaultBadArg.U
        opFaultAddr := badAddr
        opFaultAccess := badAccess
        state := mOpDone
      }.elsewhen(overlapFault) {
        opFault := true.B
        opFaultCode := DmaCopy.FaultOverlap.U
        opFaultAddr := dst64
        opFaultAccess := 2.U
        state := mOpDone
      }.otherwise {
        copyReqReg.isFill := isFillNow
        copyReqReg.src := src64(c.addrBits - 1, 0)
        copyReqReg.dst := dst64(c.addrBits - 1, 0)
        copyReqReg.size := len
        copyReqReg.pattern := pattern
        copyReqReg.byteFill := isFillNow &&
          mode(CopyEngine.ModeByteFillBit)
        copyReqReg.backward := backward
        execCount := 1.U
        execIndex := 0.U
        state := mEntryStart
      }
    }

    is(mListReq0) {
      memReqValid := true.B
      memReqWrite := false.B
      memReqAddr := Cat(listEntryAddr(c.addrBits - 1, 6), 0.U(6.W))
      when(io.mem.req.fire) { state := mListWait0 }
    }

    is(mListWait0) {
      when(io.mem.resp.valid) {
        val half = Mux(listEntryAddr(5),
          io.mem.resp.bits.data(511, 256),
          io.mem.resp.bits.data(255, 0))
        for (i <- 0 until 8) {
          descWords(i) := half(32 * i + 31, 32 * i)
        }
        state := mListReq1
      }
    }

    is(mListReq1) {
      memReqValid := true.B
      memReqWrite := false.B
      memReqAddr := Cat(listChunk1(c.addrBits - 1, 6), 0.U(6.W))
      when(io.mem.req.fire) { state := mListWait1 }
    }

    is(mListWait1) {
      when(io.mem.resp.valid) {
        val half = Mux(listChunk1(5),
          io.mem.resp.bits.data(511, 256),
          io.mem.resp.bits.data(255, 0))
        for (i <- 0 until 8) {
          descWords(8 + i) := half(32 * i + 31, 32 * i)
        }
        state := mListDecode
      }
    }

    is(mListDecode) {
      val esrc64 = du64(0)
      val edst64 = du64(2)
      val elen = dword(4)
      val epat = dword(5)
      val emode = dword(6)
      val entryAddr = listEntryAddr64
      val reservedZero = (7 until 16)
        .map(i => dword(i) === 0.U).reduce(_ && _)
      val emodeBad = Mux(opIsFill,
        emode(31, 1) =/= 0.U,
        emode(1, 0) =/= 0.U || emode(31, 3) =/= 0.U)
      val fieldBad = emodeBad || !reservedZero ||
        Mux(opIsFill, esrc64 =/= 0.U, epat =/= 0.U)
      val esrcOk = fitsAddr(esrc64)
      val edstOk = fitsAddr(edst64)
      val elenOk = elen <= CopyEngine.MaxBytes.U
      val esrcEnd = esrc64(c.addrBits - 1, 0).pad(c.addrBits + 1) +
        elen.pad(c.addrBits + 1)
      val edstEnd = edst64(c.addrBits - 1, 0).pad(c.addrBits + 1) +
        elen.pad(c.addrBits + 1)
      val rangeOk = esrcEnd <= addrLimit && edstEnd <= addrLimit
      val totalSum = listTotalLen.pad(33) + elen.pad(33)
      val totalOk = totalSum <= CopyEngine.MaxBytes.U(33.W)
      val esrc = esrc64(c.addrBits - 1, 0)
      val edst = edst64(c.addrBits - 1, 0)
      val eOverlap = elen =/= 0.U &&
        esrc.pad(c.addrBits + 1) < edstEnd &&
        edst.pad(c.addrBits + 1) < esrcEnd
      val strict = !opIsFill && emode(CopyEngine.ModeRejectOverlapBit)
      val prevOverlap = (0 until CopyEngine.MaxListEntries).map { j =>
        val pDst = listDst(j).pad(c.addrBits + 1)
        val pEnd = pDst + listLen(j).pad(c.addrBits + 1)
        val active = j.U(8.W) < listIdx && elen =/= 0.U &&
          listLen(j) =/= 0.U
        active && edst.pad(c.addrBits + 1) < pEnd && pDst < edstEnd
      }.reduce(_ || _)
      val backward = !opIsFill && eOverlap && edst > esrc
      val eByteFill = opIsFill && emode(CopyEngine.ModeByteFillBit)
      val lastEntry = listIdx + 1.U === opListCount

      when(fieldBad) {
        opFault := true.B
        opFaultCode := DmaCopy.FaultBadDesc.U
        opFaultAddr := entryAddr
        opFaultAccess := 1.U
        opListIndex := listIdx
        opFaultDetail := listIdx
        state := mOpDone
      }.elsewhen(!esrcOk) {
        opFault := true.B
        opFaultCode := DmaCopy.FaultBadArg.U
        opFaultAddr := esrc64
        opFaultAccess := 1.U
        opListIndex := listIdx
        opFaultDetail := listIdx
        state := mOpDone
      }.elsewhen(!edstOk) {
        opFault := true.B
        opFaultCode := DmaCopy.FaultBadArg.U
        opFaultAddr := edst64
        opFaultAccess := 2.U
        opListIndex := listIdx
        opFaultDetail := listIdx
        state := mOpDone
      }.elsewhen(!elenOk || !rangeOk || !totalOk) {
        val badAddr = Mux(!rangeOk,
          Mux(esrcEnd > addrLimit, esrc64, edst64), entryAddr)
        val badAccess = Mux(!rangeOk,
          Mux(!(esrcEnd > addrLimit), 2.U, 1.U), 1.U)
        opFault := true.B
        opFaultCode := DmaCopy.FaultBadArg.U
        opFaultAddr := badAddr
        opFaultAccess := badAccess
        opListIndex := listIdx
        opFaultDetail := listIdx
        state := mOpDone
      }.elsewhen(prevOverlap) {
        opFault := true.B
        opFaultCode := DmaCopy.FaultOverlap.U
        opFaultAddr := edst64
        opFaultAccess := 2.U
        opListIndex := listIdx
        opFaultDetail := listIdx
        state := mOpDone
      }.elsewhen(strict && eOverlap) {
        opFault := true.B
        opFaultCode := DmaCopy.FaultOverlap.U
        opFaultAddr := edst64
        opFaultAccess := 2.U
        opListIndex := listIdx
        opFaultDetail := listIdx
        state := mOpDone
      }.otherwise {
        listSrc(listIdx(3, 0)) := esrc
        listDst(listIdx(3, 0)) := edst
        listLen(listIdx(3, 0)) := elen
        listPattern(listIdx(3, 0)) := epat
        listByteFill(listIdx(3, 0)) := eByteFill
        listBackward(listIdx(3, 0)) := backward
        listTotalLen := listTotalLen + elen
        when(lastEntry) {
          execCount := opListCount
          execIndex := 0.U
          copyReqReg.isFill := opIsFill
          copyReqReg.src := Mux(listIdx === 0.U, esrc, listSrc(0))
          copyReqReg.dst := Mux(listIdx === 0.U, edst, listDst(0))
          copyReqReg.size := Mux(listIdx === 0.U, elen, listLen(0))
          copyReqReg.pattern := Mux(listIdx === 0.U, epat,
            listPattern(0))
          copyReqReg.byteFill := Mux(listIdx === 0.U, eByteFill,
            listByteFill(0))
          copyReqReg.backward := Mux(listIdx === 0.U, backward,
            listBackward(0))
          state := mEntryStart
        }.otherwise {
          listIdx := listIdx + 1.U
          state := mListReq0
        }
      }
    }

    is(mEntryStart) {
      state := mExec
    }

    is(mExec) {
      when(copyEng.io.fault) {
        val totalB = opTotalBytes + copyEng.io.bytesDone
        val totalR = opLinesRead + copyEng.io.linesRead
        val totalW = opLinesWritten + copyEng.io.linesWritten
        opTotalBytes := totalB
        opLinesRead := totalR
        opLinesWritten := totalW
        opFault := true.B
        opFaultCode := Mux(copyEng.io.faultIsDst,
          DmaCopy.FaultVmDst.U(8.W), DmaCopy.FaultVmSrc.U(8.W))
        opFaultAddr := zeroExt(copyEng.io.faultAddr)
        opFaultAccess := Mux(copyEng.io.faultIsDst, 2.U, 1.U)
        opFaultDetail := copyEng.io.faultDetail
        opListIndex := execIndex
        state := mOpDone
      }.elsewhen(copyEng.io.done) {
        val totalB = opTotalBytes + copyEng.io.bytesDone
        val totalR = opLinesRead + copyEng.io.linesRead
        val totalW = opLinesWritten + copyEng.io.linesWritten
        opTotalBytes := totalB
        opLinesRead := totalR
        opLinesWritten := totalW
        when(opIsList && (execIndex + 1.U) < execCount) {
          val nextIdx = execIndex + 1.U
          execIndex := nextIdx
          copyReqReg.isFill := opIsFill
          copyReqReg.src := listSrc(nextIdx(3, 0))
          copyReqReg.dst := listDst(nextIdx(3, 0))
          copyReqReg.size := listLen(nextIdx(3, 0))
          copyReqReg.pattern := listPattern(nextIdx(3, 0))
          copyReqReg.byteFill := listByteFill(nextIdx(3, 0))
          copyReqReg.backward := listBackward(nextIdx(3, 0))
          state := mEntryStart
        }.otherwise {
          state := mOpDone
        }
      }
    }

    is(mOpDone) {
      when(cqSize =/= 0.U) {
        cqRecordFlag := true.B
        state := mCQReq
      }.otherwise {
        cqRecordFlag := false.B
        state := mFinalize
      }
    }

    is(mCQReq) {
      memReqValid := true.B
      memReqWrite := true.B
      memReqAddr := cqLineAddr
      memReqData := recDataShifted
      memReqStrb := recStrb
      when(io.mem.req.fire) { state := mCQWait }
    }

    is(mCQWait) {
      when(io.mem.resp.valid) { state := mFinalize }
    }

    is(mFinalize) {
      lastDesc := descAddr64
      lastSrc := opSrc
      lastDst := opDst
      lastLen := opLen
      lastBytes := opTotalBytes
      lastCycles := (io.clockCount - opStartCycle)(31, 0)
      lastOp := lastOpPacked
      when(cqRecordFlag) {
        cqCount := cqCount + 1.U
        cqNextSeq := cqNextSeq + 1.U
        cqTail := cqTail + DmaCopy.CompletionBytes.U
        cqLastRecord := recW1
      }
      when(opFault) {
        faultSticky := true.B
        faultCount := faultCount + 1.U
        lastFaultAddr := opFaultAddr
        lastFault := Cat(
          Mux(opIsFill, DmaCopy.OpcodeFill.U(8.W),
            DmaCopy.OpcodeCopy.U(8.W)),
          opFaultDetail, 0.U(8.W), opFaultCode)
        irqStatus := irqStatus | 2.U(4.W)
      }.otherwise {
        completions := completions + 1.U
        completedSeq := completedSeq + 1.U
        ringHead := ringHead + DmaCopy.DescriptorBytes.U
        bytesCopied := bytesCopied +
          Mux(opIsFill, 0.U(32.W), opTotalBytes)
        bytesFilled := bytesFilled +
          Mux(opIsFill, opTotalBytes, 0.U(32.W))
        lineReads := lineReads + opLinesRead
        lineWrites := lineWrites + opLinesWritten
        when(opIsList) {
          listCmds := listCmds + 1.U
          listEntries := listEntries + execCount.pad(32)
        }
        irqStatus := irqStatus | 1.U(4.W) |
          Mux(fenceSeq =/= 0.U && (completedSeq + 1.U) >= fenceSeq,
            4.U(4.W), 0.U(4.W))
      }
      state := mIdle
    }
  }

  // Abort active operation: no completion record/head advance; ring retry.
  when(abortNow) {
    state := mIdle
    adState := adIdle
    aborts := aborts + 1.U
    abortedLast := true.B
    irqStatus := irqStatus | 8.U(4.W)
  }

  // Runtime wipe (idle only): clears ring/completion/fence/evidence/counters
  // while retaining the programmed ring/CQ geometry, enable and IRQ mask.
  when(wipePulse) {
    state := mIdle
    adState := adIdle
    ringHead := 0.U
    ringTail := 0.U
    completedSeq := 0.U
    fenceSeq := 0.U
    cqTail := 0.U
    cqCount := 0.U
    cqNextSeq := 1.U
    cqLastRecord := 0.U
    cqFaults := 0.U
    doorbells := 0.U
    rejects := 0.U
    completions := 0.U
    aborts := 0.U
    faultCount := 0.U
    lastFault := 0.U
    lastFaultAddr := 0.U
    lastDesc := 0.U
    lastSrc := 0.U
    lastDst := 0.U
    lastLen := 0.U
    lastBytes := 0.U
    lastCycles := 0.U
    lastOp := 0.U
    bytesCopied := 0.U
    bytesFilled := 0.U
    lineReads := 0.U
    lineWrites := 0.U
    listCmds := 0.U
    listEntries := 0.U
    activeCycles := 0.U
    overlapCompute := 0.U
    overlapGraphics := 0.U
    faultSticky := false.B
    abortedLast := false.B
    irqStatus := 0.U
  }

  // Soft reset: clears every engine register including configuration/counters.
  when(softResetPulse) {
    state := mIdle
    adState := adIdle
    enable := false.B
    irqMask := 0.U
    irqStatus := 0.U
    ringBase := 0.U
    ringSize := 0.U
    ringHead := 0.U
    ringTail := 0.U
    doorbells := 0.U
    rejects := 0.U
    fenceSeq := 0.U
    completedSeq := 0.U
    cqBase := 0.U
    cqSize := 0.U
    cqTail := 0.U
    cqCount := 0.U
    cqNextSeq := 1.U
    cqLastRecord := 0.U
    cqFaults := 0.U
    completions := 0.U
    aborts := 0.U
    faultCount := 0.U
    lastFault := 0.U
    lastFaultAddr := 0.U
    lastDesc := 0.U
    lastSrc := 0.U
    lastDst := 0.U
    lastLen := 0.U
    lastBytes := 0.U
    lastCycles := 0.U
    lastOp := 0.U
    bytesCopied := 0.U
    bytesFilled := 0.U
    lineReads := 0.U
    lineWrites := 0.U
    listCmds := 0.U
    listEntries := 0.U
    activeCycles := 0.U
    overlapCompute := 0.U
    overlapGraphics := 0.U
    faultSticky := false.B
    abortedLast := false.B
    opFault := false.B
    opFaultCode := 0.U
    opFaultAddr := 0.U
    opFaultAccess := 0.U
    opFaultDetail := 0.U
    cqRecordFlag := false.B
  }

  // ------------------------------------------------------------ host reads
  val irqLine = (irqStatus & irqMask).orR
  io.irq := irqLine
  val cqConfigured = cqSize =/= 0.U
  val pending = ringHead =/= ringTail
  val statusWord = Cat(0.U(24.W), abortedLast, lastOp(0), cqConfigured,
    pending, irqLine, faultSticky, busy, enable)

  val rdata = WireDefault(0.U(32.W))
  when(io.host.valid && !io.host.write) {
    switch(io.host.addr) {
      is(HostRegs.DMA_CAP.U(16.W)) {
        rdata := Cat((DmaCopy.MaxBytes / 1024).U(8.W),
          DmaCopy.MaxListEntries.U(8.W), DmaCopy.DescriptorBytes.U(8.W),
          1.U(8.W))
      }
      is(HostRegs.DMA_CTL.U(16.W)) { rdata := Cat(0.U(31.W), enable) }
      is(HostRegs.DMA_STATUS.U(16.W)) { rdata := statusWord }
      is(HostRegs.DMA_IRQ_STATUS.U(16.W)) { rdata := irqStatus.pad(32) }
      is(HostRegs.DMA_IRQ_MASK.U(16.W)) { rdata := irqMask.pad(32) }
      is(HostRegs.DMA_RING_BASE_LO.U(16.W)) { rdata := ringBase(31, 0) }
      is(HostRegs.DMA_RING_BASE_HI.U(16.W)) { rdata := ringBase(63, 32) }
      is(HostRegs.DMA_RING_SIZE.U(16.W)) { rdata := ringSize }
      is(HostRegs.DMA_RING_TAIL.U(16.W)) { rdata := ringTail }
      is(HostRegs.DMA_RING_HEAD.U(16.W)) { rdata := ringHead }
      is(HostRegs.DMA_DOORBELLS.U(16.W)) { rdata := doorbells }
      is(HostRegs.DMA_REJECTS.U(16.W)) { rdata := rejects }
      is(HostRegs.DMA_FENCE_SEQ_LO.U(16.W)) { rdata := fenceSeq(31, 0) }
      is(HostRegs.DMA_FENCE_SEQ_HI.U(16.W)) { rdata := fenceSeq(63, 32) }
      is(HostRegs.DMA_FENCE_ACK_LO.U(16.W)) {
        rdata := completedSeq(31, 0)
      }
      is(HostRegs.DMA_FENCE_ACK_HI.U(16.W)) {
        rdata := completedSeq(63, 32)
      }
      is(HostRegs.DMA_CQ_BASE_LO.U(16.W)) { rdata := cqBase(31, 0) }
      is(HostRegs.DMA_CQ_BASE_HI.U(16.W)) { rdata := cqBase(63, 32) }
      is(HostRegs.DMA_CQ_SIZE.U(16.W)) { rdata := cqSize }
      is(HostRegs.DMA_CQ_TAIL.U(16.W)) { rdata := cqTail }
      is(HostRegs.DMA_CQ_COUNT.U(16.W)) { rdata := cqCount }
      is(HostRegs.DMA_CQ_SEQ.U(16.W)) { rdata := cqNextSeq }
      is(HostRegs.DMA_CQ_LAST_RECORD.U(16.W)) { rdata := cqLastRecord }
      is(HostRegs.DMA_CQ_FAULTS.U(16.W)) { rdata := cqFaults }
      is(HostRegs.DMA_COMPLETIONS.U(16.W)) { rdata := completions }
      is(HostRegs.DMA_ABORTS.U(16.W)) { rdata := aborts }
      is(HostRegs.DMA_FAULT_COUNT.U(16.W)) { rdata := faultCount }
      is(HostRegs.DMA_LAST_FAULT.U(16.W)) { rdata := lastFault }
      is(HostRegs.DMA_LAST_FAULT_ADDR_LO.U(16.W)) {
        rdata := lastFaultAddr(31, 0)
      }
      is(HostRegs.DMA_LAST_FAULT_ADDR_HI.U(16.W)) {
        rdata := lastFaultAddr(63, 32)
      }
      is(HostRegs.DMA_LAST_DESC_LO.U(16.W)) { rdata := lastDesc(31, 0) }
      is(HostRegs.DMA_LAST_DESC_HI.U(16.W)) { rdata := lastDesc(63, 32) }
      is(HostRegs.DMA_LAST_SRC_LO.U(16.W)) { rdata := lastSrc(31, 0) }
      is(HostRegs.DMA_LAST_SRC_HI.U(16.W)) { rdata := lastSrc(63, 32) }
      is(HostRegs.DMA_LAST_DST_LO.U(16.W)) { rdata := lastDst(31, 0) }
      is(HostRegs.DMA_LAST_DST_HI.U(16.W)) { rdata := lastDst(63, 32) }
      is(HostRegs.DMA_LAST_LEN.U(16.W)) { rdata := lastLen }
      is(HostRegs.DMA_LAST_BYTES.U(16.W)) { rdata := lastBytes }
      is(HostRegs.DMA_LAST_CYCLES.U(16.W)) { rdata := lastCycles }
      is(HostRegs.DMA_LAST_OP.U(16.W)) { rdata := lastOp }
      is(HostRegs.DMA_BYTES_COPIED.U(16.W)) { rdata := bytesCopied }
      is(HostRegs.DMA_BYTES_FILLED.U(16.W)) { rdata := bytesFilled }
      is(HostRegs.DMA_LINE_READS.U(16.W)) { rdata := lineReads }
      is(HostRegs.DMA_LINE_WRITES.U(16.W)) { rdata := lineWrites }
      is(HostRegs.DMA_LIST_CMDS.U(16.W)) { rdata := listCmds }
      is(HostRegs.DMA_LIST_ENTRIES.U(16.W)) { rdata := listEntries }
      is(HostRegs.DMA_ACTIVE_CYCLES.U(16.W)) { rdata := activeCycles }
      is(HostRegs.DMA_OVERLAP_COMPUTE_CYCLES.U(16.W)) {
        rdata := overlapCompute
      }
      is(HostRegs.DMA_OVERLAP_GRAPHICS_CYCLES.U(16.W)) {
        rdata := overlapGraphics
      }
    }
  }
  io.host.rdata := rdata
  io.host.ready := true.B
  io.startable := enable && !faultSticky && !abortedLast &&
    ringHead =/= ringTail
  io.active := busy
}

/** A5d.3 two-queue bounded asynchronous COPY/FILL/list DMA wrapper.
  *
  * Two [[DmaQueueEngine]] instances own independent physical descriptor
  * rings, completion rings, fences, IRQ/status/fault latches and counters.
  * They share one serialized 64-byte-line memory master via a fair
  * descriptor-level round-robin scheduler: only one descriptor executes at
  * a time globally (so no queue-vs-queue same-line race), each queue stays
  * strict FIFO within its own ring, and a fault latched in one queue halts
  * only that queue while the other continues. Queue 0 keeps the legacy
  * `DMA_*` window unchanged; queue 1 is reached through the compact
  * `DMAQ_*` window (`0x27e0..0x283f`). The disabled reset state emits no
  * memory/arbiter traffic.
  */
class DmaEngine(c: AuroraConfig) extends Module {
  require(c.dataBits == 512, "DmaEngine expects 64-byte memory lines")

  val io = IO(new Bundle {
    val host = Flipped(new HostBus)
    val mem = new AuroraMemPort(c)
    val clockCount = Input(UInt(64.W))
    val gpuBusyCompute = Input(Bool())
    val gpuBusyGraphics = Input(Bool())
    /** G4.2g.3 COPY/FILL data-line cache-policy hints (0 inherit global). */
    val copyReadPolicy = Input(UInt(3.W))
    val copyWritePolicy = Input(UInt(3.W))
    val irq = Output(Bool())
    /** G4.4.4a opt-in coherent-I/O participation (only with `c.cohIo`): a
      * pulse requests quiescence of both copy queues (they have no local data
      * cache), and `cohAck` pulses once both queues are idle. */
    val cohInvalidate = if (c.cohIo) Some(Input(Bool())) else None
    val cohAck = if (c.cohIo) Some(Output(Bool())) else None
  })

  val q0 = Module(new DmaQueueEngine(c))
  val q1 = Module(new DmaQueueEngine(c))

  val q0Host = io.host.valid &&
    io.host.addr >= HostRegs.DMA_BASE.U(16.W) &&
    io.host.addr < HostRegs.DMA_END.U(16.W)
  val q1Host = io.host.valid &&
    io.host.addr >= HostRegs.DMAQ_BASE.U(16.W) &&
    io.host.addr < HostRegs.DMAQ_END.U(16.W)
  val q1Addr = Mux(io.host.addr === HostRegs.DMAQ_LAST_FAULT.U(16.W),
    HostRegs.DMA_LAST_FAULT.U(16.W),
    io.host.addr - HostRegs.DMAQ_BASE.U(16.W) + HostRegs.DMA_BASE.U(16.W))

  q0.io.host.valid := q0Host
  q0.io.host.write := io.host.write
  q0.io.host.addr := io.host.addr
  q0.io.host.wdata := io.host.wdata
  q0.io.clockCount := io.clockCount
  q0.io.gpuBusyCompute := io.gpuBusyCompute
  q0.io.gpuBusyGraphics := io.gpuBusyGraphics
  q0.io.copyReadPolicy := io.copyReadPolicy
  q0.io.copyWritePolicy := io.copyWritePolicy
  q0.io.engineBusy := q0.io.active || q1.io.active

  q1.io.host.valid := q1Host
  q1.io.host.write := io.host.write
  q1.io.host.addr := q1Addr
  q1.io.host.wdata := io.host.wdata
  q1.io.clockCount := io.clockCount
  q1.io.gpuBusyCompute := io.gpuBusyCompute
  q1.io.gpuBusyGraphics := io.gpuBusyGraphics
  q1.io.copyReadPolicy := io.copyReadPolicy
  q1.io.copyWritePolicy := io.copyWritePolicy
  q1.io.engineBusy := q0.io.active || q1.io.active

  // Fair descriptor-level scheduler over the single serialized engine.
  val rrNext = RegInit(false.B) // false prefers queue 0, true prefers queue 1
  val busyAny = q0.io.active || q1.io.active
  val elig0 = q0.io.startable
  val elig1 = q1.io.startable
  val grantValid = !busyAny && (elig0 || elig1)
  val pick1 = Mux(elig0 && elig1, rrNext, elig1)
  q0.io.allowStart := grantValid && !pick1
  q1.io.allowStart := grantValid && pick1
  val selAuxMem = RegInit(false.B)
  when(grantValid) {
    rrNext := !pick1
    selAuxMem := pick1
  }

  // Single ordered memory master mux.
  val memReqValid = WireDefault(false.B)
  val memReqBits = WireDefault(0.U.asTypeOf(new AuroraMemReq(c)))
  io.mem.req.valid := memReqValid
  io.mem.req.bits := memReqBits
  q0.io.mem.req.ready := false.B
  q1.io.mem.req.ready := false.B
  when(!selAuxMem) {
    memReqValid := q0.io.mem.req.valid
    memReqBits := q0.io.mem.req.bits
    q0.io.mem.req.ready := io.mem.req.ready
  }.otherwise {
    memReqValid := q1.io.mem.req.valid
    memReqBits := q1.io.mem.req.bits
    q1.io.mem.req.ready := io.mem.req.ready
  }
  q0.io.mem.resp.valid := !selAuxMem && io.mem.resp.valid
  q1.io.mem.resp.valid := selAuxMem && io.mem.resp.valid
  q0.io.mem.resp.bits := io.mem.resp.bits
  q1.io.mem.resp.bits := io.mem.resp.bits
  io.mem.resp.ready := Mux(selAuxMem,
    q1.io.mem.resp.ready, q0.io.mem.resp.ready)

  io.irq := q0.io.irq || q1.io.irq
  if (c.cohIo) {
    // Coherent-I/O participant handshake. The DMA has no cache to drop, but
    // its shared ordered memory master must be quiescent before the
    // coordinator can acknowledge the copy master.
    val cohPend = RegInit(false.B)
    val cohAckReg = RegInit(false.B)
    when(io.cohInvalidate.get) {
      cohPend := true.B
      cohAckReg := false.B
    }.elsewhen(cohPend && !busyAny) {
      cohPend := false.B
      cohAckReg := true.B
    }.otherwise {
      cohAckReg := false.B
    }
    io.cohAck.get := cohAckReg
  }
  io.host.rdata := Mux(q1Host,
    Mux(io.host.addr === HostRegs.DMAQ_CAP.U(16.W),
      DmaCopy.MultiQueueCap.U(32.W), q1.io.host.rdata),
    Mux(q0Host, q0.io.host.rdata, 0.U))
  io.host.ready := q0.io.host.ready && q1.io.host.ready
}
