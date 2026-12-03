package aurora

import chisel3._
import chisel3.util._

/** Command opcodes in an Aurora command ring (`docs/cp-abi.md`). */
object CpOpcode {
  val NOP = 0
  val DISPATCH = 1
  val DRAW = 2
  val COPY = 3
  val FILL = 4
  val FENCE = 5
  val WAIT = 6
  val TIMESTAMP = 7
  val WRITE_REG = 8
}

/** CP-originated fault codes.
  *
  * CU/AISA faults (1..7) are passed through unchanged by a launch completion;
  * CP faults use 0x40 and above so the two spaces do not collide.
  */
object CpFault {
  val None = 0
  val BadCommand = 0x40
  val BadDescriptor = 0x41
  val BadConfig = 0x42
  val Timeout = 0x43
  val WaitTimeout = 0x44
  val Raster = 0x45
  val Launch = 0x46
  val Rop = 0x47
}

/** IRQ_STATUS bits. */
object CpIrq {
  val Done = 0x1
  val Fault = 0x2
  val Fence = 0x4
}

/** Host-visible configuration and data ports of the command processor.
  *
  * There is intentionally no AXI/MMIO bus here: an integrator maps these
  * ports onto its BAR0 register file (see `docs/cp-abi.md`), and connects
  * `launch`/`wgDone` to the workgroup scheduler, `raster` to the fixed-function
  * rasterizer, and `mem` to the L2/aperture.
  */
class CommandProcessorIO(c: AuroraConfig) extends Bundle {
  // Ring configuration and doorbell. Head is the device writeback pointer.
  val ringBase = Input(UInt(c.addrBits.W))
  val ringSize = Input(UInt(32.W))
  val ringTail = Input(UInt(32.W))
  val ringHead = Output(UInt(32.W))
  val enable = Input(Bool())

  // Fences and interrupts.
  val fenceSeq = Input(UInt(64.W))
  val fenceAck = Output(UInt(64.W))
  val irq = Output(Bool())
  val irqStatus = Output(UInt(4.W))
  val irqMask = Input(UInt(4.W))
  val irqClear = Input(Bool())

  // Status / recovery.
  val busy = Output(Bool())
  val fault = Output(Bool())
  val faultCode = Output(UInt(8.W))
  val clearFault = Input(Bool())

  // Timestamp source (device cycle counter or nanoseconds).
  val clockCount = Input(UInt(64.W))

  // Debug registers writable by the WRITE_REG command.
  val scratch = Output(Vec(8, UInt(32.W)))

  // Memory master: command headers, descriptors, TIMESTAMP stores.
  val mem = new AuroraMemPort(c)

  // Workgroup scheduler / CU launch master.
  val launch = Decoupled(new KernelLaunch(c))
  val wgDone = Flipped(Decoupled(new WgDone))

  // Fixed-function rasterizer control (its memory port stays separate).
  val raster = new RasterCtl(c)

  // Fixed-function ROP control (its memory port stays separate).
  val rop = new RopCtl(c)
  val ropPassed = Output(UInt(32.W))
}

/** Hardware command processor for the Aurora command ring.
  *
  * The CP owns the ring pointer, fetches 16-byte command headers through a
  * single-outstanding 64-byte-line memory port, validates and loads the
  * descriptors, and drives a [[DrawEngine]] for DISPATCH and DRAW work. FENCE,
  * WAIT, TIMESTAMP, WRITE_REG and NOP are handled locally.
  *
  * All waits are bounded by `timeoutCycles`; a stalled descriptor fetch, launch
  * or rasterizer raises a fault instead of hanging the command stream. On a
  * fault the head pointer is not advanced, the fault is latched, and processing
  * stops until `clearFault`; the command can then be retried after the ring
  * entry (or descriptor) is repaired.
  */
class CommandProcessor(c: AuroraConfig = AuroraConfig.default,
                       timeoutCycles: Int = 1 << 24) extends Module {
  require(timeoutCycles > 0, "timeoutCycles must be positive")
  require(c.addrBits >= 32 && c.addrBits < 64, "address width must fit a 32-bit code address")
  require(c.dataBits == 512, "CommandProcessor expects 64-byte command/descriptor lines")

  val io = IO(new CommandProcessorIO(c))
  val engine = Module(new DrawEngine(c))

  // ------------------------------------------------------------ engine wiring
  io.launch.valid := engine.io.launch.valid
  io.launch.bits := engine.io.launch.bits
  engine.io.launch.ready := io.launch.ready

  engine.io.wgDone.valid := io.wgDone.valid
  engine.io.wgDone.bits := io.wgDone.bits
  io.wgDone.ready := engine.io.wgDone.ready

  io.raster.start := engine.io.raster.start
  io.raster.vertexBase := engine.io.raster.vertexBase
  io.raster.triCount := engine.io.raster.triCount
  io.raster.fragBase := engine.io.raster.fragBase
  io.raster.countAddr := engine.io.raster.countAddr
  io.raster.widthIn := engine.io.raster.widthIn
  io.raster.heightIn := engine.io.raster.heightIn
  engine.io.raster.busy := io.raster.busy
  engine.io.raster.done := io.raster.done
  engine.io.raster.fragCount := io.raster.fragCount
  engine.io.raster.fault := io.raster.fault

  io.rop.start := engine.io.rop.start
  io.rop.fragBase := engine.io.rop.fragBase
  io.rop.colorBase := engine.io.rop.colorBase
  io.rop.depthBase := engine.io.rop.depthBase
  io.rop.fragCount := engine.io.rop.fragCount
  io.rop.widthIn := engine.io.rop.widthIn
  io.rop.heightIn := engine.io.rop.heightIn
  io.rop.depthEnable := engine.io.rop.depthEnable
  io.rop.depthWrite := engine.io.rop.depthWrite
  io.rop.depthFunc := engine.io.rop.depthFunc
  io.rop.blendMode := engine.io.rop.blendMode
  io.rop.writeMask := engine.io.rop.writeMask
  engine.io.rop.busy := io.rop.busy
  engine.io.rop.done := io.rop.done
  engine.io.rop.fault := io.rop.fault
  engine.io.rop.passed := io.rop.passed
  io.ropPassed := io.rop.passed

  // ------------------------------------------------------------- architecture
  val states = Enum(15)
  val sIdle = states(0)
  val sFetchHdr = states(1)
  val sWaitHdr = states(2)
  val sDecode = states(3)
  val sDescRead = states(4)
  val sDescWait = states(5)
  val sDescDecode = states(6)
  val sExecReq = states(7)
  val sExecWait = states(8)
  val sFence = states(9)
  val sWaitCmd = states(10)
  val sTimestamp = states(11)
  val sTimestampWait = states(12)
  val sRetire = states(13)
  val sFault = states(14)

  val state = RegInit(sIdle)
  val stateNextRaw = WireDefault(state)

  val head = RegInit(0.U(32.W))
  val curOpcode = RegInit(0.U(32.W))
  val curFlags = RegInit(0.U(16.W))
  val curSize = RegInit(0.U(16.W))
  val curPayload = RegInit(0.U(64.W))

  val descWords = RegInit(VecInit(Seq.fill(32)(0.U(32.W))))
  val descAddr = RegInit(0.U(c.addrBits.W))
  val descChunks = RegInit(0.U(8.W))
  val chunkIdx = RegInit(0.U(8.W))
  val reqReg = Reg(new DrawRequest(c))

  val fenceAckReg = RegInit(0.U(64.W))
  val irqStatusReg = RegInit(0.U(4.W))
  val faultReg = RegInit(false.B)
  val faultCodeReg = RegInit(0.U(8.W))
  val scratchReg = RegInit(VecInit(Seq.fill(8)(0.U(32.W))))
  val watchdog = RegInit(0.U(32.W))

  val faultReq = WireDefault(false.B)
  val faultCodeReq = WireDefault(0.U(8.W))
  val irqSet = WireDefault(0.U(4.W))
  val fenceAckNext = WireDefault(fenceAckReg)
  val engineAbort = WireDefault(false.B)

  // ---------------------------------------------------------------- helpers
  def fail(code: Int): Unit = {
    faultReq := true.B
    faultCodeReq := code.U(8.W)
  }
  def fail(code: UInt): Unit = {
    faultReq := true.B
    faultCodeReq := code
  }
  def fitsAddr(v: UInt): Bool = v(63, c.addrBits) === 0.U
  def fitsCode(v: UInt): Bool = v(63, 32) === 0.U
  def word(i: Int): UInt = descWords(i)
  def u64(i: Int): UInt = Cat(word(i + 1), word(i))
  def isPow2(v: UInt): Bool = (v =/= 0.U) && ((v & (v - 1.U)) === 0.U)

  // ------------------------------------------------------------ memory master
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
  io.mem.resp.ready := true.B

  // Ring addressing. The ring is a power-of-two byte ring; head/tail are
  // free-running byte indices and only the low bits index into the ring.
  val ringMask = io.ringSize - 1.U
  val ringOff = head & ringMask
  val ringLineOff = Cat(ringOff(31, 6), 0.U(6.W))
  val headerAddr = (io.ringBase + ringLineOff.pad(c.addrBits))(c.addrBits - 1, 0)
  val headerShift = Cat(ringOff(5, 0), 0.U(3.W))

  val descChunkAddr = (descAddr + (chunkIdx << 5).asUInt.pad(c.addrBits))(c.addrBits - 1, 0)
  val descLineAddr = Cat(descChunkAddr(c.addrBits - 1, 6), 0.U(6.W))

  // ------------------------------------------------------------------- FSM
  switch(state) {
    is(sIdle) {
      when(io.enable && head =/= io.ringTail) {
        when(!isPow2(io.ringSize) || io.ringSize < 64.U ||
             io.ringBase(5, 0) =/= 0.U ||
             head(3, 0) =/= 0.U || io.ringTail(3, 0) =/= 0.U ||
             (io.ringTail - head) > io.ringSize) {
          fail(CpFault.BadConfig)
        }.otherwise {
          stateNextRaw := sFetchHdr
        }
      }
    }

    is(sFetchHdr) {
      memReqValid := true.B
      memReqAddr := headerAddr
      when(io.mem.req.ready) { stateNextRaw := sWaitHdr }
    }

    is(sWaitHdr) {
      when(io.mem.resp.valid) {
        val hdr = (io.mem.resp.bits.data >> headerShift)(127, 0)
        curOpcode := hdr(31, 0)
        curFlags := hdr(47, 32)
        curSize := hdr(63, 48)
        curPayload := hdr(127, 64)
        stateNextRaw := sDecode
      }
    }

    is(sDecode) {
      when(curOpcode === CpOpcode.NOP.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .otherwise { stateNextRaw := sRetire }
      }.elsewhen(curOpcode === CpOpcode.DISPATCH.U) {
        when(curSize =/= 64.U || curPayload(4, 0) =/= 0.U || !fitsAddr(curPayload)) {
          fail(CpFault.BadDescriptor)
        }.otherwise {
          descAddr := curPayload(c.addrBits - 1, 0)
          descChunks := 2.U
          chunkIdx := 0.U
          stateNextRaw := sDescRead
        }
      }.elsewhen(curOpcode === CpOpcode.DRAW.U) {
        when(curSize =/= 128.U || curPayload(4, 0) =/= 0.U || !fitsAddr(curPayload)) {
          fail(CpFault.BadDescriptor)
        }.otherwise {
          descAddr := curPayload(c.addrBits - 1, 0)
          descChunks := 4.U
          chunkIdx := 0.U
          stateNextRaw := sDescRead
        }
      }.elsewhen(curOpcode === CpOpcode.FENCE.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .otherwise { stateNextRaw := sFence }
      }.elsewhen(curOpcode === CpOpcode.WAIT.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .elsewhen(fenceAckReg >= curPayload) { stateNextRaw := sRetire }
        .otherwise { stateNextRaw := sWaitCmd }
      }.elsewhen(curOpcode === CpOpcode.TIMESTAMP.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .elsewhen(!fitsAddr(curPayload) || curPayload(2, 0) =/= 0.U) {
          fail(CpFault.BadDescriptor)
        }.otherwise { stateNextRaw := sTimestamp }
      }.elsewhen(curOpcode === CpOpcode.WRITE_REG.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .otherwise {
          when(curPayload(63, 32) < 8.U) {
            scratchReg(curPayload(34, 32)) := curPayload(31, 0)
          }
          stateNextRaw := sRetire
        }
      }.otherwise {
        // COPY (3) and FILL (4) are reserved but not implemented in this
        // revision; unknown opcodes are rejected the same way.
        fail(CpFault.BadCommand)
      }
    }

    is(sDescRead) {
      memReqValid := true.B
      memReqAddr := descLineAddr
      when(io.mem.req.ready) { stateNextRaw := sDescWait }
    }

    is(sDescWait) {
      when(io.mem.resp.valid) {
        val half = Mux(descChunkAddr(5),
                       io.mem.resp.bits.data(511, 256),
                       io.mem.resp.bits.data(255, 0))
        for (i <- 0 until 8) {
          val widx = ((chunkIdx << 3) + i.U)(4, 0)
          descWords(widx) := half(32 * i + 31, 32 * i)
        }
        when(chunkIdx + 1.U === descChunks) {
          stateNextRaw := sDescDecode
        }.otherwise {
          chunkIdx := chunkIdx + 1.U
          stateNextRaw := sDescRead
        }
      }
    }

    is(sDescDecode) {
      when(curOpcode === CpOpcode.DISPATCH.U) {
        val code64 = u64(0)
        val const64 = u64(4)
        val gridTotal = word(8).pad(64) * word(9).pad(64) * word(10).pad(64)
        val blockTotal = word(11).pad(64) * word(12).pad(64) * word(13).pad(64)
        val ok = fitsCode(code64) && fitsAddr(const64) &&
                 gridTotal > 0.U && gridTotal <= 65535.U &&
                 blockTotal > 0.U && blockTotal <= 128.U
        when(!ok) {
          fail(CpFault.BadDescriptor)
        }.otherwise {
          reqReg.kind := DrawKind.Dispatch
          reqReg.codeAddr := code64(31, 0)
          reqReg.constAddr := const64(c.addrBits - 1, 0)
          reqReg.entryPc := word(3)
          reqReg.gridDim := gridTotal(15, 0)
          reqReg.blockDim := blockTotal(9, 0)
          reqReg.wgCount := gridTotal(31, 0)
          reqReg.vertexBase := 0.U
          reqReg.triCount := 0.U
          reqReg.fragBase := 0.U
          reqReg.countAddr := 0.U
          reqReg.widthIn := 0.U
          reqReg.heightIn := 0.U
          reqReg.fsCodeAddr := 0.U
          reqReg.fsConstAddr := 0.U
          reqReg.fsEntryPc := 0.U
          reqReg.flags := 0.U
          reqReg.colorBase := 0.U
          reqReg.depthBase := 0.U
          reqReg.ropDepthEnable := false.B
          reqReg.ropDepthWrite := false.B
          reqReg.ropDepthFunc := 0.U
          reqReg.ropBlendMode := 0.U
          reqReg.ropWriteMask := 0.U
          stateNextRaw := sExecReq
        }
      }.elsewhen(curOpcode === CpOpcode.DRAW.U) {
        val vsCode64 = u64(0)
        val vsConst64 = u64(2)
        val vsGridTotal = word(4).pad(64) * word(5).pad(64) * word(6).pad(64)
        val vsBlockTotal = word(7).pad(64) * word(8).pad(64) * word(9).pad(64)
        val vertexBase64 = u64(12)
        val fragBase64 = u64(14)
        val fbBase64 = u64(16)
        val depthBase64 = u64(18)
        val countAddr64 = u64(20)
        val fsCode64 = u64(22)
        val fsConst64 = u64(24)
        val fsEntry = word(26)
        val drawFlags = word(27)
        val width = word(28)
        val height = word(29)
        val depthEnable = drawFlags(0)
        val depthWrite = drawFlags(1)
        val depthFunc = drawFlags(3, 2)
        val blendMode = drawFlags(5, 4)
        val writeMask = drawFlags(9, 6)
        val ok = fitsCode(vsCode64) && fitsAddr(vsConst64) &&
                 fitsCode(fsCode64) && fitsAddr(fsConst64) &&
                 fitsAddr(vertexBase64) && fitsAddr(fragBase64) &&
                 fitsAddr(fbBase64) && fitsAddr(depthBase64) &&
                 fitsAddr(countAddr64) &&
                 vertexBase64(5, 0) === 0.U && fragBase64(5, 0) === 0.U &&
                 countAddr64(3, 0) === 0.U &&
                 fbBase64(1, 0) === 0.U &&
                 (!depthEnable || depthBase64(1, 0) === 0.U) &&
                 vsGridTotal > 0.U && vsGridTotal <= 65535.U &&
                 vsBlockTotal > 0.U && vsBlockTotal <= 128.U &&
                 width >= 1.U && width <= 4096.U &&
                 height >= 1.U && height <= 4096.U
        when(!ok) {
          fail(CpFault.BadDescriptor)
        }.otherwise {
          reqReg.kind := DrawKind.Draw
          reqReg.codeAddr := vsCode64(31, 0)
          reqReg.constAddr := vsConst64(c.addrBits - 1, 0)
          reqReg.entryPc := 0.U // the DRAW ABI fixes the VS entry PC at zero
          reqReg.gridDim := vsGridTotal(15, 0)
          reqReg.blockDim := vsBlockTotal(9, 0)
          reqReg.wgCount := vsGridTotal(31, 0)
          reqReg.vertexBase := vertexBase64(c.addrBits - 1, 0)
          reqReg.triCount := word(11)
          reqReg.fragBase := fragBase64(c.addrBits - 1, 0)
          reqReg.countAddr := countAddr64(c.addrBits - 1, 0)
          reqReg.widthIn := width(15, 0)
          reqReg.heightIn := height(15, 0)
          reqReg.fsCodeAddr := fsCode64(31, 0)
          reqReg.fsConstAddr := fsConst64(c.addrBits - 1, 0)
          reqReg.fsEntryPc := fsEntry
          reqReg.flags := drawFlags
          reqReg.colorBase := fbBase64(c.addrBits - 1, 0)
          reqReg.depthBase := depthBase64(c.addrBits - 1, 0)
          reqReg.ropDepthEnable := depthEnable
          reqReg.ropDepthWrite := depthWrite
          reqReg.ropDepthFunc := depthFunc
          reqReg.ropBlendMode := blendMode
          reqReg.ropWriteMask := writeMask
          stateNextRaw := sExecReq
        }
      }.otherwise {
        fail(CpFault.BadCommand)
      }
    }

    is(sExecReq) {
      when(engine.io.req.ready) { stateNextRaw := sExecWait }
    }

    is(sExecWait) {
      when(engine.io.done) {
        when(engine.io.fault) {
          fail(engine.io.faultCode)
        }.elsewhen(curOpcode === CpOpcode.DRAW.U) {
          stateNextRaw := sFence
        }.otherwise {
          stateNextRaw := sRetire
        }
      }
    }

    is(sFence) {
      val seq = Mux(curOpcode === CpOpcode.FENCE.U, curPayload, io.fenceSeq)
      fenceAckNext := Mux(seq > fenceAckReg, seq, fenceAckReg)
      irqSet := CpIrq.Fence.U(4.W)
      stateNextRaw := sRetire
    }

    is(sWaitCmd) {
      when(fenceAckReg >= curPayload) { stateNextRaw := sRetire }
    }

    is(sTimestamp) {
      val addr = curPayload(c.addrBits - 1, 0)
      // The memory port carries 64-byte lines: align the address down and use
      // the in-line byte offset for the strobes/data lane.  Passing the
      // unaligned address made a timestamp at +8 within a line land at +16 in
      // the backing store.
      val lineAddr = Cat(addr(c.addrBits - 1, 6), 0.U(6.W))
      val byteOff = Cat(addr(5, 3), 0.U(3.W))
      val dataShift = Cat(addr(5, 3), 0.U(6.W))
      memReqValid := true.B
      memReqWrite := true.B
      memReqAddr := lineAddr
      memReqData := (io.clockCount.pad(c.dataBits) << dataShift)(c.dataBits - 1, 0)
      memReqStrb := (0xFF.U((c.dataBits / 8).W) << byteOff)((c.dataBits / 8) - 1, 0)
      when(io.mem.req.ready) { stateNextRaw := sTimestampWait }
    }

    is(sTimestampWait) {
      when(io.mem.resp.valid) { stateNextRaw := sRetire }
    }

    is(sRetire) {
      head := head + 16.U
      when(curFlags(0)) {
        fenceAckNext := Mux(io.fenceSeq > fenceAckReg, io.fenceSeq, fenceAckReg)
      }
      irqSet := Mux(curFlags(0), CpIrq.Fence.U(4.W), 0.U(4.W)) |
                Mux(curFlags(1), CpIrq.Done.U(4.W), 0.U(4.W))
      stateNextRaw := sIdle
    }

    is(sFault) {
      // Wait for the host to clear the fault; the head pointer is unchanged.
    }
  }

  // Watchdog: a state that does not advance for timeoutCycles is a fault.
  // timedOut depends only on the raw transition, never on the override below,
  // so no combinational loop is created.
  val timedOut = WireDefault(false.B)
  when(state =/= sIdle && state =/= sFault && stateNextRaw === state &&
       watchdog === (timeoutCycles - 1).U(32.W)) {
    timedOut := true.B
    fail(Mux(state === sWaitCmd,
             CpFault.WaitTimeout.U(8.W),
             CpFault.Timeout.U(8.W)))
  }

  val stateNext = WireDefault(stateNextRaw)
  when(timedOut) { stateNext := sFault }

  when(io.clearFault) {
    faultReg := false.B
    faultCodeReg := 0.U
    when(state === sFault) { stateNext := sIdle }
  }
  when(faultReq) {
    faultReg := true.B
    faultCodeReg := faultCodeReq
    stateNext := sFault
  }

  state := stateNext
  when(state === sIdle || stateNext =/= state) {
    watchdog := 0.U
  }.otherwise {
    watchdog := watchdog + 1.U
  }

  // ------------------------------------------------------------------ outputs
  io.ringHead := head
  io.fenceAck := fenceAckReg
  io.irqStatus := irqStatusReg
  io.irq := (irqStatusReg & io.irqMask).orR
  io.busy := state =/= sIdle && state =/= sFault
  io.fault := faultReg
  io.faultCode := faultCodeReg
  io.scratch := scratchReg

  // ------------------------------------------------------------------ engine
  engine.io.req.valid := state === sExecReq
  engine.io.req.bits := reqReg
  // Use the registered fault flag, not the combinational fault request: the
  // engine's ready signal feeds back into the raw state transition, so an
  // abort that depended on that transition would form a combinational loop.
  engineAbort := faultReg || (io.clearFault && state === sFault)
  engine.io.abort := engineAbort

  // --------------------------------------------------------------- fence/irq
  when(io.irqClear) {
    irqStatusReg := 0.U
  }.otherwise {
    irqStatusReg := irqStatusReg | irqSet |
      Mux(faultReq, CpIrq.Fault.U(4.W), 0.U(4.W))
  }
  fenceAckReg := fenceAckNext
}
