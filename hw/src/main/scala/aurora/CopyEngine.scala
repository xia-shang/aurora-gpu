package aurora

import chisel3._
import chisel3.util._

/** Bounded COPY/FILL descriptor and engine constants (`docs/cp-abi.md` §5.1).
  *
  * COPY/FILL commands use a 64-byte little-endian descriptor:
  *   word 0..1  src_addr u64 (COPY only; FILL requires zero)
  *   word 2..3  dst_addr u64
  *   word 4     length_bytes u32 (multiple of 4, 0..MaxBytes)
  *   word 5     pattern u32 (FILL only; COPY requires zero)
  *   word 6     mode u32 (FILL bit0: 0 = 32-bit word pattern, 1 = repeated
  *              low byte; COPY requires zero; other bits reserved zero)
  *   word 7..15 reserved, must be zero.
  *
  * Addresses and lengths are 4-byte aligned. Ranges must stay inside the
  * device address space and non-empty source/destination ranges must not
  * overlap (overlap faults loudly instead of choosing copy direction
  * silently). A zero length is a no-op after descriptor/address validation.
  */
object CopyEngine {
  val DescriptorBytes = 64
  val DescriptorChunks = 2
  val DescriptorAlignBits = 5
  val MaxBytes = 64 * 1024
  val LineBytes = 64
  val WordBytes = 4
  val DescriptorSrcOff = 0
  val DescriptorDstOff = 8
  val DescriptorLenOff = 16
  val DescriptorPatternOff = 20
  val DescriptorModeOff = 24
  val DescriptorReservedStartWord = 7
  val DescriptorWords = 16
  val ModeByteFillBit = 0
  val ModeMask = 0x1
}

/** Validated COPY/FILL command request handed from the CP to the engine. */
class CopyEngineReq(c: AuroraConfig) extends Bundle {
  val isFill = Bool()
  val src = UInt(c.addrBits.W)
  val dst = UInt(c.addrBits.W)
  val size = UInt(32.W)
  val pattern = UInt(32.W)
  val byteFill = Bool()
}

/** One line transfer on the engine's logical line port.
  *
  * `addr` is always a 64-byte aligned logical device line address. The CP
  * wrapper either uses it directly (physical context) or translates it through
  * the active context's CP-VM record before issuing the physical memory line
  * request. `data`/`strb` are only used for writes.
  */
class CopyLineReq(c: AuroraConfig) extends Bundle {
  val write = Bool()
  val addr = UInt(c.addrBits.W)
  val data = UInt(c.dataBits.W)
  val strb = UInt((c.dataBits / 8).W)
}

/** Response from the CP line adapter: line data or a translation fault. */
class CopyLineResp(c: AuroraConfig) extends Bundle {
  val data = UInt(c.dataBits.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
}

/** Bounded single-outstanding COPY/FILL line engine.
  *
  * The engine itself is translation-agnostic and memory-port-agnostic: it
  * emits one line request at a time and waits for the response. COPY reads one
  * source line per chunk and writes the selected bytes into one destination
  * line with byte strobes; FILL writes a repeated 32-bit word or low-byte
  * pattern with byte strobes. Chunks are clamped so source and destination
  * stay inside one 64-byte line each, so arbitrary 4-byte-aligned addresses
  * and sizes (including line-crossing offsets) work without destination
  * read-modify-write. A zero-length copy/fill pulses `done` without issuing
  * any line request. Translation faults from the CP wrapper are returned in
  * `lineResp.fault` and surfaced with the failing side and logical address.
  */
class CopyEngine(c: AuroraConfig) extends Module {
  require(c.dataBits == 512, "CopyEngine expects 64-byte memory lines")

  val io = IO(new Bundle {
    val start = Input(Bool())
    val req = Input(new CopyEngineReq(c))
    val abort = Input(Bool())
    val done = Output(Bool())
    val fault = Output(Bool())
    val faultIsDst = Output(Bool())
    val faultAddr = Output(UInt(c.addrBits.W))
    val faultDetail = Output(UInt(8.W))
    val busy = Output(Bool())
    val bytesDone = Output(UInt(32.W))
    val linesRead = Output(UInt(32.W))
    val linesWritten = Output(UInt(32.W))
    val lineReq = Decoupled(new CopyLineReq(c))
    val lineResp = Flipped(Decoupled(new CopyLineResp(c)))
  })

  val eIdle :: eZero :: eLoop :: eReadReq :: eReadWait :: eWriteReq :: eWriteWait :: Nil =
    Enum(7)
  val state = RegInit(eIdle)
  val isFill = RegInit(false.B)
  val src = RegInit(0.U(c.addrBits.W))
  val dst = RegInit(0.U(c.addrBits.W))
  val size = RegInit(0.U(32.W))
  val pattern = RegInit(0.U(32.W))
  val byteFill = RegInit(false.B)
  val pos = RegInit(0.U(32.W))
  val bytesDone = RegInit(0.U(32.W))
  val linesRead = RegInit(0.U(32.W))
  val linesWritten = RegInit(0.U(32.W))
  val curChunk = RegInit(0.U(7.W))
  val curSrcLine = RegInit(0.U(c.addrBits.W))
  val curDstLine = RegInit(0.U(c.addrBits.W))
  val curSrcOff = RegInit(0.U(6.W))
  val curDstOff = RegInit(0.U(6.W))
  val wrData = RegInit(0.U(c.dataBits.W))
  val wrStrb = RegInit(0.U((c.dataBits / 8).W))
  val doneReg = RegInit(false.B)
  val faultReg = RegInit(false.B)
  val faultIsDstReg = RegInit(false.B)
  val faultAddrReg = RegInit(0.U(c.addrBits.W))
  val faultDetailReg = RegInit(0.U(8.W))

  io.busy := state =/= eIdle
  io.done := doneReg
  io.fault := faultReg
  io.faultIsDst := faultIsDstReg
  io.faultAddr := faultAddrReg
  io.faultDetail := faultDetailReg
  io.bytesDone := bytesDone
  io.linesRead := linesRead
  io.linesWritten := linesWritten

  io.lineReq.valid := false.B
  io.lineReq.bits := 0.U.asTypeOf(new CopyLineReq(c))
  io.lineResp.ready := false.B

  // Current source/destination byte addresses for this chunk. The CP
  // validates that src/dst + size stay in the device address space, so the
  // low addrBits are exact here.
  val srcNow = Wire(UInt((c.addrBits + 1).W))
  srcNow := src.pad(c.addrBits + 1) + pos.pad(c.addrBits + 1)
  val dstNow = Wire(UInt((c.addrBits + 1).W))
  dstNow := dst.pad(c.addrBits + 1) + pos.pad(c.addrBits + 1)
  val srcAddr = srcNow(c.addrBits - 1, 0)
  val dstAddr = dstNow(c.addrBits - 1, 0)

  val remaining = Wire(UInt(32.W))
  remaining := size - pos
  val remClamped = Wire(UInt(7.W))
  remClamped := Mux(remaining >= 64.U, 64.U(7.W), remaining(6, 0))
  val srcOffCalc = srcAddr(5, 0)
  val dstOffCalc = dstAddr(5, 0)
  val limSrc = Wire(UInt(7.W))
  limSrc := 64.U(7.W) - srcOffCalc.pad(7)
  val limDst = Wire(UInt(7.W))
  limDst := 64.U(7.W) - dstOffCalc.pad(7)
  val limMin = Wire(UInt(7.W))
  limMin := Mux(isFill, limDst, Mux(limSrc < limDst, limSrc, limDst))
  val chunkCalc = Wire(UInt(7.W))
  chunkCalc := Mux(limMin < remClamped, limMin, remClamped)
  val srcLineCalc = Wire(UInt(c.addrBits.W))
  srcLineCalc := Cat(srcAddr(c.addrBits - 1, 6), 0.U(6.W))
  val dstLineCalc = Wire(UInt(c.addrBits.W))
  dstLineCalc := Cat(dstAddr(c.addrBits - 1, 6), 0.U(6.W))

  val allOnes64 = "hffffffffffffffff".U(64.W)
  val chunkByteMask = Wire(UInt(64.W))
  chunkByteMask := allOnes64 >> (64.U(7.W) - curChunk)
  val chunkDataMask = FillInterleaved(8, chunkByteMask)
  val strobeShifted = Wire(UInt(127.W))
  strobeShifted := chunkByteMask << curDstOff
  val dstStrobe = strobeShifted(63, 0)
  val fillWordLine = Fill(16, pattern)
  val fillByteLine = Fill(64, pattern(7, 0))
  val fillLine = Mux(byteFill, fillByteLine, fillWordLine)

  val srcShift = curSrcOff << 3
  val dstShift = curDstOff << 3
  val readDataMasked = Wire(UInt(c.dataBits.W))
  readDataMasked := (io.lineResp.bits.data >> srcShift) & chunkDataMask
  val copyDataShifted = Wire(UInt((c.dataBits + 511).W))
  copyDataShifted := readDataMasked << dstShift

  doneReg := false.B
  faultReg := false.B

  when(io.abort) {
    state := eIdle
  }.otherwise {
    switch(state) {
      is(eIdle) {
        when(io.start) {
          isFill := io.req.isFill
          src := io.req.src
          dst := io.req.dst
          size := io.req.size
          pattern := io.req.pattern
          byteFill := io.req.byteFill
          pos := 0.U
          bytesDone := 0.U
          linesRead := 0.U
          linesWritten := 0.U
          faultIsDstReg := false.B
          faultAddrReg := 0.U
          faultDetailReg := 0.U
          when(io.req.size === 0.U) {
            state := eZero
          }.otherwise {
            state := eLoop
          }
        }
      }
      is(eZero) {
        doneReg := true.B
        state := eIdle
      }
      is(eLoop) {
        when(pos >= size) {
          doneReg := true.B
          state := eIdle
        }.otherwise {
          curChunk := chunkCalc
          curSrcLine := srcLineCalc
          curDstLine := dstLineCalc
          curSrcOff := srcOffCalc
          curDstOff := dstOffCalc
          when(isFill) {
            state := eWriteReq
          }.otherwise {
            state := eReadReq
          }
        }
      }
      is(eReadReq) {
        io.lineReq.valid := true.B
        io.lineReq.bits.write := false.B
        io.lineReq.bits.addr := curSrcLine
        io.lineReq.bits.data := 0.U
        io.lineReq.bits.strb := 0.U
        when(io.lineReq.fire) {
          state := eReadWait
        }
      }
      is(eReadWait) {
        io.lineResp.ready := true.B
        when(io.lineResp.valid) {
          when(io.lineResp.bits.fault) {
            faultIsDstReg := false.B
            faultAddrReg := srcAddr
            faultDetailReg := io.lineResp.bits.faultCode
            faultReg := true.B
            state := eIdle
          }.otherwise {
            linesRead := linesRead + 1.U
            wrData := copyDataShifted(c.dataBits - 1, 0)
            wrStrb := dstStrobe
            state := eWriteReq
          }
        }
      }
      is(eWriteReq) {
        io.lineReq.valid := true.B
        io.lineReq.bits.write := true.B
        io.lineReq.bits.addr := curDstLine
        io.lineReq.bits.data := Mux(isFill, fillLine, wrData)
        io.lineReq.bits.strb := Mux(isFill, dstStrobe, wrStrb)
        when(io.lineReq.fire) {
          state := eWriteWait
        }
      }
      is(eWriteWait) {
        io.lineResp.ready := true.B
        when(io.lineResp.valid) {
          when(io.lineResp.bits.fault) {
            faultIsDstReg := true.B
            faultAddrReg := dstAddr
            faultDetailReg := io.lineResp.bits.faultCode
            faultReg := true.B
            state := eIdle
          }.otherwise {
            linesWritten := linesWritten + 1.U
            bytesDone := bytesDone + curChunk.pad(32)
            pos := pos + curChunk.pad(32)
            state := eLoop
          }
        }
      }
    }
  }
}
