package aurora

import chisel3._
import chisel3.util._

/** Hardware pipeline-statistics counter engine.
  *
  * Core Vulkan pipeline-statistics queries pack one 64-bit counter per enabled
  * VkQueryPipelineStatisticFlagBits bit, in ascending bit order, at a base
  * device address. Hardware stages (CU launches for compute/vertex/fragment
  * invocations, the PrimitiveAssembler for input-assembly and clipping
  * counters, and CP DRAW/DISPATCH accounting) feed per-cycle increments into
  * the 11 pending counters. A host/C++ command then asks this block either to
  * atomically add the pending counters into the packed result memory
  * (`startAdd`) or to zero a bounded number of result words (`startZero`,
  * used by vkCmdBeginQuery).
  *
  * The block owns one 64-byte-line memory master, appended at the tail of the
  * top-level arbiter so the default master order and checked-in cycle
  * contracts are unchanged when the unit is idle. All memory updates are
  * read-modify-write line accesses with 8-byte strobes, preserving unrelated
  * neighbours in the same 64-byte line.
  */
class PipelineStatsIO(c: AuroraConfig) extends Bundle {
  val addr = Input(UInt(c.addrBits.W))
  val mask = Input(UInt(11.W))
  val zeroWords = Input(UInt(4.W))
  val startAdd = Input(Bool())
  val startZero = Input(Bool())
  val clearPending = Input(Bool())
  /** Per-statistic hardware increments in one cycle, indexed by
    * VkQueryPipelineStatisticFlagBits bit position (0..10). */
  val add = Input(Vec(11, UInt(64.W)))
  val busy = Output(Bool())
  /** One-cycle completion pulse for the last start command. */
  val done = Output(Bool())
  /** Sticky fault code for the last command (0 none, 1 misaligned/overflow). */
  val fault = Output(UInt(8.W))
  val pending = Output(Vec(11, UInt(64.W)))
  val mem = new AuroraMemPort(c)
}

class PipelineStats(c: AuroraConfig) extends Module {
  require(c.dataBits == 512,
    "PipelineStats expects a 512-bit (64-byte line) memory port")

  val io = IO(new PipelineStatsIO(c))

  val sIdle :: sSelect :: sReadReq :: sReadWait :: sWriteReq :: sWriteWait :: sZeroReq :: sZeroWait :: Nil = Enum(8)
  val state = RegInit(sIdle)
  val busyReg = RegInit(false.B)
  val doneReg = RegInit(false.B)
  val faultReg = RegInit(0.U(8.W))
  val baseReg = RegInit(0.U(c.addrBits.W))
  val maskReg = RegInit(0.U(11.W))
  val slotReg = RegInit(0.U(4.W))
  val zeroLeft = RegInit(0.U(4.W))
  val curAddr = RegInit(0.U(c.addrBits.W))
  val curAdd = RegInit(0.U(64.W))
  val lineReg = RegInit(0.U(c.dataBits.W))
  val pending = RegInit(VecInit(Seq.fill(11)(0.U(64.W))))
  val work = RegInit(VecInit(Seq.fill(11)(0.U(64.W))))

  io.busy := busyReg
  io.done := doneReg
  io.fault := faultReg
  io.pending := pending
  doneReg := false.B

  // Pending counters accumulate hardware increments. clearPending discards
  // them; startAdd snapshots and clears them atomically with any same-cycle
  // increment so no event is lost.
  when(io.clearPending) {
    pending := VecInit(Seq.fill(11)(0.U(64.W)))
  }.elsewhen(io.startAdd && state === sIdle) {
    val combined = Wire(Vec(11, UInt(64.W)))
    for (i <- 0 until 11) combined(i) := pending(i) + io.add(i)
    work := combined
    pending := VecInit(Seq.fill(11)(0.U(64.W)))
  }.otherwise {
    for (i <- 0 until 11) pending(i) := pending(i) + io.add(i)
  }

  def alignDown64(a: UInt): UInt =
    Cat(a(c.addrBits - 1, 6), 0.U(6.W))

  val req = WireDefault(0.U.asTypeOf(new AuroraMemReq(c)))
  io.mem.req.valid := false.B
  io.mem.req.bits := req
  io.mem.resp.ready := false.B

  val curBit = PriorityEncoder(maskReg)

  switch(state) {
    is(sIdle) {
      when(!busyReg && (io.startAdd || io.startZero)) {
        faultReg := 0.U
        when(io.addr(2, 0) =/= 0.U) {
          faultReg := 1.U
          doneReg := true.B
        }.elsewhen(io.startAdd) {
          baseReg := io.addr
          maskReg := io.mask
          slotReg := 0.U
          when(io.mask === 0.U) {
            doneReg := true.B
          }.otherwise {
            busyReg := true.B
            state := sSelect
          }
        }.otherwise {
          baseReg := io.addr
          curAddr := io.addr
          zeroLeft := io.zeroWords
          when(io.zeroWords === 0.U) {
            doneReg := true.B
          }.otherwise {
            busyReg := true.B
            state := sZeroReq
          }
        }
      }
    }

    is(sSelect) {
      when(!maskReg.orR) {
        busyReg := false.B
        doneReg := true.B
        state := sIdle
      }.otherwise {
        curAddr := baseReg + (slotReg << 3)
        curAdd := work(curBit)
        when(work(curBit) === 0.U) {
          // Slot position in the packed result depends on every enabled bit,
          // even when its current increment is zero.
          maskReg := maskReg & ~(1.U(11.W) << curBit)
          slotReg := slotReg + 1.U
        }.otherwise {
          state := sReadReq
        }
      }
    }

    is(sReadReq) {
      io.mem.req.valid := true.B
      req.write := false.B
      req.addr := alignDown64(curAddr)
      when(io.mem.req.ready) { state := sReadWait }
    }

    is(sReadWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        lineReg := io.mem.resp.bits.data
        state := sWriteReq
      }
    }

    is(sWriteReq) {
      val qWord = curAddr(5, 3)
      val shift = qWord << 6
      val byteShift = qWord << 3
      val old = (lineReg >> shift)(63, 0)
      val updated = old + curAdd
      val mask64 =
        (((BigInt(1) << 64) - 1).U(c.dataBits.W) << shift)
      val newLine = (lineReg & ~mask64) | (updated.pad(c.dataBits) << shift)
      io.mem.req.valid := true.B
      req.write := true.B
      req.addr := alignDown64(curAddr)
      req.data := newLine
      req.strb :=
        ((1.U(8.W) * 255.U) << byteShift)((c.dataBits / 8) - 1, 0)
      when(io.mem.req.ready) { state := sWriteWait }
    }

    is(sWriteWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        maskReg := maskReg & ~(1.U(11.W) << curBit)
        slotReg := slotReg + 1.U
        state := sSelect
      }
    }

    is(sZeroReq) {
      val qWord = curAddr(5, 3)
      val byteShift = qWord << 3
      io.mem.req.valid := true.B
      req.write := true.B
      req.addr := alignDown64(curAddr)
      req.data := 0.U(c.dataBits.W)
      req.strb :=
        ((1.U(8.W) * 255.U) << byteShift)((c.dataBits / 8) - 1, 0)
      when(io.mem.req.ready) { state := sZeroWait }
    }

    is(sZeroWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        curAddr := curAddr + 8.U
        zeroLeft := zeroLeft - 1.U
        when(zeroLeft === 1.U) {
          busyReg := false.B
          doneReg := true.B
          state := sIdle
        }.otherwise {
          state := sZeroReq
        }
      }
    }
  }
}
