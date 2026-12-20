package aurora

import chisel3._
import chisel3.util._

/** A3.2 opt-in scalar/uniform datapath and bounded export-bus slice.
  *
  * This file owns the scalar datapath description: one 32-bit scalar ALU that
  * executes a uniform instruction once per warp (not once per lane), a small
  * per-CU export request bundle, and the top-level ordered export bus. The
  * architectural uniform register storage remains the per-warp 16-word
  * uniform file in [[SIMTCore]]; this unit is the single-lane consumer and
  * writer of it. The default profile does not elaborate any of this state.
  */

/** One scalar/uniform word exported by a CU. The export bus adds the CU id
  * and a monotonic sequence number to form a 2-word ring record. */
class ScalarExportReq extends Bundle {
  val value = UInt(32.W)
  val tag = UInt(16.W)
  val warp = UInt(4.W)
}

/** Per-CU scalar/uniform datapath evidence (zero in the default profile). */
class ScalarCuCounters extends Bundle {
  val insts = UInt(32.W)
  val reads = UInt(32.W)
  val exports = UInt(32.W)
  val exportStalls = UInt(32.W)
  val rejects = UInt(32.W)
  val lastInfo = UInt(32.W)
}

/** Top-level export-bus statistics/ring readback. */
class ScalarExportStats extends Bundle {
  val accepted = UInt(32.W)
  val popped = UInt(32.W)
  val stalls = UInt(32.W)
  val rejects = UInt(32.W)
  val occupancy = UInt(8.W)
  val head = UInt(4.W)
  val tail = UInt(4.W)
  val full = Bool()
  val empty = Bool()
  val selMeta = UInt(32.W)
  val selValue = UInt(32.W)
  val lastMeta = UInt(32.W)
  val lastValue = UInt(32.W)
}

/** Single scalar lane datapath.
  *
  * `op` is the class-4 MISC opcode 23..30: UADD/USUB/UAND/UOR/UXOR/USHL/
  * USHR/USAR. All operations are 32-bit; shifts use the low five bits of `b`.
  * Reserved opcodes produce zero and are rejected by the core before use.
  */
class ScalarUniformUnit extends Module {
  val io = IO(new Bundle {
    val op = Input(UInt(5.W))
    val a = Input(UInt(32.W))
    val b = Input(UInt(32.W))
    val y = Output(UInt(32.W))
  })
  val shift = io.b(4, 0)
  val y = WireDefault(0.U(32.W))
  switch(io.op) {
    is(23.U) { y := (io.a +& io.b)(31, 0) }
    is(24.U) { y := (io.a -& io.b)(31, 0) }
    is(25.U) { y := io.a & io.b }
    is(26.U) { y := io.a | io.b }
    is(27.U) { y := io.a ^ io.b }
    is(28.U) { y := io.a << shift }
    is(29.U) { y := io.a >> shift }
    is(30.U) { y := (io.a.asSInt >> shift).asUInt }
  }
  io.y := y
}

/** Bounded top-level ordered scalar export bus.
  *
  * Up to `c.numCU` CUs present one-word scalar export requests; the bus
  * round-robins accepted requests into a 16-entry two-word record ring
  * (metadata: `{seq[7:0], cu[3:0], warp[3:0], tag[15:0]}`, value: exported
  * word). Host-side selection/pop/clear come through the validated host window
  * in [[AuroraTop]]; an enabled bus only accepts mode 0 (scalar/uniform).
  * Unsupported mode/disabled requests are rejected (never silently accepted)
  * and the ring applies back-pressure to the owning CU until the host pops or
  * clears entries.
  */
class ScalarExportBus(c: AuroraConfig) extends Module {
  val Depth = 16
  val io = IO(new Bundle {
    val req = Vec(c.numCU, Flipped(Decoupled(new ScalarExportReq)))
    val enable = Input(Bool())
    val mode = Input(UInt(2.W))
    val clear = Input(Bool())
    val pop = Input(Bool())
    val sel = Input(UInt(4.W))
    val stats = Output(new ScalarExportStats)
  })

  val metaMem = RegInit(VecInit(Seq.fill(Depth)(0.U(32.W))))
  val valueMem = RegInit(VecInit(Seq.fill(Depth)(0.U(32.W))))
  val head = RegInit(0.U(4.W))
  val tail = RegInit(0.U(4.W))
  val count = RegInit(0.U(5.W))
  val seq = RegInit(0.U(8.W))
  val accepted = RegInit(0.U(32.W))
  val popped = RegInit(0.U(32.W))
  val stalls = RegInit(0.U(32.W))
  val rejects = RegInit(0.U(32.W))
  val lastMeta = RegInit(0.U(32.W))
  val lastValue = RegInit(0.U(32.W))

  val full = count === Depth.U
  val empty = count === 0.U
  val modeOk = io.enable && io.mode === 0.U
  val validVec = VecInit(io.req.map(_.valid))
  val anyValid = validVec.asUInt.orR
  val canAccept = modeOk && !full

  val idxBits = math.max(1, log2Ceil(c.numCU))
  val rr = RegInit(0.U(idxBits.W))
  val selIdx = WireDefault(0.U(idxBits.W))
  if (c.numCU == 1) {
    selIdx := 0.U
  } else {
    val n = c.numCU
    val bits = log2Ceil(n)
    val rotReq = VecInit(Seq.tabulate(n) { i =>
      val idx = ((rr +& i.U) % n.U)(bits - 1, 0)
      validVec(idx)
    })
    val off = PriorityEncoder(rotReq.asUInt)
    selIdx := ((rr +& off) % n.U)(bits - 1, 0)
  }

  for (i <- 0 until c.numCU) {
    io.req(i).ready := canAccept && (selIdx === i.U)
  }
  val selReq = if (c.numCU == 1) io.req(0) else io.req(selIdx)
  val selValid = selReq.valid
  val doPush = canAccept && selValid

  val doPop = io.pop && !empty
  val stallCount = (0 until c.numCU).map { i =>
    Mux(io.req(i).valid && !io.req(i).ready, 1.U(32.W), 0.U(32.W))
  }.reduce((a, b) => (a + b)(31, 0))
  val stallCycles = Mux(modeOk, stallCount, 0.U(32.W))
  val rejectCycle = anyValid && !modeOk

  when(io.clear) {
    head := 0.U
    tail := 0.U
    count := 0.U
    seq := 0.U
    accepted := 0.U
    popped := 0.U
    stalls := 0.U
    rejects := 0.U
    lastMeta := 0.U
    lastValue := 0.U
    for (i <- 0 until Depth) {
      metaMem(i) := 0.U
      valueMem(i) := 0.U
    }
  }.otherwise {
    stalls := stalls + stallCycles
    when(rejectCycle) { rejects := rejects + 1.U }
    when(doPush) {
      metaMem(tail) := Cat(seq, selIdx.pad(4), selReq.bits.warp,
        selReq.bits.tag)
      valueMem(tail) := selReq.bits.value
      lastMeta := Cat(seq, selIdx.pad(4), selReq.bits.warp, selReq.bits.tag)
      lastValue := selReq.bits.value
      tail := tail + 1.U
      seq := seq + 1.U
      accepted := accepted + 1.U
      if (c.numCU == 1) {
        rr := 0.U
      } else {
        rr := Mux(selIdx === (c.numCU - 1).U, 0.U, selIdx + 1.U)
      }
    }
    when(doPop) {
      head := head + 1.U
      popped := popped + 1.U
    }
    when(doPush && !doPop) { count := count + 1.U }
    .elsewhen(!doPush && doPop) { count := count - 1.U }
  }

  io.stats.accepted := accepted
  io.stats.popped := popped
  io.stats.stalls := stalls
  io.stats.rejects := rejects
  io.stats.occupancy := count.pad(8)
  io.stats.head := head
  io.stats.tail := tail
  io.stats.full := full
  io.stats.empty := empty
  io.stats.selMeta := metaMem(io.sel)
  io.stats.selValue := valueMem(io.sel)
  io.stats.lastMeta := lastMeta
  io.stats.lastValue := lastValue
}
