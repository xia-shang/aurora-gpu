package aurora

import chisel3._
import chisel3.util._

/** Warp-level matrix-multiply-accumulate (MMA) unit.
  *
  * Implements `MMA.M16N8K16` (INT8 -> INT32) for a 32-lane warp:
  *
  *   D[r][j] = C[r][j] + sum(k = 0 .. 15) A[r][k] * B[k][j]
  *
  * with A 16x16, B 16x8 and C/D 16x8.  The per-lane register layout (see
  * docs/mma.md) is "lane-linear": each fragment register block is the
  * row-major operand streamed into lanes, four bytes per register:
  *
  *   A: lane l holds A[l/2][8*(l%2) .. 8*(l%2)+7]  (regs ra .. ra+7 reserved;
  *      K=16 consumes ra, ra+1)
  *   B: lane l holds B[l/2][4*(l%2) .. 4*(l%2)+3]  (regs rb .. rb+3 reserved;
  *      K=16 consumes rb)
  *   C/D: lane l holds D[l/2][4*(l%2) .. 4*(l%2)+3] (rd .. rd+3)
  *
  * The unit is a two-stage, non-pipelined engine: `start` samples the
  * fragments and the opcode into a register bank, and `done` is asserted for
  * exactly one cycle afterwards with the result on `d`.  `start` must be a
  * one-cycle pulse.  The datapath is a balanced, parameterised dot-product
  * tree (16 signed 8x8 multipliers plus a 4-level adder tree per output
  * element, 128 elements per warp).
  *
  * FP16 (`MMA.M16N8K16.F16`, op 1) is decoded but not implemented in RTL:
  * `supported` is low and the caller must fault.  The reference emulator
  * implements the FP16 semantics (docs/mma.md section 6).
  */
object MMA {
  // Class-6 opcodes (mirror ISA.Mma and sw/aurora_asm/isa.py).
  val OP_INT8 = 0
  val OP_F16 = 1

  val M = 16
  val N = 8
  val K = 16

  /** Per-lane register blocks reserved by the fragment ABI. */
  val A_BLOCK = 8
  val B_BLOCK = 4
  val D_BLOCK = 4

  /** Registers actually consumed by the K=16 shapes. */
  val INT8_A_REGS = 2
  val INT8_B_REGS = 1
  val F16_A_REGS = 4
  val F16_B_REGS = 2

  def aRegs(op: Int): Int = if (op == OP_F16) F16_A_REGS else INT8_A_REGS
  def bRegs(op: Int): Int = if (op == OP_F16) F16_B_REGS else INT8_B_REGS
}

/** Parameterised dot-product and adder-tree helpers. */
object MMADot {
  /** Balanced two-input adder tree; the result is sign-extended to 32 bits.
    *
    * The tree depth is ceil(log2(terms.length)); every addition is width
    * growing (`+&`) so intermediate terms cannot overflow.
    */
  def tree(terms: Seq[SInt]): SInt = {
    require(terms.nonEmpty, "dot product needs at least one term")
    def go(xs: Seq[SInt]): SInt =
      if (xs.length == 1) xs.head
      else go(xs.grouped(2).map {
        case Seq(a) => a
        case Seq(a, b) => a +& b
      }.toSeq)
    go(terms).pad(32)
  }

  /** Signed INT8 dot product over `k` terms. */
  def int8Dot(as: Seq[SInt], bs: Seq[SInt]): SInt = {
    require(as.length == bs.length && as.nonEmpty)
    tree(as.zip(bs).map { case (a, b) => (a * b).asSInt })
  }
}

class MMAUnit(val lanes: Int = 32) extends Module {
  require(lanes == 32, "MMAUnit is warp-wide: lanes must be 32")
  val io = IO(new Bundle {
    val start = Input(Bool())
    val done = Output(Bool())
    val op = Input(UInt(2.W))
    val supported = Output(Bool())
    val a = Input(Vec(lanes, Vec(MMA.A_BLOCK, UInt(32.W))))
    val b = Input(Vec(lanes, Vec(MMA.B_BLOCK, UInt(32.W))))
    val c = Input(Vec(lanes, Vec(MMA.D_BLOCK, UInt(32.W))))
    val d = Output(Vec(lanes, Vec(MMA.D_BLOCK, UInt(32.W))))
  })

  // -- INT8 fragment element extraction -----------------------------------
  // All indices are compile-time constants: given (row, k) / (k, col) the
  // owning lane, register and byte lane are fixed by the fragment ABI.
  def a8(row: Int, k: Int): SInt = {
    val lane = 2 * row + k / 8
    val reg = (k % 8) / 4
    val byte = k % 4
    io.a(lane)(reg)(8 * byte + 7, 8 * byte).asSInt
  }

  def b8(k: Int, col: Int): SInt = {
    val lane = 2 * k + col / 4
    val byte = col % 4
    io.b(lane)(0)(8 * byte + 7, 8 * byte).asSInt
  }

  // -- 16x8 output dot products -------------------------------------------
  val dComb = Wire(Vec(lanes, Vec(MMA.D_BLOCK, UInt(32.W))))
  for (lane <- 0 until lanes) {
    val row = lane / 2
    for (w <- 0 until MMA.D_BLOCK) {
      val col = 4 * (lane % 2) + w
      val dot = MMADot.int8Dot(
        (0 until MMA.K).map(k => a8(row, k)),
        (0 until MMA.K).map(k => b8(k, col)))
      val acc = io.c(lane)(w).asSInt
      dComb(lane)(w) := (dot + acc).asUInt
    }
  }

  // -- start / done handshake ---------------------------------------------
  val busy = RegInit(false.B)
  val dReg = RegInit(VecInit(Seq.fill(lanes)(
    VecInit(Seq.fill(MMA.D_BLOCK)(0.U(32.W))))))

  io.supported := io.op === MMA.OP_INT8.U
  when(io.start && io.supported) {
    busy := true.B
    dReg := dComb
  }.elsewhen(busy) {
    busy := false.B
  }
  io.done := busy
  io.d := dReg
}
