package aurora

import chisel3._
import chisel3.util._

/** Warp-level matrix-multiply-accumulate (MMA) unit.
  *
  * Implements two `MMA.M16N8K16` forms for a 32-lane warp:
  *
  *   D[r][j] = C[r][j] + sum(k = 0 .. 15) A[r][k] * B[k][j]
  *
  * with A 16x16, B 16x8 and C/D 16x8:
  *
  *   op 0  `MMA.M16N8K16`       INT8 x INT8 -> INT32 accumulation
  *   op 1  `MMA.M16N8K16.F16`   FP16 x FP16 -> FP32 accumulation
  *   op 2  `MMA.M16N8K16.BF16`  BF16 x BF16 -> FP32 accumulation
  *
  * The per-lane register layout (see docs/mma.md) is "lane-linear": each
  * fragment register block is the row-major operand streamed into lanes, four
  * bytes (or two FP16 values) per register:
  *
  *   A: lane l holds A[l/2][8*(l%2) .. 8*(l%2)+7]  (regs ra .. ra+7 reserved;
  *      K=16 consumes ra, ra+1 for INT8 and ra..ra+3 for FP16/BF16)
  *   B: lane l holds B[l/2][4*(l%2) .. 4*(l%2)+3]  (regs rb .. rb+3 reserved;
  *      K=16 consumes rb for INT8 and rb, rb+1 for FP16/BF16)
  *   C/D: lane l holds D[l/2][4*(l%2) .. 4*(l%2)+3] (rd .. rd+3)
  *
  * The unit is a non-pipelined engine: `start` (a one-cycle pulse) samples the
  * fragments and the opcode, and `done` is asserted for exactly one cycle
  * afterwards with the result on `d`.
  *
  * INT8 is a two-stage engine: the dot-product tree is combinational, so
  * `done` follows `start` on the next cycle.
  *
  * FP16 and BF16 are sequential accumulators: each output element needs 16
  * binary32 round-to-nearest additions in k order (docs/mma.md section 6),
  * so the unit walks k = 0..15, one step per cycle, updating all 128
  * accumulator elements in parallel.  `done` follows 16 cycles after `start`.
  * Both FP16 x FP16 (22-bit product significand) and BF16 x BF16 (16-bit)
  * products are exact in binary32, so `FP32Mul` followed by `FP32Add`
  * reproduces the reference `binary64 product, binary32 rounded sum`
  * semantics exactly.  The only difference is the input widening: FP16 uses
  * `FP16ToFP32` (exact, subnormal-aware) and BF16 appends 16 zero bits.
  */
object MMA {
  // Class-6 opcodes (mirror ISA.Mma and sw/aurora_asm/isa.py).
  val OP_INT8 = 0
  val OP_F16 = 1
  val OP_BF16 = 2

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
  val BF16_A_REGS = 4
  val BF16_B_REGS = 2

  /** Cycles from the `start` edge to `done` for each supported op. */
  val INT8_CYCLES = 1
  val F16_CYCLES = K
  val BF16_CYCLES = K

  def aRegs(op: Int): Int = if (op == OP_INT8) INT8_A_REGS else F16_A_REGS
  def bRegs(op: Int): Int = if (op == OP_INT8) INT8_B_REGS else F16_B_REGS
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

  // -- FP16 fragment element extraction -----------------------------------
  // Two halves per word, low half first (sw/aurora_asm/mma.py pack_f16_*).
  def a16(row: Int, k: Int): UInt = {
    val lane = 2 * row + k / 8
    val word = (k % 8) / 2
    val half = k % 2
    io.a(lane)(word)(16 * half + 15, 16 * half)
  }

  def b16(k: Int, col: Int): UInt = {
    val lane = 2 * k + col / 4
    val word = (col % 4) / 2
    val half = col % 2
    io.b(lane)(word)(16 * half + 15, 16 * half)
  }

  /** C/D element (row, col): 32-bit word in the lane-linear layout. */
  def dWord(row: Int, col: Int): Int = 2 * row + col / 4

  // -- INT8 16x8 output dot products (combinational) -----------------------
  val dInt8 = Wire(Vec(lanes, Vec(MMA.D_BLOCK, UInt(32.W))))
  for (lane <- 0 until lanes) {
    val row = lane / 2
    for (w <- 0 until MMA.D_BLOCK) {
      val col = 4 * (lane % 2) + w
      val dot = MMADot.int8Dot(
        (0 until MMA.K).map(k => a8(row, k)),
        (0 until MMA.K).map(k => b8(k, col)))
      val acc = io.c(lane)(w).asSInt
      dInt8(lane)(w) := (dot + acc).asUInt
    }
  }

  // -- FP16 / BF16 sequential datapath ------------------------------------
  // Fragments are sampled into matrix form on `start`, so the per-step
  // operand selection is a compile-time-shaped mux over the k step counter.
  val aMat = Reg(Vec(MMA.M, Vec(MMA.K, UInt(16.W))))
  val bMat = Reg(Vec(MMA.K, Vec(MMA.N, UInt(16.W))))
  val cMat = Reg(Vec(MMA.M, Vec(MMA.N, UInt(32.W))))
  val step = RegInit(0.U(log2Ceil(MMA.K).W))

  // bfloat16 is the high half of binary32: widening is a bit shift and is
  // exact for normals, subnormals, infinities and NaN payloads.
  val isBF16 = RegInit(false.B)
  val aF32 = Wire(Vec(MMA.M, UInt(32.W)))
  val bF32 = Wire(Vec(MMA.N, UInt(32.W)))
  for (r <- 0 until MMA.M) {
    val cvt = Module(new FP16ToFP32)
    cvt.io.a := aMat(r)(step)
    aF32(r) := Mux(isBF16, Cat(aMat(r)(step), 0.U(16.W)), cvt.io.out)
  }
  for (j <- 0 until MMA.N) {
    val cvt = Module(new FP16ToFP32)
    cvt.io.a := bMat(step)(j)
    bF32(j) := Mux(isBF16, Cat(bMat(step)(j), 0.U(16.W)), cvt.io.out)
  }

  val accNext = Wire(Vec(MMA.M, Vec(MMA.N, UInt(32.W))))
  for (r <- 0 until MMA.M) {
    for (j <- 0 until MMA.N) {
      val mul = Module(new FP32Mul)
      mul.io.a := aF32(r)
      mul.io.b := bF32(j)
      val add = Module(new FP32Add)
      add.io.a := cMat(r)(j)
      add.io.b := mul.io.out
      accNext(r)(j) := add.io.out
    }
  }

  // -- start / done handshake ---------------------------------------------
  val busy = RegInit(false.B)
  val isFloat = RegInit(false.B)
  val donePulse = RegInit(false.B)
  val dReg = RegInit(VecInit(Seq.fill(lanes)(
    VecInit(Seq.fill(MMA.D_BLOCK)(0.U(32.W))))))

  io.supported := io.op === MMA.OP_INT8.U || io.op === MMA.OP_F16.U ||
    io.op === MMA.OP_BF16.U
  io.d := dReg

  donePulse := false.B
  when(io.start && io.supported) {
    busy := true.B
    isFloat := io.op =/= MMA.OP_INT8.U
    isBF16 := io.op === MMA.OP_BF16.U
    step := 0.U
    when(io.op =/= MMA.OP_INT8.U) {
      for (r <- 0 until MMA.M) {
        for (k <- 0 until MMA.K) { aMat(r)(k) := a16(r, k) }
      }
      for (k <- 0 until MMA.K) {
        for (j <- 0 until MMA.N) { bMat(k)(j) := b16(k, j) }
      }
      for (r <- 0 until MMA.M) {
        for (j <- 0 until MMA.N) { cMat(r)(j) := io.c(dWord(r, j))(j % 4) }
      }
    }.otherwise {
      dReg := dInt8
    }
  }.elsewhen(busy) {
    when(isFloat) {
      for (r <- 0 until MMA.M) {
        for (j <- 0 until MMA.N) { cMat(r)(j) := accNext(r)(j) }
      }
      when(step === (MMA.K - 1).U) {
        for (r <- 0 until MMA.M) {
          for (j <- 0 until MMA.N) {
            dReg(dWord(r, j))(j % 4) := accNext(r)(j)
          }
        }
        busy := false.B
        donePulse := true.B
      }.otherwise {
        step := step + 1.U
      }
    }.otherwise {
      busy := false.B
    }
  }

  // INT8 keeps its original one-cycle done; FP16/BF16 pulse done after the
  // last accumulator step.
  io.done := donePulse || (busy && !isFloat)
}
