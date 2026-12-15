package aurora

import chisel3._
import chisel3.util._

/** 32-bit integer datapath. Pure combinational. */
class ALU extends Module {
  val io = IO(new Bundle {
    val op = Input(UInt(5.W))
    val typ = Input(UInt(3.W))
    val a = Input(UInt(32.W))
    val b = Input(UInt(32.W))
    val c = Input(UInt(32.W))
    val lut = Input(UInt(8.W))
    val y = Output(UInt(32.W))
    val cmp = Output(Bool())
  })

  val a = io.a
  val b = io.b
  val c = io.c
  val sh = b(4, 0)
  val signed = !io.typ(0)

  val aS = a.asSInt
  val bS = b.asSInt

  val lt = Mux(signed, aS < bS, a < b)
  val le = Mux(signed, aS <= bS, a <= b)
  val gt = Mux(signed, aS > bS, a > b)
  val ge = Mux(signed, aS >= bS, a >= b)

  io.cmp := MuxLookup(io.op, false.B)(
    Seq(
      ISA.Alu.SETP_EQ.U -> (a === b),
      ISA.Alu.SETP_LT.U -> lt,
      ISA.Alu.SETP_LE.U -> le,
      ISA.Alu.SETP_GT.U -> gt,
      ISA.Alu.SETP_NE.U -> (a =/= b),
      ISA.Alu.SETP_GE.U -> ge
    )
  )

  val sext = MuxLookup(io.typ(1, 0), a)(
    Seq(
      0.U -> a(7, 0).pad(32),
      1.U -> a(7, 0).asSInt.pad(32).asUInt,
      2.U -> a(15, 0).pad(32),
      3.U -> a(15, 0).asSInt.pad(32).asUInt
    )
  )

  val lop3 = VecInit((0 until 32).map { i =>
    io.lut(Cat(a(i), b(i), c(i)))
  }).asUInt

  val clz = Mux(a === 0.U, 32.U(6.W), PriorityEncoder(Reverse(a)))

  val ash = a(4, 0)
  val bmsk = Mux(ash === 31.U, "h7fffffff".U, ((1.U(33.W) << ash) - 1.U)(31, 0))

  io.y := MuxLookup(io.op, 0.U)(
    Seq(
      ISA.Alu.IADD.U -> (a + b),
      ISA.Alu.ISUB.U -> (a - b),
      ISA.Alu.IMUL.U -> (a * b),
      ISA.Alu.IMAD.U -> (a * b + c),
      ISA.Alu.AND.U -> (a & b),
      ISA.Alu.OR.U -> (a | b),
      ISA.Alu.XOR.U -> (a ^ b),
      ISA.Alu.SHL.U -> (a << sh),
      ISA.Alu.SHR.U -> (a >> sh),
      ISA.Alu.SAR.U -> (aS >> sh).asUInt,
      ISA.Alu.MIN.U -> Mux(signed, Mux(aS < bS, a, b), Mux(a < b, a, b)),
      ISA.Alu.MAX.U -> Mux(signed, Mux(aS > bS, a, b), Mux(a > b, a, b)),
      ISA.Alu.IABS.U -> Mux(a === "h80000000".U, "h7fffffff".U, Mux(a(31), (0.U - a), a)),
      ISA.Alu.POPC.U -> PopCount(a),
      ISA.Alu.CLZ.U -> clz,
      ISA.Alu.BREV.U -> Reverse(a),
      ISA.Alu.SEXT.U -> Mux(io.typ < 4.U, sext, a),
      ISA.Alu.SHF.U -> (Cat(a, b) >> c(4, 0))(31, 0),
      ISA.Alu.LOP3.U -> lop3,
      ISA.Alu.NOT.U -> (~a),
      ISA.Alu.BMSK.U -> bmsk,
      ISA.Alu.NOP.U -> a
    )
  )
}

/** Tiny combinational helper used by the rasterizer for integer edge functions. */
object EdgeFn {
  def apply(ax: SInt, ay: SInt, bx: SInt, by: SInt, px: SInt, py: SInt): SInt =
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}

/** 64-bit integer ALU datapath for the 64-bit ALU slice. Pure combinational.
  *
  * `isSys` selects the v2-C class-7 word layout (LEA.64 and opcodes 21..30);
  * otherwise the v1 class-0 64-bit ops (IMAD.WIDE, IADD64, ISUB64,
  * SETP.EQ64).  Pair operands are aligned even GPR pairs, low word first;
  * alignment and reserved-field checks live in SIMTCore so a faulting word
  * never commits.
  */
class ALU64 extends Module {
  val io = IO(new Bundle {
    val isSys = Input(Bool())
    val op = Input(UInt(5.W))
    val typ = Input(UInt(3.W))
    val sel3 = Input(UInt(3.W))
    val a = Input(UInt(32.W))
    val b = Input(UInt(32.W))
    val aPair = Input(UInt(64.W))
    val bPair = Input(UInt(64.W))
    val cPair = Input(UInt(64.W))
    val predSel = Input(Bool())
    val y = Output(UInt(64.W))
    val cmp = Output(Bool())
  })

  val aPair = io.aPair
  val bPair = io.bPair
  val unsigned = io.typ(0)
  val lt = Mux(unsigned, aPair < bPair, aPair.asSInt < bPair.asSInt)
  val le = Mux(unsigned, aPair <= bPair, aPair.asSInt <= bPair.asSInt)
  val gt = Mux(unsigned, aPair > bPair, aPair.asSInt > bPair.asSInt)
  val ge = Mux(unsigned, aPair >= bPair, aPair.asSInt >= bPair.asSInt)

  val prodSigned = Wire(SInt(64.W))
  prodSigned := io.a.asSInt * io.b.asSInt
  val prod = prodSigned.asUInt

  // Explicit six-stage barrel shifters keep the combinational width bounded
  // at 64 bits (CIRCT's variable-width dynamic shift lowering is expensive).
  val sh = io.b(5, 0)
  def shl64(x: UInt): UInt = {
    var v = x
    for (i <- 0 until 6) {
      val n = 1 << i
      v = Mux(sh(i), (v << n)(63, 0), v)
    }
    v
  }
  def shr64(x: UInt): UInt = {
    var v = x
    for (i <- 0 until 6) {
      val n = 1 << i
      v = Mux(sh(i), v >> n, v)
    }
    v
  }
  def sar64(x: UInt): UInt = {
    var v = x
    for (i <- 0 until 6) {
      val n = 1 << i
      val fill = Fill(n, v(63))
      val shifted = Cat(fill, v(63, n))
      v = Mux(sh(i), shifted, v)
    }
    v
  }
  val shl = shl64(aPair)
  val shr = shr64(aPair)
  val sar = sar64(aPair)
  val ext = Mux(io.sel3 === ISA.Sys.EXT_ZEXT.U,
    Cat(0.U(32.W), io.a),
    Cat(Fill(32, io.a(31)), io.a))

  val sysCmp = MuxLookup(io.sel3, false.B)(Seq(
    ISA.Sys.CMP_NE.U -> (aPair =/= bPair),
    ISA.Sys.CMP_LT.U -> lt,
    ISA.Sys.CMP_LE.U -> le,
    ISA.Sys.CMP_GT.U -> gt,
    ISA.Sys.CMP_GE.U -> ge
  ))

  val sysY = WireDefault(0.U(64.W))
  switch(io.op) {
    is(ISA.Sys.AND64.U) { sysY := aPair & bPair }
    is(ISA.Sys.OR64.U) { sysY := aPair | bPair }
    is(ISA.Sys.XOR64.U) { sysY := aPair ^ bPair }
    is(ISA.Sys.SHL64.U) { sysY := shl }
    is(ISA.Sys.SHR64.U) { sysY := shr }
    is(ISA.Sys.SAR64.U) { sysY := sar }
    is(ISA.Sys.SEL64.U) { sysY := Mux(io.predSel, aPair, bPair) }
    is(ISA.Sys.EXT64.U) { sysY := ext }
    is(ISA.Sys.MOV64.U) { sysY := aPair }
    // LEA.64: base pair + zero-extended 32-bit index, mod 2^64.
    is(ISA.Sys.LEA64.U) { sysY := aPair + Cat(0.U(32.W), io.b) }
  }

  val aluY = WireDefault(0.U(64.W))
  switch(io.op) {
    is(ISA.Alu.IMAD_WIDE.U) { aluY := prod + io.cPair }
    is(ISA.Alu.IADD64.U) { aluY := aPair + bPair }
    is(ISA.Alu.ISUB64.U) { aluY := aPair - bPair }
  }

  io.y := Mux(io.isSys, sysY, aluY)
  io.cmp := Mux(io.isSys,
    Mux(io.op === ISA.Sys.SETP64.U, sysCmp, false.B),
    Mux(io.op === ISA.Alu.SETP_EQ64.U, aPair === bPair, false.B))
}
