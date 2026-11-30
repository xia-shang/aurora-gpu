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
