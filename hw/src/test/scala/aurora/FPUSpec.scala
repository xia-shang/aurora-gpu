package aurora

import chisel3._
import chisel3.simulator.EphemeralSimulator._
import munit.FunSuite

/** Directed IEEE-754 corner cases for the FP32 datapath. */
class FPUSpec extends FunSuite {

  override def munitTimeout: scala.concurrent.duration.Duration =
    scala.concurrent.duration.Duration(300, "s")

  private def eval(op: UInt, a: BigInt, b: BigInt): BigInt = {
    var result = BigInt(0)
    simulate(new FPU) { dut =>
      dut.io.op.poke(op)
      dut.io.typ.poke(0.U)
      dut.io.a.poke(a.U(32.W))
      dut.io.b.poke(b.U(32.W))
      dut.io.c.poke(0.U)
      dut.io.pred.poke(false.B)
      dut.io.absA.poke(false.B)
      dut.io.absB.poke(false.B)
      dut.io.negA.poke(false.B)
      dut.io.negB.poke(false.B)
      dut.io.sat.poke(false.B)
      dut.clock.step()
      result = dut.io.y.peek().litValue
    }
    result
  }

  private val PosZero = BigInt(0x00000000L)
  private val NegZero = BigInt(0x80000000L)

  test("FMIN returns negative zero for any signed-zero pair") {
    for ((a, b) <- Seq((PosZero, NegZero), (NegZero, PosZero),
                       (NegZero, NegZero))) {
      assertEquals(eval(ISA.Fp.FMIN.U, a, b), NegZero,
                   f"FMIN(${a}%08x, ${b}%08x)")
    }
    assertEquals(eval(ISA.Fp.FMIN.U, PosZero, PosZero), PosZero)
  }

  test("FMAX returns positive zero unless both operands are negative zero") {
    for ((a, b) <- Seq((PosZero, NegZero), (NegZero, PosZero),
                       (PosZero, PosZero))) {
      assertEquals(eval(ISA.Fp.FMAX.U, a, b), PosZero,
                   f"FMAX(${a}%08x, ${b}%08x)")
    }
    assertEquals(eval(ISA.Fp.FMAX.U, NegZero, NegZero), NegZero)
  }

  test("FADD/FSUB preserve the IEEE zero sign") {
    assertEquals(eval(ISA.Fp.FADD.U, NegZero, NegZero), NegZero)
    assertEquals(eval(ISA.Fp.FADD.U, PosZero, NegZero), PosZero)
    assertEquals(eval(ISA.Fp.FADD.U, NegZero, PosZero), PosZero)
    // -0 - -0 == -0 + +0 == +0
    assertEquals(eval(ISA.Fp.FSUB.U, NegZero, NegZero), PosZero)
  }

  test("FMUL normalizes subnormal significands") {
    // 0x000010f5 * -146.59356689453125 = 0x8009b5cb (subnormal).
    assertEquals(eval(ISA.Fp.FMUL.U, BigInt(0x000010f5L),
                      BigInt(0xc31297f4L)),
                 BigInt(0x8009b5cbL))
    // Subnormal * 1.0 is exact.
    assertEquals(eval(ISA.Fp.FMUL.U, BigInt(0x000010f5L),
                      BigInt(0x3f800000L)),
                 BigInt(0x000010f5L))
    // Normal path regression: 1.5 * 2.25 = 3.375.
    assertEquals(eval(ISA.Fp.FMUL.U, BigInt(0x3fc00000L),
                      BigInt(0x40100000L)),
                 BigInt(0x40580000L))
    // Overflow must saturate to infinity even when the wide exponent exceeds
    // the 8-bit field before rounding.
    assertEquals(eval(ISA.Fp.FMUL.U, BigInt(0x7f000000L),
                      BigInt(0x40000000L)),
                 BigInt(0x7f800000L))
  }
}
