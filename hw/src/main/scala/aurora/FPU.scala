package aurora

import chisel3._
import chisel3.util._

object FPUtil {
  def qNaN: UInt = "h7fc00000".U(32.W)
  def inf(sign: Bool): UInt = Cat(sign, 255.U(8.W), 0.U(23.W))
  def isNaN(x: UInt): Bool = (x(30, 23) === 255.U) && (x(22, 0) =/= 0.U)
  def isInf(x: UInt): Bool = (x(30, 23) === 255.U) && (x(22, 0) === 0.U)
  def isZero(x: UInt): Bool = x(30, 0) === 0.U
  def clz32(x: UInt): UInt = Mux(x === 0.U, 32.U(6.W), PriorityEncoder(Reverse(x)))
}

/** IEEE-754 binary32 addition/subtraction, round-to-nearest-even.
  * Supports normal and subnormal inputs; subnormal outputs are produced exactly.
  */
class FP32Add extends Module {
  val io = IO(new Bundle {
    val a = Input(UInt(32.W))
    val b = Input(UInt(32.W))
    val out = Output(UInt(32.W))
  })

  val sa = io.a(31)
  val ea = io.a(30, 23)
  val fa = io.a(22, 0)
  val sb = io.b(31)
  val eb = io.b(30, 23)
  val fb = io.b(22, 0)

  val nanA = FPUtil.isNaN(io.a)
  val nanB = FPUtil.isNaN(io.b)
  val infA = FPUtil.isInf(io.a)
  val infB = FPUtil.isInf(io.b)

  val sigA = Cat(ea =/= 0.U, fa)
  val sigB = Cat(eb =/= 0.U, fb)
  val expA = Mux(ea === 0.U, 1.U, ea)
  val expB = Mux(eb === 0.U, 1.U, eb)

  val aLarger = (expA > expB) || (expA === expB && sigA >= sigB)
  val bigSign = Mux(aLarger, sa, sb)
  val smallSign = Mux(aLarger, sb, sa)
  val bigExp = Mux(aLarger, expA, expB)
  val bigSig = Mux(aLarger, sigA, sigB)
  val smallSig = Mux(aLarger, sigB, sigA)

  val diff = Mux(aLarger, expA - expB, expB - expA)
  val diffClamped = Mux(diff > 40.U, 40.U, diff)
  val smallShifted = (smallSig << 3) >> diffClamped
  val droppedSmall = ((smallSig << 3) & ((1.U(64.W) << diffClamped) - 1.U)) =/= 0.U

  val sameSign = sa === sb
  val bigExt = bigSig.pad(29) << 3
  val smallExt = smallShifted.pad(29)
  // Subtraction: the bits of the smaller significand that `smallShifted`
  // truncates are a fraction delta in (0,1) at the guard-bit scale.  The
  // exact value is bigExt - smallShifted - delta, so borrow one and let the
  // sticky bit represent (1 - delta).  Without the borrow the result rounds
  // up across a tie (the FP16 MMA accumulator chains hit this).
  val borrow = Mux(sameSign, false.B, droppedSmall)
  val sumRaw = Wire(UInt(30.W))
  sumRaw := Mux(sameSign, bigExt +& smallExt, bigExt - smallExt - borrow)
  val stickyRaw = droppedSmall

  val mag = sumRaw(28, 0)
  val isZeroRes = mag === 0.U
  val msbEnc = Mux(isZeroRes, 0.U, PriorityEncoder(Reverse(mag)))
  val msb = 28.U - msbEnc
  val right0 = Mux(msb > 26.U, msb - 26.U, 0.U)
  val left0 = Mux(msb < 26.U, 26.U - msb, 0.U)

  val expBase = bigExp.zext.asSInt + right0.zext.asSInt - left0.zext.asSInt
  val expNorm = Wire(SInt(11.W))
  expNorm := expBase
  val subnormal = expNorm < 1.S
  val extraRight = Mux(subnormal, 1.S - expNorm, 0.S)
  val finalExpPre = Mux(subnormal, 0.U, expNorm.asUInt)(7, 0)

  val totalRight = (right0 + extraRight.asUInt)(6, 0)
  val totalRightC = Mux(totalRight > 40.U, 40.U, totalRight)
  val wide = (mag << left0).pad(64)
  val shifted = (wide >> totalRightC)(28, 0)
  val droppedRound = (wide & ((1.U(64.W) << totalRightC) - 1.U)) =/= 0.U
  val sticky = stickyRaw || droppedRound || shifted(0)

  val guard = shifted(2)
  val roundBit = shifted(1)
  val lsb = shifted(3)
  val roundUp = guard && (roundBit || sticky || lsb)
  val rounded = shifted +& Mux(roundUp, 4.U, 0.U)
  val carry = rounded(27)
  val sigFinal = Mux(carry, rounded(27, 0) >> 1, rounded)
  val expFinal = finalExpPre +& carry

  val frac = sigFinal(25, 3)
  val normalOut = Cat(bigSign, expFinal(7, 0), frac)
  val overflow = expFinal >= 255.U

  val bothInfOpposite = infA && infB && (sa =/= sb)
  val nanRes = nanA || nanB || bothInfOpposite
  val infRes = infA || infB

  io.out := Mux(
    nanRes,
    FPUtil.qNaN,
    Mux(
      infRes,
      FPUtil.inf(bigSign),
      Mux(
        isZeroRes,
        Cat(sa && sb, 0.U(31.W)),
        Mux(overflow, FPUtil.inf(bigSign), normalOut)
      )
    )
  )
}

/** IEEE-754 binary32 multiplication, round-to-nearest-even. */
class FP32Mul extends Module {
  val io = IO(new Bundle {
    val a = Input(UInt(32.W))
    val b = Input(UInt(32.W))
    val out = Output(UInt(32.W))
  })

  val sa = io.a(31)
  val ea = io.a(30, 23)
  val fa = io.a(22, 0)
  val sb = io.b(31)
  val eb = io.b(30, 23)
  val fb = io.b(22, 0)

  val nanA = FPUtil.isNaN(io.a)
  val nanB = FPUtil.isNaN(io.b)
  val infA = FPUtil.isInf(io.a)
  val infB = FPUtil.isInf(io.b)
  val zeroA = FPUtil.isZero(io.a)
  val zeroB = FPUtil.isZero(io.b)

  val sigA = Cat(ea =/= 0.U, fa)
  val sigB = Cat(eb =/= 0.U, fb)
  val expA = Mux(ea === 0.U, 1.U, ea)
  val expB = Mux(eb === 0.U, 1.U, eb)

  val prod = sigA * sigB
  // The significand product is normalized so bit 46 is the leading one. A
  // product of two subnormal inputs (or one subnormal and one normal) can have
  // its leading bit far below bit 46, so shift left as needed; a full product
  // of two normal significands can reach bit 47 and shifts right by one.
  // PriorityEncoder(Reverse(x)) is the distance from the MSB, so subtract it
  // from 47 to get the leading-bit index.
  val lead = 47.U - PriorityEncoder(Reverse(prod))
  val leftShift = Mux(lead < 46.U, 46.U - lead, 0.U)
  val rightShift = Mux(lead > 46.U, lead - 46.U, 0.U)
  val prodWide = (prod << leftShift)(95, 0)
  val prodN = (prodWide >> rightShift)(95, 0)
  val shiftSticky = Mux(rightShift === 1.U, prod(0), false.B)
  // True exponent, then the subnormal-output right shift. Use 12-bit signed
  // arithmetic so a large accumulated exponent cannot wrap before the overflow
  // check.
  val eA = expA.zext.pad(12).asSInt
  val eB = expB.zext.pad(12).asSInt
  val eLead = lead.zext.pad(12).asSInt
  val expN0 = eA + eB - 127.S(12.W) + eLead - 46.S(12.W)
  val expOverflow = expN0 >= 255.S

  val subnormal = expN0 < 1.S
  val extraRight = Mux(subnormal, 1.S - expN0, 0.S)
  val expNorm = Mux(subnormal, 0.U, expN0.asUInt)(7, 0)

  val extraC = Mux(extraRight > 70.S, 70.U, extraRight.asUInt)(7, 0)
  val shifted = (prodN >> extraC)(95, 0)
  val dropped = (prodN & ((BigInt(1) << 96).U - 1.U) & ((1.U(96.W) << extraC) - 1.U)) =/= 0.U
  // Bits 22/21/23 of the normalized value are guard/round/lsb; everything
  // below bit 20 and any right-shifted product bit is sticky.
  val guard = shifted(22)
  val roundBit = shifted(21)
  val lsb = shifted(23)
  val sticky = shiftSticky || dropped || shifted(20, 0).orR
  val roundUp = guard && (roundBit || sticky || lsb)
  val rounded = shifted +& (Mux(roundUp, 1.U, 0.U) << 22)
  val carry = rounded(47)
  val sigFinal = Mux(carry, rounded >> 1, rounded)
  val expFinal = expNorm +& carry

  val frac = sigFinal(45, 23)
  val normalOut = Cat(sa ^ sb, expFinal(7, 0), frac)
  val nanRes = nanA || nanB || (infA && zeroB) || (infB && zeroA)
  val infRes = infA || infB
  val zeroRes = zeroA || zeroB

  io.out := Mux(
    nanRes,
    FPUtil.qNaN,
    Mux(
      infRes,
      FPUtil.inf(sa ^ sb),
      Mux(zeroRes, Cat(sa ^ sb, 0.U(31.W)), Mux(expOverflow || expFinal >= 255.U, FPUtil.inf(sa ^ sb), normalOut))
    )
  )
}

/** IEEE-754 binary16 to binary32 conversion, exact (never rounds).
  *
  * Every binary16 value is exactly representable in binary32, including the
  * subnormal range (half 2^-24 becomes a normal binary32 number).  NaNs are
  * canonicalised to the positive quiet NaN, matching the Python reference
  * emulator and the gem5 AISA interpreter; infinities keep their sign.
  *
  * This is the converter the FP16 MMA datapath uses to feed exact FP16xFP16
  * products into binary32 multipliers/adders (docs/mma.md section 6).
  */
class FP16ToFP32 extends Module {
  val io = IO(new Bundle {
    val a = Input(UInt(16.W))
    val out = Output(UInt(32.W))
  })

  val sign = io.a(15)
  val exp = io.a(14, 10)
  val frac = io.a(9, 0)

  val isZero = exp === 0.U && frac === 0.U
  val isSub = exp === 0.U && frac =/= 0.U
  val isNaN = exp === 31.U && frac =/= 0.U
  val isInf = exp === 31.U && frac === 0.U

  // Subnormal half: frac * 2^-24 = 1.<frac> * 2^(p-24), p = top bit of frac.
  // The 5-bit shift (14..23) keeps the dynamic shifter small.
  // Index (0..9) of frac's highest set bit.  PriorityEncoder(Reverse(x))
  // counts leading zeros, so subtract from the field width.
  val p = 9.U - PriorityEncoder(Reverse(frac))
  val shift = (23.U - p)(4, 0)
  val subMant = (frac << shift)(22, 0)
  val subExp = (103.U +& p)(7, 0)

  io.out := Mux(
    isZero,
    Cat(sign, 0.U(31.W)),
    Mux(
      isNaN,
      FPUtil.qNaN,
      Mux(
        isInf,
        Cat(sign, 255.U(8.W), 0.U(23.W)),
        Mux(
          isSub,
          Cat(sign, subExp, subMant),
          Cat(sign, (exp +& 112.U)(7, 0), (frac << 13)(22, 0))
        )
      )
    )
  )
}

/** Float to integer, round toward zero, saturating. */
class FP32ToInt(unsigned: Boolean) extends Module {
  val io = IO(new Bundle {
    val a = Input(UInt(32.W))
    val out = Output(UInt(32.W))
  })

  val sign = io.a(31)
  val exp = io.a(30, 23)
  val frac = io.a(22, 0)
  val mant = Cat(exp =/= 0.U && exp =/= 255.U, frac)

  val e = exp.zext - 150.S
  val magWide = Mux(
    e >= 0.S,
    Mux(e > 40.S, "hffffffffff".U(64.W), (mant.pad(64) << e.asUInt)(63, 0)),
    Mux(e < -32.S, 0.U, (mant.pad(64) >> (-e).asUInt)(63, 0))
  )
  val mag = magWide(31, 0)
  val isNaN = FPUtil.isNaN(io.a)
  val isInf = FPUtil.isInf(io.a)
  val posSat = Mux(unsigned.B, "hffffffff".U, "h7fffffff".U)
  val negSat = Mux(unsigned.B, 0.U(32.W), "h80000000".U)

  val res = Mux(
    isNaN,
    0.U(32.W),
    Mux(
      isInf,
      Mux(sign, negSat, posSat),
      Mux(
        e > 31.S,
        Mux(sign, negSat, posSat),
        Mux(
          sign,
          Mux(unsigned.B, 0.U(32.W), 0.U(32.W) - mag),
          Mux(unsigned.B, mag, Mux(mag(31), posSat, mag))
        )
      )
    )
  )
  io.out := res
}

/** Signed or unsigned 32-bit integer to binary32. */
class IntToFP32(signed: Boolean) extends Module {
  val io = IO(new Bundle {
    val a = Input(UInt(32.W))
    val out = Output(UInt(32.W))
  })

  val sign = Mux(signed.B, io.a(31), false.B)
  val mag = Mux(sign, 0.U(32.W) - io.a, io.a)

  val lz = FPUtil.clz32(mag)
  val norm = mag << lz
  val exp = (127.U(8.W) + 31.U(8.W) - lz)(7, 0)
  val mant24 = norm(31, 8)

  val guard = norm(7)
  val roundBit = norm(6)
  val sticky = norm(5, 0).orR
  val roundUp = guard && (roundBit || sticky || mant24(0))
  val rounded = mant24 +& Mux(roundUp, 1.U, 0.U)
  val carry = rounded(24)
  val mantFinal = Mux(carry, rounded >> 1, rounded)(23, 0)
  val expFinal = exp +& carry

  io.out := Mux(
    mag === 0.U,
    0.U(32.W),
    Cat(sign, expFinal(7, 0), mantFinal(22, 0))
  )
}

/** Combined FP32 execution unit. One lane, combinational. */
class FPU extends Module {
  val io = IO(new Bundle {
    val op = Input(UInt(5.W))
    val typ = Input(UInt(3.W))
    val a = Input(UInt(32.W))
    val b = Input(UInt(32.W))
    val c = Input(UInt(32.W))
    val pred = Input(Bool())
    val absA = Input(Bool())
    val negA = Input(Bool())
    val absB = Input(Bool())
    val negB = Input(Bool())
    val sat = Input(Bool())
    val y = Output(UInt(32.W))
    val cmp = Output(Bool())
    val unsupported = Output(Bool())
  })

  val absA = Mux(io.absA, Cat(0.U(1.W), io.a(30, 0)), io.a)
  val absB = Mux(io.absB, Cat(0.U(1.W), io.b(30, 0)), io.b)
  val a = Mux(io.negA, Cat(~absA(31), absA(30, 0)), absA)
  val b = Mux(io.negB, Cat(~absB(31), absB(30, 0)), absB)

  val add = Module(new FP32Add)
  add.io.a := a
  add.io.b := Mux(io.op === ISA.Fp.FSUB.U, Cat(~b(31), b(30, 0)), b)
  val mul = Module(new FP32Mul)
  mul.io.a := a
  mul.io.b := b
  val fmaAdd = Module(new FP32Add)
  fmaAdd.io.a := mul.io.out
  fmaAdd.io.b := io.c

  val f2iS = Module(new FP32ToInt(false))
  f2iS.io.a := a
  val f2iU = Module(new FP32ToInt(true))
  f2iU.io.a := a
  val i2fS = Module(new IntToFP32(true))
  i2fS.io.a := a
  val i2fU = Module(new IntToFP32(false))
  i2fU.io.a := a

  val aNaN = FPUtil.isNaN(a)
  val bNaN = FPUtil.isNaN(b)
  val aZero = FPUtil.isZero(a)
  val bZero = FPUtil.isZero(b)
  val aNeg = a(31)
  val bNeg = b(31)
  val aMag = a(30, 0)
  val bMag = b(30, 0)
  val eq = !(aNaN || bNaN) && ((a === b) || (aZero && bZero))
  val ltSign = Mux(aNeg ^ bNeg, aNeg, Mux(aNeg, aMag > bMag, aMag < bMag)) && !eq
  val gtSign = Mux(aNeg ^ bNeg, bNeg, Mux(aNeg, aMag < bMag, aMag > bMag)) && !eq
  val lt = !(aNaN || bNaN) && ltSign
  val gt = !(aNaN || bNaN) && gtSign
  val le = lt || eq
  val ge = gt || eq
  val fmin = Mux(aNaN, b, Mux(bNaN, a, Mux(aZero && bZero, Cat(a(31) || b(31), 0.U(31.W)), Mux(lt, a, b))))
  val fmax = Mux(aNaN, b, Mux(bNaN, a, Mux(aZero && bZero, Cat(a(31) && b(31), 0.U(31.W)), Mux(gt, a, b))))

  val divSqrt = (io.op === ISA.Fp.FDIV.U) || (io.op === ISA.Fp.FSQRT.U) ||
    (io.op === ISA.Fp.FRCP.U) || (io.op === ISA.Fp.FRSQ.U)

  io.cmp := MuxLookup(io.op, false.B)(
    Seq(
      ISA.Fp.FSETP_LT.U -> lt,
      ISA.Fp.FSETP_LE.U -> le,
      ISA.Fp.FSETP_GT.U -> gt,
      ISA.Fp.FSETP_EQ.U -> eq,
      // NE is unordered-or-unequal. `eq` already canonicalises +0/-0 and is
      // false for NaN, so !eq is exactly the IEEE result (raw-bit a =/= b
      // wrongly reports +0.0 and -0.0 as unequal).
      ISA.Fp.FSETP_NE.U -> !eq,
      ISA.Fp.FSETP_GE.U -> ge,
      ISA.Fp.FCHK.U -> !(aNaN || FPUtil.isInf(a))
    )
  )

  val base = MuxLookup(io.op, FPUtil.qNaN)( 
    Seq(
      ISA.Fp.FADD.U -> add.io.out,
      ISA.Fp.FSUB.U -> add.io.out,
      ISA.Fp.FMUL.U -> mul.io.out,
      ISA.Fp.FFMA.U -> fmaAdd.io.out,
      ISA.Fp.FMIN.U -> fmin,
      ISA.Fp.FMAX.U -> fmax,
      ISA.Fp.F2I_S32.U -> f2iS.io.out,
      ISA.Fp.F2I_U32.U -> f2iU.io.out,
      ISA.Fp.I2F_S32.U -> i2fS.io.out,
      ISA.Fp.I2F_U32.U -> i2fU.io.out,
      ISA.Fp.FSETP_LT.U -> 0.U,
      ISA.Fp.FSETP_LE.U -> 0.U,
      ISA.Fp.FSETP_GT.U -> 0.U,
      ISA.Fp.FSETP_EQ.U -> 0.U,
      ISA.Fp.FSETP_NE.U -> 0.U,
      ISA.Fp.FSETP_GE.U -> 0.U,
      ISA.Fp.FSEL.U -> Mux(io.pred, a, b),
      ISA.Fp.FABS.U -> absA,
      ISA.Fp.FNEG.U -> Cat(~a(31), a(30, 0)),
      ISA.Fp.FCHK.U -> 0.U
    )
  )

  io.y := base
  io.unsupported := divSqrt || io.op === ISA.Fp.F2F_F16.U || io.op === ISA.Fp.F2F_F32.U ||
    io.op === ISA.Fp.F2F_BF16.U || io.op === ISA.Fp.F2I64.U || io.op === ISA.Fp.I2F64.U ||
    io.op === ISA.Fp.FADD_F16.U || io.op === ISA.Fp.FMUL_F16.U ||
    io.op === ISA.Fp.FLO.U
}
