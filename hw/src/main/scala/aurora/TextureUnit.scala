package aurora

import chisel3._
import chisel3.util._

/** Exact F32 -> Q16.16 conversion for the texture sampler.
  *
  * The normative fixed-point contract (G6.6b) only needs two views of the
  * coordinate:
  *
  *   - clamp: `floor(clamp01(x) * 65536)`, range 0..65536 (17 bits, because
  *     1.0 is representable as 0x10000);
  *   - repeat: the fractional part as `floor(x * 65536) mod 65536`.
  *
  * For negative repeat coordinates the modulo of the floored value is the
  * fractional part (e.g. -0.25 -> 0xc000 = 0.75), exactly like the reference
  * `x - floor(x)`.  NaN maps to 0; infinities saturate (clamp) or have a zero
  * fraction (repeat).  No F32 arithmetic is used in the datapath.
  */
object FloatToQ16 {
  private def isNaN(bits: UInt): Bool =
    bits(30, 23) === 255.U && bits(22, 0) =/= 0.U
  private def isInf(bits: UInt): Bool =
    bits(30, 23) === 255.U && bits(22, 0) === 0.U

  /** floor(clamp01(bits) * 65536) as an unsigned 17-bit value. */
  def clamped(bits: UInt): UInt = {
    val sign = bits(31)
    val one = "h3f800000".U(32.W)
    val nan = isNaN(bits)
    val inf = isInf(bits)
    val aboveOne = bits > one
    val x = Mux(nan || sign, 0.U(32.W),
      Mux(inf || aboveOne, one, bits))

    val exp = x(30, 23)
    val frac = x(22, 0)
    // Subnormals have no implicit leading one; their scale is -133 rather
    // than the normal -134 (value * 65536 = frac * 2^-133).
    val mant = Mux(exp === 0.U, frac, Cat(1.U(1.W), frac))
    val shift = Mux(exp === 0.U, -133.S(9.W), exp.zext - 134.S)
    val right = shift < 0.S
    val shRaw = Mux(right, 0.S - shift, shift).asUInt
    val sh = Mux(shRaw > 63.U, 63.U, shRaw)
    val mantW = mant.pad(80)
    val rightVal = mantW >> sh
    // A clamped non-negative value never left-shifts (exp <= 127 -> shift<=-7).
    val mag = Mux(right, rightVal, mantW << sh)
    mag(16, 0)
  }

  /** round-to-nearest clamp01(bits) * 65536 as an unsigned 17-bit value
    * (used by high-bit YCbCr implicit coordinates). */
  def clampedRounded(bits: UInt): UInt = {
    val sign = bits(31)
    val one = "h3f800000".U(32.W)
    val nan = isNaN(bits)
    val inf = isInf(bits)
    val aboveOne = bits > one
    val x = Mux(nan || sign, 0.U(32.W),
      Mux(inf || aboveOne, one, bits))
    val exp = x(30, 23)
    val frac = x(22, 0)
    val mant = Mux(exp === 0.U, frac, Cat(1.U(1.W), frac))
    val shift = Mux(exp === 0.U, -133.S(9.W), exp.zext - 134.S)
    val right = shift < 0.S
    val shRaw = Mux(right, 0.S - shift, shift).asUInt
    val sh = Mux(shRaw > 63.U, 63.U, shRaw)
    val mantW = mant.pad(80)
    val half = Mux(sh > 0.U, 1.U(80.W) << (sh - 1.U), 0.U(80.W))
    val rightVal = (mantW + half) >> sh
    val mag = Mux(right, rightVal, mantW << sh)
    mag(16, 0)
  }

  /** floor(x * 65536) mod 65536, i.e. the fractional part in Q16.16. */
  def fractional(bits: UInt): UInt = {
    val sign = bits(31)
    val exp = bits(30, 23)
    val frac = bits(22, 0)
    val nan = isNaN(bits)
    val inf = isInf(bits)
    val mant = Mux(exp === 0.U, frac, Cat(1.U(1.W), frac))
    val shift = Mux(exp === 0.U, -133.S(9.W), exp.zext - 134.S)
    val right = shift < 0.S
    val shRaw = Mux(right, 0.S - shift, shift).asUInt
    val sh = Mux(shRaw > 63.U, 63.U, shRaw)
    val mantW = mant.pad(80)
    val posInt = Mux(right, mantW >> sh, mantW << sh)
    val one = (1.U(80.W) << sh)
    val roundAdd = one - 1.U
    val negMag = Mux(right, (mantW + roundAdd) >> sh, mantW << sh)
    val low16 = Mux(sign, (0.U(80.W) - negMag)(15, 0), posInt(15, 0))
    Mux(nan, 0.U, Mux(inf, 0.U, low16))
  }

  /** Parity (0 even, 1 odd) of `floor(x)` for the MIRRORED_REPEAT address
    * mode.  Only the integer part's least-significant bit is needed: for
    * normal values the bit at weight 2^0 of the significand is selected; for
    * magnitudes below one `floor` is 0 (positive) or -1 (negative, handled by
    * the caller); for magnitudes of at least 2^24 every representable value is
    * an even integer, so the bit is 0 (the dynamic shift wraps and yields 0).
    */
  private def intParity(bits: UInt): UInt = {
    val exp = bits(30, 23)
    val frac = bits(22, 0)
    val mant = Mux(exp === 0.U, frac, Cat(1.U(1.W), frac))
    val sh = exp.pad(32) - 127.U(32.W)  // wraps huge for exp < 127
    val idx = 23.U(32.W) - sh
    val bit = (mant.pad(64) >> idx)(0)
    Mux(exp === 0.U, 0.U, bit)
  }

  /** MIRRORED_REPEAT coordinate as Q16.16 in 0..65536 (17 bits).
    *
    * `mirror(x) = frac(x)` when `floor(x)` is even, `1 - frac(x)` when odd.
    * The parity is taken from the F32 bits, never from floating-point
    * arithmetic, so the RTL and emulator agree exactly.  Exactly integral
    * odd coordinates map to 1.0 (0x10000), which the tap index clamp handles
    * like the edge of a REPEAT period.  NaN/infinity map to 0.
    */
  def mirrored(bits: UInt): UInt = {
    val sign = bits(31)
    val frac = fractional(bits)
    val hasFrac = frac =/= 0.U
    val truncParity = intParity(bits)
    val parity = Mux(sign,
      truncParity ^ Mux(hasFrac, 1.U(1.W), 0.U(1.W)), truncParity)
    val fp = frac.pad(17)
    val m = Mux(parity === 1.U, 65536.U(17.W) - fp, fp)
    Mux(isNaN(bits) || isInf(bits), 0.U(17.W), m)
  }

  def apply(bits: UInt, repeat: Bool): UInt =
    Mux(repeat, fractional(bits), clamped(bits))

  /** G6.6f: `floor(min(|x|, 64) * 65536)` for a texture-coordinate
    * derivative.  NaN maps to 0 and infinities saturate at 64.0 (0x400000),
    * which bounds the later derivative * dimension product to 2^34.  The
    * conversion uses the same integer mantissa/shift contract as `clamped`,
    * so the RTL, the emulator and the host backend agree exactly.
    */
  def magnitude(bits: UInt): UInt = {
    val nan = isNaN(bits)
    val inf = isInf(bits)
    val maxMag = "h400000".U(32.W)  // 64.0 in Q16.16
    val exp = bits(30, 23)
    val frac = bits(22, 0)
    val mant = Mux(exp === 0.U, frac, Cat(1.U(1.W), frac))
    val shift = Mux(exp === 0.U, -133.S(9.W), exp.zext - 134.S)
    val right = shift < 0.S
    val shRaw = Mux(right, 0.S - shift, shift).asUInt
    val sh = Mux(shRaw > 63.U, 63.U, shRaw)
    val mantW = mant.pad(80)
    val mag = Mux(right, mantW >> sh, mantW << sh)
    val clamped = Mux(mag > maxMag.pad(80), maxMag, mag(31, 0))
    Mux(nan, 0.U(32.W), Mux(inf, maxMag, clamped))
  }

  /** floor(clamp(x, 0, 32) * 65536) for the explicit LOD operand.
    *
    * 32 is the largest base level a 4096-wide image can have; the value is
    * clamped again to `mipCount-1` after the Q4.4 descriptor bias is added.
    * NaN/negative/infinite LOD values normalize to 0 (matching the shared
    * RefBackend/emulator TXL contract); finite values above 32 saturate.
    * Same integer shift/round-free contract as `clamped`, so the emulator
    * and RTL agree.
    */
  def lod(bits: UInt): UInt = {
    val sign = bits(31)
    val nonFinite = bits(30, 23) === 255.U
    val maxBits = "h42000000".U(32.W)  // 32.0f
    val x = Mux(nonFinite || sign, 0.U(32.W),
      Mux(bits >= maxBits, maxBits, bits))
    val exp = x(30, 23)
    val frac = x(22, 0)
    val mant = Mux(exp === 0.U, frac, Cat(1.U(1.W), frac))
    val shift = Mux(exp === 0.U, -133.S(9.W), exp.zext - 134.S)
    val right = shift < 0.S
    val shRaw = Mux(right, 0.S - shift, shift).asUInt
    val sh = Mux(shRaw > 63.U, 63.U, shRaw)
    val mantW = mant.pad(80)
    val mag = Mux(right, mantW >> sh, mantW << sh)
    mag(31, 0)
  }

  /** Exact floor(x * 65536) for a bounded finite F32 (used by signed shader
    * bias and clamp-to-border Q16 coordinates).  Negative fractions round
    * toward minus infinity, matching std::floor in RefBackend and Python. */
  def signedFloor(bits: UInt): SInt = {
    val sign = bits(31)
    val exp = bits(30, 23)
    val frac = bits(22, 0)
    val mant = Mux(exp === 0.U, frac, Cat(1.U(1.W), frac))
    val shift = Mux(exp === 0.U, -133.S(9.W), exp.zext - 134.S)
    val right = shift < 0.S
    val shRaw = Mux(right, 0.S - shift, shift).asUInt
    val sh = Mux(shRaw > 63.U, 63.U, shRaw)
    val mantW = mant.pad(80)
    val shifted = Mux(right, mantW >> sh, mantW << sh)
    val mask = (1.U(80.W) << sh) - 1.U
    val lost = right && (mantW & mask) =/= 0.U
    val qAbs = shifted(33, 0)
    // Positive floor truncates toward minus infinity (no increment); a
    // negative magnitude gains one when any fractional bit was discarded.
    val mag = qAbs.pad(35) + Mux(sign && lost, 1.U(35.W), 0.U(35.W))
    val magS = mag.asSInt
    val neg = (-magS)(34, 0).asSInt
    Mux(isNaN(bits), 0.S(35.W), Mux(sign, neg, magS))
  }

  /** Dynamic shader LOD bias: floor(clamp(x, -16, 16) * 65536), NaN -> 0.
    * Matches RefBackend shader_bias_q16 and the Python emulator. */
  def biasQ16(bits: UInt): SInt = {
    val nan = isNaN(bits)
    val inf = isInf(bits)
    val maxBits = "h41800000".U(32.W)  // 16.0f
    val absBits = Cat(0.U(1.W), bits(30, 0))
    val magClamped = Mux(inf || absBits >= maxBits, maxBits, absBits)
    val signedBits = Cat(bits(31), magClamped(30, 0))
    val q = signedFloor(Mux(nan, 0.U(32.W), signedBits))
    q(23, 0).asSInt
  }
}

/** Exact F32 -> array-layer index conversion shared with the emulator,
  * RefBackend and TMU testbench:
  *
  *   layer = floor(x + 0.5)
  *
  * NaN/infinities and magnitudes >= 128 are invalid; the caller checks the
  * rounded layer against the descriptor layer count and faults code 3 when it
  * is outside [0, layerCount).  The implementation uses the same integer
  * mantissa/shift contract as FloatToQ16 (no F32 arithmetic).
  */
object FloatToLayer {
  def select(bits: UInt, layerCount: UInt): (Bool, UInt) = {
    val sign = bits(31)
    val exp = bits(30, 23)
    val frac = bits(22, 0)
    val mant = Mux(exp === 0.U, frac, Cat(1.U(1.W), frac))
    val shRaw = Mux(exp === 0.U, 133.U(8.W), 134.U(8.W) - exp)
    val sh = Mux(shRaw > 80.U, 80.U, shRaw)
    val mantW = mant.pad(80)
    val absFloor = mantW >> sh
    val mask = (1.U(80.W) << sh) - 1.U
    val discarded = (mantW & mask) =/= 0.U
    val absW = absFloor.pad(40)
    val inc = Mux(discarded, absW + 1.U, absW)
    val q = Mux(sign, -inc.asSInt, absW.asSInt)
    val rounded = q + 32768.S
    val layerS = rounded >> 16
    val valid = exp < 134.U && layerS >= 0.S &&
      layerS < layerCount.pad(40).asSInt
    (valid, layerS(15, 0))
  }
}

/** Texture-unit request: one warp's TEX/TLD instruction.
  *
  * `u`/`v` carry F32 bits for TEX and signed integer bits for TLD.  The
  * descriptor is a warp-uniform 48-byte record in the constant bank at
  * `constBase + descOff` (see `sw/vulkan/include/aurora/backend.hpp`).
  */
class TexReq(c: AuroraConfig) extends Bundle {
  val tld = Bool()
  /** TXL: explicit LOD is supplied per lane in `lod` (F32 bits). */
  val txl = Bool()
  /** TEX.GRAD: implicit LOD from the four texture-coordinate derivatives
    * (`dxu`, `dxv`, `dyu`, `dyv`, F32 bits).  ra+2..ra+5 carry them in the
    * AISA operand block; a compare descriptor adds the reference at ra+6. */
  val grad = Bool()
  /** TEX.CUBE (opcode 9): cube/cube-array shadow implicit-LOD compare using
    * the TEX.GRAD gradient operand block and the compare reference in rc. */
  val cubeGrad = Bool()
  /** Absolute byte address of the 48-byte descriptor in the constant bank. */
  val descAddr = UInt(c.addrBits.W)
  val laneMask = UInt(c.lanes.W)
  val u = Vec(c.lanes, UInt(32.W))
  val v = Vec(c.lanes, UInt(32.W))
  /** Cube direction Z component (F32 bits), supplied per lane in AISA operand
    * ra+6 for cube descriptors.  Ignored for non-cube descriptors. */
  val z = Vec(c.lanes, UInt(32.W))
  val lod = Vec(c.lanes, UInt(32.W))
  val dxu = Vec(c.lanes, UInt(32.W))
  val dxv = Vec(c.lanes, UInt(32.W))
  val dyu = Vec(c.lanes, UInt(32.W))
  val dyv = Vec(c.lanes, UInt(32.W))
  /** G6.6p volume W derivatives: for a volume TEX.GRAD the instruction's rc
    * field names the first of two F32 registers holding (ddx_w, ddy_w); the
    * TMU scales them by the descriptor depth.  Ignored on non-volume and
    * non-gradient instructions. */
  val dxw = Vec(c.lanes, UInt(32.W))
  val dyw = Vec(c.lanes, UInt(32.W))
  /** Depth-compare reference (F32 bits) for a compare-enabled descriptor:
    * ra+2 for TEX, ra+3 for TXL (the explicit LOD occupies ra+2) and ra+6 for
    * TEX.GRAD (ra+2..ra+5 are the gradients). */
  val dref = Vec(c.lanes, UInt(32.W))
  /** Compare reference for the TEX.CUBE (opcode 9) encoding in rc. */
  val drefRc = Vec(c.lanes, UInt(32.W))
  /** Optional imm18 GPR operand (F32 bits per lane): implicit-LOD shader
    * Bias for TEX/TEX.GRAD, and signed i32 explicit mip Lod for TLD
    * (OpImageFetch Lod).  Carried by imm18 bit5=present, bits4..0=GPR index.
    * Zero when absent (legacy TLD mip-0 behavior / zero bias). */
  val bias = Vec(c.lanes, UInt(32.W))
  /** Array-layer / volume-W coordinate: F32 bits for TEX/TXL/TEX.GRAD or
    * signed i32 for TLD, supplied per lane in AISA operand ra+7 when the
    * descriptor's arrayed or volume flag is set.  For a multisampled 2D
    * descriptor (MIP_COUNT high 16 bits = 4/8) the same slot carries the
    * signed sample index for TLD fetches.  Ignored otherwise. */
  val layer = Vec(c.lanes, UInt(32.W))
  /** S5.3 in-instruction cache-policy sideband (validated by SIMT). */
  val cachePolicy = UInt(3.W)
}

class TexResp(c: AuroraConfig) extends Bundle {
  val laneMask = UInt(c.lanes.W)
  val r = Vec(c.lanes, UInt(32.W))
  val g = Vec(c.lanes, UInt(32.W))
  val b = Vec(c.lanes, UInt(32.W))
  val a = Vec(c.lanes, UInt(32.W))
  val fault = Bool()
  val faultCode = UInt(8.W)
  val faultLane = UInt(6.W)
}

class TexCacheReq(c: AuroraConfig) extends Bundle {
  val addr = UInt(c.addrBits.W)
  val cachePolicy = UInt(3.W)
}

class TexCacheResp(c: AuroraConfig) extends Bundle {
  val line = UInt(c.dataBits.W)
}

/** Host control/evidence for the opt-in G6.6q.4b texture-address MMU path. */
class TexMmuStats extends Bundle {
  val requests = UInt(32.W)
  val mapped = UInt(32.W)
  val tlbHits = UInt(32.W)
  val walks = UInt(32.W)
  val faults = UInt(32.W)
  val rejects = UInt(32.W)
  val flushes = UInt(32.W)
  val lastFaultValid = Bool()
  val lastFaultCode = UInt(8.W)
  /** 0 = translation fault, 1 = descriptor/format rejection. */
  val lastFaultKind = UInt(2.W)
  val lastFaultAddr = UInt(64.W)
  val lastFaultAsid = UInt(MMU.ASID_BITS.W)
  val lastFaultVmid = UInt(8.W)
  val lastFaultLane = UInt(6.W)
}

class TexMmuCtl extends Bundle {
  val enable = Bool()
  val faultClear = Bool()
}

class TexCacheStats extends Bundle {
  val reqs = UInt(32.W)
  val hits = UInt(32.W)
  val misses = UInt(32.W)
  val merges = UInt(32.W)
  val mshrFull = UInt(32.W)
  val fills = UInt(32.W)
  val evictions = UInt(32.W)
  val memReqs = UInt(32.W)
  val memBytes = UInt(32.W)
  val invalidations = UInt(32.W)
}

class TexStats extends Bundle {
  val insts = UInt(32.W)
  val tlds = UInt(32.W)
  val txl = UInt(32.W)
  val texels = UInt(32.W)
  val bilinear = UInt(32.W)
  /** Lanes whose two-mip pass ran (trilinear). */
  val trilinear = UInt(32.W)
  val faults = UInt(32.W)
  val busyCycles = UInt(32.W)
  val cache = new TexCacheStats
}

/** Read-only per-CU texture cache: 4 KiB, 64 B lines, 2-way, 32 sets,
  * 2 MSHRs.  The cache hands a whole 64-byte line to the sampler; the only
  * request it emits to the next level is one line read.  A missing request
  * merges into an MSHR entry for the same line; when both entries are busy a
  * further miss stalls (`req.ready` low) and is counted, never dropped.
  */
class TextureCache(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new TexCacheReq(c)))
    val resp = Decoupled(new TexCacheResp(c))
    val mem = new AuroraMemPort(c)
    val invalidate = Input(Bool())
    val perfClear = Input(Bool())
    /** Combinational hit bypass for the sampler's tap loop: a hit is returned
      * on `hitLine` and is *not* pushed into the response queue. */
    val hitBypass = Input(Bool())
    val hitValid = Output(Bool())
    val hitLine = Output(UInt(c.dataBits.W))
    val stats = Output(new TexCacheStats)
  })

  val sets = 32
  val ways = 2
  val lines = sets * ways
  val lineBytes = 64
  val words = lineBytes / 4
  val idxBits = 5
  val offBits = 6
  val tagBits = c.addrBits - offBits - idxBits
  val mshrN = 2

  val data = Reg(Vec(lines, Vec(words, UInt(32.W))))
  val tags = Reg(Vec(lines, UInt(tagBits.W)))
  val vbits = RegInit(VecInit(Seq.fill(lines)("b0000".U(4.W))))
  // One LRU bit per set: 0 selects way 0 for eviction, 1 selects way 1.
  val lru = RegInit(VecInit(Seq.fill(sets)(0.U(1.W))))

  val mshrValid = RegInit(VecInit(Seq.fill(mshrN)(false.B)))
  val mshrAddr = Reg(Vec(mshrN, UInt(c.addrBits.W)))
  val mshrPend = RegInit(VecInit(Seq.fill(mshrN)(0.U(3.W))))
  val mshrIssued = RegInit(VecInit(Seq.fill(mshrN)(false.B)))
  val mshrPolicy = RegInit(VecInit(Seq.fill(mshrN)(0.U(3.W))))
  val memOutstanding = RegInit(false.B)
  val outIdx = RegInit(0.U(1.W))

  // Response queue: the cache may produce a hit response and a fill response
  // independently, so a small FIFO keeps every accepted lookup accounted for.
  val respQ = Reg(Vec(8, UInt(c.dataBits.W)))
  val respHead = RegInit(0.U(3.W))
  val respTail = RegInit(0.U(3.W))
  val respCount = RegInit(0.U(4.W))
  val fillValid = RegInit(false.B)
  val fillData = Reg(UInt(c.dataBits.W))
  val fillCount = RegInit(0.U(3.W))

  val reqLine = Cat(io.req.bits.addr(c.addrBits - 1, offBits), 0.U(offBits.W))
  val reqSet = io.req.bits.addr(offBits + idxBits - 1, offBits)
  val reqTag = io.req.bits.addr(c.addrBits - 1, offBits + idxBits)
  val w0 = (reqSet * 2.U)(5, 0)
  val w1 = w0 + 1.U
  val hit0 = vbits(w0) === "b1111".U && tags(w0) === reqTag
  val hit1 = vbits(w1) === "b1111".U && tags(w1) === reqTag
  val hit = hit0 || hit1
  val hitData = Mux(hit0, data(w0).asUInt, data(w1).asUInt)
  io.hitValid := io.req.valid && io.req.ready && hit
  io.hitLine := hitData

  val merge0 = mshrValid(0) && mshrAddr(0) === reqLine
  val merge1 = mshrValid(1) && mshrAddr(1) === reqLine
  val merge = merge0 || merge1
  val mergeIdx = Mux(merge0, 0.U, 1.U)
  val free0 = !mshrValid(0)
  val free = free0 || !mshrValid(1)
  val freeIdx = Mux(free0, 0.U, 1.U)

  val qSpace = respCount < 8.U
  val canAccept = qSpace && (hit || merge || free)
  io.req.ready := canAccept

  val hitFire = io.req.fire && hit
  val missNew = io.req.fire && !hit && !merge
  val missMerge = io.req.fire && !hit && merge

  val pushHit = hitFire && !io.hitBypass
  val pushFill = fillValid && fillCount =/= 0.U && qSpace
  val pushData = Mux(pushHit, hitData, fillData)
  val doPush = pushHit || pushFill
  when(doPush) {
    respQ(respTail) := pushData
    respTail := respTail + 1.U
  }
  when(pushFill) { fillCount := fillCount - 1.U }
  when(pushFill && fillCount === 1.U) { fillValid := false.B }

  io.resp.valid := respCount =/= 0.U
  io.resp.bits.line := respQ(respHead)
  when(io.resp.fire) {
    respHead := respHead + 1.U
    respCount := respCount - 1.U
  }
  when(doPush) { respCount := respCount + 1.U }
  // A simultaneous push/pop leaves the count unchanged.
  when(doPush && io.resp.fire) { respCount := respCount }

  when(io.req.fire) {
    when(hit) {
      when(hit0) { lru(reqSet) := 1.U }.otherwise { lru(reqSet) := 0.U }
    }.elsewhen(merge) {
      mshrPend(mergeIdx) := mshrPend(mergeIdx) + 1.U
    }.otherwise {
      mshrValid(freeIdx) := true.B
      mshrAddr(freeIdx) := reqLine
      mshrPend(freeIdx) := 1.U
      mshrIssued(freeIdx) := false.B
      mshrPolicy(freeIdx) := io.req.bits.cachePolicy
      // Allocate on the LRU way; a pre-existing valid line is an eviction.
      val allocWay = Mux(vbits(w0) =/= "b1111".U, 0.U,
        Mux(vbits(w1) =/= "b1111".U, 1.U, lru(reqSet)))
      when(allocWay === 0.U) { lru(reqSet) := 1.U }.otherwise { lru(reqSet) := 0.U }
    }
  }

  // Single-outstanding line fill.  Allocation stores the line and moves the
  // pending count into the fill buffer; the buffer drains one response/cycle.
  val issueCand = VecInit((0 until mshrN).map(i =>
    mshrValid(i) && !mshrIssued(i))).asUInt
  val issueValid = issueCand.orR
  val issueIdx = PriorityEncoder(issueCand)
  io.mem.req.valid := issueValid && !memOutstanding && !fillValid
  io.mem.req.bits.write := false.B
  io.mem.req.bits.addr := Cat(Mux(issueValid, mshrAddr(issueIdx), 0.U(c.addrBits.W))(c.addrBits - 1, offBits),
    0.U(offBits.W))
  io.mem.req.bits.data := 0.U
  io.mem.req.bits.strb := 0.U
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.req.bits.sectorMask := MemSector.full(c)
  io.mem.req.bits.cachePolicy :=
    Mux(issueValid, mshrPolicy(issueIdx), 0.U)
  io.mem.resp.ready := memOutstanding
  when(io.mem.req.fire) {
    memOutstanding := true.B
    outIdx := issueIdx
    mshrIssued(issueIdx) := true.B
  }
  when(memOutstanding && io.mem.resp.valid) {
    memOutstanding := false.B
    when(mshrValid(outIdx)) {
      val set = mshrAddr(outIdx)(offBits + idxBits - 1, offBits)
      val tag = mshrAddr(outIdx)(c.addrBits - 1, offBits + idxBits)
      // Recompute the allocation way at fill time from the current LRU state.
      val l0 = vbits((set * 2.U)(5, 0)) =/= "b1111".U
      val allocWay = Mux(l0, 0.U, Mux(vbits((set * 2.U + 1.U)(5, 0)) =/= "b1111".U,
        1.U, lru(set)))
      val widx = (set * 2.U + allocWay)(5, 0)
      val fillWords = VecInit(Seq.tabulate(words)(i =>
        io.mem.resp.bits.data(32 * i + 31, 32 * i)))
      data(widx) := fillWords
      tags(widx) := tag
      vbits(widx) := "b1111".U
      when(vbits(widx) === "b1111".U) { /* eviction counted below */ }
      when(allocWay === 0.U) { lru(set) := 1.U }.otherwise { lru(set) := 0.U }
      fillValid := true.B
      fillData := io.mem.resp.bits.data
      fillCount := mshrPend(outIdx)
      mshrValid(outIdx) := false.B
      mshrIssued(outIdx) := false.B
      mshrPend(outIdx) := 0.U
    }
  }

  // Perf counters -----------------------------------------------------------
  val stReqs = RegInit(0.U(32.W))
  val stHits = RegInit(0.U(32.W))
  val stMisses = RegInit(0.U(32.W))
  val stMerges = RegInit(0.U(32.W))
  val stFull = RegInit(0.U(32.W))
  val stFills = RegInit(0.U(32.W))
  val stEvict = RegInit(0.U(32.W))
  val stMemReqs = RegInit(0.U(32.W))
  val stMemBytes = RegInit(0.U(32.W))
  val stInv = RegInit(0.U(32.W))
  val stalled = io.req.valid && !io.req.ready && !hit && !merge

  when(io.perfClear) {
    stReqs := 0.U; stHits := 0.U; stMisses := 0.U; stMerges := 0.U
    stFull := 0.U; stFills := 0.U; stEvict := 0.U; stMemReqs := 0.U
    stMemBytes := 0.U; stInv := 0.U
  }.otherwise {
    when(io.req.fire) {
      stReqs := stReqs + 1.U
      when(hit) { stHits := stHits + 1.U }
      when(missMerge) { stMerges := stMerges + 1.U }
      when(missNew) { stMisses := stMisses + 1.U }
    }
    when(stalled) { stFull := stFull + 1.U }
    when(io.mem.req.fire) {
      stMemReqs := stMemReqs + 1.U
      stMemBytes := stMemBytes + lineBytes.U
    }
    when(memOutstanding && io.mem.resp.valid) {
      when(mshrValid(outIdx)) {
        stFills := stFills + 1.U
      }
    }
    when(io.invalidate) { stInv := stInv + 1.U }
  }
  // Eviction count: an allocation to a currently valid line.  Kept as a
  // separate combinational observation at allocation time.
  val evictNow = WireDefault(false.B)
  when(io.mem.req.fire) {}
  when(memOutstanding && io.mem.resp.valid && mshrValid(outIdx)) {
    val set = mshrAddr(outIdx)(offBits + idxBits - 1, offBits)
    val l0 = vbits((set * 2.U)(5, 0)) =/= "b1111".U
    val allocWay = Mux(l0, 0.U, Mux(vbits((set * 2.U + 1.U)(5, 0)) =/= "b1111".U,
      1.U, lru(set)))
    when(vbits((set * 2.U + allocWay)(5, 0)) === "b1111".U) {
      stEvict := stEvict + 1.U
    }
  }

  when(io.invalidate) {
    for (i <- 0 until lines) { vbits(i) := 0.U }
    for (i <- 0 until mshrN) {
      mshrValid(i) := false.B
      mshrIssued(i) := false.B
      mshrPend(i) := 0.U
    }
    fillValid := false.B
    fillCount := 0.U
    respCount := 0.U
    respHead := 0.U
    respTail := 0.U
  }

  io.stats.reqs := stReqs
  io.stats.hits := stHits
  io.stats.misses := stMisses
  io.stats.merges := stMerges
  io.stats.mshrFull := stFull
  io.stats.fills := stFills
  io.stats.evictions := stEvict
  io.stats.memReqs := stMemReqs
  io.stats.memBytes := stMemBytes
  io.stats.invalidations := stInv
  // Keep the unused local from confusing lint; it is a no-op.
  evictNow := false.B
}

/** One texture unit: descriptor read, fixed-point address generation,
  * bilinear/nearest filtering, and exact RGBA8 -> F32 conversion.
  *
  * Requests are processed one lane at a time through the cache.  That is slow
  * but deterministic and keeps the RTL state machine small; the point of
  * increment 1 is bit-exact sampling, not throughput.
  */
class TextureUnit(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new TexReq(c)))
    val resp = Decoupled(new TexResp(c))
    val mem = new AuroraMemPort(c)
    val invalidate = Input(Bool())
    val perfClear = Input(Bool())
    val stats = Output(new TexStats)
    /** G6.6q opt-in shared L1T client port (only present with sharedL1t). */
    val sharedReq =
      if (c.sharedL1t) Some(Decoupled(new SharedTexReq(c))) else None
    val sharedResp =
      if (c.sharedL1t) Some(Flipped(Decoupled(new SharedTexResp(c)))) else None
    val sharedStats =
      if (c.sharedL1t) Some(Input(new SharedTexPortStats)) else None
    /** G6.6q.4b opt-in descriptor-provided texture-address translation. */
    val mmuReq = if (c.textureMmu) Some(Decoupled(new TexMmuReq)) else None
    val mmuResp =
      if (c.textureMmu) Some(Flipped(Decoupled(new MmuResp))) else None
    val mmuCtl = if (c.textureMmu) Some(Input(new TexMmuCtl)) else None
    val mmuFlush = if (c.textureMmu) Some(Input(Bool())) else None
    val mmuStats = if (c.textureMmu) Some(Output(new TexMmuStats)) else None
  })

  val L = c.lanes
  val addrBits = c.addrBits
  val sIdle :: sDesc0 :: sDescW0 :: sDesc1 :: sDescW1 :: sDecode :: sLane :: sTapAddr :: sTapWait :: sBlend :: sResp :: sTapXlateReq :: sTapXlateWait :: sTapCache :: sGenAddr :: sGenWait :: Nil = Enum(16)
  val state = RegInit(sIdle)
  require(!c.textureMmu || (c.useMmu && c.addrBits == MMU.PA_BITS),
    "textureMmu requires useMmu with 40-bit physical addresses")

  /** Additive generic descriptor format metadata (IDs 128..166, see
    * sw/vulkan/include/aurora/tex_formats.hpp): packed
    * {bpp[4:0], layout[3:0], kind[2:0]} where kind is 0 UNORM, 1 UINT,
    * 2 SINT, 3 SFLOAT, 4 SNORM, 5 packed B10G11R11 UFLOAT, 6 packed
    * E5B9G9R9 UFLOAT and layout selects the fixed component-bit table.
    * Unmapped/legacy/reserved IDs return zero. */
  private val genFormatSpecs = Seq(
    (128, 2, 0, 0), (129, 2, 1, 0),
    (130, 1, 2, 1), (131, 1, 2, 2),
    (132, 2, 3, 1), (133, 2, 3, 2),
    (134, 4, 4, 0), (135, 4, 4, 1),
    (136, 2, 5, 1), (137, 2, 5, 2), (138, 2, 5, 3),
    (139, 4, 6, 1), (140, 4, 6, 2), (141, 4, 6, 3),
    (142, 8, 7, 1), (143, 8, 7, 2), (144, 8, 7, 3),
    (145, 4, 8, 1), (146, 4, 8, 2), (147, 4, 8, 3),
    (148, 8, 9, 1), (149, 8, 9, 2), (150, 8, 9, 3),
    (151, 16, 10, 1), (152, 16, 10, 2), (153, 16, 10, 3),
    (154, 1, 2, 4), (155, 2, 3, 0), (156, 2, 3, 4),
    (157, 4, 11, 4), (158, 2, 5, 0), (159, 2, 5, 4),
    (160, 4, 6, 0), (161, 4, 6, 4), (162, 8, 7, 0), (163, 8, 7, 4),
    (164, 4, 12, 5), (165, 4, 13, 6), (166, 8, 14, 0))
  private def genMetaFor(fmt: UInt): UInt =
    MuxLookup(fmt, 0.U(12.W))(genFormatSpecs.map { case (id, bpp, lay, kind) =>
      id.U -> Cat(bpp.U(5.W), lay.U(4.W), kind.U(3.W))
    })

  // Cache plumbing wrapper: default builds instantiate the original per-CU
  // 4 KiB cache; sharedL1t builds forward tagged line lookups to the
  // top-level shared cache instead.
  val cache = if (!c.sharedL1t) Some(Module(new TextureCache(c))) else None
  val cacheReqValid = WireDefault(false.B)
  val cacheReqAddr = WireDefault(0.U(c.addrBits.W))
  val cacheReqPolicy = WireDefault(0.U(3.W))
  val cacheRespReady = WireDefault(false.B)
  val cacheReqReady = Wire(Bool())
  val cacheHitValid = Wire(Bool())
  val cacheHitLine = Wire(UInt(c.dataBits.W))
  val cacheRespValid = Wire(Bool())
  val cacheRespLine = Wire(UInt(c.dataBits.W))
  val cacheStats = Wire(new TexCacheStats)
  cacheStats := 0.U.asTypeOf(new TexCacheStats)
  if (!c.sharedL1t) {
    val cc = cache.get
    cc.io.mem <> io.mem
    cc.io.invalidate := io.invalidate
    cc.io.perfClear := io.perfClear
    cc.io.req.valid := cacheReqValid
    cc.io.req.bits.addr := cacheReqAddr
    cc.io.req.bits.cachePolicy := cacheReqPolicy
    cc.io.resp.ready := cacheRespReady
    cc.io.hitBypass := state === sTapAddr || state === sTapCache ||
      state === sGenAddr
    cacheReqReady := cc.io.req.ready
    cacheHitValid := cc.io.hitValid
    cacheHitLine := cc.io.hitLine
    cacheRespValid := cc.io.resp.valid
    cacheRespLine := cc.io.resp.bits.line
    cacheStats := cc.io.stats
  } else {
    val sreq = io.sharedReq.get
    val sresp = io.sharedResp.get
    val tagSeq = RegInit(0.U(8.W))
    sreq.valid := cacheReqValid
    sreq.bits.addr := cacheReqAddr
    sreq.bits.tag := tagSeq
    when(sreq.fire) { tagSeq := tagSeq + 1.U }
    sresp.ready := cacheRespReady
    cacheReqReady := sreq.ready
    cacheRespValid := sresp.valid
    cacheRespLine := sresp.bits.line
    cacheHitValid := false.B
    cacheHitLine := 0.U
    io.mem.req.valid := false.B
    io.mem.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
    io.mem.resp.ready := false.B
    // The shared service owns hits/misses/merges; expose this port's counts
    // so the per-CU perf window still reports texture-cache activity.
    cacheStats.reqs := io.sharedStats.get.reqs
    cacheStats.hits := io.sharedStats.get.hits
    cacheStats.misses := io.sharedStats.get.misses
    cacheStats.merges := io.sharedStats.get.merges
  }

  val reqReg = Reg(new TexReq(c))
  val descAddr = Reg(UInt(addrBits.W))
  val line0 = Reg(UInt(c.dataBits.W))
  val line1 = Reg(UInt(c.dataBits.W))
  val laneMask = Reg(UInt(L.W))
  val laneCur = RegInit(0.U(6.W))

  // G6.6q.4b opt-in descriptor-provided paging state (none in default build).
  val texMmuMode =
    if (c.textureMmu) Some(RegInit(false.B)) else None
  val texMmuSatp =
    if (c.textureMmu) Some(Reg(UInt(64.W))) else None
  val texMmuVmid =
    if (c.textureMmu) Some(Reg(UInt(8.W))) else None
  val texBase64 =
    if (c.textureMmu) Some(Reg(UInt(64.W))) else None
  val curBase64 =
    if (c.textureMmu) Some(Reg(UInt(64.W))) else None
  val xlatePaddr =
    if (c.textureMmu) Some(Reg(UInt(addrBits.W))) else None
  val texMmuOn = if (c.textureMmu) texMmuMode.get else false.B
  val xlatePaddrNow =
    if (c.textureMmu) xlatePaddr.get else 0.U(addrBits.W)
  val texMmuRequests =
    if (c.textureMmu) Some(RegInit(0.U(32.W))) else None
  val texMmuMapped =
    if (c.textureMmu) Some(RegInit(0.U(32.W))) else None
  val texMmuFaults =
    if (c.textureMmu) Some(RegInit(0.U(32.W))) else None
  val texMmuRejects =
    if (c.textureMmu) Some(RegInit(0.U(32.W))) else None
  val texMmuFlushes =
    if (c.textureMmu) Some(RegInit(0.U(32.W))) else None
  val texMmuLastValid =
    if (c.textureMmu) Some(RegInit(false.B)) else None
  val texMmuLastCode =
    if (c.textureMmu) Some(RegInit(0.U(8.W))) else None
  val texMmuLastKind =
    if (c.textureMmu) Some(RegInit(0.U(2.W))) else None
  val texMmuLastAddr =
    if (c.textureMmu) Some(RegInit(0.U(64.W))) else None
  val texMmuLastAsid =
    if (c.textureMmu) Some(RegInit(0.U(MMU.ASID_BITS.W))) else None
  val texMmuLastVmid =
    if (c.textureMmu) Some(RegInit(0.U(8.W))) else None
  val texMmuLastLane =
    if (c.textureMmu) Some(RegInit(0.U(6.W))) else None
  if (c.textureMmu) {
    val st = io.mmuStats.get
    st.requests := texMmuRequests.get
    st.mapped := texMmuMapped.get
    st.tlbHits := 0.U
    st.walks := 0.U
    st.faults := texMmuFaults.get
    st.rejects := texMmuRejects.get
    st.flushes := texMmuFlushes.get
    st.lastFaultValid := texMmuLastValid.get
    st.lastFaultCode := texMmuLastCode.get
    st.lastFaultKind := texMmuLastKind.get
    st.lastFaultAddr := texMmuLastAddr.get
    st.lastFaultAsid := texMmuLastAsid.get
    st.lastFaultVmid := texMmuLastVmid.get
    st.lastFaultLane := texMmuLastLane.get
  }
  if (c.textureMmu) {
    when(io.mmuCtl.get.faultClear) {
      texMmuLastValid.get := false.B
    }
    when(io.mmuFlush.get) {
      texMmuFlushes.get := texMmuFlushes.get + 1.U
    }
  }

  // Decoded descriptor.
  val texBase = Reg(UInt(addrBits.W))
  val texWidth = Reg(UInt(32.W))
  val texHeight = Reg(UInt(32.W))
  val texRowPitch = Reg(UInt(32.W))
  val texFilter = Reg(Bool())
  /** Independent magnification linear filter (TEXTURE_FILTER bit 1 when
    * split bit 8 is set; legacy word 0/1 copies min into mag). */
  val texFilterMag = Reg(Bool())
  val texWrapU = Reg(UInt(3.W))
  val texWrapV = Reg(UInt(3.W))
  val texFormat = Reg(UInt(8.W))
  // VK_EXT_4444_formats generic magic-format decode selector:
  // 0 none, 1 A4R4G4B4_UNORM_PACK16, 2 A4B4G4R4_UNORM_PACK16.
  val texMagic4444 = RegInit(0.U(2.W))
  val texCompressed = RegInit(false.B)
  val texAstc = RegInit(false.B)
  val texAstcHdr = RegInit(false.B)
  val texAstcF16 = RegInit(false.B)
  val texBlockW = RegInit(4.U(4.W))
  val texBlockH = RegInit(4.U(4.W))
  val texBlockBytes = RegInit(8.U(8.W))
  val texIsInt = RegInit(false.B)
  val texSignedInt = RegInit(false.B)
  val texBorderMode = RegInit(0.U(2.W))
  /** Bytes per texel of the sampled format (1/2/4/8/16 for the supported
    * uncompressed formats, including the bounded depth/stencil input
    * layouts and the additive generic formats 128..166). */
  val texBpp = RegInit(4.U(5.W))
  /** Bounded RTL depth/stencil input-attachment read (additive format IDs
    * 120..127): TLD-only decode of the selected aspect from the linear
    * depth/stencil image layout, matching the RefBackend semantics. */
  val texDepthInput = RegInit(false.B)
  val texInputStencil = RegInit(false.B)
  /** Additive generic-format fetch path (descriptor IDs 128..166): bounded
    * unfiltered single-mip 2D / multisampled TLD decode with 32-bit output
    * words shared with RefBackend/emulator. */
  val texGeneric = RegInit(false.B)
  val texGenLayout = RegInit(0.U(4.W))
  val texGenKind = RegInit(0.U(3.W))
  val texMips = Reg(UInt(4.W))
  val texMipStride = Reg(UInt(32.W))
  val texLayerStrideMode = RegInit(false.B)
  val texSrgb = Reg(Bool())
  val texTrilinear = Reg(Bool())
  val texLodBias = Reg(SInt(8.W))
  /** G6.6f: Vulkan sampler [minLod, maxLod] at 8 fractional bits (integer
    * mip part in FLAGS, fractional part in FILTER bits 16..31).  Values clamp
    * to mipCount-1 during selection; maxLod saturates at 15. */
  val texMinLodQ8 = RegInit(0.U(12.W))
  val texMaxLodQ8 = RegInit(3840.U(12.W))
  /** VkImageView component mapping packed in ADDRESS_U bits 16..27. */
  val texSwzR = RegInit(0.U(3.W))
  val texSwzG = RegInit(0.U(3.W))
  val texSwzB = RegInit(0.U(3.W))
  val texSwzA = RegInit(0.U(3.W))
  /** G6.6e/G6.6o: depth-compare sampling (formats 12..15) and bounded
    * rotated elliptical anisotropy.  `texAniso` is the descriptor maximum
    * (1/2/4/8 taps); TEX.GRAD selects the per-lane tap count and eigenvector
    * from the derivative covariance, while TEX/TXL keep the fixed U axis. */
  val texCompare = RegInit(false.B)
  val texCmpOp = RegInit(0.U(3.W))
  /** Sampler reduction mode when compare is disabled: 0 weighted average,
    * 1 component-wise MIN, 2 component-wise MAX (bits 16..17 of FLAGS). */
  val texReduction = RegInit(0.U(2.W))
  val texAniso = RegInit(1.U(4.W))
  /** G6.6j: bounded 2D array descriptors (flag bit 7) carry their layer
    * count in the high 16 bits of MIP_COUNT. */
  val texArrayed = RegInit(false.B)
  val texLayerCount = RegInit(1.U(16.W))
  /** G6.6k: cube descriptor (flags bit 27) with face-local exact mapping. */
  val texCube = RegInit(false.B)
  /** VK_EXT_non_seamless_cube_map: cube descriptor flag bit 29 disables
    * seamless cross-face edge handling; sampler U/V address modes apply
    * within the selected face. */
  val texNonSeamlessCube = RegInit(false.B)
  /** G6.6l: volume/3D descriptor (flag bit 28): z-slices per mip, W address
    * mode in flags bits 29..30, base depth in MIP_COUNT high 16 bits. */
  val texVolume = RegInit(false.B)
  val texDepth = RegInit(1.U(16.W))
  val texWrapW = RegInit(0.U(3.W))
  /** Multisampled 2D descriptor (sampler2DMS): sample count 4/8 from the
    * MIP_COUNT high 16 bits and rowPitch == width * bpp * samples.  Only
    * TLD fetches are legal; the signed per-lane sample index is carried in
    * the ra+7 operand slot (role of `layer` for non-arrayed descriptors). */
  val texMs = RegInit(false.B)
  val texSamples = RegInit(1.U(16.W))
  val laneMsSample = RegInit(0.U(4.W))
  val descBad = RegInit(false.B)

  // YCbCr multi-planar descriptor state (format IDs 96..119; conversion
  // config in MIP_STRIDE, plane 1/2 bases derived from rowPitch*height and
  // chroma plane bytes aligned to 64).
  val texYcbcr = RegInit(false.B)
  val texYcbcrXSub = RegInit(false.B)
  val texYcbcrYSub = RegInit(false.B)
  val texYcbcr3Plane = RegInit(false.B)
  val texYcbcrPacked = RegInit(false.B)
  val texYcbcrPackedB = RegInit(false.B)
  val texYcbcrModel = RegInit(0.U(3.W))
  val texYcbcrNarrow = RegInit(false.B)
  val texYcbcrXMid = RegInit(false.B)
  val texYcbcrYMid = RegInit(false.B)
  val texYcbcrChromaLinear = RegInit(false.B)
  val texYcbcrAlphaZero = RegInit(false.B)
  val texYcbcrSwzR = RegInit(0.U(3.W))
  val texYcbcrSwzG = RegInit(0.U(3.W))
  val texYcbcrSwzB = RegInit(0.U(3.W))
  val texYcbcrSwzA = RegInit(0.U(3.W))
  // Arrayed YCbCr layers use the same 64-byte aligned layer stride as the
  // ICD image layout; plane 1/2 offsets are relative to the selected layer.
  val texYcbcrLayerBytes = RegInit(0.U(64.W))
  val texYcbcrPlane1Off = RegInit(0.U(64.W))
  val texYcbcrPlane2Off = RegInit(0.U(64.W))
  // High-bit multi-planar descriptor metadata (8/10/12/16-bit samples).
  val texYcbcrBps = RegInit(1.U(2.W))
  val texYcbcrBits = RegInit(8.U(5.W))
  val texYcbcrMask = RegInit(255.U(16.W))

  // Current mip level geometry (set per pass).
  val curBase = Reg(UInt(addrBits.W))
  val curW = Reg(UInt(32.W))
  val curH = Reg(UInt(32.W))
  val curPitch = Reg(UInt(32.W))
  val curSlice = RegInit(0.U(64.W))
  val passIdx = RegInit(0.U(1.W))
  val mipLo = RegInit(0.U(4.W))
  val mipHi = RegInit(0.U(4.W))
  val mipFrac = RegInit(0.U(16.W))

  // Current lane's sampling coordinates.  The bounded anisotropy budget is
  // 8 sub-samples x 4 bilinear fetches = 32 raw taps.
  val tapCount = RegInit(1.U(6.W))
  val tapIdx = RegInit(0.U(5.W))
  /** Per-lane anisotropy selection for the active lane: effective tap count
    * (1/2/4/8), rotated-ellipse flag and Q16.16 major eigenvector (cos,sin). */
  val laneTaps = RegInit(1.U(4.W))
  /** G6.6p per-lane volume split: UV ellipse taps and W taps (their product is
    * laneTaps, at most 8 and capped by the linear/nearest raw-tap budget). */
  val laneUVTaps = RegInit(1.U(4.W))
  val laneWTaps = RegInit(1.U(4.W))
  val laneEllipse = RegInit(false.B)
  val laneCos = RegInit(0.S(18.W))
  val laneSin = RegInit(0.S(18.W))
  val laneLayer = RegInit(0.U(16.W))
  /** G6.6n: cube face/cube-base of the lane's selected face layer.  Every
    * seamless tap stays on laneCubeBase + mappedFace (same cube array layer). */
  val laneCubeFace = RegInit(0.U(3.W))
  val laneCubeBase = RegInit(0.U(16.W))
  /** Bounded cube/cube-array integer texel fetch (TLD selector 4): the lane's
    * ra+6 operand is a flattened face/layer index and seamless face mapping
    * must not run. */
  val laneCubeTexel = RegInit(false.B)
  /** Active mip level of the current pass (for per-face tap base selection). */
  val curLevel = RegInit(0.U(4.W))
  /** Derived per-lane face-local Q16.16 S/T coordinates (0..65536). */
  val laneQu = RegInit(0.U(20.W))
  val laneQv = RegInit(0.U(20.W))
  /** Volume W coordinate Q16.16 and tap slice indices/weight. */
  val laneQw = RegInit(0.U(20.W))
  val tapTw = RegInit(VecInit(Seq.fill(8)(0.U(16.W))))
  val tapX = Reg(Vec(32, UInt(32.W)))
  val tapY = Reg(Vec(32, UInt(32.W)))
  val tapZ = RegInit(VecInit(Seq.fill(32)(0.U(32.W))))
  /** True when this raw tap's index lies outside the image on a border
    * address mode axis (uses the border colour instead of the fetched texel). */
  val tapBorder = RegInit(VecInit(Seq.fill(32)(false.B)))
  /** Per-sub-sample fractional U/V weights for the anisotropic taps. */
  val tapTx = Reg(Vec(8, UInt(16.W)))
  val tapTy = Reg(Vec(8, UInt(16.W)))
  val tx = Reg(UInt(16.W))
  val ty = Reg(UInt(16.W))
  val curX = Reg(UInt(32.W))
  val curY = Reg(UInt(32.W))
  val tapAddrReg = Reg(UInt(64.W))
  /** Raw D32 depth word captured by the bounded B1 compare+TLD path. */
  val tldRawDepth = RegInit(0.U(32.W))
  /** Decoded RGBA words for a bounded depth/stencil input-attachment TLD. */
  val tldInputR = RegInit(0.U(32.W))
  val tldInputG = RegInit(0.U(32.W))
  val tldInputB = RegInit(0.U(32.W))
  val tldInputA = RegInit(0.U(32.W))

  // Fetched texel colours (8-bit) for the current lane.
  val cR = Reg(Vec(32, UInt(8.W)))
  val cG = Reg(Vec(32, UInt(8.W)))
  val cB = Reg(Vec(32, UInt(8.W)))
  val cA = Reg(Vec(32, UInt(8.W)))
  // G6.9g ASTC HDR RGBA16F binary16 cache (nearest single-tap paths).
  val cHR = Reg(Vec(32, UInt(16.W)))
  val cHG = Reg(Vec(32, UInt(16.W)))
  val cHB = Reg(Vec(32, UInt(16.W)))
  val cHA = Reg(Vec(32, UInt(16.W)))
  // Wide raw YCbCr taps (10/12/16-bit samples; 8-bit zero-extended), kept
  // separate from the 8-bit generic RGBA tap path.
  val ycY = Reg(Vec(32, UInt(16.W)))
  val ycCb = Reg(Vec(32, UInt(16.W)))
  val ycCr = Reg(Vec(32, UInt(16.W)))

  // First mip's blended colour, held for the trilinear pass.
  val firstR = Reg(UInt(8.W))
  val firstG = Reg(UInt(8.W))
  val firstB = Reg(UInt(8.W))
  val firstA = Reg(UInt(8.W))

  // Results.
  val outR = RegInit(VecInit(Seq.fill(L)(0.U(32.W))))
  val outG = RegInit(VecInit(Seq.fill(L)(0.U(32.W))))
  val outB = RegInit(VecInit(Seq.fill(L)(0.U(32.W))))
  val outA = RegInit(VecInit(Seq.fill(L)(0.U(32.W))))
  val respMask = RegInit(0.U(L.W))
  val respFault = RegInit(false.B)
  val respFaultCode = RegInit(0.U(8.W))
  val respFaultLane = RegInit(0.U(6.W))

  val u8ToF32 = VecInit((0 to 255).map { v =>
    (java.lang.Float.floatToRawIntBits(v.toFloat / 255.0f).toLong & 0xffffffffL)
      .U(32.W)
  })

  /** Exact raw SNORM8 integer (two's complement) -> IEEE-754 binary32 bits,
    * with -128 clamped to -1.0, matching emu.py and RefBackend decode_f32. */
  val snorm8ToF32 = VecInit((0 to 255).map { v =>
    val s = if (v >= 128) v - 256 else v
    val x = math.max(s.toDouble / 127.0, -1.0).toFloat
    (java.lang.Float.floatToRawIntBits(x).toLong & 0xffffffffL).U(32.W)
  })

  /** Exact raw UNORM integer in 0..2^bits-1 -> IEEE-754 binary32 bits
    * (round-to-nearest-even).  Matches C++ static_cast<float>(raw) /
    * static_cast<float>(max) bit-for-bit for 16- and 24-bit depth. */
  def rawUnormToF32(raw: UInt, bits: Int): UInt = {
    val maxVal = ((1 << bits) - 1).U(32.W)
    val rawW = raw.pad(32) & maxVal
    val msb = Wire(UInt(5.W))
    msb := 0.U
    for (i <- 1 until bits) {
      when(rawW(i)) { msb := i.U }
    }
    val sh = (23 + bits).U(6.W) - msb.pad(6)
    val num = rawW.pad(72) << sh
    val den = maxVal.pad(72)
    val q = num / den
    val rem = num % den
    val twice = rem(24, 0) << 1
    val denLow = den(24, 0).pad(26)
    val qR = q(24, 0)
    val roundUp = (twice > denLow) ||
      ((twice === denLow) && qR(0))
    val qAdj = Mux(roundUp, (qR + 1.U)(24, 0), qR)
    val frac = qAdj(22, 0)
    val exp = (127.U(8.W) + msb.pad(8) - bits.U(8.W))(7, 0)
    val normal = Cat(0.U(1.W), exp, frac)
    val zero = rawW === 0.U
    val one = rawW >= maxVal
    Mux(zero, 0.U(32.W), Mux(one, "h3f800000".U(32.W), normal))
  }

  // Canonical sRGB8 -> linear F32 ROM (IEC 61966-2-1).  The literals are
  // shared with sw/aurora_asm/srgb.py and sw/vulkan/src/backend/srgb_lut.h
  // so the emulator, RTL and C++ unit decode identically on every libm.
  val srgbToF32 = VecInit(Seq(
    0x00000000L, 0x399f22b4L, 0x3a1f22b4L, 0x3a6eb40eL,
    0x3a9f22b4L, 0x3ac6eb61L, 0x3aeeb40eL, 0x3b0b3e5dL,
    0x3b1f22b4L, 0x3b33070aL, 0x3b46eb61L, 0x3b5b518eL,
    0x3b70f18fL, 0x3b83e1c6L, 0x3b8fe616L, 0x3b9c87fdL,
    0x3ba9c9b6L, 0x3bb7ad6fL, 0x3bc6354aL, 0x3bd56360L,
    0x3be539c1L, 0x3bf5ba71L, 0x3c0373b6L, 0x3c0c6153L,
    0x3c15a705L, 0x3c1f45beL, 0x3c293e6bL, 0x3c3391f7L,
    0x3c3e4149L, 0x3c494d44L, 0x3c54b6c9L, 0x3c607eb4L,
    0x3c6ca5dfL, 0x3c792d22L, 0x3c830aa9L, 0x3c89af9fL,
    0x3c9085dcL, 0x3c978dc6L, 0x3c9ec7c2L, 0x3ca63433L,
    0x3cadd37dL, 0x3cb5a602L, 0x3cbdac21L, 0x3cc5e63aL,
    0x3cce54acL, 0x3cd6f7d5L, 0x3cdfd010L, 0x3ce8ddbaL,
    0x3cf2212dL, 0x3cfb9ac3L, 0x3d02a56aL, 0x3d0798ddL,
    0x3d0ca7e6L, 0x3d11d2afL, 0x3d171964L, 0x3d1c7c30L,
    0x3d21fb3cL, 0x3d2796b2L, 0x3d2d4ebbL, 0x3d332381L,
    0x3d39152bL, 0x3d3f23e4L, 0x3d454fd2L, 0x3d4b991dL,
    0x3d51ffecL, 0x3d588468L, 0x3d5f26b6L, 0x3d65e6fdL,
    0x3d6cc563L, 0x3d73c20eL, 0x3d7add24L, 0x3d810b65L,
    0x3d84b793L, 0x3d88732eL, 0x3d8c3e48L, 0x3d9018f4L,
    0x3d940344L, 0x3d97fd49L, 0x3d9c0715L, 0x3da020baL,
    0x3da44a4aL, 0x3da883d6L, 0x3daccd6fL, 0x3db12727L,
    0x3db5910fL, 0x3dba0b38L, 0x3dbe95b3L, 0x3dc33090L,
    0x3dc7dbe0L, 0x3dcc97b4L, 0x3dd1641dL, 0x3dd6412bL,
    0x3ddb2eeeL, 0x3de02d76L, 0x3de53cd4L, 0x3dea5d18L,
    0x3def8e51L, 0x3df4d090L, 0x3dfa23e5L, 0x3dff885eL,
    0x3e027f06L, 0x3e05427fL, 0x3e080ea2L, 0x3e0ae377L,
    0x3e0dc104L, 0x3e10a753L, 0x3e13966aL, 0x3e168e51L,
    0x3e198f0fL, 0x3e1c98acL, 0x3e1fab30L, 0x3e22c6a1L,
    0x3e25eb07L, 0x3e29186aL, 0x3e2c4ed0L, 0x3e2f8e42L,
    0x3e32d6c5L, 0x3e362862L, 0x3e39831fL, 0x3e3ce703L,
    0x3e405417L, 0x3e43ca60L, 0x3e4749e6L, 0x3e4ad2afL,
    0x3e4e64c3L, 0x3e520029L, 0x3e55a4e7L, 0x3e595305L,
    0x3e5d0a89L, 0x3e60cb7aL, 0x3e6495dfL, 0x3e6869beL,
    0x3e6c471fL, 0x3e702e07L, 0x3e741e7eL, 0x3e78188bL,
    0x3e7c1c33L, 0x3e8014bfL, 0x3e822039L, 0x3e84308bL,
    0x3e8645b8L, 0x3e885fc3L, 0x3e8a7eb0L, 0x3e8ca281L,
    0x3e8ecb3bL, 0x3e90f8dfL, 0x3e932b72L, 0x3e9562f6L,
    0x3e979f6fL, 0x3e99e0e0L, 0x3e9c274cL, 0x3e9e72b6L,
    0x3ea0c321L, 0x3ea31890L, 0x3ea57307L, 0x3ea7d288L,
    0x3eaa3716L, 0x3eaca0b6L, 0x3eaf0f68L, 0x3eb18332L,
    0x3eb3fc15L, 0x3eb67a14L, 0x3eb8fd34L, 0x3ebb8576L,
    0x3ebe12deL, 0x3ec0a56eL, 0x3ec33d2aL, 0x3ec5da14L,
    0x3ec87c30L, 0x3ecb2380L, 0x3ecdd008L, 0x3ed081caL,
    0x3ed338c9L, 0x3ed5f508L, 0x3ed8b68aL, 0x3edb7d52L,
    0x3ede4963L, 0x3ee11abfL, 0x3ee3f169L, 0x3ee6cd65L,
    0x3ee9aeb5L, 0x3eec955bL, 0x3eef815cL, 0x3ef272b8L,
    0x3ef56974L, 0x3ef86593L, 0x3efb6716L, 0x3efe6e00L,
    0x3f00bd2bL, 0x3f02460cL, 0x3f03d1a5L, 0x3f055ff7L,
    0x3f06f104L, 0x3f0884cdL, 0x3f0a1b54L, 0x3f0bb499L,
    0x3f0d509fL, 0x3f0eef65L, 0x3f1090efL, 0x3f12353dL,
    0x3f13dc50L, 0x3f15862aL, 0x3f1732ccL, 0x3f18e237L,
    0x3f1a946eL, 0x3f1c4970L, 0x3f1e0140L, 0x3f1fbbdeL,
    0x3f21794dL, 0x3f23398cL, 0x3f24fc9fL, 0x3f26c285L,
    0x3f288b41L, 0x3f2a56d2L, 0x3f2c253cL, 0x3f2df67fL,
    0x3f2fca9cL, 0x3f31a194L, 0x3f337b6aL, 0x3f35581dL,
    0x3f3737b0L, 0x3f391a24L, 0x3f3aff7aL, 0x3f3ce7b2L,
    0x3f3ed2cfL, 0x3f40c0d2L, 0x3f42b1bcL, 0x3f44a58eL,
    0x3f469c49L, 0x3f4895efL, 0x3f4a9280L, 0x3f4c91ffL,
    0x3f4e946cL, 0x3f5099c9L, 0x3f52a216L, 0x3f54ad56L,
    0x3f56bb88L, 0x3f58ccafL, 0x3f5ae0ccL, 0x3f5cf7dfL,
    0x3f5f11eaL, 0x3f612eefL, 0x3f634eeeL, 0x3f6571e9L,
    0x3f6797e0L, 0x3f69c0d5L, 0x3f6beccaL, 0x3f6e1bbfL,
    0x3f704db5L, 0x3f7282aeL, 0x3f74baabL, 0x3f76f5aeL,
    0x3f7933b6L, 0x3f7b74c6L, 0x3f7db8deL, 0x3f800000L,
  ).map(_.U(32.W)))

  // ---------------------------------------------------------------------
  // Block-compressed decode (BC1..BC5, RTL/emulator normative contract).
  //
  // The exact integer contract is shared with sw/aurora_asm/emu.py and
  // sw/vulkan/src/backend/bc_decode.h:
  //   * RGB565 expands by bit replication (5->8, 6->8);
  //   * BC1/BC2/BC3 colour endpoints are interpolated on the expanded 8-bit
  //     values with truncating integer division: c2=(2*c0+c1)/3,
  //     c3=(c0+2*c1)/3; BC2/BC3 always use four colours, BC1 uses three plus
  //     transparent black when color0 <= color1, with c2=(c0+c1)/2;
  //   * BC3/BC4 alpha endpoints use (a0>a1) ? 8-value : 6-value+0/255 mode
  //     with truncating /7 and /5 interpolation;
  //   * BC2 alpha is four nibbles per texel expanded as a*17;
  //   * BC4 is one alpha block (R, A=255); BC5 is two alpha blocks (R,G).
  // The reciprocal multiplies below are exact for the bounded operand range
  // (x < 32768): floor(x/3)=(x*21846)>>16, /5=(x*13108)>>16, /7=(x*9363)>>16.
  // ---------------------------------------------------------------------
  def div3(x: UInt): UInt =
    ((x.pad(32) * 21846.U(32.W)) >> 16)(7, 0)
  def div5(x: UInt): UInt =
    ((x.pad(32) * 13108.U(32.W)) >> 16)(7, 0)
  def div7(x: UInt): UInt =
    ((x.pad(32) * 9363.U(32.W)) >> 16)(7, 0)

  def exp565(v: UInt): (UInt, UInt, UInt) = {
    val r = v(15, 11)
    val g = v(10, 5)
    val b = v(4, 0)
    (Cat(r, r(4, 2)), Cat(g, g(5, 4)), Cat(b, b(4, 2)))
  }

  /** BC1/BC2/BC3 colour block -> RGBA8.  `force4` selects the always-four
    * colour mode used by BC2/BC3 (BC1 compares the two endpoints). */
  def bcColor(block: UInt, texel: UInt,
              force4: Bool): (UInt, UInt, UInt, UInt) = {
    val c0 = block(15, 0)
    val c1 = block(31, 16)
    val (r0, g0, b0) = exp565(c0)
    val (r1, g1, b1) = exp565(c1)
    val four = force4 || c0 > c1
    val r2 = Mux(four, div3(2.U * r0 +& r1), (r0 +& r1) >> 1)
    val g2 = Mux(four, div3(2.U * g0 +& g1), (g0 +& g1) >> 1)
    val b2 = Mux(four, div3(2.U * b0 +& b1), (b0 +& b1) >> 1)
    val r3 = div3(r0 +& 2.U * r1)
    val g3 = div3(g0 +& 2.U * g1)
    val b3 = div3(b0 +& 2.U * b1)
    val idx = (block(63, 32) >> (texel << 1))(1, 0)
    val transparent = idx === 3.U && !four
    val r = Mux(transparent, 0.U, MuxLookup(idx, r0)(Seq(
      1.U -> r1, 2.U -> r2, 3.U -> r3)))
    val g = Mux(transparent, 0.U, MuxLookup(idx, g0)(Seq(
      1.U -> g1, 2.U -> g2, 3.U -> g3)))
    val b = Mux(transparent, 0.U, MuxLookup(idx, b0)(Seq(
      1.U -> b1, 2.U -> b2, 3.U -> b3)))
    val a = Mux(transparent, 0.U, 255.U)
    (r, g, b, a)
  }

  /** BC3/BC4 alpha block -> 8-bit alpha for one texel. */
  def bcAlpha(block: UInt, texel: UInt): UInt = {
    val a0 = block(7, 0)
    val a1 = block(15, 8)
    val eight = a0 > a1
    val t2 = Mux(eight, div7(6.U * a0 +& a1), div5(4.U * a0 +& a1))
    val t3 = Mux(eight, div7(5.U * a0 +& 2.U * a1),
      div5(3.U * a0 +& 2.U * a1))
    val t4 = Mux(eight, div7(4.U * a0 +& 3.U * a1),
      div5(2.U * a0 +& 3.U * a1))
    val t5 = Mux(eight, div7(3.U * a0 +& 4.U * a1), div5(a0 +& 4.U * a1))
    val t6 = Mux(eight, div7(2.U * a0 +& 5.U * a1), 0.U)
    val t7 = Mux(eight, div7(a0 +& 6.U * a1), 255.U)
    val idx = (block(63, 16) >> (texel * 3.U))(2, 0)
    MuxLookup(idx, a0)(Seq(
      1.U -> a1, 2.U -> t2, 3.U -> t3, 4.U -> t4, 5.U -> t5,
      6.U -> t6, 7.U -> t7))
  }

  /** BC2 explicit four-bit alpha block -> 8-bit alpha. */
  def bc2Alpha(block: UInt, texel: UInt): UInt = {
    val nib = (block(63, 0) >> (texel << 2))(3, 0)
    (nib * 17.U)(7, 0)
  }

  /** Extract the 8- or 16-byte compressed block containing `addr` from a cache
    * line.  The descriptors enforce block-size alignment, so a block never
    * straddles the 64-byte line. */
  def block8(line: UInt, addr: UInt): UInt =
    (line >> (addr(5, 3) * 64.U))(63, 0)
  def block16(line: UInt, addr: UInt): UInt =
    (line >> (addr(5, 4) * 128.U))(127, 0)

  /** Decode one texel of a compressed format from the two candidate block
    * extractions.  Format 4/5 BC1, 6/7 BC2, 8/9 BC3, 10 BC4, 11 BC5;
    * formats 16..59 use the bounded ASTC decoder (HDR profile when the
    * descriptor flag bit31 is set).  Returns the block fault flag for
    * unsupported/illegal ASTC blocks. */
  def decodeTap(b16: UInt, b8: UInt, localX: UInt, localY: UInt,
                fmt: UInt, srgb: Bool):
      (UInt, UInt, UInt, UInt, Bool) = {
    val texel = (localY(1, 0) << 2) | localX(1, 0)
    val c1 = bcColor(b8, texel, false.B)
    val c2b = bcColor(b16(127, 64), texel, true.B)
    val c2a = bc2Alpha(b16(63, 0), texel)
    val c3b = bcColor(b16(127, 64), texel, true.B)
    val c3a = bcAlpha(b16(63, 0), texel)
    val c4a = bcAlpha(b8, texel)
    val c5r = bcAlpha(b16(63, 0), texel)
    val c5g = bcAlpha(b16(127, 64), texel)
    val r = MuxLookup(fmt, c1._1)(Seq(
      4.U -> c1._1, 5.U -> c1._1, 6.U -> c2b._1, 7.U -> c2b._1,
      8.U -> c3b._1, 9.U -> c3b._1, 10.U -> c4a, 11.U -> c5r))
    val g = MuxLookup(fmt, c1._2)(Seq(
      4.U -> c1._2, 5.U -> c1._2, 6.U -> c2b._2, 7.U -> c2b._2,
      8.U -> c3b._2, 9.U -> c3b._2, 10.U -> 0.U, 11.U -> c5g))
    val b = MuxLookup(fmt, c1._3)(Seq(
      4.U -> c1._3, 5.U -> c1._3, 6.U -> c2b._3, 7.U -> c2b._3,
      8.U -> c3b._3, 9.U -> c3b._3, 10.U -> 0.U, 11.U -> 0.U))
    val a = MuxLookup(fmt, c1._4)(Seq(
      4.U -> c1._4, 5.U -> c1._4, 6.U -> c2a, 7.U -> c2a,
      8.U -> c3a, 9.U -> c3a, 10.U -> 255.U, 11.U -> 255.U))
    val isAstc = (fmt >= 16.U && fmt <= 59.U) ||
      (fmt >= 64.U && fmt <= 91.U)
    val (ar, ag, ab, aa, abad) = AstcDecode(
      b16, fmt, localX, localY, texAstcHdr || texAstcF16, texVolume,
      texAstcF16)
    val or = Mux(isAstc, ar, r.pad(16))
    val og = Mux(isAstc, ag, g.pad(16))
    val ob = Mux(isAstc, ab, b.pad(16))
    val oa = Mux(isAstc, aa, a.pad(16))
    (or, og, ob, oa, isAstc && abad)
  }

  // ---------------------------------------------------------------------
  // Address-mode helpers.
  // ---------------------------------------------------------------------

  /** True when an F32 coordinate lies strictly outside [0,1] (the
    * CLAMP_TO_BORDER test).  NaN and infinities are outside. */
  def outside01(bits: UInt): Bool = {
    val mag = Cat(0.U(1.W), bits(30, 0))
    val one = "h3f800000".U(32.W)
    val negNonZero = bits(31) === 1.U && mag =/= 0.U
    negNonZero || mag > one
  }

  /** Signed Q16.16 border coordinate (two's-complement 20-bit) matching
    * RefBackend border_q16_bits: NaN -> 0, infinities clamp to -2/+3, finite
    * values clamp to [-2, 3]. */
  def borderQ16Coord(bits: UInt): UInt = {
    val sign = bits(31)
    val nan = bits(30, 23) === 255.U && bits(22, 0) =/= 0.U
    val inf = bits(30, 23) === 255.U && bits(22, 0) === 0.U
    val mag = Cat(0.U(1.W), bits(30, 0))
    val limit = Mux(sign, "h40000000".U(32.W), "h40400000".U(32.W))
    val clamped = Mux(inf || mag > limit, limit, mag)
    val signedBits = Cat(sign, clamped(30, 0))
    val q = FloatToQ16.signedFloor(
      Mux(nan, 0.U(32.W), signedBits))
    q(19, 0).asUInt
  }

  /** Q16 coordinate transform (20-bit two's-complement so CLAMP_TO_BORDER can
    * carry signed coordinates for per-tap border blending):
    * 0 clamp, 1 repeat, 2 mirrored repeat, 3 clamp-to-border, 4
    * mirror-clamp-to-edge (mirror once about zero with |x| then clamp). */
  def coordQ16(bits: UInt, mode: UInt): UInt = {
    val frac = FloatToQ16.fractional(bits).pad(20)
    val absBits = Cat(0.U(1.W), bits(30, 0))
    val absClamped = FloatToQ16.clamped(absBits).pad(20)
    MuxLookup(mode, FloatToQ16.clamped(bits).pad(20))(Seq(
      1.U -> frac,
      2.U -> FloatToQ16.mirrored(bits).pad(20),
      3.U -> borderQ16Coord(bits),
      4.U -> absClamped))
  }

  // ---------------------------------------------------------------------
  // G6.6o: bounded rotated elliptical anisotropy (shared with emu.py /
  // backend.hpp / tmu_tb.cpp).
  //
  // Signed Q16.16 derivative components (cap +/-0x7fffffff) form the 2x2
  // covariance [[xx,xy],[xy,yy]].  The major eigenvector is the filter axis,
  // lambdaMin gives the minor footprint length used for implicit LOD, and the
  // squared eigenvalue ratio selects 1/2/4/8 taps capped by the descriptor
  // maximum.  Ellipse taps are spaced one texel across N texels and rotated;
  // TEX/TXL (no derivatives) keep the fixed U axis with the historical
  // sub-texel offsets extended to 8 taps (odd sixteenths).  See
  // texture_aniso_ellipse() in backend.hpp for the normative integer steps.
  // ---------------------------------------------------------------------
  def fixedAnisoOffset(taps: UInt, s: Int): SInt = {
    val n2 = Seq(-16384, 16384, 0, 0, 0, 0, 0, 0)
    val n4 = Seq(-24576, -8192, 8192, 24576, 0, 0, 0, 0)
    val n8 = Seq(-28672, -20480, -12288, -4096, 4096, 12288, 20480, 28672)
    Mux(taps === 2.U, n2(s).S(22.W),
      Mux(taps === 4.U, n4(s).S(22.W),
        Mux(taps === 8.U, n8(s).S(22.W), 0.S(22.W))))
  }

  def ellipseAnisoOffset(taps: UInt, s: Int): SInt = {
    val n2 = Seq(-32768, 32768, 0, 0, 0, 0, 0, 0)
    val n4 = Seq(-98304, -32768, 32768, 98304, 0, 0, 0, 0)
    val n8 = Seq(-229376, -163840, -98304, -32768, 32768, 98304, 163840,
      229376)
    Mux(taps === 2.U, n2(s).S(22.W),
      Mux(taps === 4.U, n4(s).S(22.W),
        Mux(taps === 8.U, n8(s).S(22.W), 0.S(22.W))))
  }

  /** Dynamic-index version shared by the volume anisotropic tap setup. */
  def ellipseOffsetDyn(taps: UInt, idx: UInt): SInt = {
    def vec(seq: Seq[Int]) = VecInit(seq.map(_.S(24.W)))
    val n1 = vec(Seq(0, 0, 0, 0, 0, 0, 0, 0))
    val n2 = vec(Seq(-32768, 32768, 0, 0, 0, 0, 0, 0))
    val n4 = vec(Seq(-98304, -32768, 32768, 98304, 0, 0, 0, 0))
    val n8 = vec(Seq(-229376, -163840, -98304, -32768, 32768, 98304, 163840,
      229376))
    val i3 = idx(2, 0)
    val a1 = n1(i3); val a2 = n2(i3); val a4 = n4(i3); val a8 = n8(i3)
    Mux(taps === 2.U, a2, Mux(taps === 4.U, a4,
      Mux(taps === 8.U, a8, a1)))
  }

  def fixedOffsetDyn(taps: UInt, idx: UInt): SInt = {
    def vec(seq: Seq[Int]) = VecInit(seq.map(_.S(24.W)))
    val n1 = vec(Seq(0, 0, 0, 0, 0, 0, 0, 0))
    val n2 = vec(Seq(-16384, 16384, 0, 0, 0, 0, 0, 0))
    val n4 = vec(Seq(-24576, -8192, 8192, 24576, 0, 0, 0, 0))
    val n8 = vec(Seq(-28672, -20480, -12288, -4096, 4096, 12288, 20480, 28672))
    val i3 = idx(2, 0)
    val a1 = n1(i3); val a2 = n2(i3); val a4 = n4(i3); val a8 = n8(i3)
    Mux(taps === 2.U, a2, Mux(taps === 4.U, a4,
      Mux(taps === 8.U, a8, a1)))
  }

  /** Average the first `laneTaps` values with round-to-nearest. */
  def anisoAvg(v: Seq[UInt]): UInt = {
    val w = v.map(_.getWidth).max
    val p = (0 until 8).map(i =>
      if (i < v.length) v(i).pad(w + 4) else 0.U((w + 4).W))
    val sum2 = p(0) + p(1) + 1.U
    val sum4 = p(0) + p(1) + p(2) + p(3) + 2.U
    val sum8 = p(0) + p(1) + p(2) + p(3) + p(4) + p(5) + p(6) + p(7) + 4.U
    val res = MuxLookup(laneTaps, p(0))(Seq(
      2.U -> (sum2 >> 1),
      4.U -> (sum4 >> 2),
      8.U -> (sum8 >> 3)))
    res(w - 1, 0)
  }

  // ---------------------------------------------------------------------
  // G6.6e depth compare.
  //
  // UNORM depth (R8/R16/D16) converts the reference to the same integer
  // domain: ref = round(clamp01(ref) * maxv), then compares integers.  D32
  // compares IEEE-754 bit patterns with an ordered comparison (NaN makes
  // LESS/EQUAL/LEQUAL/GREATER/GEQUAL false and NOTEQUAL true).  The reference
  // is the left operand, matching GLSL texture(sampler2DShadow, vec3).
  // ---------------------------------------------------------------------
  private def isNaNBits(x: UInt): Bool =
    x(30, 23) === 255.U && x(22, 0) =/= 0.U

  def cmpInt(op: UInt, a: UInt, b: UInt): Bool = {
    val lt = a < b
    val eq = a === b
    MuxLookup(op, false.B)(Seq(
      1.U -> lt,
      2.U -> eq,
      3.U -> (lt || eq),
      4.U -> (b < a),
      5.U -> (a =/= b),
      6.U -> ((b < a) || eq),
      7.U -> true.B))
  }

  def cmpFloat(op: UInt, a: UInt, b: UInt): Bool = {
    val an = isNaNBits(a)
    val bn = isNaNBits(b)
    val az = a(30, 0) === 0.U
    val bz = b(30, 0) === 0.U
    val eq = (a === b) || (az && bz)
    val lt = Mux(a(31) =/= b(31),
      a(31) && !(az && bz),
      Mux(a(31), a(30, 0) > b(30, 0), a(30, 0) < b(30, 0)))
    val ordered = !an && !bn
    MuxLookup(op, false.B)(Seq(
      1.U -> (ordered && lt),
      2.U -> (ordered && eq),
      3.U -> (ordered && (lt || eq)),
      4.U -> (ordered && !lt && !eq),
      5.U -> (!ordered || !eq),
      6.U -> (ordered && !lt),
      7.U -> true.B))
  }

  /** Quantise an F32 reference into the UNORM integer domain of the format. */
  def refUnorm(bits: UInt, maxv: UInt): UInt = {
    val q = FloatToQ16.clamped(bits).pad(33)
    ((q * maxv.pad(33) + 32768.U) >> 16)(15, 0)
  }

  val cmpMaxV = MuxLookup(texFormat, 65535.U(32.W))(Seq(
    12.U -> 255.U(32.W), 15.U -> 0.U(32.W)))

  /** One compare result as 0 or 255 in the 8-bit lane domain. */
  def compareBits(raw: UInt, ref: UInt): UInt = {
    val pass = Mux(texFormat === 15.U,
      cmpFloat(texCmpOp, ref, raw),
      cmpInt(texCmpOp, refUnorm(ref, cmpMaxV), raw))
    Mux(pass, 255.U(8.W), 0.U(8.W))
  }

  /** Shared exact integer YCbCr conversion contract (aurora/ycbcr.hpp
    * texture_ycbcr_sample_bits, RefBackend and Python model).  Returns IEEE
    * binary32 bit patterns for (r,g,b,a).  Component swizzle is applied first,
    * then range expansion and model conversion; RGB_IDENTITY passes raw
    * swizzled samples, YCBCR_IDENTITY expands range without a matrix, and
    * models 601/709/2020 apply the BT matrix in Q16 fixed point. */
  def ycbcrClamp(v: SInt, lo: Int, hi: Int): SInt = {
    val w = math.max(v.getWidth, 32)
    val vw = v.pad(w)
    val loS = lo.S(w.W)
    val hiS = hi.S(w.W)
    val r = Mux(vw < loS, loS, Mux(vw > hiS, hiS, vw))
    r(31, 0).asSInt
  }
  /** Signed Q16.16 -> exact IEEE-754 binary32 bits (magnitude <= 65536). */
  def ycbcrQ16ToF32(q: SInt): UInt = {
    val qw = q.pad(32)
    val neg = qw < 0.S
    val magS = Mux(neg, -qw, qw)
    val mag = magS.pad(32).asUInt
    val zero = mag === 0.U
    val msb = Wire(UInt(5.W))
    msb := 0.U
    for (i <- 1 to 16) {
      when(mag(i)) { msb := i.U }
    }
    val shift = 23.U(5.W) - msb
    val normFull = (mag << shift)
    val norm = normFull(22, 0)
    val exp = (111.U(8.W) + msb)(7, 0)
    Cat(Mux(zero, 0.U(1.W), neg.asUInt), Mux(zero, 0.U(8.W), exp),
      Mux(zero, 0.U(23.W), norm))
  }
  def ycbcrMaxV(bits: UInt): UInt =
    MuxLookup(bits, 255.U(16.W))(Seq(
      8.U -> 255.U(16.W), 10.U -> 1023.U(16.W),
      12.U -> 4095.U(16.W), 16.U -> 65535.U(16.W)))
  /** Exact Q16.16 fixed raw UNORM sample -> IEEE-754 binary32 bits, matching
    * the shared C++ integer rounding contract (round-to-nearest-even).  8-bit
    * reuses the pinned ROM; 10/12/16-bit use the integer divide path. */
  def ycbcrNormToF32Q16(vQ16: UInt, bits: UInt, maxQ16: UInt): UInt = {
    val mag = vQ16.pad(32)
    val msb = Wire(UInt(5.W))
    msb := 0.U
    for (i <- 1 to 31) {
      when(mag(i)) { msb := i.U }
    }
    val sh = (39.U(6.W) + bits.pad(6) - msb.pad(6))(5, 0)
    val numWide = mag.pad(64) << sh
    val num = numWide(63, 0)
    val den = maxQ16.pad(33)
    val q = num / den
    val rem = num % den
    val twice = (rem(31, 0).pad(33) << 1).pad(34)
    val denW = den.pad(34)
    val roundUp = (twice > denW) || ((twice === denW) && q(0))
    val qAdj = (Mux(roundUp, q + 1.U, q))(24, 0)
    val frac = qAdj(22, 0)
    val exp = (111.U(8.W) + msb.pad(8) - bits.pad(8))(7, 0)
    val normal = Cat(0.U(1.W), exp, frac)
    val zero = mag === 0.U
    val one = mag >= maxQ16
    val algo = Mux(zero, 0.U(32.W),
      Mux(one, "h3f800000".U(32.W), normal))
    Mux(bits === 8.U, u8ToF32((mag >> 16)(7, 0)), algo)
  }
  def ycbcrConvertBits(bits: UInt, yQ: UInt, cbQ: UInt, crQ: UInt):
      (UInt, UInt, UInt, UInt) = {
    val maxv = ycbcrMaxV(bits)
    val maxQ = Cat(maxv, 0.U(16.W))
    def pick(code: UInt, identityVal: UInt): UInt =
      MuxLookup(code, identityVal)(Seq(
        1.U -> 0.U(32.W), 2.U -> maxQ, 3.U -> crQ, 4.U -> yQ,
        5.U -> cbQ, 6.U -> maxQ))
    val effA = Mux((texYcbcrSwzA === 0.U) && texYcbcrAlphaZero,
      1.U(3.W), texYcbcrSwzA)
    val sr = pick(texYcbcrSwzR, crQ)
    val sg = pick(texYcbcrSwzG, yQ)
    val sb = pick(texYcbcrSwzB, cbQ)
    val sa = pick(effA, maxQ)
    val aOut = ycbcrNormToF32Q16(sa, bits, maxQ)
    val rgbIdentity = texYcbcrModel === 0.U
    val ycbcrIdentity = texYcbcrModel === 1.U
    val kFull = MuxLookup(bits, 16843009.S(32.W))(Seq(
      10.U -> 4198404.S(32.W), 12.U -> 1048832.S(32.W),
      16.U -> 65537.S(32.W)))
    val kNarrowY = MuxLookup(bits, 19611722.S(32.W))(Seq(
      10.U -> 4902930.S(32.W), 12.U -> 1225732.S(32.W),
      16.U -> 76608.S(32.W)))
    val kNarrowC = MuxLookup(bits, 19173961.S(32.W))(Seq(
      10.U -> 4793490.S(32.W), 12.U -> 1198372.S(32.W),
      16.U -> 74898.S(32.W)))
    val offYConst = MuxLookup(bits, 16.U(32.W))(Seq(
      10.U -> 64.U(32.W), 12.U -> 256.U(32.W),
      16.U -> 4096.U(32.W)))
    val offCConst = MuxLookup(bits, 128.U(32.W))(Seq(
      10.U -> 512.U(32.W), 12.U -> 2048.U(32.W),
      16.U -> 32768.U(32.W)))
    val kY = Mux(texYcbcrNarrow, kNarrowY, kFull)
    val kC = Mux(texYcbcrNarrow, kNarrowC, kFull)
    val offY = Mux(texYcbcrNarrow, offYConst, 0.U(32.W))
    def rangeQ(sQ: UInt, off: UInt, k: SInt, lo: Int, hi: Int): SInt = {
      val offQ = (off << 16)(31, 0)
      val delta = sQ.pad(35).asSInt - offQ.pad(35).asSInt
      val prod = delta * k
      ycbcrClamp(prod >> 32, lo, hi)
    }
    val yq = rangeQ(sg, offY, kY, 0, 65536)
    val cbq = rangeQ(sb, offCConst, kC, -32768, 32768)
    val crq = rangeQ(sr, offCConst, kC, -32768, 32768)
    val rcr = MuxLookup(texYcbcrModel, 0.S(32.W))(Seq(
      3.U -> 91881.S(32.W),
      2.U -> 103206.S(32.W),
      4.U -> 96639.S(32.W)))
    val gcb = MuxLookup(texYcbcrModel, 0.S(32.W))(Seq(
      3.U -> (-22553).S(32.W),
      2.U -> (-12276).S(32.W),
      4.U -> (-10784).S(32.W)))
    val gcr = MuxLookup(texYcbcrModel, 0.S(32.W))(Seq(
      3.U -> (-46802).S(32.W),
      2.U -> (-30679).S(32.W),
      4.U -> (-37444).S(32.W)))
    val bcb = MuxLookup(texYcbcrModel, 0.S(32.W))(Seq(
      3.U -> 116130.S(32.W),
      2.U -> 121609.S(32.W),
      4.U -> 123299.S(32.W)))
    val rShift: SInt = (rcr * crq) >> 16
    val gShift: SInt = ((gcb * cbq) >> 16) + ((gcr * crq) >> 16)
    val bShift: SInt = (bcb * cbq) >> 16
    val rqRaw2 = yq + rShift
    val gqRaw = yq + gShift
    val bqRaw = yq + bShift
    val rMat = ycbcrQ16ToF32(ycbcrClamp(rqRaw2, 0, 65536))
    val gMat = ycbcrQ16ToF32(ycbcrClamp(gqRaw, 0, 65536))
    val bMat = ycbcrQ16ToF32(ycbcrClamp(bqRaw, 0, 65536))
    val rIdentity = ycbcrQ16ToF32(crq)
    val gIdentity = ycbcrQ16ToF32(yq)
    val bIdentity = ycbcrQ16ToF32(cbq)
    val outR = Mux(rgbIdentity, ycbcrNormToF32Q16(sr, bits, maxQ),
      Mux(ycbcrIdentity, rIdentity, rMat))
    val outG = Mux(rgbIdentity, ycbcrNormToF32Q16(sg, bits, maxQ),
      Mux(ycbcrIdentity, gIdentity, gMat))
    val outB = Mux(rgbIdentity, ycbcrNormToF32Q16(sb, bits, maxQ),
      Mux(ycbcrIdentity, bIdentity, bMat))
    (outR, outG, outB, aOut)
  }

  // ---------------------------------------------------------------------
  val stInsts = RegInit(0.U(32.W))
  val stTlds = RegInit(0.U(32.W))
  val stTxl = RegInit(0.U(32.W))
  val stTexels = RegInit(0.U(32.W))
  val stBilinear = RegInit(0.U(32.W))
  val stTrilinear = RegInit(0.U(32.W))
  val stFaults = RegInit(0.U(32.W))
  val stBusy = RegInit(0.U(32.W))
  when(io.perfClear) {
    stInsts := 0.U; stTlds := 0.U; stTxl := 0.U; stTexels := 0.U
    stBilinear := 0.U; stTrilinear := 0.U; stFaults := 0.U; stBusy := 0.U
  }.otherwise {
    when(io.req.fire) {
      stInsts := stInsts + 1.U
      when(io.req.bits.tld) { stTlds := stTlds + 1.U }
      when(io.req.bits.txl) { stTxl := stTxl + 1.U }
    }
    when(((state === sTapAddr || state === sGenAddr) &&
          cacheHitValid) ||
         ((state === sTapWait || state === sGenWait) &&
          cacheRespValid)) {
      stTexels := stTexels + 1.U
    }
    when(state === sResp && io.resp.valid && io.resp.ready && respFault) {
      stFaults := stFaults + 1.U
    }
    when(state =/= sIdle) { stBusy := stBusy + 1.U }
  }
  io.stats.insts := stInsts
  io.stats.tlds := stTlds
  io.stats.txl := stTxl
  io.stats.texels := stTexels
  io.stats.bilinear := stBilinear
  io.stats.trilinear := stTrilinear
  io.stats.faults := stFaults
  io.stats.busyCycles := stBusy
  io.stats.cache := cacheStats

  // ---------------------------------------------------------------------
  // Helpers
  // ---------------------------------------------------------------------
  def clampIndex(i: SInt, n: UInt): UInt = {
    val zero = 0.S(i.getWidth.W)
    val hi = n.pad(i.getWidth).asSInt
    val nonNeg = Mux(i < zero, zero, i)
    val capped = Mux(nonNeg >= hi, n - 1.U, nonNeg.asUInt)
    capped
  }

  /** G6.6n seamless cube tap mapping (normative contract shared with
    * sw/vulkan/include/aurora/backend.hpp texture_cube_seamless_tap, emu.py
    * and tmu_tb.cpp).  Maps an out-of-face integer tap on `face` to the
    * adjacent face at the same cube corner/edge and reorients x/y.  Corner
    * taps cross the X edge first, then the remaining out-of-range edge. */
  def mapCubeTap(rawX: SInt, rawY: SInt, face: UInt, size: UInt):
      (UInt, UInt, UInt) = {
    val m = size - 1.U(32.W)
    val rawXU = rawX.asUInt
    val rawYU = rawY.asUInt
    val xl = rawX < 0.S
    val xh = rawX >= size.asSInt
    val yl = rawY < 0.S
    val yh = rawY >= size.asSInt
    val xOut = xl || xh
    val yOut = yl || yh
    val mx = m - rawXU
    val my = m - rawYU

    val ef = WireDefault(face)
    val ex = WireDefault(rawXU)
    val ey = WireDefault(rawYU)
    when(xOut && !yOut) {
      when(face === 0.U) {
        ef := Mux(xl, 4.U(3.W), 5.U(3.W))
        ex := Mux(xl, m, 0.U(32.W)); ey := rawYU
      }.elsewhen(face === 1.U) {
        ef := Mux(xl, 5.U(3.W), 4.U(3.W))
        ex := Mux(xl, m, 0.U(32.W)); ey := rawYU
      }.elsewhen(face === 2.U) {
        ef := Mux(xl, 1.U(3.W), 0.U(3.W))
        ex := Mux(xl, rawYU, my); ey := 0.U(32.W)
      }.elsewhen(face === 3.U) {
        ef := Mux(xl, 1.U(3.W), 0.U(3.W))
        ex := Mux(xl, my, rawYU); ey := m
      }.elsewhen(face === 4.U) {
        ef := Mux(xl, 1.U(3.W), 0.U(3.W))
        ex := Mux(xl, m, 0.U(32.W)); ey := rawYU
      }.otherwise {
        ef := Mux(xl, 0.U(3.W), 1.U(3.W))
        ex := Mux(xl, m, 0.U(32.W)); ey := rawYU
      }
    }

    val yf = WireDefault(face)
    val yx = WireDefault(rawXU)
    val yy = WireDefault(rawYU)
    when(!xOut && yOut) {
      when(face === 0.U) {
        yf := Mux(yl, 2.U(3.W), 3.U(3.W))
        yx := m; yy := Mux(yl, mx, rawXU)
      }.elsewhen(face === 1.U) {
        yf := Mux(yl, 2.U(3.W), 3.U(3.W))
        yx := 0.U(32.W); yy := Mux(yl, rawXU, mx)
      }.elsewhen(face === 2.U) {
        yf := Mux(yl, 5.U(3.W), 4.U(3.W))
        yx := Mux(yl, mx, rawXU); yy := 0.U(32.W)
      }.elsewhen(face === 3.U) {
        yf := Mux(yl, 4.U(3.W), 5.U(3.W))
        yx := Mux(yl, rawXU, mx); yy := m
      }.elsewhen(face === 4.U) {
        yf := Mux(yl, 2.U(3.W), 3.U(3.W))
        yx := rawXU; yy := Mux(yl, m, 0.U(32.W))
      }.otherwise {
        yf := Mux(yl, 2.U(3.W), 3.U(3.W))
        yx := mx; yy := Mux(yl, 0.U(32.W), m)
      }
    }

    val same = xl === yl
    val cf = WireDefault(face)
    val cx = WireDefault(rawXU)
    val cy = WireDefault(rawYU)
    when(xOut && yOut) {
      when(face === 0.U) {
        cf := Mux(yl, 2.U(3.W), 3.U(3.W))
        cx := m; cy := Mux(same, m, 0.U(32.W))
      }.elsewhen(face === 1.U) {
        cf := Mux(yl, 2.U(3.W), 3.U(3.W))
        cx := 0.U(32.W); cy := Mux(same, 0.U(32.W), m)
      }.elsewhen(face === 2.U) {
        cf := Mux(yl, 5.U(3.W), 4.U(3.W))
        cx := Mux(same, m, 0.U(32.W)); cy := 0.U(32.W)
      }.elsewhen(face === 3.U) {
        cf := Mux(yl, 4.U(3.W), 5.U(3.W))
        cx := Mux(same, 0.U(32.W), m); cy := m
      }.elsewhen(face === 4.U) {
        cf := Mux(yl, 2.U(3.W), 3.U(3.W))
        cx := Mux(xl, 0.U(32.W), m); cy := Mux(yl, m, 0.U(32.W))
      }.otherwise {
        cf := Mux(yl, 2.U(3.W), 3.U(3.W))
        cx := Mux(xl, m, 0.U(32.W)); cy := Mux(yl, 0.U(32.W), m)
      }
    }

    val outF = Mux(xOut && yOut, cf,
      Mux(xOut, ef, Mux(yOut, yf, face)))
    val outX = Mux(xOut && yOut, cx,
      Mux(xOut, ex, Mux(yOut, yx, rawXU)))
    val outY = Mux(xOut && yOut, cy,
      Mux(xOut, ey, Mux(yOut, yy, rawYU)))
    (outF, outX, outY)
  }

  // ---------------------------------------------------------------------
  // Main state machine
  // ---------------------------------------------------------------------
  io.req.ready := state === sIdle
  io.resp.valid := state === sResp
  io.resp.bits.laneMask := respMask
  io.resp.bits.r := outR
  io.resp.bits.g := outG
  io.resp.bits.b := outB
  io.resp.bits.a := outA
  io.resp.bits.fault := respFault
  io.resp.bits.faultCode := respFaultCode
  io.resp.bits.faultLane := respFaultLane

  val laneRemaining = Mux(laneCur >= L.U, 0.U(L.W),
    laneMask & ~((1.U(L.W) << laneCur) - 1.U(L.W)))
  val haveLane = laneRemaining.orR
  val nextLane = PriorityEncoder(laneRemaining)

  // ---------------------------------------------------------------------
  // Mip ladder geometry.  Level 0 keeps width/height/rowPitch; each finer
  // level halves the dimensions (minimum 1) and is tightly packed.  A non-zero
  // mip stride places level i at base + i*stride instead of the packed offset.
  // ---------------------------------------------------------------------
  val mipW = VecInit((0 until 13).map { i =>
    val w = if (i == 0) texWidth else texWidth >> i
    Mux(w === 0.U, 1.U, w)
  })
  val mipH = VecInit((0 until 13).map { i =>
    val h = if (i == 0) texHeight else texHeight >> i
    Mux(h === 0.U, 1.U, h)
  })
  // G6.6l: volume mip depth halves like width/height (minimum 1).  Non-volume
  // descriptors keep depth 1, so every 2D/array/cube offset is unchanged.
  val mipD = VecInit((0 until 13).map { i =>
    val levelDepth = if (i == 0) texDepth.pad(32)
                     else (texDepth.pad(32) >> i)
    val d = Mux(texVolume, levelDepth, 1.U(32.W))
    Mux(d === 0.U, 1.U, d)
  })
  def blockDimQuot(x: UInt, dim: UInt): UInt = {
    val q = MuxLookup(dim, x >> 2)(Seq(
      4.U(4.W) -> (x >> 2),
      5.U(4.W) -> (x / 5.U),
      6.U(4.W) -> (x / 6.U),
      7.U(4.W) -> (x / 7.U),
      8.U(4.W) -> (x >> 3),
      9.U(4.W) -> (x / 9.U),
      10.U(4.W) -> (x / 10.U),
      11.U(4.W) -> (x / 11.U),
      12.U(4.W) -> (x / 12.U)))
    q(31, 0)
  }
  def blockDimRem(x: UInt, dim: UInt): UInt = {
    // Remainder via x - floor(x/dim)*dim avoids unknown-width `%` results.
    val q = blockDimQuot(x, dim)
    val rem4 = (x - q * dim)(3, 0)
    MuxLookup(dim, x(1, 0).pad(4))(Seq(
      4.U(4.W) -> x(1, 0).pad(4),
      5.U(4.W) -> rem4,
      6.U(4.W) -> rem4,
      7.U(4.W) -> rem4,
      8.U(4.W) -> x(2, 0).pad(4),
      9.U(4.W) -> rem4,
      10.U(4.W) -> rem4,
      11.U(4.W) -> rem4,
      12.U(4.W) -> rem4))
  }
  def ceilBlockDim(x: UInt, blk: UInt): UInt = MuxLookup(blk, (x + 3.U) >> 2)(Seq(
    4.U(4.W) -> ((x + 3.U) >> 2),
    5.U(4.W) -> ((x + 4.U) / 5.U),
    6.U(4.W) -> ((x + 5.U) / 6.U),
    7.U(4.W) -> ((x + 6.U) / 7.U),
    8.U(4.W) -> ((x + 7.U) >> 3),
    9.U(4.W) -> ((x + 8.U) / 9.U),
    10.U(4.W) -> ((x + 9.U) / 10.U),
    11.U(4.W) -> ((x + 10.U) / 11.U),
    12.U(4.W) -> ((x + 11.U) / 12.U)))
  val mipRowsV = VecInit((0 until 13).map { i =>
    Mux(texCompressed, ceilBlockDim(mipH(i), texBlockH), mipH(i))
  })
  val mipPitchV = VecInit((0 until 13).map { i =>
    if (i == 0) texRowPitch
    else Mux(texCompressed,
      ((ceilBlockDim(mipW(i), texBlockW).pad(32) *
        texBlockBytes.pad(32))(31, 0)), mipW(i) * texBpp)
  })
  // Byte stride between z-slices within a mip: rowPitch * rows, where
  // compressed mip rows are ceil(height / blockH).  Used by volume descriptors
  // (including bounded 2D-slice ASTC volumes) for TLD and mip passes.
  val mipSliceV = VecInit((0 until 13).map { i =>
    (mipPitchV(i).pad(64) * mipRowsV(i).pad(64))(63, 0)
  })
  val mipOffAcc = scala.collection.mutable.ArrayBuffer[UInt](0.U(64.W))
  for (i <- 0 until 13) {
    mipOffAcc += mipOffAcc(i) +
      (mipPitchV(i).pad(64) * mipRowsV(i).pad(64) * mipD(i).pad(64))
  }
  // Offsets 0..12 for levels 0..12, entry 13 is the packed total for 13
  // levels.  Indexing by mips (1..13) gives the total packed layer size.
  val mipOffAll = VecInit(mipOffAcc.toSeq)
  val mipOffV = VecInit(mipOffAcc.take(13).toSeq)
  // G6.6j array layout: each layer holds a complete mip ladder starting at
  // base + layer * layerStride.  A strided ladder (mipStride != 0 in legacy
  // mode) advances layerStride by mipStride * mips; the packed layout uses
  // the total bytes of all levels (0..mips-1).  In layer-stride mode
  // (MIP_COUNT bit 15) mipStride carries the absolute full-image per-layer
  // byte stride and the view levels remain packed relative to its base mip.
  // Level i is then at layerBase plus either i*mipStride or mipOffV(i); a
  // view's first level is its descriptor base (baseMipLevel).  Non-arrayed
  // descriptors always use layer 0.
  val packedLayerBytes = mipOffAll(texMips)
  val stridedLayerBytes = texMipStride.pad(64) * texMips.pad(64)
  // YCbCr MIP_STRIDE holds the conversion config, not a byte stride; arrayed
  // YCbCr layers advance by the fixed 64-byte aligned image-layer size.
  val layerStride = Mux(texYcbcr, texYcbcrLayerBytes,
    Mux(texLayerStrideMode, texMipStride.pad(64),
      Mux(texMipStride =/= 0.U, stridedLayerBytes, packedLayerBytes)))
  def mipLevelOffset(level: UInt): UInt = {
    val packed = mipOffV(level).pad(64)
    val strided = level.pad(64) * texMipStride.pad(64)
    Mux(texLayerStrideMode, packed,
      Mux(texMipStride =/= 0.U, strided, packed))
  }
  def mipBaseFor(level: UInt, layer: UInt): UInt = {
    val inLayer = mipLevelOffset(level)
    val addr = texBase.pad(64) + layer.pad(64) * layerStride + inLayer
    addr(addrBits - 1, 0)
  }
  def mipBaseFor64(level: UInt, layer: UInt): UInt = {
    val inLayer = mipLevelOffset(level)
    val addr = texBase64.get + layer.pad(64) * layerStride + inLayer
    addr(63, 0)
  }

  /** Positive modulo for repeat tap neighbours.  Repeat coordinates are
    * already fraction-wrapped to [0,1), so raw tap indices lie in [-1, n];
    * one conditional wrap covers the seam exactly like RefBackend/emu. */
  def repeatTapIndex(raw: SInt, n: UInt): UInt = {
    val uw = raw.getWidth
    val nS = n.pad(uw).asSInt
    val plus = (raw + nS).pad(uw)
    val minus = (raw - nS).pad(uw)
    val nMinus = (n - 1.U).pad(uw)
    Mux(raw < 0.S,
      Mux(plus >= 0.S, plus.asUInt, 0.U(uw.W)),
      Mux(raw >= nS,
        Mux(minus >= 0.S, minus.asUInt, nMinus), raw.pad(uw).asUInt))
  }

  /** Per-tap index transform for one axis: returns (clamped/wrapped index,
    * border-colour flag).  REPEAT wraps neighbour taps across the seam;
    * CLAMP_TO_BORDER flags out-of-range taps (their coordinate is clamped for
    * a harmless dummy fetch and the colour is replaced at store time). */
  def tapIndex(raw: SInt, n: UInt, mode: UInt): (UInt, Bool) = {
    val w = raw.getWidth
    val nS = n.pad(w).asSInt
    val outOfRange = raw < 0.S || raw >= nS
    val border = mode === 3.U && outOfRange
    val idx = Mux(mode === 1.U, repeatTapIndex(raw, n), clampIndex(raw, n))
    (idx, border)
  }

  def setupTaps(level: UInt, lane: UInt, uvTaps: UInt, wTaps: UInt,
                ellipse: Bool, cosQ: SInt, sinQ: SInt, qu: UInt, qv: UInt,
                qw: UInt): Unit = {
    val w = mipW(level)
    val h = mipH(level)
    val d = mipD(level)
    val quS = qu(19, 0).asSInt
    val qvS = qv(19, 0).asSInt
    val qwS = qw(19, 0).asSInt
    val sxBase = (quS * w.pad(20).asSInt).pad(52)
    val syBase = (qvS * h.pad(20).asSInt).pad(52)
    val szBase = (qwS * d.pad(20).asSInt).pad(52)
    val clampOnly = texAstcF16 || (texCube && !texNonSeamlessCube)
    val modeU = Mux(clampOnly, 0.U(3.W), texWrapU)
    val modeV = Mux(clampOnly, 0.U(3.W), texWrapV)
    val modeW = Mux(clampOnly, 0.U(3.W), texWrapW)
    def uvDv(uvIdx: UInt, wIdx: UInt):
        (SInt, SInt, SInt) = {
      val off: SInt = Mux(ellipse, ellipseOffsetDyn(uvTaps, uvIdx),
        fixedOffsetDyn(uvTaps, uvIdx))
      val off24 = off.pad(24)
      val cos24 = cosQ.pad(24)
      val sin24 = sinQ.pad(24)
      val rotU = (cos24 * off24) >> 16
      val rotV = (sin24 * off24) >> 16
      val du24 = Mux(ellipse, rotU, off24.pad(rotU.getWidth))
      val dv24 = Mux(ellipse, rotV, 0.S(rotV.getWidth.W))
      val dw = ellipseOffsetDyn(wTaps, wIdx).pad(24)
      (du24.pad(52), dv24.pad(52), dw.pad(52))
    }
    val uvShift = Mux(uvTaps === 8.U, 3.U(2.W),
      Mux(uvTaps === 4.U, 2.U(2.W), Mux(uvTaps === 2.U, 1.U(2.W), 0.U(2.W))))
    when(texVolume) {
      when(nearest) {
        val uvMask = (uvTaps - 1.U)(2, 0)
        for (g <- 0 until 8) {
          val uvIdx = g.U(3.W) & uvMask
          val wIdx = (g.U(3.W) >> uvShift)(2, 0)
          val (du, dv, dw) = uvDv(uvIdx, wIdx)
          val sx = sxBase + du
          val sy = syBase + dv
          val sz = szBase + dw
          val (tx, bx) = tapIndex(sx >> 16, w, modeU)
          val (ty, by) = tapIndex(sy >> 16, h, modeV)
          val (tz, bz) = tapIndex(sz >> 16, d, modeW)
          tapX(g) := tx
          tapY(g) := ty
          tapZ(g) := tz
          tapBorder(g) := bx || by || bz
        }
      }.otherwise {
        for (g <- 0 until 4) {
          val uvIdx = (g.U(3.W) & (uvTaps - 1.U))(2, 0)
          val wIdx = (g.U(3.W) >> uvShift)
          val (du, dv, dw) = uvDv(uvIdx, wIdx)
          val sx = sxBase + du
          val sy = syBase + dv
          val sz = szBase + dw
          val fxs = sx - 32768.S(52.W)
          val fys = sy - 32768.S(52.W)
          val fzs = sz - 32768.S(52.W)
          val fx0 = fxs >> 16
          val fy0 = fys >> 16
          val fz0 = fzs >> 16
          val ftx = fxs(15, 0)
          val fty = fys(15, 0)
          val ftz = fzs(15, 0)
          for (sl <- 0 until 2) {
            val zraw = if (sl == 0) fz0 else fz0 + 1.S
            val (iz, bz) = tapIndex(zraw, d, modeW)
            val base = 8 * g + 4 * sl
            for (k <- 0 until 4) {
              val xraw = if (k == 1 || k == 3) fx0 + 1.S else fx0
              val yraw = if (k >= 2) fy0 + 1.S else fy0
              val (ix, bx) = tapIndex(xraw, w, modeU)
              val (iy, by) = tapIndex(yraw, h, modeV)
              tapX(base + k) := ix
              tapY(base + k) := iy
              tapZ(base + k) := iz
              tapBorder(base + k) := bx || by || bz
            }
          }
          tapTx(g) := ftx
          tapTy(g) := fty
          tapTw(g) := ftz
        }
      }
    }.otherwise {
      for (s <- 0 until 8) {
        val (du, dv, _) = uvDv(s.U(3.W), 0.U(3.W))
        val fxs = (sxBase + du) - 32768.S(52.W)
        val fxsA = sxBase + du
        val fx0 = fxs >> 16
        val ftx = fxs(15, 0)
        val nx = fxsA >> 16
        val fys = (syBase + dv) - 32768.S(52.W)
        val fysA = syBase + dv
        val fy0 = fys >> 16
        val fty = fys(15, 0)
        val ny = fysA >> 16
        // Generic nearest cube sampling keeps the raw out-of-face tap
        // coordinates so the shared seamless cube map can resolve the exact
        // edge tap (matching RefBackend/emulator for q16 == 65536).
        val cubeRaw = texCube && !texNonSeamlessCube &&
          (!nearest || uvTaps =/= 1.U || texGeneric)
        when(nearest) {
          when(cubeRaw) {
            tapX(s) := nx.asUInt(31, 0)
            tapY(s) := ny.asUInt(31, 0)
            tapBorder(s) := false.B
          }.otherwise {
            val (ix, bx) = tapIndex(nx, w, modeU)
            val (iy, by) = tapIndex(ny, h, modeV)
            tapX(s) := ix
            tapY(s) := iy
            tapBorder(s) := bx || by
          }
        }.otherwise {
          when(texCube && !texNonSeamlessCube) {
            tapX(4 * s + 0) := fx0.asUInt(31, 0)
            tapX(4 * s + 1) := (fx0 + 1.S).asUInt(31, 0)
            tapX(4 * s + 2) := fx0.asUInt(31, 0)
            tapX(4 * s + 3) := (fx0 + 1.S).asUInt(31, 0)
            tapY(4 * s + 0) := fy0.asUInt(31, 0)
            tapY(4 * s + 1) := fy0.asUInt(31, 0)
            tapY(4 * s + 2) := (fy0 + 1.S).asUInt(31, 0)
            tapY(4 * s + 3) := (fy0 + 1.S).asUInt(31, 0)
            for (k <- 0 until 4) { tapBorder(4 * s + k) := false.B }
          }.otherwise {
            for (k <- 0 until 4) {
              val xraw = if (k == 1 || k == 3) fx0 + 1.S else fx0
              val yraw = if (k >= 2) fy0 + 1.S else fy0
              val (ix, bx) = tapIndex(xraw, w, modeU)
              val (iy, by) = tapIndex(yraw, h, modeV)
              tapX(4 * s + k) := ix
              tapY(4 * s + k) := iy
              tapBorder(4 * s + k) := bx || by
            }
          }
          tapTx(s) := ftx
          tapTy(s) := fty
        }
      }
      when(nearest) { tx := 0.U }
    }
  }

  /** YCbCr multi-planar tap setup: luma uses slots 0..3; 2-plane chroma uses
    * slots 4..7 (interleaved Cb,Cr pairs) and 3-plane chroma duplicates the
    * chroma coordinates in slots 4..7 (Cb plane) and 8..11 (Cr plane).  Always
    * populates every slot so the fetch loop needs no dynamic index writes;
    * NEAREST duplicates the nearest texel and zeroes the blend weights (the
    * bilinear formula then returns that texel exactly). */
  def setupYcbcrTaps(qu: UInt, qv: UInt): Unit = {
    val w = texWidth
    val h = texHeight
    val lumaU = (qu.pad(40) * w.pad(40))(39, 0)
    val lumaV = (qv.pad(40) * h.pad(40))(39, 0)
    val cw = Mux(texYcbcrXSub, (w >> 1).pad(32), w)
    val ch = Mux(texYcbcrYSub, (h >> 1).pad(32), h)
    // Implicit chroma reconstruction coordinate: cosited-even applies the
    // half-luma-texel alignment before nearest selection or chroma filtering.
    val addX = Mux(texYcbcrXMid, 0.U(40.W), 32768.U(40.W))
    val addY = Mux(texYcbcrYMid, 0.U(40.W), 32768.U(40.W))
    val chromaU = Mux(texYcbcrXSub,
      ((lumaU + addX) >> 1).pad(40), lumaU)
    val chromaV = Mux(texYcbcrYSub,
      ((lumaV + addY) >> 1).pad(40), lumaV)
    def clampU(v: UInt, n: UInt): UInt = {
      val vv = v.pad(40)
      val nn = n.pad(40)
      Mux(vv >= nn, (n - 1.U)(31, 0), vv(31, 0))
    }
    val lnx = clampU(lumaU >> 16, w)
    val lny = clampU(lumaV >> 16, h)
    val lfxS = lumaU.pad(41).asSInt - 32768.S(41.W)
    val lfyS = lumaV.pad(41).asSInt - 32768.S(41.W)
    val lx0 = clampIndex(lfxS >> 16, w)
    val lx1 = clampIndex((lfxS >> 16) + 1.S, w)
    val ly0 = clampIndex(lfyS >> 16, h)
    val ly1 = clampIndex((lfyS >> 16) + 1.S, h)
    val ltx = lfxS(15, 0)
    val lty = lfyS(15, 0)
    val cnx = clampU(chromaU >> 16, cw)
    val cny = clampU(chromaV >> 16, ch)
    val cfxS = chromaU.pad(41).asSInt - 32768.S(41.W)
    val cfyS = chromaV.pad(41).asSInt - 32768.S(41.W)
    val cx0 = clampIndex(cfxS >> 16, cw)
    val cx1 = clampIndex((cfxS >> 16) + 1.S, cw)
    val cy0 = clampIndex(cfyS >> 16, ch)
    val cy1 = clampIndex((cfyS >> 16) + 1.S, ch)
    val ctx = cfxS(15, 0)
    val cty = cfyS(15, 0)
    val lUseLin = texFilter || texFilterMag
    val cUseLin = texYcbcrChromaLinear
    tapX(0) := Mux(lUseLin, lx0, lnx)
    tapX(1) := Mux(lUseLin, lx1, lnx)
    tapX(2) := Mux(lUseLin, lx0, lnx)
    tapX(3) := Mux(lUseLin, lx1, lnx)
    tapY(0) := Mux(lUseLin, ly0, lny)
    tapY(1) := Mux(lUseLin, ly0, lny)
    tapY(2) := Mux(lUseLin, ly1, lny)
    tapY(3) := Mux(lUseLin, ly1, lny)
    tapTx(0) := Mux(lUseLin, ltx, 0.U(16.W))
    tapTy(0) := Mux(lUseLin, lty, 0.U(16.W))
    val cX0 = Mux(cUseLin, cx0, cnx)
    val cX1 = Mux(cUseLin, cx1, cnx)
    val cY0 = Mux(cUseLin, cy0, cny)
    val cY1 = Mux(cUseLin, cy1, cny)
    tapX(4) := cX0
    tapX(5) := cX1
    tapX(6) := cX0
    tapX(7) := cX1
    tapY(4) := cY0
    tapY(5) := cY0
    tapY(6) := cY1
    tapY(7) := cY1
    tapTx(1) := Mux(cUseLin, ctx, 0.U(16.W))
    tapTy(1) := Mux(cUseLin, cty, 0.U(16.W))
    tapX(8) := cX0
    tapX(9) := cX1
    tapX(10) := cX0
    tapX(11) := cX1
    tapY(8) := cY0
    tapY(9) := cY0
    tapY(10) := cY1
    tapY(11) := cY1
    for (k <- 0 until 12) { tapBorder(k) := false.B }
  }

  // Explicit/implicit LOD (G6.6f).  TXL supplies F32 bits in ra+2; TEX uses 0
  // plus the descriptor's Q4.4 bias (explicit, no derivatives); TEX.GRAD
  // derives the LOD from the four UV derivatives in ra+2..ra+5.
  //
  // Fixed-point contract (shared with emu.py / ref_backend.cpp):
  //   mag(x) = floor(min(|x|, 64) * 65536)              (Q16.16)
  //   rho    = max(mag(dx_u)*width, mag(dx_v)*height,
  //                mag(dy_u)*width, mag(dy_v)*height)   (axis-aligned major
  //                                                     derivative, not the
  //                                                     Euclidean ellipse)
  //   lodQ   = accurate log2(rho/65536) in Q16.16 using the shared 129-entry
  //            ROM over log2(1+i/128) with 9-bit linear interpolation
  //            (backend.hpp texture_lod_from_rho_q16 / Python emulator)
  // The optional shader Bias, Q4.4 descriptor bias and the Vulkan
  // [minLod, maxLod] clamp are then applied.
  def scaledDeriv(bits: UInt, dim: UInt): UInt = {
    val p: UInt = FloatToQ16.magnitude(bits).pad(40) * dim.pad(40)
    val sat: UInt = Mux(p > "hffffffff".U(40.W), "hffffffff".U(40.W), p)
    sat(31, 0)
  }

  /** Signed scaled derivative component capped to +/-0x7fffffff (Q16.16). */
  def scaledDerivS(bits: UInt, dim: UInt): SInt = {
    val mag = FloatToQ16.magnitude(bits)(22, 0)
    val p = mag * dim.pad(23)
    val cap = Mux(p > "h7fffffff".U, "h7fffffff".U, p)(30, 0)
    val pos = cap.pad(32).asSInt
    val neg = bits(31) === 1.U && cap =/= 0.U
    Mux(neg, -pos, pos)
  }

  /** Exact integer square root of a 48-bit unsigned value (24-bit root). */
  def isqrt48(x: UInt): UInt = {
    var rem = x.pad(48)
    var res = 0.U(48.W)
    var bit = (1.U(48.W) << 46)
    for (_ <- 0 until 24) {
      val trial = res + bit
      val take = rem >= trial
      rem = Mux(take, rem - trial, rem)
      res = Mux(take, (res >> 1) + bit, res >> 1)
      bit = bit >> 2
    }
    res(23, 0)
  }

  def cap31(v: UInt): UInt = {
    val w = v.getWidth
    val mx = "h7fffffff".U(w.W)
    Mux(v > mx, mx, v)(30, 0)
  }

  def cap32(v: UInt): UInt = {
    val w = v.getWidth
    val mx = "hffffffff".U(w.W)
    Mux(v > mx, mx, v)(31, 0)
  }

  def satSIntU31(v: SInt): UInt = {
    val w = v.getWidth
    val mx = "h7fffffff".U(w.W).asSInt
    Mux(v > mx, mx, v)(30, 0)
  }

  def satSIntSym(v: SInt): SInt = {
    val w = v.getWidth
    val mx = "h7fffffff".U(w.W).asSInt
    val mn = -mx
    val c = Mux(v > mx, mx, Mux(v < mn, mn, v))
    c(31, 0).asSInt
  }

  def qmulCap(u: UInt, v: UInt): UInt = {
    val p = u.pad(32) * v.pad(32)
    cap31(p >> 16)
  }

  /** Shared rotated elliptical anisotropy contract.  Returns
    * (taps, cosQ16, sinQ16, minorLenQ16, majorLenQ16). */
  def ellipseContract(a: SInt, b: SInt, c: SInt, d: SInt,
                      maxAniso: UInt):
      (UInt, SInt, SInt, UInt, UInt) = {
    val aP = a.pad(33)
    val bP = b.pad(33)
    val cP = c.pad(33)
    val dP = d.pad(33)
    val xx = satSIntU31((aP * aP + cP * cP) >> 16)
    val yy = satSIntU31((bP * bP + dP * dP) >> 16)
    val xy = satSIntSym((aP * bP + cP * dP) >> 16)
    val trace = xx.pad(33) + yy.pad(33)
    val dx = Mux(xx >= yy, xx - yy, yy - xx)
    val qdx = qmulCap(dx, dx)
    val axy = Mux(xy < 0.S, -xy, xy).asUInt
    val qxy = qmulCap(axy, axy)
    val term2 = cap31((qxy.pad(34) << 2))
    val discSq = cap31(qdx.pad(34) + term2.pad(34))
    val discArg = Cat(discSq, 0.U(16.W)).pad(48)
    val disc = isqrt48(discArg).pad(32)
    val lamMax = cap32((trace.pad(34) + disc.pad(34)) >> 1)
    val lamMinRaw = Mux(trace.pad(34) > disc.pad(34),
      (trace.pad(34) - disc.pad(34)) >> 1, 0.U(34.W))
    val lamMin = cap32(lamMinRaw)
    val majorLen = isqrt48(Cat(lamMax, 0.U(16.W)).pad(48)).pad(32)
    val minorLen = isqrt48(Cat(lamMin, 0.U(16.W)).pad(48)).pad(32)
    val ratio2 = lamMax.pad(34) >= Cat(lamMin, 0.U(2.W))
    val ratio4 = lamMax.pad(36) >= Cat(lamMin, 0.U(4.W))
    val ratio8 = lamMax.pad(38) >= Cat(lamMin, 0.U(6.W))
    val taps: UInt = Mux(maxAniso <= 1.U || lamMax === 0.U, 1.U(4.W),
      Mux(lamMin === 0.U, maxAniso,
        Mux(maxAniso >= 8.U && ratio8, 8.U(4.W),
          Mux(maxAniso >= 4.U && ratio4, 4.U(4.W),
            Mux(maxAniso >= 2.U && ratio2, 2.U(4.W), 1.U(4.W))))))
    val vx = Mux(lamMax > yy.pad(32), lamMax - yy.pad(32), 0.U(32.W))
    val vy = xy
    val fallback = (vx === 0.U && vy === 0.S)
    val lenSq = cap31(qmulCap(vx, vx).pad(33) + qmulCap(axy, axy).pad(33))
    val vlen = isqrt48(Cat(lenSq, 0.U(16.W)).pad(48)).pad(32)
    val vlenSafe = Mux(vlen === 0.U, 1.U(32.W), vlen)
    val cosDiv = Cat(vx, 0.U(16.W)) / vlenSafe
    val cosClamped = Mux(cosDiv > 65536.U, 65536.U, cosDiv)(16, 0)
    val cosQ = Mux(fallback, 65536.U(18.W), cosClamped.pad(18)).asSInt
    val sinDiv = Cat(axy.pad(32), 0.U(16.W)) / vlenSafe
    val sinClamped = Mux(sinDiv > 65536.U, 65536.U, sinDiv)(16, 0)
    val sinAbs = sinClamped.pad(18).asSInt
    val sinQ = Mux(fallback, 0.S(18.W),
      Mux(vy < 0.S, -sinAbs, sinAbs))
    (taps, cosQ, sinQ, minorLen, majorLen)
  }

  // Shared log2 ROM (same 129 entries as backend.hpp / emu.py).
  val log2Q16Table = VecInit(Seq(
      0, 736, 1466, 2190, 2909, 3623, 4331, 5034, 5732, 6425, 7112, 7795,
      8473, 9146, 9814, 10477, 11136, 11791, 12440, 13086, 13727, 14363, 14996, 15624,
      16248, 16868, 17484, 18096, 18704, 19308, 19909, 20505, 21098, 21687, 22272, 22854,
      23433, 24007, 24579, 25146, 25711, 26272, 26830, 27384, 27936, 28484, 29029, 29571,
      30109, 30645, 31178, 31707, 32234, 32758, 33279, 33797, 34312, 34825, 35334, 35841,
      36346, 36847, 37346, 37842, 38336, 38827, 39316, 39802, 40286, 40767, 41246, 41722,
      42196, 42667, 43137, 43603, 44068, 44530, 44990, 45448, 45904, 46357, 46809, 47258,
      47705, 48150, 48593, 49034, 49472, 49909, 50344, 50776, 51207, 51636, 52063, 52488,
      52911, 53332, 53751, 54169, 54584, 54998, 55410, 55820, 56229, 56635, 57040, 57443,
      57845, 58245, 58643, 59039, 59434, 59827, 60219, 60609, 60997, 61384, 61769, 62152,
      62534, 62915, 63294, 63671, 64047, 64421, 64794, 65166, 65536
  ).map(_.U(17.W)))

  /** Signed Q16.16 log2 of a Q16.16 value, as Q16.16.  Negative implicit
    * LODs stay signed so positive shader/descriptor bias can cancel them
    * before the [minLod,maxLod] clamp.  rho == 0 saturates to -128 levels. */
  def lodFromRho(rho: UInt): SInt = {
    val rhoW = rho.pad(32)
    val msb: UInt = 31.U - PriorityEncoder(VecInit(rhoW.asBools.reverse))
    val geOne = msb >= 16.U
    val shR = Mux(geOne, (msb - 16.U)(4, 0), 0.U(5.W))
    val shL = Mux(!geOne, (16.U - msb)(4, 0), 0.U(5.W))
    val norm = Mux(geOne, (rhoW >> shR)(16, 0), (rhoW << shL)(16, 0))
    val x = norm - 65536.U
    val idx = x(15, 9)
    val rem = x(8, 0)
    val idx8 = Cat(0.U(1.W), idx)
    val base = log2Q16Table(idx8)
    val diff = log2Q16Table((idx8 + 1.U)(7, 0)) - base
    val prod = diff.pad(27) * rem.pad(27)
    val fracRaw = base.pad(18) + ((prod + 256.U) >> 9)
    val frac = Mux(fracRaw > 65535.U, 65535.U, fracRaw)(15, 0)
    val exp: SInt = msb.pad(6).asSInt - 16.S(6.W)
    val expShifted: SInt = (exp.pad(38) << 16)(37, 0).asSInt
    val res: SInt = (expShifted + frac.pad(38).asSInt)(37, 0).asSInt
    val negInf: SInt = (-128.S(38.W) << 16)(37, 0).asSInt
    Mux(rhoW === 0.U, negInf, res)
  }

  val gradA: UInt = scaledDeriv(reqReg.dxu(nextLane(4, 0)), texWidth)
  val gradB: UInt = scaledDeriv(reqReg.dxv(nextLane(4, 0)), texHeight)
  val gradC: UInt = scaledDeriv(reqReg.dyu(nextLane(4, 0)), texWidth)
  val gradD: UInt = scaledDeriv(reqReg.dyv(nextLane(4, 0)), texHeight)
  // G6.6p: the non-anisotropic 3D LOD also includes the W derivative
  // footprint (scaled by depth) on volume descriptors.
  val gradE: UInt = Mux(texVolume, scaledDeriv(reqReg.dxw(nextLane(4, 0)),
    texDepth), 0.U)
  val gradF: UInt = Mux(texVolume, scaledDeriv(reqReg.dyw(nextLane(4, 0)),
    texDepth), 0.U)
  val gradRhoOld: UInt = Seq(gradA, gradB, gradC, gradD, gradE, gradF)
    .reduce((a: UInt, b: UInt) => Mux(a > b, a, b))
  val signedA: SInt = scaledDerivS(reqReg.dxu(nextLane(4, 0)), texWidth)
  val signedB: SInt = scaledDerivS(reqReg.dxv(nextLane(4, 0)), texHeight)
  val signedC: SInt = scaledDerivS(reqReg.dyu(nextLane(4, 0)), texWidth)
  val signedD: SInt = scaledDerivS(reqReg.dyv(nextLane(4, 0)), texHeight)
  val signedE: SInt = scaledDerivS(reqReg.dxw(nextLane(4, 0)), texDepth)
  val signedF: SInt = scaledDerivS(reqReg.dyw(nextLane(4, 0)), texDepth)
  val (ellTaps, ellCos, ellSin, ellMinor, ellMajor) =
    ellipseContract(signedA, signedB, signedC, signedD, texAniso)
  val ellipseOn: Bool = reqReg.grad && texAniso > 1.U
  // G6.6p bounded 3D/volume split (shared exact contract in backend.hpp
  // texture_aniso_volume): W footprint length max(|ddx_w*depth|,
  // |ddy_w*depth|); tap tiers from the in-plane minor length; total sub-sample
  // budget 4 linear / 8 nearest, applied to uvTaps*wTaps.
  val absE: UInt = Mux(signedE < 0.S, (-signedE).asUInt, signedE.asUInt)
  val absF: UInt = Mux(signedF < 0.S, (-signedF).asUInt, signedF.asUInt)
  val wFootLen: UInt = Mux(absE > absF, absE, absF)
  val wFoot40 = wFootLen.pad(40)
  val min40 = ellMinor.pad(40)
  val minX1 = (min40 << 1)(39, 0)
  val minX2 = (min40 << 2)(39, 0)
  val minX3 = (min40 << 3)(39, 0)
  val wDesired: UInt = Mux(texAniso <= 1.U || wFootLen === 0.U, 1.U(4.W),
    Mux(ellMinor === 0.U, texAniso,
      Mux(texAniso >= 8.U && wFoot40 >= minX3, 8.U(4.W),
        Mux(texAniso >= 4.U && wFoot40 >= minX2, 4.U(4.W),
          Mux(texAniso >= 2.U && wFoot40 >= minX1, 2.U(4.W), 1.U(4.W))))))
  val volBudget: UInt = Mux(texFilter === 1.U, 4.U(4.W), 8.U(4.W))
  val wKeepVol: UInt = Mux(wDesired > volBudget, volBudget, wDesired)
  val maxUvVol: UInt = Mux(texFilter === 1.U,
    Mux(wKeepVol >= 4.U, 1.U(4.W),
      Mux(wKeepVol === 2.U, 2.U(4.W), 4.U(4.W))),
    Mux(wKeepVol >= 8.U, 1.U(4.W),
      Mux(wKeepVol >= 4.U, 2.U(4.W),
        Mux(wKeepVol === 2.U, 4.U(4.W), 8.U(4.W)))))
  val uvKeepVol: UInt = Mux(ellTaps > maxUvVol, maxUvVol, ellTaps)
  val fixedVolUv: UInt = Mux(texAniso > volBudget, volBudget, texAniso)
  val effUVTaps: UInt = Mux(!reqReg.grad,
    Mux(texVolume, fixedVolUv, texAniso),
    Mux(texAniso <= 1.U, 1.U(4.W),
      Mux(texVolume, uvKeepVol, ellTaps)))
  val effWTaps: UInt = Mux(!reqReg.grad || texAniso <= 1.U, 1.U(4.W),
    Mux(texVolume, wKeepVol, 1.U(4.W)))
  val volSubsRaw: UInt = effUVTaps * effWTaps
  val effTaps: UInt = Mux(texVolume, volSubsRaw(3, 0), effUVTaps)
  val effCos: SInt = Mux(ellipseOn, ellCos, 65536.S(18.W))
  val effSin: SInt = Mux(ellipseOn, ellSin, 0.S(18.W))
  val volMinor: UInt = Mux(wFootLen =/= 0.U &&
    wFootLen < ellMinor, wFootLen, ellMinor)
  val gradRho: UInt = Mux(texAniso > 1.U,
    Mux(texVolume, volMinor, ellMinor), gradRhoOld)

  def absSInt(v: SInt): UInt =
    Mux(v < 0.S, (-v).asUInt, v.asUInt)
  val maxSignedAbs: UInt = {
    val base = Seq(signedA, signedB, signedC, signedD)
      .map(absSInt).reduce((a: UInt, b: UInt) => Mux(a > b, a, b))
    val wmax = Mux(absE > absF, absE, absF)
    Mux(texVolume && wmax > base, wmax, base)
  }
  val lodBitsN: UInt = Mux(reqReg.txl, reqReg.lod(nextLane(4, 0)), 0.U(32.W))
  val txlFinite = lodBitsN(30, 23) =/= 255.U
  val txlEff = Mux(txlFinite, lodBitsN, 0.U(32.W))
  val laneMagnify: Bool = Mux(reqReg.grad,
    Mux(texAniso > 1.U, maxSignedAbs <= 65536.U, gradRhoOld <= 65536.U),
    Mux(reqReg.txl,
      Mux(txlFinite, txlEff(31) === 1.U || txlEff(30, 0) === 0.U, true.B),
      true.B))
  val laneLinear: Bool = Mux(laneMagnify, texFilterMag, texFilter)
  val effTapsFinal: UInt = Mux(laneMagnify, 1.U(4.W), effTaps)
  val effUVTapsFinal: UInt = Mux(laneMagnify, 1.U(4.W), effUVTaps)
  val effWTapsFinal: UInt = Mux(laneMagnify, 1.U(4.W), effWTaps)
  val ellipseOnFinal: Bool = ellipseOn && !laneMagnify
  val effCosFinal: SInt = Mux(ellipseOnFinal, ellCos, 65536.S(18.W))
  val effSinFinal: SInt = Mux(ellipseOnFinal, ellSin, 0.S(18.W))
  val lodRaw: SInt = Mux(reqReg.grad, lodFromRho(gradRho),
    FloatToQ16.lod(lodBitsN).pad(38).asSInt)
  val shaderBiasQ16: SInt = FloatToQ16.biasQ16(
    reqReg.bias(nextLane(4, 0)))
  val lodBiasQ16: SInt = (texLodBias.pad(38).asSInt << 12).asSInt
  val lodSum: SInt = lodRaw.pad(38) + shaderBiasQ16.pad(38) +
    lodBiasQ16
  val maxLodU: UInt = (texMips - 1.U) << 16
  val maxMipU: UInt = texMips - 1.U
  val minLodQU: UInt = Mux((texMinLodQ8 << 8) > maxLodU, maxLodU,
    texMinLodQ8 << 8)
  val maxLodQU: UInt = Mux((texMaxLodQ8 << 8) > maxLodU, maxLodU,
    texMaxLodQ8 << 8)
  val clampLo: UInt = Mux(minLodQU > maxLodQU, maxLodQU, minLodQU)
  val clampHi: UInt = maxLodQU
  val lodQ: UInt = Mux(lodSum < clampLo.pad(38).asSInt, clampLo,
    Mux(lodSum > clampHi.pad(38).asSInt, clampHi, lodSum.asUInt))
  val mipA: UInt = lodQ(19, 16)
  val mipB: UInt = Mux(mipA === maxMipU, maxMipU, mipA + 1.U)
  val nearestMip: UInt = Mux(lodQ + 0x8000.U > maxLodU, maxMipU,
    ((lodQ + 0x8000.U) >> 16)(3, 0))
  val isTri: Bool = texTrilinear && !reqReg.tld && texMips > 1.U
  val selA: UInt = Mux(isTri, mipA, nearestMip)
  val selB: UInt = Mux(isTri, mipB, nearestMip)
  val mipFracUse: UInt = Mux(isTri && mipA =/= mipB, lodQ(15, 0), 0.U(16.W))

  // G6.6j array layer selection.  TLD carries a signed integer layer index;
  // normalized sampling converts the F32 layer coordinate with the exact
  // floor(x+0.5) contract.  Out-of-range layers deterministically fault code 3
  // (Vulkan leaves this undefined/robust).  Non-array descriptors ignore the
  // operand and always select layer 0.
  //
  // G6.6k cube mapping: direction components (u,v,z) are converted with the
  // exact texture_dir_magnitude/cube_map contract shared with the emulator,
  // RefBackend and TMU testbench.  The face layer is face + cubeIndex*6 for
  // cube arrays (cubeIndex rounded with floor(x+0.5) against layerCount/6) or
  // just face for a single cube.  The derived S/T Q16.16 coordinates feed the
  // existing nearest/bilinear/trilinear/anisotropy tap loop face-locally.
  val layerBits = reqReg.layer(nextLane(4, 0))
  val uBitsLane = reqReg.u(nextLane(4, 0))
  val vBitsLane = reqReg.v(nextLane(4, 0))
  val zBitsLane = reqReg.z(nextLane(4, 0))
  val cubeMx = FloatToQ16.magnitude(uBitsLane)(22, 0)
  val cubeMy = FloatToQ16.magnitude(vBitsLane)(22, 0)
  val cubeMz = FloatToQ16.magnitude(zBitsLane)(22, 0)
  val cubeNx = uBitsLane(31) === 1.U
  val cubeNy = vBitsLane(31) === 1.U
  val cubeNz = zBitsLane(31) === 1.U
  val cubeMajorX = cubeMx >= cubeMy && cubeMx >= cubeMz
  val cubeMajorY = !cubeMajorX && cubeMy >= cubeMz
  val cubeValid = (cubeMx | cubeMy | cubeMz) =/= 0.U
  val cubeFace = Mux(cubeMajorX, Mux(cubeNx, 1.U(3.W), 0.U(3.W)),
    Mux(cubeMajorY, Mux(cubeNy, 3.U(3.W), 2.U(3.W)),
      Mux(cubeNz, 5.U(3.W), 4.U(3.W))))
  val cubeMa = Mux(cubeMajorX, cubeMx, Mux(cubeMajorY, cubeMy, cubeMz))
  val cubeScMag = Mux(cubeMajorX, cubeMz, cubeMx)
  val cubeTcMag = Mux(cubeMajorX, cubeMy, Mux(cubeMajorY, cubeMz, cubeMy))
  val cubeScNeg = Mux(cubeMajorX, cubeNz =/= !cubeNx,
    Mux(cubeMajorY, cubeNx, cubeNx =/= cubeNz))
  val cubeTcNeg = Mux(cubeMajorX, !cubeNy,
    Mux(cubeMajorY, cubeNz =/= cubeNy, !cubeNy))
  val cubeDen = Mux(cubeMa === 0.U, 1.U(23.W), cubeMa).pad(40)
  def cubeAxisQ(mag: UInt, neg: Bool): UInt = {
    val ma24 = cubeMa.pad(24)
    val m24 = mag.pad(24)
    val sum = Mux(neg, ma24 - m24, ma24 + m24)
    val num = Cat(sum, 0.U(15.W)).pad(40)
    (num / cubeDen)(16, 0)
  }
  val cubeQu = cubeAxisQ(cubeScMag, cubeScNeg)
  val cubeQv = cubeAxisQ(cubeTcMag, cubeTcNeg)
  // Bounded cube TLD gather tap (OpImageGather): x0/y0 are the face-local
  // linear-gather footprint origin floor((s_q16*size - 32768)/65536); the
  // selector in ra+2 (reqReg.lod, unused on TLD) chooses R/G/B/A.  The
  // existing mapCubeTap in the tap loop maps the resulting out-of-face
  // coordinates seamlessly across faces within the same cube.
  val cubeTapBits = reqReg.lod(nextLane(4, 0))
  val cubeTapValid = cubeTapBits <= 3.U
  val cubeTapSel = cubeTapBits(1, 0)
  // Bounded cube/cube-array integer texel fetch uses selector 4 in ra+2:
  // ra+0/1 = signed i32 (u,v), ra+6 = signed i32 flattened face/layer
  // (0..5 single cube, 0..6*N-1 cube array).  The legacy gather selector
  // range 0..3 and all existing cube sampling encodings are unchanged.
  val cubeTexelMode = reqReg.tld && texCube && cubeTapBits === 4.U
  val cubeTexelLayerS = zBitsLane.asSInt
  val cubeTexelLayerValid = cubeTexelLayerS >= 0.S &&
    cubeTexelLayerS < texLayerCount.pad(33).asSInt
  // TLD explicit integer mip level (OpImageFetch Lod): imm18 bit 5 + GPR
  // index is already carried per lane in reqReg.bias (the TEX implicit-LOD
  // shader bias slot).  TLD interprets those 32 bits as a signed i32 Lod;
  // absent imm18 reads zero (legacy mip-0 behavior).  Out-of-range levels
  // fault code 3; the selected level supplies the fetch address and bounds.
  val tldLodBits = reqReg.bias(nextLane(4, 0)).asSInt
  val tldLodValid = tldLodBits >= 0.S &&
    tldLodBits < texMips.pad(33).asSInt
  val tldLevel = Mux(tldLodValid, tldLodBits(3, 0), 0.U(4.W))
  val tldW = mipW(tldLevel)
  val tldH = mipH(tldLevel)
  val tldD = mipD(tldLevel)
  val cubeQuS = cubeQu.pad(20).asSInt
  val cubeQvS = cubeQv.pad(20).asSInt
  val cubeSx = (cubeQuS * tldW.pad(20).asSInt).pad(52)
  val cubeSy = (cubeQvS * tldH.pad(20).asSInt).pad(52)
  val cubeFx0 = (cubeSx - 32768.S(52.W)) >> 16
  val cubeFy0 = (cubeSy - 32768.S(52.W)) >> 16
  val cubeTapDx = Mux(cubeTapSel === 1.U || cubeTapSel === 2.U, 1.S(52.W),
    0.S(52.W))
  val cubeTapDy = Mux(cubeTapSel === 0.U || cubeTapSel === 1.U, 1.S(52.W),
    0.S(52.W))
  val cubeTapX = (cubeFx0 + cubeTapDx).asUInt(31, 0)
  val cubeTapY = (cubeFy0 + cubeTapDy).asUInt(31, 0)
  val cubeCount = texLayerCount / 6.U
  val tldCubeIndexS = layerBits.asSInt
  val tldCubeIndexValid = tldCubeIndexS >= 0.S &&
    tldCubeIndexS < cubeCount.pad(33).asSInt
  val layerLimit = Mux(texCube, cubeCount, texLayerCount)
  val (fLayerValid, fLayerVal) =
    FloatToLayer.select(layerBits, layerLimit)
  val tldLayerS = layerBits.asSInt
  val tldLayerValid = tldLayerS >= 0.S &&
    tldLayerS < texLayerCount.pad(33).asSInt
  val rawLayerValid = Mux(texVolume, true.B,
    Mux(texCube,
      Mux(reqReg.tld,
        Mux(cubeTexelMode, cubeTexelLayerValid,
          Mux(texArrayed, tldCubeIndexValid, true.B)),
        Mux(texArrayed, fLayerValid, true.B)),
      Mux(texArrayed, Mux(reqReg.tld, tldLayerValid, fLayerValid), true.B)))
  val rawLayerSel = Mux(texVolume, 0.U(16.W),
    Mux(texCube,
      Mux(reqReg.tld,
        Mux(cubeTexelMode, zBitsLane(15, 0),
          cubeFace.pad(16) +
            Mux(texArrayed, (tldCubeIndexS(15, 0) * 6.U)(15, 0), 0.U(16.W))),
        Mux(texArrayed,
          cubeFace.pad(16) + (fLayerVal * 6.U)(15, 0), cubeFace.pad(16))),
      Mux(texArrayed,
        Mux(reqReg.tld, tldLayerS(15, 0), fLayerVal), 0.U(16.W))))

  // Q16 coordinates for the current lane.  The destination `rd..rd+3` is not
  // used here; TEX/TLD read (u,v) from ra/ra+1.  For volume descriptors the
  // ra+7 operand is the W coordinate (normalized F32 or signed TLD z).
  val tldX = uBitsLane.asSInt
  val tldY = vBitsLane.asSInt
  val tldZ = layerBits.asSInt
  val tldOob = tldX < 0.S || tldY < 0.S ||
    tldX >= tldW.pad(33).asSInt || tldY >= tldH.pad(33).asSInt ||
    (texVolume && (tldZ < 0.S || tldZ >= tldD.pad(33).asSInt))
  val msSampleS = layerBits.asSInt
  val msSampleValid = msSampleS >= 0.S &&
    msSampleS < texSamples.pad(33).asSInt

  val nearest = !laneLinear
  val bilinear = laneLinear && !reqReg.tld

  // The tap loop covers `effTaps` sub-samples, each one nearest or four
  // bilinear taps (max 4 * 4 = 16).  `effTaps` is per-lane for TEX.GRAD and
  // the descriptor maximum for TEX/TXL.
  val tapsPerSample = Mux(reqReg.tld || nearest, 1.U(4.W),
    Mux(texVolume, 8.U(4.W), 4.U(4.W)))
  val tapCountNext: UInt = (tapsPerSample * effTapsFinal)(5, 0)

  def blockCoord(x: UInt, isY: Boolean): (UInt, UInt) = {
    val blockDim = if (isY) texBlockH else texBlockW
    (blockDimQuot(x, blockDim), blockDimRem(x, blockDim))
  }

  val rawTapX = tapX(tapIdx)
  val rawTapY = tapY(tapIdx)
  val (mappedFace, mappedX, mappedY) =
    mapCubeTap(rawTapX.asSInt, rawTapY.asSInt, laneCubeFace, curW)
  val cubeGatherTap = texCube && !laneCubeTexel && !texNonSeamlessCube
  val tapMapFace = Mux(cubeGatherTap, mappedFace, laneCubeFace)
  val tapMapX = Mux(cubeGatherTap, mappedX, rawTapX)
  val tapMapY = Mux(cubeGatherTap, mappedY, rawTapY)
  val curTapX = Mux(texCube, tapMapX, rawTapX)
  val curTapY = Mux(texCube, tapMapY, rawTapY)
  val curTapZ = tapZ(tapIdx)
  val curTapLayer = laneCubeBase + tapMapFace.pad(16)
  val curTapIsChroma = texYcbcr && (tapIdx >= 4.U)
  val curTapIsCr = texYcbcr && texYcbcr3Plane && (tapIdx >= 8.U)
  val curTapIsCb = texYcbcr && (tapIdx >= 4.U) && !curTapIsCr
  val ycbcrTapPlaneOff = Mux(curTapIsChroma,
    Mux(curTapIsCr, texYcbcrPlane2Off, texYcbcrPlane1Off), 0.U(64.W))
  val curTapBase = Mux(texCube, mipBaseFor(curLevel, curTapLayer),
    Mux(texYcbcr, (curBase.pad(64) + ycbcrTapPlaneOff)(addrBits - 1, 0),
      curBase))
  val curTapBase64 =
    if (c.textureMmu)
      Some(Mux(texCube, mipBaseFor64(curLevel, curTapLayer),
        Mux(texYcbcr, (curBase64.get + ycbcrTapPlaneOff)(63, 0),
          curBase64.get)))
    else None
  val curTapBpp = Mux(texYcbcr,
    Mux(curTapIsChroma,
      Mux(texYcbcr3Plane, texYcbcrBps.pad(5),
        Mux(texYcbcrBps === 1.U, 2.U(5.W), 4.U(5.W))),
      texYcbcrBps.pad(5)), texBpp)
  val ycbcrChromaW = Mux(texYcbcrXSub, (texWidth >> 1).pad(32), texWidth)
  val ycbcrChromaGeoPitch = Mux(texYcbcr3Plane, ycbcrChromaW,
    (ycbcrChromaW << 1)(31, 0))
  val ycbcrChromaPitch = Mux(texYcbcrPacked, texRowPitch,
    Mux(texYcbcrBps === 2.U,
      (ycbcrChromaGeoPitch << 1)(31, 0), ycbcrChromaGeoPitch))
  val curTapPitch = Mux(texYcbcr && curTapIsChroma,
    ycbcrChromaPitch, curPitch)

  def msCol(x: UInt): UInt = {
    // Multisampled pixels store N samples contiguously per pixel:
    // byte offset = (x * samples + sample) * bpp within the row.
    val idx = ((x.pad(32) * texSamples.pad(32))(31, 0) +
      laneMsSample.pad(32))(31, 0)
    (idx * curTapBpp.pad(32))(31, 0)
  }
  val ycbcrPackedBlockBytes =
    Mux(texYcbcrBps === 1.U, 4.U(32.W), 8.U(32.W))
  def ycbcrPackedCol(x: UInt): UInt = {
    val blockBase = ((x >> 1).pad(32) * ycbcrPackedBlockBytes.pad(32))(31, 0)
    val yWordIdx = Mux(texYcbcrPackedB, 1.U(2.W), 0.U(2.W)) +
      Mux(x(0), 2.U(2.W), 0.U(2.W))
    val yOff = (yWordIdx.pad(32) * texYcbcrBps.pad(32))(31, 0)
    val chromaCol = (x.pad(32) * ycbcrPackedBlockBytes.pad(32))(31, 0)
    Mux(curTapIsChroma, chromaCol, blockBase + yOff)
  }
  def texelAddress(x: UInt, y: UInt, z: UInt): UInt = {
    val (bx, lx) = blockCoord(x, isY = false)
    val (by, ly) = blockCoord(y, isY = true)
    val row = Mux(texCompressed, by, y)
    val col = Mux(texYcbcrPacked, ycbcrPackedCol(x),
      Mux(texCompressed,
        (bx.pad(32) * texBlockBytes.pad(32))(31, 0),
        Mux(texMs, msCol(x), (x.pad(32) * curTapBpp.pad(32))(31, 0))))
    val zOff = Mux(texVolume, z.pad(64) * curSlice, 0.U(64.W))
    val wide = curTapBase.pad(64) + zOff +
      row.pad(64) * curTapPitch.pad(64) + col.pad(64)
    wide(addrBits - 1, 0)
  }

  val curTapAddr = texelAddress(curTapX, curTapY, curTapZ)
  def texelAddress64(x: UInt, y: UInt, z: UInt): UInt = {
    val (bx, _lx) = blockCoord(x, isY = false)
    val (by, _ly) = blockCoord(y, isY = true)
    val row = Mux(texCompressed, by, y)
    val col = Mux(texYcbcrPacked, ycbcrPackedCol(x),
      Mux(texCompressed,
        (bx.pad(32) * texBlockBytes.pad(32))(31, 0),
        Mux(texMs, msCol(x), (x.pad(32) * curTapBpp.pad(32))(31, 0))))
    val zOff = Mux(texVolume, z.pad(64) * curSlice, 0.U(64.W))
    val wide = curTapBase64.get + zOff +
      row.pad(64) * curTapPitch.pad(64) + col.pad(64)
    wide(63, 0)
  }
  val curTapAddr64 =
    if (c.textureMmu) Some(texelAddress64(curTapX, curTapY, curTapZ))
    else None
  val curBlockXbd = blockCoord(curTapX, isY = false)
  val curBlockYbd = blockCoord(curTapY, isY = true)
  val curLocalX = Mux(texAstc, curBlockXbd._2.pad(4),
    Mux(texCompressed, curTapX(1, 0).pad(4), 0.U(4.W)))
  val curLocalY = Mux(texAstc, curBlockYbd._2.pad(4),
    Mux(texCompressed, curTapY(1, 0).pad(4), 0.U(4.W)))
  val curTexel = Cat(curTapY(1, 0), curTapX(1, 0))

  val cacheWord = (cacheRespLine >>
    (curTapAddr(5, 2) * 32.U))(31, 0)

  /** Raw single-channel depth value: R8 (1 byte), R16/D16 (2 bytes) or
    * D32 (one 32-bit word) selected from the fetched 64-byte line. */
  def depthRawLine(line: UInt): UInt = MuxLookup(texBpp, cacheWordOf(line))(Seq(
    1.U -> (line >> (curTapAddr(5, 0) * 8.U))(7, 0).pad(32),
    2.U -> (line >> (curTapAddr(5, 1) * 16.U))(15, 0).pad(32)))

  def cacheWordOf(line: UInt): UInt =
    (line >> (curTapAddr(5, 2) * 32.U))(31, 0)

  /** Decode the bounded depth/stencil input-attachment TLD result from the
    * fetched 64-byte cache line.  Stencil aspects return the raw 8-bit value
    * in R with A=1 as an integer texel; depth aspects return the normalized
    * F32 depth in R with G=B=0 and A=1.0, matching the RefBackend contract. */
  def inputDepthStencilLine(line: UInt):
      (UInt, UInt, UInt, UInt) = {
    val word = cacheWordOf(line)
    val nextWordIdx = curTapAddr(5, 2).pad(5) + 1.U
    val nextWord = (line >> (nextWordIdx * 32.U))(31, 0)
    val half = (word >> (curTapAddr(1) * 16.U))(15, 0)
    val byteSel = (word >> (curTapAddr(1, 0) * 8.U))(7, 0)
    val d16 = rawUnormToF32(half, 16)
    val d24 = rawUnormToF32(word(23, 0), 24)
    val r = MuxLookup(texFormat, 0.U(32.W))(Seq(
      120.U -> d16,
      121.U -> word,
      122.U -> d24,
      123.U -> Cat(0.U(24.W), byteSel),
      124.U -> d24,
      125.U -> Cat(0.U(24.W), word(31, 24)),
      126.U -> word,
      127.U -> Cat(0.U(24.W), nextWord(7, 0))))
    val a = Mux(texInputStencil, 1.U(32.W), "h3f800000".U(32.W))
    (r, 0.U(32.W), 0.U(32.W), a)
  }

  def laneRef(lane5: UInt): UInt =
    Mux(reqReg.grad && texCube && texCompare, reqReg.drefRc(lane5),
      reqReg.dref(lane5))

  /** Channels for one fetched tap: compare results become 0/255 in RGBA.
    * YCbCr taps store luma in G (taps 0..3); 2-plane chroma taps 4..7 fetch
    * interleaved Cb/Cr pairs into B/R, while 3-plane Cb taps 4..7 store the
    * plane-1 byte in B and Cr taps 8..11 store the plane-2 byte in R. */
  def ycbcrByte(line: UInt): UInt =
    (line >> (curTapAddr(5, 0) * 8.U))(7, 0)
  def ycbcrLumaByte(line: UInt): UInt = ycbcrByte(line)
  def ycbcrChromaPair(line: UInt): UInt =
    (line >> (curTapAddr(5, 1) * 16.U))(15, 0)
  def ycbcrSampleWord(line: UInt): UInt = Mux(texYcbcrBits === 8.U,
    (line >> (curTapAddr(5, 0) * 8.U))(7, 0).pad(16),
    (line >> (curTapAddr(5, 1) * 16.U))(15, 0))
  def ycbcrDecode(raw: UInt): UInt = {
    val wide = raw.pad(16)
    val shifted = Mux(texYcbcrBits === 10.U, (wide >> 6).pad(16),
      Mux(texYcbcrBits === 12.U, (wide >> 4).pad(16), wide))
    (shifted & texYcbcrMask)(15, 0)
  }
  def ycbcrChromaPair8(line: UInt): UInt =
    (line >> (curTapAddr(5, 1) * 16.U))(15, 0)
  def ycbcrChromaPair32(line: UInt): UInt =
    (line >> (curTapAddr(5, 2) * 32.U))(31, 0)
  def ycbcrCbWord(line: UInt): UInt = Mux(texYcbcrBits === 8.U,
    ycbcrChromaPair8(line)(7, 0).pad(16),
    ycbcrChromaPair32(line)(15, 0))
  def ycbcrCrWord(line: UInt): UInt = Mux(texYcbcrBits === 8.U,
    ycbcrChromaPair8(line)(15, 8).pad(16),
    ycbcrChromaPair32(line)(31, 16))
  def ycbcrTapY16(line: UInt): UInt =
    Mux(curTapIsChroma, 0.U(16.W),
      ycbcrDecode(ycbcrSampleWord(line)))
  def ycbcrPackedBlockWord(line: UInt, wordIdx: UInt): UInt = {
    // curTapAddr points at the start of the 2x1 packed block.  The extracted
    // sample word offset within the 64-byte fetched line is blockBase +
    // wordIdx * bytesPerSample; base/row pitch keep blocks line-contained.
    val wordOff = (wordIdx * texYcbcrBps).pad(6)(5, 0)
    val byteOff = (curTapAddr(5, 0).pad(6) + wordOff)(5, 0)
    val bitShift = Cat(byteOff, 0.U(3.W))
    Mux(texYcbcrBits === 8.U,
      (line >> bitShift)(7, 0).pad(16),
      (line >> bitShift)(15, 0))
  }
  def ycbcrPackedWordIndex(isCr: Boolean): UInt = {
    val cbIdx = Mux(texYcbcrPackedB, 0.U(2.W), 1.U(2.W))
    val crIdx = Mux(texYcbcrPackedB, 2.U(2.W), 3.U(2.W))
    if (isCr) crIdx else cbIdx
  }
  def ycbcrTapCb16(line: UInt): UInt =
    Mux(curTapIsChroma,
      Mux(texYcbcrPacked,
        ycbcrDecode(ycbcrPackedBlockWord(
          line, ycbcrPackedWordIndex(false))),
        Mux(texYcbcr3Plane,
          Mux(curTapIsCb, ycbcrDecode(ycbcrSampleWord(line)), 0.U(16.W)),
          ycbcrDecode(ycbcrCbWord(line)))),
      0.U(16.W))
  def ycbcrTapCr16(line: UInt): UInt =
    Mux(curTapIsChroma,
      Mux(texYcbcrPacked,
        ycbcrDecode(ycbcrPackedBlockWord(
          line, ycbcrPackedWordIndex(true))),
        Mux(texYcbcr3Plane,
          Mux(curTapIsCr, ycbcrDecode(ycbcrSampleWord(line)), 0.U(16.W)),
          ycbcrDecode(ycbcrCrWord(line)))),
      0.U(16.W))
  def loadYcbcrTap(line: UInt): Unit = {
    ycY(tapIdx) := ycbcrTapY16(line)
    ycCb(tapIdx) := ycbcrTapCb16(line)
    ycCr(tapIdx) := ycbcrTapCr16(line)
  }
  /** One 16-bit little-endian packed texel at the current tap address
    * (2-byte aligned, so it never straddles the containing 32-bit word). */
  def magic4444Half(line: UInt): UInt = {
    val word = cacheWordOf(line)
    (word >> (curTapAddr(1) * 16.U))(15, 0)
  }
  def expandNibble(n: UInt): UInt = {
    val p = n(3, 0) * 17.U
    p(7, 0)
  }
  def magic4444R(line: UInt): UInt = {
    val h = magic4444Half(line)
    expandNibble(Mux(texMagic4444 === 1.U, h(11, 8), h(3, 0)))
  }
  def magic4444G(line: UInt): UInt =
    expandNibble(magic4444Half(line)(7, 4))
  def magic4444B(line: UInt): UInt = {
    val h = magic4444Half(line)
    expandNibble(Mux(texMagic4444 === 1.U, h(3, 0), h(11, 8)))
  }
  def magic4444A(line: UInt): UInt =
    expandNibble(magic4444Half(line)(15, 12))
  def tapR(line: UInt, hr: UInt): UInt =
    Mux(texMagic4444 =/= 0.U, magic4444R(line),
      Mux(texYcbcr,
        Mux(texYcbcr3Plane,
          Mux(curTapIsCr, ycbcrByte(line), 0.U(8.W)),
          Mux(curTapIsChroma, ycbcrChromaPair(line)(15, 8), 0.U(8.W))),
        Mux(texCompare,
          compareBits(depthRawLine(line), laneRef(laneCur(4, 0))),
          Mux(texFormat === 12.U, ycbcrByte(line),
            Mux(texCompressed, hr, cacheWordOf(line)(7, 0))))))
  def tapG(line: UInt, hg: UInt): UInt =
    Mux(texMagic4444 =/= 0.U, magic4444G(line),
      Mux(texYcbcr,
        Mux(curTapIsChroma, 0.U(8.W), ycbcrLumaByte(line)),
        Mux(texCompare, tapR(line, 0.U(8.W)),
          Mux(texFormat === 12.U, 0.U(8.W),
            Mux(texCompressed, hg, cacheWordOf(line)(15, 8))))))
  def tapB(line: UInt, hb: UInt): UInt =
    Mux(texMagic4444 =/= 0.U, magic4444B(line),
      Mux(texYcbcr,
        Mux(texYcbcr3Plane,
          Mux(curTapIsCb, ycbcrByte(line), 0.U(8.W)),
          Mux(curTapIsChroma, ycbcrChromaPair(line)(7, 0), 0.U(8.W))),
        Mux(texCompare, tapR(line, 0.U(8.W)),
          Mux(texFormat === 12.U, 0.U(8.W),
            Mux(texCompressed, hb, cacheWordOf(line)(23, 16))))))
  def tapA(line: UInt, ha: UInt): UInt =
    Mux(texMagic4444 =/= 0.U, magic4444A(line),
      Mux(texYcbcr, 255.U(8.W),
        Mux(texCompare, tapR(line, 0.U(8.W)),
          Mux(texFormat === 12.U, 255.U(8.W),
            Mux(texCompressed, ha, cacheWordOf(line)(31, 24))))))

  /** Raw depth value of the CLAMP_TO_BORDER colour for compare sampling. */
  def borderCompareRaw(): UInt = {
    val white = texBorderMode === 2.U
    Mux(texFormat === 15.U,
      Mux(white, "h3f800000".U(32.W), 0.U(32.W)),
      Mux(white, cmpMaxV, 0.U(32.W)))
  }

  /** One channel of the per-tap border colour as an 8-bit lane value. */
  def borderByte(channel: Int): UInt = {
    val bcmp = compareBits(borderCompareRaw(), laneRef(laneCur(4, 0)))
    val white = texBorderMode === 2.U
    val alphaOn = texBorderMode =/= 0.U
    val intCh = if (channel == 3) Mux(alphaOn, 1.U(8.W), 0.U(8.W))
                else Mux(white, 1.U(8.W), 0.U(8.W))
    val floatCh = if (channel == 3) Mux(alphaOn, 255.U(8.W), 0.U(8.W))
                  else Mux(white, 255.U(8.W), 0.U(8.W))
    Mux(texCompare, bcmp, Mux(texIsInt, intCh, floatCh))
  }

  /** Apply the VkImageView component mapping to final output words. */
  def swizzleOut(r0: UInt, g0: UInt, b0: UInt, a0: UInt):
      (UInt, UInt, UInt, UInt) = {
    val one = Mux(texIsInt, 1.U(32.W), "h3f800000".U(32.W))
    def pick(code: UInt, orig: UInt): UInt =
      MuxLookup(code, orig)(Seq(
        1.U -> 0.U(32.W), 2.U -> one,
        3.U -> r0, 4.U -> g0, 5.U -> b0, 6.U -> a0))
    (pick(texSwzR, r0), pick(texSwzG, g0),
     pick(texSwzB, b0), pick(texSwzA, a0))
  }

  /** Bounded additive generic-format decode (descriptor IDs 128..166):
    * extracts one 1/2/4/8/16-byte texel from the fetched 64-byte line,
    * decodes the fixed layout/numeric class to four 32-bit output words
    * (IEEE F32 bits for UNORM/SNORM/SFLOAT, raw extended words for
    * UINT/SINT), applies CLAMP_TO_BORDER and the VkImageView component
    * mapping. */
  def decodeGenericLine(line: UInt, addr: UInt):
      (UInt, UInt, UInt, UInt) = {
    val s = (line >> (addr(5, 0) * 8.U))(127, 0)
    def unormLut(raw: UInt, bits: Int): UInt = {
      val maxv = (1 << bits) - 1
      val tbl = VecInit((0 to maxv).map { i =>
        val f = (i.toDouble / maxv.toDouble).toFloat
        (java.lang.Float.floatToRawIntBits(f).toLong & 0xffffffffL).U(32.W)
      })
      tbl(raw(bits - 1, 0))
    }
    def u16(x: UInt): UInt = x(15, 0).pad(32)
    def sext8(x: UInt): UInt = Cat(Fill(24, x(7)), x(7, 0))
    def sext16(x: UInt): UInt = Cat(Fill(16, x(15)), x(15, 0))
    def h16(x: UInt): UInt = AstcDecode.halfToF32(x(15, 0))
    val z = 0.U(32.W)
    val oneF = "h3f800000".U(32.W)
    val oneI = 1.U(32.W)
    val isSnorm = texGenKind === 4.U
    /** Exact 16-bit UNORM/SNORM (kind 0/4) -> IEEE-754 binary32 bits.
      * SNORM clamps -32768 to -1.0 and divides by 32767; UNORM divides by
      * 65535.  RNE division matches RefBackend double->float and emu.py. */
    def norm16ToF32(raw: UInt): UInt = {
      val r = raw(15, 0)
      val sign = isSnorm && r(15)
      val negMag = (0.U(16.W) - r)(15, 0)
      val mag = Mux(sign, negMag, r)
      val denBits = Mux(isSnorm, 15.U(5.W), 16.U(5.W))
      val maxVal = Mux(isSnorm, 32767.U(32.W), 65535.U(32.W))
      val magW = mag.pad(32)
      val msb = Wire(UInt(5.W))
      msb := 0.U
      for (i <- 1 until 16) {
        when(magW(i)) { msb := i.U }
      }
      val sh = (23.U(6.W) + denBits.pad(6)) - msb.pad(6)
      val num = magW.pad(72) << sh
      val den = maxVal.pad(72)
      val q = num / den
      val rem = num % den
      val twice = rem(24, 0) << 1
      val denLow = den(24, 0).pad(26)
      val qR = q(24, 0)
      val roundUp = (twice > denLow) || ((twice === denLow) && qR(0))
      val qAdj = Mux(roundUp, (qR + 1.U)(24, 0), qR)
      val frac = qAdj(22, 0)
      val exp = (127.U(8.W) + msb.pad(8) - denBits.pad(8))(7, 0)
      val normal = Cat(0.U(1.W), exp, frac)
      val zero = magW === 0.U
      val one = magW >= maxVal
      val magF = Mux(zero, 0.U(32.W),
        Mux(one, "h3f800000".U(32.W), normal))
      Mux(sign, Cat(1.U(1.W), magF(30, 0)), magF)
    }
    val c8r = Mux(isSnorm, snorm8ToF32(s(7, 0)), u8ToF32(s(7, 0)))
    val c8g = Mux(isSnorm, snorm8ToF32(s(15, 8)), u8ToF32(s(15, 8)))
    val c8b = Mux(isSnorm, snorm8ToF32(s(23, 16)), u8ToF32(s(23, 16)))
    val c8a = Mux(isSnorm, snorm8ToF32(s(31, 24)), u8ToF32(s(31, 24)))
    val c16r = norm16ToF32(s(15, 0))
    val c16g = norm16ToF32(s(31, 16))
    val c16b = norm16ToF32(s(47, 32))
    val c16a = norm16ToF32(s(63, 48))
    /** Normalize sig * 2^P, where expField carries 127 + P already, into
      * IEEE-754 binary32 bits.  Zero sig yields +0.0. */
    def sigToF32(sig: UInt, sigBits: Int, expField: UInt): UInt = {
      val k = Wire(UInt(4.W))
      k := 0.U
      for (i <- 0 until sigBits) {
        when(sig(i)) { k := i.U }
      }
      val sh = 23.U(5.W) - k.pad(5)
      val frac =
        (((sig.pad(32) << sh)(31, 0)) & "h007fffff".U(32.W))(22, 0)
      val expAdj = (expField +& k.pad(8))(7, 0)
      val normal = Cat(0.U(1.W), expAdj, frac)
      Mux(sig === 0.U, 0.U(32.W), normal)
    }
    /** Unsigned packed float component (5-bit exp bias 15, mantBits mantissa)
      * matching format_info.cpp ufloat11_decode/ufloat10_decode exactly. */
    def ufloatToF32(raw: UInt, mantBits: Int, expBits: Int): UInt = {
      val expMax = (1 << expBits) - 1
      val exp = raw(mantBits + expBits - 1, mantBits)
      val mant = raw(mantBits - 1, 0)
      val sigBits = mantBits + 1
      val sig = Wire(UInt(sigBits.W))
      sig := Mux(exp === 0.U, mant.pad(sigBits), Cat(1.U(1.W), mant))
      val expBase = Mux(exp === 0.U,
        (127 - 14 - mantBits).U(8.W),
        ((112 - mantBits).U(8.W) + exp.pad(8))(7, 0))
      val norm = sigToF32(sig, sigBits, expBase)
      val special = Mux(mant === 0.U, "h7f800000".U(32.W),
        "h7fc00000".U(32.W))
      Mux(exp === expMax.U, special, norm)
    }
    /** E5B9G9R9 shared-exponent 9-bit mantissa component: mant*2^(exp-24),
      * matching format_info.cpp e5b9g9r9_component bit-for-bit. */
    def e5b9g9r9ToF32(mant: UInt, exp: UInt): UInt = {
      val expBase = (103.U(8.W) + exp.pad(8))(7, 0)
      sigToF32(mant, 9, expBase)
    }
    val w32 = s(31, 0)
    val b10R = ufloatToF32(w32(10, 0), 6, 5)
    val b10G = ufloatToF32(w32(21, 11), 6, 5)
    val b10B = ufloatToF32(w32(31, 22), 5, 5)
    val e5Exp = w32(31, 27)
    val e5R = e5b9g9r9ToF32(w32(8, 0), e5Exp)
    val e5G = e5b9g9r9ToF32(w32(17, 9), e5Exp)
    val e5B = e5b9g9r9ToF32(w32(26, 18), e5Exp)
    def fw(id: Int, r: UInt, g: UInt, b: UInt, a: UInt): (UInt, UInt) =
      id.U -> Cat(r, g, b, a)
    val packed = MuxLookup(texFormat, 0.U(128.W))(Seq(
      fw(128, unormLut(s(15, 11), 5), unormLut(s(10, 5), 6),
        unormLut(s(4, 0), 5), oneF),
      fw(129, unormLut(s(14, 10), 5), unormLut(s(9, 5), 5),
        unormLut(s(4, 0), 5), unormLut(s(15), 1)),
      fw(130, s(7, 0).pad(32), z, z, oneI),
      fw(131, sext8(s(7, 0)), z, z, oneI),
      fw(132, s(7, 0).pad(32), s(15, 8).pad(32), z, oneI),
      fw(133, sext8(s(7, 0)), sext8(s(15, 8)), z, oneI),
      fw(134, unormLut(s(9, 0), 10), unormLut(s(19, 10), 10),
        unormLut(s(29, 20), 10), unormLut(s(31, 30), 2)),
      fw(135, s(9, 0).pad(32), s(19, 10).pad(32),
        s(29, 20).pad(32), s(31, 30).pad(32)),
      fw(136, u16(s(15, 0)), z, z, oneI),
      fw(137, sext16(s(15, 0)), z, z, oneI),
      fw(138, h16(s(15, 0)), z, z, oneF),
      fw(139, u16(s(15, 0)), u16(s(31, 16)), z, oneI),
      fw(140, sext16(s(15, 0)), sext16(s(31, 16)), z, oneI),
      fw(141, h16(s(15, 0)), h16(s(31, 16)), z, oneF),
      fw(142, u16(s(15, 0)), u16(s(31, 16)), u16(s(47, 32)),
        u16(s(63, 48))),
      fw(143, sext16(s(15, 0)), sext16(s(31, 16)), sext16(s(47, 32)),
        sext16(s(63, 48))),
      fw(144, h16(s(15, 0)), h16(s(31, 16)), h16(s(47, 32)),
        h16(s(63, 48))),
      fw(145, s(31, 0), z, z, oneI),
      fw(146, s(31, 0), z, z, oneI),
      fw(147, s(31, 0), z, z, oneF),
      fw(148, s(31, 0), s(63, 32), z, oneI),
      fw(149, s(31, 0), s(63, 32), z, oneI),
      fw(150, s(31, 0), s(63, 32), z, oneF),
      fw(151, s(31, 0), s(63, 32), s(95, 64), s(127, 96)),
      fw(152, s(31, 0), s(63, 32), s(95, 64), s(127, 96)),
      fw(153, s(31, 0), s(63, 32), s(95, 64), s(127, 96)),
      fw(154, c8r, z, z, oneF),
      fw(155, c8r, c8g, z, oneF),
      fw(156, c8r, c8g, z, oneF),
      fw(157, c8r, c8g, c8b, c8a),
      fw(158, c16r, z, z, oneF),
      fw(159, c16r, z, z, oneF),
      fw(160, c16r, c16g, z, oneF),
      fw(161, c16r, c16g, z, oneF),
      fw(162, c16r, c16g, c16b, c16a),
      fw(163, c16r, c16g, c16b, c16a),
      fw(164, b10R, b10G, b10B, oneF),
      fw(165, e5R, e5G, e5B, oneF),
      fw(166,
        unormLut(s(15, 6), 10), unormLut(s(31, 22), 10),
        unormLut(s(47, 38), 10), unormLut(s(63, 54), 10))
    ))
    val isIntKind = texGenKind === 1.U || texGenKind === 2.U
    val borderOne = Mux(isIntKind, oneI, oneF)
    val borderZero = 0.U(32.W)
    val white = texBorderMode === 2.U
    val borderW = Mux(white, borderOne, borderZero)
    val borderA = Mux(white || texBorderMode === 1.U, borderOne, borderZero)
    val r0 = Mux(tapBorder(0), borderW, packed(127, 96))
    val g0 = Mux(tapBorder(0), borderW, packed(95, 64))
    val b0 = Mux(tapBorder(0), borderW, packed(63, 32))
    val a0 = Mux(tapBorder(0), borderA, packed(31, 0))
    swizzleOut(r0, g0, b0, a0)
  }

  // Bounded additive generic-format decode shared by the hit/miss states.
  val genDecodeLine = Mux(state === sGenAddr, cacheHitLine, cacheRespLine)
  val (genDecR, genDecG, genDecB, genDecA) =
    decodeGenericLine(genDecodeLine, curTapAddr)

  // Decode the current tap's block once (shared hit/response path).
  val decodeStateHit = state === sTapAddr || state === sTapCache
  val decodeLine = Mux(decodeStateHit, cacheHitLine, cacheRespLine)
  val (inputDecR, inputDecG, inputDecB, inputDecA) =
    inputDepthStencilLine(decodeLine)
  val decodeBlock16 = block16(decodeLine, curTapAddr)
  val decodeBlock8 = block8(decodeLine, curTapAddr)
  val (decR16, decG16, decB16, decA16, decBad) =
    decodeTap(decodeBlock16, decodeBlock8, curLocalX, curLocalY,
      texFormat, texSrgb)
  val decR = decR16(7, 0)
  val decG = decG16(7, 0)
  val decB = decB16(7, 0)
  val decA = decA16(7, 0)

  if (c.textureMmu) {
    io.mmuReq.get.valid := false.B
    io.mmuReq.get.bits := 0.U.asTypeOf(new TexMmuReq)
    io.mmuResp.get.ready := false.B
  }

  switch(state) {
    is(sIdle) {
      when(io.req.fire) {
        reqReg := io.req.bits
        laneMask := io.req.bits.laneMask
        laneCur := 0.U
        respMask := io.req.bits.laneMask
        respFault := false.B
        respFaultCode := 0.U
        respFaultLane := 0.U
        descAddr := io.req.bits.descAddr
        if (c.textureMmu) { texMmuMode.get := false.B }
        state := sDesc0
      }
    }
    is(sDesc0) {
      cacheReqValid := true.B
      cacheReqAddr := descAddr(addrBits - 1, 6) << 6
      cacheReqPolicy := reqReg.cachePolicy
      when(cacheReqReady) { state := sDescW0 }
    }
    is(sDescW0) {
      cacheRespReady := true.B
      when(cacheRespValid) {
        line0 := cacheRespLine
        state := sDesc1
      }
    }
    is(sDesc1) {
      cacheReqValid := true.B
      cacheReqAddr := (descAddr(addrBits - 1, 6) + 1.U) << 6
      cacheReqPolicy := reqReg.cachePolicy
      when(cacheReqReady) { state := sDescW1 }
    }
    is(sDescW1) {
      cacheRespReady := true.B
      when(cacheRespValid) {
        line1 := cacheRespLine
        state := sDecode
      }
    }
    is(sDecode) {
      // One 384-bit packed descriptor plus an optional 16-byte paging
      // extension (G6.6q.4b): the 64-byte record can straddle the two 64-byte
      // lines fetched above.  Build the dynamic shift once instead of
      // re-elaborating it for every field.
      val desc = (Cat(line1, line0) >> (descAddr(5, 0) * 8.U))(511, 0)
      val base = desc(63, 0)
      // G6.6q.4b descriptor-provided paging extension (bytes 48..63):
      //   ext0 [27:0] root PPN, [31:28] reserved zero
      //   ext1 [8:0] ASID, [16:9] VMID, [18:17] mode, [31:19] reserved zero
      //   ext2 magic 0x5445584d ("TEXM") when mode=1, else zero
      //   ext3 reserved zero
      // mode 0 keeps physical descriptor-computed fetching (all-zero ext),
      // mode 1 selects Sv39 guest-VA translation, modes 2/3 reject loudly.
      val ext0 = desc(415, 384)
      val ext1 = desc(447, 416)
      val ext2 = desc(479, 448)
      val ext3 = desc(511, 480)
      val extMode = ext1(18, 17)
      val extRoot = ext0(27, 0)
      val extAsid = ext1(8, 0)
      val extVmid = ext1(16, 9)
      val extAllZero = ext0 === 0.U && ext1 === 0.U &&
        ext2 === 0.U && ext3 === 0.U
      val extReservedBad = ext0(31, 28).orR || ext1(31, 19).orR ||
        ext3 =/= 0.U
      val extMagicOk = ext2 === "h5445584d".U
      val extOk: Bool =
        if (c.textureMmu)
          Mux(extMode === 0.U, extAllZero,
            Mux(extMode === 1.U,
              !extReservedBad && extMagicOk && io.mmuCtl.get.enable,
              false.B))
        else true.B
      val extBad: Bool = if (c.textureMmu) !extOk else false.B
      val width = desc(95, 64)
      val height = desc(127, 96)
      val rowPitch = desc(159, 128)
      val filter = desc(191, 160)
      val addressUWord = desc(223, 192)
      val wrapU = addressUWord(7, 0)
      val swizzleWord = addressUWord(27, 16)
      val swzR = swizzleWord(2, 0)
      val swzG = swizzleWord(5, 3)
      val swzB = swizzleWord(8, 6)
      val swzA = swizzleWord(11, 9)
      val swizzleBad = addressUWord(15, 8).orR ||
        addressUWord(31, 28).orR ||
        swzR > 6.U || swzG > 6.U || swzB > 6.U || swzA > 6.U
      val filterBad = (filter & ~"hffff0103".U(32.W)) =/= 0.U ||
        (!filter(8) && filter(1))
      val filterSplit = filter(8)
      val minLinear = filter(0)
      val magLinear = Mux(filterSplit, filter(1), filter(0))
      val anyLinear = minLinear || magLinear
      val minLodFrac = filter(23, 16)
      val maxLodFrac = filter(31, 24)
      val wrapV = desc(255, 224)
      val format = desc(287, 256)
      // VK_EXT_4444_formats VkFormat payloads use the large Vulkan-magic
      // encoding (TEXTURE_FORMAT_VULKAN_MAGIC_LARGE | VkFormat):
      // VK_FORMAT_A4R4G4B4_UNORM_PACK16 = 1000340000 (0x3b9ffa20),
      // VK_FORMAT_A4B4G4R4_UNORM_PACK16 = 1000340001 (0x3b9ffa21).
      val isMagicA4R4G4B4 = format === "hbb9ffa20".U(32.W)
      val isMagicA4B4G4R4 = format === "hbb9ffa21".U(32.W)
      val isMagic4444 = isMagicA4R4G4B4 || isMagicA4B4G4R4
      val genMeta = genMetaFor(format)
      val genFmt = genMeta =/= 0.U
      val genBpp = genMeta(11, 7)
      val genLayout = genMeta(6, 3)
      val genKind = genMeta(2, 0)
      val mipCountWord = desc(303, 288)
      val layerStrideMode = mipCountWord(15)
      val mipCountRaw = mipCountWord(14, 0)
      val layerCountRaw = desc(319, 304)
      val mipStride = desc(351, 320)
      val flags = desc(383, 352)
      val minLodQ8 = Cat(flags(22, 19), minLodFrac)
      val maxLodQ8 = Cat(flags(26, 23), maxLodFrac)
      val arrayed = flags(7)
      val cube = flags(27)
      val volume = flags(28)
      val cubeNonSeamless = cube && !volume && flags(29)
      val wrapWLow = flags(30, 29)
      // Reserved bit 31 on volume descriptors is the W MIRROR_CLAMP_TO_EDGE
      // selector when W field bits 30:29 == 2 (bits 31:29 = 110).  Other
      // bit-31 combinations on volumes remain the rejected ASTC HDR-profile
      // selector / reserved W encoding.
      val wrapWMirrorClamp = volume && flags(31) && wrapWLow === 2.U
      val wrapW = Mux(volume,
        Mux(wrapWMirrorClamp, 4.U(3.W), wrapWLow.pad(3)), 0.U(3.W))
      val mips = Mux(mipCountRaw <= 1.U, 1.U(4.W), mipCountRaw(3, 0))
      val cubeArrayOk = layerCountRaw >= 6.U && layerCountRaw <= 60.U &&
        (layerCountRaw % 6.U) === 0.U
      val volumeDepthOk = layerCountRaw >= 1.U && layerCountRaw <= 256.U
      // Non-arrayed 4x/8x layer counts are the multisampled descriptor
      // encoding (validated below against rowPitch == width * bpp * samples).
      val msCandidate = !volume && !cube && !arrayed &&
        (layerCountRaw === 4.U || layerCountRaw === 8.U)
      val layerCountOk = Mux(volume,
        Mux(arrayed || cube, false.B, volumeDepthOk),
        Mux(cube,
          Mux(arrayed, cubeArrayOk, layerCountRaw === 6.U),
          Mux(arrayed,
            layerCountRaw >= 1.U && layerCountRaw <= 256.U,
            layerCountRaw === 0.U || msCandidate)))
      val integer = format === 2.U || format === 3.U
      val astcFmt = format >= 16.U && format <= 59.U
      val astcHdrF16 = format >= 64.U && format <= 91.U
      val astcHdrF16Vol = format >= 78.U && format <= 91.U
      val astcAny = astcFmt || astcHdrF16
      val bcFmt = format >= 4.U && format <= 11.U
      val astcVolumeFmt = (astcFmt && format >= 16.U && format <= 43.U) ||
        (astcHdrF16 && astcHdrF16Vol)
      val compressed = bcFmt || astcAny
      val texMmuFmtBad: Bool =
        if (c.textureMmu) extMode === 1.U && compressed else false.B
      // G6.6e depth/shadow formats: 12 R8_UNORM, 13 R16_UNORM,
      // 14 D16_UNORM, 15 D32_SFLOAT.
      val depth = format >= 12.U && format <= 15.U
      val compareFlag = flags(6)
      val compare = compareFlag && depth
      val cmpOp = flags(18, 16)
      // Bits 16..17 carry the sampler MIN/MAX reduction when compare is
      // disabled; bit 18 is reserved in that case.  Vulkan forbids
      // compareEnable with MIN/MAX, so the compare-op field is reused.
      val reduction = Mux(compareFlag, 0.U(2.W), flags(17, 16))
      val reductionReserved = !compareFlag && flags(18)
      val anisoCode = flags(5, 4)
      val aniso = MuxLookup(anisoCode, 1.U(4.W))(Seq(
        0.U -> 1.U(4.W), 1.U -> 2.U(4.W), 2.U -> 4.U(4.W),
        3.U -> 8.U(4.W)))
      // BC1/BC4 carry one 8-byte block; BC2/BC3/BC5 two 8-byte halves;
      // ASTC footprints 4x4..12x12 carry one 16-byte block.
      val bcTwoHalf = format === 6.U || format === 7.U ||
        format === 8.U || format === 9.U || format === 11.U
      val blockBytes = Mux(astcAny, 16.U(8.W),
        Mux(bcTwoHalf, 16.U(8.W), 8.U(8.W)))
      val blkW = MuxLookup(format, 4.U(4.W))(Seq(
        18.U -> 6.U(4.W), 19.U -> 6.U(4.W), 20.U -> 8.U(4.W),
        21.U -> 8.U(4.W), 22.U -> 5.U(4.W), 23.U -> 5.U(4.W),
        24.U -> 5.U(4.W), 25.U -> 5.U(4.W), 26.U -> 6.U(4.W),
        27.U -> 6.U(4.W), 28.U -> 8.U(4.W), 29.U -> 8.U(4.W),
        30.U -> 8.U(4.W), 31.U -> 8.U(4.W), 32.U -> 10.U(4.W),
        33.U -> 10.U(4.W), 34.U -> 10.U(4.W), 35.U -> 10.U(4.W),
        36.U -> 10.U(4.W), 37.U -> 10.U(4.W), 38.U -> 10.U(4.W),
        39.U -> 10.U(4.W), 40.U -> 12.U(4.W), 41.U -> 12.U(4.W),
        42.U -> 12.U(4.W), 43.U -> 12.U(4.W),
        44.U -> 6.U(4.W), 45.U -> 6.U(4.W), 46.U -> 4.U(4.W),
        47.U -> 4.U(4.W), 48.U -> 7.U(4.W), 49.U -> 7.U(4.W),
        50.U -> 8.U(4.W), 51.U -> 8.U(4.W), 52.U -> 9.U(4.W),
        53.U -> 9.U(4.W), 54.U -> 9.U(4.W), 55.U -> 9.U(4.W),
        56.U -> 11.U(4.W), 57.U -> 11.U(4.W), 58.U -> 11.U(4.W),
        59.U -> 11.U(4.W),
        65.U -> 6.U(4.W), 66.U -> 8.U(4.W), 67.U -> 5.U(4.W),
        68.U -> 5.U(4.W), 69.U -> 6.U(4.W), 70.U -> 8.U(4.W),
        71.U -> 8.U(4.W), 72.U -> 10.U(4.W), 73.U -> 10.U(4.W),
        74.U -> 10.U(4.W), 75.U -> 10.U(4.W), 76.U -> 12.U(4.W),
        77.U -> 12.U(4.W),
        79.U -> 6.U(4.W), 80.U -> 8.U(4.W), 81.U -> 5.U(4.W),
        82.U -> 5.U(4.W), 83.U -> 6.U(4.W), 84.U -> 8.U(4.W),
        85.U -> 8.U(4.W), 86.U -> 10.U(4.W), 87.U -> 10.U(4.W),
        88.U -> 10.U(4.W), 89.U -> 10.U(4.W), 90.U -> 12.U(4.W),
        91.U -> 12.U(4.W)))
      val blkH = MuxLookup(format, 4.U(4.W))(Seq(
        18.U -> 6.U(4.W), 19.U -> 6.U(4.W), 20.U -> 8.U(4.W),
        21.U -> 8.U(4.W), 22.U -> 4.U(4.W), 23.U -> 4.U(4.W),
        24.U -> 5.U(4.W), 25.U -> 5.U(4.W), 26.U -> 5.U(4.W),
        27.U -> 5.U(4.W), 28.U -> 5.U(4.W), 29.U -> 5.U(4.W),
        30.U -> 6.U(4.W), 31.U -> 6.U(4.W), 32.U -> 5.U(4.W),
        33.U -> 5.U(4.W), 34.U -> 6.U(4.W), 35.U -> 6.U(4.W),
        36.U -> 8.U(4.W), 37.U -> 8.U(4.W), 38.U -> 10.U(4.W),
        39.U -> 10.U(4.W), 40.U -> 10.U(4.W), 41.U -> 10.U(4.W),
        42.U -> 12.U(4.W), 43.U -> 12.U(4.W),
        44.U -> 4.U(4.W), 45.U -> 4.U(4.W), 46.U -> 6.U(4.W),
        47.U -> 6.U(4.W), 48.U -> 5.U(4.W), 49.U -> 5.U(4.W),
        50.U -> 7.U(4.W), 51.U -> 7.U(4.W), 52.U -> 8.U(4.W),
        53.U -> 8.U(4.W), 54.U -> 9.U(4.W), 55.U -> 9.U(4.W),
        56.U -> 9.U(4.W), 57.U -> 9.U(4.W), 58.U -> 11.U(4.W),
        59.U -> 11.U(4.W),
        65.U -> 6.U(4.W), 66.U -> 8.U(4.W), 67.U -> 4.U(4.W),
        68.U -> 5.U(4.W), 69.U -> 5.U(4.W), 70.U -> 5.U(4.W),
        71.U -> 6.U(4.W), 72.U -> 5.U(4.W), 73.U -> 6.U(4.W),
        74.U -> 8.U(4.W), 75.U -> 10.U(4.W), 76.U -> 10.U(4.W),
        77.U -> 12.U(4.W),
        79.U -> 6.U(4.W), 80.U -> 8.U(4.W), 81.U -> 4.U(4.W),
        82.U -> 5.U(4.W), 83.U -> 5.U(4.W), 84.U -> 5.U(4.W),
        85.U -> 6.U(4.W), 86.U -> 5.U(4.W), 87.U -> 6.U(4.W),
        88.U -> 8.U(4.W), 89.U -> 10.U(4.W), 90.U -> 10.U(4.W),
        91.U -> 12.U(4.W)))
      val ycbcrPlanar = format >= 96.U && format <= 119.U
      val ycbcrPacked = format >= 167.U && format <= 174.U
      val ycbcrFormat = ycbcrPlanar || ycbcrPacked
      val ycbcrPackedB = format === 168.U || format === 170.U ||
        format === 172.U || format === 174.U
      val ycbcrIs8 = Mux(ycbcrPacked, format <= 168.U, format <= 101.U)
      val ycbcrBps = Mux(ycbcrIs8, 1.U(2.W), 2.U(2.W))
      val ycbcrIsOpt444 = format >= 117.U && format <= 119.U
      val ycbcrBits = Mux(ycbcrPacked,
        Mux(format <= 168.U, 8.U(5.W),
          Mux(format <= 170.U, 10.U(5.W),
            Mux(format <= 172.U, 12.U(5.W), 16.U(5.W)))),
        Mux(ycbcrIs8, 8.U(5.W),
          Mux((format >= 102.U && format <= 106.U) || format === 117.U,
            10.U(5.W),
            Mux((format >= 107.U && format <= 111.U) || format === 118.U,
              12.U(5.W), 16.U(5.W)))))
      val ycbcrGeo = Mux(ycbcrIs8, format,
        Mux(ycbcrIsOpt444, 101.U(32.W),
          Mux(format <= 106.U, format - 6.U,
            Mux(format <= 111.U, format - 11.U, format - 16.U))))
      val ycbcr3Plane = !ycbcrPacked && ycbcrGeo >= 98.U && ycbcrGeo <= 100.U
      val ycbcrXSub = ycbcrPacked || (ycbcrGeo >= 96.U && ycbcrGeo <= 99.U)
      val ycbcrYSub = !ycbcrPacked &&
        (ycbcrGeo === 96.U || ycbcrGeo === 98.U)
      val ycbcrModel = mipStride(2, 0)
      val ycbcrModelOk = ycbcrModel <= 4.U
      val ycbcrSwzR = mipStride(10, 8)
      val ycbcrSwzG = mipStride(13, 11)
      val ycbcrSwzB = mipStride(16, 14)
      val ycbcrSwzA = mipStride(19, 17)
      val ycbcrSwzOk = ycbcrSwzR <= 6.U && ycbcrSwzG <= 6.U &&
        ycbcrSwzB <= 6.U && ycbcrSwzA <= 6.U
      val ycbcrExpectedPitch = Mux(ycbcrPacked,
        (width.pad(32) * ycbcrBps.pad(32) * 2.U)(31, 0),
        (width.pad(32) * ycbcrBps.pad(32))(31, 0))
      val ycbcrBad = ycbcrFormat && (
        width === 0.U || height === 0.U || width > 4096.U ||
        height > 4096.U || (ycbcrXSub && (width(0) =/= 0.U)) ||
        (ycbcrYSub && (height(0) =/= 0.U)) ||
        rowPitch =/= ycbcrExpectedPitch ||
        filterBad || wrapU =/= 0.U || wrapV =/= 0.U ||
        // Only the ARRAYED flag (bit 7) is usable on YCbCr descriptors.
        (flags & "hffffff7f".U(32.W)) =/= 0.U ||
        layerStrideMode || mipCountRaw =/= 1.U ||
        (layerCountRaw =/= 0.U && !arrayed) ||
        (mipStride & ~"h000fffff".U(32.W)) =/= 0.U ||
        !ycbcrModelOk || !ycbcrSwzOk ||
        (base(5, 0) =/= 0.U) || reqReg.tld || reqReg.cubeGrad ||
        (if (c.textureMmu) extMode === 1.U else false.B))
      val inputDepthStencilFmt = format >= 120.U && format <= 127.U
      val inputStencilFmt = format === 123.U || format === 125.U ||
        format === 127.U
      val bpp = Mux(isMagic4444, 2.U(5.W),
        Mux(ycbcrFormat, ycbcrBps.pad(5),
          Mux(genFmt, genBpp,
            MuxLookup(format, 4.U(5.W))(Seq(
              12.U -> 1.U(5.W), 13.U -> 2.U(5.W), 14.U -> 2.U(5.W),
              15.U -> 4.U(5.W),
              120.U -> 2.U(5.W), 121.U -> 4.U(5.W), 122.U -> 4.U(5.W),
              123.U -> 1.U(5.W), 124.U -> 4.U(5.W), 125.U -> 4.U(5.W),
              126.U -> 8.U(5.W), 127.U -> 8.U(5.W))))))
      val rowBlocks = MuxLookup(blkW, (width + 3.U) >> 2)(Seq(
        4.U -> ((width + 3.U) >> 2),
        5.U -> ((width + 4.U) / 5.U),
        6.U -> ((width + 5.U) / 6.U),
        7.U -> ((width + 6.U) / 7.U),
        8.U -> ((width + 7.U) >> 3),
        9.U -> ((width + 8.U) / 9.U),
        10.U -> ((width + 9.U) / 10.U),
        11.U -> ((width + 10.U) / 11.U),
        12.U -> ((width + 11.U) / 12.U)))
      val rowBytes = Mux(compressed,
        ((rowBlocks.pad(32) * blockBytes.pad(32))(31, 0)),
        ((width.pad(32) * bpp.pad(32))(31, 0)))
      val msRowBytes =
        (width.pad(32) * bpp.pad(32) * layerCountRaw.pad(32))(31, 0)
      val msOk = msCandidate && mipCountRaw <= 1.U && !compressed &&
        !depth && filter === 0.U && !ycbcrFormat &&
        flags(1) === 0.U && rowPitch === msRowBytes
      val blockAlign = (rowPitch(7, 0) & (blockBytes - 1.U)) =/= 0.U ||
        (base & (blockBytes - 1.U).pad(64)) =/= 0.U ||
        (mipStride =/= 0.U && (mipStride(7, 0) & (blockBytes - 1.U)) =/= 0.U)
      val astcHdr = flags(31) && !wrapWMirrorClamp
      val genMask = bpp.pad(32) - 1.U
      // Bounded generic-format descriptors (IDs 128..166): nearest
      // single-mip 2D / 2D-array / cube / cube-array sampling and fetching
      // plus 2D 4x/8x MSAA TLD fetches.  Linear/aniso/trilinear/compare/
      // min-max reduction, multi-mip ladders and volumes stay loud code-1
      // rejects; layer indexing follows the legacy RGBA8 array/cube contract
      // (including additive layer-stride mode for single-level views).
      val genLayerCountOk = !arrayed || cube ||
        (layerCountRaw >= 1.U && layerCountRaw <= 256.U)
      val genBad = genFmt && (
        volume || !genLayerCountOk || !layerCountOk ||
          mipCountRaw > 1.U || anyLinear || flags(0) || flags(1) ||
          anisoCode =/= 0.U || flags(6) || reduction =/= 0.U ||
          reductionReserved ||
          (!layerStrideMode && mipStride =/= 0.U) ||
          (layerStrideMode && (!(arrayed || cube) || mipStride === 0.U)) ||
          (layerStrideMode && ((mipStride & genMask) =/= 0.U)) ||
          ((base(4, 0).pad(32) & genMask) =/= 0.U) ||
          ((rowPitch & genMask) =/= 0.U) ||
          (if (c.textureMmu) extMode === 1.U else false.B))
      val bad = width === 0.U || height === 0.U || width > 4096.U ||
        height > 4096.U || rowPitch < rowBytes || filterBad ||
        addressUWord(15, 8).orR || addressUWord(31, 28).orR ||
        swizzleBad || wrapU > 4.U || wrapV > 4.U ||
        (format > 174.U && !isMagic4444) ||
        (isMagic4444 && (flags(0) || rowPitch(0) || base(0))) ||
        (format >= 60.U && format <= 63.U) ||
        (format >= 92.U && format <= 95.U) ||
        // Bounded depth/stencil input-attachment reads: TLD fetch at mip 0,
        // layer 0, nearest/clamp identity addressing, linear image layout
        // stride aligned to the texel size.  Aspect decode is in
        // inputDepthStencilLine.
        (inputDepthStencilFmt &&
          (!reqReg.tld || flags =/= 0.U || mipCountRaw =/= 1.U ||
           layerCountRaw =/= 0.U || layerStrideMode || mipStride =/= 0.U ||
           filter =/= 0.U || wrapU =/= 0.U || wrapV =/= 0.U ||
           swizzleWord =/= 0.U ||
           (rowPitch & (bpp.pad(32) - 1.U)) =/= 0.U ||
           (base(2, 0).pad(32) & (bpp.pad(32) - 1.U)) =/= 0.U)) ||
        ycbcrBad || genBad ||
        // 0 RGBA8_UNORM, 1 RGBA8_SRGB, 2/3 RGBA8 integer, 4..11 BC1..BC5,
        // 12..15 depth/R formats, 16..43 standard ASTC LDR footprints,
        // 44..59 bounded non-standard ASTC footprints, 60..63 reserved,
        // 64..77 ASTC HDR RGBA16F 2D, 78..91 ASTC HDR RGBA16F 2D-slice
        // volumes; BC6H/BC7 IDs 92..95 are loudly rejected.
        (astcHdr && !(astcFmt && !format(0))) ||
        (astcHdr && flags(0)) ||
        // Single-mip nearest ASTC HDR RGBA16F accepts TEX.GRAD as an
        // identity to TEX (matching the emulator/RefBackend implicit-LOD
        // lowering); multi-mip/TXL/linear/aniso remain rejected.
        (astcHdrF16 && (astcHdr || flags(0) || flags(1) || flags(6) ||
          flags(7) || flags(27) || anyLinear || mips > 1.U ||
          reqReg.txl || anisoCode =/= 0.U ||
          Mux(volume, !astcHdrF16Vol || format < 78.U || format > 91.U,
            astcHdrF16Vol || (format < 64.U || format > 77.U)))) ||
        (compressed && blockAlign) ||
        // G6.6l/G6.6r.4/Batch14 X1: volume descriptors reject array/cube
        // combinations and W address bits outside a volume; compressed
        // volumes are bounded to 2D-slice BC1..BC5 (4x4 blocks) and standard
        // 2D ASTC footprints (format IDs 16..43 UNORM/sRGB), plus bounded
        // ASTC HDR RGBA16F 2D-slice volumes (78..91); non-standard ASTC and
        // HDR-profile volumes reject loudly.  G6.6p supports bounded volume anisotropy.
        (volume && (arrayed || cube || astcHdr ||
          (compressed && !(bcFmt || astcVolumeFmt)))) ||
        // Integer formats use nearest filtering only (no linear filtering,
        // sRGB decode or trilinear blending), but support the packed mip
        // ladder: TEX/TLD explicit Lod, TXL explicit Lod and TEX.GRAD
        // implicit LOD all select the nearest mip level.
        (integer && (anyLinear || flags(0) || flags(1))) ||
        // G6.6e/G6.6p: depth formats are compare-only except R8_UNORM, which
        // may be sampled as a single-channel colour texture (Y'CbCr plane
        // views) when compareEnable is off; compare needs a depth format, no
        // TLD except bounded raw-depth TLD, no BC/integer; anisotropy is
        // supported for colour and depth-compare sampling (not integer/
        // compressed/TLD).  Non-cube compare TXL uses the explicit Lod in
        // ra+2 with reference in ra+3; cube depth compare explicit Lod keeps
        // the TEX.CUBE (opcode 9) encoding and raw cube compare+TXL rejects.
        (depth && !flags(6) && format =/= 12.U) ||
        (compressed && flags(6)) ||
        (flags(6) && !depth) ||
        // Bounded B1 raw-depth TLD: compare-enabled R8/R16/D16/D32
        // 2D/2D-array/cube descriptors may use TLD to fetch raw depth in
        // channel 0 (compiler OpImageDrefGather); volume compare+TLD and raw
        // cube compare+TXL remain loud rejects.
        (flags(6) && ((reqReg.txl && cube) ||
          (reqReg.tld && (!depth || volume)))) ||
        (anisoCode =/= 0.U && (integer || compressed)) ||
        (anisoCode =/= 0.U && reqReg.tld) ||
        (reqReg.cubeGrad && !(cube && compare)) ||
        (cube && flags(6) && reqReg.grad && !reqReg.cubeGrad) ||
        mipCountRaw > 13.U || !layerCountOk ||
        (!ycbcrFormat && !layerStrideMode && mipStride =/= 0.U &&
          mipStride(1, 0) =/= 0.U) ||
        (layerStrideMode &&
          (!(arrayed || cube) || volume || mipStride === 0.U)) ||
        // Reserved flags: bit 28 (volume) and bit 30 on non-volume
        // descriptors; bit 29 is the W address-mode low bit on volumes and
        // the VK_EXT_non_seamless_cube_map cube flag otherwise.  Bit 7 is
        // the arrayed flag, bit 31 the bounded ASTC HDR-profile selector
        // (validated above), bits 2..3 select the border colour and bits
        // 19..26 carry the G6.6f integer [minLod,maxLod].
        (!volume && (flags(28) || flags(30) || (flags(29) && !cube))) ||
        flags(3, 2) > 2.U ||
        minLodQ8 > maxLodQ8 ||
        reduction === 3.U || reductionReserved ||
        (cube && width =/= height) ||
        (msCandidate && !msOk) ||
        (msOk && !reqReg.tld) ||
        extBad || texMmuFmtBad
      texBase := base
      texWidth := width
      texHeight := height
      texRowPitch := rowPitch
      texFilter := minLinear
      texFilterMag := magLinear
      texWrapU := wrapU(2, 0)
      texWrapV := wrapV(2, 0)
      // The magic-format payload occupies the full 32-bit FORMAT word; clear
      // the low-byte legacy format id so compressed/depth/sRGB decoders stay
      // inactive while texMagic4444 selects the packed 4-bit channel path.
      texFormat := Mux(isMagic4444, 0.U(8.W), format(7, 0))
      texMagic4444 := Mux(isMagicA4R4G4B4, 1.U(2.W),
        Mux(isMagicA4B4G4R4, 2.U(2.W), 0.U(2.W)))
      texCompressed := compressed
      texAstc := astcAny
      texAstcHdr := astcHdr
      texAstcF16 := astcHdrF16
      texBlockW := blkW
      texBlockH := blkH
      texBlockBytes := blockBytes
      texIsInt := integer || (inputDepthStencilFmt && inputStencilFmt) ||
        (genFmt && (genKind === 1.U || genKind === 2.U))
      texSignedInt := format === 3.U
      texDepthInput := inputDepthStencilFmt
      texInputStencil := inputStencilFmt
      texBorderMode := flags(3, 2)
      texBpp := bpp
      texGeneric := genFmt
      texGenLayout := genLayout
      texGenKind := genKind
      texMips := mips
      texMipStride := mipStride
      texLayerStrideMode := layerStrideMode
      texSrgb := format === 1.U || format === 5.U || format === 7.U ||
        format === 9.U || (astcFmt && format(0) && !astcHdr) || flags(0)
      // Keep the raw mipmapSize-linear flag here; isTri below gates the
      // weighted-average path on linear filtering while MIN/MAX reduction
      // also blends nearest-filter mip footprints.
      texTrilinear := flags(1)
      texLodBias := flags(15, 8).asSInt
      texMinLodQ8 := minLodQ8
      texMaxLodQ8 := maxLodQ8
      texSwzR := swzR
      texSwzG := swzG
      texSwzB := swzB
      texSwzA := swzA
      texCompare := flags(6)
      texCmpOp := cmpOp
      texReduction := reduction
      texAniso := aniso
      texArrayed := arrayed
      texLayerCount := Mux(cube, layerCountRaw,
        Mux(arrayed, layerCountRaw, 1.U))
      texCube := cube
      texNonSeamlessCube := cubeNonSeamless
      texVolume := volume
      texDepth := Mux(volume, layerCountRaw, 1.U)
      texWrapW := Mux(volume, wrapW, 0.U(3.W))
      texMs := msOk
      texSamples := Mux(msOk, layerCountRaw, 1.U)
      texYcbcr := ycbcrFormat
      texYcbcrXSub := ycbcrXSub
      texYcbcrYSub := ycbcrYSub
      texYcbcr3Plane := ycbcr3Plane
      texYcbcrPacked := ycbcrPacked
      texYcbcrPackedB := ycbcrPackedB
      texYcbcrModel := ycbcrModel
      texYcbcrNarrow := mipStride(3)
      texYcbcrXMid := !mipStride(4)
      texYcbcrYMid := !mipStride(5)
      texYcbcrChromaLinear := mipStride(6)
      texYcbcrAlphaZero := mipStride(7)
      texYcbcrSwzR := ycbcrSwzR
      texYcbcrSwzG := ycbcrSwzG
      texYcbcrSwzB := ycbcrSwzB
      texYcbcrSwzA := ycbcrSwzA
      texYcbcrBps := ycbcrBps
      texYcbcrBits := ycbcrBits
      texYcbcrMask := MuxLookup(ycbcrBits, 255.U(16.W))(Seq(
        8.U -> 255.U(16.W), 10.U -> 1023.U(16.W),
        12.U -> 4095.U(16.W), 16.U -> 65535.U(16.W)))
      val ycbcrLumaBytes = rowPitch.pad(64) * height.pad(64)
      val ycbcrPlane1Off = ((ycbcrLumaBytes + 63.U) >> 6) << 6
      val ycbcrChromaW = Mux(ycbcrXSub, (width >> 1).pad(64), width.pad(64))
      val ycbcrChromaH = Mux(ycbcrYSub, (height >> 1).pad(64),
        height.pad(64))
      val ycbcrChromaPixels = (ycbcrChromaW * ycbcrChromaH)(63, 0)
      val ycbcrChromaBytes = Mux(ycbcrBps === 2.U,
        (ycbcrChromaPixels << 1)(63, 0), ycbcrChromaPixels)
      val ycbcrPlane1Bytes = Mux(ycbcr3Plane, ycbcrChromaBytes,
        (ycbcrChromaBytes << 1)(63, 0))
      val ycbcrPlane2Off =
        ((ycbcrPlane1Off + ycbcrPlane1Bytes + 63.U) >> 6) << 6
      val ycbcrLayerRawBytes = Mux(ycbcrPacked,
        ycbcrLumaBytes.pad(128),
        Mux(ycbcr3Plane,
          (ycbcrPlane2Off.pad(128) + ycbcrChromaBytes.pad(128))(127, 0),
          (ycbcrPlane1Off.pad(128) + ycbcrPlane1Bytes.pad(128))(127, 0)))
      texYcbcrLayerBytes :=
        (((ycbcrLayerRawBytes + 63.U) >> 6) << 6)(63, 0)
      texYcbcrPlane1Off := Mux(ycbcrPacked, 0.U(64.W),
        ycbcrPlane1Off.pad(64)(63, 0))
      texYcbcrPlane2Off := Mux(ycbcrPacked, 0.U(64.W),
        ycbcrPlane2Off.pad(64)(63, 0))
      descBad := bad
      if (c.textureMmu) {
        texBase64.get := base
        texMmuMode.get := extMode === 1.U
        texMmuSatp.get := Cat(8.U(4.W), 0.U(7.W), extAsid,
          0.U(16.W), extRoot)
        texMmuVmid.get := extVmid
      }
      when(bad) {
        respFault := true.B
        respFaultCode := 1.U
        if (c.textureMmu) {
          texMmuRejects.get := texMmuRejects.get + 1.U
          when(!texMmuLastValid.get) {
            texMmuLastValid.get := true.B
            texMmuLastCode.get := 1.U
            texMmuLastKind.get := 1.U
            texMmuLastAddr.get := base
            texMmuLastAsid.get := extAsid
            texMmuLastVmid.get := extVmid
            texMmuLastLane.get := 0.U
          }
        }
        state := sResp
      }.otherwise {
        when(!reqReg.tld && anyLinear) { stBilinear := stBilinear + 1.U }
        laneCur := 0.U
        state := sLane
      }
    }
    is(sLane) {
      when(!haveLane) {
        state := sResp
      }.elsewhen(reqReg.tld && texCube && !cubeTexelMode && !cubeTapValid) {
        respFault := true.B
        respFaultCode := 1.U
        respFaultLane := nextLane
        state := sResp
      }.elsewhen(!rawLayerValid ||
          (texCube && !cubeTexelMode && !cubeValid)) {
        respFault := true.B
        respFaultCode := 3.U
        respFaultLane := nextLane
        state := sResp
      }.elsewhen(reqReg.tld && !tldLodValid) {
        respFault := true.B
        respFaultCode := 3.U
        respFaultLane := nextLane
        state := sResp
      }.elsewhen(reqReg.tld && (!texCube || cubeTexelMode) && tldOob) {
        respFault := true.B
        respFaultCode := 3.U
        respFaultLane := nextLane
        state := sResp
      }.elsewhen(reqReg.tld && texMs && !msSampleValid) {
        respFault := true.B
        respFaultCode := 3.U
        respFaultLane := nextLane
        state := sResp
      }.elsewhen(texAstcF16 && !reqReg.tld && !texCube &&
          ((texWrapU === 3.U && outside01(uBitsLane)) ||
           (texWrapV === 3.U && outside01(vBitsLane)) ||
           (texVolume && texWrapW === 3.U && outside01(layerBits)))) {
        // ASTC HDR RGBA16F keeps the documented nearest outside-[0,1]
        // border shortcut; all 8-bit formats resolve CLAMP_TO_BORDER per
        // filter tap so linear/anisotropic footprints blend with the border.
        val one = Mux(texIsInt, 1.U(32.W), "h3f800000".U(32.W))
        val zero = 0.U(32.W)
        val white = texBorderMode === 2.U
        when(texCompare) {
          val borderDepth = Mux(texFormat === 15.U,
            Mux(white, "h3f800000".U(32.W), 0.U(32.W)),
            Mux(white, cmpMaxV, 0.U(32.W)))
          val bit = compareBits(borderDepth, laneRef(laneCur(4, 0)))
          val enc = u8ToF32(bit)
          val (sr, sg, sb, sa) = swizzleOut(enc, enc, enc, enc)
          outR(laneCur(4, 0)) := sr
          outG(laneCur(4, 0)) := sg
          outB(laneCur(4, 0)) := sb
          outA(laneCur(4, 0)) := sa
        }.otherwise {
          val w = Mux(white, one, zero)
          val aw = Mux(texBorderMode === 0.U, zero, one)
          val (sr, sg, sb, sa) = swizzleOut(w, w, w, aw)
          outR(laneCur(4, 0)) := sr
          outG(laneCur(4, 0)) := sg
          outB(laneCur(4, 0)) := sb
          outA(laneCur(4, 0)) := sa
        }
        laneCur := nextLane + 1.U
      }.otherwise {
        laneCur := nextLane
        tapCount := tapCountNext
        laneTaps := effTapsFinal
        laneUVTaps := effUVTapsFinal
        laneWTaps := effWTapsFinal
        laneEllipse := ellipseOnFinal
        laneCos := effCosFinal
        laneSin := effSinFinal
        laneLayer := rawLayerSel
        laneMsSample := Mux(texMs, layerBits(3, 0), 0.U(4.W))
        laneCubeTexel := cubeTexelMode
        laneCubeFace := Mux(cubeTexelMode, 0.U(3.W), cubeFace)
        laneCubeBase := Mux(texCube,
          Mux(cubeTexelMode, rawLayerSel,
            rawLayerSel - cubeFace.pad(16)), rawLayerSel)
        tapIdx := 0.U
        passIdx := 0.U
        when(reqReg.tld) {
          curLevel := tldLevel
          curBase := mipBaseFor(tldLevel, rawLayerSel)
          if (c.textureMmu) {
            curBase64.get := mipBaseFor64(tldLevel, rawLayerSel)
          }
          curW := tldW
          curH := tldH
          curPitch := mipPitchV(tldLevel)
          curSlice := mipSliceV(tldLevel)
          mipLo := 0.U
          mipHi := 0.U
          mipFrac := 0.U
          val tldCubeGather = texCube && !cubeTexelMode
          val (tldCubeTapX, tldCubeBx) =
            tapIndex(cubeTapX.asSInt, tldW, texWrapU)
          val (tldCubeTapY, tldCubeBy) =
            tapIndex(cubeTapY.asSInt, tldH, texWrapV)
          tapX(0) := Mux(tldCubeGather,
            Mux(texNonSeamlessCube, tldCubeTapX, cubeTapX), tldX.asUInt)
          tapY(0) := Mux(tldCubeGather,
            Mux(texNonSeamlessCube, tldCubeTapY, cubeTapY), tldY.asUInt)
          tapZ(0) := Mux(texVolume, tldZ.asUInt, 0.U)
          tapBorder(0) := tldCubeGather && texNonSeamlessCube &&
            (tldCubeBx || tldCubeBy)
        }.elsewhen(texYcbcr) {
          val ycRound = texYcbcrBits =/= 8.U
          val yQu = Mux(ycRound,
            FloatToQ16.clampedRounded(uBitsLane).pad(20),
            coordQ16(uBitsLane, texWrapU))
          val yQv = Mux(ycRound,
            FloatToQ16.clampedRounded(vBitsLane).pad(20),
            coordQ16(vBitsLane, texWrapV))
          laneQu := yQu
          laneQv := yQv
          laneQw := 0.U(20.W)
          curLevel := 0.U
          curBase := mipBaseFor(0.U, rawLayerSel)
          if (c.textureMmu) {
            curBase64.get := mipBaseFor64(0.U, rawLayerSel)
          }
          curW := texWidth
          curH := texHeight
          curPitch := texRowPitch
          curSlice := 0.U(64.W)
          mipLo := 0.U
          mipHi := 0.U
          mipFrac := 0.U
          setupYcbcrTaps(yQu, yQv)
          tapCount := Mux(texYcbcr3Plane, 12.U(6.W), 8.U(6.W))
          tapIdx := 0.U
          laneTaps := 1.U(4.W)
          laneUVTaps := 1.U(4.W)
          laneWTaps := 1.U(4.W)
          laneEllipse := false.B
          laneCos := 65536.S(18.W)
          laneSin := 0.S(18.W)
          laneLayer := rawLayerSel
          laneCubeFace := 0.U(3.W)
          laneCubeBase := 0.U(16.W)
        }.otherwise {
          val startQu = Mux(texCube, cubeQu.pad(20),
            coordQ16(uBitsLane, texWrapU))
          val startQv = Mux(texCube, cubeQv.pad(20),
            coordQ16(vBitsLane, texWrapV))
          val startQw = Mux(texVolume, coordQ16(layerBits, texWrapW),
            0.U(20.W))
          laneQu := startQu
          laneQv := startQv
          laneQw := startQw
          curLevel := selA
          curBase := mipBaseFor(selA, rawLayerSel)
          if (c.textureMmu) { curBase64.get := mipBaseFor64(selA, rawLayerSel) }
          curW := mipW(selA)
          curH := mipH(selA)
          curPitch := mipPitchV(selA)
          curSlice := mipSliceV(selA)
          mipLo := selA
          mipHi := selB
          mipFrac := mipFracUse
          when(isTri && selA =/= selB) { stTrilinear := stTrilinear + 1.U }
          setupTaps(selA, nextLane, effUVTapsFinal, effWTapsFinal,
            ellipseOnFinal, effCosFinal, effSinFinal, startQu, startQv,
            startQw)
        }
        state := Mux(texGeneric, sGenAddr,
          if (c.textureMmu) Mux(texMmuOn, sTapXlateReq, sTapAddr)
          else sTapAddr)
      }
    }
    is(sTapAddr) {
      cacheReqValid := true.B
      cacheReqAddr := curTapAddr
      cacheReqPolicy := reqReg.cachePolicy
      when(cacheHitValid) {
        // The common case: a hit is returned combinationally, so a tap costs
        // one cycle instead of a request/response round trip.
        when(decBad && !tapBorder(tapIdx)) {
          respFault := true.B
          respFaultCode := 1.U
          respFaultLane := laneCur
          state := sResp
        }.otherwise {
          val tborder = tapBorder(tapIdx)
          cR(tapIdx) := Mux(tborder, borderByte(0), tapR(cacheHitLine, decR))
          cG(tapIdx) := Mux(tborder, borderByte(1), tapG(cacheHitLine, decG))
          cB(tapIdx) := Mux(tborder, borderByte(2), tapB(cacheHitLine, decB))
          cA(tapIdx) := Mux(tborder, borderByte(3), tapA(cacheHitLine, decA))
          when(texYcbcr) { loadYcbcrTap(cacheHitLine) }
          cHR(tapIdx) := decR16
          cHG(tapIdx) := decG16
          cHB(tapIdx) := decB16
          cHA(tapIdx) := decA16
          when(reqReg.tld && texCompare && texFormat >= 12.U &&
              texFormat <= 15.U) {
            tldRawDepth := Mux(tapBorder(tapIdx), borderCompareRaw(),
              depthRawLine(cacheHitLine))
          }
          when(texDepthInput) {
            tldInputR := inputDecR
            tldInputG := inputDecG
            tldInputB := inputDecB
            tldInputA := inputDecA
          }
          when((tapIdx +& 1.U) === tapCount) {
            state := sBlend
          }.otherwise {
            tapIdx := tapIdx + 1.U
          }
        }
      }.elsewhen(cacheReqReady) {
        state := sTapWait
      }
    }
    is(sTapWait) {
      cacheRespReady := true.B
      val rline = cacheRespLine
      when(cacheRespValid) {
        when(decBad && !tapBorder(tapIdx)) {
          respFault := true.B
          respFaultCode := 1.U
          respFaultLane := laneCur
          state := sResp
        }.otherwise {
          val tborder = tapBorder(tapIdx)
          cR(tapIdx) := Mux(tborder, borderByte(0), tapR(rline, decR))
          cG(tapIdx) := Mux(tborder, borderByte(1), tapG(rline, decG))
          cB(tapIdx) := Mux(tborder, borderByte(2), tapB(rline, decB))
          cA(tapIdx) := Mux(tborder, borderByte(3), tapA(rline, decA))
          when(texYcbcr) { loadYcbcrTap(rline) }
          cHR(tapIdx) := decR16
          cHG(tapIdx) := decG16
          cHB(tapIdx) := decB16
          cHA(tapIdx) := decA16
          when(reqReg.tld && texCompare && texFormat >= 12.U &&
              texFormat <= 15.U) {
            tldRawDepth := Mux(tapBorder(tapIdx), borderCompareRaw(),
              depthRawLine(rline))
          }
          when(texDepthInput) {
            tldInputR := inputDecR
            tldInputG := inputDecG
            tldInputB := inputDecB
            tldInputA := inputDecA
          }
          when((tapIdx +& 1.U) === tapCount) {
            state := sBlend
          }.otherwise {
            tapIdx := tapIdx + 1.U
            state := (if (c.textureMmu) Mux(texMmuOn, sTapXlateReq, sTapAddr)
                      else sTapAddr)
          }
        }
      }
    }
    is(sGenAddr) {
      cacheReqValid := true.B
      cacheReqAddr := curTapAddr
      cacheReqPolicy := reqReg.cachePolicy
      when(cacheHitValid) {
        outR(laneCur(4, 0)) := genDecR
        outG(laneCur(4, 0)) := genDecG
        outB(laneCur(4, 0)) := genDecB
        outA(laneCur(4, 0)) := genDecA
        laneCur := laneCur + 1.U
        state := sLane
      }.elsewhen(cacheReqReady) {
        state := sGenWait
      }
    }
    is(sGenWait) {
      cacheRespReady := true.B
      when(cacheRespValid) {
        outR(laneCur(4, 0)) := genDecR
        outG(laneCur(4, 0)) := genDecG
        outB(laneCur(4, 0)) := genDecB
        outA(laneCur(4, 0)) := genDecA
        laneCur := laneCur + 1.U
        state := sLane
      }
    }
    is(sBlend) {
      when(texYcbcr) {
        def bilinear16(a00: UInt, a10: UInt, a01: UInt, a11: UInt,
                       txv: UInt, tyv: UInt): UInt = {
          val invx = 65536.U(17.W) - txv.pad(17)
          val invy = 65536.U(17.W) - tyv.pad(17)
          val h0 = a00.pad(16) * invx + a10.pad(16) * txv.pad(17)
          val h1 = a01.pad(16) * invx + a11.pad(16) * txv.pad(17)
          val v = h0 * invy + h1 * tyv.pad(17)
          val raw8 = ((v + (1.U << 31)) >> 32)(7, 0)
          val raw8Q = Cat(raw8, 0.U(16.W)).pad(32)
          val q16 = ((v + (1.U << 15)) >> 16)(31, 0)
          Mux(texYcbcrBits === 8.U, raw8Q, q16)
        }
        val yQ = bilinear16(ycY(0), ycY(1), ycY(2), ycY(3),
          tapTx(0), tapTy(0))
        val cbQ = bilinear16(ycCb(4), ycCb(5), ycCb(6), ycCb(7),
          tapTx(1), tapTy(1))
        val crQ = Mux(texYcbcr3Plane,
          bilinear16(ycCr(8), ycCr(9), ycCr(10), ycCr(11),
            tapTx(1), tapTy(1)),
          bilinear16(ycCr(4), ycCr(5), ycCr(6), ycCr(7),
            tapTx(1), tapTy(1)))
        val (rBits0, gBits0, bBits0, aBits0) =
          ycbcrConvertBits(texYcbcrBits, yQ, cbQ, crQ)
        val (rBits, gBits, bBits, aBits) =
          swizzleOut(rBits0, gBits0, bBits0, aBits0)
        outR(laneCur(4, 0)) := rBits
        outG(laneCur(4, 0)) := gBits
        outB(laneCur(4, 0)) := bBits
        outA(laneCur(4, 0)) := aBits
        laneCur := laneCur + 1.U
        state := sLane
      }.otherwise {
      val isBilinear = laneLinear && !reqReg.tld
      def bilinearAt(get: UInt => UInt, s: Int, base: UInt): UInt = {
        val txv = tapTx(s)
        val tyv = tapTy(s)
        val invx = 65536.U - txv
        val invy = 65536.U - tyv
        def h(c00: UInt, c10: UInt): UInt = c00 * invx + c10 * txv
        val h0 = h(get(base), get(base + 1.U))
        val h1 = h(get(base + 2.U), get(base + 3.U))
        val v = h0 * invy + h1 * tyv
        ((v + (1.U << 31)) >> 32)(7, 0)
      }
      def groupVal(get: UInt => UInt, g: Int): UInt = {
        val baseVol = if (g >= 4) 0 else 8 * g;
        val linBase: UInt = Mux(texVolume, baseVol.U(5.W), (4 * g).U(5.W))
        val hiBase: UInt = Mux(texVolume, linBase + 4.U, 0.U(5.W))
        val lo = bilinearAt(get, g, linBase)
        val hi = bilinearAt(get, g, hiBase)
        val tw = tapTw(g)
        val vol = ((lo * (65536.U - tw) + hi * tw + 32768.U) >> 16)(7, 0)
        Mux(isBilinear, Mux(texVolume, vol, lo), get(g.U(5.W)))
      }
      def combineAvg(get: UInt => UInt): UInt = {
        val vals = (0 until 8).map(g => groupVal(get, g).pad(12))
        val sum = vals.zipWithIndex.map { case (v, g) =>
          Mux(g.U(4.W) < laneTaps, v, 0.U(12.W))
        }.reduce(_ + _)
        val half = MuxLookup(laneTaps, 0.U(12.W))(Seq(
          2.U -> 1.U(12.W), 4.U -> 2.U(12.W), 8.U -> 4.U(12.W)))
        val sh = MuxLookup(laneTaps, 0.U(2.W))(Seq(
          2.U -> 1.U(2.W), 4.U -> 2.U(2.W), 8.U -> 3.U(2.W)))
        ((sum + half) >> sh)(7, 0)
      }
      // VK_EXT_sampler_filter_minmax: component-wise MIN/MAX over the filter
      // footprint texels with non-zero linear weights (2x2 per sub-sample for
      // 2D/array/cube, 2x2x2 for volumes), reduced across the anisotropic
      // sub-samples too.  Nearest/TLD footprints are a single texel.
      val isMinMax = texReduction =/= 0.U
      val isMax = texReduction === 2.U
      def mm(a: UInt, b: UInt): UInt =
        Mux(isMax, Mux(a > b, a, b), Mux(a < b, a, b))
      def combineMinMax(get: UInt => UInt): UInt = {
        def groupMM(g: Int): UInt = {
          val txv = tapTx(g)
          val tyv = tapTy(g)
          val tzv = tapTw(g)
          val vx = txv =/= 0.U
          val vy = tyv =/= 0.U
          // Non-volume linear taps live at 4*g..4*g+3.
          val nBase = (4 * g).U(5.W)
          val n0 = get(nBase)
          val n1 = Mux(vx, mm(n0, get(nBase + 1.U)), n0)
          val n2 = Mux(vy, mm(n1, get(nBase + 2.U)), n1)
          val n3 = Mux(vx && vy, mm(n2, get(nBase + 3.U)), n2)
          // Volume linear taps live at 8*g..8*g+7 (low z slice, then high z
          // slice); g >= 4 is masked by laneTaps (linear volume budget <= 4).
          val vBase = (if (g >= 4) 0 else 8 * g).U(5.W)
          val l0 = get(vBase)
          val l1 = Mux(vx, mm(l0, get(vBase + 1.U)), l0)
          val l2 = Mux(vy, mm(l1, get(vBase + 2.U)), l1)
          val l3 = Mux(vx && vy, mm(l2, get(vBase + 3.U)), l2)
          val h0 = get(vBase + 4.U)
          val h1 = Mux(vx, mm(h0, get(vBase + 5.U)), h0)
          val h2 = Mux(vy, mm(h1, get(vBase + 6.U)), h1)
          val h3 = Mux(vx && vy, mm(h2, get(vBase + 7.U)), h2)
          val vol = Mux(tzv =/= 0.U, mm(l3, h3), l3)
          val bil = Mux(texVolume, vol, n3)
          Mux(isBilinear, bil, get(g.U(5.W)))
        }
        var acc: UInt = groupMM(0)
        for (g <- 1 until 8) {
          acc = Mux(g.U(4.W) < laneTaps, mm(acc, groupMM(g)), acc)
        }
        acc
      }
      def combine(get: UInt => UInt): UInt =
        Mux(isMinMax, combineMinMax(get), combineAvg(get))
      val r = combine((idx: UInt) => cR(idx))
      val g = combine((idx: UInt) => cG(idx))
      val b = combine((idx: UInt) => cB(idx))
      val a = combine((idx: UInt) => cA(idx))
      val doSecond = isTri && passIdx === 0.U && mipHi =/= mipLo
      when(doSecond) {
        // Bilinear on the second mip, then blend the two 8-bit results by the
        // Q16 LOD fraction.  The second pass reuses the tap loop.
        firstR := r
        firstG := g
        firstB := b
        firstA := a
        passIdx := 1.U
        tapIdx := 0.U
        tapCount := (Mux(nearest, 1.U(4.W),
          Mux(texVolume, 8.U(4.W), 4.U(4.W))) * laneTaps)(5, 0)
        curLevel := mipHi
        curBase := mipBaseFor(mipHi, laneLayer)
        if (c.textureMmu) { curBase64.get := mipBaseFor64(mipHi, laneLayer) }
        curW := mipW(mipHi)
        curH := mipH(mipHi)
        curPitch := mipPitchV(mipHi)
        curSlice := mipSliceV(mipHi)
        setupTaps(mipHi, laneCur, laneUVTaps, laneWTaps, laneEllipse,
          laneCos, laneSin, laneQu, laneQv, laneQw)
        state := (if (c.textureMmu) Mux(texMmuOn, sTapXlateReq, sTapAddr)
                  else sTapAddr)
      }.otherwise {
        def mipBlend(c0: UInt, c1: UInt): UInt =
          Mux(isMinMax,
              Mux(mipFrac === 0.U, c0, mm(c0, c1)),
              ((c0 * (65536.U - mipFrac) + c1 * mipFrac + 32768.U) >> 16)(7, 0))
        val fr = Mux(passIdx === 1.U, mipBlend(firstR, r), r)
        val fg = Mux(passIdx === 1.U, mipBlend(firstG, g), g)
        val fb = Mux(passIdx === 1.U, mipBlend(firstB, b), b)
        val fa = Mux(passIdx === 1.U, mipBlend(firstA, a), a)
        def intEnc(c: UInt): UInt =
          Mux(texSignedInt, Cat(Fill(24, c(7)), c), Cat(0.U(24.W), c))
        def encode(c: UInt): UInt =
          Mux(texCompare, u8ToF32(c),
            Mux(texIsInt, intEnc(c),
              Mux(texSrgb, srgbToF32(c), u8ToF32(c))))
        val rawDepthTld =
          reqReg.tld && texCompare && texFormat >= 12.U &&
            texFormat <= 15.U
        val outR0 =
          Mux(texAstcF16, AstcDecode.halfToF32(cHR(0)), encode(fr))
        val outG0 =
          Mux(texAstcF16, AstcDecode.halfToF32(cHG(0)), encode(fg))
        val outB0 =
          Mux(texAstcF16, AstcDecode.halfToF32(cHB(0)), encode(fb))
        val outA0 =
          Mux(texAstcF16, AstcDecode.halfToF32(cHA(0)), encode(fa))
        val (swR, swG, swB, swA) =
          swizzleOut(outR0, outG0, outB0, outA0)
        // Raw-depth TLD bypasses the view swizzle so the compiler compares
        // the unswizzled channel-0 depth word and applies the swizzle to the
        // DrefGather compare result.
        val outR1 = Mux(rawDepthTld, tldRawDepth, swR)
        val outG1 = Mux(rawDepthTld, 0.U(32.W), swG)
        val outB1 = Mux(rawDepthTld, 0.U(32.W), swB)
        val outA1 = Mux(rawDepthTld, "h3f800000".U(32.W), swA)
        outR(laneCur(4, 0)) := Mux(texDepthInput, tldInputR, outR1)
        outG(laneCur(4, 0)) := Mux(texDepthInput, tldInputG, outG1)
        outB(laneCur(4, 0)) := Mux(texDepthInput, tldInputB, outB1)
        outA(laneCur(4, 0)) := Mux(texDepthInput, tldInputA, outA1)
        laneCur := laneCur + 1.U
        state := sLane
      }
      }
    }
    is(sResp) {
      when(io.resp.ready) { state := sIdle }
    }
  }

  if (c.textureMmu) {
    when(state === sTapXlateReq) {
      val req = io.mmuReq.get
      req.valid := true.B
      req.bits.vaddr := curTapAddr64.get
      req.bits.satp := texMmuSatp.get
      req.bits.enable := true.B
      req.bits.vmid := texMmuVmid.get
      when(req.fire) {
        texMmuRequests.get := texMmuRequests.get + 1.U
        state := sTapXlateWait
      }
    }
    when(state === sTapXlateWait) {
      val resp = io.mmuResp.get
      resp.ready := true.B
      when(resp.valid) {
        when(resp.bits.fault) {
          respFault := true.B
          respFaultCode := 3.U
          respFaultLane := laneCur
          texMmuFaults.get := texMmuFaults.get + 1.U
          when(!texMmuLastValid.get) {
            texMmuLastValid.get := true.B
            texMmuLastCode.get := resp.bits.faultCode
            texMmuLastKind.get := 0.U
            texMmuLastAddr.get := curTapAddr64.get
            texMmuLastAsid.get := texMmuSatp.get(52, 44)
            texMmuLastVmid.get := texMmuVmid.get
            texMmuLastLane.get := laneCur
          }
          state := sResp
        }.otherwise {
          xlatePaddr.get := resp.bits.paddr
          texMmuMapped.get := texMmuMapped.get + 1.U
          state := sTapCache
        }
      }
    }
    when(state === sTapCache) {
      cacheReqValid := true.B
      cacheReqAddr := xlatePaddrNow
      cacheReqPolicy := reqReg.cachePolicy
      when(cacheHitValid) {
        when(decBad && !tapBorder(tapIdx)) {
          respFault := true.B
          respFaultCode := 1.U
          respFaultLane := laneCur
          state := sResp
        }.otherwise {
          val tborder = tapBorder(tapIdx)
          cR(tapIdx) := Mux(tborder, borderByte(0), tapR(cacheHitLine, decR))
          cG(tapIdx) := Mux(tborder, borderByte(1), tapG(cacheHitLine, decG))
          cB(tapIdx) := Mux(tborder, borderByte(2), tapB(cacheHitLine, decB))
          cA(tapIdx) := Mux(tborder, borderByte(3), tapA(cacheHitLine, decA))
          when(texYcbcr) { loadYcbcrTap(cacheHitLine) }
          cHR(tapIdx) := decR16
          cHG(tapIdx) := decG16
          cHB(tapIdx) := decB16
          cHA(tapIdx) := decA16
          when(reqReg.tld && texCompare && texFormat >= 12.U &&
              texFormat <= 15.U) {
            tldRawDepth := Mux(tapBorder(tapIdx), borderCompareRaw(),
              depthRawLine(cacheHitLine))
          }
          when(texDepthInput) {
            tldInputR := inputDecR
            tldInputG := inputDecG
            tldInputB := inputDecB
            tldInputA := inputDecA
          }
          when((tapIdx +& 1.U) === tapCount) {
            state := sBlend
          }.otherwise {
            tapIdx := tapIdx + 1.U
            state := Mux(texMmuOn, sTapXlateReq, sTapAddr)
          }
        }
      }.elsewhen(cacheReqReady) {
        state := sTapWait
      }
    }
  }

}
