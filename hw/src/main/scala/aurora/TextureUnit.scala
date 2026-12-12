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

  def apply(bits: UInt, repeat: Bool): UInt =
    Mux(repeat, fractional(bits), clamped(bits))
}

/** Texture-unit request: one warp's TEX/TLD instruction.
  *
  * `u`/`v` carry F32 bits for TEX and signed integer bits for TLD.  The
  * descriptor is a warp-uniform 48-byte record in the constant bank at
  * `constBase + descOff` (see `sw/vulkan/include/aurora/backend.hpp`).
  */
class TexReq(c: AuroraConfig) extends Bundle {
  val tld = Bool()
  /** Absolute byte address of the 48-byte descriptor in the constant bank. */
  val descAddr = UInt(c.addrBits.W)
  val laneMask = UInt(c.lanes.W)
  val u = Vec(c.lanes, UInt(32.W))
  val v = Vec(c.lanes, UInt(32.W))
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
}

class TexCacheResp(c: AuroraConfig) extends Bundle {
  val line = UInt(c.dataBits.W)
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
  val texels = UInt(32.W)
  val bilinear = UInt(32.W)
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
  })

  val cache = Module(new TextureCache(c))
  cache.io.mem <> io.mem
  cache.io.invalidate := io.invalidate
  cache.io.perfClear := io.perfClear

  val L = c.lanes
  val addrBits = c.addrBits
  val sIdle :: sDesc0 :: sDescW0 :: sDesc1 :: sDescW1 :: sDecode :: sLane :: sTapAddr :: sTapWait :: sBlend :: sResp :: Nil = Enum(11)
  val state = RegInit(sIdle)
  cache.io.hitBypass := state === sTapAddr

  val reqReg = Reg(new TexReq(c))
  val descAddr = Reg(UInt(addrBits.W))
  val line0 = Reg(UInt(c.dataBits.W))
  val line1 = Reg(UInt(c.dataBits.W))
  val laneMask = Reg(UInt(L.W))
  val laneCur = RegInit(0.U(6.W))

  // Decoded descriptor.
  val texBase = Reg(UInt(addrBits.W))
  val texWidth = Reg(UInt(32.W))
  val texHeight = Reg(UInt(32.W))
  val texRowPitch = Reg(UInt(32.W))
  val texFilter = Reg(Bool())
  val texWrapU = Reg(Bool())
  val texWrapV = Reg(Bool())
  val descBad = RegInit(false.B)

  // Current lane's sampling coordinates.
  val tapCount = RegInit(1.U(3.W))
  val tapIdx = RegInit(0.U(3.W))
  val tapX = Reg(Vec(4, UInt(32.W)))
  val tapY = Reg(Vec(4, UInt(32.W)))
  val tx = Reg(UInt(16.W))
  val ty = Reg(UInt(16.W))
  val curX = Reg(UInt(32.W))
  val curY = Reg(UInt(32.W))
  val tapAddrReg = Reg(UInt(64.W))

  // Fetched texel colours (8-bit) for the current lane.
  val cR = Reg(Vec(4, UInt(8.W)))
  val cG = Reg(Vec(4, UInt(8.W)))
  val cB = Reg(Vec(4, UInt(8.W)))
  val cA = Reg(Vec(4, UInt(8.W)))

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

  // ---------------------------------------------------------------------
  // Counters
  // ---------------------------------------------------------------------
  val stInsts = RegInit(0.U(32.W))
  val stTlds = RegInit(0.U(32.W))
  val stTexels = RegInit(0.U(32.W))
  val stBilinear = RegInit(0.U(32.W))
  val stFaults = RegInit(0.U(32.W))
  val stBusy = RegInit(0.U(32.W))
  when(io.perfClear) {
    stInsts := 0.U; stTlds := 0.U; stTexels := 0.U; stBilinear := 0.U
    stFaults := 0.U; stBusy := 0.U
  }.otherwise {
    when(io.req.fire) {
      stInsts := stInsts + 1.U
      when(io.req.bits.tld) { stTlds := stTlds + 1.U }
    }
    when((state === sTapAddr && cache.io.hitValid) ||
         (state === sTapWait && cache.io.resp.valid)) {
      stTexels := stTexels + 1.U
    }
    when(state === sResp && io.resp.valid && io.resp.ready && respFault) {
      stFaults := stFaults + 1.U
    }
    when(state =/= sIdle) { stBusy := stBusy + 1.U }
  }
  io.stats.insts := stInsts
  io.stats.tlds := stTlds
  io.stats.texels := stTexels
  io.stats.bilinear := stBilinear
  io.stats.faults := stFaults
  io.stats.busyCycles := stBusy
  io.stats.cache := cache.io.stats

  // ---------------------------------------------------------------------
  // Cache request plumbing shared by descriptor and texel fetches.
  // ---------------------------------------------------------------------
  val cacheReqValid = WireDefault(false.B)
  val cacheReqAddr = WireDefault(0.U(addrBits.W))
  cache.io.req.valid := cacheReqValid
  cache.io.req.bits.addr := cacheReqAddr
  val cacheRespReady = WireDefault(false.B)
  cache.io.resp.ready := cacheRespReady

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

  def texelAddress(x: UInt, y: UInt): UInt = {
    val wide = texBase.pad(64) + y.pad(64) * texRowPitch.pad(64) +
      (x << 2).pad(64)
    wide(addrBits - 1, 0)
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

  // Q16 coordinates for the current lane.  The destination `rd..rd+3` is not
  // used here; TEX/TLD read (u,v) from ra/ra+1.
  val uBits = reqReg.u(nextLane(4, 0))
  val vBits = reqReg.v(nextLane(4, 0))
  val qu = FloatToQ16(uBits, texWrapU)
  val qv = FloatToQ16(vBits, texWrapV)
  val sx = qu * texWidth
  val sy = qv * texHeight
  val fxs = sx.asSInt.pad(51) - 32768.S(51.W)
  val fys = sy.asSInt.pad(51) - 32768.S(51.W)
  val fx0 = fxs >> 16
  val fy0 = fys >> 16
  val ftx = fxs(15, 0)
  val fty = fys(15, 0)
  val nx = (sx >> 16)
  val ny = (sy >> 16)

  val tldX = uBits.asSInt
  val tldY = vBits.asSInt
  val tldOob = tldX < 0.S || tldY < 0.S ||
    tldX >= texWidth.pad(33).asSInt || tldY >= texHeight.pad(33).asSInt

  val nearest = !texFilter
  val bilinear = texFilter && !reqReg.tld

  val x0c = clampIndex(fx0, texWidth)
  val x1c = clampIndex(fx0 + 1.S, texWidth)
  val y0c = clampIndex(fy0, texHeight)
  val y1c = clampIndex(fy0 + 1.S, texHeight)
  val nxc = clampIndex(nx.asSInt, texWidth)
  val nyc = clampIndex(ny.asSInt, texHeight)

  val tapCountNext = Mux(reqReg.tld || nearest, 1.U(3.W), 4.U(3.W))

  val curTapAddr = texelAddress(tapX(tapIdx(1, 0)), tapY(tapIdx(1, 0)))

  val cacheWord = (cache.io.resp.bits.line >>
    (curTapAddr(5, 2) * 32.U))(31, 0)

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
        state := sDesc0
      }
    }
    is(sDesc0) {
      cacheReqValid := true.B
      cacheReqAddr := descAddr(addrBits - 1, 6) << 6
      when(cache.io.req.ready) { state := sDescW0 }
    }
    is(sDescW0) {
      cacheRespReady := true.B
      when(cache.io.resp.valid) {
        line0 := cache.io.resp.bits.line
        state := sDesc1
      }
    }
    is(sDesc1) {
      cacheReqValid := true.B
      cacheReqAddr := (descAddr(addrBits - 1, 6) + 1.U) << 6
      when(cache.io.req.ready) { state := sDescW1 }
    }
    is(sDescW1) {
      cacheRespReady := true.B
      when(cache.io.resp.valid) {
        line1 := cache.io.resp.bits.line
        state := sDecode
      }
    }
    is(sDecode) {
      // One 384-bit packed descriptor: the 48-byte record can straddle the two
      // 64-byte lines fetched above.  Build the dynamic shift once instead of
      // re-elaborating it for every field.
      val desc = (Cat(line1, line0) >> (descAddr(5, 0) * 8.U))(383, 0)
      val base = desc(63, 0)
      val width = desc(95, 64)
      val height = desc(127, 96)
      val rowPitch = desc(159, 128)
      val filter = desc(191, 160)
      val wrapU = desc(223, 192)
      val wrapV = desc(255, 224)
      val format = desc(287, 256)
      val bad = width === 0.U || height === 0.U || width > 4096.U ||
        height > 4096.U || rowPitch < (width << 2) || filter > 1.U ||
        wrapU > 1.U || wrapV > 1.U || format =/= 0.U
      texBase := base
      texWidth := width
      texHeight := height
      texRowPitch := rowPitch
      texFilter := filter(0)
      texWrapU := wrapU(0)
      texWrapV := wrapV(0)
      descBad := bad
      when(bad) {
        respFault := true.B
        respFaultCode := 1.U
        state := sResp
      }.otherwise {
        when(!reqReg.tld && filter(0)) { stBilinear := stBilinear + 1.U }
        laneCur := 0.U
        state := sLane
      }
    }
    is(sLane) {
      when(!haveLane) {
        state := sResp
      }.elsewhen(reqReg.tld && tldOob) {
        respFault := true.B
        respFaultCode := 3.U
        respFaultLane := nextLane
        state := sResp
      }.otherwise {
        laneCur := nextLane
        tapCount := tapCountNext
        tapIdx := 0.U
        when(reqReg.tld) {
          tapX(0) := tldX.asUInt
          tapY(0) := tldY.asUInt
        }.elsewhen(nearest) {
          tapX(0) := nxc
          tapY(0) := nyc
        }.otherwise {
          tapX(0) := x0c
          tapY(0) := y0c
          tapX(1) := x1c
          tapY(1) := y0c
          tapX(2) := x0c
          tapY(2) := y1c
          tapX(3) := x1c
          tapY(3) := y1c
          tx := ftx
          ty := fty
        }
        state := sTapAddr
      }
    }
    is(sTapAddr) {
      cacheReqValid := true.B
      cacheReqAddr := curTapAddr
      val hitWord = (cache.io.hitLine >> (curTapAddr(5, 2) * 32.U))(31, 0)
      when(cache.io.hitValid) {
        // The common case: a hit is returned combinationally, so a tap costs
        // one cycle instead of a request/response round trip.
        cR(tapIdx(1, 0)) := hitWord(7, 0)
        cG(tapIdx(1, 0)) := hitWord(15, 8)
        cB(tapIdx(1, 0)) := hitWord(23, 16)
        cA(tapIdx(1, 0)) := hitWord(31, 24)
        when(tapIdx + 1.U === tapCount) {
          state := sBlend
        }.otherwise {
          tapIdx := tapIdx + 1.U
        }
      }.elsewhen(cache.io.req.ready) {
        state := sTapWait
      }
    }
    is(sTapWait) {
      cacheRespReady := true.B
      when(cache.io.resp.valid) {
        cR(tapIdx(1, 0)) := cacheWord(7, 0)
        cG(tapIdx(1, 0)) := cacheWord(15, 8)
        cB(tapIdx(1, 0)) := cacheWord(23, 16)
        cA(tapIdx(1, 0)) := cacheWord(31, 24)
        when(tapIdx + 1.U === tapCount) {
          state := sBlend
        }.otherwise {
          tapIdx := tapIdx + 1.U
          state := sTapAddr
        }
      }
    }
    is(sBlend) {
      val isBilinear = tapCount === 4.U
      val invx = 65536.U - tx
      val invy = 65536.U - ty
      def blend8(c00: UInt, c10: UInt, c01: UInt, c11: UInt): UInt = {
        val h0 = c00 * invx + c10 * tx
        val h1 = c01 * invx + c11 * tx
        val v = h0 * invy + h1 * ty
        ((v + (1.U << 31)) >> 32)(7, 0)
      }
      def sel(c0: UInt, c1: UInt, c2: UInt, c3: UInt): UInt =
        Mux(isBilinear, blend8(c0, c1, c2, c3), c0)
      val r = sel(cR(0), cR(1), cR(2), cR(3))
      val g = sel(cG(0), cG(1), cG(2), cG(3))
      val b = sel(cB(0), cB(1), cB(2), cB(3))
      val a = sel(cA(0), cA(1), cA(2), cA(3))
      outR(laneCur(4, 0)) := u8ToF32(r)
      outG(laneCur(4, 0)) := u8ToF32(g)
      outB(laneCur(4, 0)) := u8ToF32(b)
      outA(laneCur(4, 0)) := u8ToF32(a)
      laneCur := laneCur + 1.U
      state := sLane
    }
    is(sResp) {
      when(io.resp.ready) { state := sIdle }
    }
  }

}
