package aurora

import chisel3._
import chisel3.util._

/** Bounded Khronos ASTC 2D decoder (G6.6h/r/r.2).
  *
  * The combinational decoder below is the RTL copy of the normative integer
  * contract in `sw/aurora_asm/astc.py` and
  * `sw/vulkan/src/backend/astc_decode.h`:
  *   - all 14 standard 2D footprints 4x4..12x12 plus the eight bounded
  *     non-standard footprints (6x4,4x6,7x5,8x7,9x8,9x9,11x9,11x11)
  *     (UNORM/sRGB);
  *   - 2D LDR/HDR void-extent blocks with extent validation;
  *   - all 2D block modes whose weight grid fits the footprint, all 12 weight
  *     ranges, 24..96-bit weight streams, 1/2/3/4 partitions, dual-plane
  *     (rejected with 4 partitions);
  *   - LDR endpoint modes 0,1,4,5,6,8,9,10,12,13;
  *   - exact integer BISE, unquantization, bilinear weight infill and endpoint
  *     interpolation with the sRGB `<<8|0x80` endpoint expansion;
  *   - opt-in bounded HDR profile (`hdr=true`): the specification's LDR + HDR
  *     endpoint modes 2,3,7,11,14,15 and HDR void-extent, exact integer LNS
  *     interpolation to FP16 and exact saturating FP16->UNORM8 output.
  *   - G6.6r.6 bounded HDR RGBA16F readback decode (`f16=true`): additive
  *     internal format IDs 64..77 select the 14 standard 2D footprints and
  *     return four IEEE binary16 words (LNS channels use lnstoHalf, LNS-off
  *     linear C/65536 uses exact integer unorm16ToHalf, HDR void-extent keeps
  *     raw half words, LDR void-extent expands (c<<8)|c).  Dual-plane blocks,
  *     non-standard footprints and volume/3D reject loudly.  halfToF32 is the
  *     exact shared binary16->binary32 conversion for nearest TEX/TLD output.
  *   - opt-in bounded compressed-volume slice contract (`volume=true`): only
  *     the 14 standard 2D ASTC footprints (format IDs 16..43, UNORM/sRGB) are
  *     accepted; non-standard volumes (44..59), reserved IDs (60..63), HDR
  *     profile/HDR blocks and dual-plane volume blocks assert `bad` loudly.
  *     Per-texel decode matches the 2D slice contract; volume z-slice/mip
  *     geometry and padded edge blocks are handled by the TMU/ICD path.
  * By default HDR modes/void-extents, dual-plane 4-partition blocks, blocks
  * requiring more than 18 endpoint values, reserved footprint IDs 60..63,
  * illegal encodings and out-of-footprint local coordinates assert `bad` so
  * the TMU faults with code 1 (ILLEGAL_INSTRUCTION) instead of producing
  * garbage.
  */
object AstcDecode {
  private val epRanges = Seq(
    // (max, trits, quints, bits) descending range order
    (255, 0, 0, 8), (191, 1, 0, 6), (159, 0, 1, 5), (127, 0, 0, 7),
    (95, 1, 0, 5), (79, 0, 1, 4), (63, 0, 0, 6), (47, 1, 0, 4),
    (39, 0, 1, 3), (31, 0, 0, 5), (23, 1, 0, 3), (19, 0, 1, 2),
    (15, 0, 0, 4), (11, 1, 0, 2), (9, 0, 1, 1), (7, 0, 0, 3),
    (5, 1, 0, 1), (3, 0, 0, 2), (1, 0, 0, 1)
  )

  private def maskN(n: UInt): UInt = {
    // n is 0..8 for endpoint/weight BISE fields.
    MuxLookup(n, 0.U(16.W))(Seq(
      0.U -> 0.U(16.W), 1.U -> 1.U(16.W), 2.U -> 3.U(16.W),
      3.U -> 7.U(16.W), 4.U -> 15.U(16.W), 5.U -> 31.U(16.W),
      6.U -> 63.U(16.W), 7.U -> 127.U(16.W), 8.U -> 255.U(16.W),
      9.U -> 511.U(16.W)))
  }

  private def sh8(pos: UInt): UInt = {
    if (pos.getWidth >= 8) pos(7, 0) else pos.pad(8)
  }

  private def field(stream: UInt, pos: UInt, n: UInt): UInt = {
    val shifted = (stream >> sh8(pos))(15, 0)
    shifted & maskN(n(3, 0))
  }

  private def fieldC(stream: UInt, pos: UInt, n: Int): UInt = {
    if (n == 0) 0.U(8.W) else (stream >> sh8(pos))(n - 1, 0)
  }

  private def b2(x: Bool): UInt = Mux(x, 1.U(2.W), 0.U(2.W))

  private def decodeTrits(T: UInt): (UInt, UInt, UInt, UInt, UInt) = {
    val T8 = T(7, 0)
    val branchA = T8(4, 2) === 7.U
    val C = Mux(branchA, Cat(T8(7, 5), T8(1, 0)), T8(4, 0)) // 5 bits
    val t4 = Mux(branchA, 2.U(2.W),
      Mux(T8(6, 5) === 3.U, 2.U(2.W), T8(7).asUInt))
    val t3 = Mux(branchA, 2.U(2.W),
      Mux(T8(6, 5) === 3.U, T8(7).asUInt, T8(6, 5)))
    val condA = C(1, 0) === 3.U
    val condB = C(3, 2) === 3.U
    // explicit priority: condA then condB
    val t2v = Mux(condA, 2.U(2.W), Mux(condB, 2.U(2.W), C(4).asUInt))
    val t1 = Mux(condA, C(4).asUInt, Mux(condB, 2.U(2.W), C(3, 2)))
    val c3 = C(3).asUInt
    val c2 = C(2).asUInt
    val c1 = C(1).asUInt
    val c0 = C(0).asUInt
    val t0 = Mux(condA, Cat(c3, c2 & ~c3),
      Mux(condB, C(1, 0), Cat(c1, c0 & ~c1)))
    (t0.pad(2), t1.pad(2), t2v.pad(2), t3.pad(2), t4.pad(2))
  }

  private def decodeQuints(Q: UInt): (UInt, UInt, UInt) = {
    val Q7 = Q(6, 0)
    val special = Q7(2, 1) === 3.U && Q7(6, 5) === 0.U
    val q0 = Q7(0).asUInt
    val q4 = Q7(4).asUInt
    val q3 = Q7(3).asUInt
    val q2s = Cat(q0, q4 & ~q0, q3 & ~q0)
    val branchQ = Q7(2, 1) === 3.U
    val C = Mux(branchQ, Cat(Q7(4, 3), ~Q7(6, 5), q0), Q7(4, 0))
    val q2n = Mux(branchQ, 4.U(3.W), Q7(6, 5))
    val c101 = C(2, 0) === "b101".U
    val q1n = Mux(c101, 4.U(3.W), C(4, 3).pad(3))
    val q0n = Mux(c101, C(4, 3).pad(3), C(2, 0).pad(3))
    (Mux(special, 4.U(3.W), q0n),
      Mux(special, 4.U(3.W), q1n),
      Mux(special, q2s, q2n))
  }

  /** Random-access BISE decode for a 128-bit stream. */
  private def bise(stream: UInt, index: UInt, trit: Bool, quint: Bool,
                   nbits: UInt): UInt = {
    val nb = nbits.pad(16)
    val idx = index.pad(16)
    val bitOnly = (((stream >> sh8(idx * nb))(7, 0)) &
      maskN(nbits)(7, 0))(7, 0)

    // Trit range
    val tBlockBits = 8.U(16.W) + 5.U(16.W) * nb
    val tBase = (idx / 5.U) * tBlockBits
    val tSub = idx % 5.U
    val tm0 = field(stream, tBase, nb)
    val tm1 = field(stream, tBase + nb + 2.U, nb)
    val tm2 = field(stream, tBase + 2.U * nb + 4.U, nb)
    val tm3 = field(stream, tBase + 3.U * nb + 5.U, nb)
    val tm4 = field(stream, tBase + 4.U * nb + 7.U, nb)
    val T = fieldC(stream, tBase + nb, 2).pad(8) |
      (fieldC(stream, tBase + 2.U * nb + 2.U, 2).pad(8) << 2) |
      (fieldC(stream, tBase + 3.U * nb + 4.U, 1).pad(8) << 4) |
      (fieldC(stream, tBase + 4.U * nb + 5.U, 2).pad(8) << 5) |
      (fieldC(stream, tBase + 5.U * nb + 7.U, 1).pad(8) << 7)
    val (tt0, tt1, tt2, tt3, tt4) = decodeTrits(T)
    val tSel = MuxLookup(tSub(2, 0), tt0)(Seq(
      1.U -> tt1, 2.U -> tt2, 3.U -> tt3, 4.U -> tt4))
    val tmSel = MuxLookup(tSub(2, 0), tm0)(Seq(
      1.U -> tm1, 2.U -> tm2, 3.U -> tm3, 4.U -> tm4))
    val nbSh = if (nbits.getWidth >= 4) nbits(3, 0) else nbits.pad(4)
    val tritVal = ((((tSel.pad(16) << nbSh)(15, 0)) | tmSel))(7, 0)

    // Quint range
    val qBlockBits = 7.U(16.W) + 3.U(16.W) * nb
    val qBase = (idx / 3.U) * qBlockBits
    val qSub = idx % 3.U
    val qm0 = field(stream, qBase, nb)
    val qm1 = field(stream, qBase + nb + 3.U, nb)
    val qm2 = field(stream, qBase + 2.U * nb + 5.U, nb)
    val Q = fieldC(stream, qBase + nb, 3).pad(8) |
      (fieldC(stream, qBase + 2.U * nb + 3.U, 2).pad(8) << 3) |
      (fieldC(stream, qBase + 3.U * nb + 5.U, 2).pad(8) << 5)
    val (qq0, qq1, qq2) = decodeQuints(Q)
    val qSel = MuxLookup(qSub(1, 0), qq0)(Seq(1.U -> qq1, 2.U -> qq2))
    val qmSel = MuxLookup(qSub(1, 0), qm0)(Seq(1.U -> qm1, 2.U -> qm2))
    val quintVal = ((((qSel.pad(16) << nbSh)(15, 0)) | qmSel))(7, 0)

    val result = Mux(trit, tritVal, Mux(quint, quintVal, bitOnly))
    result(7, 0)
  }

  private def bitcost(count: UInt, trits: Int, quints: Int,
                      nbits: Int): UInt = {
    val c = count.pad(16)
    val t = if (trits != 0) ((c * 8.U(16.W) + 4.U(16.W)) / 5.U(16.W))
            else 0.U(16.W)
    val q = if (quints != 0) ((c * 7.U(16.W) + 2.U(16.W)) / 3.U(16.W))
            else 0.U(16.W)
    val b = (c * nbits.U(16.W))(15, 0)
    val sum = t + q + b
    sum(15, 0)
  }

  private def repBits(raw: UInt, n: Int, outBits: Int): UInt = {
    var out = 0.U(outBits.W)
    for (i <- 0 until outBits) {
      val src = (n - 1) - (i % n)
      out = Cat(out(outBits - 2, 0), raw(src))
    }
    out
  }

  private def unquantColor(value: UInt, trit: Bool, quint: Bool,
                           nbits: UInt): UInt = {
    val raw = value(7, 0)
    val bitOnly = MuxLookup(nbits, repBits(raw, 8, 8))(Seq(
      1.U -> repBits(raw, 1, 8), 2.U -> repBits(raw, 2, 8),
      3.U -> repBits(raw, 3, 8), 4.U -> repBits(raw, 4, 8),
      5.U -> repBits(raw, 5, 8), 6.U -> repBits(raw, 6, 8),
      7.U -> repBits(raw, 7, 8), 8.U -> repBits(raw, 8, 8)))
    val A = Mux(raw(0), 0x1FF.U(16.W), 0.U(16.W))
    val D = (value >> nbits.pad(4))(7, 0)
    val bBit = raw(1)
    val cBit = raw(2)
    val dBit = raw(3)
    val eBit = raw(4)
    val fBit = raw(5)
    val tritB = MuxLookup(nbits, 0.U(16.W))(Seq(
      1.U -> 0.U(16.W),
      2.U -> Mux(bBit, 0x116.U(16.W), 0.U(16.W)),
      3.U -> (Mux(cBit, 0x10A.U(16.W), 0.U(16.W)) |
        Mux(bBit, 0x85.U(16.W), 0.U(16.W))),
      4.U -> (Mux(dBit, 0x104.U(16.W), 0.U(16.W)) |
        Mux(cBit, 0x82.U(16.W), 0.U(16.W)) |
        Mux(bBit, 0x41.U(16.W), 0.U(16.W))),
      5.U -> (Mux(eBit, 0x102.U(16.W), 0.U(16.W)) |
        Mux(dBit, 0x81.U(16.W), 0.U(16.W)) |
        Mux(cBit, 0x40.U(16.W), 0.U(16.W)) |
        Mux(bBit, 0x20.U(16.W), 0.U(16.W))),
      6.U -> (Mux(fBit, 0x101.U(16.W), 0.U(16.W)) |
        Mux(eBit, 0x80.U(16.W), 0.U(16.W)) |
        Mux(dBit, 0x40.U(16.W), 0.U(16.W)) |
        Mux(cBit, 0x20.U(16.W), 0.U(16.W)) |
        Mux(bBit, 0x10.U(16.W), 0.U(16.W)))
    ))
    val tritC = MuxLookup(nbits, 0.U(16.W))(Seq(
      1.U -> 204.U(16.W), 2.U -> 93.U(16.W), 3.U -> 44.U(16.W),
      4.U -> 22.U(16.W), 5.U -> 11.U(16.W), 6.U -> 5.U(16.W)))
    val quintB = MuxLookup(nbits, 0.U(16.W))(Seq(
      1.U -> 0.U(16.W),
      2.U -> Mux(bBit, 0x10C.U(16.W), 0.U(16.W)),
      3.U -> (Mux(cBit, 0x105.U(16.W), 0.U(16.W)) |
        Mux(bBit, 0x82.U(16.W), 0.U(16.W))),
      4.U -> (Mux(dBit, 0x102.U(16.W), 0.U(16.W)) |
        Mux(cBit, 0x81.U(16.W), 0.U(16.W)) |
        Mux(bBit, 0x40.U(16.W), 0.U(16.W))),
      5.U -> (Mux(eBit, 0x101.U(16.W), 0.U(16.W)) |
        Mux(dBit, 0x80.U(16.W), 0.U(16.W)) |
        Mux(cBit, 0x40.U(16.W), 0.U(16.W)) |
        Mux(bBit, 0x20.U(16.W), 0.U(16.W)))
    ))
    val quintC = MuxLookup(nbits, 0.U(16.W))(Seq(
      1.U -> 113.U(16.W), 2.U -> 54.U(16.W), 3.U -> 26.U(16.W),
      4.U -> 13.U(16.W), 5.U -> 6.U(16.W)))
    val B = Mux(trit, tritB, quintB)
    val C = Mux(trit, tritC, quintC)
    val T = (D.pad(16) * C)(15, 0) + B
    val Tx = T ^ A
    val nonBit = ((A & 0x80.U(16.W)) | ((Tx >> 2) & 0x7F.U(16.W)))(7, 0)
    Mux(trit || quint, nonBit, bitOnly)
  }

  private def unquantWeight(value: UInt, trit: Bool, quint: Bool,
                            nbits: UInt): UInt = {
    val raw = value(7, 0)
    val bitOnly = MuxLookup(nbits, repBits(raw, 5, 6).pad(7))(Seq(
      1.U -> repBits(raw, 1, 6).pad(7), 2.U -> repBits(raw, 2, 6).pad(7),
      3.U -> repBits(raw, 3, 6).pad(7), 4.U -> repBits(raw, 4, 6).pad(7),
      5.U -> repBits(raw, 5, 6).pad(7)))
    val tritSpecial = MuxLookup(raw(1, 0), 63.U(7.W))(Seq(
      0.U -> 0.U(7.W), 1.U -> 32.U(7.W), 2.U -> 63.U(7.W),
      3.U -> 32.U(7.W)))
    val quintSpecial = MuxLookup(raw(2, 0), 63.U(7.W))(Seq(
      0.U -> 0.U(7.W), 1.U -> 16.U(7.W), 2.U -> 32.U(7.W),
      3.U -> 47.U(7.W), 4.U -> 63.U(7.W), 5.U -> 47.U(7.W),
      6.U -> 63.U(7.W), 7.U -> 63.U(7.W)))
    val A = Mux(raw(0), 0x7F.U(16.W), 0.U(16.W))
    val D = (value >> nbits.pad(4))(7, 0)
    val bBit = raw(1)
    val cBit = raw(2)
    val tritB = MuxLookup(nbits, 0.U(16.W))(Seq(
      1.U -> 0.U(16.W),
      2.U -> Mux(bBit, 0x45.U(16.W), 0.U(16.W)),
      3.U -> (Mux(cBit, 0x42.U(16.W), 0.U(16.W)) |
        Mux(bBit, 0x21.U(16.W), 0.U(16.W)))
    ))
    val tritC = MuxLookup(nbits, 0.U(16.W))(Seq(
      1.U -> 50.U(16.W), 2.U -> 23.U(16.W), 3.U -> 11.U(16.W)))
    val quintB = MuxLookup(nbits, 0.U(16.W))(Seq(
      1.U -> 0.U(16.W),
      2.U -> Mux(bBit, 0x42.U(16.W), 0.U(16.W))
    ))
    val quintC = MuxLookup(nbits, 0.U(16.W))(Seq(
      1.U -> 28.U(16.W), 2.U -> 13.U(16.W)))
    val B = Mux(trit, tritB, quintB)
    val C = Mux(trit, tritC, quintC)
    val T = (D.pad(16) * C)(15, 0) + B
    val Tx = T ^ A
    val unq6 = ((A & 0x20.U(16.W)) |
      ((Tx >> 2) & 0x1F.U(16.W)))(5, 0)
    val special = Mux(trit, tritSpecial, quintSpecial)
    val selected = Mux(trit || quint,
      Mux(nbits === 0.U, special, unq6.pad(7)), bitOnly)
    val expanded = Mux(selected > 32.U,
      (selected.pad(8) + 1.U)(6, 0), selected)
    expanded(6, 0)
  }

  private def ldrCem(cem: UInt): Bool = {
    val ok = VecInit(Seq(0, 1, 4, 5, 6, 8, 9, 10, 12, 13).map(v => cem === v.U))
    ok.reduce(_ || _)
  }

  private def epVals(cem: UInt): UInt = {
    val cls = cem(3, 2)
    val plus1 = (cls.pad(3) + 1.U)(2, 0)
    Cat(plus1, 0.U(1.W))
  }

  private def bitTransferSigned(aIn: UInt, bIn: UInt): (SInt, UInt) = {
    val a0 = aIn(7, 0)
    val b0 = bIn(7, 0)
    val bOut = (((b0 >> 1) | (a0 & 0x80.U))(7, 0))
    val a6 = (((a0 >> 1) & 0x3F.U)(5, 0)).pad(9)
    val aSigned = a6.asSInt - Mux(a6(5), 64.S(9.W), 0.S(9.W))
    (aSigned, bOut)
  }

  private def clamp8(x: SInt): UInt = {
    val v = x.pad(12)
    val vu = v.asUInt
    Mux(v < 0.S, 0.U(8.W),
      Mux(v > 255.S, 255.U(8.W), vu(7, 0)))
  }

  private def blueContract(r: SInt, g: SInt, b: SInt, a: SInt):
      (UInt, UInt, UInt, UInt) = {
    val ro = ((r + b) >> 1)
    val go = ((g + b) >> 1)
    (clamp8(ro), clamp8(go), clamp8(b), clamp8(a))
  }

  private def decodeEndpoints(cem: UInt, v: Seq[UInt]):
      (Vec[UInt], Vec[UInt]) = {
    val e0 = Wire(Vec(4, UInt(8.W)))
    val e1 = Wire(Vec(4, UInt(8.W)))
    for (i <- 0 until 4) { e0(i) := 0.U; e1(i) := 0.U }

    def setE0(a: UInt, b: UInt, c: UInt, d: UInt): Unit = {
      e0(0) := a(7, 0); e0(1) := b(7, 0); e0(2) := c(7, 0); e0(3) := d(7, 0)
    }
    def setE1(a: UInt, b: UInt, c: UInt, d: UInt): Unit = {
      e1(0) := a(7, 0); e1(1) := b(7, 0); e1(2) := c(7, 0); e1(3) := d(7, 0)
    }

    // 0: luminance direct
    when(cem === 0.U) {
      setE0(v(0), v(0), v(0), 255.U)
      setE1(v(1), v(1), v(1), 255.U)
    }
    // 1: luminance base+offset
    when(cem === 1.U) {
      val L0 = (((v(0) >> 2) | (v(1) & 0xC0.U))(7, 0))
      val L1raw = L0.pad(9) + (v(1) & 0x3F.U).pad(9)
      val L1 = Mux(L1raw > 255.U, 255.U(9.W), L1raw)(7, 0)
      setE0(L0, L0, L0, 255.U)
      setE1(L1, L1, L1, 255.U)
    }
    // 4: luminance+alpha direct
    when(cem === 4.U) {
      setE0(v(0), v(0), v(0), v(2))
      setE1(v(1), v(1), v(1), v(3))
    }
    // 5: luminance+alpha base+offset
    when(cem === 5.U) {
      val (a0raw, b0) = bitTransferSigned(v(1), v(0))
      val (a2raw, b2) = bitTransferSigned(v(3), v(2))
      val a0s = a0raw.pad(12)
      val a2s = a2raw.pad(12)
      val b0s = b0.pad(12).asSInt
      val b2s = b2.pad(12).asSInt
      setE0(clamp8(b0s), clamp8(b0s), clamp8(b0s), clamp8(b2s))
      setE1(clamp8(b0s + a0s), clamp8(b0s + a0s), clamp8(b0s + a0s),
        clamp8(b2s + a2s))
    }
    // 6: RGB base+scale
    when(cem === 6.U) {
      val v3 = v(3)
      setE0(((v(0) * v3) >> 8)(7, 0), ((v(1) * v3) >> 8)(7, 0),
        ((v(2) * v3) >> 8)(7, 0), 255.U)
      setE1(v(0), v(1), v(2), 255.U)
    }
    // 8 / 12: RGB(A) direct with blue contraction
    when(cem === 8.U || cem === 12.U) {
      val is12 = cem === 12.U
      val s0 = v(0).pad(10) + v(2).pad(10) + v(4).pad(10)
      val s1 = v(1).pad(10) + v(3).pad(10) + v(5).pad(10)
      val a0 = Mux(is12, v(6), 255.U)
      val a1 = Mux(is12, v(7), 255.U)
      val c0 = blueContract(v(1).pad(10).asSInt, v(3).pad(10).asSInt,
        v(5).pad(10).asSInt, a1.pad(10).asSInt)
      val c1 = blueContract(v(0).pad(10).asSInt, v(2).pad(10).asSInt,
        v(4).pad(10).asSInt, a0.pad(10).asSInt)
      setE0(Mux(s1 >= s0, v(0), c0._1), Mux(s1 >= s0, v(2), c0._2),
        Mux(s1 >= s0, v(4), c0._3), Mux(s1 >= s0, a0, c0._4))
      setE1(Mux(s1 >= s0, v(1), c1._1), Mux(s1 >= s0, v(3), c1._2),
        Mux(s1 >= s0, v(5), c1._3), Mux(s1 >= s0, a1, c1._4))
    }
    // 9 / 13: RGB(A) base+offset
    when(cem === 9.U || cem === 13.U) {
      val is13 = cem === 13.U
      val (a0s, b0) = bitTransferSigned(v(1), v(0))
      val (a2s, b2) = bitTransferSigned(v(3), v(2))
      val (a4s, b4) = bitTransferSigned(v(5), v(4))
      val (a6s, b6) = bitTransferSigned(v(7), v(6))
      val alpha0 = Mux(is13, b6, 255.U)
      val sum = a0s + a2s + a4s
      val rPlus = b0.pad(11).asSInt + a0s
      val gPlus = b2.pad(11).asSInt + a2s
      val bPlus = b4.pad(11).asSInt + a4s
      val aPlus = Mux(is13, b6.pad(11).asSInt + a6s, 255.S(12.W))
      val p0 = blueContract(rPlus, gPlus, bPlus, aPlus)
      val p1 = blueContract(b0.pad(11).asSInt, b2.pad(11).asSInt,
        b4.pad(11).asSInt, alpha0.pad(11).asSInt)
      val direct0 = (clamp8(b0.pad(9).asSInt), clamp8(b2.pad(9).asSInt),
        clamp8(b4.pad(9).asSInt), clamp8(alpha0.pad(9).asSInt))
      val direct1 = (clamp8(rPlus), clamp8(gPlus), clamp8(bPlus),
        clamp8(aPlus))
      val pos = sum >= 0.S
      setE0(Mux(pos, direct0._1, p0._1), Mux(pos, direct0._2, p0._2),
        Mux(pos, direct0._3, p0._3), Mux(pos, direct0._4, p0._4))
      setE1(Mux(pos, direct1._1, p1._1), Mux(pos, direct1._2, p1._2),
        Mux(pos, direct1._3, p1._3), Mux(pos, direct1._4, p1._4))
    }
    // 10: RGB base+scale plus two A
    when(cem === 10.U) {
      val v3 = v(3)
      setE0(((v(0) * v3) >> 8)(7, 0), ((v(1) * v3) >> 8)(7, 0),
        ((v(2) * v3) >> 8)(7, 0), v(4))
      setE1(v(0), v(1), v(2), v(5))
    }
    (e0, e1)
  }

  private def shr32(x: UInt, n: Int): UInt =
    if (n == 0) x(31, 0) else Cat(0.U(n.W), x(31, n))
  private def shl32(x: UInt, n: Int): UInt =
    if (n == 0) x(31, 0) else Cat(x(31 - n, 0), 0.U(n.W))

  private def hash52(pIn: UInt): UInt = {
    var p = pIn(31, 0)
    p = p ^ shr32(p, 15)
    p = p - shl32(p, 17)
    p = p + shl32(p, 7)
    p = p + shl32(p, 4)
    p = p ^ shr32(p, 5)
    p = p + shl32(p, 16)
    p = p ^ shr32(p, 7)
    p = p ^ shr32(p, 3)
    p = p ^ shl32(p, 6)
    p = p ^ shr32(p, 17)
    p(31, 0)
  }

  private def selectPartition(seedIn: UInt, xIn: UInt, yIn: UInt,
                              smallBlock: Bool, partM1: UInt): UInt = {
    val x0 = xIn.pad(5)
    val y0 = yIn.pad(5)
    val x = Mux(smallBlock, (x0 +& x0)(4, 0).pad(5), x0)
    val y = Mux(smallBlock, (y0 +& y0)(4, 0).pad(5), y0)
    val threeParts = partM1 === 2.U
    val seed = (seedIn.pad(32) +
      Cat(partM1, 0.U(10.W)).pad(32))(31, 0)
    val rnum = hash52(seed)
    val rawSeed = VecInit(Seq(
      rnum(3, 0), rnum(7, 4), rnum(11, 8), rnum(15, 12),
      rnum(19, 16), rnum(23, 20), rnum(27, 24), rnum(31, 28),
      rnum(21, 18), rnum(25, 22), rnum(29, 26),
      Cat(rnum(1, 0), rnum(31, 30))))
    val squared = VecInit(rawSeed.map { v =>
      val v8 = v.pad(8)
      (v8 * v8)(7, 0)
    })
    val shA = Mux(seed(1), 4.U(4.W), 5.U(4.W))
    val shThree = Mux(threeParts, 6.U(4.W), 5.U(4.W))
    val sh1 = Mux(seed(0), shA, shThree)
    val sh2 = Mux(!seed(0), shA, shThree)
    val sh3 = Mux(seed(4), sh1, sh2)
    val s = Wire(Vec(12, UInt(8.W)))
    for (i <- 0 until 12) {
      val sh = if (i < 8) (if (i % 2 == 0) sh1 else sh2) else sh3
      val sq = squared(i)
      s(i) := ((sq.pad(16) >> sh)(7, 0))
    }
    val aW = ((s(0).pad(16) * x.pad(16))(15, 0) +
      (s(1).pad(16) * y.pad(16))(15, 0) + shr32(rnum, 14))
    val bW = ((s(2).pad(16) * x.pad(16))(15, 0) +
      (s(3).pad(16) * y.pad(16))(15, 0) + shr32(rnum, 10))
    val cW = ((s(4).pad(16) * x.pad(16))(15, 0) +
      (s(5).pad(16) * y.pad(16))(15, 0) + shr32(rnum, 6))
    val dW = ((s(6).pad(16) * x.pad(16))(15, 0) +
      (s(7).pad(16) * y.pad(16))(15, 0) + shr32(rnum, 2))
    val a = aW(5, 0)
    val b = bW(5, 0)
    val c = Mux(partM1 >= 2.U, cW(5, 0), 0.U(5.W))
    val d = Mux(partM1 === 3.U, dW(5, 0), 0.U(5.W))
    val res = WireDefault(0.U(2.W))
    when(a >= b && a >= c && a >= d) {
      res := 0.U
    }.elsewhen(b >= c && b >= d) {
      res := 1.U
    }.elsewhen(c >= d) {
      res := 2.U
    }.otherwise {
      res := 3.U
    }
    res
  }

  private def parseBlockMode(mode: UInt):
      (UInt, UInt, UInt, UInt, Bool) = {
    // returns (Ww, Wh, planes, rho, bad); P returned separately via helper
    val low = mode(1, 0)
    val dp = mode(10)
    val p = mode(9)
    val b3 = mode(3)
    val b2 = mode(2)
    val rho0 = mode(4)
    val b8 = mode(8)
    val b7 = mode(7)
    // low bits != 0 rows
    val lowRho = Cat(mode(1), mode(0), rho0)
    val b38 = Cat(b3, b2)
    val wRow1 = (mode >> 7)(1, 0).pad(5) + 4.U(5.W)
    val hRow1 = (mode >> 5)(1, 0).pad(5) + 2.U(5.W)
    val wRow2 = (mode >> 7)(1, 0).pad(5) + 8.U(5.W)
    val hRow2 = (mode >> 5)(1, 0).pad(5) + 2.U(5.W)
    val wRow3 = (mode >> 5)(1, 0).pad(5) + 2.U(5.W)
    val hRow3 = (mode >> 7)(1, 0).pad(5) + 8.U(5.W)
    val wRow45 = (mode >> 5)(1, 0).pad(5) + 2.U(5.W)
    val hRow4 = Mux(mode(7), 7.U(5.W), 6.U(5.W))
    val wRow5 = Mux(mode(7), 3.U(5.W), 2.U(5.W))
    val hRow5 = (mode >> 5)(1, 0).pad(5) + 2.U(5.W)
    val lowW = Mux(b38 === 0.U, wRow1,
      Mux(b38 === 1.U, wRow2,
        Mux(b38 === 2.U, wRow3,
          Mux(b8, wRow5, wRow45))))
    val lowH = Mux(b38 === 0.U, hRow1,
      Mux(b38 === 1.U, hRow2,
        Mux(b38 === 2.U, hRow3,
          Mux(b8, hRow5, hRow4))))
    // low bits == 0 rows
    val b5 = mode(5)
    val b6 = mode(6)
    val rhoLow0 = Cat(mode(3), mode(2), rho0)
    val w10 = (mode >> 5)(1, 0).pad(5) + 6.U(5.W)
    val h10 = (mode >> 9)(1, 0).pad(5) + 6.U(5.W)
    val row6H = (mode >> 5)(1, 0).pad(5) + 2.U(5.W)
    val row7W = (mode >> 5)(1, 0).pad(5) + 2.U(5.W)
    val w89 = Mux(b5, 10.U(5.W), 6.U(5.W))
    val h89 = Mux(b5, 6.U(5.W), 10.U(5.W))

    val isRow10 = b8 && !b7
    val isRow89 = b8 && b7 && !b6
    val isReserved = b8 && b7 && b6
    val w = WireDefault(0.U(5.W))
    val h = WireDefault(0.U(5.W))
    val rho = WireDefault(0.U(3.W))
    val bad = WireDefault(false.B)
    when(low =/= 0.U) {
      w := lowW
      h := lowH
      rho := lowRho
    }.otherwise {
      when(isRow10) {
        w := w10
        h := h10
        rho := rhoLow0
      }.elsewhen(isRow89) {
        w := w89
        h := h89
        rho := rhoLow0
      }.elsewhen(isReserved) {
        bad := true.B
      }.elsewhen(b8) {
        bad := true.B
      }.otherwise { // b8 == 0
        when(!b7) {
          w := 12.U
          h := row6H
        }.otherwise {
          w := row7W
          h := 12.U
        }
        rho := rhoLow0
      }
    }
    // planes and P
    val dual = Mux(low =/= 0.U, dp,
      Mux(isRow10, false.B, dp))
    val pOut = Mux(low =/= 0.U, p,
      Mux(isRow10, false.B, p))
    val planes = Mux(dual, 2.U(2.W), 1.U(2.W))
    (w, h, planes, rho, bad) // p re-derived below
  }

  private def weightParams(p: Bool, rho: UInt):
      (Bool, Bool, UInt, Bool) = {
    val bad = rho < 2.U
    val trit = Mux(p,
      MuxLookup(rho, false.B)(Seq(
        2.U -> false.B, 3.U -> true.B, 4.U -> false.B,
        5.U -> false.B, 6.U -> true.B, 7.U -> false.B)),
      MuxLookup(rho, false.B)(Seq(
        2.U -> false.B, 3.U -> true.B, 4.U -> false.B,
        5.U -> false.B, 6.U -> true.B, 7.U -> false.B)))
    val quint = Mux(p,
      MuxLookup(rho, false.B)(Seq(
        2.U -> true.B, 3.U -> false.B, 4.U -> false.B,
        5.U -> true.B, 6.U -> false.B, 7.U -> false.B)),
      MuxLookup(rho, false.B)(Seq(
        2.U -> false.B, 3.U -> false.B, 4.U -> false.B,
        5.U -> true.B, 6.U -> false.B, 7.U -> false.B)))
    val bits = Mux(p,
      MuxLookup(rho, 0.U(3.W))(Seq(
        2.U -> 1.U(3.W), 3.U -> 2.U(3.W), 4.U -> 4.U(3.W),
        5.U -> 2.U(3.W), 6.U -> 3.U(3.W), 7.U -> 5.U(3.W))),
      MuxLookup(rho, 0.U(3.W))(Seq(
        2.U -> 1.U(3.W), 3.U -> 0.U(3.W), 4.U -> 2.U(3.W),
        5.U -> 0.U(3.W), 6.U -> 1.U(3.W), 7.U -> 3.U(3.W))))
    (trit, quint, bits, bad)
  }

  private def clamp12(x: SInt): UInt = {
    val v = x.pad(16)
    val vu = v.asUInt
    Mux(v < 0.S(16.W), 0.U(12.W),
      Mux(v > 4095.S(16.W), 4095.U(12.W), vu(11, 0)))
  }

  private def lnsToHalf(cIn: UInt): UInt = {
    val c = cIn.pad(16)(15, 0)
    val e = c(15, 11)
    val m = c(10, 0)
    val mt = Wire(UInt(14.W))
    when(m < 512.U) {
      mt := (m * 3.U).pad(14)
    }.elsewhen(m >= 1536.U) {
      mt := (m * 5.U - 2048.U).pad(14)
    }.otherwise {
      mt := (m * 4.U - 512.U).pad(14)
    }
    val raw = ((e.pad(16) << 10)(15, 0) + mt(13, 3).pad(16))(15, 0)
    Mux(e === 31.U, 0x7BFF.U(16.W), raw)
  }

  /** Exact integer UNORM16 (C/65536) -> IEEE binary16 round-to-nearest-even.
    * Shared by HDR-profile LDR/CEM14-alpha channels and LDR void-extent in
    * the RGBA16F float path. */
  private def unorm16ToHalf(cIn: UInt): UInt = {
    val c = cIn.pad(16)(15, 0)
    val c32 = c.pad(32)
    val k = WireDefault(0.U(5.W))
    for (i <- 0 until 16) { when(c32(i)) { k := i.U(5.W) } }
    val zero = c32 === 0.U
    val sub = k <= 1.U
    val e0 = (k - 1.U)(3, 0)
    val highShift = Mux(k > 10.U, k - 10.U, 1.U(5.W))
    val lowShift = Mux(k <= 10.U, 10.U - k, 0.U(5.W))
    val oneSh = (1.U(32.W) << k)(31, 0)
    val r = (c32 - oneSh)(31, 0)
    val q = (r >> highShift)(31, 0)
    val remMask = ((1.U(32.W) << highShift)(31, 0) - 1.U(32.W))
    val rem = r & remMask
    val halfBit = (1.U(32.W) << (highShift - 1.U))(31, 0)
    val roundUp = (k > 10.U) &&
      ((rem > halfBit) || (rem === halfBit && q(0)))
    val mBase = Mux(k > 10.U, q, (r << lowShift)(31, 0))
    val mRound = (mBase + roundUp.asUInt)(31, 0)
    val carry = mRound >= 1024.U
    val mFinal = Mux(carry, mRound - 1024.U, mRound)(9, 0)
    val eFinal = (e0.pad(5) + carry.asUInt)(4, 0)
    val normal = Cat(0.U(1.W), 0.U(1.W), eFinal(3, 0), mFinal)
    val subMant = (c32 << 8)(9, 0)
    Mux(zero, 0.U(16.W),
      Mux(sub, subMant.pad(16), normal))
  }

  /** Exact IEEE binary16 -> binary32 bit conversion (no float ops).  Handles
    * signed zero, subnormals, infinities and NaN payloads bit-for-bit across
    * the RTL, C++ RefBackend and Python emulator. */
  def halfToF32(hIn: UInt): UInt = {
    val h = hIn.pad(16)(15, 0)
    val sign = h(15)
    val exp = h(14, 10)
    val mant = h(9, 0)
    val k = WireDefault(0.U(4.W))
    for (i <- 0 until 10) { when(mant(i)) { k := i.U(4.W) } }
    val fExpSub = (k.pad(8) + 103.U(8.W))(7, 0)
    val fMantSub = ((mant.pad(32) << (23.U(5.W) - k.pad(5)))(31, 0) &
      0x7FFFFF.U(32.W))(22, 0)
    val subBits = Cat(sign, fExpSub, fMantSub)
    val zeroBits = Cat(sign, 0.U(31.W))
    val subOut = Mux(mant === 0.U, zeroBits, subBits)
    val normBits = Cat(sign, (exp.pad(8) + 112.U(8.W))(7, 0), mant,
      0.U(13.W))
    val infNan = Cat(sign, 255.U(8.W), mant, 0.U(13.W))
    Mux(exp === 0.U, subOut,
      Mux(exp === 31.U, infNan, normBits))
  }

  private def halfToUnorm8(hIn: UInt): UInt = {
    val h = hIn.pad(16)(15, 0)
    val sign = h(15)
    val exp = h(14, 10)
    val mant = h(9, 0)
    val halfLut = Seq(
      1.U -> (1 << 23).U(24.W), 2.U -> (1 << 22).U(24.W),
      3.U -> (1 << 21).U(24.W), 4.U -> (1 << 20).U(24.W),
      5.U -> (1 << 19).U(24.W), 6.U -> (1 << 18).U(24.W),
      7.U -> (1 << 17).U(24.W), 8.U -> (1 << 16).U(24.W),
      9.U -> (1 << 15).U(24.W), 10.U -> (1 << 14).U(24.W),
      11.U -> (1 << 13).U(24.W), 12.U -> (1 << 12).U(24.W),
      13.U -> (1 << 11).U(24.W), 14.U -> (1 << 10).U(24.W))
    val half = MuxLookup(exp, 0.U(24.W))(halfLut)
    val num = ((1024.U(16.W) + mant) * 255.U(8.W)).pad(24)(23, 0)
    val sum = (num + half)(23, 0)
    val sh = (25.U(6.W) - exp.pad(6))(4, 0)
    val shifted = sum >> sh
    val normal = Mux(shifted > 255.U, 255.U(8.W), shifted(7, 0))
    val res = Mux(exp === 0.U, 0.U(8.W),
      Mux(exp >= 15.U, 255.U(8.W), normal))
    Mux(sign, 0.U(8.W), res)
  }

  private def hdrRgbUnpack(v: Seq[UInt]):
      (Vec[UInt], Vec[UInt]) = {
    val v0 = v(0); val v1 = v(1); val v2 = v(2)
    val v3 = v(3); val v4 = v(4); val v5 = v(5)
    val modeval = Cat(v3(7), v2(7), v1(7))
    val majcomp = Cat(v5(7), v4(7))
    val direct = majcomp === 3.U
    val e0 = Wire(Vec(3, UInt(16.W)))
    val e1 = Wire(Vec(3, UInt(16.W)))
    when(direct) {
      e0(0) := (v0.pad(16) << 8)(15, 0)
      e0(1) := (v2.pad(16) << 8)(15, 0)
      e0(2) := ((v4 & 0x7F.U).pad(16) << 9)(15, 0)
      e1(0) := (v1.pad(16) << 8)(15, 0)
      e1(1) := (v3.pad(16) << 8)(15, 0)
      e1(2) := ((v5 & 0x7F.U).pad(16) << 9)(15, 0)
    }.otherwise {
      val bit0 = v2(6); val bit1 = v3(6)
      val bit2 = v4(6); val bit3 = v5(6)
      val bit4 = v4(5); val bit5 = v5(5)
      val ohmod = MuxLookup(modeval, 0.U(8.W))(Seq(
        0.U -> 1.U(8.W), 1.U -> 2.U(8.W), 2.U -> 4.U(8.W),
        3.U -> 8.U(8.W), 4.U -> 16.U(8.W), 5.U -> 32.U(8.W),
        6.U -> 64.U(8.W), 7.U -> 128.U(8.W)))
      def addBit(acc: UInt, cond: Bool, bit: Bool, pos: Int): UInt =
        acc | Mux(cond && bit, (1 << pos).U(16.W), 0.U(16.W))

      var a = (v0 | ((v1 & 0x40.U) << 2)).pad(16)
      var b0 = (v2 & 0x3F.U).pad(16)
      var b1 = (v3 & 0x3F.U).pad(16)
      var c = (v1 & 0x3F.U).pad(16)
      var d0 = (v4 & 0x7F.U).pad(16)
      var d1 = (v5 & 0x7F.U).pad(16)
      a = addBit(a, (ohmod & 0xA4.U) =/= 0.U, bit0, 9)
      a = addBit(a, (ohmod & 0x08.U) =/= 0.U, bit2, 9)
      a = addBit(a, (ohmod & 0x50.U) =/= 0.U, bit4, 9)
      a = addBit(a, (ohmod & 0x50.U) =/= 0.U, bit5, 10)
      a = addBit(a, (ohmod & 0xA0.U) =/= 0.U, bit1, 10)
      a = addBit(a, (ohmod & 0xC0.U) =/= 0.U, bit2, 11)
      c = addBit(c, (ohmod & 0x04.U) =/= 0.U, bit1, 6)
      c = addBit(c, (ohmod & 0xE8.U) =/= 0.U, bit3, 6)
      c = addBit(c, (ohmod & 0x20.U) =/= 0.U, bit2, 7)
      b0 = addBit(b0, (ohmod & 0x5B.U) =/= 0.U, bit0, 6)
      b1 = addBit(b1, (ohmod & 0x5B.U) =/= 0.U, bit1, 6)
      b0 = addBit(b0, (ohmod & 0x12.U) =/= 0.U, bit2, 7)
      b1 = addBit(b1, (ohmod & 0x12.U) =/= 0.U, bit3, 7)
      d0 = addBit(d0, (ohmod & 0xAF.U) =/= 0.U, bit4, 5)
      d1 = addBit(d1, (ohmod & 0xAF.U) =/= 0.U, bit5, 5)
      d0 = addBit(d0, (ohmod & 0x05.U) =/= 0.U, bit2, 6)
      d1 = addBit(d1, (ohmod & 0x05.U) =/= 0.U, bit3, 6)

      val dbits = MuxLookup(modeval, 7.U(4.W))(Seq(
        0.U -> 7.U(4.W), 1.U -> 6.U(4.W), 2.U -> 7.U(4.W),
        3.U -> 6.U(4.W), 4.U -> 5.U(4.W), 5.U -> 6.U(4.W),
        6.U -> 5.U(4.W), 7.U -> 6.U(4.W)))
      val dmask = MuxLookup(dbits, 0x7F.U(16.W))(Seq(
        5.U -> 0x1F.U(16.W), 6.U -> 0x3F.U(16.W),
        7.U -> 0x7F.U(16.W)))
      val dsub = MuxLookup(dbits, 128.U(16.W))(Seq(
        5.U -> 32.U(16.W), 6.U -> 64.U(16.W),
        7.U -> 128.U(16.W)))
      def sextDyn(x: UInt): SInt = {
        val low = x.pad(16) & dmask
        val sign = MuxLookup(dbits, false.B)(Seq(
          5.U -> x(4), 6.U -> x(5), 7.U -> x(6)))
        val res = Wire(SInt(16.W))
        res := low.asSInt - Mux(sign, dsub.asSInt, 0.S(16.W))
        res
      }
      val d0s = sextDyn(d0)
      val d1s = sextDyn(d1)
      val vsh = MuxLookup(modeval, 3.U(3.W))(Seq(
        0.U -> 3.U(3.W), 1.U -> 3.U(3.W), 2.U -> 2.U(3.W),
        3.U -> 2.U(3.W), 4.U -> 1.U(3.W), 5.U -> 1.U(3.W),
        6.U -> 0.U(3.W), 7.U -> 0.U(3.W)))
      val mult = MuxLookup(vsh, 1.U(17.W))(Seq(
        0.U -> 1.U(17.W), 1.U -> 2.U(17.W), 2.U -> 4.U(17.W),
        3.U -> 8.U(17.W)))
      val aS = Wire(SInt(17.W)); aS := (a * mult)(15, 0).asSInt
      val b0S = Wire(SInt(17.W)); b0S := (b0 * mult)(15, 0).asSInt
      val b1S = Wire(SInt(17.W)); b1S := (b1 * mult)(15, 0).asSInt
      val cS = Wire(SInt(17.W)); cS := (c * mult)(15, 0).asSInt
      val d0S = Wire(SInt(17.W)); d0S :=
        (d0s * mult.asSInt)(15, 0).asSInt
      val d1S = Wire(SInt(17.W)); d1S :=
        (d1s * mult.asSInt)(15, 0).asSInt
      val red1 = clamp12(aS)
      val green1 = clamp12(aS - b0S)
      val blue1 = clamp12(aS - b1S)
      val red0 = clamp12(aS - cS)
      val green0 = clamp12(aS - b0S - cS - d0S)
      val blue0 = clamp12(aS - b1S - cS - d1S)
      val sw1 = majcomp === 1.U
      val sw2 = majcomp === 2.U
      val r0 = Mux(sw1, green0, Mux(sw2, blue0, red0))
      val g0 = Mux(sw1, red0, green0)
      val b0f = Mux(sw1, blue0, Mux(sw2, red0, blue0))
      val r1 = Mux(sw1, green1, Mux(sw2, blue1, red1))
      val g1 = Mux(sw1, red1, green1)
      val b1f = Mux(sw1, blue1, Mux(sw2, red1, blue1))
      e0(0) := Cat(r0, 0.U(4.W))
      e0(1) := Cat(g0, 0.U(4.W))
      e0(2) := Cat(b0f, 0.U(4.W))
      e1(0) := Cat(r1, 0.U(4.W))
      e1(1) := Cat(g1, 0.U(4.W))
      e1(2) := Cat(b1f, 0.U(4.W))
    }
    (e0, e1)
  }

  private def hdrRgboUnpack(v: Seq[UInt]):
      (Vec[UInt], Vec[UInt]) = {
    val v0 = v(0); val v1 = v(1); val v2 = v(2); val v3 = v(3)
    val modeval = Cat(v2(7), v1(7), v0(7), v0(6))
    val lowClass = (modeval & 0xC.U) =/= 0xC.U
    val majcomp = Wire(UInt(2.W))
    val mode = Wire(UInt(3.W))
    when(lowClass) {
      majcomp := modeval(3, 2)
      mode := modeval(1, 0)
    }.elsewhen(modeval =/= 0xF.U) {
      majcomp := modeval(1, 0)
      mode := 4.U
    }.otherwise {
      majcomp := 0.U
      mode := 5.U
    }
    val bit0 = v1(6); val bit1 = v1(5)
    val bit2 = v2(6); val bit3 = v2(5)
    val bit4 = v3(7); val bit5 = v3(6); val bit6 = v3(5)
    val ohm = MuxLookup(mode, 0.U(8.W))(Seq(
      0.U -> 1.U(8.W), 1.U -> 2.U(8.W), 2.U -> 4.U(8.W),
      3.U -> 8.U(8.W), 4.U -> 16.U(8.W), 5.U -> 32.U(8.W)))
    def addBit(acc: UInt, cond: Bool, bit: Bool, pos: Int): UInt =
      acc | Mux(cond && bit, (1 << pos).U(16.W), 0.U(16.W))
    def cond(mask: Int): Bool = (ohm & mask.U) =/= 0.U
    var red = (v0 & 0x3F.U).pad(16)
    var green = (v1 & 0x1F.U).pad(16)
    var blue = (v2 & 0x1F.U).pad(16)
    var scale = (v3 & 0x1F.U).pad(16)
    green = addBit(green, cond(0x30), bit0, 6)
    green = addBit(green, cond(0x3A), bit1, 5)
    blue = addBit(blue, cond(0x30), bit2, 6)
    blue = addBit(blue, cond(0x3A), bit3, 5)
    scale = addBit(scale, cond(0x3D), bit6, 5)
    scale = addBit(scale, cond(0x2D), bit5, 6)
    scale = addBit(scale, cond(0x04), bit4, 7)
    red = addBit(red, cond(0x3B), bit4, 6)
    red = addBit(red, cond(0x04), bit3, 6)
    red = addBit(red, cond(0x10), bit5, 7)
    red = addBit(red, cond(0x0F), bit2, 7)
    red = addBit(red, cond(0x05), bit1, 8)
    red = addBit(red, cond(0x0A), bit0, 8)
    red = addBit(red, cond(0x05), bit0, 9)
    red = addBit(red, cond(0x02), bit6, 9)
    red = addBit(red, cond(0x01), bit3, 10)
    red = addBit(red, cond(0x02), bit5, 10)
    val mult = MuxLookup(mode, 0.U(16.W))(Seq(
      0.U -> 2.U(16.W), 1.U -> 2.U(16.W), 2.U -> 4.U(16.W),
      3.U -> 8.U(16.W), 4.U -> 16.U(16.W), 5.U -> 32.U(16.W)))
    val rMul = (red * mult)(15, 0)
    val gMul = (green * mult)(15, 0)
    val bMul = (blue * mult)(15, 0)
    val scMul = (scale * mult)(15, 0)
    val diff = mode =/= 5.U
    val rS = rMul.pad(17).asSInt
    val gS = Mux(diff, rS - gMul.pad(17).asSInt, gMul.pad(17).asSInt)
    val bS = Mux(diff, rS - bMul.pad(17).asSInt, bMul.pad(17).asSInt)
    val scS = scMul.pad(17).asSInt
    val sw1 = majcomp === 1.U
    val sw2 = majcomp === 2.U
    val rFinal = Mux(sw1, gS, Mux(sw2, bS, rS))
    val gFinal = Mux(sw1, rS, gS)
    val bFinal = Mux(sw1, bS, Mux(sw2, rS, bS))
    val r0 = clamp12(rFinal - scS)
    val g0 = clamp12(gFinal - scS)
    val b0 = clamp12(bFinal - scS)
    val r1 = clamp12(rFinal)
    val g1 = clamp12(gFinal)
    val b1 = clamp12(bFinal)
    val e0 = Wire(Vec(3, UInt(16.W)))
    val e1 = Wire(Vec(3, UInt(16.W)))
    e0(0) := Cat(r0, 0.U(4.W))
    e0(1) := Cat(g0, 0.U(4.W))
    e0(2) := Cat(b0, 0.U(4.W))
    e1(0) := Cat(r1, 0.U(4.W))
    e1(1) := Cat(g1, 0.U(4.W))
    e1(2) := Cat(b1, 0.U(4.W))
    (e0, e1)
  }

  private def hdrAlphaUnpack(v6In: UInt, v7In: UInt): (UInt, UInt) = {
    // MATCHES the specification's ((v7 >> 6) & 2): the high bit of v7 is
    // mode bit 1 (and the high bit of v6 is mode bit 0).
    val modeval = Cat(v7In(7), v6In(7))
    val v6 = WireDefault((v6In & 0x7F.U).pad(8))
    val v7 = WireDefault((v7In & 0x7F.U).pad(8))
    val out0 = Wire(UInt(16.W))
    val out1 = Wire(UInt(16.W))
    when(modeval === 3.U) {
      out0 := (v6.pad(16) << 9)(15, 0)
      out1 := (v7.pad(16) << 9)(15, 0)
    }.otherwise {
      val v7shift = MuxLookup(modeval, 0.U(16.W))(Seq(
        0.U -> (v7.pad(16) << 1)(15, 0),
        1.U -> (v7.pad(16) << 2)(15, 0),
        2.U -> (v7.pad(16) << 3)(15, 0)))
      val v6b = ((v6.pad(16) | (v7shift & 0x780.U)))(15, 0)
      val mask7 = MuxLookup(modeval, 0x07.U(8.W))(Seq(
        0.U -> 0x3F.U(8.W), 1.U -> 0x1F.U(8.W),
        2.U -> 0x0F.U(8.W), 3.U -> 0x07.U(8.W)))
      val bias = MuxLookup(modeval, 0x20.U(8.W))(Seq(
        0.U -> 0x20.U(8.W), 1.U -> 0x10.U(8.W),
        2.U -> 0x08.U(8.W), 3.U -> 0x04.U(8.W)))
      val v7m = v7 & mask7
      // Offset-binary to two's-complement: XOR the bias bit before subtracting.
      val v7s = (v7m ^ bias).pad(16).asSInt - bias.pad(16).asSInt
      val mult = MuxLookup(modeval, 16.U(16.W))(Seq(
        0.U -> 16.U(16.W), 1.U -> 8.U(16.W),
        2.U -> 4.U(16.W), 3.U -> 2.U(16.W)))
      val v6sh = (v6b * mult)(15, 0)
      val v7sh = Wire(SInt(16.W))
      v7sh := v7s * mult.asSInt
      val y = v6sh(11, 0).pad(16).asSInt + v7sh.pad(17)
      out0 := Cat(v6sh(11, 0), 0.U(4.W))
      out1 := Cat(clamp12(y), 0.U(4.W))
    }
    (out0, out1)
  }

  private def decodeEndpointsExt(cem: UInt, v: Seq[UInt], srgb: Bool,
                                 hdr: Bool):
      (Vec[UInt], Vec[UInt], Vec[Bool]) = {
    val e0 = Wire(Vec(4, UInt(16.W)))
    val e1 = Wire(Vec(4, UInt(16.W)))
    val lns = Wire(Vec(4, Bool()))
    for (i <- 0 until 4) {
      e0(i) := 0.U
      e1(i) := 0.U
      lns(i) := false.B
    }
    val (ldr0, ldr1) = decodeEndpoints(cem, v)
    when(ldrCem(cem)) {
      for (ch <- 0 until 4) {
        if (ch != 3) {
          e0(ch) := Mux(srgb, Cat(ldr0(ch), 0x80.U(8.W)),
            Cat(ldr0(ch), ldr0(ch)))
          e1(ch) := Mux(srgb, Cat(ldr1(ch), 0x80.U(8.W)),
            Cat(ldr1(ch), ldr1(ch)))
        } else {
          e0(ch) := Cat(ldr0(ch), ldr0(ch))
          e1(ch) := Cat(ldr1(ch), ldr1(ch))
        }
      }
    }
    when(cem === 2.U) {
      val v0 = v(0); val v1 = v(1)
      val ge = v1 >= v0
      val y0 = Mux(ge, (v0.pad(16) << 4)(15, 0),
        ((v1.pad(16) << 4)(15, 0) + 8.U)(15, 0))
      val y1 = Mux(ge, (v1.pad(16) << 4)(15, 0),
        ((v0.pad(16) << 4)(15, 0) - 8.U)(15, 0))
      for (ch <- 0 until 3) {
        e0(ch) := (y0 << 4)(15, 0)
        e1(ch) := (y1 << 4)(15, 0)
        lns(ch) := true.B
      }
      e0(3) := 0x7800.U(16.W)
      e1(3) := 0x7800.U(16.W)
      lns(3) := true.B
    }.elsewhen(cem === 3.U) {
      val v0 = v(0); val v1 = v(1)
      val modeBit = v0(7)
      val y0 = Mux(modeBit,
        (((v1 & 0xE0.U).pad(16) << 4)(15, 0) |
          ((v0 & 0x7F.U).pad(16) << 2)(15, 0)),
        (((v1 & 0xF0.U).pad(16) << 4)(15, 0) |
          ((v0 & 0x7F.U).pad(16) << 1)(15, 0)))
      val d = Mux(modeBit, ((v1 & 0x1F.U).pad(16) << 2)(15, 0),
        ((v1 & 0x0F.U).pad(16) << 1)(15, 0))
      val sum = (y0 + d)(15, 0)
      val y1 = Mux(sum > 0xFFF.U, 0xFFF.U(16.W), sum)
      for (ch <- 0 until 3) {
        e0(ch) := (y0 << 4)(15, 0)
        e1(ch) := (y1 << 4)(15, 0)
        lns(ch) := true.B
      }
      e0(3) := 0x7800.U(16.W)
      e1(3) := 0x7800.U(16.W)
      lns(3) := true.B
    }.elsewhen(cem === 7.U) {
      val (r0, r1) = hdrRgboUnpack(v)
      for (ch <- 0 until 3) {
        e0(ch) := r0(ch)
        e1(ch) := r1(ch)
        lns(ch) := true.B
      }
      e0(3) := 0x7800.U(16.W)
      e1(3) := 0x7800.U(16.W)
      lns(3) := true.B
    }.elsewhen(cem === 11.U || cem === 14.U || cem === 15.U) {
      val (r0, r1) = hdrRgbUnpack(v)
      for (ch <- 0 until 3) {
        e0(ch) := r0(ch)
        e1(ch) := r1(ch)
        lns(ch) := true.B
      }
      when(cem === 11.U) {
        e0(3) := 0x7800.U(16.W)
        e1(3) := 0x7800.U(16.W)
        lns(3) := true.B
      }.elsewhen(cem === 14.U) {
        e0(3) := (v(6).pad(16) * 257.U)(15, 0)
        e1(3) := (v(7).pad(16) * 257.U)(15, 0)
        lns(3) := false.B
      }.otherwise {
        val (a0, a1) = hdrAlphaUnpack(v(6), v(7))
        e0(3) := a0
        e1(3) := a1
        lns(3) := true.B
      }
    }
    (e0, e1, lns)
  }

  /** Decode one texel from a 128-bit ASTC block.  Returns four 16-bit
    * channels (low 8 bits zero-extended for the RGBA8/HDR-to-UNORM8 paths;
    * binary16 words when `f16` is set) plus the loud-fault flag. */
  def apply(block: UInt, fmt: UInt, localX: UInt, localY: UInt, hdr: Bool,
            volume: Bool = false.B, f16: Bool = false.B):
      (UInt, UInt, UInt, UInt, Bool) = {
    val isHdrF16Id = fmt >= 64.U && fmt <= 77.U
    val fmapped = Mux(isHdrF16Id, MuxLookup(fmt, 16.U(8.W))(Seq(
      64.U -> 16.U(8.W), 65.U -> 18.U(8.W), 66.U -> 20.U(8.W),
      67.U -> 22.U(8.W), 68.U -> 24.U(8.W), 69.U -> 26.U(8.W),
      70.U -> 28.U(8.W), 71.U -> 30.U(8.W), 72.U -> 32.U(8.W),
      73.U -> 34.U(8.W), 74.U -> 36.U(8.W), 75.U -> 38.U(8.W),
      76.U -> 40.U(8.W), 77.U -> 42.U(8.W))), fmt)
    val hdrEff = hdr || f16
    val f16FmtOk = (fmt >= 16.U && fmt <= 43.U) ||
      (fmt >= 64.U && fmt <= 77.U)
    val f16Bad = f16 && !f16FmtOk
    val srgb = fmapped(0) && !hdrEff && !f16
    val volumeBad = volume &&
      (hdrEff || f16 || fmt < 16.U || fmt > 43.U)
    val bw = MuxLookup(fmapped, 4.U(4.W))(Seq(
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
      59.U -> 11.U(4.W)))
    val bh = MuxLookup(fmapped, 4.U(4.W))(Seq(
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
      59.U -> 11.U(4.W)))

    val mode = block(10, 0)
    val isVoid = mode(8, 0) === "h1fc".U

    // ------------------------- void-extent path -------------------------
    val voidReservedBad = block(11, 10) =/= 3.U
    val voidHdr = block(9)
    val voidHdrBad = voidHdr && !hdrEff
    val minS = block(24, 12)
    val maxS = block(37, 25)
    val minT = block(50, 38)
    val maxT = block(63, 51)
    val allOnes = minS === 0x1FFF.U && maxS === 0x1FFF.U &&
      minT === 0x1FFF.U && maxT === 0x1FFF.U
    val extentBad = !allOnes && (minS >= maxS || minT >= maxT)
    val voidBad = voidReservedBad || voidHdrBad || extentBad
    val hdrVoidRaw = Wire(Vec(4, UInt(16.W)))
    val hdrVoidCols = Wire(Vec(4, UInt(8.W)))
    val ldrVoidByte = Wire(Vec(4, UInt(8.W)))
    for (i <- 0 until 4) {
      hdrVoidRaw(i) := block(64 + 16 * i + 15, 64 + 16 * i)
      hdrVoidCols(i) := halfToUnorm8(hdrVoidRaw(i))
      ldrVoidByte(i) := block(64 + 16 * i + 15, 64 + 16 * i + 8)
    }
    val vR8 = Mux(voidHdr, hdrVoidCols(0), ldrVoidByte(0))
    val vG8 = Mux(voidHdr, hdrVoidCols(1), ldrVoidByte(1))
    val vB8 = Mux(voidHdr, hdrVoidCols(2), ldrVoidByte(2))
    val vA8 = Mux(voidHdr, hdrVoidCols(3), ldrVoidByte(3))
    val vR16 = Mux(voidHdr, hdrVoidRaw(0),
      unorm16ToHalf(Cat(ldrVoidByte(0), ldrVoidByte(0))))
    val vG16 = Mux(voidHdr, hdrVoidRaw(1),
      unorm16ToHalf(Cat(ldrVoidByte(1), ldrVoidByte(1))))
    val vB16 = Mux(voidHdr, hdrVoidRaw(2),
      unorm16ToHalf(Cat(ldrVoidByte(2), ldrVoidByte(2))))
    val vA16 = Mux(voidHdr, hdrVoidRaw(3),
      unorm16ToHalf(Cat(ldrVoidByte(3), ldrVoidByte(3))))

    // ------------------------- block mode path --------------------------
    val (wParsed, hParsed, planes, rho, modeBad0) = parseBlockMode(mode)
    val dp = mode(10)
    val lowBits = mode(1, 0)
    val isRow10Parsed = lowBits === 0.U && mode(8) && !mode(7)
    val dualParsed = Mux(lowBits =/= 0.U, dp, Mux(isRow10Parsed, false.B, dp))
    val pParsed = Mux(lowBits =/= 0.U, mode(9),
      Mux(isRow10Parsed, false.B, mode(9)))
    val (wTrit, wQuint, wNbits, rangeBad0) =
      weightParams(pParsed, rho)
    val gridBad = wParsed === 0.U || hParsed === 0.U ||
      wParsed > bw || hParsed > bh
    val gridCount = (wParsed.pad(8) * hParsed.pad(8))(7, 0)
    val numWeights = (gridCount.pad(9) * planes.pad(9))(8, 0)
    val wCostT = Mux(wTrit,
      ((numWeights.pad(16) * 8.U(16.W) + 4.U(16.W)) / 5.U(16.W)),
      0.U(16.W))
    val wCostQ = Mux(wQuint,
      ((numWeights.pad(16) * 7.U(16.W) + 2.U(16.W)) / 3.U(16.W)),
      0.U(16.W))
    val wCostB = (numWeights.pad(16) * wNbits.pad(16))(15, 0)
    val weightBitsV = (wCostT + wCostQ + wCostB)(11, 0)
    val weightsBad = numWeights > 64.U || weightBitsV > 96.U ||
      weightBitsV < 24.U

    // ------------------------- configuration ---------------------------
    val partM1 = block(12, 11)
    val isThreeParts = partM1 === 2.U
    val isFourParts = partM1 === 3.U
    val isMulti = partM1 =/= 0.U
    // Dual-plane weights with four partitions are an illegal block; the
    // bounded compressed-volume contract also rejects all dual-plane blocks.
    val partBad = (isFourParts && dualParsed) ||
      ((volume || f16) && dualParsed)

    // Endpoint CEM / config bits (generic 2/3/4-partition class/M layout).
    val cemSingle = block(16, 13)
    val selector = block(24, 23)
    val sharedCem = block(28, 25)
    val highSize = Mux(isFourParts, 8.U(4.W),
      Mux(isThreeParts, 5.U(4.W), 2.U(4.W)))
    val weightStartWide = 128.U(13.W) - weightBitsV.pad(13)
    val highPosWide = weightStartWide - highSize.pad(13)
    val highPosOk = highPosWide >= 0.U && highPosWide < 128.U
    val highRaw = Mux(highPosOk, (block >> sh8(highPosWide))(7, 0),
      0.U(8.W))
    val highBits = Mux(isFourParts, highRaw,
      Mux(isThreeParts, highRaw & 0x1F.U(8.W), highRaw & 3.U(8.W)))
    val encType = Cat(highBits, block(28, 23))
    val c0et = encType(2)
    val c1et = encType(3)
    val c2et = encType(4)
    val c3et = encType(5)
    val m0et = Mux(isFourParts, encType(7, 6),
      Mux(isThreeParts, encType(6, 5), encType(5, 4)))
    val m1et = Mux(isFourParts, encType(9, 8),
      Mux(isThreeParts, encType(8, 7), encType(7, 6)))
    val m2et = Mux(isFourParts, encType(11, 10), encType(10, 9))
    val m3et = encType(13, 12)
    val baseClass = selector - 1.U
    val class0 = (baseClass + c0et)(1, 0)
    val class1 = (baseClass + c1et)(1, 0)
    val class2 = (baseClass + c2et)(1, 0)
    val class3 = (baseClass + c3et)(1, 0)
    val cemMulti0 = Cat(class0, m0et)
    val cemMulti1 = Cat(class1, m1et)
    val cemMulti2 = Cat(class2, m2et)
    val cemMulti3 = Cat(class3, m3et)
    val cem0 = Mux(isMulti,
      Mux(selector === 0.U, sharedCem, cemMulti0), cemSingle)
    val cem1 = Mux(isMulti,
      Mux(selector === 0.U, sharedCem, cemMulti1), cemSingle)
    val cem2 = Mux(isThreeParts || isFourParts,
      Mux(selector === 0.U, sharedCem, cemMulti2), cem0)
    val cem3 = Mux(isFourParts,
      Mux(selector === 0.U, sharedCem, cemMulti3), cem0)
    val configBottom = Mux(isMulti, 29.U(6.W), 17.U(6.W))
    val extraCem = Mux(isMulti && selector =/= 0.U, highSize, 0.U(4.W))
    def cemOk(c: UInt): Bool = hdrEff || ldrCem(c)
    val cemBad = !cemOk(cem0) || (isMulti && !cemOk(cem1)) ||
      ((isThreeParts || isFourParts) && !cemOk(cem2)) ||
      (isFourParts && !cemOk(cem3))
    val n0 = epVals(cem0)
    val n1 = epVals(cem1)
    val n2 = epVals(cem2)
    val n3 = epVals(cem3)
    val totalVals = (n0.pad(6) + Mux(isMulti, n1.pad(6), 0.U(6.W)) +
      Mux(isThreeParts || isFourParts, n2.pad(6), 0.U(6.W)) +
      Mux(isFourParts, n3.pad(6), 0.U(6.W)))
    val valsBad = totalVals > 18.U(6.W)
    val reservedExtra = extraCem.pad(6) + Mux(dualParsed, 2.U(6.W),
      0.U(6.W))
    val nonEndTotal = configBottom.pad(9) + reservedExtra.pad(9) +
      weightBitsV.pad(9)
    val remainingBad = nonEndTotal > 128.U
    val remainingRaw = 128.U(9.W) - nonEndTotal
    val remaining = remainingRaw(7, 0)

    // endpoint range selection
    val epCosts = epRanges.map { case (_, t, q, b) =>
      bitcost(totalVals.pad(6), t, q, b)
    }
    val fitVec = VecInit(epCosts.map(c => c <= remaining.pad(12)))
    val anyFit = fitVec.reduce(_ || _)
    val epIdx = PriorityEncoder(fitVec)
    val epTrit = VecInit(epRanges.map(r => (r._2 != 0).B))(epIdx)
    val epQuint = VecInit(epRanges.map(r => (r._3 != 0).B))(epIdx)
    val epNbits = VecInit(epRanges.map(r => r._4.U(4.W)))(epIdx)
    val inBitsBad = remaining <
      ((13.U(12.W) * totalVals.pad(12) + 4.U) / 5.U)(7, 0)
    val epBad = !anyFit || inBitsBad

    // CCS
    val ccsPosWide = 128.U(13.W) - weightBitsV.pad(13) -
      extraCem.pad(13) - 2.U(13.W)
    val ccsPos = Mux(ccsPosWide < 128.U, ccsPosWide(7, 0), 0.U(8.W))
    val ccsBad = dualParsed &&
      (ccsPosWide < configBottom.pad(13) || ccsPosWide >= 128.U)
    val ccs = Mux(dualParsed,
      Mux(ccsBad, 0.U(2.W), (block >> sh8(ccsPosWide))(1, 0)), 0.U(2.W))

    // partition selection
    val smallBlock = (bw.pad(6) * bh.pad(6)) < 31.U
    val partIdx = selectPartition(block(22, 13), localX, localY,
      smallBlock, partM1)
    val partIs1 = isMulti && partIdx === 1.U
    val partIs2 = (isThreeParts || isFourParts) && partIdx === 2.U
    val partIs3 = isFourParts && partIdx === 3.U
    val cemSel = Mux(partIs3, cem3,
      Mux(partIs2, cem2, Mux(partIs1, cem1, cem0)))
    val nSel = Mux(partIs3, n3,
      Mux(partIs2, n2, Mux(partIs1, n1, n0)))
    val offset1 = n0.pad(6)
    val offset2 = offset1 + n1.pad(6)
    val offset3 = offset2 + n2.pad(6)
    val epOffset = Mux(partIs3, offset3,
      Mux(partIs2, offset2, Mux(partIs1, offset1, 0.U(6.W))))

    // ------------------------- weights -------------------------------
    val rev = VecInit(block.asBools.reverse).asUInt
    val wbitsSafe = Mux(weightBitsV > 120.U, 120.U(7.W),
      weightBitsV(6, 0))
    val wMask = (((1.U(128.W) << wbitsSafe)(127, 0)) - 1.U(128.W))
    val wstream = rev & wMask

    val xW = localX.pad(5)
    val yW = localY.pad(5)
    def infillScale(b: UInt): UInt = MuxLookup(b, 342.U(16.W))(Seq(
      4.U -> 342.U(16.W), 5.U -> 256.U(16.W), 6.U -> 205.U(16.W),
      7.U -> 171.U(16.W), 8.U -> 146.U(16.W), 9.U -> 128.U(16.W),
      10.U -> 114.U(16.W), 11.U -> 102.U(16.W), 12.U -> 93.U(16.W)))
    val Dw = infillScale(bw)
    val Dh = infillScale(bh)
    val cs = (Dw * xW.pad(16))(15, 0)
    val ct = (Dh * yW.pad(16))(15, 0)
    val gsFull = (cs.pad(20) * (wParsed - 1.U).pad(20))(19, 0) + 32.U(20.W)
    val gtFull = (ct.pad(20) * (hParsed - 1.U).pad(20))(19, 0) + 32.U(20.W)
    val gs = (gsFull >> 6)(9, 0)
    val gt = (gtFull >> 6)(9, 0)
    val js = gs(8, 4)
    val fs = gs(3, 0)
    val jt = gt(8, 4)
    val ft = gt(3, 0)
    val js1 = Mux(js + 1.U >= wParsed, wParsed - 1.U, js + 1.U)
    val jt1 = Mux(jt + 1.U >= hParsed, hParsed - 1.U, jt + 1.U)
    val loc00 = ((jt.pad(8) * wParsed.pad(8))(15, 0) + js.pad(8))(7, 0)
    val loc01 = ((jt.pad(8) * wParsed.pad(8))(15, 0) + js1.pad(8))(7, 0)
    val loc10 = ((jt1.pad(8) * wParsed.pad(8))(15, 0) + js.pad(8))(7, 0)
    val loc11 = ((jt1.pad(8) * wParsed.pad(8))(15, 0) + js1.pad(8))(7, 0)
    val locVec = Seq(loc00, loc01, loc10, loc11)

    val w11 = ((fs.pad(5) * ft.pad(5) + 8.U(5.W)) >> 4)(3, 0)
    val w10 = (ft.pad(5) - w11.pad(5))(3, 0)
    val w01 = (fs.pad(5) - w11.pad(5))(3, 0)
    val w00 = (16.U(6.W) - fs.pad(6) - ft.pad(6) + w11.pad(6))(4, 0)

    val planeW = (0 until 2).map { pl =>
      val cornerW = locVec.zip(Seq(w00, w01, w10, w11)).map {
        case (loc, wc) =>
          val idx = (((loc.pad(8) * planes.pad(8))(15, 0) + pl.U)(7, 0))
          val raw = bise(wstream, idx, wTrit, wQuint, wNbits)
          val pq = unquantWeight(raw, wTrit, wQuint, wNbits)
          (pq.pad(16) * wc.pad(16))(15, 0)
      }
      val sum = cornerW.map(_.pad(20)).reduce(_ + _) + 8.U(20.W)
      ((sum >> 4)(6, 0))
    }
    val w0 = planeW(0)
    val w1 = planeW(1)

    // ------------------------- endpoints -----------------------------
    val remSafe = Mux(remainingBad, 120.U(7.W), remaining(6, 0))
    val eMask = (((1.U(128.W) << remSafe)(127, 0)) - 1.U(128.W))
    val estream = (block >> configBottom(5, 0)) & eMask
    val epRaw = (0 until 8).map { k =>
      val idx = (epOffset + k.U)(4, 0)
      val raw = bise(estream, idx, epTrit, epQuint, epNbits)
      unquantColor(raw, epTrit, epQuint, epNbits)
    }
    val (e0, e1, lns) = decodeEndpointsExt(cemSel, epRaw, srgb, hdrEff)

    // ------------------------- interpolation -------------------------
    val out8 = Wire(Vec(4, UInt(8.W)))
    val out16 = Wire(Vec(4, UInt(16.W)))
    for (ch <- 0 until 4) {
      val wSel = Mux(dualParsed && ccs === ch.U, w1, w0).pad(8)
      val inv = (64.U(8.W) - wSel)
      val p0 = ((e0(ch).pad(25) * inv.pad(25)))(24, 0)
      val p1 = ((e1(ch).pad(25) * wSel.pad(25)))(24, 0)
      val sum = p0.pad(26) + p1.pad(26) + 32.U(26.W)
      val c16 = (sum >> 6)(15, 0)
      val h = lnsToHalf(c16)
      val lin16 = unorm16ToHalf(c16)
      out8(ch) := Mux(lns(ch), halfToUnorm8(h), c16(15, 8))
      out16(ch) := Mux(lns(ch), h, lin16)
    }

    val nonVoidBad = modeBad0 || rangeBad0 || gridBad || weightsBad ||
      partBad || cemBad || valsBad || remainingBad || epBad || ccsBad ||
      volumeBad || f16Bad
    val anyBad = Mux(isVoid, voidBad || volumeBad || f16Bad, nonVoidBad)
    val r8 = Mux(isVoid, vR8, out8(0))
    val g8 = Mux(isVoid, vG8, out8(1))
    val b8 = Mux(isVoid, vB8, out8(2))
    val a8 = Mux(isVoid, vA8, out8(3))
    val r16 = Mux(isVoid, vR16, out16(0))
    val g16 = Mux(isVoid, vG16, out16(1))
    val b16 = Mux(isVoid, vB16, out16(2))
    val a16 = Mux(isVoid, vA16, out16(3))
    val r = Mux(f16, r16, r8.pad(16))
    val g = Mux(f16, g16, g8.pad(16))
    val b = Mux(f16, b16, b8.pad(16))
    val a = Mux(f16, a16, a8.pad(16))
    (r, g, b, a, anyBad)
  }
}
