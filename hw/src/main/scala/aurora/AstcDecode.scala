package aurora

import chisel3._
import chisel3.util._

/** Bounded Khronos ASTC LDR 2D decoder (G6.6h).
  *
  * The combinational decoder below is the RTL copy of the normative integer
  * contract in `sw/aurora_asm/astc.py` and
  * `sw/vulkan/src/backend/astc_decode.h`:
  *   - all 14 standard 2D footprints 4x4..12x12 (UNORM/sRGB);
  *   - 2D LDR void-extent blocks with extent validation;
  *   - all 2D block modes whose weight grid fits the footprint, all 12 weight
  *     ranges, 24..96-bit weight streams, 1 or 2 partitions, dual-plane;
  *   - LDR endpoint modes 0,1,4,5,6,8,9,10,12,13;
  *   - exact integer BISE, unquantization, bilinear weight infill and endpoint
  *     interpolation with the sRGB `<<8|0x80` endpoint expansion.
  * HDR modes, 3/4 partitions, illegal encodings and out-of-footprint local
  * coordinates assert `bad` so the TMU faults with code 1
  * (ILLEGAL_INSTRUCTION) instead of producing garbage.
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

  private def selectPartition2(seedIn: UInt, xIn: UInt, yIn: UInt,
                               smallBlock: Bool): UInt = {
    val x0 = xIn.pad(5)
    val y0 = yIn.pad(5)
    val x = Mux(smallBlock, (x0 +& x0)(4, 0).pad(5), x0)
    val y = Mux(smallBlock, (y0 +& y0)(4, 0).pad(5), y0)
    val seed = (seedIn.pad(32) + 1024.U(32.W))(31, 0)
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
    val sh1 = Mux(seed(0), shA, 5.U(4.W))
    val sh2 = Mux(!seed(0), shA, 5.U(4.W))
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
    val a = aW(5, 0)
    val b = bW(5, 0)
    Mux(a >= b, 0.U(1.W), 1.U(1.W))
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

  /** Decode one texel from a 128-bit ASTC block. */
  def apply(block: UInt, fmt: UInt, localX: UInt, localY: UInt):
      (UInt, UInt, UInt, UInt, Bool) = {
    val srgb = fmt(0)
    val bw = MuxLookup(fmt, 4.U(4.W))(Seq(
      18.U -> 6.U(4.W), 19.U -> 6.U(4.W), 20.U -> 8.U(4.W),
      21.U -> 8.U(4.W), 22.U -> 5.U(4.W), 23.U -> 5.U(4.W),
      24.U -> 5.U(4.W), 25.U -> 5.U(4.W), 26.U -> 6.U(4.W),
      27.U -> 6.U(4.W), 28.U -> 8.U(4.W), 29.U -> 8.U(4.W),
      30.U -> 8.U(4.W), 31.U -> 8.U(4.W), 32.U -> 10.U(4.W),
      33.U -> 10.U(4.W), 34.U -> 10.U(4.W), 35.U -> 10.U(4.W),
      36.U -> 10.U(4.W), 37.U -> 10.U(4.W), 38.U -> 10.U(4.W),
      39.U -> 10.U(4.W), 40.U -> 12.U(4.W), 41.U -> 12.U(4.W),
      42.U -> 12.U(4.W), 43.U -> 12.U(4.W)))
    val bh = MuxLookup(fmt, 4.U(4.W))(Seq(
      18.U -> 6.U(4.W), 19.U -> 6.U(4.W), 20.U -> 8.U(4.W),
      21.U -> 8.U(4.W), 22.U -> 4.U(4.W), 23.U -> 4.U(4.W),
      24.U -> 5.U(4.W), 25.U -> 5.U(4.W), 26.U -> 5.U(4.W),
      27.U -> 5.U(4.W), 28.U -> 5.U(4.W), 29.U -> 5.U(4.W),
      30.U -> 6.U(4.W), 31.U -> 6.U(4.W), 32.U -> 5.U(4.W),
      33.U -> 5.U(4.W), 34.U -> 6.U(4.W), 35.U -> 6.U(4.W),
      36.U -> 8.U(4.W), 37.U -> 8.U(4.W), 38.U -> 10.U(4.W),
      39.U -> 10.U(4.W), 40.U -> 10.U(4.W), 41.U -> 10.U(4.W),
      42.U -> 12.U(4.W), 43.U -> 12.U(4.W)))

    val mode = block(10, 0)
    val isVoid = mode(8, 0) === "h1fc".U

    // ------------------------- void-extent path -------------------------
    val voidReservedBad = block(11, 10) =/= 3.U
    val voidHdrBad = block(9)
    val minS = block(24, 12)
    val maxS = block(37, 25)
    val minT = block(50, 38)
    val maxT = block(63, 51)
    val allOnes = minS === 0x1FFF.U && maxS === 0x1FFF.U &&
      minT === 0x1FFF.U && maxT === 0x1FFF.U
    val extentBad = !allOnes && (minS >= maxS || minT >= maxT)
    val voidBad = voidReservedBad || voidHdrBad || extentBad
    val vR = block(79, 72)
    val vG = block(95, 88)
    val vB = block(111, 104)
    val vA = block(127, 120)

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
    val partBad = partM1 > 1.U
    val isTwoParts = partM1 === 1.U

    // Endpoint CEM / config bits
    val cemSingle = block(16, 13)
    val selector = block(24, 23)
    val m0 = block(28, 27)
    val c1 = block(26)
    val c0 = block(25)
    val baseClass = selector - 1.U
    val class0 = (baseClass + c0)(1, 0)
    val class1 = (baseClass + c1)(1, 0)
    val weightStartWide = 128.U(13.W) - weightBitsV.pad(13)
    val weightStart = weightStartWide(7, 0)
    val m1 = WireDefault(0.U(2.W))
    when(weightStartWide >= 2.U && weightStartWide < 128.U) {
      m1 := (block >> sh8(weightStartWide - 2.U))(1, 0)
    }
    val cemMulti0 = Mux(selector === 0.U, block(28, 25),
      Cat(class0, m0))
    val cemMulti1 = Mux(selector === 0.U, block(28, 25),
      Cat(class1, m1))
    val cem0 = Mux(isTwoParts, cemMulti0, cemSingle)
    val cem1 = Mux(isTwoParts, cemMulti1, cemSingle)
    val configBottom = Mux(isTwoParts, 29.U(6.W), 17.U(6.W))
    val extraCem = Mux(isTwoParts && selector =/= 0.U, 2.U(3.W), 0.U(3.W))
    val cemBad = !ldrCem(cem0) || (isTwoParts && !ldrCem(cem1))
    val n0 = epVals(cem0)
    val n1 = epVals(cem1)
    val totalVals = Mux(isTwoParts, n0.pad(5) + n1.pad(5), n0.pad(5))
    val valsBad = totalVals > 18.U
    val reservedExtra = extraCem.pad(6) + Mux(dualParsed, 2.U(6.W), 0.U(6.W))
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
    val inBitsBad = remaining < ((13.U(12.W) * totalVals.pad(12) + 4.U) / 5.U)(7, 0)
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
    val partIdx = selectPartition2(block(22, 13), localX, localY, smallBlock)
    val part1 = isTwoParts && partIdx === 1.U
    val cemSel = Mux(part1, cem1, cem0)
    val nSel = Mux(part1, n1, n0)
    val epOffset = Mux(part1, n0, 0.U(4.W))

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
      8.U -> 146.U(16.W), 10.U -> 114.U(16.W), 12.U -> 93.U(16.W)))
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
      val cornerW = locVec.zip(Seq(w00, w01, w10, w11)).map { case (loc, wc) =>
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
      val idx = (epOffset.pad(5) + k.U)(4, 0)
      val raw = bise(estream, idx, epTrit, epQuint, epNbits)
      unquantColor(raw, epTrit, epQuint, epNbits)
    }
    val (e0, e1) = decodeEndpoints(cemSel, epRaw)

    // ------------------------- interpolation -------------------------
    val out = Wire(Vec(4, UInt(8.W)))
    for (ch <- 0 until 4) {
      val isSrgbCh = srgb && (ch != 3).B
      val wSel = Mux(dualParsed && ccs === ch.U, w1, w0)
      val c0 = e0(ch)
      val c1 = e1(ch)
      val x0 = Mux(isSrgbCh, Cat(c0, 0x80.U(8.W)), Cat(c0, c0))
      val x1 = Mux(isSrgbCh, Cat(c1, 0x80.U(8.W)), Cat(c1, c1))
      val w8 = wSel.pad(8)
      val inv = (64.U(8.W) - w8)
      val p0 = ((x0.pad(25) * inv.pad(25)))(24, 0)
      val p1 = ((x1.pad(25) * w8.pad(25)))(24, 0)
      val sum = p0.pad(26) + p1.pad(26) + 32.U(26.W)
      val shifted = sum >> 6
      out(ch) := shifted(15, 8)
    }

    val nonVoidBad = modeBad0 || rangeBad0 || gridBad || weightsBad ||
      partBad || cemBad || valsBad || remainingBad || epBad || ccsBad
    val anyBad = Mux(isVoid, voidBad, nonVoidBad)
    val r = Mux(isVoid, vR, out(0))
    val g = Mux(isVoid, vG, out(1))
    val b = Mux(isVoid, vB, out(2))
    val a = Mux(isVoid, vA, out(3))
    (r, g, b, a, anyBad)
  }
}
