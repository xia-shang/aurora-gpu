package aurora

import chisel3._
import chisel3.util._
import scala.collection.immutable.SeqMap

/** IO bundle for the rasterizer.
  *
  * This is a `Record` rather than a `Bundle` on purpose: Chisel's
  * `Data.width` accessor makes a Bundle field literally named `width`
  * impossible to declare, so the Scala accessors for the two dimension inputs
  * are `widthIn`/`heightIn`. The *hardware* port names are still exactly
  * `width` and `height` because `elements` below maps those names explicitly.
  */
class RasterizerIO(c: AuroraConfig) extends Record {
  val start      = Input(Bool())
  val vertexBase = Input(UInt(c.addrBits.W))
  val triCount   = Input(UInt(32.W))
  val fragBase   = Input(UInt(c.addrBits.W))
  val countAddr  = Input(UInt(c.addrBits.W))
  val widthIn    = Input(UInt(16.W))
  val heightIn   = Input(UInt(16.W))
  // Scissor rectangle in framebuffer coordinates (VkRect2D): a signed
  // offset plus a non-negative extent. The rasterizer intersects it with the
  // viewport; a negative offset, an empty extent or an off-screen rectangle
  // simply produces no fragments.
  val scissorX   = Input(SInt(32.W))
  val scissorY   = Input(SInt(32.W))
  val scissorW   = Input(UInt(32.W))
  val scissorH   = Input(UInt(32.W))
  // G6.2 varying interpolation: the 128-byte triangle record carries four
  // Q8.24 attributes per vertex (words 4..7) and the flat payload/primitive
  // id in the trailing 32 bytes. False selects the legacy flat-only layout.
  // `interp2` selects the extended 192-byte record that additionally carries
  // a second four-component Q8.24 block (bytes 96..143). The two mode bits
  // select screen-linear (noperspective) interpolation for each block.
  val interp     = Input(Bool())
  val interp2    = Input(Bool())
  val noPersp0   = Input(Bool())
  val noPersp1   = Input(Bool())
  // G6.5: fixed-pattern sample count. Only 1x and 4x are implemented; any
  // other value faults with code 2 rather than silently rasterizing 1x.
  val samples    = Input(UInt(3.W))
  val busy       = Output(Bool())
  val done       = Output(Bool())      // one-cycle pulse
  val fragCount  = Output(UInt(32.W))
  val fault      = Output(UInt(8.W))   // 0 none, 1 overflow/cap, 2 bad config
  val dbgState   = Output(UInt(4.W))
  val dbgCurX    = Output(UInt(16.W))
  val dbgCurY    = Output(UInt(16.W))
  val dbgMaxX    = Output(UInt(16.W))
  val dbgMaxY    = Output(UInt(16.W))
  val dbgPending = Output(Bool())
  val mem        = new AuroraMemPort(c)

  val elements: SeqMap[String, Data] = SeqMap(
    "start"      -> start,
    "vertexBase" -> vertexBase,
    "triCount"   -> triCount,
    "fragBase"   -> fragBase,
    "countAddr"  -> countAddr,
    "width"      -> widthIn,
    "height"     -> heightIn,
    "scissorX"   -> scissorX,
    "scissorY"   -> scissorY,
    "scissorW"   -> scissorW,
    "scissorH"   -> scissorH,
    "interp"     -> interp,
    "interp2"    -> interp2,
    "noPersp0"   -> noPersp0,
    "noPersp1"   -> noPersp1,
    "samples"    -> samples,
    "busy"       -> busy,
    "done"       -> done,
    "fragCount"  -> fragCount,
    "fault"      -> fault,
    "dbgState"   -> dbgState,
    "dbgCurX"    -> dbgCurX,
    "dbgCurY"    -> dbgCurY,
    "dbgMaxX"    -> dbgMaxX,
    "dbgMaxY"    -> dbgMaxY,
    "dbgPending" -> dbgPending,
    "mem"        -> mem
  )
}

/** Fixed-function rasterizer for the Aurora graphics pipeline.
  *
  * Per triangle the rasterizer reads 128 bytes of packed vertex data (three
  * 32-byte records at byte offsets 0/32/64, 16.16 signed positions in words
  * 0/1), or 192 bytes when the second varying block is present. It walks the
  * clamped bounding box, evaluates the three 16.16 edge functions at each
  * pixel center `(x<<16)+0x8000`, and writes one 64-byte fragment record per
  * covered pixel:
  *
  * {{{
  *   word 0  x                   word 4  flat payload (provoking vertex)
  *   word 1  y                   word 5  invw 16.16 (v0, or interpolated)
  *   word 2  depth (interpolated)word 7  primitive id
  *   word 3  triangle index      words 8..11 first varying block
  *                               words 12..15 second block (interp2 mode)
  * }}}
  *
  * v2 increments (G6.2): the Vulkan top-left fill rule decides which triangle
  * owns a pixel centre that lies exactly on an edge. Edges are evaluated in a
  * canonical positive-area direction, so both windings fill identically and a
  * shared edge is covered by exactly one of its two triangles. A scissor
  * rectangle (signed offset + non-negative extent) is intersected with the
  * viewport before the scan.
  *
  * The scan walks 2x2 pixel quads (`curX`/`curY` are the even quad origin).
  * Each quad is evaluated as two 2-pixel row masks, one per row, and the rows
  * are emitted in global row-major order. Pixels outside the clamped bounding
  * box are cleared in the partial-quad mask, so edge quads cover exactly the
  * same pixels as a per-pixel scan.
  *
  * When `interp` is set the assembler layout carries four Q8.24 attributes per
  * vertex (triangle-record words 4..7) and the flat payload/primitive id in the
  * trailing 32 bytes. The rasterizer computes area-scaled barycentrics from the
  * three edge functions and emits perspective-correct 1/w (word 5) and
  * attributes (words 8..11). With `interp2` the expanded 192-byte layout adds a
  * second four-component block (words 12..15). No per-pixel barycentric divide
  * is needed: the area cancels in N/S. Each block is either perspective-correct
  * or screen-linear (noperspective) per `noPersp0`/`noPersp1`.
  *
  * The rasterizer also interpolates the 24-bit viewport depth (word 2) in screen
  * space. Vulkan viewport depth is affine in screen coordinates, so the ICD no
  * longer maps NDC z on the host for the supported RTL path.
  *
  * G6.5 MSAA: when `samples` is 4 the quad scan evaluates the four fixed
  * D3D/Vulkan sample positions, emits one fragment for a pixel with any
  * covered sample, and writes a second 64-byte record line containing the
  * 4-bit coverage mask plus four per-sample 24-bit depths. Shading stays at
  * the pixel centre; per-sample shading is deliberately deferred.
  *
  * Deliberate simplifications kept for this increment:
  *  - no depth test: depth is only forwarded to the ROP,
  *  - no back-face culling (the PrimitiveAssembler culls before this block),
  *  - no per-sample shading (one fragment per covered pixel).
  *
  * Flow control: one request is outstanding at a time. Vertex reads are
  * 64-byte aligned, fragment writes are full 64-byte lines (strb all ones),
  * and the trailing fragment-count write uses strb `0xF` so it can be an
  * unaligned u32. The vertex base must be 64-byte aligned so that v0/v1 arrive
  * in the first line and v2 in the second; this is the packed layout contract.
  *
  * Faults: 0 = none, 1 = fragment cap (`2^20`) exceeded, 2 = bad width/height
  * (zero or greater than 4096). On a fault the count write is skipped, `fault`
  * is held until the next `start`, and `done` pulses once.
  *
  * The edge functions are `SInt(64)` with two's-complement wrap semantics.
  * 16.16 positions that stay near the viewport (the normal case) are evaluated
  * exactly; extreme +/-32768-pixel vertices can saturate the 64-bit datapath,
  * matching the RTL reference model in tests/test_rasterizer_model.py.
  */
class Rasterizer(c: AuroraConfig) extends Module {
  require(c.dataBits == 512, "Rasterizer expects a 512-bit (64-byte line) memory port")

  val io = IO(new RasterizerIO(c))

  val MaxFrags = 1 << 20
  val MaxDim = 4096

  val sIdle :: sFetch0 :: sWait0 :: sFetch1 :: sWait1 :: sSetup :: sScan :: sFrag :: sFragResp :: sCount :: sCountResp :: sAbort :: sFetch2 :: sWait2 :: sFrag2 :: sFrag2Resp :: Nil = Enum(16)

  // --------------------------------------------------------------- registers
  val state = RegInit(sIdle)
  val busy = RegInit(false.B)
  val done = RegInit(false.B)
  val fault = RegInit(0.U(8.W))
  val fragCount = RegInit(0.U(32.W))

  val vertexBase = RegInit(0.U(c.addrBits.W))
  val triCount = RegInit(0.U(32.W))
  val fragBase = RegInit(0.U(c.addrBits.W))
  val countAddr = RegInit(0.U(c.addrBits.W))
  val width = RegInit(0.U(16.W))
  val height = RegInit(0.U(16.W))
  val samples = RegInit(1.U(3.W))
  val scissorX = RegInit(0.S(32.W))
  val scissorY = RegInit(0.S(32.W))
  val scissorW = RegInit(0xFFFF.U(32.W))  // full-screen until programmed
  val scissorH = RegInit(0xFFFF.U(32.W))
  val tri = RegInit(0.U(32.W))

  val line0 = RegInit(0.U(c.dataBits.W))
  val line1 = RegInit(0.U(c.dataBits.W))
  val line2 = RegInit(0.U(c.dataBits.W))

  val minX = RegInit(0.U(16.W))
  val maxX = RegInit(0.U(16.W))
  val minY = RegInit(0.U(16.W))
  val maxY = RegInit(0.U(16.W))
  // Quad scan: curX/curY are the quad's top-left (even) pixel. `topPass`
  // selects the upper or lower pixel row of the 2x2 quad, and `curMask` holds
  // the two coverage bits for the row currently being emitted. The two row
  // passes preserve the original global row-major fragment order.
  val curX = RegInit(0.U(16.W))
  val curY = RegInit(0.U(16.W))
  val topPass = RegInit(true.B)
  val curMask = RegInit(0.U(2.W))
  val fragX = RegInit(0.U(16.W))
  val fragY = RegInit(0.U(16.W))

  io.busy := busy
  io.done := done
  io.dbgState := state
  io.dbgCurX := curX
  io.dbgCurY := curY
  io.dbgMaxX := maxX
  io.dbgMaxY := maxY
  io.dbgPending := false.B
  io.mem.resp.ready := false.B
  io.fragCount := fragCount
  io.fault := fault

  // ------------------------------------------------------------- memory port
  io.mem.req.valid := false.B
  io.mem.req.bits.write := false.B
  io.mem.req.bits.addr := 0.U
  io.mem.req.bits.data := 0.U
  io.mem.req.bits.strb := 0.U
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.resp.ready := true.B

  done := false.B

  // ------------------------------------------------------------- addressing
  def alignDown64(a: UInt): UInt = Cat(a(c.addrBits - 1, 6), 0.U(6.W))

  val triBase = vertexBase + tri * Mux(io.interp2, 192.U, 128.U)
  val vtxLine0 = alignDown64(triBase)
  val vtxLine1 = alignDown64(triBase + 64.U)
  val vtxLine2 = alignDown64(triBase + 128.U)

  // 4x MSAA doubles the fragment record to 128 bytes: line 0 keeps the A20
  // fragment fields unchanged, line 1 carries the coverage mask (word 16)
  // and the four per-sample 24-bit depths (words 17..20).
  val msaa = samples === 4.U
  val fragOff: UInt = (fragCount << Mux(msaa, 7.U, 6.U)).pad(c.addrBits)
  val fragAddr = fragBase + fragOff

  // -------------------------------------------------------- vertex records
  def wordOf(bits: UInt, i: Int): UInt = bits(32 * i + 31, 32 * i)
  def sWord(bits: UInt, i: Int): SInt = wordOf(bits, i).asSInt.pad(64)

  // v0/v1 from the first 64-byte line, v2 from the second (64-byte aligned
  // vertex base, 128-byte triangle stride).
  val v0x = sWord(line0, 0)
  val v0y = sWord(line0, 1)
  val v1x = sWord(line0, 8)
  val v1y = sWord(line0, 9)
  val v2x = sWord(line1, 0)
  val v2y = sWord(line1, 1)

  // ------------------------------------------------------- bounding box
  def minS(a: SInt, b: SInt): SInt = Mux(a < b, a, b)
  def maxS(a: SInt, b: SInt): SInt = Mux(a > b, a, b)
  def clampS(v: SInt, hi: SInt): SInt =
    Mux(v < 0.S(64.W), 0.S(64.W), Mux(v > hi, hi, v))

  val hiX: SInt = width.pad(64).asSInt - 1.S(64.W)
  val hiY: SInt = height.pad(64).asSInt - 1.S(64.W)

  val rawMinX = minS(minS(v0x >> 16, v1x >> 16), v2x >> 16)
  val rawMaxX = maxS(maxS(v0x >> 16, v1x >> 16), v2x >> 16)
  val rawMinY = minS(minS(v0y >> 16, v1y >> 16), v2y >> 16)
  val rawMaxY = maxS(maxS(v0y >> 16, v1y >> 16), v2y >> 16)

  val viewMinX = clampS(rawMinX, hiX)
  val viewMaxX = clampS(rawMaxX, hiX)
  val viewMinY = clampS(rawMinY, hiY)
  val viewMaxY = clampS(rawMaxY, hiY)

  // Scissor == intersection with the viewport. A negative offset clamps the
  // lower bound to 0; an empty or off-screen extent makes the box empty.
  val scMinX = Mux(scissorX < 0.S(32.W), 0.S(64.W), scissorX.pad(64))
  val scMinY = Mux(scissorY < 0.S(32.W), 0.S(64.W), scissorY.pad(64))
  val scEndX = scissorX.pad(64) + scissorW.pad(64).asSInt
  val scEndY = scissorY.pad(64) + scissorH.pad(64).asSInt

  val boxMinX = maxS(viewMinX, scMinX)
  val boxMaxX = minS(viewMaxX, scEndX - 1.S(64.W))
  val boxMinY = maxS(viewMinY, scMinY)
  val boxMaxY = minS(viewMaxY, scEndY - 1.S(64.W))

  val emptyBox = (boxMinX > boxMaxX) || (boxMinY > boxMaxY)

  // ------------------------------------------------------- edge functions
  def pixelCenterX(x: UInt): SInt = ((x << 16) + 0x8000.U).asSInt.pad(64)
  def pixelCenterY(y: UInt): SInt = ((y << 16) + 0x8000.U).asSInt.pad(64)

  def mul64(a: SInt, b: SInt): SInt = (a * b)(63, 0).asSInt

  def edgeValue(ax: SInt, ay: SInt, bx: SInt, by: SInt,
                px: SInt, py: SInt): SInt = {
    val t0 = mul64(bx - ax, py - ay)
    val t1 = mul64(by - ay, px - ax)
    (t0 - t1)(63, 0).asSInt
  }

  /** Vulkan top-left rule for an edge directed along the canonical
    * positive-area (clockwise on screen) traversal: a horizontal edge going
    * right is a top edge, and an upward edge is a left edge.
    */
  def isTopLeft(ax: SInt, ay: SInt, bx: SInt, by: SInt): Bool = {
    val dx = (bx - ax)(63, 0).asSInt
    val dy = (by - ay)(63, 0).asSInt
    ((dy === 0.S(64.W)) && (dx > 0.S(64.W))) || (dy < 0.S(64.W))
  }

  def edgeInside(e: SInt, ax: SInt, ay: SInt, bx: SInt, by: SInt): Bool =
    (e > 0.S(64.W)) || ((e === 0.S(64.W)) && isTopLeft(ax, ay, bx, by))

  def edgeValues(x: UInt, y: UInt): (SInt, SInt, SInt) = {
    val px = pixelCenterX(x)
    val py = pixelCenterY(y)
    (edgeValue(v0x, v0y, v1x, v1y, px, py),
     edgeValue(v1x, v1y, v2x, v2y, px, py),
     edgeValue(v2x, v2y, v0x, v0y, px, py))
  }

  def posCovered(e0: SInt, e1: SInt, e2: SInt): Bool =
    edgeInside(e0, v0x, v0y, v1x, v1y) &&
    edgeInside(e1, v1x, v1y, v2x, v2y) &&
    edgeInside(e2, v2x, v2y, v0x, v0y)

  def negCovered(e0: SInt, e1: SInt, e2: SInt): Bool =
    edgeInside(0.S(64.W) - e0, v1x, v1y, v0x, v0y) &&
    edgeInside(0.S(64.W) - e1, v2x, v2y, v1x, v1y) &&
    edgeInside(0.S(64.W) - e2, v0x, v0y, v2x, v2y)

  def coveredAt(x: UInt, y: UInt): Bool = {
    val (e0, e1, e2) = edgeValues(x, y)
    posCovered(e0, e1, e2) || negCovered(e0, e1, e2)
  }

  // ---- fixed-pattern 4x sample positions ---------------------------------
  // The D3D/Vulkan reference pattern; each entry is a 16.16 sub-pixel offset
  // from the pixel origin, matching the host rasterizer's kSamplePositions4.
  val SampleOffX = Seq(0x6000, 0xE000, 0x2000, 0xA000)
  val SampleOffY = Seq(0x2000, 0x6000, 0xA000, 0xE000)

  def sampleX(x: UInt, s: Int): SInt =
    ((x << 16) + SampleOffX(s).U).asSInt.pad(64)
  def sampleY(y: UInt, s: Int): SInt =
    ((y << 16) + SampleOffY(s).U).asSInt.pad(64)

  def sampleEdgeValues(x: UInt, y: UInt, s: Int): (SInt, SInt, SInt) = {
    val px = sampleX(x, s)
    val py = sampleY(y, s)
    (edgeValue(v0x, v0y, v1x, v1y, px, py),
     edgeValue(v1x, v1y, v2x, v2y, px, py),
     edgeValue(v2x, v2y, v0x, v0y, px, py))
  }

  def sampleCovered(x: UInt, y: UInt, s: Int): Bool = {
    val (e0, e1, e2) = sampleEdgeValues(x, y, s)
    posCovered(e0, e1, e2) || negCovered(e0, e1, e2)
  }

  /** Coverage mask of a pixel under the fixed 4x pattern. */
  def sampleMaskAt(x: UInt, y: UInt): UInt =
    VecInit((0 until 4).map(s => sampleCovered(x, y, s))).asUInt

  def pixelCovered(x: UInt, y: UInt): Bool =
    Mux(msaa, sampleMaskAt(x, y).orR, coveredAt(x, y))

  // ---- 2x2 quad: two 2-pixel row masks, one per quad row -----------------
  val rowY = Mux(topPass, curY, curY + 1.U)
  val validL = (curX >= minX) && (curX <= maxX) &&
               (rowY >= minY) && (rowY <= maxY)
  val validR = ((curX + 1.U) >= minX) && ((curX + 1.U) <= maxX) &&
               (rowY >= minY) && (rowY <= maxY)
  val rowBits = Cat(pixelCovered(curX + 1.U, rowY) && validR,
                    pixelCovered(curX, rowY) && validL)

  // ------------------------------------- perspective-correct interpolation
  // The barycentric weights are left scaled by the signed area: with
  //   L0 = E1/area, L1 = E2/area, L2 = E0/area
  // the area cancels in N/S, so no per-pixel barycentric divide is needed.
  val (se0, se1, se2) = edgeValues(fragX, fragY)
  // The orientation must not depend on the fragment centre being covered: a
  // 4x fragment can be emitted for samples only, so use the triangle's raw
  // signed area to canonicalise the barycentrics.
  val rawArea = (se0.pad(128) + se1.pad(128) + se2.pad(128))(127, 0).asSInt
  val selPositive = rawArea > 0.S
  def neg64(a: SInt): SInt = (0.S(64.W) - a)(63, 0).asSInt
  val E0 = Mux(selPositive, se0, neg64(se0))
  val E1 = Mux(selPositive, se1, neg64(se1))
  val E2 = Mux(selPositive, se2, neg64(se2))
  val area = (E0.pad(128) + E1.pad(128) + E2.pad(128))(127, 0).asSInt

  def u32S(v: UInt): SInt = v.pad(128).asSInt
  def mul128(a: SInt, b: SInt): SInt = (a.pad(128) * b.pad(128))(127, 0).asSInt

  // v0/v1 in line 0, v2 in line 1; attributes occupy words 4..7 when the
  // assembler ran in interpolation mode.  The extended layout puts the second
  // attribute block for v0/v1 in line 1 words 8..15 and for v2 in line 2
  // words 0..3.
  val iw0 = u32S(wordOf(line0, 3))
  val iw1 = u32S(wordOf(line0, 11))
  val iw2 = u32S(wordOf(line1, 3))
  val d0 = u32S(wordOf(line0, 2))
  val d1 = u32S(wordOf(line0, 10))
  val d2 = u32S(wordOf(line1, 2))
  def attrWord(line: UInt, base: Int): Vec[SInt] =
    VecInit(Seq.tabulate(4)(k => wordOf(line, base + k).asSInt.pad(128)))

  val av0 = attrWord(line0, 4)
  val av1 = attrWord(line0, 12)
  val av2 = attrWord(line1, 4)
  val bv0 = attrWord(line1, 8)
  val bv1 = attrWord(line1, 12)
  val bv2 = attrWord(line2, 0)

  // Weighted sums: S = area * sum(L_i / w_i) and
  // N_k = area * sum(L_i * a_ik / w_i); N_k/S is the perspective-correct
  // attribute and S/area is the interpolated 1/w.
  val w0 = mul128(E1, iw0)
  val w1 = mul128(E2, iw1)
  val w2 = mul128(E0, iw2)
  val S = (w0 + w1 + w2)(127, 0).asSInt

  def satU32(v: SInt): UInt =
    Mux(v > 4294967295L.S, "hffffffff".U(32.W),
      Mux(v < 0.S, 0.U(32.W), v(31, 0).asUInt))
  def satU24(v: SInt): UInt =
    Mux(v > 16777215.S, 16777215.U(24.W),
      Mux(v < 0.S, 0.U(24.W), v(23, 0).asUInt))
  def satS32(v: SInt): UInt =
    Mux(v > 2147483647.S, 2147483647.U(32.W),
      Mux(v < (-2147483648).S, "h80000000".U(32.W), v(31, 0).asUInt))

  /** A slot is either perspective-correct (smooth) or screen-linear
    * (noperspective).  Both still carry the canonical positive-area edge
    * values; only the weights differ.
    */
  def interpSlot(noPersp: Bool, a0: Vec[SInt], a1: Vec[SInt],
                 a2: Vec[SInt]): Vec[UInt] = {
    VecInit(Seq.tabulate(4) { k =>
      val perspN = (mul128(w0, a0(k)) + mul128(w1, a1(k)) +
                    mul128(w2, a2(k)))(127, 0).asSInt
      val perspQ = Mux(S =/= 0.S, perspN / S, 0.S(128.W))
      val linearN = (mul128(E1, a0(k)) + mul128(E2, a1(k)) +
                     mul128(E0, a2(k)))(127, 0).asSInt
      val linearQ = Mux(area =/= 0.S, linearN / area, 0.S(128.W))
      Mux(noPersp, satS32(linearQ), satS32(perspQ))
    })
  }

  val interpInvw = satU32(Mux(area =/= 0.S, S / area, 0.S(128.W)))
  val interpAttrs = interpSlot(io.noPersp0, av0, av1, av2)
  val interpAttrs2 = interpSlot(io.noPersp1, bv0, bv1, bv2)

  // Vulkan viewport depth is affine in screen space, so the per-vertex
  // 24-bit depths interpolate with the same area-scaled barycentrics.  This
  // removes the host NDC-z mapping from the supported RTL path.
  val depthN = (mul128(E1, d0) + mul128(E2, d1) + mul128(E0, d2))(127, 0).asSInt
  val interpDepth = satU24(Mux(area =/= 0.S, depthN / area, 0.S(128.W)))

  // Per-sample viewport depth. The area-scaled barycentrics are evaluated at
  // the sample position; the triangle area (and its orientation) is shared
  // with the pixel-centre arithmetic above.
  def sampleDepthAt(x: UInt, y: UInt, s: Int): UInt = {
    val (a0, a1, a2) = sampleEdgeValues(x, y, s)
    val sE0 = Mux(selPositive, a0, neg64(a0))
    val sE1 = Mux(selPositive, a1, neg64(a1))
    val sE2 = Mux(selPositive, a2, neg64(a2))
    val n = (mul128(sE1, d0) + mul128(sE2, d1) + mul128(sE0, d2))(127, 0).asSInt
    satU24(Mux(area =/= 0.S, n / area, 0.S(128.W)))
  }

  val fragCoverage = sampleMaskAt(fragX, fragY)
  val fragSampleDepths = VecInit((0 until 4).map(s => sampleDepthAt(fragX, fragY, s)))

  // ------------------------------------------------------- fragment record
  // Little-endian 512-bit write payload; word 0 is in bits 31:0.
  val flatWord = Mux(io.interp2, wordOf(line2, 4),
    Mux(io.interp, wordOf(line1, 8), wordOf(line0, 4)))
  val primWord = Mux(io.interp2, wordOf(line2, 5),
    Mux(io.interp, wordOf(line1, 9), wordOf(line0, 5)))
  val outInvw = Mux(io.interp, interpInvw, wordOf(line0, 3))
  val fragWords = VecInit(Seq(
    fragX.pad(32),
    fragY.pad(32),
    interpDepth.pad(32),   // RTL-interpolated 24-bit viewport depth
    tri,                   // triangle index
    flatWord,              // flat provoking-vertex payload
    outInvw,               // 1/w: v0 in legacy, interpolated in G6.2 mode
    0.U(32.W),
    primWord,              // primitive id (G6.1 assembly)
    Mux(io.interp, interpAttrs(0), 0.U(32.W)),
    Mux(io.interp, interpAttrs(1), 0.U(32.W)),
    Mux(io.interp, interpAttrs(2), 0.U(32.W)),
    Mux(io.interp, interpAttrs(3), 0.U(32.W)),
    Mux(io.interp2, interpAttrs2(0), 0.U(32.W)),
    Mux(io.interp2, interpAttrs2(1), 0.U(32.W)),
    Mux(io.interp2, interpAttrs2(2), 0.U(32.W)),
    Mux(io.interp2, interpAttrs2(3), 0.U(32.W))
  ))
  val fragData = fragWords.asUInt

  // MSAA side record (second 64-byte line): coverage in word 0, the four
  // sample depths in words 1..4, zeros elsewhere.
  val fragWords2 = VecInit(Seq(
    fragCoverage.pad(32),
    fragSampleDepths(0).pad(32),
    fragSampleDepths(1).pad(32),
    fragSampleDepths(2).pad(32),
    fragSampleDepths(3).pad(32)
  ) ++ Seq.fill(11)(0.U(32.W)))
  val fragData2 = fragWords2.asUInt

  val badConfig = (io.widthIn === 0.U) || (io.widthIn > MaxDim.U) ||
                  (io.heightIn === 0.U) || (io.heightIn > MaxDim.U) ||
                  (io.samples =/= 1.U && io.samples =/= 4.U)

  def nextTriangle(): Unit = {
    tri := tri + 1.U
    when(tri + 1.U === triCount) {
      state := sCount
    }.otherwise {
      state := sFetch0
    }
  }

  /** Advance to the next quad in the current row, or to the next quad row
    * after the lower row pass. The two row passes visit every quad twice so
    * fragments are still emitted in global row-major order.
    */
  def advanceQuad(): Unit = {
    curMask := 0.U
    when(curX + 2.U <= maxX) {
      curX := curX + 2.U
    }.elsewhen(topPass) {
      topPass := false.B
      curX := Cat(minX(15, 1), 0.U(1.W))
    }.otherwise {
      topPass := true.B
      curX := Cat(minX(15, 1), 0.U(1.W))
      when(curY + 2.U <= maxY) {
        curY := curY + 2.U
      }.otherwise {
        nextTriangle()
      }
    }
  }

  // ---------------------------------------------------------------- control
  switch(state) {
    is(sIdle) {
      when(io.start && !busy) {
        vertexBase := io.vertexBase
        triCount := io.triCount
        fragBase := io.fragBase
        countAddr := io.countAddr
        width := io.widthIn
        height := io.heightIn
        samples := io.samples
        scissorX := io.scissorX
        scissorY := io.scissorY
        scissorW := io.scissorW
        scissorH := io.scissorH
        fault := 0.U
        fragCount := 0.U
        tri := 0.U
        busy := true.B
        when(badConfig) {
          fault := 2.U
          state := sAbort
        }.elsewhen(io.triCount === 0.U) {
          state := sCount
        }.otherwise {
          state := sFetch0
        }
      }
    }

    is(sFetch0) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := vtxLine0
      when(io.mem.req.ready) { state := sWait0 }
    }

    is(sWait0) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        line0 := io.mem.resp.bits.data
        state := sFetch1
      }
    }

    is(sFetch1) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := vtxLine1
      when(io.mem.req.ready) { state := sWait1 }
    }

    is(sWait1) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        line1 := io.mem.resp.bits.data
        state := Mux(io.interp2, sFetch2, sSetup)
      }
    }

    is(sFetch2) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := vtxLine2
      when(io.mem.req.ready) { state := sWait2 }
    }

    is(sWait2) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        line2 := io.mem.resp.bits.data
        state := sSetup
      }
    }

    is(sSetup) {
      minX := boxMinX(15, 0)
      maxX := boxMaxX(15, 0)
      minY := boxMinY(15, 0)
      maxY := boxMaxY(15, 0)
      curX := Cat(boxMinX(15, 1), 0.U(1.W))
      curY := Cat(boxMinY(15, 1), 0.U(1.W))
      topPass := true.B
      curMask := 0.U
      when(emptyBox) {
        nextTriangle()
      }.otherwise {
        state := sScan
      }
    }

    is(sScan) {
      when(curMask === 0.U) {
        // Evaluate the current quad row; an empty row simply advances.
        curMask := rowBits
        when(rowBits === 0.U) { advanceQuad() }
      }.otherwise {
        val selectRight = !curMask(0)
        val selCovered = Mux(curMask(0),
          pixelCovered(curX, rowY) && validL,
          pixelCovered(curX + 1.U, rowY) && validR)
        when(selCovered) {
          when(fragCount >= MaxFrags.U) {
            fault := 1.U
            state := sAbort
          }.otherwise {
            fragX := Mux(selectRight, curX + 1.U, curX)
            fragY := rowY
            state := sFrag
          }
        }.otherwise {
          // Cannot happen with the mask above; drop the bit defensively.
          curMask := 0.U
        }
      }
    }

    is(sFrag) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := fragAddr
      io.mem.req.bits.data := fragData
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sFragResp }
    }

    is(sFragResp) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(msaa) {
          state := sFrag2
        }.otherwise {
          fragCount := fragCount + 1.U
          state := sScan
          // Clear the emitted pixel's bit; advance only when both row bits
          // are consumed. fragX is either curX or curX+1.
          val right = fragX =/= curX
          val rest = Mux(right, Cat(0.U(1.W), curMask(0)),
                              Cat(curMask(1), 0.U(1.W)))
          when(rest === 0.U) { advanceQuad() }.otherwise { curMask := rest }
        }
      }
    }

    is(sFrag2) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := fragAddr + 64.U
      io.mem.req.bits.data := fragData2
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sFrag2Resp }
    }

    is(sFrag2Resp) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        fragCount := fragCount + 1.U
        state := sScan
        val right = fragX =/= curX
        val rest = Mux(right, Cat(0.U(1.W), curMask(0)),
                            Cat(curMask(1), 0.U(1.W)))
        when(rest === 0.U) { advanceQuad() }.otherwise { curMask := rest }
      }
    }

    is(sCount) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := countAddr
      io.mem.req.bits.data := fragCount.pad(c.dataBits)
      io.mem.req.bits.strb := 0xF.U
      when(io.mem.req.ready) { state := sCountResp }
    }

    is(sCountResp) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        busy := false.B
        done := true.B
        state := sIdle
      }
    }

    is(sAbort) {
      busy := false.B
      done := true.B
      state := sIdle
    }
  }
}
