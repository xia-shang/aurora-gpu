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
  // G6.2e third/fourth non-flat varying blocks (blocks 2/3). interp3 selects
  // the 256-byte triangle record and appends a 64-byte extension line to the
  // fragment record; interp4 requires interp3.
  val interp3    = Input(Bool())
  val interp4    = Input(Bool())
  val noPersp2   = Input(Bool())
  val noPersp3   = Input(Bool())
  // G6.5i averaged centroid interpolation flags for the two RTL-interpolated
  // varying blocks: evaluate the block at the rounded Q16.16 average of the
  // pixel's covered sample positions when MSAA is active (a fully covered
  // pixel averages to the pixel centre); sample shading still evaluates every
  // non-flat input at the selected sample position.  Valid with interp/interp2
  // only.  Derivatives remain defined from the unqualified interpolation
  // plane at the fragment's anchor (pixel centre or selected sample).
  val centroid0  = Input(Bool())
  val centroid1  = Input(Bool())
  val centroid2  = Input(Bool())
  val centroid3  = Input(Bool())
  // G6.5: fixed-pattern sample count. 1x, 4x and 8x are implemented; any
  // other value faults with code 2 rather than silently rasterizing 1x.
  // Four bits: 8 does not fit in the legacy three-bit field.
  val samples    = Input(UInt(4.W))
  // G6.11 point/line rasterization. `primKind` selects the coverage rule and
  // interpolation model for every record in the job: 0 triangle, 1 point,
  // 2 line. Point records carry one vertex, line records two, triangle
  // records three in the same packed layout. `pointSize` is 16.16 (1..64) for
  // primKind 1 and ignored otherwise. `lineWidth` is 16.16 (1.0..8.0 in
  // 1/16-pixel steps) for primKind 2 and ignored otherwise; width 1.0 keeps
  // the legacy diamond-exit path, wider lines use the fixed-point rectangle
  // test documented below.
  val primKind   = Input(UInt(2.W))
  // polygonMode: 0 fill, 1 line, 2 point (applies to triangle records only).
  val polygonMode = Input(UInt(2.W))
  // When set, point primitives and polygon-mode point triangles read their
  // per-vertex Q16.16 point size from the optional trailing 64-byte record
  // line (words 0..2) written by the PrimitiveAssembler; pointSize is then
  // only the fallback for direct triangle-record jobs.
  val perVertexPointSize = Input(Bool())
  // When set, each triangle record ends with a trailing 64-byte line
  // carrying the selected ViewportIndex/scissor slot (words 0..3 = x, y,
  // width, height) after the base/point-size lines. Used by the
  // PrimitiveAssembler's multiViewport mode.
  val perTriangleScissor = Input(Bool())
  val pointSize  = Input(UInt(32.W))
  val lineWidth  = Input(UInt(32.W))
  // G6.2d/G6.5i: emit a 64-byte derivative line with ddx/ddy for the two
  // interpolated varying blocks. At 1x it is line 1 (128-byte record); with
  // fixed-pattern 4x/8x MSAA line 1 remains the coverage/sample-depth side
  // record and the derivative line is line 2 (192-byte record).
  val derivatives = Input(Bool())
  // Depth-bias slope support: when set, fragment word 3 carries the
  // triangle's maximum viewport-depth slope m = max(|dz/dx|, |dz/dy|) as
  // unsigned Q8.24 raw 24-bit depth units per framebuffer pixel instead of
  // the triangle index. The ICD staging pass turns m and the pipeline bias
  // factors into the attachment-format raw depth bias before early-Z/ROP.
  val biasSlope  = Input(Bool())
  // G6.5 sample-rate shading: with 4x/8x MSAA, emit one fragment record per
  // covered sample (sample id in side-record word 25, full pixel coverage in
  // word 26) with depth and varyings evaluated at that sample position.
  // Rejected when samples is not 4 or 8.
  val sampleShading = Input(Bool())
  // Fractional sample shading: number of covered samples shaded per pixel
  // (0 = all).  Must be 1..samples when sampleShading is set.
  val shadedSamples = Input(UInt(4.W))
  val busy       = Output(Bool())
  val done       = Output(Bool())      // one-cycle pulse
  val fragCount  = Output(UInt(32.W))
  val fault      = Output(UInt(8.W))   // 0 none, 1 overflow/cap, 2 bad config, 4 translation fault
  /** Graphics translation fault from the top-level memory translator (0 none,
    * 4 = Sv39 translation fault). Checked while busy in any wait state. */
  val memFault   = Input(UInt(8.W))
  val dbgState   = Output(UInt(5.W))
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
    "interp3"    -> interp3,
    "interp4"    -> interp4,
    "noPersp0"   -> noPersp0,
    "noPersp1"   -> noPersp1,
    "noPersp2"   -> noPersp2,
    "noPersp3"   -> noPersp3,
    "centroid0"  -> centroid0,
    "centroid1"  -> centroid1,
    "centroid2"  -> centroid2,
    "centroid3"  -> centroid3,
    "samples"    -> samples,
    "biasSlope"  -> biasSlope,
    "derivatives" -> derivatives,
    "sampleShading" -> sampleShading,
    "shadedSamples" -> shadedSamples,
    "primKind"   -> primKind,
    "polygonMode" -> polygonMode,
    "perVertexPointSize" -> perVertexPointSize,
    "perTriangleScissor" -> perTriangleScissor,
    "pointSize"  -> pointSize,
    "lineWidth"  -> lineWidth,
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
    "memFault"   -> memFault,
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
  * G6.5 MSAA: when `samples` is 4 or 8 the quad scan evaluates the fixed
  * standard sample positions, emits one fragment for a pixel with any
  * covered sample, and writes a second 64-byte record line containing the
  * coverage mask plus the per-sample 24-bit depths. The mask is 4 bits at 4x
  * and 8 bits at 8x; 4x keeps four depth words, 8x keeps eight. With
  * `sampleShading` set the rasterizer instead emits one record per covered
  * sample: depth and smooth/noperspective varyings are evaluated at that
  * sample position, the side-record coverage is the single sample bit, and
  * side-record words 25/26 carry the sample id and the full pixel coverage
  * (used by the fragment staging for gl_SampleID/gl_SampleMaskIn).
  *
  * G6.5i averaged centroid: a centroid-qualified block is evaluated at the
  * average of the covered sample positions (not the lowest-id sample).  Each
  * fixed sample offset is Q16.16; the centroid offset is
  * `floor((sum(offsets) + floor(count/2)) / count)` for the covered count,
  * i.e. round-to-nearest with ties toward +infinity; a fully covered pixel
  * averages exactly to the pixel centre `(0.5, 0.5)`.  A pixel with zero
  * covered samples is discarded by the scan and never reaches the centroid
  * datapath (the count=0 divider is guarded to the pixel centre).  Sample
  * shading overrides centroid and evaluates at the selected sample position.
  *
  * G6.2d/G6.5i derivatives: when `derivatives` is set the rasterizer appends
  * a 64-byte line with ddx/ddy for both Q8.24 varying blocks:
  *
  * {{{
  *   word 16..19  ddx block 0 (four Q8.24 components)
  *   word 20..23  ddy block 0
  *   word 24..27  ddx block 1
  *   word 28..31  ddy block 1
  * }}}
  *
  * Each derivative is a forward difference of the unqualified interpolation
  * plane: ddx = plane(anchor + (1,0)) - plane(anchor) and ddy =
  * plane(anchor + (0,1)) - plane(anchor).  The anchor is the pixel centre for
  * non-sample-shaded fragments and the selected sample position for
  * sample-shaded fragments.  A centroid qualifier does not change the
  * derivative plane.  A neighbour outside the triangle or framebuffer is the
  * Vulkan helper invocation; the plane is extrapolated to the neighbour
  * anchor, which is the documented conservative value for partial/edge
  * quads (there is no neighbour-value feedback in this fixed-function block).
  * At 1x the derivative line is line 1 (128-byte record); at 4x/8x it is line
  * 2 after the MSAA side line (192-byte record).
  *
  * Deliberate simplifications kept for this increment:
  *  - no depth test: depth is only forwarded to the ROP,
  *  - no back-face culling (the PrimitiveAssembler culls before this block),
  *  - points/lines reject derivatives and MSAA loudly.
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

  val sIdle :: sFetch0 :: sWait0 :: sFetch1 :: sWait1 :: sSetup :: sScan :: sFrag :: sFragResp :: sCount :: sCountResp :: sAbort :: sFetch2 :: sWait2 :: sFetch3 :: sWait3 :: sFetchPS :: sWaitPS :: sFetchSC :: sWaitSC :: Nil = Enum(20)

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
  val samples = RegInit(1.U(4.W))
  val primKind = RegInit(0.U(2.W))
  val polygonMode = RegInit(0.U(2.W))
  val perVertexPointSize = RegInit(false.B)
  val perTriangleScissor = RegInit(false.B)
  val subIdx = RegInit(0.U(2.W))
  val pointSize = RegInit(65536.U(32.W))
  val lineWidth = RegInit(65536.U(32.W))
  val derivEn = RegInit(false.B)
  val biasSlopeEn = RegInit(false.B)
  val biasSlopeWord = RegInit(0.U(32.W))
  val sampleShading = RegInit(false.B)
  val shadedSamples = RegInit(0.U(4.W))
  val centroid0 = RegInit(false.B)
  val centroid1 = RegInit(false.B)
  val centroid2 = RegInit(false.B)
  val centroid3 = RegInit(false.B)
  val scissorX = RegInit(0.S(32.W))
  val scissorY = RegInit(0.S(32.W))
  val scissorW = RegInit(0xFFFF.U(32.W))  // full-screen until programmed
  val scissorH = RegInit(0xFFFF.U(32.W))
  val tri = RegInit(0.U(32.W))

  val line0 = RegInit(0.U(c.dataBits.W))
  val line1 = RegInit(0.U(c.dataBits.W))
  val line2 = RegInit(0.U(c.dataBits.W))
  val line3 = RegInit(0.U(c.dataBits.W))
  val linePS = RegInit(0.U(c.dataBits.W))
  val lineSC = RegInit(0.U(c.dataBits.W))
  val fragLine = RegInit(0.U(3.W))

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
  // Per-sample shading cursors: sampIdx is the sample of the current record;
  // sampRem holds the remaining covered samples of the current pixel.
  val sampIdx = RegInit(0.U(3.W))
  val sampRem = RegInit(0.U(8.W))
  // Fractional sample shading: first selected (lowest-id) sample and the
  // covered samples replicated from it (all higher selected samples keep
  // their own single-bit records).
  val firstSampIdx = RegInit(0.U(3.W))
  val unshadedMask = RegInit(0.U(8.W))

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
  io.mem.req.bits.sectorMask := MemSector.full(c)
  io.mem.req.bits.cachePolicy := 0.U
  io.mem.resp.ready := true.B

  done := false.B

  // ------------------------------------------------------------- addressing
  def alignDown64(a: UInt): UInt = Cat(a(c.addrBits - 1, 6), 0.U(6.W))

  val baseTriStrideBytes = Mux(io.interp3, 256.U,
    Mux(io.interp2, 192.U, 128.U))
  val triStrideBytes = baseTriStrideBytes +
    Mux(perVertexPointSize, 64.U(16.W), 0.U(16.W)) +
    Mux(perTriangleScissor, 64.U(16.W), 0.U(16.W))
  val triBase = vertexBase + tri * triStrideBytes
  val vtxLine0 = alignDown64(triBase)
  val vtxLine1 = alignDown64(triBase + 64.U)
  val vtxLine2 = alignDown64(triBase + 128.U)
  val vtxLine3 = alignDown64(triBase + 192.U)
  val vtxLinePS = alignDown64(triBase + baseTriStrideBytes)
  val vtxLineSC = alignDown64(triBase + baseTriStrideBytes +
    Mux(perVertexPointSize, 64.U, 0.U))

  // Fixed-pattern MSAA doubles the fragment record to 128 bytes: line 0 keeps
  // the A20 fragment fields unchanged, line 1 carries the coverage mask
  // (word 16) and the per-sample 24-bit depths (words 17..20 at 4x, or
  // words 17..24 at 8x).
  val msaa4 = samples === 4.U
  val msaa8 = samples === 8.U
  val msaa = msaa4 || msaa8
  val sampleCount = Mux(msaa8, 8.U(4.W), 4.U(4.W))
  val perSample = sampleShading && msaa
  // Fragment record line order (each line 64 bytes):
  //   line 0            fragment fields + inline blocks 0/1 (words 8..15)
  //   line 1 (MSAA)     coverage / per-sample depths / sample metadata
  //   next line (deriv) ddx0, ddy0, ddx1, ddy1 (blocks 0/1)
  //   last line (ext)   G6.2e blocks 2/3 when interp3/interp4 are present
  // The side lines keep their legacy 1x/4x/8x offsets, so the ROP always
  // reads the same 64-byte (1x) or 128-byte (MSAA) prefix and existing
  // <=2-block records keep their 64/128/192-byte strides.
  val derivMode = derivEn
  val msaaLineIdx = 1.U(3.W)
  val derivLineIdx = 1.U(3.W) + Mux(msaa, 1.U(3.W), 0.U(3.W))
  val extP = io.interp3 || io.interp4
  val extLineIdx = derivLineIdx + Mux(derivMode, 1.U(3.W), 0.U(3.W))
  val fragLineCount: UInt = Mux(extP,
    Mux(msaa,
      Mux(derivMode, 4.U(4.W), 3.U(4.W)),
      Mux(derivMode, 3.U(4.W), 2.U(4.W))),
    Mux(msaa,
      Mux(derivMode, 3.U(4.W), 2.U(4.W)),
      Mux(derivMode, 2.U(4.W), 1.U(4.W))))
  val fragStrideBytes: UInt = Cat(fragLineCount, 0.U(6.W))
  val fragOff: UInt = (fragCount * fragStrideBytes)(c.addrBits - 1, 0)
  val fragAddr = fragBase + fragOff

  // -------------------------------------------------------- vertex records
  def wordOf(bits: UInt, i: Int): UInt = bits(32 * i + 31, 32 * i)
  def sWord(bits: UInt, i: Int): SInt = wordOf(bits, i).asSInt.pad(64)

  // v0/v1 from the first 64-byte line, v2 from the second (64-byte aligned
  // vertex base, 128-byte triangle stride). Polygon modes (line/point) select
  // one edge/vertex of the triangle record via subIdx and reuse the existing
  // line/point coverage/interpolation datapaths.
  val ov0x = sWord(line0, 0)
  val ov0y = sWord(line0, 1)
  val ov1x = sWord(line0, 8)
  val ov1y = sWord(line0, 9)
  val ov2x = sWord(line1, 0)
  val ov2y = sWord(line1, 1)
  val polyTri = (primKind === 0.U) && (polygonMode =/= 0.U)
  val polyLine = (primKind === 0.U) && (polygonMode === 1.U)
  val polyPoint = (primKind === 0.U) && (polygonMode === 2.U)
  val effPrimKind = Mux(polyTri, Mux(polyLine, 2.U, 1.U), primKind)
  val idx0: UInt = Mux(polyTri, subIdx, 0.U)
  val idx1: UInt = Mux(polyLine,
    Mux(subIdx === 2.U, 0.U, subIdx + 1.U),
    Mux(polyPoint, subIdx,
      Mux(primKind === 2.U, 1.U, Mux(primKind === 0.U, 1.U, 0.U))))
  val idx2: UInt = Mux(polyTri,
    Mux(polyLine, idx0, subIdx),
    Mux(primKind === 0.U, 2.U, Mux(primKind === 2.U, 1.U, 0.U)))
  def pickS(a: SInt, b: SInt, c: SInt, i: UInt): SInt =
    Mux(i === 1.U, b, Mux(i === 2.U, c, a))
  def pickU(a: UInt, b: UInt, c: UInt, i: UInt): UInt =
    Mux(i === 1.U, b, Mux(i === 2.U, c, a))
  val v0x = pickS(ov0x, ov1x, ov2x, idx0)
  val v0y = pickS(ov0y, ov1y, ov2y, idx0)
  val v1x = pickS(ov0x, ov1x, ov2x, idx1)
  val v1y = pickS(ov0y, ov1y, ov2y, idx1)
  val v2x = pickS(ov0x, ov1x, ov2x, idx2)
  val v2y = pickS(ov0y, ov1y, ov2y, idx2)

  // ------------------------------------------------------- bounding box
  def minS(a: SInt, b: SInt): SInt = Mux(a < b, a, b)
  def maxS(a: SInt, b: SInt): SInt = Mux(a > b, a, b)
  def clampS(v: SInt, hi: SInt): SInt =
    Mux(v < 0.S(64.W), 0.S(64.W), Mux(v > hi, hi, v))

  val hiX: SInt = width.pad(64).asSInt - 1.S(64.W)
  val hiY: SInt = height.pad(64).asSInt - 1.S(64.W)

  // Triangle record: three vertices. Point: one vertex rasterized as a
  // pointSize square. Line: two vertices; the width-1 diamond extends at most
  // half a pixel beyond each endpoint, so its bbox grows by one pixel on each
  // side. A wide line is a butt-capped rectangle of width lineWidth centred
  // on the segment, so its axis-aligned extent grows by lineWidth/2 around the
  // endpoint bounds (lineWidth has 1/16 granularity, so the half is exact).
  val ps0raw = wordOf(linePS, 0)
  val ps1raw = wordOf(linePS, 1)
  val ps2raw = wordOf(linePS, 2)
  val psIdx = Mux(polyPoint, subIdx, 0.U)
  val psRecRaw = pickU(ps0raw, ps1raw, ps2raw, psIdx)
  val psRec = Mux(psRecRaw < 65536.U, 65536.U,
    Mux(psRecRaw > (64.U << 16), 64.U << 16,
      (psRecRaw + 2048.U) & "hfffff000".U))
  val pointSizeEff = Mux(perVertexPointSize, psRec, pointSize)
  val psHalf = (pointSizeEff >> 1).asSInt.pad(64)
  val lwHalf = (lineWidth >> 1).pad(64).asSInt
  val lineWide = lineWidth =/= 65536.U
  val triMinX = minS(minS(v0x >> 16, v1x >> 16), v2x >> 16)
  val triMaxX = maxS(maxS(v0x >> 16, v1x >> 16), v2x >> 16)
  val triMinY = minS(minS(v0y >> 16, v1y >> 16), v2y >> 16)
  val triMaxY = maxS(maxS(v0y >> 16, v1y >> 16), v2y >> 16)
  val lineMinX = Mux(lineWide,
    (minS(v0x, v1x) - lwHalf) >> 16,
    minS(v0x >> 16, v1x >> 16) - 1.S(64.W))
  val lineMaxX = Mux(lineWide,
    (maxS(v0x, v1x) + lwHalf) >> 16,
    maxS(v0x >> 16, v1x >> 16) + 1.S(64.W))
  val lineMinY = Mux(lineWide,
    (minS(v0y, v1y) - lwHalf) >> 16,
    minS(v0y >> 16, v1y >> 16) - 1.S(64.W))
  val lineMaxY = Mux(lineWide,
    (maxS(v0y, v1y) + lwHalf) >> 16,
    maxS(v0y >> 16, v1y >> 16) + 1.S(64.W))
  val rawMinX = Mux(effPrimKind === 1.U, (v0x - psHalf) >> 16,
    Mux(effPrimKind === 2.U, lineMinX, triMinX))
  val rawMaxX = Mux(effPrimKind === 1.U, (v0x + psHalf) >> 16,
    Mux(effPrimKind === 2.U, lineMaxX, triMaxX))
  val rawMinY = Mux(effPrimKind === 1.U, (v0y - psHalf) >> 16,
    Mux(effPrimKind === 2.U, lineMinY, triMinY))
  val rawMaxY = Mux(effPrimKind === 1.U, (v0y + psHalf) >> 16,
    Mux(effPrimKind === 2.U, lineMaxY, triMaxY))

  val viewMinX = clampS(rawMinX, hiX)
  val viewMaxX = clampS(rawMaxX, hiX)
  val viewMinY = clampS(rawMinY, hiY)
  val viewMaxY = clampS(rawMaxY, hiY)

  // Scissor == intersection with the viewport. A negative offset clamps the
  // lower bound to 0; an empty or off-screen extent makes the box empty.
  // Per-triangle scissor line overrides the job-global scissor rectangle
  // for multiViewport draws (words 0..3 = signed x, signed y, width, height).
  val effScissorX = Mux(perTriangleScissor,
    wordOf(lineSC, 0).asSInt, scissorX)
  val effScissorY = Mux(perTriangleScissor,
    wordOf(lineSC, 1).asSInt, scissorY)
  val effScissorW = Mux(perTriangleScissor, wordOf(lineSC, 2), scissorW)
  val effScissorH = Mux(perTriangleScissor, wordOf(lineSC, 3), scissorH)
  val scMinX = Mux(effScissorX < 0.S(32.W), 0.S(64.W), effScissorX.pad(64))
  val scMinY = Mux(effScissorY < 0.S(32.W), 0.S(64.W), effScissorY.pad(64))
  val scEndX = effScissorX.pad(64) + effScissorW.pad(64).asSInt
  val scEndY = effScissorY.pad(64) + effScissorH.pad(64).asSInt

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

  def edgeValuesAt(x: UInt, y: UInt, ox: UInt, oy: UInt): (SInt, SInt, SInt) = {
    val px = (Cat(x, 0.U(16.W)) + ox.pad(32)).asSInt.pad(64)
    val py = (Cat(y, 0.U(16.W)) + oy.pad(32)).asSInt.pad(64)
    (edgeValue(v0x, v0y, v1x, v1y, px, py),
     edgeValue(v1x, v1y, v2x, v2y, px, py),
     edgeValue(v2x, v2y, v0x, v0y, px, py))
  }

  def edgeValues(x: UInt, y: UInt): (SInt, SInt, SInt) =
    edgeValuesAt(x, y, 0x8000.U, 0x8000.U)

  def posCovered(e0: SInt, e1: SInt, e2: SInt): Bool =
    edgeInside(e0, v0x, v0y, v1x, v1y) &&
    edgeInside(e1, v1x, v1y, v2x, v2y) &&
    edgeInside(e2, v2x, v2y, v0x, v0y)

  def negCovered(e0: SInt, e1: SInt, e2: SInt): Bool =
    edgeInside(0.S(64.W) - e0, v1x, v1y, v0x, v0y) &&
    edgeInside(0.S(64.W) - e1, v2x, v2y, v1x, v1y) &&
    edgeInside(0.S(64.W) - e2, v0x, v0y, v2x, v2y)

  def triCoveredAt(x: UInt, y: UInt): Bool = {
    val (e0, e1, e2) = edgeValues(x, y)
    posCovered(e0, e1, e2) || negCovered(e0, e1, e2)
  }

  // ---- point coverage ---------------------------------------------------
  // A point is a pointSize-square centred on the vertex, tested as the
  // half-open interval [-half, +half) so a size-1.0 point centred on an
  // integer pixel corner selects exactly one pixel (lower-left sample) rather
  // than four; pixel-centre points and larger sizes keep their full square.
  def pointAxisCovered(delta: SInt): Bool =
    (delta <= psHalf) && (delta > -psHalf)
  def pointCoveredAt(x: UInt, y: UInt): Bool = {
    pointAxisCovered(v0x - pixelCenterX(x)) &&
    pointAxisCovered(v0y - pixelCenterY(y))
  }

  // ---- line coverage: Vulkan diamond-exit rule, width 1 -----------------
  //
  // The diamond of pixel (x,y) is |px-cx| + |py-cy| <= 0.5 around its centre.
  // The segment is clipped in parameter space t in [0,1] against its four
  // half-planes; the intersection is [t0,t1]. A pixel is covered when the
  // intersection has positive length and does not reach the segment end:
  //   - a segment whose final endpoint is inside the diamond is excluded
  //     (Vulkan's "except if pb is contained in Rf"), and
  //   - a mere corner touch (t0 == t1) produces nothing.
  // The documented non-strict choice for a segment that lies exactly on a
  // pixel boundary is that it produces no fragment (every diamond is only
  // touched at vertices). All arithmetic is the same 128-bit truncating
  // division used by the interpolation datapath, so the host model and the
  // RTL classify every boundary case identically.
  val Two32 = 4294967296L.S(130.W)
  val Two33 = 8589934592L.S(130.W)
  def clampT(v: SInt): SInt =
    Mux(v > Two33, Two33,
      Mux(v < (0.S(130.W) - Two33), 0.S(130.W) - Two33, v.pad(130)))

  /** Intersection interval of the segment with a pixel diamond, in Q32.32.
    * Returns (covered, projection parameter of the pixel centre).
    */
  def lineDiamond(x: UInt, y: UInt): (Bool, SInt) = {
    val px = pixelCenterX(x)
    val py = pixelCenterY(y)
    val dx = (v1x - v0x)(63, 0).asSInt
    val dy = (v1y - v0y)(63, 0).asSInt
    val qx = (v0x - px)(63, 0).asSInt
    val qy = (v0y - py)(63, 0).asSInt
    val dxw = dx.pad(128)
    val dyw = dy.pad(128)
    val qxw = qx.pad(128)
    val qyw = qy.pad(128)
    val h = 32768.S(128.W)  // 0.5 pixel in 16.16
    val A = VecInit(Seq(
      (dxw + dyw)(127, 0).asSInt,
      (dxw - dyw)(127, 0).asSInt,
      (0.S(128.W) - dxw + dyw)(127, 0).asSInt,
      (0.S(128.W) - dxw - dyw)(127, 0).asSInt))
    val B = VecInit(Seq(
      (h - qxw - qyw)(127, 0).asSInt,
      (h - qxw + qyw)(127, 0).asSInt,
      (h + qxw - qyw)(127, 0).asSInt,
      (h + qxw + qyw)(127, 0).asSInt))
    var t0: SInt = 0.S(130.W)
    var t1: SInt = Two32
    var bad = false.B
    for (k <- 0 until 4) {
      val a = A(k)
      val b = B(k)
      // Q32.32 bound: the 16.16 inequality A*t <= B needs (B << 32) / A.
      val bq = ((b.pad(128) << 32)(127, 0)).asSInt
      val q = clampT(signedDiv(bq, a))
      bad = bad || ((a === 0.S(128.W)) && (b < 0.S(128.W)))
      t0 = Mux(a < 0.S(128.W), Mux(t0 > q, t0, q), t0)
      t1 = Mux(a > 0.S(128.W), Mux(t1 < q, t1, q), t1)
    }
    val v = (mul128(dx, dx) + mul128(dy, dy))(127, 0).asSInt
    val u = (mul128(px - v0x, dx) + mul128(py - v0y, dy))(127, 0).asSInt
    val uq = ((u << 32)(127, 0)).asSInt
    val tq = clampT(signedDiv(uq, v))
    val covered = (v > 0.S(128.W)) && !bad &&
      (t0 < t1) && (t0 < Two32) && (t1 >= 0.S(130.W)) && (t1 < Two32)
    (covered, tq)
  }

  def lineCoveredAt(x: UInt, y: UInt): Bool = lineDiamond(x, y)._1

  // ---- wide line coverage: exact fixed-point rectangle, width > 1 -------
  //
  // The Vulkan rectangular line is the butt-capped rectangle centred on the
  // segment: its long edges are parallel to the segment at perpendicular
  // distance lineWidth/2, and its end caps are perpendicular through the two
  // endpoints. With A/B in Q16.16 and P the pixel centre:
  //   d = B - A, q = P - A
  //   L2 = d.d                 (signed 128-bit wrap)
  //   U  = q.d                 longitudinal projection, 0 <= U < L2
  //   V  = d x q               perpendicular cross product
  // Covered when L2 > 0, 0 <= U < L2 (the final cap is half-open so a shared
  // strip vertex belongs only to the segment starting there, matching the
  // width-1 rule), and 4*V^2 <= L2 * lineWidth^2 (lateral edges inclusive).
  // All products are the same signed 128-bit truncating datapath as the rest
  // of the rasterizer; the Python model mirrors the wrap bit for bit. The
  // width-1 path above is untouched so its fragment stream stays identical.
  def wideLineCoveredAt(x: UInt, y: UInt): Bool = {
    val px = pixelCenterX(x)
    val py = pixelCenterY(y)
    val dx = (v1x - v0x)(63, 0).asSInt
    val dy = (v1y - v0y)(63, 0).asSInt
    val qx = (px - v0x)(63, 0).asSInt
    val qy = (py - v0y)(63, 0).asSInt
    val l2 = (mul128(dx, dx) + mul128(dy, dy))(127, 0).asSInt
    val u = (mul128(qx, dx) + mul128(qy, dy))(127, 0).asSInt
    val v = (mul128(dx, qy) - mul128(dy, qx))(127, 0).asSInt
    val w = lineWidth.pad(128).asSInt
    val w2 = mul128(w, w)
    val lhs = (mul128(v, v) << 2)(127, 0).asSInt
    val rhs = mul128(l2, w2)
    (l2 > 0.S(128.W)) && (u >= 0.S(128.W)) && (u < l2) && (lhs <= rhs)
  }

  def coveredAt(x: UInt, y: UInt): Bool =
    Mux(effPrimKind === 1.U, pointCoveredAt(x, y),
      Mux(effPrimKind === 2.U,
        Mux(lineWide, wideLineCoveredAt(x, y), lineCoveredAt(x, y)),
        triCoveredAt(x, y)))

  // ---- fixed-pattern sample positions -----------------------------------
  // 4x is the D3D/Vulkan reference pattern. 8x is the standard Vulkan/D3D
  // 8-sample pattern. Each entry is a 16.16 sub-pixel offset from the pixel
  // origin and matches the host rasterizer's kSamplePositions4/8.
  val SampleOffX4 = Seq(0x6000, 0xE000, 0x2000, 0xA000)
  val SampleOffY4 = Seq(0x2000, 0x6000, 0xA000, 0xE000)
  val SampleOffX8 = Seq(0x9000, 0x7000, 0xD000, 0x5000,
                        0x3000, 0x1000, 0xB000, 0xF000)
  val SampleOffY8 = Seq(0x5000, 0xB000, 0x9000, 0x3000,
                        0xD000, 0x7000, 0xF000, 0x1000)

  def sampleOffX(s: Int): UInt =
    Mux(msaa8, SampleOffX8(s).U, (if (s < 4) SampleOffX4(s) else 0).U)
  def sampleOffY(s: Int): UInt =
    Mux(msaa8, SampleOffY8(s).U, (if (s < 4) SampleOffY4(s) else 0).U)

  def sampleX(x: UInt, s: Int): SInt =
    ((x << 16) + sampleOffX(s)).asSInt.pad(64)
  def sampleY(y: UInt, s: Int): SInt =
    ((y << 16) + sampleOffY(s)).asSInt.pad(64)

  def sampleEdgeValues(x: UInt, y: UInt, s: Int): (SInt, SInt, SInt) = {
    val px = sampleX(x, s)
    val py = sampleY(y, s)
    (edgeValue(v0x, v0y, v1x, v1y, px, py),
     edgeValue(v1x, v1y, v2x, v2y, px, py),
     edgeValue(v2x, v2y, v0x, v0y, px, py))
  }

  /** Dynamic sample-index variant for per-sample shading (sampIdx is a
    * register, so the 4x/8x offsets are selected by a mux over the fixed
    * patterns).
    */
  def sampleEdgeValuesDyn(x: UInt, y: UInt, s: UInt): (SInt, SInt, SInt) = {
    val ox = VecInit((0 until 8).map(i => sampleOffX(i)))(s)
    val oy = VecInit((0 until 8).map(i => sampleOffY(i)))(s)
    val px = ((x << 16) + ox).asSInt.pad(64)
    val py = ((y << 16) + oy).asSInt.pad(64)
    (edgeValue(v0x, v0y, v1x, v1y, px, py),
     edgeValue(v1x, v1y, v2x, v2y, px, py),
     edgeValue(v2x, v2y, v0x, v0y, px, py))
  }

  def sampleCovered(x: UInt, y: UInt, s: Int): Bool = {
    val (e0, e1, e2) = sampleEdgeValues(x, y, s)
    posCovered(e0, e1, e2) || negCovered(e0, e1, e2)
  }

  /** Coverage mask of a pixel: 4 bits at 4x, 8 bits at 8x. */
  def sampleMaskAt(x: UInt, y: UInt): UInt = {
    val full = VecInit((0 until 8).map(s => sampleCovered(x, y, s))).asUInt
    Mux(msaa8, full, full & 0xF.U(8.W))
  }

  /** Select the lowest `n` set bits of an 8-bit sample mask (n >= 1).
    * Used by fractional sample shading: shaded samples are the first n
    * covered sample ids; remaining covered samples are unshaded and are
    * replicated from the lowest selected sample.
    */
  def selectLowest(mask: UInt, n: UInt): UInt = {
    val bits = (0 until 8).map { s =>
      val lower = (0 until s).map(i => mask(i).asUInt).foldLeft(0.U(4.W))(
        (a, b) => a + b)
      mask(s) && (lower < n)
    }
    VecInit(bits).asUInt
  }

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
  // Under per-sample shading the same area-scaled barycentrics are evaluated
  // at the selected sample position.  The non-sample-shaded path selects the
  // pixel-centre edges unchanged.
  val (fs0, fs1, fs2) = sampleEdgeValuesDyn(fragX, fragY, sampIdx)
  val use0 = Mux(perSample, fs0, se0)
  val use1 = Mux(perSample, fs1, se1)
  val use2 = Mux(perSample, fs2, se2)
  val E0 = Mux(selPositive, use0, neg64(use0))
  val E1 = Mux(selPositive, use1, neg64(use1))
  val E2 = Mux(selPositive, use2, neg64(use2))
  val area = (E0.pad(128) + E1.pad(128) + E2.pad(128))(127, 0).asSInt

  def u32S(v: UInt): SInt = v.pad(128).asSInt
  def mul128(a: SInt, b: SInt): SInt = (a.pad(128) * b.pad(128))(127, 0).asSInt

  /** Signed 128-bit division with an explicit zero-denominator fallback.
    *
    * Chisel's `Mux(den =/= 0, n / den, 0.S)` emits `cond ? $signed(n) /
    * $signed(den) : 129'h0`, and Verilator evaluates that division as
    * unsigned because the zero branch is unsigned.  For negative Q8.24
    * varyings every negative value then saturated to INT_MAX.  Divide the
    * magnitudes as unsigned values and apply the sign explicitly, so the
    * division itself has no signed context to lose.
    */
  def signedDiv(n: SInt, d: SInt): SInt = {
    val nNeg = n < 0.S
    val dNeg = d < 0.S
    val nAbs = Mux(nNeg, 0.U(128.W) - n.asUInt, n.asUInt)
    val dAbs = Mux(dNeg, 0.U(128.W) - d.asUInt, d.asUInt)
    val qMag = nAbs.pad(129) / dAbs.pad(129)
    val q = Mux(nNeg =/= dNeg, 0.U(129.W) - qMag, qMag)
    Mux(d =/= 0.S, q.asSInt, 0.S(129.W))
  }

  // v0/v1 in line 0, v2 in line 1; attributes occupy words 4..7 when the
  // assembler ran in interpolation mode.  The extended layout puts the second
  // attribute block for v0/v1 in line 1 words 8..15 and for v2 in line 2
  // words 0..3.
  val oiw0 = u32S(wordOf(line0, 3))
  val oiw1 = u32S(wordOf(line0, 11))
  val oiw2 = u32S(wordOf(line1, 3))
  val od0 = u32S(wordOf(line0, 2))
  val od1 = u32S(wordOf(line0, 10))
  val od2 = u32S(wordOf(line1, 2))
  val iw0 = pickS(oiw0, oiw1, oiw2, idx0)
  val iw1 = pickS(oiw0, oiw1, oiw2, idx1)
  val iw2 = pickS(oiw0, oiw1, oiw2, idx2)
  val d0 = pickS(od0, od1, od2, idx0)
  val d1 = pickS(od0, od1, od2, idx1)
  val d2 = pickS(od0, od1, od2, idx2)
  def attrWord(line: UInt, base: Int): Vec[SInt] =
    VecInit(Seq.tabulate(4)(k => wordOf(line, base + k).asSInt.pad(128)))

  val oav0 = attrWord(line0, 4)
  val oav1 = attrWord(line0, 12)
  val oav2 = attrWord(line1, 4)
  val obv0 = attrWord(line1, 8)
  val obv1 = attrWord(line1, 12)
  val obv2 = attrWord(line2, 0)
  // 256-byte layout: line2 bytes16..63 carry block2 for v0/v1/v2; line3
  // bytes0..47 carry block3 for v0/v1/v2 and bytes48..63 the flat/prim id
  // trailer (words12/13).
  val ocv0 = attrWord(line2, 4)
  val ocv1 = attrWord(line2, 8)
  val ocv2 = attrWord(line2, 12)
  val odv0 = attrWord(line3, 0)
  val odv1 = attrWord(line3, 4)
  val odv2 = attrWord(line3, 8)
  def pickVec(v0: Vec[SInt], v1: Vec[SInt], v2: Vec[SInt],
              i: UInt): Vec[SInt] =
    VecInit(Seq.tabulate(4)(k => pickS(v0(k), v1(k), v2(k), i)))
  val av0 = pickVec(oav0, oav1, oav2, idx0)
  val av1 = pickVec(oav0, oav1, oav2, idx1)
  val av2 = pickVec(oav0, oav1, oav2, idx2)
  val bv0 = pickVec(obv0, obv1, obv2, idx0)
  val bv1 = pickVec(obv0, obv1, obv2, idx1)
  val bv2 = pickVec(obv0, obv1, obv2, idx2)
  val cv0 = pickVec(ocv0, ocv1, ocv2, idx0)
  val cv1 = pickVec(ocv0, ocv1, ocv2, idx1)
  val cv2 = pickVec(ocv0, ocv1, ocv2, idx2)
  val dv0 = pickVec(odv0, odv1, odv2, idx0)
  val dv1 = pickVec(odv0, odv1, odv2, idx1)
  val dv2 = pickVec(odv0, odv1, odv2, idx2)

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
      val perspQ = signedDiv(perspN, S)
      val linearN = (mul128(E1, a0(k)) + mul128(E2, a1(k)) +
                     mul128(E0, a2(k)))(127, 0).asSInt
      val linearQ = signedDiv(linearN, area)
      Mux(noPersp, satS32(linearQ), satS32(perspQ))
    })
  }

  val interpInvw = satU32(signedDiv(S, area))
  val fragMaskFull = sampleMaskAt(fragX, fragY)
  // G6.5i averaged centroid: round-to-nearest (ties toward +infinity) of the
  // covered sample offsets in Q16.16.  A count of zero is unreachable for an
  // emitted fragment; guard the divider with the pixel-centre fallback.
  val centroidCount = PopCount(fragMaskFull)
  val centroidHalf = (centroidCount >> 1).pad(24)
  def centroidSum(isX: Boolean): UInt = {
    val terms = (0 until 8).map { s =>
      val off = (if (isX) sampleOffX(s) else sampleOffY(s)).pad(20)
      Mux(fragMaskFull(s), off, 0.U(20.W)).pad(24)
    }
    terms.foldLeft(0.U(24.W))((a, b) => a + b)
  }
  val centroidSumX = centroidSum(true)
  val centroidSumY = centroidSum(false)
  val centroidCountSafe = Mux(centroidCount === 0.U, 1.U(4.W), centroidCount)
  val centroidOffX = Mux(centroidCount === 0.U, 0x8000.U(24.W),
    ((centroidSumX + centroidHalf) / centroidCountSafe.pad(24))(23, 0))
  val centroidOffY = Mux(centroidCount === 0.U, 0x8000.U(24.W),
    ((centroidSumY + centroidHalf) / centroidCountSafe.pad(24))(23, 0))
  // Shared centroid position: averaged covered sample set when MSAA is active
  // and not in per-sample shading.  Sample shading evaluates every non-flat
  // varying at the selected sample position; at 1x the pixel centre is the
  // centroid, so the qualifier is a no-op.
  val (cc0, cc1, cc2) =
    edgeValuesAt(fragX, fragY, centroidOffX, centroidOffY)
  val centRaw0 = Mux(perSample, use0, Mux(msaa, cc0, use0))
  val centRaw1 = Mux(perSample, use1, Mux(msaa, cc1, use1))
  val centRaw2 = Mux(perSample, use2, Mux(msaa, cc2, use2))
  val zeroAttrs = VecInit(Seq.fill(4)(0.U(32.W)))
  val attr0E0 = Mux(centroid0, centRaw0, use0)
  val attr0E1 = Mux(centroid0, centRaw1, use1)
  val attr0E2 = Mux(centroid0, centRaw2, use2)
  val attr1E0 = Mux(centroid1, centRaw0, use0)
  val attr1E1 = Mux(centroid1, centRaw1, use1)
  val attr1E2 = Mux(centroid1, centRaw2, use2)
  val attr2E0 = Mux(centroid2, centRaw0, use0)
  val attr2E1 = Mux(centroid2, centRaw1, use1)
  val attr2E2 = Mux(centroid2, centRaw2, use2)
  val attr3E0 = Mux(centroid3, centRaw0, use0)
  val attr3E1 = Mux(centroid3, centRaw1, use1)
  val attr3E2 = Mux(centroid3, centRaw2, use2)
  val interpAttrs = Mux(io.interp,
    interpSlotAt(attr0E0, attr0E1, attr0E2, io.noPersp0, av0, av1, av2),
    zeroAttrs)
  val interpAttrs2 = Mux(io.interp2,
    interpSlotAt(attr1E0, attr1E1, attr1E2, io.noPersp1, bv0, bv1, bv2),
    zeroAttrs)
  val interpAttrs3 = Mux(io.interp3,
    interpSlotAt(attr2E0, attr2E1, attr2E2, io.noPersp2, cv0, cv1, cv2),
    zeroAttrs)
  val interpAttrs4 = Mux(io.interp4,
    interpSlotAt(attr3E0, attr3E1, attr3E2, io.noPersp3, dv0, dv1, dv2),
    zeroAttrs)
  // Unqualified interpolation plane at the fragment anchor (pixel centre, or
  // the selected sample position under sample shading).  Derivative planes are
  // independent of the centroid qualifier and remain 64-byte lines carrying
  // blocks 0/1 only; blocks 2/3 use the selected (centroid/sample) anchor.
  val planeAttrs0 = Mux(io.interp,
    interpSlotAt(use0, use1, use2, io.noPersp0, av0, av1, av2),
    zeroAttrs)
  val planeAttrs2 = Mux(io.interp2,
    interpSlotAt(use0, use1, use2, io.noPersp1, bv0, bv1, bv2),
    zeroAttrs)

  // ------------------------------------------- point/line interpolation
  // Points take every attribute from their single vertex. Lines use the
  // Vulkan strict-line projection t of the fragment centre onto the segment:
  //   t = dot(pr-pa, pb-pa) / |pb-pa|^2
  // 1/w and the perspective-correct varyings use the same weights as the
  // triangle path ((1-t)/wa + t/wb), depth is linear in t, and a noperspective
  // block is linear in t. flat attributes are the provoking-vertex trailer.
  // The weights are normalised to Q16.16 after the parameter multiply, which
  // is exact when 1/w is 1.0 (the common unbounded-projection case) and keeps
  // the datapath within the existing 128-bit divider.
  val lineTq130 = lineDiamond(fragX, fragY)._2
  val lineTq = lineTq130(34, 0).asSInt
  val lineOne = 4294967296L.S(35.W)
  val lineW0 = (lineOne - lineTq).pad(128)
  val lineW1 = lineTq.pad(128)
  val lineW0q = (mul128(lineW0, iw0) >> 32).asSInt
  val lineW1q = (mul128(lineW1, iw1) >> 32).asSInt
  val lineS = lineW0q + lineW1q
  val lineInvw = satU32(lineS)
  def lineSlotOf(noPersp: Bool, a0: Vec[SInt],
                 a1: Vec[SInt]): Vec[UInt] = {
    VecInit(Seq.tabulate(4) { k =>
      val perspN = (mul128(lineW0q, a0(k)) +
                    mul128(lineW1q, a1(k)))(127, 0).asSInt
      val perspQ = signedDiv(perspN, lineS)
      val linearN = (mul128(lineW0, a0(k)) +
                     mul128(lineW1, a1(k)))(127, 0).asSInt
      val linearQ = signedDiv(linearN, 4294967296L.S(128.W))
      Mux(noPersp, satS32(linearQ), satS32(perspQ))
    })
  }
  val lineAttrs = lineSlotOf(io.noPersp0, av0, av1)
  val lineAttrs2 = lineSlotOf(io.noPersp1, bv0, bv1)
  val lineAttrs3 = lineSlotOf(io.noPersp2, cv0, cv1)
  val lineAttrs4 = lineSlotOf(io.noPersp3, dv0, dv1)
  val lineDepthN = (mul128(lineW0, d0) + mul128(lineW1, d1))(127, 0).asSInt
  val lineDepth = satU24(signedDiv(lineDepthN, 4294967296L.S(128.W)))

  val selPoint = effPrimKind === 1.U
  val selLine = effPrimKind === 2.U
  val outInvwInterp = Mux(selPoint, satU32(iw0),
    Mux(selLine, lineInvw, interpInvw))
  val attrsSel0 = Mux(selPoint, VecInit(Seq.tabulate(4)(k => satS32(av0(k)))),
    Mux(selLine, lineAttrs, interpAttrs))
  val attrsSel2 = Mux(selPoint, VecInit(Seq.tabulate(4)(k => satS32(bv0(k)))),
    Mux(selLine, lineAttrs2, interpAttrs2))
  val attrsSel3 = Mux(selPoint, VecInit(Seq.tabulate(4)(k => satS32(cv0(k)))),
    Mux(selLine, lineAttrs3, interpAttrs3))
  val attrsSel4 = Mux(selPoint, VecInit(Seq.tabulate(4)(k => satS32(dv0(k)))),
    Mux(selLine, lineAttrs4, interpAttrs4))

  // ---------------------------------------------- G6.2d fragment derivatives
  // Vulkan fine derivatives from the 2x2 quad neighbours: ddx is the forward
  // difference to (x+1, y) and ddy to (x, y+1).  A neighbour that is not
  // covered by the triangle is the helper invocation: the interpolation plane
  // is simply evaluated at that pixel centre (an extrapolation outside the
  // triangle), exactly as the partial-quad helper rule requires.  The
  // derivative store is the difference of the same Q8.24 slot values the
  // fragment record carries, so dFdx/dFdy operate on the shaded value.
  def interpSlotAt(ee0: SInt, ee1: SInt, ee2: SInt, noPersp: Bool,
                   a0: Vec[SInt], a1: Vec[SInt],
                   a2: Vec[SInt]): Vec[UInt] = {
    // Canonicalise with this triangle's orientation; `area` is constant and
    // already canonical, so the neighbour's scaled weights use it directly.
    val nE0 = Mux(selPositive, ee0, neg64(ee0))
    val nE1 = Mux(selPositive, ee1, neg64(ee1))
    val nE2 = Mux(selPositive, ee2, neg64(ee2))
    val nw0 = mul128(nE1, iw0)
    val nw1 = mul128(nE2, iw1)
    val nw2 = mul128(nE0, iw2)
    val nS = (nw0 + nw1 + nw2)(127, 0).asSInt
    VecInit(Seq.tabulate(4) { k =>
      val perspN = (mul128(nw0, a0(k)) + mul128(nw1, a1(k)) +
                    mul128(nw2, a2(k)))(127, 0).asSInt
      val perspQ = signedDiv(perspN, nS)
      val linearN = (mul128(nE1, a0(k)) + mul128(nE2, a1(k)) +
                     mul128(nE0, a2(k)))(127, 0).asSInt
      val linearQ = signedDiv(linearN, area)
      Mux(noPersp, satS32(linearQ), satS32(perspQ))
    })
  }

  // Helper neighbours at the same anchor offset: pixel centre for
  // non-sample-shaded fragments, the selected sample position for
  // sample-shaded fragments.
  val (srx0, srx1, srx2) =
    sampleEdgeValuesDyn(fragX + 1.U, fragY, sampIdx)
  val (sby0, sby1, sby2) =
    sampleEdgeValuesDyn(fragX, fragY + 1.U, sampIdx)
  val (crx0, crx1, crx2) = edgeValues(fragX + 1.U, fragY)
  val (cby0, cby1, cby2) = edgeValues(fragX, fragY + 1.U)
  val rx0 = Mux(perSample, srx0, crx0)
  val rx1 = Mux(perSample, srx1, crx1)
  val rx2 = Mux(perSample, srx2, crx2)
  val by0 = Mux(perSample, sby0, cby0)
  val by1 = Mux(perSample, sby1, cby1)
  val by2 = Mux(perSample, sby2, cby2)
  val attrsRight = Mux(io.interp,
    interpSlotAt(rx0, rx1, rx2, io.noPersp0, av0, av1, av2), zeroAttrs)
  val attrsBelow = Mux(io.interp,
    interpSlotAt(by0, by1, by2, io.noPersp0, av0, av1, av2), zeroAttrs)
  val attrs2Right = Mux(io.interp2,
    interpSlotAt(rx0, rx1, rx2, io.noPersp1, bv0, bv1, bv2), zeroAttrs)
  val attrs2Below = Mux(io.interp2,
    interpSlotAt(by0, by1, by2, io.noPersp1, bv0, bv1, bv2), zeroAttrs)

  /** Signed Q8.24 difference, saturating to the 32-bit store range. */
  def qDiff(a: UInt, b: UInt): UInt =
    satS32(a.asSInt.pad(64) - b.asSInt.pad(64))
  def derivSlot(cur: Vec[UInt], neighbour: Vec[UInt]): Vec[UInt] =
    VecInit(Seq.tabulate(4)(k => qDiff(neighbour(k), cur(k))))

  val deriv0 = Mux(io.interp, derivSlot(planeAttrs0, attrsRight), zeroAttrs)
  val deriv0Y = Mux(io.interp, derivSlot(planeAttrs0, attrsBelow), zeroAttrs)
  val deriv1 = Mux(io.interp2, derivSlot(planeAttrs2, attrs2Right), zeroAttrs)
  val deriv1Y = Mux(io.interp2, derivSlot(planeAttrs2, attrs2Below), zeroAttrs)
  val fragDerivWords = VecInit(Seq(
    deriv0(0), deriv0(1), deriv0(2), deriv0(3),
    deriv0Y(0), deriv0Y(1), deriv0Y(2), deriv0Y(3),
    deriv1(0), deriv1(1), deriv1(2), deriv1(3),
    deriv1Y(0), deriv1Y(1), deriv1Y(2), deriv1Y(3)
  ))
  val fragDerivData = fragDerivWords.asUInt

  // Vulkan viewport depth is affine in screen space, so the per-vertex
  // 24-bit depths interpolate with the same area-scaled barycentrics.  This
  // removes the host NDC-z mapping from the supported RTL path.
  val depthN = (mul128(E1, d0) + mul128(E2, d1) + mul128(E0, d2))(127, 0).asSInt
  val triInterpDepth = satU24(signedDiv(depthN, area))
  val interpDepth = Mux(selPoint, satU24(d0),
    Mux(selLine, lineDepth, triInterpDepth))

  // Per-sample viewport depth. The area-scaled barycentrics are evaluated at
  // the sample position; the triangle area (and its orientation) is shared
  // with the pixel-centre arithmetic above.
  def sampleDepthAt(x: UInt, y: UInt, s: Int): UInt = {
    val (a0, a1, a2) = sampleEdgeValues(x, y, s)
    val sE0 = Mux(selPositive, a0, neg64(a0))
    val sE1 = Mux(selPositive, a1, neg64(a1))
    val sE2 = Mux(selPositive, a2, neg64(a2))
    val n = (mul128(sE1, d0) + mul128(sE2, d1) + mul128(sE0, d2))(127, 0).asSInt
    satU24(signedDiv(n, area))
  }

  val unshMaskEff = Mux(perSample, unshadedMask, 0.U(8.W))
  val perSampleWriteCov = (1.U(8.W) << sampIdx) |
    Mux(sampIdx === firstSampIdx, unshMaskEff, 0.U(8.W))
  val fragCoverage = Mux(perSample, perSampleWriteCov, fragMaskFull)
  val fragSampleDepths = VecInit((0 until 8).map(s => sampleDepthAt(fragX, fragY, s)))
  // Unshaded covered samples take the lowest selected sample's depth; their
  // record coverage is owned by that selected sample's fragment record.
  val fragSampleDepthsEff = VecInit((0 until 8).map { s =>
    Mux(unshMaskEff(s), fragSampleDepths(firstSampIdx), fragSampleDepths(s))
  })

  // ------------------------------------------------------- depth-bias slope
  // Compute the triangle's maximum viewport-depth slope m = max(|dz/dx|,
  // |dz/dy|) in framebuffer space from the original three triangle vertices
  // (the assembler's 16.16 screen coordinates and 24-bit viewport depth).
  // Vulkan applies polygon depth bias regardless of polygonMode, so use the
  // original triangle even when polygonMode emits edges/points. Actual point
  // and line topologies have no polygon slope and report zero.
  def abs128S(v: SInt): UInt = {
    val neg = 0.U(128.W) - v.asUInt
    Mux(v < 0.S, neg, v.asUInt)
  }
  val sdx1 = ov1x - ov0x
  val sdy1 = ov1y - ov0y
  val sdx2 = ov2x - ov0x
  val sdy2 = ov2y - ov0y
  val sdz1 = od1 - od0
  val sdz2 = od2 - od0
  val slopeDen = mul128(sdx1, sdy2) - mul128(sdx2, sdy1)
  val slopeNx = mul128(sdz1, sdy2) - mul128(sdz2, sdy1)
  val slopeNy = mul128(sdx1, sdz2) - mul128(sdx2, sdz1)
  val slopeAbsX = abs128S(slopeNx)
  val slopeAbsY = abs128S(slopeNy)
  val slopeAbsD = abs128S(slopeDen)
  val slopeMax = Mux(slopeAbsX > slopeAbsY, slopeAbsX, slopeAbsY)
  // m_q24 = maxnum / |den| * 65536 * (2^24 / (2^24 - 1)); the bounded
  // output uses raw 24-bit-depth units per pixel, which equals Q8.24
  // normalized depth slope to within one raw 24-bit ULP.
  val slopeNum = Cat(slopeMax(79, 0), 0.U(16.W))
  val slopeDenW = Mux(slopeAbsD === 0.U, 1.U(96.W), slopeAbsD(95, 0))
  val slopeQ = slopeNum / slopeDenW
  val slopeQS = Mux(slopeAbsD === 0.U, 0.U(32.W),
    Mux(slopeQ > "hffffffff".U(96.W), "hffffffff".U(32.W),
      slopeQ(31, 0)))
  val slopeWord = Mux(primKind === 0.U, slopeQS, 0.U(32.W))

  // ------------------------------------------------------- fragment record
  // Little-endian 512-bit write payload; word 0 is in bits 31:0.
  val flatWord = Mux(io.interp3, wordOf(line3, 12),
    Mux(io.interp2, wordOf(line2, 4),
      Mux(io.interp, wordOf(line1, 8), wordOf(line0, 4))))
  val primWord = Mux(io.interp3, wordOf(line3, 13),
    Mux(io.interp2, wordOf(line2, 5),
      Mux(io.interp, wordOf(line1, 9), wordOf(line0, 5))))
  val outInvw = Mux(effPrimKind === 0.U,
    Mux(io.interp, outInvwInterp, wordOf(line0, 3)),
    outInvwInterp)
  val fragWords = VecInit(Seq(
    fragX.pad(32),
    fragY.pad(32),
    interpDepth.pad(32),   // RTL-interpolated 24-bit viewport depth
    Mux(biasSlopeEn, biasSlopeWord, tri),  // triangle index or bias slope
    flatWord,              // flat provoking-vertex payload
    outInvw,               // 1/w: v0 in legacy, interpolated in G6.2 mode
    0.U(32.W),
    primWord,              // primitive id (G6.1 assembly)
    Mux(io.interp, attrsSel0(0), 0.U(32.W)),
    Mux(io.interp, attrsSel0(1), 0.U(32.W)),
    Mux(io.interp, attrsSel0(2), 0.U(32.W)),
    Mux(io.interp, attrsSel0(3), 0.U(32.W)),
    Mux(io.interp2, attrsSel2(0), 0.U(32.W)),
    Mux(io.interp2, attrsSel2(1), 0.U(32.W)),
    Mux(io.interp2, attrsSel2(2), 0.U(32.W)),
    Mux(io.interp2, attrsSel2(3), 0.U(32.W))
  ))
  val fragData = fragWords.asUInt

  // MSAA side record (second 64-byte line): coverage in word 0, the
  // per-sample depths in words 1..4 (4x) or 1..8 (8x), zeros elsewhere. For
  // 4x the upper four depth words stay zero so the record is unchanged.
  val fragWords2 = VecInit(Seq(
    fragCoverage.pad(32)
  ) ++ (0 until 8).map { s =>
    if (s < 4) fragSampleDepthsEff(s).pad(32)
    else Mux(msaa8, fragSampleDepthsEff(s), 0.U(32.W)).pad(32)
  } ++ Seq(
    Mux(perSample, sampIdx.pad(32), 0.U(32.W)),
    Mux(perSample, fragMaskFull.pad(32), 0.U(32.W))
  ) ++ Seq.fill(5)(0.U(32.W)))
  val fragData2 = fragWords2.asUInt

  // G6.2e extension line: blocks 2/3 in Q8.24 at bytes0..15 and 16..31,
  // zeros in bytes32..63. It is emitted last so the ROP prefix and the
  // derivative line offsets stay unchanged for every block count.
  val fragExtWords = VecInit(Seq(
    Mux(io.interp3, attrsSel3(0), 0.U(32.W)),
    Mux(io.interp3, attrsSel3(1), 0.U(32.W)),
    Mux(io.interp3, attrsSel3(2), 0.U(32.W)),
    Mux(io.interp3, attrsSel3(3), 0.U(32.W)),
    Mux(io.interp4, attrsSel4(0), 0.U(32.W)),
    Mux(io.interp4, attrsSel4(1), 0.U(32.W)),
    Mux(io.interp4, attrsSel4(2), 0.U(32.W)),
    Mux(io.interp4, attrsSel4(3), 0.U(32.W))
  ) ++ Seq.fill(8)(0.U(32.W)))
  val fragExtData = fragExtWords.asUInt

  def fragLineData(idx: UInt): UInt = {
    Mux(msaa && idx === msaaLineIdx, fragData2,
      Mux(derivMode && idx === derivLineIdx, fragDerivData,
        Mux(extP && idx === extLineIdx, fragExtData, fragData)))
  }


  val badConfig = (io.widthIn === 0.U) || (io.widthIn > MaxDim.U) ||
                  (io.heightIn === 0.U) || (io.heightIn > MaxDim.U) ||
                  (io.samples =/= 1.U && io.samples =/= 4.U &&
                   io.samples =/= 8.U) ||
                  // Derivatives need at least one interpolated varying block.
                  (io.derivatives && !io.interp && !io.interp2) ||
                  // G6.5 sample-rate shading is defined for 4x/8x MSAA only.
                  (io.sampleShading && io.samples =/= 4.U &&
                   io.samples =/= 8.U) ||
                  // Fractional sample shading count is 1..samples (0 = all);
                  // reject out-of-range or count without sample shading.
                  (io.shadedSamples =/= 0.U && !io.sampleShading) ||
                  (io.sampleShading && io.shadedSamples =/= 0.U &&
                   io.shadedSamples > io.samples) ||
                  // Interpolation blocks must be dense and qualifiers require
                  // their block; missing block/qualifier combinations fault
                  // loudly rather than silently reading stale record bytes.
                  (io.interp2 && !io.interp) ||
                  (io.interp3 && !io.interp2) ||
                  (io.interp4 && !io.interp3) ||
                  (io.noPersp2 && !io.interp3) ||
                  (io.noPersp3 && !io.interp4) ||
                  // Centroid flags require the corresponding interpolated
                  // block.  Centroid with derivatives is defined (the
                  // derivative uses the unqualified interpolation plane).
                  (io.centroid0 && !io.interp) ||
                  (io.centroid1 && !io.interp2) ||
                  (io.centroid2 && !io.interp3) ||
                  (io.centroid3 && !io.interp4) ||
                  // G6.11: point/line rasterization is 1x only. MSAA lines
                  // and points and derivatives on them are rejected loudly
                  // (fault 2) instead of silently using the triangle path.
                  (io.primKind > 2.U) ||
                  (io.polygonMode > 2.U) ||
                  (io.primKind =/= 0.U && io.samples =/= 1.U) ||
                  (io.primKind =/= 0.U && io.derivatives) ||
                  // Polygon LINE/POINT modes share the point/line coverage
                  // rules: 1x only and no derivative lines.
                  ((io.primKind === 0.U && io.polygonMode =/= 0.U) &&
                   (io.samples =/= 1.U || io.derivatives)) ||
                  // PointSize is 16.16 and has a 1/16-pixel granularity in
                  // this implementation: 1.0..64.0, low 12 bits zero.
                  ((io.primKind === 1.U ||
                    (io.primKind === 0.U && io.polygonMode === 2.U)) &&
                   !io.perVertexPointSize &&
                   ((io.pointSize < 65536.U) ||
                    (io.pointSize > (64.U << 16)) ||
                    (io.pointSize(11, 0) =/= 0.U))) ||
                  // LineWidth is 16.16: 1.0..8.0 in 1/16-pixel steps. Widths
                  // outside the advertised range/granularity fault loudly.
                  (io.primKind === 2.U &&
                   ((io.lineWidth < 65536.U) ||
                    (io.lineWidth > (8.U << 16)) ||
                    (io.lineWidth(11, 0) =/= 0.U)))

  def nextTriangle(): Unit = {
    when(polyTri && subIdx =/= 2.U) {
      subIdx := subIdx + 1.U
      state := sSetup
    }.otherwise {
      tri := tri + 1.U
      subIdx := 0.U
      when(tri + 1.U === triCount) {
        state := sCount
      }.otherwise {
        state := sFetch0
      }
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

  /** Finish the current fragment record: advance to the next selected
    * sample under sample shading, or consume the emitted pixel's bit and
    * advance the row/quad.
    */
  def completeFragmentWrite(): Unit = {
    fragCount := fragCount + 1.U
    when(perSample && sampRem =/= 0.U) {
      val next = PriorityEncoder(sampRem)
      sampIdx := next
      sampRem := sampRem & ~(1.U(8.W) << next)
      fragLine := 0.U
      state := sFrag
    }.otherwise {
      state := sScan
      // Clear the emitted pixel's bit; advance only when both row bits are
      // consumed. fragX is either curX or curX+1.
      val right = fragX =/= curX
      val rest = Mux(right, Cat(0.U(1.W), curMask(0)),
                          Cat(curMask(1), 0.U(1.W)))
      when(rest === 0.U) { advanceQuad() }.otherwise { curMask := rest }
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
        primKind := io.primKind
        polygonMode := io.polygonMode
        perVertexPointSize := io.perVertexPointSize
        perTriangleScissor := io.perTriangleScissor
        subIdx := 0.U
        pointSize := io.pointSize
        lineWidth := io.lineWidth
        derivEn := io.derivatives
        biasSlopeEn := io.biasSlope
        biasSlopeWord := 0.U
        sampleShading := io.sampleShading
        shadedSamples := io.shadedSamples
        centroid0 := io.centroid0
        centroid1 := io.centroid1
        centroid2 := io.centroid2
        centroid3 := io.centroid3
        fragLine := 0.U
        sampIdx := 0.U
        sampRem := 0.U
        firstSampIdx := 0.U
        unshadedMask := 0.U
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
        state := Mux(io.interp2, sFetch2,
          Mux(perVertexPointSize, sFetchPS,
            Mux(perTriangleScissor, sFetchSC, sSetup)))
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
        state := Mux(io.interp3, sFetch3,
          Mux(perVertexPointSize, sFetchPS,
            Mux(perTriangleScissor, sFetchSC, sSetup)))
      }
    }

    is(sFetch3) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := vtxLine3
      when(io.mem.req.ready) { state := sWait3 }
    }

    is(sWait3) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        line3 := io.mem.resp.bits.data
        state := Mux(perVertexPointSize, sFetchPS,
          Mux(perTriangleScissor, sFetchSC, sSetup))
      }
    }

    is(sFetchPS) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := vtxLinePS
      when(io.mem.req.ready) { state := sWaitPS }
    }

    is(sWaitPS) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        linePS := io.mem.resp.bits.data
        state := Mux(perTriangleScissor, sFetchSC, sSetup)
      }
    }

    is(sFetchSC) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := vtxLineSC
      when(io.mem.req.ready) { state := sWaitSC }
    }

    is(sWaitSC) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        lineSC := io.mem.resp.bits.data
        state := sSetup
      }
    }

    is(sSetup) {
      biasSlopeWord := slopeWord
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
        // Every set bit in rowBits was already produced by pixelCovered, so a
        // set bit is covered by construction; no second coverage evaluation is
        // needed (and for line coverage that would duplicate the interval
        // datapath).
        when(fragCount >= MaxFrags.U) {
          fault := 1.U
          state := sAbort
        }.otherwise {
          val nextX = Mux(selectRight, curX + 1.U, curX)
          fragX := nextX
          fragY := rowY
          when(perSample) {
            val cov = sampleMaskAt(nextX, rowY)
            val nReq = Mux(shadedSamples === 0.U ||
                           shadedSamples >= sampleCount,
                           sampleCount, shadedSamples)
            val sel = selectLowest(cov, nReq)
            val first = PriorityEncoder(sel)
            sampIdx := first
            sampRem := sel & ~(1.U(8.W) << first)
            firstSampIdx := first
            unshadedMask := cov & ~sel
          }
          fragLine := 0.U
          state := sFrag
        }
      }
    }

    is(sFrag) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := fragAddr + (fragLine << 6).pad(c.addrBits)
      io.mem.req.bits.data := fragLineData(fragLine)
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sFragResp }
    }

    is(sFragResp) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(fragLine + 1.U < fragLineCount) {
          fragLine := fragLine + 1.U
          state := sFrag
        }.otherwise {
          completeFragmentWrite()
        }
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

  // Graphics memory translation fault: stop without issuing any further
  // memory traffic and report a precise translation fault (code 4).
  when(busy && io.memFault =/= 0.U) {
    fault := 4.U
    state := sAbort
  }
}
