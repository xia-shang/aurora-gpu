package aurora

import chisel3._
import chisel3.util._

/** Host-visible configuration and status of the [[PrimitiveAssembler]].
  *
  * All viewport and depth-range values are signed 16.16 fixed point. The
  * assembler consumes the vertex shader's clip-space output records
  * (`out_stride` bytes each: `float x, y, z, w` in the first 16 bytes, then
  * one 16-byte vec4 per output location) and produces the packed 128-byte
  * triangle records the [[Rasterizer]] consumes.
  */
class PrimitiveAssemblerIO(c: AuroraConfig) extends Bundle {
  val start = Input(Bool())
  val inBase = Input(UInt(c.addrBits.W))
  val vertexCount = Input(UInt(32.W))
  // Logical input-assembly vertex/index count for the pipeline-statistics
  // IA_VERTICES counter (per instance; 0 when not supplied).
  val inputCount = Input(UInt(32.W))
  // Number of primitives to assemble. The host derives it from the vertex or
  // index count and the topology, so the block only has to iterate.
  val primCount = Input(UInt(32.W))
  // Input-assembly topology (4-bit encoding, G6.1/G6.11/adjacency):
  //   0 triangle list, 1 triangle strip, 2 triangle fan,
  //   3 point list, 4 line list, 5 line strip,
  //   6 line list with adjacency, 7 line strip with adjacency,
  //   8 triangle list with adjacency, 9 triangle strip with adjacency.
  // Adjacency topologies fetch the full primitive window (4 or 6 vertices)
  // for validation but build the rasterized record from the Vulkan main
  // primitive only: line vertices (1,2) for adjacency lines, and triangle
  // vertices (0,2,4) for adjacency triangles. Point/line records carry one or
  // two screen vertices in the same packed record ABI as a triangle; the
  // rasterizer's primitive-kind input selects the coverage rule.
  val topology = Input(UInt(4.W))
  // Optional index buffer (G6.1b). When `indexed` is set each input vertex
  // index is fetched from `indexBase + (indexFirst + position) * size`, the
  // vertex offset is added, and `vertexBaseIndex` is subtracted to address the
  // staged vertex records.
  val indexed = Input(Bool())
  val indexBase = Input(UInt(c.addrBits.W))
  // Index format encoding: 0 = UINT16, 1 = UINT32, 2 = UINT8 (3 = invalid).
  // The legacy 0/1 encodings are preserved for the host/script ABI.
  val indexFormat = Input(UInt(2.W))
  val indexFirst = Input(UInt(32.W))
  val vertexOffset = Input(SInt(32.W))
  val vertexBaseIndex = Input(UInt(32.W))
  // G6.1c primitive restart for indexed strips/fans and (when
  // VK_EXT_primitive_topology_list_restart is enabled by the pipeline/device)
  // list topologies. The reset value comes from the index format (0xFF for
  // UINT8, 0xFFFF for UINT16, 0xFFFFFFFF for UINT32); a reset index ends the
  // current segment and is not a vertex.
  val restartEnable = Input(Bool())
  // G6.10 instancing: the assembler iterates [0, instanceCount) internally and
  // fetches each instance's vertex-shader records at
  // inBase + instance * instanceStride + index * inStride. The host runs the
  // vertex stage once per instance; the triangle generation itself stays here.
  val instanceCount = Input(UInt(32.W))
  val instanceStride = Input(UInt(32.W))
  val inStride = Input(UInt(16.W))
  val triBase = Input(UInt(c.addrBits.W))
  val primCountAddr = Input(UInt(c.addrBits.W))
  val tvBase = Input(UInt(c.addrBits.W))
  val vpX = Input(SInt(32.W))
  val vpY = Input(SInt(32.W))
  val vpW = Input(SInt(32.W))
  val vpH = Input(SInt(32.W))
  val depthMin = Input(SInt(32.W))
  val depthMax = Input(SInt(32.W))
  // G6.3b: depthClampEnable skips the near/far depth clip planes; the
  // viewport transform clamps z into the viewport depth range
  // [min(n,f), max(n,f)] (which can lie outside [0,1] with
  // VK_EXT_depth_range_unrestricted), then the bounded 24-bit depth output
  // saturates to the attachment's [0,1] range.
  val depthClamp = Input(Bool())
  // VK_EXT_depth_clip_control negativeOneToOne: near clip plane z >= -w,
  // far plane remains w - z >= 0, and NDC z [-1,1] maps to viewport [0,1].
  val negativeOneToOne = Input(Bool())
  val cullFront = Input(Bool())
  val cullBack = Input(Bool())
  val frontCcw = Input(Bool())
  val provokingLast = Input(Bool())
  val guard = Input(UInt(4.W))
  val payloadOffset = Input(UInt(16.W))
  // G6.2 varying interpolation: byte offset of a 16-byte attribute block in
  // the vertex-shader output record. Zero selects the legacy flat-only
  // triangle-record layout. The block is converted to four Q8.24 words and
  // carried per vertex so the rasterizer can interpolate it.
  val attrOffset = Input(UInt(16.W))
  // G6.2 second varying block: when non-zero the assembler emits the extended
  // 192-byte triangle-record layout with another four Q8.24 words per vertex.
  // Requires attrOffset to be non-zero.
  val attr2Offset = Input(UInt(16.W))
  // G6.2e third/fourth varying blocks (blocks 2/3): non-zero selects the
  // 256-byte extended triangle-record layout (blocks 0..3, 4 lines) and
  // requires the preceding offset to be non-zero.
  val attr3Offset = Input(UInt(16.W))
  val attr4Offset = Input(UInt(16.W))
  // StorageInputOutput16 per-block format flags: bit i selects packed
  // binary16 components (first 8 bytes of the 16-byte slot) for block i
  // instead of the legacy four binary32 words.
  val attr16 = Input(UInt(4.W))
  // Byte offset of the vertex shader's gl_PointSize float (0 = absent). When
  // non-zero the assembler reads and quantises it per vertex to Q16.16
  // (1.0..64.0, 1/16-pixel steps) and appends a 64-byte point-size line to
  // every triangle record (words 0..2 hold v0/v1/v2 sizes).
  val pointSizeOffset = Input(UInt(16.W))
  // Core multiViewport / BuiltIn ViewportIndex: byte offset of the signed
  // 32-bit viewport index in the vertex-shader output record (0 = absent).
  // When non-zero the assembler selects the provoking vertex's index in
  // [0, viewportCount), reads one 64-byte-aligned viewport/scissor slot line
  // from `viewportTableBase + index*64`, transforms the primitive with that
  // slot, discards out-of-range primitives, and appends a trailing 64-byte
  // line carrying the selected scissor rectangle for the Rasterizer.
  val viewportIndexOffset = Input(UInt(16.W))
  val viewportCount = Input(UInt(5.W))
  val viewportTableBase = Input(UInt(c.addrBits.W))
  // User-defined ClipDistance/CullDistance vertex outputs: 16-byte aligned
  // 32-byte blocks inside the vertex record and active plane counts (0..8
  // each, combined <= 8).  Zero counts keep the legacy path bit/cycle-exact.
  val clipOffset = Input(UInt(16.W))
  val clipCount = Input(UInt(4.W))
  val cullOffset = Input(UInt(16.W))
  val cullCount = Input(UInt(4.W))
  val busy = Output(Bool())
  val done = Output(Bool())
  val triCount = Output(UInt(32.W))
  val fault = Output(UInt(8.W))
  val dbgState = Output(UInt(6.W))
  // Hardware pipeline-statistics counters for the last job:
  // IA vertices/primitives and clipping invocations/primitives. These are
  // consumed by the top-level PipelineStats unit only when a query is armed.
  val statVertices = Output(UInt(64.W))
  val statPrimitives = Output(UInt(64.W))
  val statClippingInvocations = Output(UInt(64.W))
  val statClippingPrimitives = Output(UInt(64.W))
  /** Graphics translation fault from the top-level memory translator (0 none,
    * 4 = Sv39 translation fault). Checked while busy in any wait state. */
  val memFault = Input(UInt(8.W))
  val mem = new AuroraMemPort(c)
}

/** Fixed-function primitive assembly for the supported RTL graphics subset.
  *
  * For each input primitive (a triangle list, strip or fan) the block
  *
  *  - fetches up to three vertex indices (directly or through an optional
  *    UINT8/UINT16/UINT32 index buffer) and the corresponding vertex-shader
  *    records,
  *  - for indexed draws with `restartEnable`, treats the index type's reset
  *    value (0xFF/0xFFFF/0xFFFFFFFF) as a segment boundary, restarting the
  *    strip winding parity and the fan origin and discarding incomplete list
  *    primitives, and never fetches it as a vertex,
  *  - converts the IEEE-754 clip-space `x,y,z,w` to signed Q32.32,
  *  - clips the triangle against the Vulkan depth range (`0 <= z <= w`) and
  *    an axis-aligned guard band (`|x|,|y| <= guard*w`), interpolating new
  *    vertices in Q32.32,
  *  - performs the perspective divide and the Vulkan viewport transform in
  *    fixed point, producing 16.16 screen positions, 24-bit depth and a
  *    16.16 `1/w`,
  *  - applies Vulkan front-face/winding culling, and
  *  - writes packed 128-byte triangle records (the [[Rasterizer]] ABI) plus a
  *    per-input-vertex transformed record.
  *
  * G6.2 varying interpolation: when `attrOffset` is non-zero the assembler
  * reads a 16-byte float attribute block from each vertex-shader output record,
  * converts it to four Q8.24 words and writes them into triangle-record words
  * 4..7. The flat provoking-vertex payload and primitive id move to the unused
  * trailing 32 bytes. A second non-zero `attr2Offset` selects the extended
  * 192-byte triangle record with another four Q8.24 words per vertex (bytes
  * 96..143). The rasterizer then interpolates the attributes and 1/w
  * perspective-correctly (or screen-linearly for a noperspective block); the
  * host no longer does it for the carried fragment inputs. `attrOffset == 0`
  * keeps the legacy G6.1 layout and behaviour.
  *
  * Provoking vertex: Vulkan's flat attribute value comes from one vertex of
  * the primitive (last for triangle lists, configurable to first). The
  * assembler reads the 32-bit payload at `payloadOffset` from that vertex and
  * stamps it into every generated triangle record; the rasterizer forwards
  * that payload word into the fragment record.
  *
  * Triangle records use the existing ABI (`x, y, depth24, invw, color,
  * primitive id, pad, pad` per 32-byte vertex) so the rasterizer and ROP are
  * unchanged. The fragment record's word 7 carries the primitive id through
  * the rasterizer.
  *
  * The Q32.32 perspective/clip divides are combinational in this increment;
  * the block is a functional bring-up slice, and an iterative divider is a
  * later area/timing optimisation.
  *
  * Faults: 0 none, 1 output-triangle overflow, 2 bad configuration (stride,
  * guard, viewport, alignment, payload offset, topology), 3 vertex index out
  * of the staged range.
  */
class PrimitiveAssembler(c: AuroraConfig) extends Module {
  require(c.dataBits == 512, "PrimitiveAssembler expects a 512-bit memory port")
  require(c.addrBits >= 32, "PrimitiveAssembler needs a >= 32-bit address")

  val io = IO(new PrimitiveAssemblerIO(c))

  val MaxPoly = 20
  val TrisPerInput = 16
  val MaxFaultOverflow = 1
  val MaxFaultConfig = 2
  val MaxFaultIndex = 3

  class ClipVertex extends Bundle {
    val x = SInt(64.W)
    val y = SInt(64.W)
    val z = SInt(64.W)
    val w = SInt(64.W)
    val payload = UInt(32.W)
    val attr0 = SInt(32.W)
    val attr1 = SInt(32.W)
    val attr2 = SInt(32.W)
    val attr3 = SInt(32.W)
    val attr2_0 = SInt(32.W)
    val attr2_1 = SInt(32.W)
    val attr2_2 = SInt(32.W)
    val attr2_3 = SInt(32.W)
    val attr3_0 = SInt(32.W)
    val attr3_1 = SInt(32.W)
    val attr3_2 = SInt(32.W)
    val attr3_3 = SInt(32.W)
    val attr4_0 = SInt(32.W)
    val attr4_1 = SInt(32.W)
    val attr4_2 = SInt(32.W)
    val attr4_3 = SInt(32.W)
    val ps = UInt(32.W)
    val vpIndex = UInt(32.W)
    // User ClipDistance/CullDistance values in signed Q16.16.
    val clipDist = Vec(8, SInt(32.W))
    val cullDist = Vec(8, SInt(32.W))
    val finite = Bool()
  }

  class ScreenVertex extends Bundle {
    val sx = SInt(64.W)
    val sy = SInt(64.W)
    val depth = UInt(24.W)
    val invw = UInt(32.W)
    val payload = UInt(32.W)
    val attr0 = SInt(32.W)
    val attr1 = SInt(32.W)
    val attr2 = SInt(32.W)
    val attr3 = SInt(32.W)
    val attr2_0 = SInt(32.W)
    val attr2_1 = SInt(32.W)
    val attr2_2 = SInt(32.W)
    val attr2_3 = SInt(32.W)
    val attr3_0 = SInt(32.W)
    val attr3_1 = SInt(32.W)
    val attr3_2 = SInt(32.W)
    val attr3_3 = SInt(32.W)
    val attr4_0 = SInt(32.W)
    val attr4_1 = SInt(32.W)
    val attr4_2 = SInt(32.W)
    val attr4_3 = SInt(32.W)
    val ps = UInt(32.W)
  }

  private val stEnc = Enum(60)
  val sIdle = stEnc(0)
  val sPosReq = stEnc(1)
  val sPosWait = stEnc(2)
  val sPayReq = stEnc(3)
  val sPayWait = stEnc(4)
  val sNextVert = stEnc(5)
  val sClipStart = stEnc(6)
  val sClipEdge = stEnc(7)
  val sXform = stEnc(8)
  val sTriStart = stEnc(9)
  val sTriEmit = stEnc(10)
  val sWr0 = stEnc(11)
  val sWr0Wait = stEnc(12)
  val sWr1 = stEnc(13)
  val sWr1Wait = stEnc(14)
  val sNextTri = stEnc(15)
  val sTvStart = stEnc(16)
  val sTvReq = stEnc(17)
  val sTvWait = stEnc(18)
  val sTvWr = stEnc(19)
  val sTvWrWait = stEnc(20)
  val sCount = stEnc(21)
  val sCountWait = stEnc(22)
  val sAttrReq = stEnc(23)
  val sAttrWait = stEnc(24)
  val sAbort = stEnc(25)
  val sAttr2Req = stEnc(26)
  val sAttr2Wait = stEnc(27)
  val sWr2 = stEnc(28)
  val sWr2Wait = stEnc(29)
  val sVertStart = stEnc(30)
  val sIdxReq = stEnc(31)
  val sIdxWait = stEnc(32)
  val sClipLine = stEnc(33)
  val sAttr3Req = stEnc(34)
  val sAttr3Wait = stEnc(35)
  val sAttr4Req = stEnc(36)
  val sAttr4Wait = stEnc(37)
  val sWr3 = stEnc(38)
  val sWr3Wait = stEnc(39)
  val sPsReq = stEnc(40)
  val sPsWait = stEnc(41)
  val sWrPS = stEnc(42)
  val sWrPSWait = stEnc(43)
  val sVpReq = stEnc(44)
  val sVpWait = stEnc(45)
  val sVpTableReq = stEnc(46)
  val sVpTableWait = stEnc(47)
  val sWrVP = stEnc(48)
  val sWrVPWait = stEnc(49)
  val sScanReq = stEnc(50)
  val sScanWait = stEnc(51)
  val sClip0Req = stEnc(52)
  val sClip0Wait = stEnc(53)
  val sClip1Req = stEnc(54)
  val sClip1Wait = stEnc(55)
  val sCull0Req = stEnc(56)
  val sCull0Wait = stEnc(57)
  val sCull1Req = stEnc(58)
  val sCull1Wait = stEnc(59)

  val state = RegInit(sIdle)
  val busy = RegInit(false.B)
  val done = RegInit(false.B)
  val fault = RegInit(0.U(8.W))
  val outTris = RegInit(0.U(32.W))

  val inBase = RegInit(0.U(c.addrBits.W))
  val vertexCount = RegInit(0.U(32.W))
  val inputCount = RegInit(0.U(32.W))
  val statVerticesReg = RegInit(0.U(64.W))
  val statPrimitivesReg = RegInit(0.U(64.W))
  val statClippingInvocationsReg = RegInit(0.U(64.W))
  val primCount = RegInit(0.U(32.W))
  val topology = RegInit(0.U(4.W))
  val indexed = RegInit(false.B)
  val indexBase = RegInit(0.U(c.addrBits.W))
  val indexFormat = RegInit(0.U(2.W))
  val indexFirst = RegInit(0.U(32.W))
  val vertexOffset = RegInit(0.S(32.W))
  val vertexBaseIndex = RegInit(0.U(32.W))
  val restartEnable = RegInit(false.B)
  val instCount = RegInit(1.U(32.W))
  val instStride = RegInit(0.U(32.W))
  val instIdx = RegInit(0.U(32.W))
  val inStride = RegInit(0.U(16.W))
  val triBase = RegInit(0.U(c.addrBits.W))
  val primCountAddr = RegInit(0.U(c.addrBits.W))
  val tvBase = RegInit(0.U(c.addrBits.W))
  val vpX = RegInit(0.S(32.W))
  val vpY = RegInit(0.S(32.W))
  val vpW = RegInit(0.S(32.W))
  val vpH = RegInit(0.S(32.W))
  val depthMin = RegInit(0.S(32.W))
  val depthMax = RegInit(0.S(32.W))
  val depthClamp = RegInit(false.B)
  val negativeOneToOne = RegInit(false.B)
  val cullFront = RegInit(false.B)
  val cullBack = RegInit(false.B)
  val frontCcw = RegInit(false.B)
  val provokingLast = RegInit(true.B)
  val guard = RegInit(2.U(4.W))
  val payloadOffset = RegInit(0.U(16.W))
  val attrOffset = RegInit(0.U(16.W))
  val attr2Offset = RegInit(0.U(16.W))
  val attr3Offset = RegInit(0.U(16.W))
  val attr4Offset = RegInit(0.U(16.W))
  val attr16 = RegInit(0.U(4.W))
  val pointSizeOffset = RegInit(0.U(16.W))
  val hasPointSizeLine = pointSizeOffset =/= 0.U
  val viewportIndexOffset = RegInit(0.U(16.W))
  val viewportCount = RegInit(0.U(5.W))
  val viewportTableBase = RegInit(0.U(c.addrBits.W))
  val hasVpLine = viewportIndexOffset =/= 0.U
  val clipOffset = RegInit(0.U(16.W))
  val clipCount = RegInit(0.U(4.W))
  val cullOffset = RegInit(0.U(16.W))
  val cullCount = RegInit(0.U(4.W))
  val clipLineLo = RegInit(0.U(c.dataBits.W))
  val cullLineLo = RegInit(0.U(c.dataBits.W))
  val lastPlane = Wire(UInt(4.W))
  lastPlane := 5.U + clipCount
  // Per-primitive effective viewport/scissor loaded from the slot table.
  val primVpX = RegInit(0.S(32.W))
  val primVpY = RegInit(0.S(32.W))
  val primVpW = RegInit(0.S(32.W))
  val primVpH = RegInit(0.S(32.W))
  val primDepthMin = RegInit(0.S(32.W))
  val primDepthMax = RegInit(0.S(32.W))
  val primScX = RegInit(0.S(32.W))
  val primScY = RegInit(0.S(32.W))
  val primScW = RegInit(0.U(32.W))
  val primScH = RegInit(0.U(32.W))
  val provVpIndex = RegInit(0.U(32.W))
  val interp = attrOffset =/= 0.U
  val interp2 = attr2Offset =/= 0.U
  val interp3 = attr3Offset =/= 0.U
  val interp4 = attr4Offset =/= 0.U

  val inTris = RegInit(0.U(32.W))
  val maxOutTris = RegInit(0.U(32.W))
  val tri = RegInit(0.U(32.W))
  val vfetch = RegInit(0.U(3.W))
  // Vertex index of the record currently being fetched for this primitive.
  // Non-indexed draws use the topology position directly; indexed draws map
  // the fetched index through vertexOffset/vertexBaseIndex.
  val fetchStage = RegInit(0.U(32.W))
  // Restart-aware topology cursor. `slotBase` is the index slot (relative to
  // `indexFirst`) where the current segment starts; `segPrim` is the number of
  // primitives already processed in that segment. Both reset/advance on a
  // restart index so strip winding parity, fan origin and list primitive
  // alignment restart with the new segment. Without restart slotBase stays 0
  // and segPrim tracks `tri`.
  val slotBase = RegInit(0.U(32.W))
  val segPrim = RegInit(0.U(32.W))
  // Indexed list restart pre-scan: read all nFetch indices of one list
  // primitive before fetching any vertex record so an incomplete/discarded
  // segment after a reset never fetches a vertex (or faults on a staged
  // range that covers only complete primitives). scanDone marks that the
  // current primitive's scan passed and vertex fetching may proceed.
  val scanIdx = RegInit(0.U(3.W))
  val scanDone = RegInit(false.B)
  // Full fetched primitive window. Non-adjacency topologies use slots 0..2;
  // adjacency lines fetch 4 slots and adjacency triangles fetch 6 slots so
  // every fetched index is validated and staged, even though only the main
  // primitive's vertices are clipped/rasterized.
  val inV = Reg(Vec(6, new ClipVertex))
  val provPayload = RegInit(0.U(32.W))

  // Two polygon buffers for Sutherland-Hodgman ping-pong.
  val poly = Reg(Vec(2, Vec(MaxPoly, new ClipVertex)))
  val srcSel = RegInit(0.U(1.W))
  val nPoly = RegInit(0.U(5.W))
  val iEdge = RegInit(0.U(5.W))
  val plane = RegInit(0.U(4.W))
  val outPoly = RegInit(0.U(5.W))

  val sVerts = Reg(Vec(MaxPoly, new ScreenVertex))
  // Vertices of the primitive record currently being written. Triangles set
  // these from the clipped fan (v0, vk, vk+1); points and lines use the first
  // one/two and duplicate the last into the unused slots.
  val recVerts = Reg(Vec(3, new ScreenVertex))
  val xfIdx = RegInit(0.U(5.W))
  val fanK = RegInit(1.U(5.W))
  val wTri = RegInit(0.U(32.W))  // output triangle counter for this input tri

  val tvIdx = RegInit(0.U(32.W))
  // `tvWord` is written in sTvWait and consumed in sTvWr.
  val tvWord = RegInit(0.U(256.W))

  io.busy := busy
  io.done := done
  io.triCount := outTris
  io.fault := fault
  io.dbgState := state
  io.statVertices := statVerticesReg
  io.statPrimitives := statPrimitivesReg
  io.statClippingInvocations := statClippingInvocationsReg
  io.statClippingPrimitives := outTris.pad(64)
  io.mem.resp.ready := true.B

  done := false.B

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

  def alignDown64(a: UInt): UInt = Cat(a(c.addrBits - 1, 6), 0.U(6.W))
  def wordOf(bits: UInt, i: Int): UInt = bits(32 * i + 31, 32 * i)

  // Primitive kind derived from the topology register. Point/line primitive
  // records reuse the triangle ABI: one (point) or two (line) 32-byte screen
  // vertices followed by the same flat/attribute trailer. The rasterizer is
  // told the kind separately, so the record itself needs no kind field.
  val isPoint = topology === 3.U
  val isLine = topology === 4.U || topology === 5.U ||
    topology === 6.U || topology === 7.U
  val isTri = !isPoint && !isLine
  val listTopology = topology === 0.U || topology === 3.U ||
    topology === 4.U || topology === 6.U || topology === 8.U
  val nVerts: UInt = Mux(isPoint, 1.U, Mux(isLine, 2.U, 3.U))
  // Number of raw index/window slots fetched per input primitive. Adjacency
  // lists/strips carry 4 (line) or 6 (triangle) vertices per primitive.
  val nFetch: UInt = Mux(isPoint, 1.U,
    Mux(isLine, Mux(topology === 6.U || topology === 7.U, 4.U, 2.U),
      Mux(topology === 8.U || topology === 9.U, 6.U, 3.U)))
  // Primitive restart is supported for every topology in the 0..9 supported
  // set: strips/fans always, and point/line/triangle list plus adjacency-list
  // topologies when the host enables restart only with the
  // primitiveTopologyListRestart feature. Topology > 9 (patch list) is
  // rejected by badConfig below.
  val restartable = topology <= 9.U

  val badConfig = (io.inStride === 0.U) || (io.inStride(3, 0) =/= 0.U) ||
    // More than one instance needs a non-zero per-instance record stride.
    (io.instanceCount > 1.U && io.instanceStride === 0.U) ||
    (io.topology > 9.U) ||
    // Primitive restart shares the per-pipeline restartEnable input; list
    // reachability is gated by the host on the
    // primitiveTopologyListRestart feature before programming the job.
    // Indexed format 3 is reserved/invalid. UINT16 needs 2-byte alignment,
    // UINT32 needs 4-byte alignment, and UINT8 has no alignment constraint.
    (io.indexed && (io.indexFormat === 3.U ||
      (io.indexFormat === 0.U && io.indexBase(0) =/= 0.U) ||
      (io.indexFormat === 1.U && io.indexBase(1, 0) =/= 0.U))) ||
    (io.guard === 0.U) || (io.guard > 4.U) ||
    // Negative viewport height is a Vulkan 1.1 / VK_KHR_maintenance1 y-flip;
    // zero height is handled by the host as an empty viewport/scissor.
    (io.vpW <= 0.S) || (io.vpH === 0.S) ||
    (io.triBase(5, 0) =/= 0.U) || (io.tvBase(5, 0) =/= 0.U) ||
    (io.payloadOffset =/= 0.U && io.payloadOffset(1, 0) =/= 0.U) ||
    // The attribute block is four words and must sit inside one 64-byte line
    // (the fetch reads one line, like the flat-payload path).
    (io.attrOffset =/= 0.U &&
      ((io.attrOffset(1, 0) =/= 0.U) || (io.attrOffset > (io.inStride - 16.U)) ||
       (io.attrOffset(5, 0) > 48.U))) ||
    (io.attr2Offset =/= 0.U &&
      ((io.attrOffset === 0.U) || (io.attr2Offset(1, 0) =/= 0.U) ||
       (io.attr2Offset > (io.inStride - 16.U)) ||
       (io.attr2Offset(5, 0) > 48.U) ||
       (io.attr2Offset === io.attrOffset))) ||
    (io.attr3Offset =/= 0.U &&
      ((io.attr2Offset === 0.U) || (io.attr3Offset(1, 0) =/= 0.U) ||
       (io.attr3Offset > (io.inStride - 16.U)) ||
       (io.attr3Offset(5, 0) > 48.U) ||
       (io.attr3Offset === io.attrOffset) ||
       (io.attr3Offset === io.attr2Offset))) ||
    (io.attr4Offset =/= 0.U &&
      ((io.attr3Offset === 0.U) || (io.attr4Offset(1, 0) =/= 0.U) ||
       (io.attr4Offset > (io.inStride - 16.U)) ||
       (io.attr4Offset(5, 0) > 48.U) ||
       (io.attr4Offset === io.attrOffset) ||
       (io.attr4Offset === io.attr2Offset) ||
       (io.attr4Offset === io.attr3Offset))) ||
    ((io.attr16(0) && io.attrOffset === 0.U) ||
     (io.attr16(1) && io.attr2Offset === 0.U) ||
     (io.attr16(2) && io.attr3Offset === 0.U) ||
     (io.attr16(3) && io.attr4Offset === 0.U)) ||
    // gl_PointSize is one 4-byte word inside one 64-byte input line.
    (io.pointSizeOffset =/= 0.U &&
      ((io.pointSizeOffset(1, 0) =/= 0.U) ||
       (io.pointSizeOffset > (io.inStride - 4.U)) ||
       (io.pointSizeOffset(5, 0) > 60.U))) ||
    // User ClipDistance/CullDistance: 0..8 planes each, 8 combined, each
    // active block is a 4-byte-aligned 32-byte region inside the record.
    (io.clipCount > 8.U) || (io.cullCount > 8.U) ||
    (io.clipCount +& io.cullCount > 8.U) ||
    (io.clipCount =/= 0.U &&
      ((io.clipOffset(1, 0) =/= 0.U) ||
       (io.clipOffset > (io.inStride - 32.U)))) ||
    (io.cullCount =/= 0.U &&
      ((io.cullOffset(1, 0) =/= 0.U) ||
       (io.cullOffset > (io.inStride - 32.U)))) ||
    (io.clipCount =/= 0.U && io.cullCount =/= 0.U &&
      io.clipOffset === io.cullOffset) ||
    // gl_ViewportIndex is one int32 word inside one 64-byte input line and
    // requires 1..16 viewport slots with a 64-byte-aligned memory table.
    (io.viewportIndexOffset =/= 0.U &&
      ((io.viewportIndexOffset(1, 0) =/= 0.U) ||
       (io.viewportIndexOffset > (io.inStride - 4.U)) ||
       (io.viewportIndexOffset(5, 0) > 60.U) ||
       io.viewportCount === 0.U || io.viewportCount > 16.U ||
       io.viewportTableBase(5, 0) =/= 0.U))

  // ----------------------------------------------------- float -> Q32.32
  /** Convert an IEEE-754 binary32 bit pattern to signed Q32.32. Subnormals
    * flush to zero, infinities/NaNs are reported non-finite, and magnitudes
    * beyond the representable range saturate at +/-2^62.
    */
  def f32ToQ32(f: UInt): (SInt, Bool) = {
    val exp = f(30, 23)
    val sig = Cat(1.U(1.W), f(22, 0)).pad(128)
    val finite = exp =/= 255.U
    val shift = exp.zext.pad(10) - 118.S(10.W)
    val mag = Wire(UInt(128.W))
    mag := 0.U
    when(exp =/= 0.U && finite) {
      when(shift >= 0.S) {
        val sh = shift.asUInt
        mag := Mux(sh > 100.U, 0.U, sig << sh)
      }.otherwise {
        val sh = (0.S(10.W) - shift).asUInt
        mag := Mux(sh > 127.U, 0.U, sig >> sh)
      }
    }
    val overflow = (mag(127, 63) =/= 0.U)
    val clamped = Mux(overflow, "h4000000000000000".U(64.W), mag(63, 0))
    val value = Mux(f(31), (0.S(64.W) - clamped.asSInt), clamped.asSInt)
    (value, finite)
  }

  def clampToS32(v: SInt): SInt =
    Mux(v > 2147483647.S, 2147483647.S(32.W),
      Mux(v < (-2147483648).S, (-2147483648).S(32.W), v(31, 0).asSInt))

  /** Convert one IEEE-754 binary32 varying component to signed Q8.24.
    *
    * Q8.24 represents every binary32 value in [-128, 128) exactly at or below
    * 24 fractional bits, which covers colour/UV/normal attributes and keeps
    * the host reference and RTL bit-identical for per-vertex colours such as
    * 0.9f (a Q16.16 attribute would truncate it below the 8-bit rounding
    * boundary). Values outside the range saturate. Positions/depth still use
    * the wider Q32.32/16.16 path.
    */
  def f32ToQ24(f: UInt): SInt = {
    val q = (f32ToQ32(f)._1 >> 8).asSInt
    clampToS32(q)
  }

  /** Convert one IEEE-754 binary32 clip/cull distance to signed Q16.16. */
  def f32ToQ16(f: UInt): SInt = {
    val (q32, finite) = f32ToQ32(f)
    val q = (q32 >> 16).asSInt
    Mux(!finite, 0.S, clampToS32(q))
  }

  /** Convert one packed IEEE-754 binary16 varying component to signed Q8.24.
    *
    * Every finite binary16 value with magnitude below 128 is exactly
    * representable in Q8.24 (including binary16 subnormals at 2^-24 = 1 LSB).
    * Larger magnitudes saturate like the binary32 helper above; infinities
    * and NaNs saturate to the signed Q8.24 endpoint.
    */
  def f16ToQ24(f: UInt): SInt = {
    val sign = f(15)
    val exp = f(14, 10)
    val frac = f(9, 0)
    val maxQ = "h7fffffff".U(48.W)
    val mag = Wire(UInt(48.W))
    mag := 0.U
    when(exp === 0.U) {
      mag := frac.pad(48)
    }.elsewhen(exp === 31.U) {
      mag := maxQ
    }.otherwise {
      val sig = Cat(1.U(1.W), frac).pad(48)
      val shift = exp - 1.U
      mag := sig << shift
    }
    val sat = mag > maxQ
    val mag32 = Mux(sat, "h7fffffff".U(32.W), mag(31, 0))
    val pos = mag32.asSInt
    val neg = (0.U(32.W) - mag32).asSInt
    Mux(sign, neg, pos)
  }

  def extractHalf(bits: UInt, off: UInt): UInt =
    (bits >> (off << 3))(15, 0)

  /** gl_PointSize float -> clamped, quantised Q16.16 (1.0..64.0 in 1/16-pixel
    * steps); NaN/inf and out-of-range values clamp to the Vulkan range.
    */
  def f32ToPointSize(f: UInt): UInt = {
    val (q32, finite) = f32ToQ32(f)
    val q16 = (q32 >> 16).asSInt
    val lo = 65536.S
    val hi = (64.S << 16)
    val rounded = (((q16 + 2048.S).asUInt) & "hfffff000".U(64.W))(31, 0)
    Mux(!finite || q16 < lo, 65536.U(32.W),
      Mux(q16 > hi, "h00400000".U(32.W), rounded))
  }

  /** One clip-space vertex -> screen-space vertex (perspective divide +
    * viewport transform). Q32.32 in, 16.16 screen/depth out.
    */
  def toScreen(v: ClipVertex): ScreenVertex = {
    // Degenerate w<=0 vertices never reach a surviving clipped triangle;
    // use 1.0 (Q32.32 2^32) so the transform stays bounded if they do.
    val w = Mux(v.w > 0.S, v.w, 4294967296L.S(64.W))
    val wWide = w.pad(128)
    def ndcQ32(vv: SInt): SInt = {
      val num = (vv.pad(128) << 32)
      (num / wWide)(63, 0).asSInt
    }
    val nx = ndcQ32(v.x)
    val ny = ndcQ32(v.y)
    val nz = ndcQ32(v.z)
    def ndc16(n: SInt): SInt = (n >> 16).asSInt

    def mapX(n: SInt, vp: SInt, off: SInt): SInt = {
      val t = (n >> 1) + 32768.S(64.W)
      val prod = (t * vp.pad(64))
      clampToS32(((prod >> 16).asSInt + off.pad(64))(63, 0).asSInt)
    }
    val sx = mapX(ndc16(nx), primVpW, primVpX)
    val sy = mapX(ndc16(ny), primVpH, primVpY)

    val range = (primDepthMax.pad(64) - primDepthMin.pad(64))
    val ndcZRaw = ndc16(nz)
    // negativeOneToOne maps NDC z from [-1,1] to window [0,1] before the
    // viewport minDepth/maxDepth transform: z01 = 0.5*z_ndc + 0.5.
    val ndcZ01 = ((ndcZRaw >> 1) + 32768.S(64.W))(63, 0).asSInt
    val ndcZUsed = Mux(negativeOneToOne, ndcZ01, ndcZRaw)
    val dzRaw = (((range * ndcZUsed)(63, 0).asSInt >> 16) +
      primDepthMin.pad(64))
    // depthClampEnable clamps the viewport depth to [z_min, z_max] where
    // z_min = min(n,f), z_max = max(n,f) (preserving inverted ranges and
    // out-of-[0,1] endpoints enabled by VK_EXT_depth_range_unrestricted).
    val zLo = Mux(primDepthMin < primDepthMax, primDepthMin, primDepthMax)
      .pad(64)
    val zHi = Mux(primDepthMin < primDepthMax, primDepthMax, primDepthMin)
      .pad(64)
    val dz = Mux(depthClamp,
      Mux(dzRaw < zLo, zLo, Mux(dzRaw > zHi, zHi, dzRaw)), dzRaw)
    val depthScaled = ((dz * 16777215.S(64.W))(63, 0).asSInt >> 16)
    val depth = Mux(depthScaled < 0.S, 0.U(24.W),
      Mux(depthScaled > 16777215.S, 16777215.U(24.W),
        depthScaled(23, 0)))

    val invwWide = ("h1000000000000".U(128.W)) / w.pad(128).asUInt
    val invw = Mux(invwWide > "hffffffff".U, "hffffffff".U, invwWide(31, 0))

    val out = Wire(new ScreenVertex)
    out.sx := sx.pad(64)
    out.sy := sy.pad(64)
    out.depth := depth
    out.invw := invw
    out.payload := provPayload
    out.attr0 := v.attr0
    out.attr1 := v.attr1
    out.attr2 := v.attr2
    out.attr3 := v.attr3
    out.attr2_0 := v.attr2_0
    out.attr2_1 := v.attr2_1
    out.attr2_2 := v.attr2_2
    out.attr2_3 := v.attr2_3
    out.attr3_0 := v.attr3_0
    out.attr3_1 := v.attr3_1
    out.attr3_2 := v.attr3_2
    out.attr3_3 := v.attr3_3
    out.attr4_0 := v.attr4_0
    out.attr4_1 := v.attr4_1
    out.attr4_2 := v.attr4_2
    out.attr4_3 := v.attr4_3
    out.ps := v.ps
    out
  }

  // ------------------------------------------------------------- clip planes
  def gm(w: SInt): SInt =
    (w * guard.zext.asSInt.pad(64))(63, 0).asSInt

  // Near depth clip plane value: z >= 0 by default, z + w >= 0 when
  // negativeOneToOne is active.  The 64-bit sum wraps exactly like the other
  // clip-plane arithmetic.
  def nearClipValue(v: ClipVertex): SInt =
    Mux(negativeOneToOne, (v.z + v.w)(63, 0).asSInt, v.z)

  def planeValue(p: UInt, v: ClipVertex): SInt = {
    val gw = gm(v.w)
    val geom = MuxLookup(p, 0.S(64.W))(Seq(
      0.U -> nearClipValue(v),      // near: z >= 0 or z + w >= 0
      1.U -> (v.w - v.z),           // far:  w - z >= 0
      2.U -> (v.x + gw),            // left:  x + G*w >= 0
      3.U -> (gw - v.x),            // right: G*w - x >= 0
      4.U -> (v.y + gw),            // bottom
      5.U -> (gw - v.y)             // top
    ))
    val user = MuxLookup(p(3, 0), 0.S(64.W))(Seq(
      6.U -> v.clipDist(0).pad(64),
      7.U -> v.clipDist(1).pad(64),
      8.U -> v.clipDist(2).pad(64),
      9.U -> v.clipDist(3).pad(64),
      10.U -> v.clipDist(4).pad(64),
      11.U -> v.clipDist(5).pad(64),
      12.U -> v.clipDist(6).pad(64),
      13.U -> v.clipDist(7).pad(64)
    ))
    Mux(p >= 6.U, user, geom)
  }

  def interpCoord(a: SInt, b: SInt, t: SInt): SInt = {
    val diff = (b - a).pad(128)
    val prod = (diff * t.pad(128))
    ((a.pad(128) + (prod >> 32))(63, 0)).asSInt
  }

  /** Affine interpolation of a Q8.24 varying across a clip edge. */
  def interpAttr(a: SInt, b: SInt, t: SInt): SInt = {
    val diff = (b - a).pad(128)
    val prod = (diff * t.pad(128))
    val v = (a.pad(128) + (prod >> 32))(63, 0).asSInt
    clampToS32(v)
  }

  // -------------------------------------------------------- vertex fetching
  def inAddr(idx: UInt): UInt = {
    val instBase = (instIdx.pad(c.addrBits) *
      instStride.pad(c.addrBits))(c.addrBits - 1, 0)
    inBase + instBase +
      (idx * inStride(15, 0).pad(c.addrBits))(c.addrBits - 1, 0)
  }

  // Primitive id stamped into triangle records. It is global across the
  // internal instance loop so the host can map a fragment back to both its
  // instance and its topology position; instance 0 keeps the old value.
  def primId: UInt = ((instIdx * inTris) + tri)(31, 0)

  // Topology position for the vertex currently being fetched. List
  // topologies advance by a fixed primitive width inside a restart segment
  // (slotBase + segPrim*n + vfetch); without restart slotBase=0 and
  // segPrim=tri, so the legacy tri-based arithmetic is unchanged. Triangle
  // strips swap the first two vertices of every odd triangle so the winding
  // matches the first one; fans always start at the segment's first vertex.
  // The segment cursor (slotBase/segPrim) restarts at every primitive-restart
  // index, so list alignment, strip parity and fan origin are segment-local.
  // List pre-scan steps through scanIdx; normal vertex fetch uses vfetch.
  val fetchStep = Wire(UInt(3.W))
  fetchStep := vfetch
  when(state === sScanReq || state === sScanWait) {
    fetchStep := scanIdx
  }
  val primPos = Wire(UInt(32.W))
  primPos := 0.U
  switch(topology) {
    is(0.U) { primPos := slotBase + (segPrim * 3.U) + fetchStep }
    is(1.U) {
      val base = slotBase + segPrim
      primPos := Mux(vfetch === 0.U,
        base + (segPrim & 1.U),
        Mux(vfetch === 1.U, base + ((segPrim(0) ^ 1.U)),
          base + 2.U))
    }
    is(2.U) {
      primPos := Mux(vfetch === 0.U, slotBase, slotBase + segPrim + vfetch)
    }
    // Point list: one vertex per output primitive.
    is(3.U) { primPos := slotBase + segPrim + fetchStep }
    // Line list: two vertices per primitive.
    is(4.U) { primPos := slotBase + (segPrim << 1) + fetchStep }
    // Line strip: the segment starts at the segment cursor and shares its
    // second vertex with the next segment. Restart resets the cursor.
    is(5.U) { primPos := slotBase + segPrim + vfetch }
    // Adjacency line lists: four vertices [adj, v0, v1, adj] per primitive.
    is(6.U) { primPos := slotBase + (segPrim << 2) + fetchStep }
    // Adjacency line strips: window [j, j+1, j+2, j+3] at segment cursor j;
    // only slots 1,2 are rasterized.
    is(7.U) { primPos := slotBase + segPrim + vfetch }
    // Adjacency triangle lists: six vertices [v0, a, v1, a, v2, a]; the main
    // triangle is slots 0,2,4.
    is(8.U) { primPos := slotBase + (segPrim * 6.U) + fetchStep }
    // Adjacency triangle strips: window of six indices starting at 2*segPrim
    // in the current segment; main triangle is (0,2,4) on even primitives and
    // (0,4,2) on odd primitives (Vulkan's winding-preserving p0,p2,p4 order).
    is(9.U) { primPos := slotBase + (segPrim << 1) + vfetch }
  }

  // Map the rasterized main primitive slots 0..2 to fetched window slots.
  // Adjacency edges/vertices outside the main primitive are fetched only for
  // validation (there is no geometry shader stage on this GPU).
  def mainWinIdx(k: Int): UInt = {
    val default = k.U(3.W)
    val lineAdj = if (k == 0) 1.U(3.W) else 2.U(3.W)
    val triAdj = (2 * k).U(3.W)
    val stripEven = Seq(0.U(3.W), 2.U(3.W), 4.U(3.W))(k)
    val stripOdd = Seq(0.U(3.W), 4.U(3.W), 2.U(3.W))(k)
    MuxLookup(topology, default)(Seq(
      6.U -> lineAdj,
      7.U -> lineAdj,
      8.U -> triAdj,
      9.U -> Mux(segPrim(0), stripOdd, stripEven)
    ))
  }
  def pickV(k: Int): ClipVertex = inV(mainWinIdx(k))

  val idxSlot = indexFirst + primPos
  // 0 = UINT16 (shift 1), 1 = UINT32 (shift 2), 2 = UINT8 (shift 0).
  val idxShift = MuxLookup(indexFormat, 1.U(2.W))(Seq(
    0.U(2.W) -> 1.U(2.W),
    1.U(2.W) -> 2.U(2.W),
    2.U(2.W) -> 0.U(2.W)))
  val idxAddr = (indexBase.pad(c.addrBits + 4) +
    (idxSlot.pad(c.addrBits + 4) << idxShift))(c.addrBits - 1, 0)

  val curVertAddr = inAddr(fetchStage)
  val posLineAddr = alignDown64(curVertAddr)
  val posOff = curVertAddr(5, 0)
  val idxLineAddr = alignDown64(idxAddr)
  val idxOff = idxAddr(5, 0)
  val payAddr = curVertAddr + payloadOffset.pad(c.addrBits)
  val payLineAddr = alignDown64(payAddr)
  val payOff = payAddr(5, 0)
  val attrAddr = curVertAddr + attrOffset.pad(c.addrBits)
  val attrLineAddr = alignDown64(attrAddr)
  val attrOff = attrAddr(5, 0)
  val attr2Addr = curVertAddr + attr2Offset.pad(c.addrBits)
  val attr2LineAddr = alignDown64(attr2Addr)
  val attr2Off = attr2Addr(5, 0)
  val attr3Addr = curVertAddr + attr3Offset.pad(c.addrBits)
  val attr3LineAddr = alignDown64(attr3Addr)
  val attr3Off = attr3Addr(5, 0)
  val attr4Addr = curVertAddr + attr4Offset.pad(c.addrBits)
  val attr4LineAddr = alignDown64(attr4Addr)
  val attr4Off = attr4Addr(5, 0)
  val psAddr = curVertAddr + pointSizeOffset.pad(c.addrBits)
  val psLineAddr = alignDown64(psAddr)
  val psOff = psAddr(5, 0)
  val vpAddr = curVertAddr + viewportIndexOffset.pad(c.addrBits)
  val vpLineAddr = alignDown64(vpAddr)
  val vpOff = vpAddr(5, 0)
  val clipAddr = curVertAddr + clipOffset.pad(c.addrBits)
  val clipLineAddr = alignDown64(clipAddr)
  val clipOff = clipAddr(5, 0)
  val cullAddr = curVertAddr + cullOffset.pad(c.addrBits)
  val cullLineAddr = alignDown64(cullAddr)
  val cullOff = cullAddr(5, 0)
  def extractWordWide(lo: UInt, hi: UInt, off: UInt): UInt =
    ((Cat(hi, lo) >> (off << 3))(31, 0))
  val vpTableOffset =
    (provVpIndex.pad(c.addrBits) * 64.U)(c.addrBits - 1, 0)
  val vpTableAddr =
    (viewportTableBase + vpTableOffset)(c.addrBits - 1, 0)

  def extractWord(bits: UInt, off: UInt): UInt =
    (bits >> (off << 3))(31, 0)

  // Triangle-record stride: 128 bytes in the legacy and single-varying
  // layouts, 192 bytes when the second attribute block is present, and 256
  // bytes when the third/fourth block selects the extended layout.
  val baseTriStrideBytes = Mux(interp3, 256.U(16.W),
    Mux(interp2, 192.U(16.W), 128.U(16.W)))
  val triStrideBytes = baseTriStrideBytes +
    Mux(hasPointSizeLine, 64.U(16.W), 0.U(16.W)) +
    Mux(hasVpLine, 64.U(16.W), 0.U(16.W))
  val triPsLineAddr = (triBase + (outTris * triStrideBytes).pad(c.addrBits) +
    baseTriStrideBytes.pad(c.addrBits))(c.addrBits - 1, 0)
  val triVpLineAddr = (triBase + (outTris * triStrideBytes).pad(c.addrBits) +
    baseTriStrideBytes.pad(c.addrBits) +
    Mux(hasPointSizeLine, 64.U(c.addrBits.W), 0.U(c.addrBits.W)))(
      c.addrBits - 1, 0)
  def triRecAddr(byte: Int): UInt =
    (triBase + (outTris * triStrideBytes).pad(c.addrBits) +
      byte.U(c.addrBits.W))(c.addrBits - 1, 0)

  def afterClip(): Unit = {
    when(cullCount =/= 0.U) { state := sCull0Req }
      .otherwise { state := sNextVert }
  }

  def afterVp(): Unit = {
    when(clipCount =/= 0.U) { state := sClip0Req }
      .elsewhen(cullCount =/= 0.U) { state := sCull0Req }
      .otherwise { state := sNextVert }
  }

  /** Advance after the last record line of one generated primitive. Triangles
    * may fan out of a clipped polygon, so they either emit the next fan
    * triangle or move to the next input primitive. Points and lines always
    * produce exactly one record.
    */
  def finishPrimitive(): Unit = {
    outTris := outTris + 1.U
    when(outTris + 1.U > maxOutTris) {
      fault := MaxFaultOverflow.U
      state := sAbort
    }.elsewhen(!isTri) {
      state := sNextTri
    }.elsewhen(fanK + 1.U === nPoly - 1.U) {
      state := sNextTri
    }.otherwise {
      fanK := fanK + 1.U
      state := sTriEmit
    }
  }

  // --------------------------------------------------------------- control
  switch(state) {
    is(sIdle) {
      when(io.start && !busy) {
        inBase := io.inBase
        vertexCount := io.vertexCount
        inputCount := io.inputCount
        val statVerts = Wire(UInt(64.W))
        statVerts := io.inputCount.pad(64) *
          Mux(io.instanceCount === 0.U, 0.U(64.W),
              io.instanceCount.pad(64))
        val statPrims = Wire(UInt(64.W))
        statPrims := io.primCount.pad(64) *
          Mux(io.instanceCount === 0.U, 0.U(64.W),
              io.instanceCount.pad(64))
        statVerticesReg := statVerts
        statPrimitivesReg := statPrims
        statClippingInvocationsReg := statPrims
        primCount := io.primCount
        topology := io.topology
        indexed := io.indexed
        indexBase := io.indexBase
        indexFormat := io.indexFormat
        indexFirst := io.indexFirst
        vertexOffset := io.vertexOffset
        vertexBaseIndex := io.vertexBaseIndex
        restartEnable := io.restartEnable
        instCount := io.instanceCount
        instStride := io.instanceStride
        instIdx := 0.U
        inStride := io.inStride
        triBase := io.triBase
        primCountAddr := io.primCountAddr
        tvBase := io.tvBase
        vpX := io.vpX
        vpY := io.vpY
        vpW := io.vpW
        vpH := io.vpH
        depthMin := io.depthMin
        depthMax := io.depthMax
        depthClamp := io.depthClamp
        negativeOneToOne := io.negativeOneToOne
        cullFront := io.cullFront
        cullBack := io.cullBack
        frontCcw := io.frontCcw
        provokingLast := io.provokingLast
        guard := io.guard
        payloadOffset := io.payloadOffset
        attrOffset := io.attrOffset
        attr2Offset := io.attr2Offset
        attr3Offset := io.attr3Offset
        attr4Offset := io.attr4Offset
        attr16 := io.attr16
        pointSizeOffset := io.pointSizeOffset
        viewportIndexOffset := io.viewportIndexOffset
        viewportCount := io.viewportCount
        viewportTableBase := io.viewportTableBase
        clipOffset := io.clipOffset
        clipCount := io.clipCount
        cullOffset := io.cullOffset
        cullCount := io.cullCount
        primVpX := io.vpX
        primVpY := io.vpY
        primVpW := io.vpW
        primVpH := io.vpH
        primDepthMin := io.depthMin
        primDepthMax := io.depthMax
        primScX := 0.S
        primScY := 0.S
        primScW := 0.U
        primScH := 0.U
        provVpIndex := 0.U
        inTris := io.primCount
        maxOutTris := io.primCount * TrisPerInput.U *
          Mux(io.instanceCount === 0.U, 1.U, io.instanceCount)
        outTris := 0.U
        tri := 0.U
        vfetch := 0.U
        fetchStage := 0.U
        slotBase := 0.U
        segPrim := 0.U
        scanIdx := 0.U
        scanDone := false.B
        tvIdx := 0.U
        fault := 0.U
        done := false.B
        busy := true.B
        when(badConfig) {
          fault := MaxFaultConfig.U
          state := sAbort
        }.elsewhen(io.instanceCount === 0.U) {
          // Zero instances is a no-op draw: emit no triangles, still report
          // the zero count to the host staging word.
          state := sCount
        }.elsewhen(io.primCount === 0.U) {
          state := sTvStart
        }.otherwise {
          state := sVertStart
        }
      }
    }

    is(sVertStart) {
      when(indexed) {
        when(vfetch === 0.U && restartEnable && listTopology &&
          !scanDone) {
          scanIdx := 0.U
          state := sScanReq
        }.otherwise {
          state := sIdxReq
        }
      }.otherwise {
        fetchStage := primPos
        state := sPosReq
      }
    }

    // Read nFetch index values of one list primitive before fetching any
    // vertex record. A reset discards the partial primitive (no vertex fetch)
    // and restarts scanning at the following index; all-clear completes the
    // pre-scan and hands off to the normal vertex fetch loop (which re-reads
    // the same indices, now knowing no reset is present in the window).
    is(sScanReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := idxLineAddr
      when(io.mem.req.ready) { state := sScanWait }
    }

    is(sScanWait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        val idxBitOff = idxOff << 3
        val raw = MuxLookup(indexFormat, 0.U(32.W))(Seq(
          0.U(2.W) -> (line >> idxBitOff)(15, 0).pad(32),
          1.U(2.W) -> extractWord(line, idxOff),
          2.U(2.W) -> (line >> idxBitOff)(7, 0).pad(32)))
        val resetValue = MuxLookup(indexFormat, 0.U(32.W))(Seq(
          0.U(2.W) -> "hffff".U(32.W),
          1.U(2.W) -> "hffffffff".U(32.W),
          2.U(2.W) -> "hff".U(32.W)))
        when(raw === resetValue) {
          slotBase := primPos + 1.U
          segPrim := 0.U
          scanIdx := 0.U
          vfetch := 0.U
          scanDone := false.B
          state := sVertStart
        }.elsewhen(scanIdx + 1.U === nFetch) {
          scanDone := true.B
          vfetch := 0.U
          state := sVertStart
        }.otherwise {
          scanIdx := scanIdx + 1.U
          state := sScanReq
        }
      }
    }

    is(sIdxReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := idxLineAddr
      when(io.mem.req.ready) { state := sIdxWait }
    }

    is(sIdxWait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        val idxBitOff = idxOff << 3
        val raw = MuxLookup(indexFormat, 0.U(32.W))(Seq(
          0.U(2.W) -> (line >> idxBitOff)(15, 0).pad(32),
          1.U(2.W) -> extractWord(line, idxOff),
          2.U(2.W) -> (line >> idxBitOff)(7, 0).pad(32)))
        // Primitive restart is supported for all supported list/strip/fan
        // topologies (host gates list topologies on the
        // primitiveTopologyListRestart feature). The reset value depends on
        // the index type and is never a vertex index: it ends the current
        // segment and the assembler retries the same output primitive from
        // the index after the reset (so adjacency windows and list primitive
        // alignments never cross a reset).
        val resetValue = MuxLookup(indexFormat, 0.U(32.W))(Seq(
          0.U(2.W) -> "hffff".U(32.W),
          1.U(2.W) -> "hffffffff".U(32.W),
          2.U(2.W) -> "hff".U(32.W)))
        val isRestart = restartEnable && restartable && raw === resetValue
        val effective = vertexOffset.pad(64) + raw.zext.asSInt.pad(64)
        val staged = effective - vertexBaseIndex.pad(64).asSInt
        when(isRestart) {
          slotBase := primPos + 1.U
          segPrim := 0.U
          vfetch := 0.U
          scanIdx := 0.U
          scanDone := false.B
          state := sVertStart
        }.elsewhen(staged < 0.S || staged >= vertexCount.pad(64).asSInt) {
          fault := MaxFaultIndex.U
          state := sAbort
        }.otherwise {
          fetchStage := staged(31, 0)
          state := sPosReq
        }
      }
    }

    is(sPosReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := posLineAddr
      when(io.mem.req.ready) { state := sPosWait }
    }

    is(sPosWait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        val (cx, fx) = f32ToQ32(extractWord(line, posOff))
        val (cy, fy) = f32ToQ32(extractWord(line, posOff + 4.U))
        val (cz, fz) = f32ToQ32(extractWord(line, posOff + 8.U))
        val (cw, fw) = f32ToQ32(extractWord(line, posOff + 12.U))
        inV(vfetch).x := cx
        inV(vfetch).y := cy
        inV(vfetch).z := cz
        inV(vfetch).w := cw
        inV(vfetch).finite := fx && fy && fz && fw
        inV(vfetch).payload := 0.U
        inV(vfetch).attr0 := 0.S
        inV(vfetch).attr1 := 0.S
        inV(vfetch).attr2 := 0.S
        inV(vfetch).attr3 := 0.S
        inV(vfetch).attr2_0 := 0.S
        inV(vfetch).attr2_1 := 0.S
        inV(vfetch).attr2_2 := 0.S
        inV(vfetch).attr2_3 := 0.S
        inV(vfetch).attr3_0 := 0.S
        inV(vfetch).attr3_1 := 0.S
        inV(vfetch).attr3_2 := 0.S
        inV(vfetch).attr3_3 := 0.S
        inV(vfetch).attr4_0 := 0.S
        inV(vfetch).attr4_1 := 0.S
        inV(vfetch).attr4_2 := 0.S
        inV(vfetch).attr4_3 := 0.S
        inV(vfetch).ps := 65536.U
        inV(vfetch).vpIndex := 0.U
        for (i <- 0 until 8) {
          inV(vfetch).clipDist(i) := 0.S
          inV(vfetch).cullDist(i) := 0.S
        }
        when(payloadOffset =/= 0.U) { state := sPayReq }
          .elsewhen(attrOffset =/= 0.U) { state := sAttrReq }
          .elsewhen(pointSizeOffset =/= 0.U) { state := sPsReq }
          .elsewhen(viewportIndexOffset =/= 0.U) { state := sVpReq }
          .elsewhen(clipCount =/= 0.U) { state := sClip0Req }
          .elsewhen(cullCount =/= 0.U) { state := sCull0Req }
          .otherwise { state := sNextVert }
      }
    }

    is(sPayReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := payLineAddr
      when(io.mem.req.ready) { state := sPayWait }
    }

    is(sPayWait) {
      when(io.mem.resp.valid) {
        inV(vfetch).payload := extractWord(io.mem.resp.bits.data, payOff)
        when(attrOffset =/= 0.U) { state := sAttrReq }
          .elsewhen(pointSizeOffset =/= 0.U) { state := sPsReq }
          .elsewhen(viewportIndexOffset =/= 0.U) { state := sVpReq }
          .otherwise { afterVp() }
      }
    }

    // ---- per-vertex varying block (G6.2) ---------------------------------
    is(sAttrReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := attrLineAddr
      when(io.mem.req.ready) { state := sAttrWait }
    }

    is(sAttrWait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        when(attr16(0)) {
          inV(vfetch).attr0 := f16ToQ24(extractHalf(line, attrOff))
          inV(vfetch).attr1 := f16ToQ24(extractHalf(line, attrOff + 2.U))
          inV(vfetch).attr2 := f16ToQ24(extractHalf(line, attrOff + 4.U))
          inV(vfetch).attr3 := f16ToQ24(extractHalf(line, attrOff + 6.U))
        }.otherwise {
          inV(vfetch).attr0 := f32ToQ24(extractWord(line, attrOff))
          inV(vfetch).attr1 := f32ToQ24(extractWord(line, attrOff + 4.U))
          inV(vfetch).attr2 := f32ToQ24(extractWord(line, attrOff + 8.U))
          inV(vfetch).attr3 := f32ToQ24(extractWord(line, attrOff + 12.U))
        }
        when(attr2Offset =/= 0.U) { state := sAttr2Req }
          .elsewhen(pointSizeOffset =/= 0.U) { state := sPsReq }
          .elsewhen(viewportIndexOffset =/= 0.U) { state := sVpReq }
          .otherwise { afterVp() }
      }
    }

    is(sAttr2Req) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := attr2LineAddr
      when(io.mem.req.ready) { state := sAttr2Wait }
    }

    is(sAttr2Wait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        when(attr16(1)) {
          inV(vfetch).attr2_0 := f16ToQ24(extractHalf(line, attr2Off))
          inV(vfetch).attr2_1 := f16ToQ24(extractHalf(line, attr2Off + 2.U))
          inV(vfetch).attr2_2 := f16ToQ24(extractHalf(line, attr2Off + 4.U))
          inV(vfetch).attr2_3 := f16ToQ24(extractHalf(line, attr2Off + 6.U))
        }.otherwise {
          inV(vfetch).attr2_0 := f32ToQ24(extractWord(line, attr2Off))
          inV(vfetch).attr2_1 := f32ToQ24(extractWord(line, attr2Off + 4.U))
          inV(vfetch).attr2_2 := f32ToQ24(extractWord(line, attr2Off + 8.U))
          inV(vfetch).attr2_3 := f32ToQ24(extractWord(line, attr2Off + 12.U))
        }
        when(attr3Offset =/= 0.U) { state := sAttr3Req }
          .elsewhen(pointSizeOffset =/= 0.U) { state := sPsReq }
          .elsewhen(viewportIndexOffset =/= 0.U) { state := sVpReq }
          .otherwise { afterVp() }
      }
    }

    is(sAttr3Req) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := attr3LineAddr
      when(io.mem.req.ready) { state := sAttr3Wait }
    }

    is(sAttr3Wait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        when(attr16(2)) {
          inV(vfetch).attr3_0 := f16ToQ24(extractHalf(line, attr3Off))
          inV(vfetch).attr3_1 := f16ToQ24(extractHalf(line, attr3Off + 2.U))
          inV(vfetch).attr3_2 := f16ToQ24(extractHalf(line, attr3Off + 4.U))
          inV(vfetch).attr3_3 := f16ToQ24(extractHalf(line, attr3Off + 6.U))
        }.otherwise {
          inV(vfetch).attr3_0 := f32ToQ24(extractWord(line, attr3Off))
          inV(vfetch).attr3_1 := f32ToQ24(extractWord(line, attr3Off + 4.U))
          inV(vfetch).attr3_2 := f32ToQ24(extractWord(line, attr3Off + 8.U))
          inV(vfetch).attr3_3 := f32ToQ24(extractWord(line, attr3Off + 12.U))
        }
        when(attr4Offset =/= 0.U) { state := sAttr4Req }
          .elsewhen(pointSizeOffset =/= 0.U) { state := sPsReq }
          .elsewhen(viewportIndexOffset =/= 0.U) { state := sVpReq }
          .otherwise { afterVp() }
      }
    }

    is(sAttr4Req) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := attr4LineAddr
      when(io.mem.req.ready) { state := sAttr4Wait }
    }

    is(sAttr4Wait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        when(attr16(3)) {
          inV(vfetch).attr4_0 := f16ToQ24(extractHalf(line, attr4Off))
          inV(vfetch).attr4_1 := f16ToQ24(extractHalf(line, attr4Off + 2.U))
          inV(vfetch).attr4_2 := f16ToQ24(extractHalf(line, attr4Off + 4.U))
          inV(vfetch).attr4_3 := f16ToQ24(extractHalf(line, attr4Off + 6.U))
        }.otherwise {
          inV(vfetch).attr4_0 := f32ToQ24(extractWord(line, attr4Off))
          inV(vfetch).attr4_1 := f32ToQ24(extractWord(line, attr4Off + 4.U))
          inV(vfetch).attr4_2 := f32ToQ24(extractWord(line, attr4Off + 8.U))
          inV(vfetch).attr4_3 := f32ToQ24(extractWord(line, attr4Off + 12.U))
        }
        when(pointSizeOffset =/= 0.U) { state := sPsReq }
          .elsewhen(viewportIndexOffset =/= 0.U) { state := sVpReq }
          .otherwise { afterVp() }
      }
    }

    is(sPsReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := psLineAddr
      when(io.mem.req.ready) { state := sPsWait }
    }

    is(sPsWait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        inV(vfetch).ps := f32ToPointSize(extractWord(line, psOff))
        when(viewportIndexOffset =/= 0.U) { state := sVpReq }
          .otherwise { afterVp() }
      }
    }

    is(sVpReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := vpLineAddr
      when(io.mem.req.ready) { state := sVpWait }
    }

    is(sVpWait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        inV(vfetch).vpIndex := extractWord(line, vpOff)
        afterVp()
      }
    }

    // ---- user ClipDistance/CullDistance blocks ----------------------------
    is(sClip0Req) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := clipLineAddr
      when(io.mem.req.ready) { state := sClip0Wait }
    }

    is(sClip0Wait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        when(clipOff <= 32.U) {
          for (i <- 0 until 8) {
            val o = clipOff.pad(8) + (4 * i).U
            inV(vfetch).clipDist(i) :=
              f32ToQ16(extractWordWide(line, 0.U(c.dataBits.W), o))
          }
          afterClip()
        }.otherwise {
          clipLineLo := line
          state := sClip1Req
        }
      }
    }

    is(sClip1Req) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := clipLineAddr + 64.U
      when(io.mem.req.ready) { state := sClip1Wait }
    }

    is(sClip1Wait) {
      when(io.mem.resp.valid) {
        val hi = io.mem.resp.bits.data
        for (i <- 0 until 8) {
          val o = clipOff.pad(8) + (4 * i).U
          inV(vfetch).clipDist(i) :=
            f32ToQ16(extractWordWide(clipLineLo, hi, o))
        }
        afterClip()
      }
    }

    is(sCull0Req) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := cullLineAddr
      when(io.mem.req.ready) { state := sCull0Wait }
    }

    is(sCull0Wait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        when(cullOff <= 32.U) {
          for (i <- 0 until 8) {
            val o = cullOff.pad(8) + (4 * i).U
            inV(vfetch).cullDist(i) :=
              f32ToQ16(extractWordWide(line, 0.U(c.dataBits.W), o))
          }
          state := sNextVert
        }.otherwise {
          cullLineLo := line
          state := sCull1Req
        }
      }
    }

    is(sCull1Req) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := cullLineAddr + 64.U
      when(io.mem.req.ready) { state := sCull1Wait }
    }

    is(sCull1Wait) {
      when(io.mem.resp.valid) {
        val hi = io.mem.resp.bits.data
        for (i <- 0 until 8) {
          val o = cullOff.pad(8) + (4 * i).U
          inV(vfetch).cullDist(i) :=
            f32ToQ16(extractWordWide(cullLineLo, hi, o))
        }
        state := sNextVert
      }
    }

    is(sNextVert) {
      when(vfetch + 1.U === nFetch) {
        state := sClipStart
      }.otherwise {
        vfetch := vfetch + 1.U
        state := sVertStart
      }
    }

    // ---- Sutherland-Hodgman: one edge per cycle, 6 + clipCount planes ----
    is(sClipStart) {
      for (k <- 0 until 3) {
        when(k.U < nVerts) { poly(0)(k) := pickV(k) }
      }
      // Vulkan provoking vertex selection among the three rasterized slots:
      //   list/adjacency-list triangle: first slot 0, last slot 2
      //   triangle strip: first is the unwound window start (slot 0 even,
      //     slot 1 on odd winding-swapped triangles), last slot 2
      //   triangle fan: first is the first rim vertex (slot 1), last slot 2
      //   adjacency triangle strip: last is slot 2 even, slot 1 odd
      //   lines (including adjacency): first slot 0, last slot 1; points 0.
      val provFirst = MuxLookup(topology, 0.U(2.W))(Seq(
        0.U -> 0.U(2.W),
        1.U -> Mux(segPrim(0), 1.U(2.W), 0.U(2.W)),
        2.U -> 1.U(2.W),
        3.U -> 0.U(2.W),
        4.U -> 0.U(2.W),
        5.U -> 0.U(2.W),
        6.U -> 0.U(2.W),
        7.U -> 0.U(2.W),
        8.U -> 0.U(2.W),
        9.U -> 0.U(2.W)
      ))
      val provLast = MuxLookup(topology, 2.U(2.W))(Seq(
        0.U -> 2.U(2.W),
        1.U -> 2.U(2.W),
        2.U -> 2.U(2.W),
        3.U -> 0.U(2.W),
        4.U -> 1.U(2.W),
        5.U -> 1.U(2.W),
        6.U -> 1.U(2.W),
        7.U -> 1.U(2.W),
        8.U -> 2.U(2.W),
        9.U -> Mux(segPrim(0), 1.U(2.W), 2.U(2.W))
      ))
      val provSlot = Mux(provokingLast, provLast, provFirst)
      provPayload := MuxLookup(provSlot, 0.U(32.W))(Seq(
        0.U -> pickV(0).payload,
        1.U -> pickV(1).payload,
        2.U -> pickV(2).payload
      ))
      val pickVpIndex = MuxLookup(provSlot, 0.U(32.W))(Seq(
        0.U -> pickV(0).vpIndex,
        1.U -> pickV(1).vpIndex,
        2.U -> pickV(2).vpIndex
      ))
      provVpIndex := pickVpIndex
      srcSel := 0.U
      nPoly := nVerts
      iEdge := 0.U
      // With depth clamp the two depth planes (near z>=0, far w-z>=0) are
      // replaced by clamping the transformed depth; x/y guard-band clipping
      // is unaffected.
      plane := Mux(depthClamp, 2.U, 0.U)
      outPoly := 0.U
      val vfin = pickV(0).finite &&
        Mux(isPoint, true.B, pickV(1).finite) &&
        Mux(isTri, pickV(2).finite, true.B)
      // Core 1.1 maintenance2 pointClippingBehavior = ALL_CLIP_PLANES: a
      // point is discarded unless its centre lies inside the clip volume
      // (-w <= x,y <= w and 0 <= z <= w; depthClamp clamps z instead). A
      // point exactly on a clip plane is kept. w must be positive.
      // A cull plane discards the primitive only when its cull distance is
      // negative for every vertex of that primitive (including points).
      def cullPlaneBad(i: Int): Bool =
        (cullCount > i.U(4.W)) && (pickV(0).cullDist(i) < 0.S) &&
          Mux(isPoint, true.B,
            Mux(isLine, pickV(1).cullDist(i) < 0.S,
              pickV(2).cullDist(i) < 0.S))
      val cullBad = (0 until 8).foldLeft(false.B)((acc, i) =>
        acc || cullPlaneBad(i))
      def clipBadV(v: ClipVertex): Bool =
        (0 until 8).foldLeft(false.B)((acc, i) =>
          acc || ((clipCount > i.U(4.W)) && (v.clipDist(i) < 0.S)))
      val pointClipOk = !clipBadV(pickV(0))
      val pointOk = pointClipOk && (pickV(0).w > 0.S) &&
        (pickV(0).x >= -pickV(0).w) && (pickV(0).x <= pickV(0).w) &&
        (pickV(0).y >= -pickV(0).w) && (pickV(0).y <= pickV(0).w) &&
        Mux(depthClamp, true.B,
          (nearClipValue(pickV(0)) >= 0.S) &&
            ((pickV(0).w - pickV(0).z) >= 0.S))
      val vpRangeBad = hasVpLine &&
        (pickVpIndex >= viewportCount.pad(32))
      when(cullBad) {
        state := sNextTri
      }.elsewhen(vpRangeBad) {
        // Out-of-range ViewportIndex primitives are discarded (Vulkan leaves
        // their viewport-transform result undefined).
        state := sNextTri
      }.elsewhen(!vfin) {
        state := sNextTri
      }.elsewhen(isPoint) {
        when(pointOk) {
          state := Mux(hasVpLine, sVpTableReq, sXform)
          xfIdx := 0.U
        }.otherwise {
          state := sNextTri
        }
      }.elsewhen(isLine) {
        state := sClipLine
      }.otherwise {
        state := sClipEdge
      }
    }

    is(sClipEdge) {
      val src = Mux(srcSel === 0.U, poly(0), poly(1))
      val a = src(iEdge(4, 0))
      val b = src(Mux(iEdge + 1.U === nPoly, 0.U, iEdge + 1.U)(4, 0))
      val dA = planeValue(plane, a)
      val dB = planeValue(plane, b)
      val inA = dA >= 0.S
      val inB = dB >= 0.S
      val crossing = inA =/= inB
      val den = (dA - dB).pad(128)
      val t = (((dA.pad(128) << 32) / den)(63, 0)).asSInt
      val emits = inA.asUInt +& crossing.asUInt
      val nextOut = outPoly + emits

      val isect = Wire(new ClipVertex)
      isect.x := interpCoord(a.x, b.x, t)
      isect.y := interpCoord(a.y, b.y, t)
      isect.z := interpCoord(a.z, b.z, t)
      isect.w := interpCoord(a.w, b.w, t)
      isect.payload := 0.U
      isect.attr0 := interpAttr(a.attr0, b.attr0, t)
      isect.attr1 := interpAttr(a.attr1, b.attr1, t)
      isect.attr2 := interpAttr(a.attr2, b.attr2, t)
      isect.attr3 := interpAttr(a.attr3, b.attr3, t)
      isect.attr2_0 := interpAttr(a.attr2_0, b.attr2_0, t)
      isect.attr2_1 := interpAttr(a.attr2_1, b.attr2_1, t)
      isect.attr2_2 := interpAttr(a.attr2_2, b.attr2_2, t)
      isect.attr2_3 := interpAttr(a.attr2_3, b.attr2_3, t)
      isect.attr3_0 := interpAttr(a.attr3_0, b.attr3_0, t)
      isect.attr3_1 := interpAttr(a.attr3_1, b.attr3_1, t)
      isect.attr3_2 := interpAttr(a.attr3_2, b.attr3_2, t)
      isect.attr3_3 := interpAttr(a.attr3_3, b.attr3_3, t)
      isect.attr4_0 := interpAttr(a.attr4_0, b.attr4_0, t)
      isect.attr4_1 := interpAttr(a.attr4_1, b.attr4_1, t)
      isect.attr4_2 := interpAttr(a.attr4_2, b.attr4_2, t)
      isect.attr4_3 := interpAttr(a.attr4_3, b.attr4_3, t)
      isect.ps := Mux(a.ps === b.ps, a.ps,
        interpAttr(a.ps.asSInt, b.ps.asSInt, t).asUInt)
      isect.vpIndex := 0.U
      for (i <- 0 until 8) {
        isect.clipDist(i) := interpAttr(a.clipDist(i), b.clipDist(i), t)
        isect.cullDist(i) := interpAttr(a.cullDist(i), b.cullDist(i), t)
      }
      isect.finite := true.B

      def writeDst(idx: UInt, v: ClipVertex): Unit = {
        when(srcSel === 0.U) { poly(1)(idx(4, 0)) := v }
          .otherwise { poly(0)(idx(4, 0)) := v }
      }

      when(inA) { writeDst(outPoly, a) }
      when(crossing && inA) { writeDst(outPoly + 1.U, isect) }
      when(!inA && crossing) { writeDst(outPoly, isect) }

      when(nextOut >= MaxPoly.U) {
        fault := MaxFaultOverflow.U
        state := sAbort
      }.elsewhen(iEdge + 1.U === nPoly) {
        // plane complete
        srcSel := ~srcSel
        nPoly := nextOut
        iEdge := 0.U
        outPoly := 0.U
        when(nextOut === 0.U) {
          state := sNextTri
        }.elsewhen(plane === lastPlane) {
          state := Mux(hasVpLine, sVpTableReq, sXform)
          xfIdx := 0.U
        }.otherwise {
          plane := plane + 1.U
        }
      }.otherwise {
        iEdge := iEdge + 1.U
        outPoly := nextOut
      }
    }

    // ---- line clipping: one plane per cycle -------------------------------
    // A line is a 2-vertex segment, so Sutherland-Hodgman on a closed polygon
    // would duplicate vertices at the wrap edge. Instead each plane clips the
    // single segment [a,b] into 0 or 2 points:
    //   both inside       -> [a, b]
    //   a inside, b out   -> [a, isect]
    //   a out, b inside   -> [isect, b]
    //   both outside      -> empty (the segment is dropped)
    // A segment that collapses to a single point produces no fragments.
    is(sClipLine) {
      val src = Mux(srcSel === 0.U, poly(0), poly(1))
      val a = src(0)
      val b = src(1)
      val dA = planeValue(plane, a)
      val dB = planeValue(plane, b)
      val inA = dA >= 0.S
      val inB = dB >= 0.S
      val crossing = inA =/= inB
      val den = (dA - dB).pad(128)
      val t = (((dA.pad(128) << 32) / den)(63, 0)).asSInt

      val isect = Wire(new ClipVertex)
      isect.x := interpCoord(a.x, b.x, t)
      isect.y := interpCoord(a.y, b.y, t)
      isect.z := interpCoord(a.z, b.z, t)
      isect.w := interpCoord(a.w, b.w, t)
      isect.payload := 0.U
      isect.attr0 := interpAttr(a.attr0, b.attr0, t)
      isect.attr1 := interpAttr(a.attr1, b.attr1, t)
      isect.attr2 := interpAttr(a.attr2, b.attr2, t)
      isect.attr3 := interpAttr(a.attr3, b.attr3, t)
      isect.attr2_0 := interpAttr(a.attr2_0, b.attr2_0, t)
      isect.attr2_1 := interpAttr(a.attr2_1, b.attr2_1, t)
      isect.attr2_2 := interpAttr(a.attr2_2, b.attr2_2, t)
      isect.attr2_3 := interpAttr(a.attr2_3, b.attr2_3, t)
      isect.attr3_0 := interpAttr(a.attr3_0, b.attr3_0, t)
      isect.attr3_1 := interpAttr(a.attr3_1, b.attr3_1, t)
      isect.attr3_2 := interpAttr(a.attr3_2, b.attr3_2, t)
      isect.attr3_3 := interpAttr(a.attr3_3, b.attr3_3, t)
      isect.attr4_0 := interpAttr(a.attr4_0, b.attr4_0, t)
      isect.attr4_1 := interpAttr(a.attr4_1, b.attr4_1, t)
      isect.attr4_2 := interpAttr(a.attr4_2, b.attr4_2, t)
      isect.attr4_3 := interpAttr(a.attr4_3, b.attr4_3, t)
      isect.ps := Mux(a.ps === b.ps, a.ps,
        interpAttr(a.ps.asSInt, b.ps.asSInt, t).asUInt)
      isect.vpIndex := 0.U
      for (i <- 0 until 8) {
        isect.clipDist(i) := interpAttr(a.clipDist(i), b.clipDist(i), t)
        isect.cullDist(i) := interpAttr(a.cullDist(i), b.cullDist(i), t)
      }
      isect.finite := true.B

      def writeDst(idx: UInt, v: ClipVertex): Unit = {
        when(srcSel === 0.U) { poly(1)(idx) := v }
          .otherwise { poly(0)(idx) := v }
      }

      when(inA && inB) {
        writeDst(0.U, a)
        writeDst(1.U, b)
      }.elsewhen(inA && crossing) {
        writeDst(0.U, a)
        writeDst(1.U, isect)
      }.elsewhen(inB && crossing) {
        writeDst(0.U, isect)
        writeDst(1.U, b)
      }

      when(!inA && !inB) {
        state := sNextTri
      }.elsewhen(plane === lastPlane) {
        srcSel := ~srcSel
        nPoly := 2.U
        xfIdx := 0.U
        state := Mux(hasVpLine, sVpTableReq, sXform)
      }.otherwise {
        srcSel := ~srcSel
        plane := plane + 1.U
      }
    }

    // ---- per-primitive viewport/scissor slot fetch ------------------------
    is(sVpTableReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := alignDown64(vpTableAddr)
      when(io.mem.req.ready) { state := sVpTableWait }
    }

    is(sVpTableWait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        primVpX := wordOf(line, 0).asSInt
        primVpY := wordOf(line, 1).asSInt
        primVpW := wordOf(line, 2).asSInt
        primVpH := wordOf(line, 3).asSInt
        primDepthMin := wordOf(line, 4).asSInt
        primDepthMax := wordOf(line, 5).asSInt
        primScX := wordOf(line, 6).asSInt
        primScY := wordOf(line, 7).asSInt
        primScW := wordOf(line, 8)
        primScH := wordOf(line, 9)
        state := sXform
      }
    }

    // ---- perspective divide + viewport transform for the clipped polygon --
    is(sXform) {
      val src = Mux(srcSel === 0.U, poly(0), poly(1))
      sVerts(xfIdx(4, 0)) := toScreen(src(xfIdx(4, 0)))
      when(xfIdx + 1.U === nPoly) {
        state := sTriStart
        fanK := 1.U
        wTri := 0.U
      }.otherwise {
        xfIdx := xfIdx + 1.U
      }
    }

    is(sTriStart) {
      when(nPoly < nVerts) {
        state := sNextTri
      }.otherwise {
        state := sTriEmit
        fanK := 1.U
        wTri := 0.U
      }
    }

    is(sTriEmit) {
      when(isPoint) {
        // A point record carries one screen vertex; the unused slots duplicate
        // it so the rasterizer's legacy addressing cannot read stale data.
        recVerts(0) := sVerts(0)
        recVerts(1) := sVerts(0)
        recVerts(2) := sVerts(0)
        state := sWr0
      }.elsewhen(isLine) {
        recVerts(0) := sVerts(0)
        recVerts(1) := sVerts(1)
        recVerts(2) := sVerts(1)
        state := sWr0
      }.otherwise {
        val v0 = sVerts(0)
        val v1 = sVerts(fanK(4, 0))
        val v2 = sVerts((fanK + 1.U)(4, 0))
        val area2 = ((v1.sx - v0.sx).pad(128) * (v2.sy - v0.sy).pad(128)) -
          ((v1.sy - v0.sy).pad(128) * (v2.sx - v0.sx).pad(128))
        val front = Mux(frontCcw, area2 < 0.S, area2 > 0.S)
        val cull = (!front && cullBack) || (front && cullFront)
        when(area2 === 0.S || cull) {
          when(fanK + 1.U === nPoly - 1.U) {
            state := sNextTri
          }.otherwise {
            fanK := fanK + 1.U
          }
        }.elsewhen(outTris >= maxOutTris) {
          fault := MaxFaultOverflow.U
          state := sAbort
        }.otherwise {
          recVerts(0) := v0
          recVerts(1) := v1
          recVerts(2) := v2
          state := sWr0
        }
      }
    }

    is(sWr0) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := triRecAddr(0)
      io.mem.req.bits.data := Cat(
        vertRecord(recVerts(1), primId),
        vertRecord(recVerts(0), primId)
      )
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sWr0Wait }
    }

    is(sWr0Wait) {
      when(io.mem.resp.valid) { state := sWr1 }
    }

    is(sWr1) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := triRecAddr(64)
      io.mem.req.bits.data := Mux(interp2,
        Cat(attrRecord(recVerts(1)),
            attrRecord(recVerts(0)),
            vertRecord(recVerts(2), primId)),
        Cat(Mux(interp, triTrailer(provPayload, primId), 0.U(256.W)),
            vertRecord(recVerts(2), primId)))
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sWr1Wait }
    }

    is(sWr1Wait) {
      when(io.mem.resp.valid) {
        when(interp2) { state := sWr2 }
          .elsewhen(hasPointSizeLine) { state := sWrPS }
          .elsewhen(hasVpLine) { state := sWrVP }
          .otherwise { finishPrimitive() }
      }
    }

    is(sWr2) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := triRecAddr(128)
      // 192-byte layout: block1 v2 + 32-byte flat/primitive trailer + zero
      // padding. 256-byte layout: block1 v2 + blocks 2 for v0/v1/v2.
      io.mem.req.bits.data := Mux(interp3,
        Cat(attr3Record(recVerts(2)), attr3Record(recVerts(1)),
            attr3Record(recVerts(0)), attrRecord(recVerts(2))),
        Cat(0.U(128.W),
            triTrailer(provPayload, primId),
            attrRecord(recVerts(2))))
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sWr2Wait }
    }

    is(sWr2Wait) {
      when(io.mem.resp.valid) {
        when(interp3) { state := sWr3 }
          .elsewhen(hasPointSizeLine) { state := sWrPS }
          .elsewhen(hasVpLine) { state := sWrVP }
          .otherwise { finishPrimitive() }
      }
    }

    is(sWr3) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := triRecAddr(192)
      io.mem.req.bits.data := Cat(
        triTrailer16(provPayload, primId),
        attr4Record(recVerts(2)),
        attr4Record(recVerts(1)),
        attr4Record(recVerts(0))
      )
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sWr3Wait }
    }

    is(sWr3Wait) {
      when(io.mem.resp.valid) {
        when(hasPointSizeLine) { state := sWrPS }
          .elsewhen(hasVpLine) { state := sWrVP }
          .otherwise { finishPrimitive() }
      }
    }

    is(sWrPS) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := triPsLineAddr
      io.mem.req.bits.data := VecInit(Seq(
        recVerts(0).ps, recVerts(1).ps, recVerts(2).ps
      ) ++ Seq.fill(13)(0.U(32.W))).asUInt
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sWrPSWait }
    }

    is(sWrPSWait) {
      when(io.mem.resp.valid) {
        when(hasVpLine) { state := sWrVP }
          .otherwise { finishPrimitive() }
      }
    }

    is(sWrVP) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := triVpLineAddr
      io.mem.req.bits.data := VecInit(Seq(
        primScX.asUInt, primScY.asUInt, primScW, primScH,
        provVpIndex
      ) ++ Seq.fill(11)(0.U(32.W))).asUInt
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sWrVPWait }
    }

    is(sWrVPWait) {
      when(io.mem.resp.valid) { finishPrimitive() }
    }

    is(sNextTri) {
      when(tri + 1.U === inTris) {
        // End of one instance's primitive stream. Start the next instance
        // from fresh topology/restart state; the vertex records it consumes
        // live at inBase + instIdx * instStride. The transformed-original
        // pass below covers instance 0 only (the legacy single-instance
        // behaviour) by rewinding instIdx first.
        when(instIdx + 1.U < instCount) {
          instIdx := instIdx + 1.U
          tri := 0.U
          vfetch := 0.U
          slotBase := 0.U
          segPrim := 0.U
          scanIdx := 0.U
          scanDone := false.B
          state := sVertStart
        }.otherwise {
          instIdx := 0.U
          state := sTvStart
          tvIdx := 0.U
        }
      }.otherwise {
        tri := tri + 1.U
        segPrim := segPrim + 1.U
        vfetch := 0.U
        scanIdx := 0.U
        scanDone := false.B
        state := sVertStart
      }
    }

    // ---- transformed original vertices (host interpolation input) ---------
    is(sTvStart) {
      primVpX := vpX
      primVpY := vpY
      primVpW := vpW
      primVpH := vpH
      primDepthMin := depthMin
      primDepthMax := depthMax
      when(tvIdx >= vertexCount || vertexCount === 0.U) {
        state := sCount
      }.otherwise {
        state := sTvReq
      }
    }

    is(sTvReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := alignDown64(inAddr(tvIdx))
      when(io.mem.req.ready) { state := sTvWait }
    }

    is(sTvWait) {
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        val off = inAddr(tvIdx)(5, 0)
        val (cx, fx) = f32ToQ32(extractWord(line, off))
        val (cy, fy) = f32ToQ32(extractWord(line, off + 4.U))
        val (cz, fz) = f32ToQ32(extractWord(line, off + 8.U))
        val (cw, fw) = f32ToQ32(extractWord(line, off + 12.U))
        val v = Wire(new ClipVertex)
        v.x := cx; v.y := cy; v.z := cz; v.w := cw
        v.payload := 0.U
        v.attr0 := 0.S; v.attr1 := 0.S; v.attr2 := 0.S; v.attr3 := 0.S
        v.attr2_0 := 0.S; v.attr2_1 := 0.S; v.attr2_2 := 0.S; v.attr2_3 := 0.S
        v.attr3_0 := 0.S; v.attr3_1 := 0.S; v.attr3_2 := 0.S; v.attr3_3 := 0.S
        v.attr4_0 := 0.S; v.attr4_1 := 0.S; v.attr4_2 := 0.S; v.attr4_3 := 0.S
        v.ps := 65536.U
        v.vpIndex := 0.U
        for (i <- 0 until 8) {
          v.clipDist(i) := 0.S
          v.cullDist(i) := 0.S
        }
        v.finite := fx && fy && fz && fw
        val s = Wire(new ScreenVertex)
        s := toScreen(v)
        tvWord := Mux(v.finite, tvRecord(s), 0.U(256.W))
        state := sTvWr
      }
    }

    is(sTvWr) {
      val addr = tvBase + (tvIdx << 5)
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := alignDown64(addr)
      io.mem.req.bits.data := Mux(addr(5),
        Cat(tvWord, 0.U(256.W)), Cat(0.U(256.W), tvWord))
      io.mem.req.bits.strb := Mux(addr(5),
        "hffffffff00000000".U(64.W), "h00000000ffffffff".U(64.W))
      when(io.mem.req.ready) { state := sTvWrWait }
    }

    is(sTvWrWait) {
      when(io.mem.resp.valid) {
        tvIdx := tvIdx + 1.U
        state := sTvStart
      }
    }

    is(sCount) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := primCountAddr
      io.mem.req.bits.data := outTris.pad(c.dataBits)
      io.mem.req.bits.strb := 0xF.U
      when(io.mem.req.ready) { state := sCountWait }
    }

    is(sCountWait) {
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

  // ------------------------------------------------------- record assembly
  // Legacy layout (attrOffset == 0): word 4/5 carry the flat payload and
  // primitive id, matching the G6.1 ABI.
  // Interpolation layout (attrOffset != 0): words 4..7 carry the four Q8.24
  // varying components. The flat payload and primitive id move to the unused
  // 32 bytes at the end of the 128-byte triangle record.
  def vertRecord(v: ScreenVertex, prim: UInt): UInt = {
    VecInit(Seq(
      v.sx(31, 0), v.sy(31, 0), v.depth, v.invw,
      Mux(interp, v.attr0(31, 0), v.payload),
      Mux(interp, v.attr1(31, 0), prim),
      Mux(interp, v.attr2(31, 0), 0.U(32.W)),
      Mux(interp, v.attr3(31, 0), 0.U(32.W))
    )).asUInt
  }

  def triTrailer(flat: UInt, prim: UInt): UInt = {
    VecInit(Seq(
      flat, prim, 0.U(32.W), 0.U(32.W),
      0.U(32.W), 0.U(32.W), 0.U(32.W), 0.U(32.W)
    )).asUInt
  }

  /** The second per-vertex Q8.24 block carried by the 192-byte layout. */
  def attrRecord(v: ScreenVertex): UInt = {
    VecInit(Seq(
      v.attr2_0(31, 0), v.attr2_1(31, 0),
      v.attr2_2(31, 0), v.attr2_3(31, 0)
    )).asUInt
  }

  /** Third/fourth Q8.24 blocks carried by the 256-byte extended layout. */
  def attr3Record(v: ScreenVertex): UInt = {
    VecInit(Seq(
      v.attr3_0(31, 0), v.attr3_1(31, 0),
      v.attr3_2(31, 0), v.attr3_3(31, 0)
    )).asUInt
  }

  def attr4Record(v: ScreenVertex): UInt = {
    VecInit(Seq(
      v.attr4_0(31, 0), v.attr4_1(31, 0),
      v.attr4_2(31, 0), v.attr4_3(31, 0)
    )).asUInt
  }

  def triTrailer16(flat: UInt, prim: UInt): UInt = {
    VecInit(Seq(flat, prim, 0.U(32.W), 0.U(32.W))).asUInt
  }

  def tvRecord(v: ScreenVertex): UInt = {
    VecInit(Seq(
      v.sx(31, 0), v.sy(31, 0), v.depth, v.invw,
      0.U(32.W), 0.U(32.W), 0.U(32.W), 0.U(32.W)
    )).asUInt
  }

}
