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
  val cullFront = Input(Bool())
  val cullBack = Input(Bool())
  val frontCcw = Input(Bool())
  val provokingLast = Input(Bool())
  val guard = Input(UInt(4.W))
  val payloadOffset = Input(UInt(16.W))
  val busy = Output(Bool())
  val done = Output(Bool())
  val triCount = Output(UInt(32.W))
  val fault = Output(UInt(8.W))
  val dbgState = Output(UInt(5.W))
  val mem = new AuroraMemPort(c)
}

/** Fixed-function primitive assembly for the supported RTL graphics subset.
  *
  * For each input triangle (a triangle list: three consecutive vertex-shader
  * records) the block
  *
  *  - converts the IEEE-754 clip-space `x,y,z,w` to signed Q32.32,
  *  - clips the triangle against the Vulkan depth range (`0 <= z <= w`) and
  *    an axis-aligned guard band (`|x|,|y| <= guard*w`), interpolating new
  *    vertices in Q32.32,
  *  - performs the perspective divide and the Vulkan viewport transform in
  *    fixed point, producing 16.16 screen positions, 24-bit depth and a
  *    16.16 `1/w`,
  *  - applies Vulkan front-face/winding culling, and
  *  - writes packed 128-byte triangle records (the [[Rasterizer]] ABI) plus a
  *    per-input-vertex transformed record used by the host's interpolation
  *    stage until the G6.2 rasterizer interpolates varyings itself.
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
  * guard, viewport, alignment, payload offset).
  */
class PrimitiveAssembler(c: AuroraConfig) extends Module {
  require(c.dataBits == 512, "PrimitiveAssembler expects a 512-bit memory port")
  require(c.addrBits >= 32, "PrimitiveAssembler needs a >= 32-bit address")

  val io = IO(new PrimitiveAssemblerIO(c))

  val MaxPoly = 16
  val TrisPerInput = 8
  val MaxFaultOverflow = 1
  val MaxFaultConfig = 2

  class ClipVertex extends Bundle {
    val x = SInt(64.W)
    val y = SInt(64.W)
    val z = SInt(64.W)
    val w = SInt(64.W)
    val payload = UInt(32.W)
    val finite = Bool()
  }

  class ScreenVertex extends Bundle {
    val sx = SInt(64.W)
    val sy = SInt(64.W)
    val depth = UInt(24.W)
    val invw = UInt(32.W)
    val payload = UInt(32.W)
  }

  private val stEnc = Enum(24)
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
  val sAbort = stEnc(23)

  val state = RegInit(sIdle)
  val busy = RegInit(false.B)
  val done = RegInit(false.B)
  val fault = RegInit(0.U(8.W))
  val outTris = RegInit(0.U(32.W))

  val inBase = RegInit(0.U(c.addrBits.W))
  val vertexCount = RegInit(0.U(32.W))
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
  val cullFront = RegInit(false.B)
  val cullBack = RegInit(false.B)
  val frontCcw = RegInit(false.B)
  val provokingLast = RegInit(true.B)
  val guard = RegInit(2.U(4.W))
  val payloadOffset = RegInit(0.U(16.W))

  val inTris = RegInit(0.U(32.W))
  val maxOutTris = RegInit(0.U(32.W))
  val tri = RegInit(0.U(32.W))
  val vfetch = RegInit(0.U(2.W))
  val inV = Reg(Vec(3, new ClipVertex))
  val provPayload = RegInit(0.U(32.W))

  // Two polygon buffers for Sutherland-Hodgman ping-pong.
  val poly = Reg(Vec(2, Vec(MaxPoly, new ClipVertex)))
  val srcSel = RegInit(0.U(1.W))
  val nPoly = RegInit(0.U(5.W))
  val iEdge = RegInit(0.U(5.W))
  val plane = RegInit(0.U(3.W))
  val outPoly = RegInit(0.U(5.W))

  val sVerts = Reg(Vec(MaxPoly, new ScreenVertex))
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

  def alignDown64(a: UInt): UInt = Cat(a(c.addrBits - 1, 6), 0.U(6.W))
  def wordOf(bits: UInt, i: Int): UInt = bits(32 * i + 31, 32 * i)

  val badConfig = (io.inStride === 0.U) || (io.inStride(3, 0) =/= 0.U) ||
    (io.guard === 0.U) || (io.guard > 4.U) ||
    (io.vpW <= 0.S) || (io.vpH <= 0.S) ||
    (io.triBase(5, 0) =/= 0.U) || (io.tvBase(5, 0) =/= 0.U) ||
    (io.payloadOffset =/= 0.U && io.payloadOffset(1, 0) =/= 0.U)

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
    val sx = mapX(ndc16(nx), vpW, vpX)
    val sy = mapX(ndc16(ny), vpH, vpY)

    val range = (depthMax.pad(64) - depthMin.pad(64))
    val dz = (((range * ndc16(nz))(63, 0).asSInt >> 16) + depthMin.pad(64))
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
    out
  }

  // ------------------------------------------------------------- clip planes
  def gm(w: SInt): SInt =
    (w * guard.zext.asSInt.pad(64))(63, 0).asSInt

  def planeValue(p: UInt, v: ClipVertex): SInt = {
    val gw = gm(v.w)
    MuxLookup(p, 0.S(64.W))(Seq(
      0.U -> v.z,                   // near: z >= 0
      1.U -> (v.w - v.z),           // far:  w - z >= 0
      2.U -> (v.x + gw),            // left:  x + G*w >= 0
      3.U -> (gw - v.x),            // right: G*w - x >= 0
      4.U -> (v.y + gw),            // bottom
      5.U -> (gw - v.y)             // top
    ))
  }

  def interpCoord(a: SInt, b: SInt, t: SInt): SInt = {
    val diff = (b - a).pad(128)
    val prod = (diff * t.pad(128))
    ((a.pad(128) + (prod >> 32))(63, 0)).asSInt
  }

  // -------------------------------------------------------- vertex fetching
  def inAddr(idx: UInt): UInt =
    inBase + (idx * inStride(15, 0).pad(c.addrBits))(c.addrBits - 1, 0)

  val curVertAddr = inAddr((tri << 1) + tri + vfetch)  // tri*3 + vfetch
  val posLineAddr = alignDown64(curVertAddr)
  val posOff = curVertAddr(5, 0)
  val payAddr = curVertAddr + payloadOffset.pad(c.addrBits)
  val payLineAddr = alignDown64(payAddr)
  val payOff = payAddr(5, 0)

  def extractWord(bits: UInt, off: UInt): UInt =
    (bits >> (off << 3))(31, 0)

  // --------------------------------------------------------------- control
  switch(state) {
    is(sIdle) {
      when(io.start && !busy) {
        inBase := io.inBase
        vertexCount := io.vertexCount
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
        cullFront := io.cullFront
        cullBack := io.cullBack
        frontCcw := io.frontCcw
        provokingLast := io.provokingLast
        guard := io.guard
        payloadOffset := io.payloadOffset
        inTris := io.vertexCount / 3.U
        maxOutTris := (io.vertexCount / 3.U) * TrisPerInput.U
        outTris := 0.U
        tri := 0.U
        vfetch := 0.U
        tvIdx := 0.U
        fault := 0.U
        done := false.B
        busy := true.B
        when(badConfig) {
          fault := MaxFaultConfig.U
          state := sAbort
        }.elsewhen(io.vertexCount < 3.U) {
          state := sTvStart
        }.otherwise {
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
        when(payloadOffset =/= 0.U) { state := sPayReq }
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
        state := sNextVert
      }
    }

    is(sNextVert) {
      when(vfetch === 2.U) {
        state := sClipStart
      }.otherwise {
        vfetch := vfetch + 1.U
        state := sPosReq
      }
    }

    // ---- Sutherland-Hodgman: one edge per cycle, six planes ---------------
    is(sClipStart) {
      for (k <- 0 until 3) {
        poly(0)(k) := inV(k)
      }
      provPayload := Mux(provokingLast, inV(2).payload, inV(0).payload)
      srcSel := 0.U
      nPoly := 3.U
      iEdge := 0.U
      plane := 0.U
      outPoly := 0.U
      when(!(inV(0).finite && inV(1).finite && inV(2).finite)) {
        state := sNextTri
      }.otherwise {
        state := sClipEdge
      }
    }

    is(sClipEdge) {
      val src = Mux(srcSel === 0.U, poly(0), poly(1))
      val a = src(iEdge(3, 0))
      val b = src(Mux(iEdge + 1.U === nPoly, 0.U, iEdge + 1.U)(3, 0))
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
      isect.finite := true.B

      def writeDst(idx: UInt, v: ClipVertex): Unit = {
        when(srcSel === 0.U) { poly(1)(idx(3, 0)) := v }
          .otherwise { poly(0)(idx(3, 0)) := v }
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
        }.elsewhen(plane === 5.U) {
          state := sXform
          xfIdx := 0.U
        }.otherwise {
          plane := plane + 1.U
        }
      }.otherwise {
        iEdge := iEdge + 1.U
        outPoly := nextOut
      }
    }

    // ---- perspective divide + viewport transform for the clipped polygon --
    is(sXform) {
      val src = Mux(srcSel === 0.U, poly(0), poly(1))
      sVerts(xfIdx(3, 0)) := toScreen(src(xfIdx(3, 0)))
      when(xfIdx + 1.U === nPoly) {
        state := sTriStart
        fanK := 1.U
        wTri := 0.U
      }.otherwise {
        xfIdx := xfIdx + 1.U
      }
    }

    is(sTriStart) {
      when(nPoly < 3.U) {
        state := sNextTri
      }.otherwise {
        state := sTriEmit
        fanK := 1.U
        wTri := 0.U
      }
    }

    is(sTriEmit) {
      val v0 = sVerts(0)
      val v1 = sVerts(fanK(3, 0))
      val v2 = sVerts((fanK + 1.U)(3, 0))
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
        state := sWr0
      }
    }

    is(sWr0) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := triBase + (outTris << 7)
      io.mem.req.bits.data := Cat(
        vertRecord(sVerts(fanK(3, 0)), tri),
        vertRecord(sVerts(0), tri)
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
      io.mem.req.bits.addr := triBase + (outTris << 7) + 64.U
      io.mem.req.bits.data := Cat(0.U(256.W), vertRecord(sVerts((fanK + 1.U)(3, 0)), tri))
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sWr1Wait }
    }

    is(sWr1Wait) {
      when(io.mem.resp.valid) {
        outTris := outTris + 1.U
        when(outTris + 1.U > maxOutTris) {
          fault := MaxFaultOverflow.U
          state := sAbort
        }.elsewhen(fanK + 1.U === nPoly - 1.U) {
          state := sNextTri
        }.otherwise {
          fanK := fanK + 1.U
          state := sTriEmit
        }
      }
    }

    is(sNextTri) {
      when(tri + 1.U === inTris) {
        state := sTvStart
        tvIdx := 0.U
      }.otherwise {
        tri := tri + 1.U
        vfetch := 0.U
        state := sPosReq
      }
    }

    // ---- transformed original vertices (host interpolation input) ---------
    is(sTvStart) {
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

  // ------------------------------------------------------- record assembly
  def vertRecord(v: ScreenVertex, prim: UInt): UInt = {
    VecInit(Seq(
      v.sx(31, 0), v.sy(31, 0), v.depth, v.invw,
      v.payload, prim, 0.U(32.W), 0.U(32.W)
    )).asUInt
  }

  def tvRecord(v: ScreenVertex): UInt = {
    VecInit(Seq(
      v.sx(31, 0), v.sy(31, 0), v.depth, v.invw,
      0.U(32.W), 0.U(32.W), 0.U(32.W), 0.U(32.W)
    )).asUInt
  }

}
