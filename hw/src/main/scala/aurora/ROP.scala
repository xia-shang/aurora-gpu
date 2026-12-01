package aurora

import chisel3._
import chisel3.util._
import scala.collection.immutable.SeqMap

/** ROP configuration.
  *
  * This is a `Record` rather than a `Bundle` for the same reason as
  * [[RasterizerIO]]: Chisel's `Data.width` accessor makes a Bundle field
  * literally named `width` impossible to declare. The Scala accessors are
  * therefore `widthIn`/`heightIn`, while the *hardware* port names are exactly
  * `width` and `height` (the `elements` map below).
  */
class RopConfig(c: AuroraConfig) extends Record {
  val fragBase = UInt(c.addrBits.W)
  val colorBase = UInt(c.addrBits.W)
  val depthBase = UInt(c.addrBits.W)
  val fragCount = UInt(32.W)
  val widthIn = UInt(16.W)
  val heightIn = UInt(16.W)
  val depthEnable = Bool()
  val depthWrite = Bool()
  val depthFunc = UInt(2.W)   // 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER
  val blendMode = UInt(2.W)   // 0 none, 1 src-alpha, 2 additive
  val writeMask = UInt(4.W)   // bit0 R, bit1 G, bit2 B, bit3 A

  val elements: SeqMap[String, Data] = SeqMap(
    "fragBase"    -> fragBase,
    "colorBase"   -> colorBase,
    "depthBase"   -> depthBase,
    "fragCount"   -> fragCount,
    "width"       -> widthIn,
    "height"      -> heightIn,
    "depthEnable" -> depthEnable,
    "depthWrite"  -> depthWrite,
    "depthFunc"   -> depthFunc,
    "blendMode"   -> blendMode,
    "writeMask"   -> writeMask
  )
}

/** Fixed-function raster operations: depth test/write and color blending.
  *
  * Input is the fragment stream produced by [[Rasterizer]] and, after the
  * fragment shader has run, shaded by the SIMT cores. Each fragment is one
  * 64-byte record at `fragBase + i*64`:
  *
  * {{{
  *   word 0  x                   word 4  vertex color RGBA8 (ignored here)
  *   word 1  y                   word 5  invw 16.16
  *   word 2  depth24             word 6  shaded color RGBA8 (ROP source)
  *   word 3  triangle index      words 7..15 unused
  * }}}
  *
  * Per fragment the ROP reads the depth line (when depth is enabled) and,
  * only if the fragment survives the depth test, the 64-byte color line
  * containing pixel `(x,y)`. Color and depth buffers use one little-endian
  * u32 per pixel, pixel index `y*width + x`.
  * Color is `{A,B,G,R}` in bits 31:24/23:16/15:8/7:0. Depth is a 24-bit
  * unsigned value in bits 23:0; bits 31:24 of the depth word are preserved.
  *
  * Blending (all four channels, including alpha):
  *  - mode 0 none:      out = src
  *  - mode 1 src-alpha: out = (src*srcA + dst*(255-srcA) + 127) / 255
  *  - mode 2 additive:  out = min(255, src + dst)
  *  - mode 3 reserved:  same as none
  * Then `writeMask` selects, per channel, the blended value or the original
  * destination byte. Depth is compared as unsigned 24-bit:
  *  - 0 LESS:   src <  dst
  *  - 1 LEQUAL: src <= dst
  *  - 2 ALWAYS: always pass
  *  - 3 NEVER:  never pass
  *
  * The ROP keeps at most one memory request outstanding. Reads and writes are
  * 64-byte-line aligned; writes carry byte strobes for the target pixel (and
  * only the low three depth bytes), so neighbouring pixels in the line are
  * preserved. `passed` counts fragments that pass the depth test (all
  * fragments when depth is disabled).
  *
  * Faults (held until the next `start`, `done` still pulses once):
  *  - 1 bad config: width/height 0 or > 4096, `fragBase` not 64-byte aligned,
  *    `colorBase` not 4-byte aligned, or `depthBase` not 4-byte aligned while
  *    depth is enabled; no memory is touched;
  *  - 2 out-of-range fragment: fragment x >= width or y >= height. Earlier
  *    fragments have already been applied.
  *
  * `fragCount == 0` completes with `passed = 0`, `fault = 0`.
  */
class ROP(c: AuroraConfig) extends Module {
  require(c.dataBits == 512, "ROP expects a 512-bit (64-byte line) memory port")

  val io = IO(new Bundle {
    val start = Input(Bool())
    val cfg = Input(new RopConfig(c))
    val busy = Output(Bool())
    val done = Output(Bool())          // one-cycle pulse
    val passed = Output(UInt(32.W))
    val fault = Output(UInt(8.W))      // 0 none, 1 bad cfg, 2 out-of-range fragment
    val mem = new AuroraMemPort(c)
  })

  val MaxDim = 4096

  val (sIdle :: sFragReq :: sFragWait :: sFragCheck :: sDepthReq :: sDepthWait :: sDepthCheck :: sDepthWr :: sDepthWrWait :: sColorReq :: sColorWait :: sColorCheck :: sColorWr :: sColorWrWait :: sNext :: sFinish :: Nil) = Enum(16)

  // --------------------------------------------------------------- registers
  val state = RegInit(sIdle)
  val busy = RegInit(false.B)
  val done = RegInit(false.B)
  val fault = RegInit(0.U(8.W))
  val passed = RegInit(0.U(32.W))

  val fragBase = RegInit(0.U(c.addrBits.W))
  val colorBase = RegInit(0.U(c.addrBits.W))
  val depthBase = RegInit(0.U(c.addrBits.W))
  val fragCount = RegInit(0.U(32.W))
  val width = RegInit(0.U(16.W))
  val height = RegInit(0.U(16.W))
  val depthEnable = RegInit(false.B)
  val depthWrite = RegInit(false.B)
  val depthFunc = RegInit(0.U(2.W))
  val blendMode = RegInit(0.U(2.W))
  val writeMask = RegInit(0.U(4.W))

  val idx = RegInit(0.U(32.W))

  // Current fragment, decoded from its 64-byte record.
  val fragX = RegInit(0.U(32.W))
  val fragY = RegInit(0.U(32.W))
  val fragDepth = RegInit(0.U(24.W))
  val fragColor = RegInit(0.U(32.W))   // shaded RGBARGBA8 from word 6
  val fragPass = RegInit(false.B)

  val colorLine = RegInit(0.U(c.dataBits.W))
  val depthLine = RegInit(0.U(c.dataBits.W))

  io.busy := busy
  io.done := done
  io.passed := passed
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
  io.mem.resp.ready := false.B

  done := false.B

  // ------------------------------------------------------------- addressing
  def alignDown64(a: UInt): UInt = Cat(a(c.addrBits - 1, 6), 0.U(6.W))
  def wordOf(bits: UInt, i: Int): UInt = bits(32 * i + 31, 32 * i)

  /** Combinational 16:1 word read from a 512-bit line. */
  def readWord(line: UInt, widx: UInt): UInt = {
    val words = VecInit(Seq.tabulate(16)(i => wordOf(line, i)))
    words(widx)
  }

  /** Replace one word of a 512-bit line, preserving all other words. */
  def replaceWord(line: UInt, widx: UInt, w: UInt): UInt = {
    val words = Wire(Vec(16, UInt(32.W)))
    for (i <- 0 until 16) { words(i) := wordOf(line, i) }
    for (i <- 0 until 16) { when(widx === i.U) { words(i) := w } }
    words.asUInt
  }

  val fragAddr = fragBase + (idx << 6)

  // Pixel address and 64-byte line addresses; the pixel word is at bits 5:2.
  // Bounds were checked, so pixel < 2^24 fits 32 bits; keep the adder narrow.
  val pixel = (fragY * width.pad(32) + fragX)(31, 0)
  val pixelOff: UInt = (pixel << 2).pad(c.addrBits)
  val colorAddr = colorBase + pixelOff
  val depthAddr = depthBase + pixelOff
  val colorLineAddr = alignDown64(colorAddr)
  val depthLineAddr = alignDown64(depthAddr)
  val colorWordIdx = colorAddr(5, 2)
  val depthWordIdx = depthAddr(5, 2)

  // --------------------------------------------------------------- blending
  val srcAlpha = fragColor(31, 24)

  /** Round-to-nearest `(s*a + d*(255-a)) / 255` for one 8-bit channel. */
  def alphaBlend(s: UInt, d: UInt): UInt = {
    val num = (s * srcAlpha) + (d * (255.U - srcAlpha)) + 127.U
    (num / 255.U)(7, 0)
  }

  /** Saturating add for one 8-bit channel. */
  def addBlend(s: UInt, d: UInt): UInt = {
    val sum = s.pad(9) + d.pad(9)
    Mux(sum > 255.U, 255.U(9.W), sum)(7, 0)
  }

  def blendChannel(s: UInt, d: UInt): UInt =
    Mux(blendMode === 1.U, alphaBlend(s, d),
      Mux(blendMode === 2.U, addBlend(s, d), s))

  /** Apply the per-channel write mask to a packed RGBA8 value. */
  def masked(blended: UInt, dst: UInt): UInt =
    Cat(
      Mux(writeMask(3), blended(31, 24), dst(31, 24)),
      Mux(writeMask(2), blended(23, 16), dst(23, 16)),
      Mux(writeMask(1), blended(15, 8), dst(15, 8)),
      Mux(writeMask(0), blended(7, 0), dst(7, 0))
    )

  /** Byte strobe for one pixel word (4 channel bytes). */
  def pixelStrb(mask: UInt, widx: UInt): UInt =
    (mask.pad(64) << (widx << 2))(63, 0)

  val badConfig =
    (io.cfg.widthIn === 0.U) || (io.cfg.widthIn > MaxDim.U) ||
    (io.cfg.heightIn === 0.U) || (io.cfg.heightIn > MaxDim.U) ||
    (io.cfg.fragBase(5, 0) =/= 0.U) ||
    (io.cfg.colorBase(1, 0) =/= 0.U) ||
    (io.cfg.depthEnable && (io.cfg.depthBase(1, 0) =/= 0.U))

  // ---------------------------------------------------------------- control
  switch(state) {
    is(sIdle) {
      when(io.start && !busy) {
        fragBase := io.cfg.fragBase
        colorBase := io.cfg.colorBase
        depthBase := io.cfg.depthBase
        fragCount := io.cfg.fragCount
        width := io.cfg.widthIn
        height := io.cfg.heightIn
        depthEnable := io.cfg.depthEnable
        depthWrite := io.cfg.depthWrite
        depthFunc := io.cfg.depthFunc
        blendMode := io.cfg.blendMode
        writeMask := io.cfg.writeMask
        idx := 0.U
        passed := 0.U
        fault := 0.U
        fragPass := false.B
        busy := true.B
        when(badConfig) {
          fault := 1.U
          state := sFinish
        }.elsewhen(io.cfg.fragCount === 0.U) {
          state := sFinish
        }.otherwise {
          state := sFragReq
        }
      }
    }

    // ---------------------------------------------------------- fragment read
    is(sFragReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragAddr
      when(io.mem.req.ready) { state := sFragWait }
    }

    is(sFragWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        fragX := wordOf(line, 0)
        fragY := wordOf(line, 1)
        fragDepth := wordOf(line, 2)(23, 0)
        fragColor := wordOf(line, 6)
        state := sFragCheck
      }
    }

    is(sFragCheck) {
      when(fragX >= width.pad(32) || fragY >= height.pad(32)) {
        fault := 2.U
        state := sFinish
      }.elsewhen(depthEnable) {
        state := sDepthReq
      }.otherwise {
        fragPass := true.B
        state := sColorReq
      }
    }

    // ------------------------------------------------------------- depth test
    is(sDepthReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := depthLineAddr
      when(io.mem.req.ready) { state := sDepthWait }
    }

    is(sDepthWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        depthLine := io.mem.resp.bits.data
        state := sDepthCheck
      }
    }

    is(sDepthCheck) {
      val dstDepth = readWord(depthLine, depthWordIdx)(23, 0)
      val depthPass = MuxLookup(depthFunc, false.B)(
        Seq(
          0.U(2.W) -> (fragDepth < dstDepth),
          1.U(2.W) -> (fragDepth <= dstDepth),
          2.U(2.W) -> true.B,
          3.U(2.W) -> false.B
        )
      )
      fragPass := depthPass
      when(depthPass && depthWrite) {
        state := sDepthWr
      }.elsewhen(depthPass) {
        state := sColorReq
      }.otherwise {
        // Failed fragments are discarded: no color read/write, not counted.
        state := sNext
      }
    }

    is(sDepthWr) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := depthLineAddr
      io.mem.req.bits.data :=
        replaceWord(depthLine, depthWordIdx, Cat(readWord(depthLine, depthWordIdx)(31, 24), fragDepth))
      io.mem.req.bits.strb := pixelStrb(0x7.U(4.W), depthWordIdx)
      when(io.mem.req.ready) { state := sDepthWrWait }
    }

    is(sDepthWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) { state := sColorReq }
    }

    // ------------------------------------------------------------ color blend
    is(sColorReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := colorLineAddr
      when(io.mem.req.ready) { state := sColorWait }
    }

    is(sColorWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        colorLine := io.mem.resp.bits.data
        state := sColorCheck
      }
    }

    is(sColorCheck) {
      when(fragPass) { passed := passed + 1.U }
      when(writeMask.orR) { state := sColorWr }.otherwise { state := sNext }
    }

    is(sColorWr) {
      val dst = readWord(colorLine, colorWordIdx)
      val blended = Cat(
        blendChannel(fragColor(31, 24), dst(31, 24)),
        blendChannel(fragColor(23, 16), dst(23, 16)),
        blendChannel(fragColor(15, 8), dst(15, 8)),
        blendChannel(fragColor(7, 0), dst(7, 0))
      )
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := colorLineAddr
      io.mem.req.bits.data := replaceWord(colorLine, colorWordIdx, masked(blended, dst))
      io.mem.req.bits.strb := pixelStrb(writeMask, colorWordIdx)
      when(io.mem.req.ready) { state := sColorWrWait }
    }

    is(sColorWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) { state := sNext }
    }

    // ----------------------------------------------------------------- next
    is(sNext) {
      when(idx + 1.U === fragCount) {
        state := sFinish
      }.otherwise {
        idx := idx + 1.U
        state := sFragReq
      }
    }

    is(sFinish) {
      busy := false.B
      done := true.B
      state := sIdle
    }
  }
}
