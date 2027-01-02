package aurora

import chisel3._
import chisel3.util._
import scala.collection.immutable.SeqMap

/** ROP configuration (G6.4).
  *
  * This is a `Record` rather than a `Bundle` for the same reason as
  * [[RasterizerIO]]: Chisel's `Data.width` accessor makes a Bundle field
  * literally named `width` impossible to declare. The Scala accessors are
  * therefore `widthIn`/`heightIn`, while the *hardware* port names are exactly
  * `width` and `height` (the `elements` map below).
  *
  * The G6.4 fields extend the G6 contract without changing the meaning of the
  * existing registers: the legacy depth/blend encodings keep their values and
  * every new field defaults to the legacy behaviour when not written.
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
  // 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER, 4 GREATER, 5 GEQUAL, 6 EQUAL,
  // 7 NOTEQUAL. The low two values match the G6 encoding.
  val depthFunc = UInt(3.W)
  // Low 32 bits: legacy blend mode 0..15, or the default-profile extended
  // blend/logic word when bit31 is set (src-color[4:0], dst-color[9:5],
  // src-alpha[14:10], dst-alpha[19:15], color-op[22:20], alpha-op[25:23],
  // logic-op[29:26], logic-enable[30], extended marker[31]). The high 32
  // bits of target 0 carry the R/G 16-bit constant halves and target 1's
  // high word carries B/A; widening these existing ports carries the whole
  // extended blend configuration without adding a single ROP port.
  // 0 none .. 8 one-minus-src-alpha; 9..15 reserved (behave as none).
  val blendMode = UInt(64.W)
  val writeMask = UInt(4.W) // bit0 R, bit1 G, bit2 B, bit3 A

  // G6.4 colour and depth/stencil formats. Code 4 is the 128-bit
  // RGBA32F render target (raw IEEE-754 words, replace/mask-only at 1x).
  // Codes 5/6 are the bounded 1x byte-addressed R8_UNORM / R8G8_UNORM
  // render targets (replace/mask-only, no MSAA/resolve/blend); 7 reserved.
  val colorFormat = UInt(6.W) // 0 RGBA8,1 RGB10A2,2 sRGB8A8,3 RGBA16,4 RGBA32F,5 R8,6 R8G8,7 reserved,8..33 extended
  // 0 D24 (u32/pixel, low 24 depth, top byte preserved)
  // 1 D24S8 packed (u32/pixel, low 24 depth, top byte stencil)
  // 2 D32 + separate u8/pixel stencil
  // 3 D16_UNORM (u16/pixel, 1x only)
  // 4 X8_D24_UNORM_PACK32 (u32/pixel, low 24 depth, top 8 ignored)
  // 5 S8_UINT stencil-only (u8/pixel at stencilBase, 1x only)
  // 6..7 reserved (fault 3)
  val depthFormat = UInt(3.W)
  val stencilEnable = Bool()
  val stencilFunc = UInt(3.W)      // 0 NEVER .. 7 ALWAYS
  val stencilRef = UInt(8.W)
  val stencilReadMask = UInt(8.W)
  val stencilWriteMask = UInt(8.W)
  val stencilSfail = UInt(3.W)     // op when the stencil test fails
  val stencilZfail = UInt(3.W)     // op when the depth test fails
  val stencilZpass = UInt(3.W)     // op when both tests pass
  val stencilBase = UInt(c.addrBits.W) // u8/pixel, used by D32
  // Fast clear: bit0 colour, bit1 depth, bit2 stencil. A non-zero mask turns
  // the job into a clear of the width*height rectangle.
  val clearMask = UInt(3.W)
  // Clear colour registers. The low 32 bits are the legacy raw storage
  // words (RGBA8/RGB10A2/sRGB clear word, or RGBA16 R|G and B|A halves).
  // For RGBA32F code 4 the four 32-bit lanes are
  // {clearColor1[63:32], clearColor1[31:0], clearColor0[63:32],
  //  clearColor0[31:0]} = {A, B, G, R} raw IEEE-754 bits.
  val clearColor0 = UInt(64.W)
  val clearColor1 = UInt(64.W)
  val clearDepth = UInt(32.W)
  val clearStencil = UInt(8.W)
  // G6.5 fixed-pattern MSAA. 1 is the legacy path; 4 or 8 selects that many
  // interleaved samples per pixel for colour and depth. `sampleMask` gates
  // the samples (4 bits at 4x, 8 bits at 8x); `resolveEnable` writes the
  // exact Nx->1x average to `resolveBase` after the fragment stream.
  val samples = UInt(4.W)
  val sampleMask = UInt(8.W)
  val resolveBase = UInt(c.addrBits.W)
  // G6.9/G6.12: per-target resolve bases for 1..4 colour attachments. A
  // single-target resolve uses `resolveBase`; an MSAA MRT job resolves every
  // active target to its own base when `resolveEnable` is set.
  val resolveBase1 = UInt(c.addrBits.W)
  val resolveBase2 = UInt(c.addrBits.W)
  val resolveBase3 = UInt(c.addrBits.W)
  val resolveEnable = Bool()
  // G6.9/G6.12 multiple render targets (1x or 4x/8x MSAA). `colorCount` is
  // 0..4; 0 is a colour-less (depth-only/stencil-only) job that performs no
  // colour read/modify/write and needs no colour target. Target 0 uses the
  // legacy `colorBase`/`colorFormat`/`blendMode`/`writeMask` fields; targets
  // 1..3 use the fields below. The batched job reads the fragment stream once
  // and writes every target from the same depth-test decision. Source colours
  // are record words 6 (target 0), 9, 10 and 11 (targets 1..3).
  val colorCount = UInt(3.W)
  val colorBase1 = UInt(c.addrBits.W)
  val colorBase2 = UInt(c.addrBits.W)
  val colorBase3 = UInt(c.addrBits.W)
  val colorFormat1 = UInt(6.W)
  val colorFormat2 = UInt(6.W)
  val colorFormat3 = UInt(6.W)
  val blendMode1 = UInt(64.W)
  val blendMode2 = UInt(64.W)
  val blendMode3 = UInt(64.W)
  val writeMask1 = UInt(4.W)
  val writeMask2 = UInt(4.W)
  val writeMask3 = UInt(4.W)
  val clearColor0_1 = UInt(32.W)
  val clearColor0_2 = UInt(32.W)
  val clearColor0_3 = UInt(32.W)
  // G6.3/G6.3e early-Z (bounded 1x or 4x/8x MSAA, no clear/resolve): test
  // only, compact the surviving fragment records (64-byte 1x records or
  // 128-byte MSAA records) in place and report the survivor count. Per-sample
  // stencil/depth decisions respect coverage, sample masks, bounds, bias and
  // clamp; no depth or colour is written, so the late-Z pass owns all writes.
  val earlyZ = Bool()
  // Optional u32 word that receives the early-Z survivor count. Zero leaves it
  // unwritten (the engine reads the `passed` port instead).
  val countOut = UInt(c.addrBits.W)

  // G6.3b depth bounds / constant bias. The bounds are raw attachment
  // comparison values (24-bit for D24/D24S8, 32-bit for D32) and are inclusive:
  // a fragment passes when min <= depth <= max. `depthBias` is an integer
  // offset in storage units, applied once before the bounds/depth test (and
  // before the late depth write). Depth clamp itself is a primitive-assembler
  // policy (skip the near/far clip planes); the biased value always saturates
  // to the attachment's representable [0, max] domain here.
  val depthBoundsEnable = Bool()
  val depthBoundsMin = UInt(32.W)
  val depthBoundsMax = UInt(32.W)
  val depthBias = SInt(32.W)
  // Conservative multi-level Hi-Z for the 1x or 4x/8x MSAA, no-clear early-Z
  // path. When set, the early-Z job first builds an 8x8 tile min/max table
  // over every stored sample plus 16x16 and 32x32 reductions from the current
  // depth attachment and, for invariant stencil states (G6.3f), the matching
  // masked stencil min/max per tile. A fragment is rejected only when every
  // covered, unmasked sample provably fails the monotone depth compare or the
  // tile's stencil metadata proves every stored stencil value fails the
  // stencil compare; so no covered sample can pass both. Unsupported
  // configurations (including mutating stencil or non-monotone depth
  // compares) fault (3).
  val hizEnable = Bool()
  // G6.9b: occlusion-query result counter (device address of a little-endian
  // u64). Zero disables accumulation. A non-zero, 8-byte-aligned address makes
  // the last ROP job of a draw atomically (single-outstanding memory port)
  // read-modify-write the 64-bit counter with the number of passed fragments
  // (1x) or passed samples (4x/8x). The early-Z pass never accumulates.
  val queryAddr = UInt(c.addrBits.W)
  // G6.5c depth/stencil resolve extension: bounded Nx->1x resolve of the
  // per-sample depth and stencil arrays into separate 1x raw-depth (u32) and
  // 1x u8-stencil output arrays. Mode encodings: 0 none, 1 sample-zero,
  // 2 average (depth only), 3 min, 4 max.
  val resolveDepthMode = UInt(3.W)
  val resolveStencilMode = UInt(3.W)
  val resolveDepthBase = UInt(c.addrBits.W)
  val resolveStencilBase = UInt(c.addrBits.W)
  // G6.5h alpha-to-coverage / alpha-to-one. Both are defined only for 4x/8x
  // MSAA fragment jobs (never clear or early-Z) and fault 3 otherwise.
  // alphaToCoverage derives an ordered threshold sample mask from the target-0
  // source alpha (bits 24.. for RGBA8/sRGB, 31..30 for RGB10A2, 63..48 for
  // RGBA16); alphaToOne forces every target's source alpha to its format max
  // before blending and storage.
  val alphaToCoverage = Bool()
  val alphaToOne = Bool()
  // G6.5j opt-in wide profile selector: 0 serial default, 1 dual-lane wide
  // profile; 2/3 reserved (fault 3). The build capability is AuroraConfig.ropWide.
  val wideMode = UInt(2.W)
  // G6.5j continuation opt-in wide group selector: 0 legacy 2-lane pair path,
  // 1 4-lane quad path; 2/3 reserved (fault 3 when wideMode is 1).
  val wideGroup = UInt(2.W)
  // G6.5j.3 opt-in wide early-Z selector: 0 serial fallback, 1 2-lane pair,
  // 2 4-lane quad; 3 reserved (fault 3 when wideMode is 1). Bounded to 1x
  // non-Hi-Z early-Z jobs; other jobs stay on the exact serial path.
  val wide3Mode = UInt(2.W)
  // G6.5j.4a opt-in MSAA/Hi-Z wide grouping selector: 0 serial fallback,
  // 1 2-lane pair, 2 4-lane quad; 3 reserved (fault 3 when wideMode is 1).
  // Bounded to in-bounds 4x MSAA early-Z (optional Hi-Z) fragment jobs;
  // clears, resolves, MRT and other jobs remain on the exact serial path.
  // The port exists only in the opt-in AURORA_ROP_WIDE build so the default
  // block ABI is unchanged.
  val wide4Mode: UInt = if (c.ropWide) UInt(2.W) else 0.U(2.W)
  // G6.5j.4c opt-in 8x MSAA normal-fragment grouping selector
  // (ROP_WIDE4_CTL bits[3:2]): 0 serial fallback/off, 1 2-lane pair,
  // 2 4-lane quad, 3 reserved (fault 3 when wideMode is 1). Bounded to
  // in-bounds 8x MSAA single-target normal fragment jobs; clear/resolve/
  // MRT/alpha/early-Z/Hi-Z and 1x/4x jobs stay on the exact serial path.
  // wide4Reserved reports any reserved ROP_WIDE4_CTL bits [31:4] (fault 3
  // under wide mode 1, ignored when wide mode is 0). Both ports exist only
  // in the opt-in AURORA_ROP_WIDE build so the default ABI is unchanged.
  val wide4NormalMode: UInt = if (c.ropWide) UInt(2.W) else 0.U(2.W)
  val wide4Reserved: Bool = if (c.ropWide) Bool() else false.B
  // Batch 13 G6 full-width ROP breadth controls (opt-in AURORA_ROP_WIDE
  // profile). fullCtl: bit0 extended blend, bit1 stencil-shadow early-Z/Hi-Z,
  // bit2 partial/row-band resolve+clear, bit3 attachment alias check,
  // bits[5:4] oct-lane group selector (0 legacy, 1 normal, 2 early-Z/Hi-Z,
  // 3 reserved). fullBlend0..3 carry per-target extended blend config,
  // fullConst the RGBA8 constant colour, fullPartial the row-band rectangle
  // and fullResolve the partial resolve sample mask/skip-zero bit.
  val fullCtl: UInt = if (c.ropWide) UInt(32.W) else 0.U(32.W)
  val fullBlend0: UInt = if (c.ropWide) UInt(32.W) else 0.U(32.W)
  val fullBlend1: UInt = if (c.ropWide) UInt(32.W) else 0.U(32.W)
  val fullBlend2: UInt = if (c.ropWide) UInt(32.W) else 0.U(32.W)
  val fullBlend3: UInt = if (c.ropWide) UInt(32.W) else 0.U(32.W)
  val fullConst: UInt = if (c.ropWide) UInt(32.W) else 0.U(32.W)
  val fullPartial: UInt = if (c.ropWide) UInt(32.W) else 0.U(32.W)
  val fullResolve: UInt = if (c.ropWide) UInt(32.W) else 0.U(32.W)
  // G6.5j.4b opt-in bounded per-fragment atomic colour RMW configuration.
  // mode 0 off, 1 atomic RMW, 2/3 reserved; format 0 RGBA8_UINT / 1 R32_UINT;
  // op 0 ADD, 1 MIN, 2 MAX, 3 AND, 4 OR, 5 XOR, 6 EXCH, 7 CAS (8..15
  // reserved); reserved is the OR of all reserved register bits. These ports
  // exist only in the opt-in AURORA_ROP_ATOM build so the default block ABI
  // stays unchanged.
  val atomMode: UInt = if (c.ropAtom) UInt(2.W) else 0.U(2.W)
  val atomFormat: UInt = if (c.ropAtom) UInt(3.W) else 0.U(3.W)
  val atomOp: UInt = if (c.ropAtom) UInt(4.W) else 0.U(4.W)
  val atomReserved: Bool = if (c.ropAtom) Bool() else false.B

  val elements: SeqMap[String, Data] = SeqMap(
    "fragBase"         -> fragBase,
    "colorBase"        -> colorBase,
    "depthBase"        -> depthBase,
    "fragCount"        -> fragCount,
    "width"            -> widthIn,
    "height"           -> heightIn,
    "depthEnable"      -> depthEnable,
    "depthWrite"       -> depthWrite,
    "depthFunc"        -> depthFunc,
    "blendMode"        -> blendMode,
    "writeMask"        -> writeMask,
    "colorFormat"      -> colorFormat,
    "depthFormat"      -> depthFormat,
    "stencilEnable"    -> stencilEnable,
    "stencilFunc"      -> stencilFunc,
    "stencilRef"       -> stencilRef,
    "stencilReadMask"  -> stencilReadMask,
    "stencilWriteMask" -> stencilWriteMask,
    "stencilSfail"     -> stencilSfail,
    "stencilZfail"     -> stencilZfail,
    "stencilZpass"     -> stencilZpass,
    "stencilBase"      -> stencilBase,
    "clearMask"        -> clearMask,
    "clearColor0"      -> clearColor0,
    "clearColor1"      -> clearColor1,
    "clearDepth"       -> clearDepth,
    "clearStencil"     -> clearStencil,
    "samples"          -> samples,
    "sampleMask"       -> sampleMask,
    "resolveBase"      -> resolveBase,
    "resolveBase1"     -> resolveBase1,
    "resolveBase2"     -> resolveBase2,
    "resolveBase3"     -> resolveBase3,
    "resolveEnable"    -> resolveEnable,
    "earlyZ"           -> earlyZ,
    "countOut"         -> countOut,
    "depthBoundsEnable" -> depthBoundsEnable,
    "depthBoundsMin"   -> depthBoundsMin,
    "depthBoundsMax"   -> depthBoundsMax,
    "depthBias"        -> depthBias,
    "hizEnable"        -> hizEnable,
    "queryAddr"        -> queryAddr,
    "colorCount"       -> colorCount,
    "colorBase1"       -> colorBase1,
    "colorBase2"       -> colorBase2,
    "colorBase3"       -> colorBase3,
    "colorFormat1"     -> colorFormat1,
    "colorFormat2"     -> colorFormat2,
    "colorFormat3"     -> colorFormat3,
    "blendMode1"       -> blendMode1,
    "blendMode2"       -> blendMode2,
    "blendMode3"       -> blendMode3,
    "writeMask1"       -> writeMask1,
    "writeMask2"       -> writeMask2,
    "writeMask3"       -> writeMask3,
    "clearColor0_1"    -> clearColor0_1,
    "clearColor0_2"    -> clearColor0_2,
    "clearColor0_3"    -> clearColor0_3,
    "resolveDepthMode" -> resolveDepthMode,
    "resolveStencilMode" -> resolveStencilMode,
    "resolveDepthBase" -> resolveDepthBase,
    "resolveStencilBase" -> resolveStencilBase,
    "alphaToCoverage" -> alphaToCoverage,
    "alphaToOne"     -> alphaToOne,
    "wideMode"       -> wideMode,
    "wideGroup"      -> wideGroup,
    "wide3Mode"      -> wide3Mode
  ) ++ (if (c.ropWide) SeqMap[String, Data](
        "wide4Mode" -> wide4Mode,
        "wide4NormalMode" -> wide4NormalMode,
        "wide4Reserved" -> wide4Reserved,
        "fullCtl" -> fullCtl, "fullBlend0" -> fullBlend0,
        "fullBlend1" -> fullBlend1, "fullBlend2" -> fullBlend2,
        "fullBlend3" -> fullBlend3, "fullConst" -> fullConst,
        "fullPartial" -> fullPartial, "fullResolve" -> fullResolve)
        else SeqMap.empty[String, Data]) ++
    (if (c.ropAtom) SeqMap[String, Data](
      "atomMode" -> atomMode, "atomFormat" -> atomFormat,
      "atomOp" -> atomOp, "atomReserved" -> atomReserved)
     else SeqMap.empty[String, Data])
}

/** Fixed-function raster operations (G6.4 "ROP v2").
  *
  * Input is the fragment stream produced by [[Rasterizer]] and, after the
  * fragment shader has run, shaded by the SIMT cores. Each fragment is one
  * 64-byte record at `fragBase + i*64`:
  *
  * {{{
  *   word 0  x                   word 5  invw 16.16
  *   word 1  y                   word 6  shaded colour RGBA8 (32-bit formats)
  *   word 2  depth (32-bit)      word 7  shaded colour64 lo (RGBA16: R|G<<16)
  *   word 3  triangle index      word 8  shaded colour64 hi (RGBA16: B|A<<16)
  *   word 4  vertex colour RGBA8 (ignored)  words 9..15 unused
  *
  * RGBA32F (format 4) carries its raw 128-bit source in words 12..15
  * (R,G,B,A IEEE-754 bits, replacing the otherwise unused tail). The ICD
  * fragment-colour pack writes those words after the shader runs; RGBA16
  * keeps words 7/8 and 32-bit MRT targets keep words 6/9/10/11.
  * }}}
  *
  * ## Colour formats
  *
  *  - 0 `RGBA8_UNORM`: one u32/pixel, `A<<24|B<<16|G<<8|R`.
  *  - 1 `RGB10A2_UNORM`: one u32/pixel, `A<<30|B<<20|G<<10|R`.
  *  - 2 `SRGB8_ALPHA8`: one u32/pixel, sRGB-encoded RGB + linear alpha.
  *    Stored RGB bytes are decoded with the exact IEC 61966-2-1 EOTF
  *    quantised to 16-bit linear, blended in 16-bit linear and re-encoded by
  *    nearest inverse of the decode table. Alpha blends linearly in 8 bits.
  *  - 3 `RGBA16_UNORM`: two u32/pixel (word 0 = `R|G<<16`, word 1 =
  *    `B|A<<16`), all blending in 16-bit.
  *  - 4 `RGBA32F`: four IEEE-754 u32 words/pixel (16 bytes, raw bits), 1x
  *    replace + per-component write mask + fast clear only; blend, MSAA,
  *    resolve and multiple RGBA32F targets fault 3 loudly. The clear colour
  *    lanes are {clearColor1[63:32], clearColor1[31:0], clearColor0[63:32],
  *    clearColor0[31:0]} = {A,B,G,R}.
  *
  * Blending operates per channel with the channel maximum `M` (255, 1023 or
  * 65535) and the source/destination alpha factors:
  *
  *  - 0 none: `src`
  *  - 1 src-alpha: `(src*a + dst*(M-a) + M/2) / M`
  *  - 2 additive: `min(M, src+dst)`
  *  - 3 min, 4 max
  *  - 5 subtract: `max(dst-src, 0)`
  *  - 6 reverse-subtract: `max(src-dst, 0)`
  *  - 7 dst-alpha: `(src*(M-da) + dst*da + M/2) / M`
  *  - 8 one-minus-src-alpha: `(src*(M-a) + dst*a + M/2) / M`
  *  - 9..15 reserved: behave as none.
  *
  * For the 8-bit formats `a` is the 8-bit source alpha and `M` is 255. For
  * `RGB10A2` the RGB channels use `M=1023` with `a` = source 2-bit alpha
  * expanded to 8 bits (`a2*85`) and the alpha field uses `M=3`. For `RGBA16`
  * `a`/`da` are 16-bit alpha and `M=65535`. Integer division truncates after
  * adding `M/2`, i.e. round-to-nearest. `writeMask` selects, per channel, the
  * blended value or the original destination bytes/fields.
  *
  * ## Depth and stencil
  *
  * Depth functions are unsigned: 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER,
  * 4 GREATER, 5 GEQUAL, 6 EQUAL, 7 NOTEQUAL.
  *
  *  - depth format 0 `D24_UNORM`: u32/pixel, depth in bits 23:0, bits 31:24
  *    preserved; no stencil storage (enabling stencil is fault 3);
  *  - depth format 1 `D24S8_UNORM`: u32/pixel, depth bits 23:0, stencil bits
  *    31:24;
  *  - depth format 2 `D32_UNORM`: full 32-bit depth word plus a separate
  *    u8/pixel stencil buffer at `stencilBase`;
  *  - depth format 3 `D16_UNORM`: 16-bit little-endian UNORM u16/pixel at
  *    `depthBase`, 1x only, no stencil aspect;
  *  - depth format 4 `X8_D24_UNORM_PACK32`: u32/pixel, depth bits 23:0 with
  *    the ignored bits 31:24 preserved, 1x only, no stencil aspect;
  *  - depth format 5 `S8_UINT`: stencil-only u8/pixel at `stencilBase`
  *    (depth enable/write and depth clear fault 3), 1x only;
  *  - formats 3..5 use the serial 1x path; MSAA, resolve and the opt-in
  *    wide/atomic grouping profiles reject them with fault 3.
  *
  * With stencil enabled the test runs before the depth test: a stencil
  * failure applies `sfail` and discards the fragment; a depth failure applies
  * `zfail`; both passing applies `zpass` (also the "depth disabled" path).
  * Stencil compare functions: 0 NEVER, 1 LESS, 2 EQUAL, 3 LEQUAL, 4 GREATER,
  * 5 NOTEQUAL, 6 GEQUAL, 7 ALWAYS, on `(ref & readMask)` and
  * `(stencil & readMask)`. Operations: 0 KEEP, 1 ZERO, 2 REPLACE,
  * 3 INCR_SAT, 4 DECR_SAT, 5 INVERT, 6 INCR_WRAP, 7 DECR_WRAP; the result is
  * merged as `(op & writeMask) | (old & ~writeMask)`.
  *
  * ## 4x/8x MSAA (G6.5)
  *
  * `samples = 4` or `8` selects fixed-pattern MSAA. Fragment records are
  * 128 bytes: line 0 is the A20 record above and line 1 starts with the N-bit
  * coverage mask (word 16) followed by N per-sample depths (words 17..20 at
  * 4x, words 17..24 at 8x). Colour and depth arrays are `N*4` bytes/pixel
  * (four or eight interleaved u32 samples; row pitch = `width*N*4`). Every
  * covered sample in `sampleMask` is depth-tested against its own depth word
  * and, if it passes and `depthWrite` is set, written back with the sample's
  * own depth. The colour write changes exactly the passing samples. After the
  * last fragment, `resolveEnable` reads each active target's Nx RGBA8
  * colour and writes `round((s0+...+sN-1)/N)` per channel to that target's
  * resolve base (`resolveBase`, `resolveBase1..3`). MSAA supports 1..4 RGBA8
  * colour targets sharing per-sample depth/stencil and fast clear:
  *  - D24S8 stores N interleaved u32 sample words/pixel with stencil in each
  *    word's bits 31:24;
  *  - D32S8 stores N interleaved u32 depth words/pixel plus a separate u8
  *    stencil array of N bytes/pixel at `stencilBase` (N-byte aligned so a
  *    pixel's stencil bytes stay in one 64-byte line).
  * Stencil tests/operations run per covered sample before that sample's
  * depth test: a stencil failure applies `sfail` and discards the sample; a
  * depth failure applies `zfail`; both passing applies `zpass` and writes
  * depth/colour. Non-RGBA8 MSAA colour targets and stencil with the
  * stencil-less D24 format are rejected as unsupported.
  *
  * ## Early-Z (G6.3/G6.3c/G6.3e/G6.3f)
  *
  * `earlyZ` selects a test-only pass over the existing fragment stream: every
  * fragment is tested against the enabled stencil compare (on D24S8/D32S8,
  * when the stencil attachment is invariant across the pass) and the depth
  * attachment, but no colour, depth or stencil is written. At 1x the
  * fragment's depth/word test runs once; at 4x/8x each covered sample in
  * `sampleMask` is tested against its own per-sample depth and packed or
  * separate per-sample stencil word, with per-sample bias/bounds clamping,
  * and a fragment record survives when at least one covered sample passes
  * (or when the record has no covered sample it is dropped). Surviving
  * records are compacted in place in stream order (`fragBase + passed*64` at
  * 1x, `fragBase + passed*128` with both 64-byte lines at 4x/8x), so the
  * caller can launch the fragment shader over only `passed` records. When
  * `countOut` is non-zero the survivor count is also written there as a u32
  * (4-byte strobe). The pass is restricted to no clear and no resolve;
  * those combinations fault with code 3. G6.3f tests all eight depth compares
  * exactly per fragment/sample, including non-monotone NEVER/EQUAL/NOTEQUAL
  * and ALWAYS; the ICD defers NOTEQUAL with same-draw depth writes loudly
  * because an earlier passing write can change a later fragment's equality
  * result. Stencil-aware early-Z (1x/4x/8x) requires the stencil write mask
  * to be zero or all three stencil operations to be KEEP; mutating stencil
  * state faults with code 3 rather than dropping writes. Alpha-to-coverage/
  * alpha-to-one and derivative-line records stay on the late-Z path and fault
  * if armed on the early-Z job. `zTested`, `zRejected`, `zShaded` and
  * `zCycles` report the pass in fragment records. The later normal ROP job
  * remains the write-back owner, so results are unchanged.
  *
  * ## Conservative Hi-Z (G6.3b/G6.3c/G6.3e/G6.3f)
  *
  * `hizEnable` extends the same early-Z job with a three-level conservative
  * min/max pyramid built from the current depth attachment before the first
  * fragment is examined: an 8x8 base table (up to 256 entries, 128x128) plus
  * 16x16 (up to 64 entries) and 32x32 (up to 16 entries) reductions computed
  * by reducing the child level. At 4x/8x each tile bound covers every sample
  * word of every pixel in the tile (N*4 bytes per pixel layout), and a
  * fragment is skipped only when every covered, unmasked sample's final
  * (biased/bounded-domain) depth proves that every depth in the tile fails
  * the configured monotone compare. For invariant stencil states (write mask
  * zero or all ops KEEP) on D24S8/D32S8 each tile also stores the masked
  * stencil min/max over every stored pixel/sample value; a tile whose stencil
  * metadata proves every value fails the stencil compare rejects without a
  * depth read, so no covered sample can pass both depth and stencil. The
  * tables live only for the job, so they are rebuilt at every early-Z
  * boundary and a depth-attachment change or an earlier draw's depth write can
  * never leave a stale bound. Each fragment checks the coarsest level first
  * (32x32, then 16x16, then 8x8):
  *
  *  - LESS: `src >= tileMax`; LEQUAL: `src > tileMax`;
  *  - GREATER: `src <= tileMin`; GEQUAL: `src < tileMin`.
  *
  * Any other compare, a mutating stencil state, clear/resolve, a depth-writing
  * job, or a base tile grid larger than the 256-entry (128x128) table faults
  * with code 3 rather than silently disabling Hi-Z. Uncertain tiles fall back
  * to the exact per-sample/per-fragment test. `zHzTiles`/`zHzTilesRejected`
  * report the 8x8 tiles built and distinct 8x8 tiles where fragments were
  * skipped;
  * `zHzL1Tiles`/`zHzL1TilesRejected` and `zHzL2Tiles`/`zHzL2TilesRejected`
  * report the 16x16 and 32x32 levels; `zHzLevels` is 3 when the pyramid was
  * built. `zHzFragsSkipped` and `zHzCycles` cover the whole build/lookup;
  * tested/rejected/shaded stay exact.
  *
  * ## Depth bounds and bias (G6.3b)
   *
   * `depthBoundsEnable` applies Vulkan's inclusive `min <= depth <= max`
   * bounds test (raw attachment units) in early-Z and the late ROP.
   * `depthBias` is a signed constant offset in storage units, added once to
   * the fragment depth and saturated to `[0, max]` before the bounds/depth
   * test and the late write. Depth clamp is a primitive-assembler policy that
   * skips the near/far depth clip planes; the viewport transform then
   * saturates z into `[0, 1]`.
  *
  * ## Fast clear
  *
  * When `clearMask` is non-zero the fragment stream is ignored and the
  * `width*height` rectangle is filled with the raw clear values, one 64-byte
  * line write per line (no read-modify-write; the byte strobes select the
  * target bytes and, for packed D24S8, the depth/stencil bytes). At 4x/8x
  * MSAA the colour/depth rectangles cover all N samples/pixel (`N*4`
  * bytes/pixel) and a separate D32S8 stencil clear covers `N` bytes/pixel;
  * colour clear is RGBA8-only and each sample receives the same clear word.
  * `cleared` reports the pixel count, `clearLines` the number of line writes.
  *
  * ## Multiple render targets (G6.9)
  *
  * `colorCount = 1..4` batches that many 1x colour attachments into one job;
  * `colorCount = 0` is a zero-colour depth/stencil-only job that performs no
  * colour read/modify/write (and faults 3 if a colour clear or colour resolve
  * is armed). Target 0 keeps `colorBase`/`colorFormat`/`blendMode`/`writeMask`;
  * targets 1..3 use `colorBase1..3`, `colorFormat1..3`, `blendMode1..3` and
  * `writeMask1..3`. Fragment source words are 6 (target 0), 9, 10 and 11
  * (targets 1..3); each target has its own format, blend mode and channel
  * mask. The fragment record is read once and the depth/stencil test runs
  * once, then each target performs its own colour read/modify/write, so the
  * result does not depend on replaying the stream and the cost is bounded by
  * `targets * fragments` colour accesses.
  *
  * Only 32-bit colour formats are allowed in secondary targets at 1x (RGBA8,
  * RGB10A2, sRGB8_ALPHA8). `RGBA16` remains a target-0 format because it
  * needs two source words per target. At 4x/8x MSAA all active targets must
  * be RGBA8 (the per-sample array is N*4 bytes/pixel per target); non-RGBA8
  * targets and `colorCount > 4` fault with code 3. A
  * multi-target fast clear fills every target sequentially with
  * `clearColor0`, `clearColor0_1..3`; the ICD instead issues one clear job per
  * attachment so its render-pass clear values stay independent.
  *
  * ## Occlusion queries (G6.9b)
  *
  * `queryAddr` (0 = disabled) points at a little-endian 64-bit result counter
  * in device memory and must be 8-byte aligned. At the end of a normal
  * fragment job (never a fast clear or the early-Z/Hi-Z pass, which fault if
  * armed), the ROP adds the number of passed fragments (1x) or passed samples
  * (the popcount of the per-sample pass mask at 4x/8x) to that u64 via one
  * aligned line read and one 8-byte-strobed line write; the low-word carry
  * updates the high word. `queryLast` reports the added count. A job with no
  * fragments or an early-Z pass that rejects every fragment adds zero, so
  * occluded fragments and Hi-Z tile skips never increment the counter.
  *
  * ## Memory behaviour
  *
  * The ROP keeps at most one memory request outstanding. Reads and writes are
  * 64-byte-line aligned; writes carry byte strobes for the target pixel (and
  * only the relevant depth/stencil bytes), so neighbouring pixels in the line
  * are preserved. `passed` counts fragments that pass the enabled stencil and
  * depth tests (all fragments when both are disabled). `cycles` counts clock
  * cycles from `start` to `done`.
  *
  * Faults (held until the next `start`, `done` still pulses once):
  *  - 1 bad config: width/height 0 or > 4096, `fragBase` not 64-byte aligned,
  *    `colorBase` not 4-byte aligned (8-byte for RGBA16), `depthBase` not
  *    4-byte aligned while depth is enabled/cleared; no memory is touched;
  *  - 2 out-of-range fragment: fragment x >= width or y >= height;
  *  - 3 unsupported configuration: stencil storage requested with the D24
  *    depth format, non-RGBA8 MSAA colour; no memory is touched. At 4x/8x
  *    MSAA `colorBase*` and used `depthBase` (and D32S8 `stencilBase`) must
  *    be aligned to the N-sample stride (16 bytes at 4x, 32 at 8x) or fault 1.
  *
  * `fragCount == 0` (and no clear) completes with `passed = 0`, `fault = 0`.
  */
class ROP(c: AuroraConfig) extends Module with ROPPorts {
  require(c.dataBits == 512, "ROP expects a 512-bit (64-byte line) memory port")

  // Named IO (BlockIO.scala): the ExtModule stub `ROPBlackBox` declares the
  // same bundle, so `ROP.sv` and the blackbox instance cannot drift.
  val io = IO(new ROPIO(c))

  val MaxDim = 4096
  // Conservative Hi-Z pyramid capacities. The 8x8 base table holds 256
  // entries (up to 128x128, the RTL bring-up rasterizer limit); the 16x16 and
  // 32x32 reduction levels hold 64 and 16 entries respectively, so the total
  // table storage is bounded at 336 entries. A larger eligible job faults 3
  // loudly rather than silently disabling Hi-Z.
  val HzTileCapacity = 256
  val HzL1Capacity = 64
  val HzL2Capacity = 16

  // More than 22 states no longer fit Scala's pattern arity, so index the
  // Enum explicitly (the same style PrimitiveAssembler uses).
  private val stEnc = Enum(256)
  val sIdle = stEnc(0)
  val sFragReq = stEnc(1)
  val sFragWait = stEnc(2)
  val sSampleReq = stEnc(3)
  val sSampleWait = stEnc(4)
  val sFragCheck = stEnc(5)
  val sAuxReq = stEnc(6)
  val sAuxWait = stEnc(7)
  val sTest = stEnc(8)
  val sStencilWr = stEnc(9)
  val sStencilWrWait = stEnc(10)
  val sDepthWr = stEnc(11)
  val sDepthWrWait = stEnc(12)
  val sColorReq = stEnc(13)
  val sColorWait = stEnc(14)
  val sColorCheck = stEnc(15)
  val sColorWr = stEnc(16)
  val sColorWrWait = stEnc(17)
  val sNext = stEnc(18)
  val sResolveReq = stEnc(19)
  val sResolveWait = stEnc(20)
  val sResolveWr = stEnc(21)
  val sResolveWrWait = stEnc(22)
  val sFinish = stEnc(23)
  val sClearWr = stEnc(24)
  val sClearWait = stEnc(25)
  val sClearNext = stEnc(26)
  val sEzWr = stEnc(27)
  val sEzWrWait = stEnc(28)
  val sEzCountWr = stEnc(29)
  val sEzCountWrWait = stEnc(30)
  val sHzBuildStart = stEnc(31)
  val sHzBuildPix = stEnc(32)
  val sHzBuildWait = stEnc(33)
  val sHzLookup = stEnc(34)
  val sHzCheck = stEnc(35)
  val sColorAdvance = stEnc(36)
  val sQueryRead = stEnc(37)
  val sQueryWait = stEnc(38)
  val sQueryWrite = stEnc(39)
  val sQueryWriteWait = stEnc(40)
  val sDResReq = stEnc(41)
  val sDResWait = stEnc(42)
  val sDResWr = stEnc(43)
  val sDResWrWait = stEnc(44)
  val sSResReq = stEnc(45)
  val sSResWait = stEnc(46)
  val sSResWr = stEnc(47)
  val sSResWrWait = stEnc(48)
  val sHzL1Req = stEnc(49)
  val sHzL1Wait = stEnc(50)
  val sHzL1Acc = stEnc(51)
  val sHzL2Req = stEnc(52)
  val sHzL2Wait = stEnc(53)
  val sHzL2Acc = stEnc(54)
  val sEzSideWr = stEnc(55)
  val sEzSideWrWait = stEnc(56)
  // G6.5j opt-in wide dual-lane pair path.
  val sWFragReq0 = stEnc(57)
  val sWFragWait0 = stEnc(58)
  val sWFragReq1 = stEnc(59)
  val sWFragWait1 = stEnc(60)
  val sWStep = stEnc(61)
  val sWWait = stEnc(62)
  val sWAdvance = stEnc(63)
  val sWFragEnd = stEnc(64)
  // G6.5j continuation opt-in 4-lane quad normal-fragment path.
  val sQFragReq = stEnc(65)
  val sQFragWait = stEnc(66)
  val sQCheck = stEnc(67)
  val sQStep = stEnc(68)
  val sQWait = stEnc(69)
  val sQAdvance = stEnc(70)
  // G6.5j.3 opt-in bounded 2/4-lane early-Z pairing path.
  val sEFragReq = stEnc(71)
  val sEFragWait = stEnc(72)
  val sECheck = stEnc(73)
  val sELoad = stEnc(74)
  val sELoadWait = stEnc(75)
  val sETest = stEnc(76)
  val sECompact = stEnc(77)
  val sECompactWait = stEnc(78)
  val sEAdvance = stEnc(79)
  // G6.5j.4a opt-in 2/4-lane 4x MSAA early-Z/Hi-Z grouping states.
  val sW4Init = stEnc(80)
  val sW4FragReq = stEnc(81)
  val sW4FragWait = stEnc(82)
  val sW4Check = stEnc(83)
  val sW4HzWait = stEnc(84)
  val sW4HzCheck = stEnc(85)
  val sW4Load = stEnc(86)
  val sW4LoadWait = stEnc(87)
  val sW4Test = stEnc(88)
  val sW4Compact = stEnc(89)
  val sW4CompactWait = stEnc(90)
  val sW4Advance = stEnc(91)
  // G6.5j.4b opt-in bounded per-fragment atomic colour RMW group path.
  val sAGFragReq = stEnc(92)
  val sAGFragWait = stEnc(93)
  val sAGCheck = stEnc(94)
  val sAGLoad = stEnc(95)
  val sAGLoadWait = stEnc(96)
  val sAGApply = stEnc(97)
  val sAGWrite = stEnc(98)
  val sAGWriteWait = stEnc(99)
  val sAGAdvance = stEnc(100)
  // G6.5j.4c opt-in 2/4-lane 8x MSAA normal-fragment grouping states.
  val sM8FragReq = stEnc(101)
  val sM8FragWait = stEnc(102)
  val sM8Check = stEnc(103)
  val sM8Load = stEnc(104)
  val sM8LoadWait = stEnc(105)
  val sM8LaneTest = stEnc(106)
  val sM8Step = stEnc(107)
  val sM8Wait = stEnc(108)
  val sM8ColorLane = stEnc(109)
  val sM8Advance = stEnc(110)
  // Batch 13 G6 full-width breadth states.
  val sEzStencilWr = stEnc(111)
  val sEzStencilWrWait = stEnc(112)
  val sO8FragReq = stEnc(113)
  val sO8FragWait = stEnc(114)
  val sO8Check = stEnc(115)
  val sO8NStep = stEnc(116)
  val sO8NWait = stEnc(117)
  val sO8HzWait = stEnc(118)
  val sO8HzCheck = stEnc(119)
  val sO8ELoad = stEnc(120)
  val sO8ELoadWait = stEnc(121)
  val sO8ETest = stEnc(122)
  val sO8ECompact = stEnc(123)
  val sO8ECompactWait = stEnc(124)
  val sO8Advance = stEnc(125)
  // Generic extended colour path states (codes 4 and 8..33).
  val sExtRead1 = stEnc(126)
  val sExtRead1Wait = stEnc(127)
  val sExtSample = stEnc(128)
  val sExtWrite0 = stEnc(129)
  val sExtWrite0Wait = stEnc(130)
  val sExtWrite1 = stEnc(131)
  val sExtWrite1Wait = stEnc(132)
  val sResolveRead1 = stEnc(133)
  val sResolveRead1Wait = stEnc(134)
  // Extended-source 1x records: line 1 carries per-target raw/float sources.
  val sFragExtReq = stEnc(135)
  val sFragExtWait = stEnc(136)
  val sExtFloatCh = stEnc(137)

  // --------------------------------------------------------------- registers
  val state = RegInit(sIdle)
  val busy = RegInit(false.B)
  val done = RegInit(false.B)
  val fault = RegInit(0.U(8.W))
  val passed = RegInit(0.U(32.W))
  val cleared = RegInit(0.U(32.W))
  val clearLines = RegInit(0.U(32.W))
  val cycles = RegInit(0.U(32.W))

  val fragBase = RegInit(0.U(c.addrBits.W))
  val colorBase = RegInit(0.U(c.addrBits.W))
  val depthBase = RegInit(0.U(c.addrBits.W))
  val stencilBase = RegInit(0.U(c.addrBits.W))
  val fragCount = RegInit(0.U(32.W))
  val width = RegInit(0.U(16.W))
  val height = RegInit(0.U(16.W))
  val depthEnable = RegInit(false.B)
  val depthWrite = RegInit(false.B)
  val depthFunc = RegInit(0.U(3.W))
  val blendMode = RegInit(0.U(32.W))
  val writeMask = RegInit(0.U(4.W))
  val colorFormat = RegInit(0.U(6.W))
  // G6.9 MRT state: per-target base/format/blend/mask plus the active target
  // cursor. Target 0 aliases the legacy registers above.
  val colorCount = RegInit(1.U(3.W))
  val colorBaseV = RegInit(VecInit(Seq.fill(4)(0.U(c.addrBits.W))))
  val colorFormatV = RegInit(VecInit(Seq.fill(4)(0.U(6.W))))
  val blendModeV = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val writeMaskV = RegInit(VecInit(Seq.fill(4)(0.U(4.W))))
  val clearColor0V = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val colorIdx = RegInit(0.U(2.W))
  val depthFormat = RegInit(0.U(3.W))
  val stencilEnable = RegInit(false.B)
  val stencilFunc = RegInit(0.U(3.W))
  val stencilRef = RegInit(0.U(8.W))
  // Internal per-fragment stencil reference mode (VK_EXT_shader_stencil_export
  // RTL SimBackend path): non-clear jobs opt in with a magic pair in the
  // otherwise-unused clear-colour registers, then read the exported reference
  // low 8 bits from fragment-record word 4 (documented ignored by the ROP).
  // Existing jobs leave the magic absent and keep the static stencilRef.
  val stencilRefPerFrag = RegInit(false.B)
  val stencilReadMask = RegInit(0.U(8.W))
  val stencilWriteMask = RegInit(0.U(8.W))
  val stencilSfail = RegInit(0.U(3.W))
  val stencilZfail = RegInit(0.U(3.W))
  val stencilZpass = RegInit(0.U(3.W))
  val clearMask = RegInit(0.U(3.W))
  val clearColor0 = RegInit(0.U(64.W))
  val clearColor1 = RegInit(0.U(64.W))
  val clearDepth = RegInit(0.U(32.W))
  val clearStencil = RegInit(0.U(8.W))
  val samples = RegInit(1.U(4.W))
  val sampleMask = RegInit(0xFF.U(8.W))
  val alphaToCoverage = RegInit(false.B)
  val alphaToOne = RegInit(false.B)
  val resolveBase = RegInit(0.U(c.addrBits.W))
  val resolveBaseV = RegInit(VecInit(Seq.fill(4)(0.U(c.addrBits.W))))
  val resolveEnable = RegInit(false.B)
  val resolveTarget = RegInit(0.U(2.W))
  val latDepthResolveMode = RegInit(0.U(3.W))
  val latStencilResolveMode = RegInit(0.U(3.W))
  val latDepthResolveBase = RegInit(0.U(c.addrBits.W))
  val latStencilResolveBase = RegInit(0.U(c.addrBits.W))
  // G6.3 early-Z mode and its counters.
  val earlyZ = RegInit(false.B)
  val countOut = RegInit(0.U(c.addrBits.W))
  val zTested = RegInit(0.U(32.W))
  val zRejected = RegInit(0.U(32.W))
  val zShaded = RegInit(0.U(32.W))
  val zCycles = RegInit(0.U(32.W))
  // G6.3b depth bounds / clamp / constant bias.
  val depthBoundsEnable = RegInit(false.B)
  val depthBoundsMin = RegInit(0.U(32.W))
  val depthBoundsMax = RegInit(0.U(32.W))
  val depthBias = RegInit(0.S(32.W))
  // G6.3b Hi-Z: one 8x8 tile-min/max level in on-chip memory. The table is
  // rebuilt from the current depth attachment at the start of every eligible
  // early-Z job and never reused across jobs, so a depth-attachment change or
  // a previous draw's depth write cannot leave a stale bound behind.
  val hizEnable = RegInit(false.B)
  // G6.9b occlusion query counter target and per-job sample/fragment count.
  val queryAddr = RegInit(0.U(c.addrBits.W))
  val querySamples = RegInit(0.U(32.W))
  val queryLast = RegInit(0.U(32.W))
  val queryLine = RegInit(0.U(c.dataBits.W))
  val zHzTiles = RegInit(0.U(32.W))
  val zHzTilesRejected = RegInit(0.U(32.W))
  val zHzFragsSkipped = RegInit(0.U(32.W))
  val zHzCycles = RegInit(0.U(32.W))
  val zHzL1Tiles = RegInit(0.U(32.W))
  val zHzL1TilesRejected = RegInit(0.U(32.W))
  val zHzL2Tiles = RegInit(0.U(32.W))
  val zHzL2TilesRejected = RegInit(0.U(32.W))
  val zHzLevels = RegInit(0.U(32.W))
  val hzActive = RegInit(false.B)
  val hzTilesX = RegInit(0.U(16.W))
  val hzTilesY = RegInit(0.U(16.W))
  val hzTileCount = RegInit(0.U(32.W))
  val hzTile = RegInit(0.U(32.W))
  val hzPix = RegInit(0.U(7.W))
  val hzMin = RegInit(0.U(32.W))
  val hzMax = RegInit(0.U(32.W))
  val hzStMin = RegInit(0.U(8.W))
  val hzStMax = RegInit(0.U(8.W))
  val hzLineAddr = RegInit(0.U(c.addrBits.W))
  val hzLine = RegInit(0.U(c.dataBits.W))
  val hzHaveLine = RegInit(false.B)
  val hzStLineAddr = RegInit(0.U(c.addrBits.W))
  val hzStLine = RegInit(0.U(c.dataBits.W))
  val hzHaveStLine = RegInit(false.B)
  val hzWaitStencil = RegInit(false.B)
  // Reduction-level state. The L1/L2 tables are built once after the L0 base
  // scan by reducing the child entries; tile counts are derived from the
  // actual attachment grid clamped to the capacities above.
  val hzTiles1X = RegInit(0.U(16.W))
  val hzTiles1Y = RegInit(0.U(16.W))
  val hzTile1Count = RegInit(0.U(32.W))
  val hzTile1 = RegInit(0.U(32.W))
  val hzTiles2X = RegInit(0.U(16.W))
  val hzTiles2Y = RegInit(0.U(16.W))
  val hzTile2Count = RegInit(0.U(32.W))
  val hzTile2 = RegInit(0.U(32.W))
  val hzChild = RegInit(0.U(2.W))
  val hzRedMin = RegInit(0.U(32.W))
  val hzRedMax = RegInit(0.U(32.W))
  val hzRedStMin = RegInit(0.U(8.W))
  val hzRedStMax = RegInit(0.U(8.W))
  val hzRedInit = RegInit(false.B)
  val hzBaseTile = RegInit(0.U(8.W))
  val hzL1Tile = RegInit(0.U(6.W))
  val hzL2Tile = RegInit(0.U(4.W))
  // 80 bits: {stencil max(8), stencil min(8), depth max(32), depth min(32)}.
  // Stencil min/max are over the masked (`& stencilReadMask`) compare values
  // of every stored sample in the tile. Three one-read/one-write synchronous
  // RAMs keep the bounded 128x128 (256+64+16-tile) pyramid out of the
  // flip-flop/mux budget. The read address is presented two clocks before the
  // data is consumed (one address-register stage plus the synchronous output).
  val hizMem = SyncReadMem(HzTileCapacity, UInt(80.W))
  val hzReadAddr = RegInit(0.U(8.W))
  val hzReadData = hizMem.read(hzReadAddr)
  val hiz1Mem = SyncReadMem(HzL1Capacity, UInt(80.W))
  val hz1ReadAddr = RegInit(0.U(6.W))
  val hz1ReadData = hiz1Mem.read(hz1ReadAddr)
  val hiz2Mem = SyncReadMem(HzL2Capacity, UInt(80.W))
  val hz2ReadAddr = RegInit(0.U(4.W))
  val hz2ReadData = hiz2Mem.read(hz2ReadAddr)
  val hzRejectedMask = RegInit(0.U(HzTileCapacity.W))
  val hzL1RejectedMask = RegInit(0.U(HzL1Capacity.W))
  val hzL2RejectedMask = RegInit(0.U(HzL2Capacity.W))

  val idx = RegInit(0.U(32.W))
  val resolvePix = RegInit(0.U(32.W))

  // Current fragment, decoded from its 64-byte record.
  val fragX = RegInit(0.U(32.W))
  val fragY = RegInit(0.U(32.W))
  val fragDepth = RegInit(0.U(32.W))
  val fragColor = RegInit(0.U(32.W))    // shaded RGBA8 from word 6 (target 0)
  val fragColor1 = RegInit(0.U(32.W))   // MRT target 1 from word 9
  val fragColor2 = RegInit(0.U(32.W))   // MRT target 2 from word 10
  val fragColor3 = RegInit(0.U(32.W))   // MRT target 3 from word 11
  val fragColor64 = RegInit(0.U(64.W))  // shaded RGBA16 from words 7/8
  val fragExtLine = RegInit(0.U(c.dataBits.W)) // extended-source line 1
  val fragLine = RegInit(0.U(c.dataBits.W)) // line 0 for early-Z compaction
  val fragSideLine = RegInit(0.U(c.dataBits.W)) // MSAA line 1 for early-Z compaction
  val fragPass = RegInit(false.B)
  // G6.5: coverage and per-sample depth from the MSAA side record.
  val fragCoverage = RegInit(0.U(8.W))
  val fragSampleDepth = RegInit(VecInit(Seq.fill(8)(0.U(32.W))))
  val samplePass = RegInit(0.U(8.W))
  // G6.5b: per-sample stencil results and dirty mask latched in sTest.
  val sampleStencilNew = RegInit(VecInit(Seq.fill(8)(0.U(8.W))))
  val sampleStencilDirty = RegInit(0.U(8.W))

  // G6.5j opt-in wide profile state and per-job evidence.
  val wideJobEnabled = RegInit(false.B)
  val widePairActive = RegInit(false.B)
  val latWideGroup = RegInit(0.U(2.W))
  val wideJobs = RegInit(0.U(32.W))
  val wideFastJobs = RegInit(0.U(32.W))
  val widePairs = RegInit(0.U(32.W))
  val wideFastFrags = RegInit(0.U(32.W))
  val wideFallbackFrags = RegInit(0.U(32.W))
  val wideHazardPairs = RegInit(0.U(32.W))
  val wideCollisions = RegInit(0.U(32.W))
  val wideColorSkips = RegInit(0.U(32.W))
  // G6.5j.4b opt-in bounded per-fragment atomic colour RMW evidence/state.
  val atomJobs = RegInit(0.U(32.W))
  val atomFastJobs = RegInit(0.U(32.W))
  val atomGroups = RegInit(0.U(32.W))
  val atomFastFrags = RegInit(0.U(32.W))
  val atomSerialFrags = RegInit(0.U(32.W))
  val atomFallbackJobs = RegInit(0.U(32.W))
  val atomFallbackFrags = RegInit(0.U(32.W))
  val atomLineLoads = RegInit(0.U(32.W))
  val atomLineHits = RegInit(0.U(32.W))
  val atomLineWrites = RegInit(0.U(32.W))
  val atomHazardGroups = RegInit(0.U(32.W))
  val atomCollisions = RegInit(0.U(32.W))
  val atomUpdates = RegInit(0.U(32.W))
  val atomMaskSkips = RegInit(0.U(32.W))
  val atomCasOk = RegInit(0.U(32.W))
  val atomCasFail = RegInit(0.U(32.W))
  val atomRejects = RegInit(0.U(32.W))
  val atomActive = RegInit(false.B)
  val atomSerialActive = RegInit(false.B)
  val atomFallbackActive = RegInit(false.B)
  // Batch 13 G6 full-width ROP breadth per-job evidence/state.
  val fullJobs = RegInit(0.U(32.W))
  val fullGroups = RegInit(0.U(32.W))
  val fullFastFrags = RegInit(0.U(32.W))
  val fullFallbackFrags = RegInit(0.U(32.W))
  val fullHazards = RegInit(0.U(32.W))
  val fullCollisions = RegInit(0.U(32.W))
  val fullRejects = RegInit(0.U(32.W))
  val fullJobEnabled = RegInit(false.B)
  val fullOctNormal = RegInit(false.B)
  val fullOctEarly = RegInit(false.B)
  val fullStencilShadowActive = RegInit(false.B)
  val fullPartialActive = RegInit(false.B)
  val fullSkipZeroBase = RegInit(false.B)
  val fullResolveMask = RegInit(0.U(8.W))
  val fullRectY = RegInit(0.U(16.W))
  val fullRectRows = RegInit(0.U(16.W))
  val fullRectXReg = RegInit(0.U(16.W))
  val fullRectWReg = RegInit(0.U(16.W))
  val fullRectActive = RegInit(false.B)
  val full2D = RegInit(false.B)
  val rectCurX = RegInit(0.U(32.W))
  val rectCurY = RegInit(0.U(32.W))
  val fullResolveStart = RegInit(0.U(32.W))
  val fullResolveEnd = RegInit(0.U(32.W))
  val latFullExtBlend = RegInit(false.B)
  val latFullConst = RegInit(0.U(32.W))
  val latFullBlend = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  // Default-profile extended blend configuration: 16-bit RGBA constant
  // halves latched from the widened blendMode/blendMode1 upper words.
  val latExtConst = RegInit(0.U(64.W))
  // Batch 13 oct-lane (8-fragment) 1x normal/early-Z/Hi-Z state.
  val o8FragLine = RegInit(VecInit(Seq.fill(8)(0.U(c.dataBits.W))))
  val o8X = RegInit(VecInit(Seq.fill(8)(0.U(32.W))))
  val o8Y = RegInit(VecInit(Seq.fill(8)(0.U(32.W))))
  val o8Depth = RegInit(VecInit(Seq.fill(8)(0.U(32.W))))
  val o8Color = RegInit(VecInit(Seq.fill(8)(0.U(32.W))))
  val o8Color64 = RegInit(VecInit(Seq.fill(8)(0.U(64.W))))
  val o8Pass = RegInit(VecInit(Seq.fill(8)(false.B)))
  val o8HzReject = RegInit(VecInit(Seq.fill(8)(false.B)))
  val o8DData = RegInit(VecInit(Seq.fill(8)(0.U(c.dataBits.W))))
  val o8DStrb = RegInit(VecInit(Seq.fill(8)(0.U(64.W))))
  val o8DDirty = RegInit(VecInit(Seq.fill(8)(false.B)))
  val o8SData = RegInit(VecInit(Seq.fill(8)(0.U(c.dataBits.W))))
  val o8SStrb = RegInit(VecInit(Seq.fill(8)(0.U(64.W))))
  val o8SDirty = RegInit(VecInit(Seq.fill(8)(false.B)))
  val o8CData = RegInit(VecInit(Seq.fill(8)(0.U(c.dataBits.W))))
  val o8CStrb = RegInit(VecInit(Seq.fill(8)(0.U(64.W))))
  val o8CDirty = RegInit(VecInit(Seq.fill(8)(false.B)))
  val o8RecIdx = RegInit(0.U(4.W))
  val o8Step = RegInit(0.U(6.W))
  val o8HzIdx = RegInit(0.U(4.W))
  val o8LoadStep = RegInit(0.U(5.W))
  val o8OutIdx = RegInit(0.U(4.W))
  val aRecIdx = RegInit(0.U(2.W))
  val aStep = RegInit(0.U(3.W))
  val aX = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val aY = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val aSrc = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val aCmp = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val aSrc64 = RegInit(VecInit(Seq.fill(4)(0.U(64.W))))
  val aCmp64 = RegInit(VecInit(Seq.fill(4)(0.U(64.W))))
  val aLineData = RegInit(VecInit(Seq.fill(4)(0.U(c.dataBits.W))))
  val aStrb = RegInit(VecInit(Seq.fill(4)(0.U(64.W))))
  val aDirty = RegInit(VecInit(Seq.fill(4)(false.B)))
  // G6.5j continuation quad (wideGroup=1) per-job counters and lane state.
  val wide2FastJobs = RegInit(0.U(32.W))
  val wide2Quads = RegInit(0.U(32.W))
  val wide2FastFrags = RegInit(0.U(32.W))
  val wide2FallbackFrags = RegInit(0.U(32.W))
  val wide2HazardQuads = RegInit(0.U(32.W))
  val wide2Collisions = RegInit(0.U(32.W))
  // G6.5j.3 opt-in bounded wide early-Z pairing state and evidence.
  val wide3Selected = RegInit(false.B)
  val wide3Jobs = RegInit(0.U(32.W))
  val wide3FastJobs = RegInit(0.U(32.W))
  val wide3Groups = RegInit(0.U(32.W))
  val wide3FastFrags = RegInit(0.U(32.W))
  val wide3PassedFrags = RegInit(0.U(32.W))
  val wide3FallbackFrags = RegInit(0.U(32.W))
  val wide3HazardGroups = RegInit(0.U(32.W))
  val wide3Collisions = RegInit(0.U(32.W))
  // G6.5j.4a opt-in bounded wide 4x MSAA early-Z/Hi-Z group state/evidence.
  val wide4Selected = RegInit(false.B)
  val wide4Eligible = RegInit(false.B)
  val wide4GroupStart = RegInit(false.B)
  val wide4Lanes = RegInit(2.U(3.W))
  // G6.5j.4c opt-in bounded wide 8x MSAA normal-fragment group state.
  val wide8GroupStart = RegInit(false.B)
  val wide8Lanes = RegInit(2.U(4.W))
  val m8FullCounters = RegInit(false.B)
  val m8FragLine = RegInit(VecInit(Seq.fill(8)(0.U(c.dataBits.W))))
  val m8SideLine = RegInit(VecInit(Seq.fill(8)(0.U(c.dataBits.W))))
  val m8Cov = RegInit(VecInit(Seq.fill(8)(0.U(8.W))))
  val m8Pass = RegInit(VecInit(Seq.fill(8)(false.B)))
  val m8SamplePass = RegInit(VecInit(Seq.fill(8)(0.U(8.W))))
  val m8DData = RegInit(VecInit(Seq.fill(8)(0.U(c.dataBits.W))))
  val m8DStrb = RegInit(VecInit(Seq.fill(8)(0.U(64.W))))
  val m8DDirty = RegInit(VecInit(Seq.fill(8)(false.B)))
  val m8SData = RegInit(VecInit(Seq.fill(8)(0.U(c.dataBits.W))))
  val m8SStrb = RegInit(VecInit(Seq.fill(8)(0.U(64.W))))
  val m8SDirty = RegInit(VecInit(Seq.fill(8)(false.B)))
  val m8CData = RegInit(VecInit(Seq.fill(8)(0.U(c.dataBits.W))))
  val m8CStrb = RegInit(VecInit(Seq.fill(8)(0.U(64.W))))
  val m8CDirty = RegInit(VecInit(Seq.fill(8)(false.B)))
  val m8RecIdx = RegInit(0.U(4.W))
  val m8Target = RegInit(0.U(2.W))
  val m8Side = RegInit(false.B)
  val m8LoadStep = RegInit(0.U(5.W))
  val m8LaneIdx = RegInit(0.U(4.W))
  val m8Step = RegInit(0.U(6.W))
  val wide4Jobs = RegInit(0.U(32.W))
  val wide4FastJobs = RegInit(0.U(32.W))
  val wide4Groups = RegInit(0.U(32.W))
  val wide4FastFrags = RegInit(0.U(32.W))
  val wide4PassedFrags = RegInit(0.U(32.W))
  val wide4RejectedFrags = RegInit(0.U(32.W))
  val wide4FallbackFrags = RegInit(0.U(32.W))
  val wide4HazardGroups = RegInit(0.U(32.W))
  val wide4Collisions = RegInit(0.U(32.W))
  val wide4HzSkips = RegInit(0.U(32.W))
  val w4FragLine = RegInit(VecInit(Seq.fill(4)(0.U(c.dataBits.W))))
  val w4SideLine = RegInit(VecInit(Seq.fill(4)(0.U(c.dataBits.W))))
  val w4DepthData = RegInit(VecInit(Seq.fill(4)(0.U(c.dataBits.W))))
  val w4StencilData = RegInit(VecInit(Seq.fill(4)(0.U(c.dataBits.W))))
  val w4ZeroCov = RegInit(VecInit(Seq.fill(4)(false.B)))
  val w4HzReject = RegInit(VecInit(Seq.fill(4)(false.B)))
  val w4Pass = RegInit(VecInit(Seq.fill(4)(false.B)))
  val w4RecIdx = RegInit(0.U(3.W))
  val w4Side = RegInit(false.B)
  val w4LoadStep = RegInit(0.U(4.W))
  val w4HzIdx = RegInit(0.U(3.W))
  val w4OutIdx = RegInit(0.U(3.W))
  val w4OutSide = RegInit(false.B)
  val eLanes = RegInit(2.U(3.W))
  val eRecIdx = RegInit(0.U(2.W))
  val eOutIdx = RegInit(0.U(3.W))
  val eStep = RegInit(0.U(4.W))
  val eLine = RegInit(VecInit(Seq.fill(4)(0.U(c.dataBits.W))))
  val ePass = RegInit(VecInit(Seq.fill(4)(false.B)))
  val qRecIdx = RegInit(0.U(2.W))
  val qStep = RegInit(0.U(5.W))
  val qX = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val qY = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val qDepth = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val qColor = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val qColor64 = RegInit(VecInit(Seq.fill(4)(0.U(64.W))))
  val qPass = RegInit(VecInit(Seq.fill(4)(false.B)))
  val qdData = RegInit(VecInit(Seq.fill(4)(0.U(c.dataBits.W))))
  val qdStrb = RegInit(VecInit(Seq.fill(4)(0.U(64.W))))
  val qdDirty = RegInit(VecInit(Seq.fill(4)(false.B)))
  val qsData = RegInit(VecInit(Seq.fill(4)(0.U(c.dataBits.W))))
  val qsStrb = RegInit(VecInit(Seq.fill(4)(0.U(64.W))))
  val qsDirty = RegInit(VecInit(Seq.fill(4)(false.B)))
  val qcData = RegInit(VecInit(Seq.fill(4)(0.U(c.dataBits.W))))
  val qcStrb = RegInit(VecInit(Seq.fill(4)(0.U(64.W))))
  val qcDirty = RegInit(VecInit(Seq.fill(4)(false.B)))
  // Two fragment lanes and their pair-local read/modify/write line buffers.
  // Slot 0 holds lane 0's line and slot 1 holds lane 1's line when it owns a
  // distinct line; same-line lane 1 updates slot 0 in order. The pair writes
  // each dirty line once with the union of the lanes' byte strobes.
  val wLine0 = RegInit(0.U(c.dataBits.W))
  val wLine1 = RegInit(0.U(c.dataBits.W))
  val wX0 = RegInit(0.U(32.W))
  val wY0 = RegInit(0.U(32.W))
  val wDepth0 = RegInit(0.U(32.W))
  val wColor0 = RegInit(0.U(32.W))
  val wColor64_0 = RegInit(0.U(64.W))
  val wX1 = RegInit(0.U(32.W))
  val wY1 = RegInit(0.U(32.W))
  val wDepth1 = RegInit(0.U(32.W))
  val wColor1 = RegInit(0.U(32.W))
  val wColor64_1 = RegInit(0.U(64.W))
  val wPass0 = RegInit(false.B)
  val wPass1 = RegInit(false.B)
  val wStep = RegInit(0.U(4.W))
  val wdData0 = RegInit(0.U(c.dataBits.W))
  val wdData1 = RegInit(0.U(c.dataBits.W))
  val wdStrb0 = RegInit(0.U(64.W))
  val wdStrb1 = RegInit(0.U(64.W))
  val wdDirty0 = RegInit(false.B)
  val wdDirty1 = RegInit(false.B)
  val wsData0 = RegInit(0.U(c.dataBits.W))
  val wsData1 = RegInit(0.U(c.dataBits.W))
  val wsStrb0 = RegInit(0.U(64.W))
  val wsStrb1 = RegInit(0.U(64.W))
  val wsDirty0 = RegInit(false.B)
  val wsDirty1 = RegInit(false.B)
  val wcData0 = RegInit(0.U(c.dataBits.W))
  val wcData1 = RegInit(0.U(c.dataBits.W))
  val wcStrb0 = RegInit(0.U(64.W))
  val wcStrb1 = RegInit(0.U(64.W))
  val wcDirty0 = RegInit(false.B)
  val wcDirty1 = RegInit(false.B)

  val colorLine = RegInit(0.U(c.dataBits.W))
  val extLine1 = RegInit(0.U(c.dataBits.W))
  val extWork0 = RegInit(0.U(c.dataBits.W))
  val extWork1 = RegInit(0.U(c.dataBits.W))
  val extStrb0 = RegInit(0.U(64.W))
  val extStrb1 = RegInit(0.U(64.W))
  val extSampleIdx = RegInit(0.U(4.W))
  // Sequential one-channel float-blend datapath (4 cycles per 1x sample) so
  // only one binary32 multiply/add/factor network is instantiated.
  val floatFmt = RegInit(0.U(6.W))
  val floatOldPix = RegInit(0.U(128.W))
  val floatAcc = RegInit(0.U(128.W))
  val floatSrcW = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val floatMask = RegInit(0.U(4.W))
  val floatWord = RegInit(0.U(32.W))
  val floatLineData = RegInit(0.U(c.dataBits.W))
  val floatLineSel = RegInit(false.B)
  val floatLineOff = RegInit(0.U(6.W))
  val floatBpp = RegInit(0.U(32.W))
  val floatActive = RegInit(false.B)
  val floatCh = RegInit(0.U(2.W))
  val resolveLine1 = RegInit(0.U(c.dataBits.W))
  val depthLine = RegInit(0.U(c.dataBits.W))
  val stencilLine = RegInit(0.U(c.dataBits.W))

  // Auxiliary read sequencing: 0 = depth line, 1 = stencil line.
  val auxPhase = RegInit(0.U(1.W))
  // Stencil/depth decision latched from sTest.
  val stencilOld = RegInit(0.U(8.W))
  val stencilNew = RegInit(0.U(8.W))
  val stencilDirty = RegInit(false.B)
  val depthDirty = RegInit(false.B)

  // Fast clear sequencer.
  val clrPhase = RegInit(0.U(3.W))
  val clrBase = RegInit(0.U(c.addrBits.W))
  val clrBytes = RegInit(0.U(32.W))
  val clrAddr = RegInit(0.U(c.addrBits.W))
  val clrEnd = RegInit(0.U(c.addrBits.W))
  val clrNpix = RegInit(0.U(32.W))
  val clrMask = RegInit(0.U(3.W))
  val clrColor0 = RegInit(0.U(64.W))
  val clrColor1 = RegInit(0.U(64.W))
  val clrDepth = RegInit(0.U(32.W))
  val clrStencil = RegInit(0.U(8.W))
  val clr2D = RegInit(false.B)
  val clrRow = RegInit(0.U(16.W))
  val clrRows = RegInit(0.U(16.W))

  io.busy := busy
  io.done := done
  io.passed := passed
  io.fault := fault
  io.cleared := cleared
  io.clearLines := clearLines
  io.cycles := cycles
  io.zTested := zTested
  io.zRejected := zRejected
  io.zShaded := zShaded
  io.zCycles := zCycles
  io.zHzTiles := zHzTiles
  io.zHzTilesRejected := zHzTilesRejected
  io.zHzFragsSkipped := zHzFragsSkipped
  io.zHzCycles := zHzCycles
  io.zHzL1Tiles := zHzL1Tiles
  io.zHzL1TilesRejected := zHzL1TilesRejected
  io.zHzL2Tiles := zHzL2Tiles
  io.zHzL2TilesRejected := zHzL2TilesRejected
  io.zHzLevels := zHzLevels
  io.queryLast := queryLast
  io.wideJobs := wideJobs
  io.wideFastJobs := wideFastJobs
  io.widePairs := widePairs
  io.wideFastFrags := wideFastFrags
  io.wideFallbackFrags := wideFallbackFrags
  io.wideHazardPairs := wideHazardPairs
  io.wideCollisions := wideCollisions
  io.wideColorSkips := wideColorSkips
  io.wide2FastJobs := wide2FastJobs
  io.wide2Quads := wide2Quads
  io.wide2FastFrags := wide2FastFrags
  io.wide2FallbackFrags := wide2FallbackFrags
  io.wide2HazardQuads := wide2HazardQuads
  io.wide2Collisions := wide2Collisions
  io.wide3Jobs := wide3Jobs
  io.wide3FastJobs := wide3FastJobs
  io.wide3Groups := wide3Groups
  io.wide3FastFrags := wide3FastFrags
  io.wide3PassedFrags := wide3PassedFrags
  io.wide3FallbackFrags := wide3FallbackFrags
  io.wide3HazardGroups := wide3HazardGroups
  io.wide3Collisions := wide3Collisions
  if (c.ropWide) {
    io.wide4Jobs.get := wide4Jobs
    io.wide4FastJobs.get := wide4FastJobs
    io.wide4Groups.get := wide4Groups
    io.wide4FastFrags.get := wide4FastFrags
    io.wide4PassedFrags.get := wide4PassedFrags
    io.wide4RejectedFrags.get := wide4RejectedFrags
    io.wide4FallbackFrags.get := wide4FallbackFrags
    io.wide4HazardGroups.get := wide4HazardGroups
    io.wide4Collisions.get := wide4Collisions
    io.wide4HzSkips.get := wide4HzSkips
  }
  if (c.ropWide) {
    io.fullJobs.get := fullJobs
    io.fullGroups.get := fullGroups
    io.fullFastFrags.get := fullFastFrags
    io.fullFallbackFrags.get := fullFallbackFrags
    io.fullHazards.get := fullHazards
    io.fullCollisions.get := fullCollisions
    io.fullRejects.get := fullRejects
  }
  if (c.ropAtom) {
    io.atomJobs.get := atomJobs
    io.atomFastJobs.get := atomFastJobs
    io.atomGroups.get := atomGroups
    io.atomFastFrags.get := atomFastFrags
    io.atomSerialFrags.get := atomSerialFrags
    io.atomFallbackJobs.get := atomFallbackJobs
    io.atomFallbackFrags.get := atomFallbackFrags
    io.atomLineLoads.get := atomLineLoads
    io.atomLineHits.get := atomLineHits
    io.atomLineWrites.get := atomLineWrites
    io.atomHazardGroups.get := atomHazardGroups
    io.atomCollisions.get := atomCollisions
    io.atomUpdates.get := atomUpdates
    io.atomMaskSkips.get := atomMaskSkips
    io.atomCasOk.get := atomCasOk
    io.atomCasFail.get := atomCasFail
    io.atomRejects.get := atomRejects
  }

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

  /** Replace two adjacent words of a 512-bit line. */
  def replaceWordPair(line: UInt, widx: UInt, w0: UInt, w1: UInt): UInt = {
    val words = Wire(Vec(16, UInt(32.W)))
    for (i <- 0 until 16) { words(i) := wordOf(line, i) }
    for (i <- 0 until 16) {
      when(widx === i.U) { words(i) := w0; words((i + 1) % 16) := w1 }
    }
    words.asUInt
  }

  /** Read one byte of a 512-bit line. */
  def readByte(line: UInt, bidx: UInt): UInt =
    (line >> (bidx << 3))(7, 0)

  /** Replace one byte of a 512-bit line. */
  def replaceByte(line: UInt, bidx: UInt, b: UInt): UInt = {
    val bytes = Wire(Vec(64, UInt(8.W)))
    for (i <- 0 until 64) { bytes(i) := line(8 * i + 7, 8 * i) }
    for (i <- 0 until 64) { when(bidx === i.U) { bytes(i) := b } }
    bytes.asUInt
  }

  // Exact IEC 61966-2-1 sRGB EOTF, 8-bit code -> 16-bit linear.
  val SrgbDecode16: Seq[Int] = Seq(
    0, 20, 40, 60, 80, 99, 119, 139, 159, 179, 199, 219,
    241, 264, 288, 313, 340, 367, 396, 427, 458, 491, 526, 562,
    599, 637, 677, 718, 761, 805, 851, 898, 947, 997, 1048, 1101,
    1156, 1212, 1270, 1330, 1391, 1453, 1517, 1583, 1651, 1720, 1790, 1863,
    1937, 2013, 2090, 2170, 2250, 2333, 2418, 2504, 2592, 2681, 2773, 2866,
    2961, 3058, 3157, 3258, 3360, 3464, 3570, 3678, 3788, 3900, 4014, 4129,
    4247, 4366, 4488, 4611, 4736, 4864, 4993, 5124, 5257, 5392, 5530, 5669,
    5810, 5953, 6099, 6246, 6395, 6547, 6700, 6856, 7014, 7174, 7335, 7500,
    7666, 7834, 8004, 8177, 8352, 8528, 8708, 8889, 9072, 9258, 9445, 9635,
    9828, 10022, 10219, 10417, 10619, 10822, 11028, 11235, 11446, 11658, 11873, 12090,
    12309, 12530, 12754, 12980, 13209, 13440, 13673, 13909, 14146, 14387, 14629, 14874,
    15122, 15371, 15623, 15878, 16135, 16394, 16656, 16920, 17187, 17456, 17727, 18001,
    18277, 18556, 18837, 19121, 19407, 19696, 19987, 20281, 20577, 20876, 21177, 21481,
    21787, 22096, 22407, 22721, 23038, 23357, 23678, 24002, 24329, 24658, 24990, 25325,
    25662, 26001, 26344, 26688, 27036, 27386, 27739, 28094, 28452, 28813, 29176, 29542,
    29911, 30282, 30656, 31033, 31412, 31794, 32179, 32567, 32957, 33350, 33745, 34143,
    34544, 34948, 35355, 35764, 36176, 36591, 37008, 37429, 37852, 38278, 38706, 39138,
    39572, 40009, 40449, 40891, 41337, 41785, 42236, 42690, 43147, 43606, 44069, 44534,
    45002, 45473, 45947, 46423, 46903, 47385, 47871, 48359, 48850, 49344, 49841, 50341,
    50844, 51349, 51858, 52369, 52884, 53401, 53921, 54445, 54971, 55500, 56032, 56567,
    57105, 57646, 58190, 58737, 59287, 59840, 60396, 60955, 61517, 62082, 62650, 63221,
    63795, 64372, 64952, 65535
  )
  val srgbDecode = VecInit(SrgbDecode16.map(_.U(16.W)))

  /** Nearest 8-bit sRGB encoding of a 16-bit linear value.
    *
    * `cnt` is the number of decode entries strictly below `lin` (the decode
    * table is monotonic), so the two candidates are `cnt-1` and `cnt`. Ties go
    * to the upper code value, matching the Python reference.
    */
  def srgbEncode(lin: UInt): UInt = {
    val cmp = VecInit(Seq.tabulate(256)(i => srgbDecode(i) < lin)).asUInt
    val cnt = PopCount(cmp) // 0..256
    val idx = Mux(cnt >= 256.U, 255.U, cnt)(7, 0)
    val upper = srgbDecode(idx)
    val lower = srgbDecode(Mux(idx === 0.U, 0.U, idx - 1.U))
    val useUpper = (idx === 0.U) || ((upper - lin) <= (lin - lower))
    Mux(useUpper, idx, Mux(idx === 0.U, 0.U, idx - 1.U))
  }

  // Per-format storage geometry shared by the colour read/write/clear paths.
  // The legacy codes keep their original layouts; codes 8..33 add the
  // Vulkan 1.1 mandatory colour-attachment formats (packed UNORM, UINT/SINT,
  // narrow R16/R32, RGBA16F and RGBA32 UINT/SINT) through one generic path.
  def colorFormatBytes(fmt: UInt): UInt =
    MuxLookup(fmt, 4.U(32.W))(Seq(
      3.U -> 8.U(32.W), 4.U -> 16.U(32.W),
      5.U -> 1.U(32.W), 6.U -> 2.U(32.W),
      8.U -> 2.U(32.W), 9.U -> 2.U(32.W),
      10.U -> 1.U(32.W), 11.U -> 1.U(32.W),
      12.U -> 2.U(32.W), 13.U -> 2.U(32.W),
      14.U -> 4.U(32.W), 15.U -> 4.U(32.W), 16.U -> 4.U(32.W),
      17.U -> 2.U(32.W), 18.U -> 2.U(32.W), 19.U -> 2.U(32.W),
      20.U -> 4.U(32.W), 21.U -> 4.U(32.W), 22.U -> 4.U(32.W),
      23.U -> 8.U(32.W), 24.U -> 8.U(32.W), 25.U -> 8.U(32.W),
      26.U -> 4.U(32.W), 27.U -> 4.U(32.W), 28.U -> 4.U(32.W),
      29.U -> 8.U(32.W), 30.U -> 8.U(32.W), 31.U -> 8.U(32.W),
      32.U -> 16.U(32.W), 33.U -> 16.U(32.W)))
  def colorFormatPresentMask(fmt: UInt): UInt =
    MuxLookup(fmt, 0xF.U(4.W))(Seq(
      5.U -> 1.U(4.W), 6.U -> 3.U(4.W), 8.U -> 7.U(4.W),
      10.U -> 1.U(4.W), 11.U -> 1.U(4.W),
      12.U -> 3.U(4.W), 13.U -> 3.U(4.W),
      17.U -> 1.U(4.W), 18.U -> 1.U(4.W), 19.U -> 1.U(4.W),
      20.U -> 3.U(4.W), 21.U -> 3.U(4.W), 22.U -> 3.U(4.W),
      26.U -> 1.U(4.W), 27.U -> 1.U(4.W), 28.U -> 1.U(4.W),
      29.U -> 3.U(4.W), 30.U -> 3.U(4.W), 31.U -> 3.U(4.W)))
  def isNarrowColorFormat(fmt: UInt): Bool =
    (fmt === 5.U) || (fmt === 6.U)
  // Extended colour formats routed through the generic serial path: legacy
  // RGBA32F (code 4) plus the 1.1 mandatory formats 8..33.
  def isExtColorFormat(fmt: UInt): Bool =
    (fmt === 4.U) || (fmt === 5.U) || (fmt === 6.U) ||
      ((fmt >= 8.U) && (fmt <= 33.U))
  def isValidColorFormat(fmt: UInt): Bool =
    (fmt <= 6.U && fmt =/= 7.U) || ((fmt >= 8.U) && (fmt <= 33.U))
  def fmtIsExtUnorm(fmt: UInt): Bool =
    (fmt === 5.U) || (fmt === 6.U) || (fmt === 8.U) || (fmt === 9.U)
  def fmtIsExtBlendable(fmt: UInt): Bool = fmtIsExtUnorm(fmt)
  // Float colour formats (RGBA32F code 4 plus the five SFLOAT targets).
  def fmtIsExtFloat(fmt: UInt): Bool =
    (fmt === 4.U) || (fmt === 19.U) || (fmt === 22.U) ||
      (fmt === 25.U) || (fmt === 28.U) || (fmt === 31.U)
  // True when a blend word selects the floating-point blend path: a legacy
  // mode 1..8, or a marked extended blend word (bit31 set, logic bit30 clear).
  def floatBlendWordActive(w: UInt): Bool =
    Mux(w(31), !w(30),
      (w(3, 0) >= 1.U) && (w(3, 0) <= 8.U))
  // Per-target float blend and wide-MRT predicates used to select the
  // 128-byte (two-line) fragment record. Line 1 carries 4 x 16-byte source
  // slots so any of the 1..4 targets can carry a 8/16-byte or raw float
  // source. MSAA (4x/8x) keeps its existing 128-byte record layout and
  // rejects these combinations loudly in validation.
  def calcAnyFloatBlend(cnt: UInt, fv: Seq[UInt], bw: Seq[UInt]): Bool =
    (0 until 4).map { t =>
      (cnt > t.U) && fmtIsExtFloat(fv(t)) &&
        floatBlendWordActive(bw(t))
    }.reduce(_ || _)
  def calcAnyWideMrt(cnt: UInt, fv: Seq[UInt]): Bool =
    (1 until 4).map { t =>
      (cnt > t.U) && (colorFormatBytes(fv(t)) > 4.U)
    }.reduce(_ || _)
  def fmtIsExt8or16(fmt: UInt): Bool =
    (colorFormatBytes(fmt) === 8.U(32.W)) ||
      (colorFormatBytes(fmt) === 16.U(32.W))
  // Per-format base alignment mask (bpp - 1 when bpp is a power of two).
  def colorAlignMask(fmt: UInt): UInt =
    Mux(colorFormatBytes(fmt) === 16.U(32.W), 15.U(7.W),
      Mux(colorFormatBytes(fmt) === 8.U(32.W), 7.U(7.W),
        Mux(colorFormatBytes(fmt) === 4.U(32.W), 3.U(7.W),
          Mux(colorFormatBytes(fmt) === 2.U(32.W), 1.U(7.W), 0.U(7.W)))))
  // Alpha-to-coverage / alpha-to-one source-alpha lookup. The generic UNORM
  // formats stage the shader alpha byte at word6[31:24]; raw float/integer
  // formats reject alpha-to-* in validation.
  val extAlpha8: UInt = fragColor(31, 24)

  val msaa4 = samples === 4.U
  val msaa8 = samples === 8.U
  val msaa = msaa4 || msaa8
  val depthFmtD16 = depthFormat === 3.U
  val depthFmtX8 = depthFormat === 4.U
  val depthFmtS8 = depthFormat === 5.U
  // stencil byte storage is packed in the depth word (D24S8) or a separate
  // u8/pixel array (D32+S8, S8-only).
  val sepStencilFmt = depthFormat === 2.U || depthFmtS8
  val depthAspectFmt = !depthFmtS8
  // Number of samples per pixel for the active MSAA mode (4 or 8).
  val sampleCount: UInt = Mux(msaa8, 8.U(4.W), 4.U(4.W))
  // G6.5h alpha-to-coverage: sample s (0-based, lowest ids first) survives iff
  // alpha * N >= (s + 1) * alphaMax on the source alpha field of target 0 in
  // its storage format. alpha = 0 drops every sample, alpha = 1 keeps all N;
  // integer arithmetic makes the threshold deterministic across host/RTL.
  val alphaField: UInt = Mux(colorFormat === 3.U, fragColor64(63, 48),
    Mux(colorFormat === 1.U, fragColor(31, 30).pad(16),
        fragColor(31, 24).pad(16)))
  val alphaMax: UInt = Mux(colorFormat === 3.U, 65535.U(16.W),
    Mux(colorFormat === 1.U, 3.U(16.W), 255.U(16.W)))
  val alphaScaled: UInt =
    (alphaField.pad(32) * sampleCount.pad(32))(31, 0)
  val a2cMask: UInt = VecInit((0 until 8).map { s =>
    val threshold = ((s + 1).U(32.W) * alphaMax.pad(32))(31, 0)
    (s.U(4.W) < sampleCount) && (alphaScaled >= threshold)
  }).asUInt
  val fullCoverageMask: UInt =
    Mux(msaa8, 0xFF.U(8.W), Mux(msaa4, 0x0F.U(8.W), 0x01.U(8.W)))
  val fragCoverageEff: UInt =
    fragCoverage & Mux(alphaToCoverage, a2cMask, fullCoverageMask)
  // Extended-source (line 1) mode: 1x float blending or any secondary
  // 8/16-byte MRT target uses a 128-byte fragment record (line 0 = legacy
  // 64-byte record, line 1 = 4 x 16-byte per-target source slots).
  val latFv = (0 until 4).map(i => colorFormatV(i))
  val latBw = (0 until 4).map(i => blendModeV(i))
  val latAnyFloatBlend = calcAnyFloatBlend(colorCount, latFv, latBw)
  val latAnyWideMrt = calcAnyWideMrt(colorCount, latFv)
  val extSrcMode = !msaa && (latAnyFloatBlend || latAnyWideMrt)
  val strideShift = Mux(msaa || extSrcMode, 7.U, 6.U)
  val fragAddr = fragBase + (idx << strideShift)
  val fragExtAddr = fragAddr + 64.U

  val pixel = (fragY * width.pad(32) + fragX)(31, 0)
  // Current colour attachment (the batched job advances colorIdx after each
  // target's read/modify/write). MSAA batches the same 1..4 targets.
  val curColorBase = colorBaseV(colorIdx)
  val curResolveColorBase = colorBaseV(resolveTarget)
  val curResolveBase = resolveBaseV(resolveTarget)
  val resolveFmt = colorFormatV(resolveTarget)
  val resolveBpp = colorFormatBytes(resolveFmt)
  val resolvePixelBytes =
    Mux(msaa, sampleCount.pad(32) * resolveBpp, resolveBpp)
  val resolveNeedSecond =
    (resolveFmt === 4.U) && (resolvePixelBytes > 64.U)
  val resolveColorAddr = curResolveColorBase +
    (resolvePix.pad(c.addrBits) * resolvePixelBytes.pad(c.addrBits))(c.addrBits - 1, 0)
  val curColorFormat = colorFormatV(colorIdx)
  val curSrcColor = Mux(colorIdx === 0.U, fragColor,
    Mux(colorIdx === 1.U, fragColor1,
        Mux(colorIdx === 2.U, fragColor2, fragColor3)))
  // Bytes per sample for the active colour format: 16 for RGBA32F, 8 for
  // RGBA16, 4 otherwise. MSAA stores N samples contiguously per pixel, so
  // RGBA16/RGBA32F are N*8/N*16 bytes/pixel (RGBA32F MSAA is bounded 4x).
  val curColorBpp = colorFormatBytes(curColorFormat)
  val colorPixelBytes = Mux(msaa, sampleCount.pad(32) * curColorBpp, curColorBpp)
  val curExtNeedSecond = isExtColorFormat(curColorFormat) &&
    (colorPixelBytes > 64.U)
  val pixelColorOff =
    (pixel.pad(c.addrBits) * colorPixelBytes.pad(c.addrBits))(c.addrBits - 1, 0)
  val pixelOff: UInt =
    Mux(depthFmtD16, (pixel << 1),
        Mux(msaa8, (pixel << 5),
            Mux(msaa4, (pixel << 4), (pixel << 2)))).pad(c.addrBits)
  val colorAddr = curColorBase + pixelColorOff
  val depthAddr = depthBase + pixelOff
  // D32 + separate stencil stores one byte per sample (N bytes/pixel at
  // 4x/8x), matching the per-sample depth array convention.
  val stencilPixelOff: UInt =
    Mux(msaa8, (pixel << 3).pad(c.addrBits),
      Mux(msaa4, (pixel << 2).pad(c.addrBits), pixel.pad(c.addrBits)))
  val stencilAddr = stencilBase + stencilPixelOff
  val colorLineAddr = alignDown64(colorAddr)
  val depthLineAddr = alignDown64(depthAddr)
  val stencilLineAddr = alignDown64(stencilAddr)
  val colorWordIdx = colorAddr(5, 2)
  val depthWordIdx = depthAddr(5, 2)
  val stencilByteIdx = stencilAddr(5, 0)
  // Decode a 32-bit depth word from a 64-byte line at the byte address of a
  // pixel/sample. D16 packs two little-endian u16 values per word.
  def depthValueFromWord(word: UInt, byteAddr: UInt): UInt =
    Mux(depthFmtD16,
        Mux(byteAddr(1), word(31, 16), word(15, 0)).pad(32),
        Mux(depthFormat === 2.U, word, word(23, 0).pad(32)))

  // ------------------------------------------------ wide pair helpers (G6.5j)
  def wLanePixel(x: UInt, y: UInt): UInt =
    (y.pad(32) * width.pad(32) + x.pad(32))(31, 0)
  def wLaneColorAddr(x: UInt, y: UInt): UInt = {
    val p = wLanePixel(x, y)
    val fmt = colorFormatV(0)
    val bpp = Mux(fmt === 3.U, 8.U(32.W), 4.U(32.W))
    val off = (p.pad(c.addrBits) * bpp.pad(c.addrBits))(c.addrBits - 1, 0)
    colorBaseV(0) + off
  }
  def wLaneDepthAddr(x: UInt, y: UInt): UInt = {
    val p = wLanePixel(x, y)
    depthBase + (p << 2).pad(c.addrBits)
  }
  def wLaneStencilAddr(x: UInt, y: UInt): UInt =
    stencilBase + wLanePixel(x, y).pad(c.addrBits)

  val wPixel0 = wLanePixel(wX0, wY0)
  val wPixel1 = wLanePixel(wX1, wY1)
  val wColorAddr0 = wLaneColorAddr(wX0, wY0)
  val wColorAddr1 = wLaneColorAddr(wX1, wY1)
  val wDepthAddr0 = wLaneDepthAddr(wX0, wY0)
  val wDepthAddr1 = wLaneDepthAddr(wX1, wY1)
  val wStencilAddr0 = wLaneStencilAddr(wX0, wY0)
  val wStencilAddr1 = wLaneStencilAddr(wX1, wY1)
  val wColorLine0 = alignDown64(wColorAddr0)
  val wColorLine1 = alignDown64(wColorAddr1)
  val wDepthLine0 = alignDown64(wDepthAddr0)
  val wDepthLine1 = alignDown64(wDepthAddr1)
  val wStencilLine0 = alignDown64(wStencilAddr0)
  val wStencilLine1 = alignDown64(wStencilAddr1)
  val wColorWordIdx0 = wColorAddr0(5, 2)
  val wColorWordIdx1 = wColorAddr1(5, 2)
  val wDepthWordIdx0 = wDepthAddr0(5, 2)
  val wDepthWordIdx1 = wDepthAddr1(5, 2)
  val wStencilByteIdx0 = wStencilAddr0(5, 0)
  val wStencilByteIdx1 = wStencilAddr1(5, 0)
  val wSameDepthLine = wDepthLine0 === wDepthLine1
  val wSameStencilLine = wStencilLine0 === wStencilLine1
  val wSameColorLine = wColorLine0 === wColorLine1
  val wNeedDepthLine = depthEnable || (stencilEnable && depthFormat === 1.U)
  val wNeedSepStencil = stencilEnable && depthFormat === 2.U

  // ------------------------------------- quad address/hazard helpers (G6.5j)
  def qColorAddrOf(k: Int): UInt = wLaneColorAddr(qX(k), qY(k))
  def qDepthAddrOf(k: Int): UInt = wLaneDepthAddr(qX(k), qY(k))
  def qStencilAddrOf(k: Int): UInt = wLaneStencilAddr(qX(k), qY(k))
  val qPixel = VecInit((0 until 4).map(k => wLanePixel(qX(k), qY(k))))
  val qColorLine = VecInit((0 until 4).map(k => alignDown64(qColorAddrOf(k))))
  val qDepthLine = VecInit((0 until 4).map(k => alignDown64(qDepthAddrOf(k))))
  val qStencilLine = VecInit((0 until 4).map(k => alignDown64(qStencilAddrOf(k))))
  val qColorWordIdx = VecInit((0 until 4).map(k => qColorAddrOf(k)(5, 2)))
  val qDepthWordIdx = VecInit((0 until 4).map(k => qDepthAddrOf(k)(5, 2)))
  val qStencilByteIdx = VecInit((0 until 4).map(k => qStencilAddrOf(k)(5, 0)))
  def qSameDepth(k: Int, j: Int): Bool = qDepthLine(k) === qDepthLine(j)
  def qSameStencil(k: Int, j: Int): Bool = qStencilLine(k) === qStencilLine(j)
  def qSameColor(k: Int, j: Int): Bool = qColorLine(k) === qColorLine(j)
  def qSamePixel(k: Int, j: Int): Bool = qPixel(k) === qPixel(j)
  def qFirstDepth(k: Int): Bool =
    (0 until k).map(j => qDepthLine(k) =/= qDepthLine(j))
      .reduceOption(_ && _).getOrElse(true.B)
  def qFirstStencil(k: Int): Bool =
    (0 until k).map(j => qStencilLine(k) =/= qStencilLine(j))
      .reduceOption(_ && _).getOrElse(true.B)
  val qDepthLoadNeed = VecInit((0 until 4).map(k =>
    wNeedDepthLine && qFirstDepth(k)))
  val qStencilLoadNeed = VecInit((0 until 4).map(k =>
    wNeedSepStencil && qFirstStencil(k)))
  val qColorActive = VecInit((0 until 4).map(k =>
    qPass(k) && writeMaskV(0).orR))
  def qFirstActiveColor(k: Int): Bool =
    (0 until k).map(j => !(qColorActive(j) && qSameColor(k, j)))
      .reduceOption(_ && _).getOrElse(true.B)
  val qColorLoadNeed = VecInit((0 until 4).map(k =>
    qColorActive(k) && qFirstActiveColor(k)))

  // ------------------------------------- G6.5j.4a 4x MSAA group helpers
  def w4FragWord(k: UInt, w: Int): UInt = wordOf(w4FragLine(k(1, 0)), w)
  def w4SideWord(k: UInt, w: Int): UInt = wordOf(w4SideLine(k(1, 0)), w)
  def w4X(k: UInt): UInt = w4FragWord(k, 0)
  def w4Y(k: UInt): UInt = w4FragWord(k, 1)
  def w4Pixel(k: UInt): UInt =
    (w4Y(k) * width.pad(32) + w4X(k))(31, 0)
  def w4DepthAddrOf(k: UInt): UInt =
    depthBase + Mux(msaa8, (w4Pixel(k) << 5), (w4Pixel(k) << 4)).pad(c.addrBits)
  def w4StencilAddrOf(k: UInt): UInt =
    stencilBase + Mux(msaa8, (w4Pixel(k) << 3), (w4Pixel(k) << 2)).pad(c.addrBits)
  def w4DepthLine(k: UInt): UInt = alignDown64(w4DepthAddrOf(k))
  def w4DepthWordIdx(k: UInt): UInt = w4DepthAddrOf(k)(5, 2)
  def w4StencilLine(k: UInt): UInt = alignDown64(w4StencilAddrOf(k))
  def w4StencilByteIdx(k: UInt): UInt = w4StencilAddrOf(k)(5, 0)
  val w4NeedDepthLine = depthEnable || (stencilEnable && depthFormat === 1.U)
  val w4NeedSepStencil = stencilEnable && depthFormat === 2.U
  def w4LaneActive(k: UInt): Bool =
    (k < wide4Lanes) && !w4ZeroCov(k(1, 0)) && !w4HzReject(k(1, 0))
  val w4NeedDepthRead = VecInit((0 until 4).map(k =>
    w4LaneActive(k.U(3.W)) && w4NeedDepthLine))
  val w4NeedStencilRead = VecInit((0 until 4).map(k =>
    w4LaneActive(k.U(3.W)) && w4NeedSepStencil))
  val w4DepthLoadNeed = VecInit((0 until 4).map(k =>
    w4NeedDepthRead(k) &&
      (0 until k).map(j => !(w4NeedDepthRead(j) &&
        w4DepthLine(j.U(3.W)) === w4DepthLine(k.U(3.W))))
        .reduceOption(_ && _).getOrElse(true.B)))
  val w4StencilLoadNeed = VecInit((0 until 4).map(k =>
    w4NeedStencilRead(k) &&
      (0 until k).map(j => !(w4NeedStencilRead(j) &&
        w4StencilLine(j.U(3.W)) === w4StencilLine(k.U(3.W))))
        .reduceOption(_ && _).getOrElse(true.B)))

  // ------------------------------------- G6.5j.4c 8x MSAA group helpers
  // 8x MSAA layout: colour pixel is 8*4 bytes (32 B, shift 5) for the 32-bit
  // formats or 8*8 bytes (64 B, shift 6) for RGBA16; depth pixel is 32 B
  // (shift 5); separate D32 stencil is 8 bytes/pixel (shift 3). Alignment
  // checks keep every per-pixel sample group inside one 64-byte line.
  def m8FragWord(k: UInt, w: Int): UInt = wordOf(m8FragLine(k(2, 0)), w)
  def m8SideWord(k: UInt, w: Int): UInt = wordOf(m8SideLine(k(2, 0)), w)
  def m8X(k: UInt): UInt = m8FragWord(k, 0)
  def m8Y(k: UInt): UInt = m8FragWord(k, 1)
  def m8Pixel(k: UInt): UInt =
    (m8Y(k) * width.pad(32) + m8X(k))(31, 0)
  def m8FmtOf(t: UInt): UInt = colorFormatV(t)
  def m8ColorAddrOf(k: UInt, t: UInt): UInt = {
    val p = m8Pixel(k)
    val fmt = m8FmtOf(t)
    val off = Mux(fmt === 3.U,
      Mux(msaa8, (p << 6), (p << 5)),
      Mux(msaa8, (p << 5), (p << 4))).pad(c.addrBits)
    colorBaseV(t) + off
  }
  def m8DepthAddrOf(k: UInt): UInt =
    depthBase + Mux(msaa8, (m8Pixel(k) << 5), (m8Pixel(k) << 4)).pad(c.addrBits)
  def m8StencilAddrOf(k: UInt): UInt =
    stencilBase + Mux(msaa8, (m8Pixel(k) << 3), (m8Pixel(k) << 2)).pad(c.addrBits)
  def m8ColorLine(k: UInt, t: UInt): UInt =
    alignDown64(m8ColorAddrOf(k, t))
  def m8DepthLine(k: UInt): UInt = alignDown64(m8DepthAddrOf(k))
  def m8StencilLine(k: UInt): UInt = alignDown64(m8StencilAddrOf(k))
  def m8ColorWordIdx(k: UInt, t: UInt): UInt = m8ColorAddrOf(k, t)(5, 2)
  def m8DepthWordIdx(k: UInt): UInt = m8DepthAddrOf(k)(5, 2)
  def m8StencilByteIdx(k: UInt): UInt = m8StencilAddrOf(k)(5, 0)
  def m8SrcWord(k: UInt, t: UInt): UInt =
    Mux(t === 0.U, m8FragWord(k, 6),
      Mux(t === 1.U, m8FragWord(k, 9),
        Mux(t === 2.U, m8FragWord(k, 10), m8FragWord(k, 11))))
  val m8NeedDepthLine = depthEnable || (stencilEnable && depthFormat === 1.U)
  val m8NeedSepStencil = stencilEnable && depthFormat === 2.U
  val m8ActiveV = VecInit((0 until 8).map(k =>
    (k.U(4.W) < wide8Lanes) && (m8Cov(k) =/= 0.U)))
  val m8NeedDepthV = VecInit((0 until 8).map(k =>
    m8ActiveV(k) && m8NeedDepthLine))
  val m8NeedStencilV = VecInit((0 until 8).map(k =>
    m8ActiveV(k) && m8NeedSepStencil))
  val m8DepthLoadNeedV = VecInit((0 until 8).map(k =>
    m8NeedDepthV(k) &&
      (0 until k).map(j => !(m8NeedDepthV(j) &&
        m8DepthLine(j.U(4.W)) === m8DepthLine(k.U(4.W))))
        .reduceOption(_ && _).getOrElse(true.B)))
  val m8StencilLoadNeedV = VecInit((0 until 8).map(k =>
    m8NeedStencilV(k) &&
      (0 until k).map(j => !(m8NeedStencilV(j) &&
        m8StencilLine(j.U(4.W)) === m8StencilLine(k.U(4.W))))
        .reduceOption(_ && _).getOrElse(true.B)))
  val m8ColorActiveV = VecInit((0 until 8).map(k =>
    m8Pass(k) && writeMaskV(m8Target).orR))
  val m8ColorLoadNeedV = VecInit((0 until 8).map(k =>
    m8ColorActiveV(k) &&
      (0 until k).map(j => !(m8ColorActiveV(j) &&
        m8ColorLine(j.U(4.W), m8Target) ===
          m8ColorLine(k.U(4.W), m8Target)))
        .reduceOption(_ && _).getOrElse(true.B)))
  def m8ColorActiveAt(k: UInt): Bool =
    (k < wide8Lanes) && m8Pass(k(2, 0)) && writeMaskV(m8Target).orR
  def m8ColorActiveAtT(k: UInt, t: UInt): Bool =
    (k < wide8Lanes) && m8Pass(k(2, 0)) && writeMaskV(t).orR

  // ------------------------------------- Batch 13 oct-lane 1x group helpers
  def o8Pixel(k: Int): UInt =
    (o8Y(k) * width.pad(32) + o8X(k))(31, 0)
  val o8Fmt = colorFormatV(0)
  def o8ColorAddrOf(k: Int): UInt = {
    val p = o8Pixel(k)
    val off = Mux(o8Fmt === 3.U, (p << 3), (p << 2)).pad(c.addrBits)
    colorBaseV(0) + off
  }
  def o8DepthAddrOf(k: Int): UInt =
    depthBase + (o8Pixel(k) << 2).pad(c.addrBits)
  def o8StencilAddrOf(k: Int): UInt =
    stencilBase + o8Pixel(k).pad(c.addrBits)
  def o8ColorLine(k: Int): UInt = alignDown64(o8ColorAddrOf(k))
  def o8DepthLine(k: Int): UInt = alignDown64(o8DepthAddrOf(k))
  def o8StencilLine(k: Int): UInt = alignDown64(o8StencilAddrOf(k))
  def o8PixelDyn(k: UInt): UInt =
    (o8Y(k(2, 0)) * width.pad(32) + o8X(k(2, 0)))(31, 0)
  def o8DepthLineDyn(k: UInt): UInt =
    alignDown64(depthBase + (o8PixelDyn(k) << 2).pad(c.addrBits))
  def o8StencilLineDyn(k: UInt): UInt =
    alignDown64(stencilBase + o8PixelDyn(k).pad(c.addrBits))
  def o8ColorWordIdx(k: Int): UInt = o8ColorAddrOf(k)(5, 2)
  def o8DepthWordIdx(k: Int): UInt = o8DepthAddrOf(k)(5, 2)
  def o8StencilByteIdx(k: Int): UInt = o8StencilAddrOf(k)(5, 0)
  val o8NeedDepthLine = depthEnable || (stencilEnable && depthFormat === 1.U)
  val o8NeedSepStencil = stencilEnable && depthFormat === 2.U
  val o8NNeedDepth = VecInit((0 until 8).map(k =>
    o8NeedDepthLine &&
      (0 until k).map(j => o8DepthLine(j) =/= o8DepthLine(k))
        .reduceOption(_ && _).getOrElse(true.B)))
  val o8NNeedStencil = VecInit((0 until 8).map(k =>
    o8NeedSepStencil &&
      (0 until k).map(j => o8StencilLine(j) =/= o8StencilLine(k))
        .reduceOption(_ && _).getOrElse(true.B)))
  val o8NActiveC = VecInit((0 until 8).map(k =>
    o8Pass(k) && writeMaskV(0).orR))
  val o8NNeedColor = VecInit((0 until 8).map(k =>
    o8NActiveC(k) &&
      (0 until k).map(j => !(o8NActiveC(j) &&
        o8ColorLine(j) === o8ColorLine(k)))
        .reduceOption(_ && _).getOrElse(true.B)))
  val o8ENeedDepth = VecInit((0 until 8).map(k =>
    !o8HzReject(k) && o8NeedDepthLine &&
      (0 until k).map(j => !(!o8HzReject(j) && o8NeedDepthLine &&
        o8DepthLine(j) === o8DepthLine(k)))
        .reduceOption(_ && _).getOrElse(true.B)))
  val o8ENeedStencil = VecInit((0 until 8).map(k =>
    !o8HzReject(k) && o8NeedSepStencil &&
      (0 until k).map(j => !(!o8HzReject(j) && o8NeedSepStencil &&
        o8StencilLine(j) === o8StencilLine(k)))
        .reduceOption(_ && _).getOrElse(true.B)))

  // --------------------------------------------------------------- blending
  /** One blended channel.
    *
    * `maxv` is the channel maximum (255/1023/3/65535), `fmax` the alpha
    * factor range (255 or 65535) and `w` the channel width.
    */
  def blendCh(mode: UInt, s: UInt, d: UInt, a: UInt, da: UInt,
              maxv: Int, fmax: Int, w: Int): UInt = {
    val S = s.pad(64)
    val D = d.pad(64)
    val A = a.pad(64)
    val DA = da.pad(64)
    val FM = fmax.U(64.W)
    val MX = maxv.U(64.W)
    def div(x: UInt): UInt = ((x + (fmax / 2).U(64.W)) / FM)(w - 1, 0)
    val sum = S + D
    val add = Mux(sum > MX, MX(w - 1, 0), sum(w - 1, 0))
    MuxLookup(mode, s)(Seq(
      1.U -> div(S * A + D * (FM - A)),
      2.U -> add,
      3.U -> Mux(s < d, s, d),
      4.U -> Mux(s > d, s, d),
      5.U -> Mux(d > s, d - s, 0.U(w.W)),
      6.U -> Mux(s > d, s - d, 0.U(w.W)),
      7.U -> div(S * (FM - DA) + D * DA),
      8.U -> div(S * (FM - A) + D * A)
    ))
  }

  /** Blend and mask one 8-bit-packed word (RGBA8 or sRGB8_ALPHA8). */
  def blend8Word(src: UInt, dst: UInt, mode: UInt, mask: UInt,
                 fmt: UInt): UInt = {
    val sa = src(31, 24)
    val da = dst(31, 24)
    val srgb = fmt === 2.U
    val channels = Seq.tabulate(3)(i => {
      val s = src(8 * i + 7, 8 * i)
      val d = dst(8 * i + 7, 8 * i)
      val blended = Mux(srgb,
        srgbEncode(blendCh(mode, s * 257.U, srgbDecode(d), sa * 257.U,
                           da * 257.U, 65535, 65535, 16)),
        blendCh(mode, s, d, sa, da, 255, 255, 8))
      Mux(mask(i), blended, d)
    })
    val alpha = Mux(mask(3), blendCh(mode, sa, da, sa, da, 255, 255, 8), da)
    Cat(alpha, channels(2), channels(1), channels(0))
  }

  /** Blend and mask one RGB10A2 word. */
  def blend10Word(src: UInt, dst: UInt, mode: UInt, mask: UInt): UInt = {
    def unpack(w: UInt, off: Int): UInt = w(off + 9, off)
    val srcA = src(31, 30)
    val dstA = dst(31, 30)
    val a8 = srcA * 85.U
    val da8 = dstA * 85.U
    val r = blendCh(mode, unpack(src, 0), unpack(dst, 0), a8, da8, 1023, 255, 10)
    val g = blendCh(mode, unpack(src, 10), unpack(dst, 10), a8, da8, 1023, 255, 10)
    val b = blendCh(mode, unpack(src, 20), unpack(dst, 20), a8, da8, 1023, 255, 10)
    val a = blendCh(mode, srcA, dstA, a8, da8, 3, 255, 2)
    Cat(
      Mux(mask(3), a, dstA),
      Mux(mask(2), b, unpack(dst, 20)),
      Mux(mask(1), g, unpack(dst, 10)),
      Mux(mask(0), r, unpack(dst, 0))
    )
  }

  /** Blend and mask a 64-bit RGBA16 value; returns (low word, high word). */
  def blend16Words(src: UInt, dst: UInt, mode: UInt, mask: UInt): (UInt, UInt) = {
    val srcA = src(63, 48)
    val dstA = dst(63, 48)
    val ch = Seq.tabulate(4)(i => {
      val s = src(16 * i + 15, 16 * i)
      val d = dst(16 * i + 15, 16 * i)
      Mux(mask(i), blendCh(mode, s, d, srcA, dstA, 65535, 65535, 16), d)
    })
    val out = Cat(ch(3), ch(2), ch(1), ch(0))
    (out(31, 0), out(63, 32))
  }

  def bytePairMask(mask: UInt): UInt =
    Cat(Fill(2, mask(3)), Fill(2, mask(2)), Fill(2, mask(1)), Fill(2, mask(0)))

  /** Byte strobe for one pixel word (4 channel bytes). */
  def pixelStrb(mask: UInt, widx: UInt): UInt =
    (mask.pad(64) << (widx << 2))(63, 0)

  // ----------------------------------- Batch 13 extended blend/logic matrix
  def extLogic(op: UInt, src: UInt, dst: UInt, bits: Int): UInt = {
    val allOnes = ((BigInt(1) << bits) - 1).U(bits.W)
    MuxLookup(op, 0.U(bits.W))(Seq(
      0.U -> 0.U(bits.W),
      1.U -> (src & dst),
      2.U -> (src & ~dst),
      3.U -> src,
      4.U -> (~src & dst),
      5.U -> dst,
      6.U -> (src ^ dst),
      7.U -> (src | dst),
      8.U -> ~(src | dst),
      9.U -> ~(src ^ dst),
      10.U -> ~dst,
      11.U -> (src | ~dst),
      12.U -> ~src,
      13.U -> (~src | dst),
      14.U -> ~(src & dst),
      15.U -> allOnes
    ))
  }

  def extFactor(f: UInt, s: UInt, d: UInt, a: UInt, da: UInt,
                c: UInt, ca: UInt, M: Int): UInt = {
    val mu = M.U(64.W)
    MuxLookup(f, 0.U(64.W))(Seq(
      0.U -> 0.U(64.W), 1.U -> mu, 2.U -> s, 3.U -> (mu - s),
      4.U -> d, 5.U -> (mu - d), 6.U -> a, 7.U -> (mu - a),
      8.U -> da, 9.U -> (mu - da), 10.U -> c, 11.U -> (mu - c),
      12.U -> ca, 13.U -> (mu - ca),
      14.U -> Mux(a < (mu - da), a, mu - da)
    ))
  }

  def extBlendCh(sf: UInt, df: UInt, op: UInt, s: UInt, d: UInt,
                 a: UInt, da: UInt, c: UInt, ca: UInt, M: Int): UInt = {
    val S = s.pad(64); val D = d.pad(64)
    val A = a.pad(64); val DA = da.pad(64)
    val C = c.pad(64); val CA = ca.pad(64)
    val mu = M.U(64.W)
    val half = (M / 2).U(64.W)
    val fs = extFactor(sf, S, D, A, DA, C, CA, M)
    val fd = extFactor(df, S, D, A, DA, C, CA, M)
    val sProd = S * fs
    val dProd = D * fd
    def clampDiv(num: UInt): UInt = {
      val q = (num + half) / mu
      Mux(q > mu, mu, q)
    }
    val addv = clampDiv(sProd + dProd)
    val subv = Mux(sProd >= dProd, clampDiv(sProd - dProd), 0.U(64.W))
    val rsubv = Mux(dProd >= sProd, clampDiv(dProd - sProd), 0.U(64.W))
    val mn = Mux(S < D, S, D)
    val mx = Mux(S > D, S, D)
    MuxLookup(op, S)(Seq(
      0.U -> addv, 1.U -> subv, 2.U -> rsubv, 3.U -> mn, 4.U -> mx
    ))
  }

  def extBlend8Word(src: UInt, dst: UInt, extCfg: UInt,
                    constColor: UInt, mask: UInt, fmt: UInt): UInt = {
    val sf = extCfg(3, 0); val df = extCfg(7, 4)
    val op = extCfg(10, 8); val logic = extCfg(14, 11)
    val logicEn = extCfg(15)
    val cr = constColor(7, 0); val cg = constColor(15, 8)
    val cb = constColor(23, 16); val ca8 = constColor(31, 24)
    val logicOut = extLogic(logic, src, dst, 32)
    val sa = src(31, 24); val da = dst(31, 24)
    val srgb = fmt === 2.U
    val chRes = VecInit((0 until 3).map { i =>
      val s = src(8 * i + 7, 8 * i)
      val d = dst(8 * i + 7, 8 * i)
      val c8 = Mux(i.U(2.W) === 0.U(2.W), cr, Mux(i.U(2.W) === 1.U(2.W), cg, cb))
      val blend = Mux(srgb,
        srgbEncode(extBlendCh(sf, df, op, s * 257.U, srgbDecode(d),
                              sa * 257.U, da * 257.U, c8 * 257.U,
                              ca8 * 257.U, 65535)),
        extBlendCh(sf, df, op, s, d, sa, da, c8, ca8, 255)(7, 0))
      val l = logicOut(8 * i + 7, 8 * i)
      val v = Mux(logicEn, l, blend)
      Mux(mask(i), v, d)
    })
    val alphaBlend = extBlendCh(sf, df, op, sa, da, sa, da, ca8, ca8,
                                255)(7, 0)
    val alphaLogic = logicOut(31, 24)
    val alpha = Mux(mask(3), Mux(logicEn, alphaLogic, alphaBlend), da)
    Cat(alpha, chRes(2), chRes(1), chRes(0))
  }

  def extBlend10Word(src: UInt, dst: UInt, extCfg: UInt,
                     constColor: UInt, mask: UInt): UInt = {
    val sf = extCfg(3, 0); val df = extCfg(7, 4)
    val op = extCfg(10, 8); val logic = extCfg(14, 11)
    val logicEn = extCfg(15)
    val cr = constColor(7, 0); val cg = constColor(15, 8)
    val cb = constColor(23, 16); val ca8 = constColor(31, 24)
    val logicOut = extLogic(logic, src, dst, 32)
    val srcA = src(31, 30); val dstA = dst(31, 30)
    val a10 = (srcA.pad(16) * 341.U)(15, 0)
    val da10 = (dstA.pad(16) * 341.U)(15, 0)
    val cr10 = (cr.pad(16) * 1023.U / 255.U)(9, 0)
    val cg10 = (cg.pad(16) * 1023.U / 255.U)(9, 0)
    val cb10 = (cb.pad(16) * 1023.U / 255.U)(9, 0)
    val ca10 = (ca8.pad(16) * 1023.U / 255.U)(9, 0)
    val chRes = VecInit((0 until 3).map { i =>
      val off = 10 * i
      val s = src(off + 9, off)
      val d = dst(off + 9, off)
      val c = Mux(i.U(2.W) === 0.U(2.W), cr10, Mux(i.U(2.W) === 1.U(2.W), cg10, cb10))
      val blend = extBlendCh(sf, df, op, s, d, a10, da10, c, ca10,
                             1023)(9, 0)
      val l = logicOut(off + 9, off)
      val v = Mux(logicEn, l, blend)
      Mux(mask(i), v, d)
    })
    val ca3 = (ca8.pad(16) * 3.U / 255.U)(1, 0)
    val alphaBlend = extBlendCh(sf, df, op, srcA, dstA, srcA, dstA,
                                ca3, ca3, 3)(1, 0)
    val alphaLogic = logicOut(31, 30)
    val alpha = Mux(mask(3), Mux(logicEn, alphaLogic, alphaBlend), dstA)
    Cat(alpha, chRes(2), chRes(1), chRes(0))
  }

  def extBlend16Words(src: UInt, dst: UInt, extCfg: UInt,
                      constColor: UInt, mask: UInt): (UInt, UInt) = {
    val sf = extCfg(3, 0); val df = extCfg(7, 4)
    val op = extCfg(10, 8); val logic = extCfg(14, 11)
    val logicEn = extCfg(15)
    val cr = constColor(7, 0); val cg = constColor(15, 8)
    val cb = constColor(23, 16); val ca8 = constColor(31, 24)
    val logicOut = extLogic(logic, src, dst, 64)
    val srcA = src(63, 48); val dstA = dst(63, 48)
    val chRes = VecInit((0 until 4).map { i =>
      val off = 16 * i
      val s = src(off + 15, off)
      val d = dst(off + 15, off)
      val c8 = Mux(i.U(2.W) === 0.U(2.W), cr,
        Mux(i.U(2.W) === 1.U(2.W), cg,
          Mux(i.U(2.W) === 2.U(2.W), cb, ca8)))
      val blend = extBlendCh(sf, df, op, s, d, srcA, dstA,
                             c8 * 257.U, ca8 * 257.U, 65535)(15, 0)
      val l = logicOut(off + 15, off)
      val v = Mux(logicEn, l, blend)
      Mux(mask(i), v, d)
    })
    val out = Cat(chRes(3), chRes(2), chRes(1), chRes(0))
    (out(31, 0), out(63, 32))
  }

  // ------------------------- default-profile extended blend/logic matrix
  // The new 32-bit per-target word (bit31 marker) supports independent
  // colour/alpha factors and ops, all 19 core VkBlendFactor values (including
  // SRC1_COLOR/ALPHA and their inverses), the 16 logic operations and a
  // 64-bit 16-bit-per-channel constant (R|G<<16, B|A<<16). The legacy wide
  // fullBlend encoding above remains unchanged for the opt-in profile.
  def ext2ScaleConst(c16: UInt, M: Int): UInt = {
    val num = c16.pad(32) * M.U(32.W) + 32767.U(32.W)
    (num / 65535.U(32.W))(15, 0)
  }

  def ext2Factor(f: UInt, s: UInt, d: UInt, a: UInt, da: UInt,
                 s1: UInt, a1: UInt, c: UInt, ca: UInt, M: Int,
                 alphaCh: Boolean): UInt = {
    val S = s.pad(16); val D = d.pad(16); val A = a.pad(16)
    val DA = da.pad(16); val S1 = s1.pad(16); val A1 = a1.pad(16)
    val C = c.pad(16); val CA = ca.pad(16)
    val mu = M.U(16.W)
    val sat = Mux(A < (mu - DA), A, mu - DA)
    val satF = if (alphaCh) mu else sat
    MuxLookup(f, 0.U(16.W))(Seq(
      0.U -> 0.U(16.W),
      1.U -> mu,
      2.U -> S,
      3.U -> (mu - S),
      4.U -> D,
      5.U -> (mu - D),
      6.U -> A,
      7.U -> (mu - A),
      8.U -> DA,
      9.U -> (mu - DA),
      10.U -> C,
      11.U -> (mu - C),
      12.U -> CA,
      13.U -> (mu - CA),
      14.U -> satF,
      15.U -> S1,
      16.U -> (mu - S1),
      17.U -> A1,
      18.U -> (mu - A1)
    ))
  }

  def ext2BlendCh(sf: UInt, df: UInt, op: UInt, s: UInt, d: UInt,
                  a: UInt, da: UInt, s1: UInt, a1: UInt, c: UInt,
                  ca: UInt, M: Int, alphaCh: Boolean): UInt = {
    val S = s.pad(16); val D = d.pad(16)
    val fs = ext2Factor(sf, S, D, a, da, s1, a1, c, ca, M, alphaCh)
    val fd = ext2Factor(df, S, D, a, da, s1, a1, c, ca, M, alphaCh)
    val sp = S * fs
    val dp = D * fd
    val mu = M.U(33.W)
    val half = (M / 2).U(33.W)
    def roundDiv(num: UInt): UInt = {
      val sum = num.pad(33) + half
      val q = sum / mu
      Mux(q > mu, mu, q)(15, 0)
    }
    val addv = roundDiv(sp.pad(33) + dp.pad(33))
    val subv = Mux(sp >= dp, roundDiv((sp - dp)), 0.U(16.W))
    val rsubv = Mux(dp >= sp, roundDiv((dp - sp)), 0.U(16.W))
    val mn = Mux(sp < dp, roundDiv(sp), roundDiv(dp))
    val mx = Mux(sp > dp, roundDiv(sp), roundDiv(dp))
    MuxLookup(op, addv)(Seq(
      0.U -> addv, 1.U -> subv, 2.U -> rsubv, 3.U -> mn, 4.U -> mx
    ))
  }

  def ext2Blend8Word(src: UInt, src1: UInt, dst: UInt, cfg: UInt,
                     const64: UInt, mask: UInt, fmt: UInt): UInt = {
    val sf = cfg(4, 0); val df = cfg(9, 5)
    val saf = cfg(14, 10); val daf = cfg(19, 15)
    val cop = cfg(22, 20); val aop = cfg(25, 23)
    val logic = cfg(29, 26); val logicEn = cfg(30)
    val cr16 = const64(15, 0); val cg16 = const64(31, 16)
    val cb16 = const64(47, 32); val ca16 = const64(63, 48)
    val c8r = ext2ScaleConst(cr16, 255)
    val c8g = ext2ScaleConst(cg16, 255)
    val c8b = ext2ScaleConst(cb16, 255)
    val c8a = ext2ScaleConst(ca16, 255)
    val logicOut = extLogic(logic, src, dst, 32)
    val srgb = fmt === 2.U
    val sa = src(31, 24); val da = dst(31, 24); val s1a = src1(31, 24)
    val chRes = VecInit((0 until 3).map { i =>
      val s = src(8 * i + 7, 8 * i)
      val d = dst(8 * i + 7, 8 * i)
      val s1 = src1(8 * i + 7, 8 * i)
      val c8 = Mux(i.U(2.W) === 0.U(2.W), c8r,
        Mux(i.U(2.W) === 1.U(2.W), c8g, c8b))
      val c16 = Mux(i.U(2.W) === 0.U(2.W), cr16,
        Mux(i.U(2.W) === 1.U(2.W), cg16, cb16))
      val blend = Mux(srgb,
        srgbEncode(ext2BlendCh(sf, df, cop, srgbDecode(s), srgbDecode(d),
          (sa * 257.U)(15, 0), (da * 257.U)(15, 0), srgbDecode(s1),
          (s1a * 257.U)(15, 0), c16, ca16, 65535, false)),
        ext2BlendCh(sf, df, cop, s, d, sa, da, s1, s1a, c8, c8a,
                    255, false)(7, 0))
      val l = logicOut(8 * i + 7, 8 * i)
      val v = Mux(logicEn, l, blend)
      Mux(mask(i), v, d)
    })
    val alphaBlend = ext2BlendCh(saf, daf, aop, sa, da, sa, da, s1a, s1a,
                                 c8a, c8a, 255, true)(7, 0)
    val alphaLogic = logicOut(31, 24)
    val alpha = Mux(mask(3), Mux(logicEn, alphaLogic, alphaBlend), da)
    Cat(alpha, chRes(2), chRes(1), chRes(0))
  }

  def ext2Blend10Word(src: UInt, src1: UInt, dst: UInt, cfg: UInt,
                      const64: UInt, mask: UInt): UInt = {
    val sf = cfg(4, 0); val df = cfg(9, 5)
    val saf = cfg(14, 10); val daf = cfg(19, 15)
    val cop = cfg(22, 20); val aop = cfg(25, 23)
    val logic = cfg(29, 26); val logicEn = cfg(30)
    val cr16 = const64(15, 0); val cg16 = const64(31, 16)
    val cb16 = const64(47, 32); val ca16 = const64(63, 48)
    val cr10 = ext2ScaleConst(cr16, 1023)
    val cg10 = ext2ScaleConst(cg16, 1023)
    val cb10 = ext2ScaleConst(cb16, 1023)
    val ca10 = ext2ScaleConst(ca16, 1023)
    val ca3 = ext2ScaleConst(ca16, 3)
    val logicOut = extLogic(logic, src, dst, 32)
    val srcA = src(31, 30); val dstA = dst(31, 30)
    val src1A = src1(31, 30)
    val a10 = srcA * 341.U
    val da10 = dstA * 341.U
    val s1a10 = src1A * 341.U
    val chRes = VecInit((0 until 3).map { i =>
      val off = 10 * i
      val s = src(off + 9, off)
      val d = dst(off + 9, off)
      val s1 = src1(off + 9, off)
      val c = Mux(i.U(2.W) === 0.U(2.W), cr10,
        Mux(i.U(2.W) === 1.U(2.W), cg10, cb10))
      val blend = ext2BlendCh(sf, df, cop, s, d, a10, da10, s1, s1a10,
                              c, ca10, 1023, false)(9, 0)
      val l = logicOut(off + 9, off)
      val v = Mux(logicEn, l, blend)
      Mux(mask(i), v, d)
    })
    val alphaBlend = ext2BlendCh(saf, daf, aop, srcA, dstA, srcA, dstA,
                                 src1A, src1A, ca3, ca3, 3, true)(1, 0)
    val alphaLogic = logicOut(31, 30)
    val alpha = Mux(mask(3), Mux(logicEn, alphaLogic, alphaBlend), dstA)
    Cat(alpha, chRes(2), chRes(1), chRes(0))
  }

  def ext2Blend16Words(src: UInt, src1: UInt, dst: UInt, cfg: UInt,
                       const64: UInt, mask: UInt): (UInt, UInt) = {
    val sf = cfg(4, 0); val df = cfg(9, 5)
    val saf = cfg(14, 10); val daf = cfg(19, 15)
    val cop = cfg(22, 20); val aop = cfg(25, 23)
    val logic = cfg(29, 26); val logicEn = cfg(30)
    val cr16 = const64(15, 0); val cg16 = const64(31, 16)
    val cb16 = const64(47, 32); val ca16 = const64(63, 48)
    val logicOut = extLogic(logic, src, dst, 64)
    val srcA = src(63, 48); val dstA = dst(63, 48)
    val src1A = src1(63, 48)
    val chRes = VecInit((0 until 4).map { i =>
      val off = 16 * i
      val s = src(off + 15, off)
      val d = dst(off + 15, off)
      val s1 = src1(off + 15, off)
      val c16 = Mux(i.U(2.W) === 0.U(2.W), cr16,
        Mux(i.U(2.W) === 1.U(2.W), cg16,
          Mux(i.U(2.W) === 2.U(2.W), cb16, ca16)))
      val blend = if (i < 3)
        ext2BlendCh(sf, df, cop, s, d, srcA, dstA, s1, src1A, c16, ca16,
                    65535, false)
      else
        ext2BlendCh(saf, daf, aop, s, d, srcA, dstA, s1, src1A, ca16, ca16,
                    65535, true)
      val l = logicOut(off + 15, off)
      val v = Mux(logicEn, l, blend)
      Mux(mask(i), v, d)
    })
    val out = Cat(chRes(3), chRes(2), chRes(1), chRes(0))
    (out(31, 0), out(63, 32))
  }

  // Select the new default-profile extended word (bit31), the legacy wide
  // opt-in fullBlend matrix, or the legacy 4-bit blend mode per target.
  def blend8Select(src: UInt, src1: UInt, dst: UInt, rawCfg: UInt,
                   oldCfg: UInt, oldConst: UInt, newConst: UInt,
                   mask: UInt, fmt: UInt, oldExtSel: Bool): UInt = {
    val leg = blend8Word(src, dst, rawCfg(3, 0), mask, fmt)
    val newR = ext2Blend8Word(src, src1, dst, rawCfg, newConst, mask, fmt)
    if (c.ropWide) {
      val oldR = extBlend8Word(src, dst, oldCfg, oldConst, mask, fmt)
      Mux(rawCfg(31), newR, Mux(oldExtSel, oldR, leg))
    } else {
      Mux(rawCfg(31), newR, leg)
    }
  }

  def blend10Select(src: UInt, src1: UInt, dst: UInt, rawCfg: UInt,
                    oldCfg: UInt, oldConst: UInt, newConst: UInt,
                    mask: UInt, oldExtSel: Bool): UInt = {
    val leg = blend10Word(src, dst, rawCfg(3, 0), mask)
    val newR = ext2Blend10Word(src, src1, dst, rawCfg, newConst, mask)
    if (c.ropWide) {
      val oldR = extBlend10Word(src, dst, oldCfg, oldConst, mask)
      Mux(rawCfg(31), newR, Mux(oldExtSel, oldR, leg))
    } else {
      Mux(rawCfg(31), newR, leg)
    }
  }

  def blend16Select(src: UInt, src1: UInt, dst: UInt, rawCfg: UInt,
                    oldCfg: UInt, oldConst: UInt, newConst: UInt,
                    mask: UInt, oldExtSel: Bool): (UInt, UInt) = {
    val leg = blend16Words(src, dst, rawCfg(3, 0), mask)
    val (n0, n1) = ext2Blend16Words(src, src1, dst, rawCfg, newConst, mask)
    if (c.ropWide) {
      val (o0, o1) = extBlend16Words(src, dst, oldCfg, oldConst, mask)
      (Mux(rawCfg(31), n0, Mux(oldExtSel, o0, leg._1)),
       Mux(rawCfg(31), n1, Mux(oldExtSel, o1, leg._2)))
    } else {
      (Mux(rawCfg(31), n0, leg._1), Mux(rawCfg(31), n1, leg._2))
    }
  }

  // ------------------------------------------ generic extended colour formats
  // Descriptor table for the generic colour path (codes 4 and 8..33). Component
  // offsets are in bits from the little-endian pixel start; widths of 0 mark
  // absent components. Kind 1 is a normalized/sRGB-style UNORM target with
  // legacy+extended 8-bit-domain blending; kind 2 is a raw component layout
  // (UINT/SINT/SFLOAT/RGBA32F) with replace/logic-op/write-mask semantics.
  case class ExtFmtDesc(code: Int, bytes: Int, kind: Int,
                        comps: Seq[(Int, Int)])
  val extFmtDescs: Seq[ExtFmtDesc] = Seq(
    ExtFmtDesc(4, 16, 2, Seq((0, 32), (32, 32), (64, 32), (96, 32))),
    ExtFmtDesc(5, 1, 1, Seq((0, 8), (0, 0), (0, 0), (0, 0))),
    ExtFmtDesc(6, 2, 1, Seq((0, 8), (8, 8), (0, 0), (0, 0))),
    ExtFmtDesc(8, 2, 1, Seq((11, 5), (5, 6), (0, 5), (0, 0))),
    ExtFmtDesc(9, 2, 1, Seq((10, 5), (5, 5), (0, 5), (15, 1))),
    ExtFmtDesc(10, 1, 2, Seq((0, 8), (0, 0), (0, 0), (0, 0))),
    ExtFmtDesc(11, 1, 2, Seq((0, 8), (0, 0), (0, 0), (0, 0))),
    ExtFmtDesc(12, 2, 2, Seq((0, 8), (8, 8), (0, 0), (0, 0))),
    ExtFmtDesc(13, 2, 2, Seq((0, 8), (8, 8), (0, 0), (0, 0))),
    ExtFmtDesc(14, 4, 2, Seq((0, 8), (8, 8), (16, 8), (24, 8))),
    ExtFmtDesc(15, 4, 2, Seq((0, 8), (8, 8), (16, 8), (24, 8))),
    ExtFmtDesc(16, 4, 2, Seq((0, 10), (10, 10), (20, 10), (30, 2))),
    ExtFmtDesc(17, 2, 2, Seq((0, 16), (0, 0), (0, 0), (0, 0))),
    ExtFmtDesc(18, 2, 2, Seq((0, 16), (0, 0), (0, 0), (0, 0))),
    ExtFmtDesc(19, 2, 2, Seq((0, 16), (0, 0), (0, 0), (0, 0))),
    ExtFmtDesc(20, 4, 2, Seq((0, 16), (16, 16), (0, 0), (0, 0))),
    ExtFmtDesc(21, 4, 2, Seq((0, 16), (16, 16), (0, 0), (0, 0))),
    ExtFmtDesc(22, 4, 2, Seq((0, 16), (16, 16), (0, 0), (0, 0))),
    ExtFmtDesc(23, 8, 2, Seq((0, 16), (16, 16), (32, 16), (48, 16))),
    ExtFmtDesc(24, 8, 2, Seq((0, 16), (16, 16), (32, 16), (48, 16))),
    ExtFmtDesc(25, 8, 2, Seq((0, 16), (16, 16), (32, 16), (48, 16))),
    ExtFmtDesc(26, 4, 2, Seq((0, 32), (0, 0), (0, 0), (0, 0))),
    ExtFmtDesc(27, 4, 2, Seq((0, 32), (0, 0), (0, 0), (0, 0))),
    ExtFmtDesc(28, 4, 2, Seq((0, 32), (0, 0), (0, 0), (0, 0))),
    ExtFmtDesc(29, 8, 2, Seq((0, 32), (32, 32), (0, 0), (0, 0))),
    ExtFmtDesc(30, 8, 2, Seq((0, 32), (32, 32), (0, 0), (0, 0))),
    ExtFmtDesc(31, 8, 2, Seq((0, 32), (32, 32), (0, 0), (0, 0))),
    ExtFmtDesc(32, 16, 2, Seq((0, 32), (32, 32), (64, 32), (96, 32))),
    ExtFmtDesc(33, 16, 2, Seq((0, 32), (32, 32), (64, 32), (96, 32)))
  )
  def extCompOff(fmt: UInt, ch: Int): UInt =
    MuxLookup(fmt, 0.U(7.W))(
      extFmtDescs.map(d => d.code.U(6.W) -> d.comps(ch)._1.U(7.W)))
  def extCompMask(fmt: UInt, ch: Int): UInt =
    MuxLookup(fmt, 0.U(32.W))(
      extFmtDescs.map { d =>
        val w = d.comps(ch)._2
        val m: Long = if (w >= 32) 0xFFFFFFFFL else if (w == 0) 0L else ((1L << w) - 1L)
        d.code.U(6.W) -> m.U(32.W)
      })
  def extKind(fmt: UInt): UInt =
    MuxLookup(fmt, 2.U(2.W))(
      extFmtDescs.map(d => d.code.U(6.W) -> d.kind.U(2.W)))
  def extLineByte(line: UInt, idx: UInt): UInt = {
    val bytes = VecInit((0 until 64).map(i => line(8 * i + 7, 8 * i)))
    bytes(idx(5, 0))
  }
  def extLineGetPixel(line: UInt, off: UInt): UInt = {
    val bs = VecInit((0 until 16).map(k =>
      extLineByte(line, (off.pad(7) + k.U(7.W))(5, 0))))
    Cat((0 until 16).reverse.map(k => bs(k)))
  }
  def extLinePutPixel(line: UInt, off: UInt, bpp: UInt,
                      pix128: UInt): UInt = {
    val oldBytes = VecInit((0 until 64).map(i => line(8 * i + 7, 8 * i)))
    val pBytes = VecInit((0 until 16).map(k => pix128(8 * k + 7, 8 * k)))
    val out = Wire(Vec(64, UInt(8.W)))
    val end = off.pad(7) + bpp.pad(7)
    for (i <- 0 until 64) {
      val rel = (i.U(7.W) - off.pad(7))(6, 0)
      val inPix = (i.U(7.W) >= off.pad(7)) && (i.U(7.W) < end)
      out(i) := Mux(inPix, pBytes(rel(3, 0)), oldBytes(i))
    }
    out.asUInt
  }
  def extLineStrobe(off: UInt, bpp: UInt): UInt = {
    val end = off.pad(7) + bpp.pad(7)
    VecInit((0 until 64).map(i =>
      (i.U(7.W) >= off.pad(7)) && (i.U(7.W) < end))).asUInt
  }
  def insertBits128(pix: UInt, off: UInt, mask: UInt, value: UInt): UInt = {
    val m128 = mask.pad(128) << off
    val v128 = (value & mask).pad(128) << off
    (pix & ~m128) | v128
  }
  def unormFieldTo8(v: UInt, w: Int): UInt = {
    val maxv = (1 << w) - 1
    val vv = v.pad(8)
    if (maxv == 255) vv
    else ((vv.pad(16) * 255.U(16.W) + (maxv / 2).U(16.W)) /
          maxv.U(16.W))(7, 0)
  }
  def unorm8ToField(v: UInt, w: Int): UInt = {
    val maxv = (1 << w) - 1
    val vv = v.pad(8)
    if (maxv == 255) vv
    else ((vv.pad(16) * maxv.U(16.W) + 127.U(16.W)) /
          255.U(16.W))(7, 0)
  }
  // Decode one generic UNORM pixel (codes 5/6/8/9) to a canonical RGBA8 word
  // (A<<24|B<<16|G<<8|R). Source pixels take shader alpha from byte3 of the
  // staged source word; destination pixels use the stored alpha field (or 1.0
  // when the format has no alpha component).
  def extUnormTo8(fmt: UInt, pix: UInt, isDst: Boolean): UInt = {
    val is85 = (fmt === 8.U) || (fmt === 9.U)
    val rRaw = Mux(fmt === 8.U, (pix >> 11)(4, 0).pad(8),
               Mux(fmt === 9.U, (pix >> 10)(4, 0).pad(8), pix(7, 0)))
    val r = Mux(is85, unormFieldTo8(rRaw, 5), pix(7, 0))
    val g = Mux(fmt === 5.U, 0.U(8.W),
            Mux(fmt === 6.U, pix(15, 8),
              Mux(fmt === 8.U, unormFieldTo8((pix >> 5)(5, 0), 6),
                  unormFieldTo8((pix >> 5)(4, 0), 5))))
    val b = Mux((fmt === 5.U) || (fmt === 6.U), 0.U(8.W),
              unormFieldTo8(pix(4, 0), 5))
    val a = if (isDst) {
      Mux(fmt === 9.U, Mux(pix(15), 255.U(8.W), 0.U(8.W)), 255.U(8.W))
    } else {
      pix(31, 24)
    }
    Cat(a, b, g, r)
  }
  // Inverse of extUnormTo8 for an RGBA8 blend result, merging only channels
  // selected by effMask and preserving the other destination bits verbatim.
  def extUnormFrom8(fmt: UInt, oldPix: UInt, out8: UInt,
                    effMask: UInt): UInt = {
    val r5 = unorm8ToField(out8(7, 0), 5)
    val g6 = unorm8ToField(out8(15, 8), 6)
    val g5 = unorm8ToField(out8(15, 8), 5)
    val b5 = unorm8ToField(out8(23, 16), 5)
    val a1 = unorm8ToField(out8(31, 24), 1)
    val r8 = out8(7, 0)
    val g8 = out8(15, 8)
    val p5 = Mux(effMask(0), r8, oldPix(7, 0))
    val p6g = Mux(effMask(1), g8, oldPix(15, 8))
    val p6 = Cat(p6g, Mux(effMask(0), r8, oldPix(7, 0)))
    val raw16 = oldPix(15, 0)
    def repl(v: UInt, off: Int, w: Int, en: Bool): UInt = {
      val m = ((1 << w) - 1).U(16.W) << off
      Mux(en, ((raw16 & ~m) | (v.pad(16) << off))(15, 0), raw16)
    }
    val r5out = Mux(fmt === 8.U,
      ((raw16 & ~(0x1F.U(16.W) << 11)) | (r5.pad(16) << 11))(15, 0),
      ((raw16 & ~(0x1F.U(16.W) << 10)) | (r5.pad(16) << 10))(15, 0))
    val stepR = Mux(effMask(0), r5out, raw16)
    val gOff = 5
    val gVal = Mux(fmt === 8.U, g6, g5)
    val gMask = Mux(fmt === 8.U, 0x3F.U(16.W), 0x1F.U(16.W))
    val stepG = ((stepR & ~(gMask << gOff)) |
                  (gVal.pad(16) << gOff))(15, 0)
    val afterG = Mux(effMask(1), stepG, stepR)
    val stepB = ((afterG & ~(0x1F.U(16.W) << 0)) |
                  (b5.pad(16) << 0))(15, 0)
    val afterB = Mux(effMask(2), stepB, afterG)
    val stepA = ((afterB & ~(0x1.U(16.W) << 15)) |
                  (a1.pad(16) << 15))(15, 0)
    val afterA = Mux(effMask(3), stepA, afterB)
    Mux(fmt === 5.U, p5.pad(128),
      Mux(fmt === 6.U, p6.pad(128),
        Mux(fmt === 8.U, afterB.pad(128), afterA.pad(128))))
  }
  // Generic colour apply for one pixel/sample of format `fmt`.
  //   oldPix : current stored pixel bits (little-endian, <=16 bytes)
  //   srcPix : staged source pixel bits (same stored layout; for UNORM codes
  //            5/6/8/9 byte3 carries the shader alpha8 used for blending)
  //   src1   : dual-source source word (same layout, target 0 only)
  // Returns the new stored pixel bits (disabled channels/fields preserve the
  // destination bits verbatim).
  def extApplyColor(fmt: UInt, oldPix: UInt, srcPix: UInt, src1: UInt,
                    curMask: UInt, rawCfg: UInt, const64: UInt,
                    alphaToOne: Bool): UInt = {
    val present = colorFormatPresentMask(fmt)
    val effMask = curMask & present
    val extUnorm = fmtIsExtUnorm(fmt)
    val logicEn = rawCfg(31) && rawCfg(30)
    val logicOp = rawCfg(29, 26)
    val blendActive = rawCfg(31) || (rawCfg(3, 0) =/= 0.U)
    val srcLogic = Mux(alphaToOne && (fmt === 9.U),
      (srcPix | (0x8000.U(128.W) << 0))(127, 0), srcPix)
    val rawAcc: UInt = {
      var acc: UInt = oldPix
      for (ch <- 0 until 4) {
        val off = extCompOff(fmt, ch)
        val mask = extCompMask(fmt, ch)
        val sF = ((srcLogic >> off)(31, 0)) & mask
        val dF = ((oldPix >> off)(31, 0)) & mask
        val opF = Mux(logicEn, extLogic(logicOp, sF, dF, 32) & mask, sF)
        val sel = Mux(effMask(ch), opF, dF)
        acc = insertBits128(acc, off, mask, sel)
      }
      acc
    }
    if (c.ropWide) {
      // Opt-in wide profile keeps its legacy colour matrix only; extended
      // formats are rejected before memory in configuration validation.
      rawAcc
    } else {
      val src8 = extUnormTo8(fmt, srcPix, false)
      val src8a = Mux(alphaToOne, src8 | "hFF000000".U(32.W), src8)
      val dst8 = extUnormTo8(fmt, oldPix, true)
      val src1Pix = Cat(0.U(96.W), src1)
      val src1_8 = extUnormTo8(fmt, src1Pix, false)
      val out8 = blend8Select(src8a, src1_8, dst8, rawCfg,
                              0.U(32.W), 0.U(32.W), const64, effMask,
                              0.U(2.W), false.B)
      val blendOut = extUnormFrom8(fmt, oldPix, out8, effMask)
      val useBlend = extUnorm && !logicEn && blendActive
      Mux(useBlend, blendOut, rawAcc)
    }
  }

  // ------------------------------------------- G6.5j.4b atomic colour RMW
  // Byte-wise unsigned ops for RGBA8_UINT, 16/32-bit signed/unsigned ops,
  // wrapping ADD, and bounded RGBA16F 64-bit EXCH/CAS. CAS compares the full
  // destination element against cmp; the final merge uses the per-format
  // write mask (bytes for formats 0..4, 16-bit lanes for format 5).
  def atomSignedLess(a: UInt, b: UInt, w: Int): Bool = {
    val signBit = (BigInt(1) << (w - 1)).U(w.W)
    (a ^ signBit) < (b ^ signBit)
  }

  def atomByteOp(d: UInt, s: UInt, eq: Bool, op: UInt): UInt = {
    val sum = (d.pad(9) +& s.pad(9))(7, 0)
    MuxLookup(op, d)(Seq(
      0.U -> sum,
      1.U -> Mux(s < d, s, d),
      2.U -> Mux(s > d, s, d),
      3.U -> (d & s),
      4.U -> (d | s),
      5.U -> (d ^ s),
      6.U -> s,
      7.U -> Mux(eq, s, d)
    ))
  }

  def atomIntOp(d: UInt, s: UInt, eq: Bool, op: UInt, w: Int,
                signed: Boolean): UInt = {
    val sum = (d.pad(w + 1) +& s.pad(w + 1))(w - 1, 0)
    val less = if (signed) atomSignedLess(s, d, w) else (s < d)
    val greater = if (signed) atomSignedLess(d, s, w) else (s > d)
    MuxLookup(op, d)(Seq(
      0.U -> sum,
      1.U -> Mux(less, s, d),
      2.U -> Mux(greater, s, d),
      3.U -> (d & s),
      4.U -> (d | s),
      5.U -> (d ^ s),
      6.U -> s,
      7.U -> Mux(eq, s, d)
    ))
  }

  def atomApplyWord(dst: UInt, src: UInt, cmp: UInt, fmt: UInt, op: UInt,
                    mask: UInt): UInt = {
    val eq32 = dst === cmp
    val eq16 = dst(15, 0) === cmp(15, 0)
    val b0 = atomByteOp(dst(7, 0), src(7, 0), eq32, op)
    val b1 = atomByteOp(dst(15, 8), src(15, 8), eq32, op)
    val b2 = atomByteOp(dst(23, 16), src(23, 16), eq32, op)
    val b3 = atomByteOp(dst(31, 24), src(31, 24), eq32, op)
    val byteRes = Cat(b3, b2, b1, b0)
    val r32u = atomIntOp(dst, src, eq32, op, 32, signed = false)
    val r32s = atomIntOp(dst, src, eq32, op, 32, signed = true)
    val r16u = atomIntOp(dst(15, 0), src(15, 0), eq16, op, 16,
                         signed = false)
    val r16s = atomIntOp(dst(15, 0), src(15, 0), eq16, op, 16,
                         signed = true)
    val res = Mux(fmt === 1.U, r32u,
      Mux(fmt === 3.U, r32s,
        Mux(fmt === 2.U, r16u.pad(32),
          Mux(fmt === 4.U, r16s.pad(32), byteRes))))
    val byteMask = Mux((fmt === 2.U) || (fmt === 4.U),
      Cat(0.U(2.W), mask(1, 0)), mask)
    Cat(
      Mux(byteMask(3), res(31, 24), dst(31, 24)),
      Mux(byteMask(2), res(23, 16), dst(23, 16)),
      Mux(byteMask(1), res(15, 8), dst(15, 8)),
      Mux(byteMask(0), res(7, 0), dst(7, 0))
    )
  }

  // Bounded IEEE-754 binary16 lane arithmetic for RGBA16F atomics. Values
  // are represented as exact signed integers in units of 2^-24 (smallest
  // binary16 subnormal), so no host floating point is used. Any NaN result is
  // canonical 0x7e00; min/max ignore one NaN operand (minNum/maxNum) and
  // order signed zeros (-0 < +0); addition rounds to nearest even.
  def fp16Add(a: UInt, b: UInt): UInt = {
    val aSign = a(15); val bSign = b(15)
    val aExp = a(14, 10); val bExp = b(14, 10)
    val aFrac = a(9, 0); val bFrac = b(9, 0)
    val aNaN = (aExp === 31.U) && (aFrac =/= 0.U)
    val bNaN = (bExp === 31.U) && (bFrac =/= 0.U)
    val aInf = (aExp === 31.U) && (aFrac === 0.U)
    val bInf = (bExp === 31.U) && (bFrac === 0.U)
    val aMag = Mux(aExp === 0.U, aFrac.pad(42),
      (Cat(1.U(1.W), aFrac).pad(43) << (aExp - 1.U))(41, 0))
    val bMag = Mux(bExp === 0.U, bFrac.pad(42),
      (Cat(1.U(1.W), bFrac).pad(43) << (bExp - 1.U))(41, 0))
    val aVal = Mux(aSign, -aMag.asSInt, aMag.asSInt).pad(43)
    val bVal = Mux(bSign, -bMag.asSInt, bMag.asSInt).pad(43)
    val total = (aVal +& bVal)(42, 0).asSInt
    val neg = total < 0.S
    val mag = Mux(neg, -total, total).asUInt
    val zeroResult = Mux(aMag === 0.U && bMag === 0.U && aSign && bSign,
      0x8000.U(16.W), 0.U(16.W))
    val hiRev = VecInit((0 until 42).map(i => mag(41 - i))).asUInt
    val p = 41.U(6.W) - PriorityEncoder(hiRev).pad(6)
    val isSub = p <= 9.U
    val exp = Mux(isSub, 0.U(6.W), p - 9.U)
    val subBits = (Mux(neg, 0x8000.U(16.W), 0.U(16.W)) |
      mag(9, 0).pad(16)).asUInt
    val shift = Mux(isSub, 0.U(6.W), p - 10.U)
    val k = (mag >> shift)(11, 0)
    val remMask = ((1.U(43.W) << shift) - 1.U)(41, 0)
    val rem = mag(41, 0) & remMask
    val halfBit = Mux(shift === 0.U, 0.U(42.W),
      (1.U(43.W) << (shift - 1.U))(41, 0))
    val roundUp = (shift =/= 0.U) &&
      ((rem > halfBit) || ((rem === halfBit) && k(0)))
    val kPlus = k + roundUp
    val carry = kPlus === 2048.U
    val expNorm = exp +& Mux(carry, 1.U(6.W), 0.U(6.W))
    val kNorm = Mux(carry, 1024.U(12.W), kPlus)
    val normShift = Mux((exp > 30.U) || (expNorm > 30.U),
      (Mux(neg, 0x8000.U(16.W), 0.U(16.W)) | 0x7C00.U(16.W)),
      (Mux(neg, 0x8000.U(16.W), 0.U(16.W)) |
      ((expNorm & 0x1F.U) << 10) | (kNorm - 1024.U)(9, 0)))
    val finiteRes = Mux(total === 0.S, zeroResult,
      Mux(isSub, subBits, normShift))
    val infSign = Mux(aInf, aSign, bSign)
    val infRes = Cat(Mux(infSign, 1.U(1.W), 0.U(1.W)), 0x7C00.U(15.W))
    val out = Mux(aNaN || bNaN, 0x7E00.U(16.W),
      Mux((aInf && bInf && (aSign =/= bSign)), 0x7E00.U(16.W),
        Mux(aInf || bInf, infRes, finiteRes)))
    out(15, 0)
  }

  def fp16MinMax(a: UInt, b: UInt, isMax: Bool): UInt = {
    val aSign = a(15); val bSign = b(15)
    val aExp = a(14, 10); val bExp = b(14, 10)
    val aFrac = a(9, 0); val bFrac = b(9, 0)
    val aNaN = (aExp === 31.U) && (aFrac =/= 0.U)
    val bNaN = (bExp === 31.U) && (bFrac =/= 0.U)
    val aZero = (aExp === 0.U) && (aFrac === 0.U)
    val bZero = (bExp === 0.U) && (bFrac === 0.U)
    val bothZeroRes = Mux(isMax,
      Mux(!aSign || !bSign, 0.U(16.W), 0x8000.U(16.W)),
      Mux(aSign || bSign, 0x8000.U(16.W), 0.U(16.W)))
    val aLess = Mux(aSign =/= bSign, aSign,
      Mux(aSign, a(14, 0) > b(14, 0), a(14, 0) < b(14, 0)))
    val cmpRes = Mux(a === b, a, Mux(isMax,
      Mux(!aLess, a, b), Mux(aLess, a, b)))
    val out = Mux(aNaN && bNaN, 0x7E00.U(16.W),
      Mux(aNaN, b, Mux(bNaN, a,
        Mux(aZero && bZero, bothZeroRes, cmpRes))))
    out(15, 0)
  }

  // Bounded IEEE-754 binary32 addition and power-of-two division for the
  // 4x RGBA32F MSAA resolve average. Finite operands use 24-bit significands
  // with four guard bits (round-to-nearest), NaNs canonicalise to 0x7fc00000
  // and infinities propagate per IEEE-754. Division by 4/8 is exact exponent
  // scaling (with subnormal right-shift), which covers the MSAA resolve
  // average without a divider.
  def fp32Add(a: UInt, b: UInt): UInt = {
    val aSign = a(31); val bSign = b(31)
    val aExp = a(30, 23); val bExp = b(30, 23)
    val aFrac = a(22, 0); val bFrac = b(22, 0)
    val aNaN = (aExp === 255.U) && (aFrac =/= 0.U)
    val bNaN = (bExp === 255.U) && (bFrac =/= 0.U)
    val aInf = (aExp === 255.U) && (aFrac === 0.U)
    val bInf = (bExp === 255.U) && (bFrac === 0.U)
    val aZero = (aExp === 0.U) && (aFrac === 0.U)
    val bZero = (bExp === 0.U) && (bFrac === 0.U)
    val aMant = Mux(aExp === 0.U, Cat(0.U(1.W), aFrac),
      Cat(1.U(1.W), aFrac))
    val bMant = Mux(bExp === 0.U, Cat(0.U(1.W), bFrac),
      Cat(1.U(1.W), bFrac))
    val aEff = Mux(aExp === 0.U, 1.U(8.W), aExp)
    val bEff = Mux(bExp === 0.U, 1.U(8.W), bExp)
    val aLtB = (aEff < bEff) || ((aEff === bEff) && (aMant < bMant))
    val bigSign = Mux(aLtB, bSign, aSign)
    val bigExp = Mux(aLtB, bEff, aEff)
    val bigMant = Mux(aLtB, bMant, aMant)
    val smallExp = Mux(aLtB, aEff, bEff)
    val smallMant = Mux(aLtB, aMant, bMant)
    val sameSign = aSign === bSign
    val diff = bigExp - smallExp
    val bigSig = Cat(bigMant, 0.U(4.W)) // 28 bits
    val smallSig = Cat(smallMant, 0.U(4.W))
    // Keep the dynamic shift amounts 5 bits wide (max 28) so Chisel does
    // not infer 8-bit-shift barrel-shifter widths.
    val shift = Mux(diff > 28.U, 28.U(5.W), diff(4, 0))
    val stickyMask = ((1.U(29.W) << shift) - 1.U)(27, 0)
    val sticky = (smallSig & stickyMask) =/= 0.U
    val smallAligned = (smallSig >> shift) | Mux(sticky, 1.U(28.W),
      0.U(28.W))
    val bigExt = bigSig.pad(29)
    val smallExt = smallAligned.pad(29)
    val sumVal = Mux(sameSign, (bigExt + smallExt)(28, 0),
      (bigExt - smallExt)(28, 0))
    val rounded = (sumVal + 8.U(29.W))(28, 0)
    val mRaw = rounded(28, 4) // 25-bit significand in units of 2^-23
    val mHiRev = VecInit((0 until 25).map(i => mRaw(24 - i))).asUInt
    val q = 24.U(6.W) - PriorityEncoder(mHiRev).pad(6)
    val shR = Mux(q > 23.U(6.W), q - 23.U(6.W), 0.U(6.W))(4, 0)
    val shL = Mux(q < 23.U(6.W), 23.U(6.W) - q, 0.U(6.W))(4, 0)
    val mExt = mRaw
    val mantNorm = Mux(q >= 23.U(6.W),
      (mExt >> shR)(23, 0), (mExt << shL)(23, 0))
    val expVal = bigExp.pad(10).asSInt + q.pad(10).asSInt - 23.S
    val subShift = Mux(expVal <= 0.S,
      (1.S - expVal).asUInt(4, 0), 0.U(5.W))
    val subFrac = (mantNorm.pad(24) >> subShift)(22, 0)
    val zeroSign = Mux(aZero && bZero,
      Mux(aSign && bSign, 1.U(1.W), 0.U(1.W)), 0.U(1.W))
    val finiteRes = Mux(sumVal === 0.U(29.W),
      Cat(zeroSign, 0.U(31.W)),
      Mux(expVal >= 255.S, Cat(bigSign, 255.U(8.W), 0.U(23.W)),
        Mux(expVal <= 0.S, Cat(bigSign, 0.U(8.W), subFrac),
          Cat(bigSign, expVal(7, 0), mantNorm(22, 0)))))
    val infRes = Mux(aInf, Cat(aSign, 255.U(8.W), 0.U(23.W)),
      Cat(bSign, 255.U(8.W), 0.U(23.W)))
    Mux(aNaN || bNaN, 0x7FC00000.U(32.W),
      Mux(aInf && bInf && (aSign =/= bSign), 0x7FC00000.U(32.W),
        Mux(aInf || bInf, infRes, finiteRes)))
  }

  def fp32DivPow2(a: UInt, sh: UInt): UInt = {
    val sign = a(31)
    val exp = a(30, 23)
    val frac = a(22, 0)
    val aNaN = (exp === 255.U) && (frac =/= 0.U)
    val aInf = (exp === 255.U) && (frac === 0.U)
    val aZero = (exp === 0.U) && (frac === 0.U)
    val expS = exp.pad(9).asSInt - sh.pad(9).asSInt
    val isNormal = exp > sh
    val mant24 = Cat(Mux(exp === 0.U, 0.U(1.W), 1.U(1.W)), frac)
    val subShift = Mux(exp === 0.U, sh(4, 0),
      Mux(exp <= sh, ((sh + 1.U(8.W)) - exp)(4, 0), 0.U(5.W)))
    val subFrac = (mant24 >> subShift)(22, 0)
    val finiteRes = Cat(sign,
      Mux(isNormal, expS(7, 0), 0.U(8.W)),
      Mux(isNormal, frac, subFrac))
    Mux(aNaN, 0x7FC00000.U(32.W),
      Mux(aInf || aZero, a, finiteRes))
  }

  // ---------------- bounded IEEE-754 binary32 blend arithmetic ------------
  // Bounded SFLOAT/RGBA32F colour-blend slice: exact binary16<->binary32
  // conversion matching aurora::fmt (RNE, canonical NaN on encode), binary32
  // multiply/add/subtract with round-to-nearest-even, and min/max. Blend
  // constants are the existing 16-bit UNORM words interpreted as
  // c16 * fl(1/65535) with exact endpoints 0 and 1 (the documented 1-LSB
  // constant quantisation, matching the UNORM constant contract).
  def f32IsNaN(a: UInt): Bool =
    (a(30, 23) === 255.U) && (a(22, 0) =/= 0.U)
  def f32IsInf(a: UInt): Bool =
    (a(30, 23) === 255.U) && (a(22, 0) === 0.U)
  def f32IsZero(a: UInt): Bool = a(30, 0) === 0.U

  def f32HalfToF32(h: UInt): UInt = {
    val sign = h(15)
    val exp = h(14, 10)
    val mant = h(9, 0)
    val isZero = (exp === 0.U) && (mant === 0.U)
    val isSub = (exp === 0.U) && (mant =/= 0.U)
    val rev = VecInit((0 until 10).map(i => mant(9 - i))).asUInt
    val lz = PriorityEncoder(rev) // 0..9 leading zeros
    val sh = lz + 1.U
    val mShift = (mant << sh)(9, 0)
    val expField = Mux(isZero, 0.U(8.W),
      Mux(isSub, 112.U(8.W) - lz(3, 0),
        Mux(exp === 31.U, 255.U(8.W),
          exp + 112.U(8.W))))
    val frac10 = Mux(isSub, mShift, mant)
    Cat(sign, expField, frac10, 0.U(13.W))
  }

  def f32ToHalf(f: UInt): UInt = {
    val sign = f(31)
    val exp = f(30, 23)
    val frac = f(22, 0)
    val isInf = (exp === 255.U) && (frac === 0.U)
    val isNaN = (exp === 255.U) && (frac =/= 0.U)
    val nanMant = (0x7E00.U(15.W) | frac(22, 13).pad(15)) |
      Mux(frac(12, 0).orR, 1.U(15.W), 0.U(15.W))
    val e = exp.pad(10).asSInt - 112.S
    val normalE = e(4, 0)
    // normal e in 1..30
    val mNorm = frac(22, 13)
    val remNorm = frac(12, 0)
    val roundNorm = (remNorm > 0x1000.U) ||
      ((remNorm === 0x1000.U) && mNorm(0))
    val mNormR = mNorm + roundNorm
    val carryNorm = mNormR === 0x400.U
    val ePlus = e + 1.S
    val normBits = Mux(carryNorm,
      Mux(ePlus >= 31.S, Cat(sign, 0x7C00.U(15.W)),
        Cat(sign, ePlus(4, 0), 0.U(10.W))),
      Cat(sign, normalE, mNormR(9, 0)))
    // e <= 0 subnormal path
    val m24 = Cat(1.U(1.W), frac)
    val shift = (14.S - e).asUInt(7, 0)
    val remMask = (1.U(32.W) << shift) - 1.U(32.W)
    val remSub = m24.pad(32) & remMask
    val halfSub = 1.U(32.W) << (shift - 1.U)
    val mSub = (m24.pad(32) >> shift)(31, 0)
    val roundSub = (remSub > halfSub) ||
      ((remSub === halfSub) && mSub(0))
    val mSubR = mSub + roundSub
    val subBits = Mux(mSubR(10),
      Cat(sign, 0x0400.U(15.W)),
      Cat(sign, mSubR(14, 0)))
    val subTooSmall = e < -10.S
    val finiteBits = Mux(e <= 0.S,
      Mux(subTooSmall, Cat(sign, 0.U(15.W)), subBits),
      Mux(e >= 31.S, Cat(sign, 0x7C00.U(15.W)), normBits))
    Mux(isNaN, Cat(sign, nanMant),
      Mux(isInf, Cat(sign, 0x7C00.U(15.W)), finiteBits))
  }

  def f32Norm24(a: UInt): (UInt, UInt) = {
    // Returns (24-bit significand with hidden bit 23, 12-bit unbiased-ish
    // exponent as unsigned offset by +512 so downstream SInt math is simple).
    val exp = a(30, 23)
    val frac = a(22, 0)
    val isSub = exp === 0.U
    val rev = VecInit((0 until 23).map(i => frac(22 - i))).asUInt
    val lz = PriorityEncoder(rev)
    val mantSub = (Cat(0.U(1.W), frac) << (lz + 1.U))(23, 0)
    val mantNorm = Cat(1.U(1.W), frac)
    val mant = Mux(isSub, mantSub, mantNorm)
    // biased exponent offset: normal eff=exp; subnormal eff=-lz.
    val eff = Mux(isSub, 512.U(12.W) - lz.pad(12),
                  exp.pad(12) + 512.U(12.W))
    (mant, eff)
  }

  def f32ShiftRound(prodW: UInt, sh: UInt, tooSmall: Bool): (UInt, Bool) = {
    val shM1 = Mux(sh === 0.U, 0.U(7.W), sh - 1.U)
    val guardMask = (1.U(80.W) << shM1)
    val belowMask = guardMask - 1.U(80.W)
    val guard = !tooSmall && (sh =/= 0.U) && ((prodW & guardMask) =/= 0.U)
    val sticky = !tooSmall && (sh =/= 0.U) &&
      ((prodW & belowMask) =/= 0.U)
    val qW = prodW >> sh
    val q = qW(31, 0)
    val roundUp = guard && (sticky || q(0))
    (q + roundUp, roundUp)
  }

  def f32Mul(a: UInt, b: UInt): UInt = {
    val aNaN = f32IsNaN(a); val bNaN = f32IsNaN(b)
    val aInf = f32IsInf(a); val bInf = f32IsInf(b)
    val aZero = f32IsZero(a); val bZero = f32IsZero(b)
    val sign = a(31) ^ b(31)
    val specialNaN = aNaN || bNaN || (aInf && bZero) || (bInf && aZero)
    val specialInf = aInf || bInf
    val specialZero = aZero || bZero
    val (am, aeu) = f32Norm24(a)
    val (bm, beu) = f32Norm24(b)
    val ae = aeu.asSInt - 512.S
    val be = beu.asSInt - 512.S
    val prod = am * bm // 48 bits
    val hi = prod(47)
    val shiftNorm = Mux(hi, 24.U(7.W), 23.U(7.W))
    val expNorm = ae.pad(14) + be.pad(14) +
      Mux(hi, 47.S(14.W), 46.S(14.W)) - 173.S(14.W)
    val expLeZero = expNorm <= 0.S
    val shS = Mux(expLeZero,
      shiftNorm.pad(15).asSInt + 1.S - expNorm,
      shiftNorm.pad(15).asSInt)
    val tooSmall = shS > 48.S
    val sh = Mux(tooSmall, 48.U(7.W),
      Mux(shS < 0.S, 0.U(7.W), shS(6, 0)))
    val prodW = prod.pad(80)
    val (qR, _) = f32ShiftRound(prodW, sh, tooSmall)
    // normal result
    val qCarry = qR(24)
    val expAdj = Mux(qCarry, expNorm + 1.S, expNorm)
    val fracNorm = Mux(qCarry, 0.U(23.W), qR(22, 0))
    val normalRes = Mux(expAdj >= 255.S,
      Cat(sign, 255.U(8.W), 0.U(23.W)),
      Cat(sign, expAdj(7, 0), fracNorm))
    val qSub = Mux(tooSmall, 0.U(32.W), qR(31, 0))
    val subRes = Mux(qSub(23),
      Cat(sign, 1.U(8.W), 0.U(23.W)),
      Cat(sign, 0.U(8.W), qSub(22, 0)))
    val finiteRes = Mux(expLeZero, subRes, normalRes)
    Mux(specialNaN, "h7FC00000".U(32.W),
      Mux(specialInf, Cat(sign, 255.U(8.W), 0.U(23.W)),
        Mux(specialZero, Cat(sign, 0.U(31.W)), finiteRes)))
  }

  def f32AddRNE(a: UInt, b: UInt): UInt = {
    val aSign = a(31); val bSign = b(31)
    val aExp = a(30, 23); val bExp = b(30, 23)
    val aFrac = a(22, 0); val bFrac = b(22, 0)
    val aNaN = f32IsNaN(a); val bNaN = f32IsNaN(b)
    val aInf = f32IsInf(a); val bInf = f32IsInf(b)
    val aZero = f32IsZero(a); val bZero = f32IsZero(b)
    val aMant = Mux(aExp === 0.U, Cat(0.U(1.W), aFrac),
      Cat(1.U(1.W), aFrac))
    val bMant = Mux(bExp === 0.U, Cat(0.U(1.W), bFrac),
      Cat(1.U(1.W), bFrac))
    val aEff = Mux(aExp === 0.U, 1.U(8.W), aExp)
    val bEff = Mux(bExp === 0.U, 1.U(8.W), bExp)
    val aLtB = (aEff < bEff) || ((aEff === bEff) && (aMant < bMant))
    val bigSign = Mux(aLtB, bSign, aSign)
    val bigExp = Mux(aLtB, bEff, aEff)
    val bigMant = Mux(aLtB, bMant, aMant)
    val smallExp = Mux(aLtB, aEff, bEff)
    val smallMant = Mux(aLtB, aMant, bMant)
    val sameSign = aSign === bSign
    val diff = bigExp - smallExp
    val bigSig = Cat(bigMant, 0.U(4.W)) // 28 bits
    val smallSig = Cat(smallMant, 0.U(4.W))
    val shift = Mux(diff > 28.U, 28.U(5.W), diff(4, 0))
    val stickyMask = ((1.U(29.W) << shift) - 1.U(29.W))(27, 0)
    val sticky = (smallSig & stickyMask) =/= 0.U
    val smallAligned = (smallSig >> shift) |
      Mux(sticky, 1.U(28.W), 0.U(28.W))
    val bigExt = bigSig.pad(29)
    val smallExt = smallAligned.pad(29)
    val sumVal = Mux(sameSign, (bigExt + smallExt)(28, 0),
      (bigExt - smallExt)(28, 0))
    // RNE at bit4: guard = bit3, sticky/round = bits2..0, lsb = bit4.
    val roundUp = sumVal(3) &&
      (sumVal(2, 0).orR || sumVal(4))
    val rounded = (sumVal + Mux(roundUp, 8.U(29.W), 0.U(29.W)))(28, 0)
    val mRaw = rounded(28, 4) // 25 bits
    val mHiRev = VecInit((0 until 25).map(i => mRaw(24 - i))).asUInt
    val q = 24.U(6.W) - PriorityEncoder(mHiRev).pad(6)
    val shR = Mux(q > 23.U(6.W), q - 23.U(6.W), 0.U(6.W))(4, 0)
    val shL = Mux(q < 23.U(6.W), 23.U(6.W) - q, 0.U(6.W))(4, 0)
    val mantNorm = Mux(q >= 23.U(6.W),
      (mRaw >> shR)(23, 0), (mRaw << shL)(23, 0))
    val expVal = bigExp.pad(10).asSInt + q.pad(10).asSInt - 23.S
    // Subnormal result: round mantNorm >> (1 - expVal) to nearest even.
    val subShiftS = 1.S - expVal
    val subShift = Mux(subShiftS > 24.S, 24.U(6.W),
      Mux(subShiftS < 0.S, 0.U(6.W), subShiftS(5, 0)))
    val mNormW = mantNorm.pad(32)
    val subQ = (mNormW >> subShift)(31, 0)
    val subM1 = Mux(subShift === 0.U, 0.U(6.W), subShift - 1.U)
    val subG = Mux(subShift === 0.U, false.B,
      ((mNormW >> subM1)(0) === 1.U))
    val subMask = (1.U(32.W) << subM1) - 1.U(32.W)
    val subSt = Mux(subShift === 0.U, false.B,
      ((mNormW & subMask) =/= 0.U))
    val subRound = subG && (subSt || subQ(0))
    val subQR = subQ + subRound
    val subFrac = Mux(subQR(23),
      Cat(bigSign, 1.U(8.W), 0.U(23.W)),
      Mux(subShiftS > 25.S, Cat(bigSign, 0.U(31.W)),
        Cat(bigSign, 0.U(8.W), subQR(22, 0))))
    val zeroSign = Mux(aZero && bZero,
      Mux(aSign && bSign, 1.U(1.W), 0.U(1.W)), 0.U(1.W))
    val finiteRes = Mux(sumVal === 0.U(29.W),
      Cat(zeroSign, 0.U(31.W)),
      Mux(expVal >= 255.S, Cat(bigSign, 255.U(8.W), 0.U(23.W)),
        Mux(expVal <= 0.S, subFrac,
          Cat(bigSign, expVal(7, 0), mantNorm(22, 0)))))
    val infRes = Mux(aInf, Cat(aSign, 255.U(8.W), 0.U(23.W)),
      Cat(bSign, 255.U(8.W), 0.U(23.W)))
    Mux(aNaN || bNaN, "h7FC00000".U(32.W),
      Mux(aInf && bInf && (aSign =/= bSign), "h7FC00000".U(32.W),
        Mux(aInf || bInf, infRes, finiteRes)))
  }

  def f32Sub(a: UInt, b: UInt): UInt =
    f32AddRNE(a, Cat(~b(31), b(30, 0)))

  def f32Less(a: UInt, b: UInt): Bool = {
    val aNaN = f32IsNaN(a); val bNaN = f32IsNaN(b)
    val aSign = a(31); val bSign = b(31)
    val aZero = f32IsZero(a); val bZero = f32IsZero(b)
    val aMag = a(30, 0); val bMag = b(30, 0)
    val bothZero = aZero && bZero
    val magLess = aMag < bMag
    val magEq = aMag === bMag
    val res = Mux(aSign =/= bSign,
      aSign && !bothZero,
      Mux(aSign, !magLess && !magEq, magLess))
    Mux(aNaN || bNaN, false.B, res)
  }
  def f32Min(a: UInt, b: UInt): UInt =
    Mux(f32Less(b, a), b, a)
  def f32Max(a: UInt, b: UInt): UInt =
    Mux(f32Less(a, b), b, a)

  def f32FromU16(c: UInt): UInt = {
    // 16-bit integer -> exact binary32.
    val c16 = c.pad(16)
    val rev = VecInit((0 until 16).map(i => c16(15 - i))).asUInt
    val lz = PriorityEncoder(rev) // 0..15
    val exp = 142.U(8.W) - lz.pad(8) // 127 + 15 - lz
    val mant = (c16 << (lz + 8.U))(23, 0) // hidden bit at 23, frac lower
    val frac = Cat(mant(22, 0))
    Mux(c16 === 0.U, 0.U(32.W),
      Cat(0.U(1.W), exp, frac))
  }
  def f32FromUnorm16Const(c: UInt): UInt = {
    // Exact 0/1 endpoints; interior values use fl(c) * fl(1/65535).
    val recip = "h37800080".U(32.W)
    val raw = f32Mul(f32FromU16(c), recip)
    Mux(c === 0.U, 0.U(32.W),
      Mux(c === 65535.U, 0x3F800000.U(32.W), raw))
  }

  // Decode one channel of a float attachment (absent channels: RGB 0, A 1).
  def f32DecodeChan(fmt: UInt, oldPix: UInt, ch: Int): UInt = {
    val halfFmt = (fmt === 19.U) || (fmt === 22.U) || (fmt === 25.U)
    val mask = extCompMask(fmt, ch)
    val off = extCompOff(fmt, ch)
    val raw = ((oldPix >> off)(31, 0)) & mask
    val present = mask =/= 0.U
    val decoded = Mux(halfFmt, f32HalfToF32(raw(15, 0)), raw)
    val absent = if (ch == 3) 0x3F800000.U(32.W) else 0.U(32.W)
    Mux(present, decoded, absent)
  }

  // Per-channel float blend for the bounded subset (single channel per
  // cycle, reusing one binary32 multiply/add/factor network). Factors 0..14
  // are supported; 15..18 dual-source factors are rejected in validation.
  def f32BlendChannel(fmt: UInt, oldPix: UInt, accPix: UInt,
                      srcF: Seq[UInt], ch: UInt, mask: UInt,
                      rawCfg: UInt, const64: UInt): UInt = {
    val present = colorFormatPresentMask(fmt)
    val effMask = mask & present
    val halfFmt = (fmt === 19.U) || (fmt === 22.U) || (fmt === 25.U)
    val ch2 = ch(1, 0)
    val offV = VecInit((0 until 4).map(c => extCompOff(fmt, c)))
    val maskV = VecInit((0 until 4).map(c => extCompMask(fmt, c)))
    val sV = VecInit((0 until 4).map(c => srcF(c)))
    val dV = VecInit((0 until 4).map(c => f32DecodeChan(fmt, oldPix, c)))
    val off = offV(ch2)
    val fmask = maskV(ch2)
    val s = sV(ch2)
    val d = dV(ch2)
    val sA = sV(3)
    val dA = dV(3)
    val one = 0x3F800000.U(32.W)
    val zero = 0.U(32.W)
    val c16Sel = (const64 >> (ch2 << 4))(15, 0)
    val cc = f32FromUnorm16Const(c16Sel)
    val ca = f32FromUnorm16Const(const64(63, 48))
    val oneSubS = f32Sub(one, s)
    val oneSubD = f32Sub(one, d)
    val oneSubSA = f32Sub(one, sA)
    val oneSubDA = f32Sub(one, dA)
    val oneSubCC = f32Sub(one, cc)
    val oneSubCA = f32Sub(one, ca)
    val satMin = f32Min(sA, oneSubDA)
    val isA = ch2 === 3.U
    def selFactor(f: UInt): UInt =
      MuxLookup(f, zero)(Seq(
        0.U -> zero,
        1.U -> one,
        2.U -> s,
        3.U -> oneSubS,
        4.U -> d,
        5.U -> oneSubD,
        6.U -> sA,
        7.U -> oneSubSA,
        8.U -> dA,
        9.U -> oneSubDA,
        10.U -> cc,
        11.U -> oneSubCC,
        12.U -> ca,
        13.U -> oneSubCA,
        14.U -> Mux(isA, one, satMin)
      ))
    val marker = rawCfg(31)
    val legacy = rawCfg(3, 0)
    val sfLeg = MuxLookup(legacy, 0.U(5.W))(Seq(
      1.U -> 6.U, 2.U -> 1.U, 3.U -> 1.U, 4.U -> 1.U,
      5.U -> 1.U, 6.U -> 1.U, 7.U -> 9.U, 8.U -> 7.U))
    val dfLeg = MuxLookup(legacy, 0.U(5.W))(Seq(
      1.U -> 7.U, 2.U -> 1.U, 3.U -> 1.U, 4.U -> 1.U,
      5.U -> 1.U, 6.U -> 1.U, 7.U -> 8.U, 8.U -> 6.U))
    val opLeg = MuxLookup(legacy, 0.U(3.W))(Seq(
      3.U -> 3.U, 4.U -> 4.U, 5.U -> 2.U, 6.U -> 1.U))
    val sf = Mux(marker, rawCfg(4, 0), sfLeg)
    val df = Mux(marker, rawCfg(9, 5), dfLeg)
    val saf = Mux(marker, rawCfg(14, 10), sfLeg)
    val daf = Mux(marker, rawCfg(19, 15), dfLeg)
    val cop = Mux(marker, rawCfg(22, 20), opLeg)
    val aop = Mux(marker, rawCfg(25, 23), opLeg)
    val sfC = Mux(isA, saf, sf)
    val dfC = Mux(isA, daf, df)
    val opC = Mux(isA, aop, cop)
    val f1 = selFactor(sfC)
    val f2 = selFactor(dfC)
    val sp = f32Mul(s, f1)
    val dp = f32Mul(d, f2)
    val negDp = Cat(~dp(31), dp(30, 0))
    val negSp = Cat(~sp(31), sp(30, 0))
    val addA = Mux(opC === 2.U, dp, sp)
    val addB = Mux(opC === 2.U, negSp,
      Mux(opC === 1.U, negDp, dp))
    val sum = f32AddRNE(addA, addB)
    val blended = Mux(opC === 1.U || opC === 2.U, sum,
      Mux(opC === 3.U, f32Min(sp, dp),
        Mux(opC === 4.U, f32Max(sp, dp), sum)))
    val enc = Mux(halfFmt, f32ToHalf(blended).pad(32), blended)
    val oldF = ((oldPix >> off)(31, 0)) & fmask
    val doWrite = effMask(ch2) && (fmask =/= 0.U)
    val sel = Mux(doWrite, enc & fmask, oldF)
    insertBits128(accPix, off, fmask, sel)
  }

  def atomApply64(dst: UInt, src: UInt, cmp: UInt, op: UInt,
                  mask: UInt): UInt = {
    val eq = dst === cmp
    val lanes = VecInit((0 until 4).map { i =>
      val d = dst(16 * i + 15, 16 * i)
      val s = src(16 * i + 15, 16 * i)
      val v = Mux(op === 0.U, fp16Add(d, s),
        Mux(op === 1.U, fp16MinMax(d, s, false.B),
          Mux(op === 2.U, fp16MinMax(d, s, true.B),
            Mux(op === 6.U, s, Mux(op === 7.U, Mux(eq, s, d), d)))))
      Mux(mask(i), v, d)
    })
    lanes.asUInt
  }

  def atomByteMask8(fmt: UInt, mask: UInt): UInt = {
    val laneMask = VecInit((0 until 8).map { b =>
      mask(b / 2)
    }).asUInt
    Mux(fmt === 5.U, laneMask,
      Mux((fmt === 2.U) || (fmt === 4.U), mask(1, 0).pad(8), mask.pad(8)))
  }

  def atomMaskEffNz(fmt: UInt, mask: UInt): Bool =
    Mux((fmt === 2.U) || (fmt === 4.U), mask(1, 0).orR,
      Mux(fmt === 5.U, mask.orR, mask.orR))

  def atomStrideShift: UInt = Mux(atomFormat === 5.U, 3.U,
    Mux((atomFormat === 2.U) || (atomFormat === 4.U), 1.U, 2.U))
  def atomElemAddrOf(p: UInt): UInt =
    colorBaseV(0) + (p << atomStrideShift).pad(c.addrBits)

  def atomReadElem(line: UInt, addr: UInt): UInt = {
    val widx = addr(5, 2)
    val w = readWord(line, widx)
    val w1 = readWord(line, (widx + 1.U)(3, 0))
    Mux(atomFormat === 5.U, Cat(w1, w),
      Mux((atomFormat === 2.U) || (atomFormat === 4.U),
        Mux(addr(1), w(31, 16), w(15, 0)).pad(64), w.pad(64)))
  }

  def atomReplaceElem(line: UInt, addr: UInt, value: UInt): UInt = {
    val widx = addr(5, 2)
    val w = readWord(line, widx)
    val newW = Mux(atomFormat === 5.U, w,
      Mux((atomFormat === 2.U) || (atomFormat === 4.U),
        Mux(addr(1), Cat(value(15, 0), w(15, 0)),
            Cat(w(31, 16), value(15, 0))),
        value(31, 0)))
    val lineW = replaceWord(line, widx, newW)
    Mux(atomFormat === 5.U,
      replaceWordPair(line, widx, value(31, 0), value(63, 32)), lineW)
  }

  def atomStrobe64(addr: UInt, fmt: UInt, mask: UInt): UInt = {
    val bm = atomByteMask8(fmt, mask)
    (bm.pad(64) << addr(5, 0))(63, 0)
  }

  // ---------------------------------------------------------- test functions
  def stencilRefOf(line: UInt): UInt =
    Mux(stencilRefPerFrag, wordOf(line, 4)(7, 0), stencilRef)

  def stencilPass(value: UInt, ref: UInt = stencilRef): Bool =
    MuxLookup(stencilFunc, false.B)(Seq(
      1.U -> ((ref & stencilReadMask) < (value & stencilReadMask)),
      2.U -> ((ref & stencilReadMask) === (value & stencilReadMask)),
      3.U -> ((ref & stencilReadMask) <= (value & stencilReadMask)),
      4.U -> ((ref & stencilReadMask) > (value & stencilReadMask)),
      5.U -> ((ref & stencilReadMask) =/= (value & stencilReadMask)),
      6.U -> ((ref & stencilReadMask) >= (value & stencilReadMask)),
      7.U -> true.B
    ))

  def stencilApply(op: UInt, value: UInt, ref: UInt = stencilRef): UInt =
    MuxLookup(op, value)(Seq(
      1.U -> 0.U(8.W),
      2.U -> ref,
      3.U -> Mux(value === 255.U, 255.U(8.W), value + 1.U),
      4.U -> Mux(value === 0.U, 0.U(8.W), value - 1.U),
      5.U -> (~value)(7, 0),
      6.U -> (value + 1.U),
      7.U -> (value - 1.U)
    ))

  def depthPass(src: UInt, dst: UInt): Bool =
    MuxLookup(depthFunc, false.B)(Seq(
      0.U -> (src < dst),
      1.U -> (src <= dst),
      2.U -> true.B,
      3.U -> false.B,
      4.U -> (src > dst),
      5.U -> (src >= dst),
      6.U -> (src === dst),
      7.U -> (src =/= dst)
    ))

  /** Largest representable attachment depth for the active format. */
  def depthMaxValue: UInt =
    Mux(depthFormat === 2.U, "hFFFFFFFF".U(32.W),
        Mux(depthFmtD16, "h0000FFFF".U(32.W), "h00FFFFFF".U(32.W)))

  /** Depth as it is tested and written: format-masked, constant-biased and
    * saturated to the attachment's [0, max] domain. Bias is applied exactly
    * once in the ROP; early-Z only observes this value, while the late ROP
    * uses it for the actual write.
    */
  def finalDepth(v: UInt): UInt = {
    val masked = Mux(depthFormat === 2.U, v,
      Mux(depthFmtD16, v(15, 0).pad(32), v(23, 0).pad(32)))
    val biased = masked.pad(64).asSInt + depthBias.pad(64)
    val low = Mux(biased < 0.S(64.W), 0.S(64.W), biased)
    val high = Mux(low > depthMaxValue.pad(64).asSInt,
                   depthMaxValue.pad(64).asSInt, low)
    high(31, 0).asUInt
  }

  /** Vulkan depth-bounds test: inclusive [min, max] on the final depth. */
  def depthBoundsPass(src: UInt): Bool =
    !depthBoundsEnable || ((src >= depthBoundsMin) && (src <= depthBoundsMax))

  // MSAA sample-word helpers shared by the per-sample early-Z test and the
  // Hi-Z pyramid builder. The depth attachment for N samples/pixel is laid
  // out as N*4 bytes per pixel (16 B at 4x, 32 B at 8x), so the pixel base
  // advances by that stride and every sample word follows contiguously.
  def depthWordValue(w: UInt): UInt =
    Mux(depthFormat === 2.U, w,
        Mux(depthFmtD16, w(15, 0).pad(32), w(23, 0).pad(32)))

  def hzPixelAddr(linPix: UInt): UInt = {
    val off = Mux(depthFmtD16, linPix << 1,
                  Mux(msaa8, linPix << 5,
                      Mux(msaa4, linPix << 4, linPix << 2)))
    depthBase + off.pad(c.addrBits)
  }

  val hzSamples: UInt = Mux(msaa8, 8.U, Mux(msaa4, 4.U, 1.U))

  /** Min/max over the active sample words of one pixel line. */
  def hzPixelBounds(line: UInt, addr: UInt): (UInt, UInt) = {
    val baseW = addr(5, 2)
    def sDepth(s: Int): UInt =
      depthWordValue(readWord(line, (baseW + s.U)(3, 0)))
    val d0 = sDepth(0)
    val lo = (1 until 8).foldLeft(d0) { (acc, s) =>
      val d = sDepth(s)
      Mux(s.U < hzSamples && d < acc, d, acc)
    }
    val hi = (1 until 8).foldLeft(d0) { (acc, s) =>
      val d = sDepth(s)
      Mux(s.U < hzSamples && d > acc, d, acc)
    }
    // D16 packs one u16 per pixel at addr (1x only); decode the containing
    // word instead of the 4-byte sample array.
    val w16 = readWord(line, addr(5, 2))
    val v16 = Mux(addr(1), w16(31, 16), w16(15, 0)).pad(32)
    (Mux(depthFmtD16, v16, lo), Mux(depthFmtD16, v16, hi))
  }

  /** Byte address of one pixel's first stencil byte for the separate D32
    * stencil array (N bytes/pixel at 4x/8x, 1 byte/pixel at 1x).
    */
  def hzStencilAddr(linPix: UInt): UInt = {
    val off = Mux(msaa8, linPix << 3,
                  Mux(msaa4, linPix << 2, linPix))
    stencilBase + off.pad(c.addrBits)
  }

  /** Min/max over the active samples' masked stencil compare values
    * (`raw & stencilReadMask`) of one pixel. D24S8 packs the byte in the
    * depth word's top byte; D32 reads the separate stencil line.
    */
  def hzPixelStencilBounds(depthLine: UInt, stLine: UInt, addr: UInt,
                           stAddr: UInt): (UInt, UInt) = {
    val baseW = addr(5, 2)
    val baseB = stAddr(5, 0)
    val sep = depthFormat === 2.U
    def sStencil(s: Int): UInt = {
      val raw = Mux(sep,
        readByte(stLine, (baseB.pad(10) + s.U)(5, 0)),
        readWord(depthLine, (baseW + s.U)(3, 0))(31, 24))
      raw & stencilReadMask
    }
    val s0 = sStencil(0)
    val lo = (1 until 8).foldLeft(s0) { (acc, s) =>
      val v = sStencil(s)
      Mux(s.U < hzSamples && v < acc, v, acc)
    }
    val hi = (1 until 8).foldLeft(s0) { (acc, s) =>
      val v = sStencil(s)
      Mux(s.U < hzSamples && v > acc, v, acc)
    }
    (lo, hi)
  }

  // Stencil-aware Hi-Z reads the separate stencil array only for D32; D24S8
  // already carries each sample's stencil byte in the depth word.
  val hzSepStencil = stencilEnable && sepStencilFmt

  /** True when the tile's masked stencil min/max proves every stored stencil
    * value in the tile fails the configured stencil compare. The tile reject
    * then needs no depth information: no covered sample can pass both tests.
    */
  def stencilTileAllFail(entry: UInt): Bool = {
    val stMin = entry(71, 64)
    val stMax = entry(79, 72)
    val r = stencilRef & stencilReadMask
    Mux(stencilEnable, MuxLookup(stencilFunc, false.B)(Seq(
      0.U -> true.B,
      1.U -> (r >= stMax),
      2.U -> ((r < stMin) || (r > stMax)),
      3.U -> (r > stMax),
      4.U -> (r <= stMin),
      5.U -> ((stMin === stMax) && (stMin === r)),
      6.U -> (r < stMin),
      7.U -> false.B
    )), false.B)
  }

  // ---------------------------------------------------------- configuration
  val isClear = io.cfg.clearMask.orR
  // Per-fragment exported stencil reference opt-in (VK_EXT_shader_stencil_export).
  val cfgStencilRefPerFrag = !isClear &&
    (io.cfg.clearColor0 === "h43494C525354454E".U(64.W)) &&
    (io.cfg.clearColor1 === "h4D41474952454630".U(64.W))
  // G6.5j.4b opt-in atomic config locals: zero/ignored in the default build.
  val atomMode = if (c.ropAtom) io.cfg.atomMode else 0.U(2.W)
  val atomFormat = if (c.ropAtom) io.cfg.atomFormat else 0.U(3.W)
  val atomOp = if (c.ropAtom) io.cfg.atomOp else 0.U(4.W)
  val atomReserved = if (c.ropAtom) io.cfg.atomReserved else false.B
  // G6.5j.4c opt-in 8x MSAA normal-fragment mode locals (constant 0/off in
  // the default build).
  val wide4NormalMode = if (c.ropWide) io.cfg.wide4NormalMode else 0.U(2.W)
  val wide4Reserved = if (c.ropWide) io.cfg.wide4Reserved else false.B
  // Batch 13 G6 full-width ROP breadth config locals (constant 0/off in the
  // default build so the serial ABI/behaviour is untouched).
  val fullCtl = if (c.ropWide) io.cfg.fullCtl else 0.U(32.W)
  val fullExtBlend = if (c.ropWide) fullCtl(0) else false.B
  val fullStencilShadow = if (c.ropWide) fullCtl(1) else false.B
  val fullPartial = if (c.ropWide) fullCtl(2) else false.B
  val fullAliasCheck = if (c.ropWide) fullCtl(3) else false.B
  val fullGroupLanes = if (c.ropWide) fullCtl(5, 4) else 0.U(2.W)
  val fullCtlReserved = if (c.ropWide) fullCtl(31, 6).orR else false.B
  val fullBlendV = if (c.ropWide)
    VecInit(Seq(io.cfg.fullBlend0, io.cfg.fullBlend1,
                io.cfg.fullBlend2, io.cfg.fullBlend3))
  else VecInit(Seq.fill(4)(0.U(32.W)))
  val fullConst = if (c.ropWide) io.cfg.fullConst else 0.U(32.W)
  val fullPartialRaw = if (c.ropWide) io.cfg.fullPartial else 0.U(32.W)
  val fullResolveRaw = if (c.ropWide) io.cfg.fullResolve else 0.U(32.W)
  val fullResolveMaskCfg = fullResolveRaw(7, 0)
  val fullSkipZeroCfg = fullResolveRaw(8)
  val fullResolveReserved = fullResolveRaw(31, 9).orR
  val fullRectX = fullPartialRaw(7, 0)
  val fullRectYCfg = fullPartialRaw(15, 8)
  val fullRectWCfg = fullPartialRaw(23, 16)
  val fullRectHCfg = fullPartialRaw(31, 24)
  val fullRectNonZero = fullPartialRaw =/= 0.U
  val fullRectBad = fullPartial && fullRectNonZero && (
    (fullRectWCfg === 0.U) || (fullRectHCfg === 0.U) ||
    (fullRectX.pad(16) + fullRectWCfg.pad(16) > io.cfg.widthIn.pad(16)) ||
    (fullRectYCfg.pad(16) + fullRectHCfg.pad(16) >
      io.cfg.heightIn.pad(16)))
  def fullExtCfgBad(ent: UInt): Bool = {
    val sf = ent(3, 0)
    val df = ent(7, 4)
    val op = ent(10, 8)
    ent(31, 16).orR || (sf === 15.U) || (df === 15.U) || (op > 4.U)
  }
  val fullExtBad = fullExtBlend && (
    fullExtCfgBad(fullBlendV(0)) ||
    ((io.cfg.colorCount > 1.U) && fullExtCfgBad(fullBlendV(1))) ||
    ((io.cfg.colorCount > 2.U) && fullExtCfgBad(fullBlendV(2))) ||
    ((io.cfg.colorCount > 3.U) && fullExtCfgBad(fullBlendV(3))))
  // Default-profile extended blend word validation (active targets only).
  // A word with bit31 clear must keep bits[30:4] zero (legacy 0..15 only);
  // a marked word validates all four 5-bit factors (0..18) and both 3-bit
  // ops (0..4). The global logic enable/op must agree on every active
  // target. New-profile words cannot combine with the opt-in wide/atom
  // grouping paths (those retain their own legacy/old-full encodings).
  val ext2RawWords = Seq(io.cfg.blendMode(31, 0), io.cfg.blendMode1(31, 0),
                         io.cfg.blendMode2(31, 0), io.cfg.blendMode3(31, 0))
  val ext2Active = (0 until 4).map(t => io.cfg.colorCount > t.U(3.W))
  def ext2WordFieldBad(w: UInt): Bool =
    (w(4, 0) > 18.U) || (w(9, 5) > 18.U) ||
      (w(14, 10) > 18.U) || (w(19, 15) > 18.U) ||
      (w(22, 20) > 4.U) || (w(25, 23) > 4.U)
  val anyExt2Word = (0 until 4).map(t =>
    ext2Active(t) && ext2RawWords(t)(31)).reduce(_ || _)
  val ext2FieldBad = (0 until 4).map { t =>
    val w = ext2RawWords(t)
    val badMarked = w(31) && ext2WordFieldBad(w)
    val badLegacy = !w(31) && w(30, 4).orR
    ext2Active(t) && (badMarked || badLegacy)
  }.reduce(_ || _)
  val anyExt2Logic = (0 until 4).map(t =>
    ext2Active(t) && ext2RawWords(t)(31) && ext2RawWords(t)(30))
    .reduce(_ || _)
  val ext2LogicBad = anyExt2Logic && (0 until 4).map { t =>
    val w = ext2RawWords(t)
    val ok = w(31) && w(30) && (w(29, 26) === ext2RawWords(0)(29, 26))
    ext2Active(t) && !ok
  }.reduce(_ || _)
  val ext2ComboBad = anyExt2Word && (
    (c.ropWide.B && ((io.cfg.wideMode =/= 0.U) || (fullCtl =/= 0.U))) ||
      (c.ropAtom.B && (atomMode =/= 0.U)))
  val fullGroupBad =
    ((fullGroupLanes =/= 0.U) && (io.cfg.wideMode =/= 1.U)) ||
    ((fullGroupLanes === 3.U) &&
      ((io.cfg.wide4Mode =/= 0.U) || (wide4NormalMode =/= 0.U)))
  val atomBad = c.ropAtom.B && (
    (atomMode === 2.U) || (atomMode === 3.U) ||
    ((atomMode === 1.U) && (atomReserved || atomFormat > 5.U ||
                            atomOp > 7.U ||
                            ((atomFormat === 5.U) && (atomOp =/= 0.U) &&
                              (atomOp =/= 1.U) && (atomOp =/= 2.U) &&
                              (atomOp =/= 6.U) && (atomOp =/= 7.U)))))
  // RGBA32F (format 4) is a bounded 128-bit colour target: one active
  // RGBA32F target per job, 1x only, replace/mask-only (blend rejected at
  // pipeline creation), no MSAA resolve. Other active format codes >4 reject.
  val fmt4Target0 = io.cfg.colorFormat === 4.U
  val fmt4Target1 = (io.cfg.colorCount > 1.U) && (io.cfg.colorFormat1 === 4.U)
  val fmt4Target2 = (io.cfg.colorCount > 2.U) && (io.cfg.colorFormat2 === 4.U)
  val fmt4Target3 = (io.cfg.colorCount > 3.U) && (io.cfg.colorFormat3 === 4.U)
  val anyFmt4 = fmt4Target0 || fmt4Target1 || fmt4Target2 || fmt4Target3
  val multipleFmt4 =
    (fmt4Target0 && (fmt4Target1 || fmt4Target2 || fmt4Target3)) ||
    (fmt4Target1 && (fmt4Target2 || fmt4Target3)) ||
    (fmt4Target2 && fmt4Target3)
  def validFmt(f: UInt): Bool = isValidColorFormat(f)
  val badFormatCode =
    (!validFmt(io.cfg.colorFormat)) ||
    ((io.cfg.colorCount > 1.U) && !validFmt(io.cfg.colorFormat1)) ||
    ((io.cfg.colorCount > 2.U) && !validFmt(io.cfg.colorFormat2)) ||
    ((io.cfg.colorCount > 3.U) && !validFmt(io.cfg.colorFormat3))
  // Narrow R8/R8G8 targets are 1x render targets with replace/write-mask
  // semantics only: blending, MSAA, resolve, alpha-to-* and opt-in grouping
  // fault 3 rather than silently falling back.
  val narrowTarget0 =
    (io.cfg.colorCount > 0.U) && isNarrowColorFormat(io.cfg.colorFormat)
  val narrowTarget1 =
    (io.cfg.colorCount > 1.U) && isNarrowColorFormat(io.cfg.colorFormat1)
  val narrowTarget2 =
    (io.cfg.colorCount > 2.U) && isNarrowColorFormat(io.cfg.colorFormat2)
  val narrowTarget3 =
    (io.cfg.colorCount > 3.U) && isNarrowColorFormat(io.cfg.colorFormat3)
  val anyNarrow = narrowTarget0 || narrowTarget1 ||
    narrowTarget2 || narrowTarget3
  // R8/R8G8 retain 1x-only and no-resolve restrictions but now support full
  // write-mask/blend/logic semantics through the generic UNORM path.
  val narrowBlendBad = false.B
  // New extended codes 8..33: reject float-target blending loudly (replace /
  // logic only), secondary 8/16-byte targets, and resolve on the new formats
  // (RGBA32F code 4 keeps its bounded 4x/8x resolve).
  val extNewTarget0 = (io.cfg.colorCount > 0.U) && (io.cfg.colorFormat >= 8.U) && (io.cfg.colorFormat <= 33.U)
  val extNewTarget1 = (io.cfg.colorCount > 1.U) && (io.cfg.colorFormat1 >= 8.U) && (io.cfg.colorFormat1 <= 33.U)
  val extNewTarget2 = (io.cfg.colorCount > 2.U) && (io.cfg.colorFormat2 >= 8.U) && (io.cfg.colorFormat2 <= 33.U)
  val extNewTarget3 = (io.cfg.colorCount > 3.U) && (io.cfg.colorFormat3 >= 8.U) && (io.cfg.colorFormat3 <= 33.U)
  val anyExtNew = extNewTarget0 || extNewTarget1 || extNewTarget2 || extNewTarget3
  val anyExtAny = anyExtNew || anyFmt4
  val cfgMsaa = io.cfg.samples === 4.U || io.cfg.samples === 8.U
  // Extended-source (two-line record) configuration predicate, mirroring the
  // latched version used by the datapath.
  val cfgFmtSeq = Seq(io.cfg.colorFormat, io.cfg.colorFormat1,
                      io.cfg.colorFormat2, io.cfg.colorFormat3)
  val cfgBlendSeq = Seq(io.cfg.blendMode(31, 0), io.cfg.blendMode1(31, 0),
                        io.cfg.blendMode2(31, 0), io.cfg.blendMode3(31, 0))
  val cfgAnyFloatBlend = calcAnyFloatBlend(io.cfg.colorCount, cfgFmtSeq,
                                           cfgBlendSeq)
  val cfgAnyWideMrt = calcAnyWideMrt(io.cfg.colorCount, cfgFmtSeq)
  val cfgAnyWide = (0 until 4).map(t =>
    (io.cfg.colorCount > t.U) && (colorFormatBytes(cfgFmtSeq(t)) > 4.U))
    .reduce(_ || _)
  val extSrcModeCfg = !cfgMsaa && (cfgAnyFloatBlend || cfgAnyWideMrt)
  val extFloatBadList = Seq(
    (extNewTarget0 || fmt4Target0, io.cfg.colorFormat, io.cfg.blendMode(31, 0)),
    (extNewTarget1 || fmt4Target1, io.cfg.colorFormat1, io.cfg.blendMode1(31, 0)),
    (extNewTarget2 || fmt4Target2, io.cfg.colorFormat2, io.cfg.blendMode2(31, 0)),
    (extNewTarget3 || fmt4Target3, io.cfg.colorFormat3, io.cfg.blendMode3(31, 0)))
  // Float-colour blend validation: 1x only (no MSAA), factors 0..14 only
  // (dual-source SRC1 factors 15..18 reject loudly), ops 0..4 already range
  // checked by ext2FieldBad. RGBA32F keeps its existing logic-op rejection.
  val floatFactorBadList = extFloatBadList.map { case (active, fmt, w) =>
    val isFloat = active && fmtIsExtFloat(fmt)
    val marked = w(31) && !w(30)
    val factorBad = marked && (
      (w(4, 0) > 14.U) || (w(9, 5) > 14.U) ||
      (w(14, 10) > 14.U) || (w(19, 15) > 14.U))
    val fmt4LogicBad = (fmt === 4.U) && w(31) && w(30)
    isFloat && (factorBad || fmt4LogicBad)
  }
  val extFloatBlendBad = floatFactorBadList.reduce(_ || _) ||
    (cfgMsaa && cfgAnyFloatBlend) ||
    (extSrcModeCfg && (io.cfg.earlyZ || io.cfg.hizEnable)) ||
    (extSrcModeCfg && (
      (c.ropWide.B && ((io.cfg.wideMode === 1.U) || (fullCtl =/= 0.U))) ||
        (c.ropAtom.B && (atomMode =/= 0.U))))
  val wideMrtMsaaBad = cfgMsaa && cfgAnyWideMrt
  val clearWideMrtBad = isClear && (io.cfg.colorCount > 1.U) && cfgAnyWideMrt
  val extResolveBad = io.cfg.resolveEnable && anyExtNew
  val extAlphaBad = (io.cfg.alphaToCoverage || io.cfg.alphaToOne) && (
    (extNewTarget0 && !fmtIsExtUnorm(io.cfg.colorFormat)) ||
    (extNewTarget1 && !fmtIsExtUnorm(io.cfg.colorFormat1)) ||
    (extNewTarget2 && !fmtIsExtUnorm(io.cfg.colorFormat2)) ||
    (extNewTarget3 && !fmtIsExtUnorm(io.cfg.colorFormat3)))
  def colorAlignBadOf(base: UInt, fmt: UInt): Bool =
    (base & colorAlignMask(fmt).pad(c.addrBits)) =/= 0.U
  val colorAlignBad =
    (io.cfg.colorCount > 0.U) &&
    colorAlignBadOf(io.cfg.colorBase, io.cfg.colorFormat)
  val mrt = io.cfg.colorCount > 1.U
  val mrtColorAlignBad =
    (io.cfg.colorCount > 1.U &&
      colorAlignBadOf(io.cfg.colorBase1, io.cfg.colorFormat1)) ||
    (io.cfg.colorCount > 2.U &&
      colorAlignBadOf(io.cfg.colorBase2, io.cfg.colorFormat2)) ||
    (io.cfg.colorCount > 3.U &&
      colorAlignBadOf(io.cfg.colorBase3, io.cfg.colorFormat3))
  val depthUsed = Mux(isClear, io.cfg.clearMask(1), io.cfg.depthEnable)
  // MSAA arrays are 16 bytes/pixel at 4x and 32 bytes/pixel at 8x, so the
  // base must be aligned to the per-pixel stride: the per-sample words of one
  // pixel then stay inside a single 64-byte line.
  val msaaStrideMask: UInt =
    Mux(io.cfg.samples === 8.U, 31.U(6.W), 15.U(6.W))
  val msaaMode =
    io.cfg.samples === 4.U || io.cfg.samples === 8.U
  val cfgFullCoverageMask: UInt = Mux(io.cfg.samples === 8.U,
    0xFF.U(8.W), Mux(io.cfg.samples === 4.U, 0x0F.U(8.W), 0x01.U(8.W)))
  val fullResolveMaskBad = fullPartial && (
    fullResolveReserved ||
    ((fullResolveMaskCfg =/= 0.U) && (
      !msaaMode ||
      ((fullResolveMaskCfg & ~cfgFullCoverageMask) =/= 0.U))))
  // Every MSAA pixel is N * (4 or 8) bytes; base alignment keeps all samples
  // of one pixel inside one 64-byte line (16/32 bytes for 32-bit formats,
  // 32/64 bytes for RGBA16).
  def msaaColorAlignMask(fmt: UInt): UInt = {
    val bpp = colorFormatBytes(fmt)
    val pbytes = Mux(io.cfg.samples === 8.U, bpp << 3, bpp << 2)
    Mux(isNarrowColorFormat(fmt), 0.U(7.W), (pbytes - 1.U)(6, 0))
  }
  val colorMsaaAlignBad = msaaMode && (
    ((io.cfg.colorCount > 0.U) &&
      (((io.cfg.colorBase & msaaColorAlignMask(io.cfg.colorFormat).pad(c.addrBits)) =/= 0.U))) ||
    (io.cfg.colorCount > 1.U &&
      (((io.cfg.colorBase1 & msaaColorAlignMask(io.cfg.colorFormat1).pad(c.addrBits)) =/= 0.U))) ||
    (io.cfg.colorCount > 2.U &&
      (((io.cfg.colorBase2 & msaaColorAlignMask(io.cfg.colorFormat2).pad(c.addrBits)) =/= 0.U))) ||
    (io.cfg.colorCount > 3.U &&
      (((io.cfg.colorBase3 & msaaColorAlignMask(io.cfg.colorFormat3).pad(c.addrBits)) =/= 0.U))))
  val cfgDepthResolve = io.cfg.resolveDepthMode =/= 0.U
  val cfgStencilResolve = io.cfg.resolveStencilMode =/= 0.U
  // Arrays actually read/written by the job (used for the MSAA alignment
  // checks below; D24S8 packs stencil in the depth word array).
  val depthArrayUsed = Mux(isClear,
    io.cfg.clearMask(1) ||
      ((io.cfg.clearMask(2)) && io.cfg.depthFormat === 1.U),
    io.cfg.depthEnable ||
      (io.cfg.stencilEnable && io.cfg.depthFormat === 1.U) ||
      cfgDepthResolve || (cfgStencilResolve && io.cfg.depthFormat =/= 3.U))
  val stencilArrayUsed =
    io.cfg.stencilEnable || io.cfg.clearMask(2) || cfgStencilResolve
  def fullRangeOverlap(aBase: UInt, aBytes: UInt,
                       bBase: UInt, bBytes: UInt): Bool = {
    val aw = aBase.pad(42)
    val bw = bBase.pad(42)
    val ab = aBytes.pad(42)
    val bb = bBytes.pad(42)
    (aw < bw + bb) && (bw < aw + ab)
  }
  val fullAliasBad: Bool = if (c.ropWide) {
    val pix = (io.cfg.widthIn.pad(32) * io.cfg.heightIn.pad(32))(31, 0)
    val sm = Mux(msaaMode,
      Mux(io.cfg.samples === 8.U, 8.U(32.W), 4.U(32.W)), 1.U(32.W))
    val cb0 = io.cfg.colorBase; val cf0 = io.cfg.colorFormat
    val cb1 = io.cfg.colorBase1; val cf1 = io.cfg.colorFormat1
    val cb2 = io.cfg.colorBase2; val cf2 = io.cfg.colorFormat2
    val cb3 = io.cfg.colorBase3; val cf3 = io.cfg.colorFormat3
    def cbytes(f: UInt): UInt =
      (colorFormatBytes(f) * pix * sm)(31, 0)
    val c0b = cbytes(cf0); val c1b = cbytes(cf1)
    val c2b = cbytes(cf2); val c3b = cbytes(cf3)
    val colPairBad =
      ((io.cfg.colorCount > 1.U) &&
        fullRangeOverlap(cb0, c0b, cb1, c1b)) ||
      ((io.cfg.colorCount > 2.U) &&
        (fullRangeOverlap(cb0, c0b, cb2, c2b) ||
         fullRangeOverlap(cb1, c1b, cb2, c2b))) ||
      ((io.cfg.colorCount > 3.U) &&
        (fullRangeOverlap(cb0, c0b, cb3, c3b) ||
         fullRangeOverlap(cb1, c1b, cb3, c3b) ||
         fullRangeOverlap(cb2, c2b, cb3, c3b)))
    val depthBytes = (pix * sm * 4.U)(31, 0)
    val sepStencil = io.cfg.depthFormat === 2.U && stencilArrayUsed
    val stencilBytes = (pix * sm)(31, 0)
    val depthColBad = depthArrayUsed && (
      fullRangeOverlap(io.cfg.depthBase, depthBytes, cb0, c0b) ||
      ((io.cfg.colorCount > 1.U) &&
        fullRangeOverlap(io.cfg.depthBase, depthBytes, cb1, c1b)) ||
      ((io.cfg.colorCount > 2.U) &&
        fullRangeOverlap(io.cfg.depthBase, depthBytes, cb2, c2b)) ||
      ((io.cfg.colorCount > 3.U) &&
        fullRangeOverlap(io.cfg.depthBase, depthBytes, cb3, c3b)))
    val stColBad = sepStencil && (
      fullRangeOverlap(io.cfg.stencilBase, stencilBytes, cb0, c0b) ||
      ((io.cfg.colorCount > 1.U) &&
        fullRangeOverlap(io.cfg.stencilBase, stencilBytes, cb1, c1b)) ||
      ((io.cfg.colorCount > 2.U) &&
        fullRangeOverlap(io.cfg.stencilBase, stencilBytes, cb2, c2b)) ||
      ((io.cfg.colorCount > 3.U) &&
        fullRangeOverlap(io.cfg.stencilBase, stencilBytes, cb3, c3b)) ||
      (depthArrayUsed &&
        fullRangeOverlap(io.cfg.stencilBase, stencilBytes,
                         io.cfg.depthBase, depthBytes)))
    def outVsSrc(rb: UInt, bytes: UInt): Bool =
      fullRangeOverlap(rb, bytes, cb0, c0b) ||
      ((io.cfg.colorCount > 1.U) &&
        fullRangeOverlap(rb, bytes, cb1, c1b)) ||
      ((io.cfg.colorCount > 2.U) &&
        fullRangeOverlap(rb, bytes, cb2, c2b)) ||
      ((io.cfg.colorCount > 3.U) &&
        fullRangeOverlap(rb, bytes, cb3, c3b)) ||
      (depthArrayUsed &&
        fullRangeOverlap(rb, bytes, io.cfg.depthBase, depthBytes)) ||
      (sepStencil &&
        fullRangeOverlap(rb, bytes, io.cfg.stencilBase, stencilBytes))
    val r0 = io.cfg.resolveBase; val r1 = io.cfg.resolveBase1
    val r2 = io.cfg.resolveBase2; val r3 = io.cfg.resolveBase3
    def resolveBytes(f: UInt): UInt =
      (colorFormatBytes(f) * pix)(31, 0)
    val ro0 = resolveBytes(io.cfg.colorFormat)
    val ro1 = resolveBytes(io.cfg.colorFormat1)
    val ro2 = resolveBytes(io.cfg.colorFormat2)
    val ro3 = resolveBytes(io.cfg.colorFormat3)
    val rOn0 = io.cfg.resolveEnable && msaaMode &&
      !(fullSkipZeroCfg && r0 === 0.U)
    val rOn1 = io.cfg.resolveEnable && msaaMode &&
      (io.cfg.colorCount > 1.U) && !(fullSkipZeroCfg && r1 === 0.U)
    val rOn2 = io.cfg.resolveEnable && msaaMode &&
      (io.cfg.colorCount > 2.U) && !(fullSkipZeroCfg && r2 === 0.U)
    val rOn3 = io.cfg.resolveEnable && msaaMode &&
      (io.cfg.colorCount > 3.U) && !(fullSkipZeroCfg && r3 === 0.U)
    val drOn = (io.cfg.resolveDepthMode =/= 0.U) && msaaMode &&
      !(fullSkipZeroCfg && io.cfg.resolveDepthBase === 0.U)
    val srOn = (io.cfg.resolveStencilMode =/= 0.U) && msaaMode &&
      !(fullSkipZeroCfg && io.cfg.resolveStencilBase === 0.U)
    val dresBytes = (pix * 4.U)(31, 0)
    val sresBytes = pix
    val colorResBad =
      (rOn0 && (outVsSrc(r0, ro0) ||
        (rOn1 && fullRangeOverlap(r0, ro0, r1, ro1)) ||
        (rOn2 && fullRangeOverlap(r0, ro0, r2, ro2)) ||
        (rOn3 && fullRangeOverlap(r0, ro0, r3, ro3)) ||
        (drOn && fullRangeOverlap(r0, ro0, io.cfg.resolveDepthBase,
                                  dresBytes)) ||
        (srOn && fullRangeOverlap(r0, ro0, io.cfg.resolveStencilBase,
                                  sresBytes)))) ||
      (rOn1 && (outVsSrc(r1, ro1) ||
        (rOn2 && fullRangeOverlap(r1, ro1, r2, ro2)) ||
        (rOn3 && fullRangeOverlap(r1, ro1, r3, ro3)) ||
        (drOn && fullRangeOverlap(r1, ro1, io.cfg.resolveDepthBase,
                                  dresBytes)) ||
        (srOn && fullRangeOverlap(r1, ro1, io.cfg.resolveStencilBase,
                                  sresBytes)))) ||
      (rOn2 && (outVsSrc(r2, ro2) ||
        (rOn3 && fullRangeOverlap(r2, ro2, r3, ro3)) ||
        (drOn && fullRangeOverlap(r2, ro2, io.cfg.resolveDepthBase,
                                  dresBytes)) ||
        (srOn && fullRangeOverlap(r2, ro2, io.cfg.resolveStencilBase,
                                  sresBytes)))) ||
      (rOn3 && (outVsSrc(r3, ro3) ||
        (drOn && fullRangeOverlap(r3, ro3, io.cfg.resolveDepthBase,
                                  dresBytes)) ||
        (srOn && fullRangeOverlap(r3, ro3, io.cfg.resolveStencilBase,
                                  sresBytes))))
    val dresBad = drOn && (outVsSrc(io.cfg.resolveDepthBase, dresBytes) ||
      (srOn && fullRangeOverlap(io.cfg.resolveDepthBase, dresBytes,
                                io.cfg.resolveStencilBase, sresBytes)))
    val sresBad = srOn && outVsSrc(io.cfg.resolveStencilBase, sresBytes)
    colPairBad || depthColBad || stColBad || colorResBad || dresBad || sresBad
  } else false.B
  val depthMsaaAlignBad = msaaMode && (
    (depthArrayUsed && ((io.cfg.depthBase & msaaStrideMask) =/= 0.U)) ||
    (io.cfg.depthFormat === 2.U && stencilArrayUsed &&
      ((io.cfg.stencilBase & msaaStrideMask) =/= 0.U)))
  def resolveAlignBad(base: UInt, fmt: UInt): Bool =
    (base & colorAlignMask(fmt).pad(c.addrBits)) =/= 0.U
  val badConfig =
    (io.cfg.widthIn === 0.U) || (io.cfg.widthIn > MaxDim.U) ||
    (io.cfg.heightIn === 0.U) || (io.cfg.heightIn > MaxDim.U) ||
    (io.cfg.samples =/= 1.U && io.cfg.samples =/= 4.U &&
     io.cfg.samples =/= 8.U) ||
    (io.cfg.colorCount > 4.U) ||
    colorAlignBad || mrtColorAlignBad || colorMsaaAlignBad || depthMsaaAlignBad ||
    (depthUsed && Mux(io.cfg.depthFormat === 3.U,
                       io.cfg.depthBase(0) =/= 0.U,
                       io.cfg.depthBase(1, 0) =/= 0.U)) ||
    (!isClear && io.cfg.fragBase(5, 0) =/= 0.U) ||
    (io.cfg.queryAddr =/= 0.U && io.cfg.queryAddr(2, 0) =/= 0.U) ||
    (cfgDepthResolve && io.cfg.resolveDepthBase(1, 0) =/= 0.U) ||
    (io.cfg.resolveEnable &&
      (resolveAlignBad(io.cfg.resolveBase, io.cfg.colorFormat) ||
       (io.cfg.colorCount > 1.U &&
        resolveAlignBad(io.cfg.resolveBase1, io.cfg.colorFormat1)) ||
       (io.cfg.colorCount > 2.U &&
        resolveAlignBad(io.cfg.resolveBase2, io.cfg.colorFormat2)) ||
       (io.cfg.colorCount > 3.U &&
        resolveAlignBad(io.cfg.resolveBase3, io.cfg.colorFormat3))))
  // Conservative Hi-Z pyramid geometry: 8x8 base plus 16x16 and 32x32
  // reduction levels. The base table holds 256 entries (up to 128x128); the
  // reduction levels are strictly smaller (<=64 and <=16 entries), so the
  // base bound also bounds the whole table. A larger eligible early-Z job
  // faults 3 rather than silently falling back.
  val cfgHzTilesX = (io.cfg.widthIn + 7.U) >> 3
  val cfgHzTilesY = (io.cfg.heightIn + 7.U) >> 3
  val cfgHzTileCount = cfgHzTilesX.pad(32) * cfgHzTilesY.pad(32)
  val cfgHzTiles1X = (cfgHzTilesX + 1.U) >> 1
  val cfgHzTiles1Y = (cfgHzTilesY + 1.U) >> 1
  val cfgHzTile1Count = cfgHzTiles1X.pad(32) * cfgHzTiles1Y.pad(32)
  val cfgHzTiles2X = (cfgHzTiles1X + 1.U) >> 1
  val cfgHzTiles2Y = (cfgHzTiles1Y + 1.U) >> 1
  val cfgHzTile2Count = cfgHzTiles2X.pad(32) * cfgHzTiles2Y.pad(32)
  // Stencil-aware early-Z (1x/4x/8x) is conservative only when the stencil
  // attachment cannot change during the pass: with the write mask zero or
  // every configured stencil operation KEEP, the late-Z ROP's stencil write
  // is a guaranteed no-op, so a fragment that fails the initial stencil or
  // depth test can be rejected without losing any observable state update.
  // Any mutating stencil op combination faults 3 loudly (the ICD defers
  // early-Z for such pipelines and renders through the late ROP).
  val stencilNoWrite =
    (io.cfg.stencilWriteMask === 0.U) ||
    ((io.cfg.stencilSfail === 0.U) && (io.cfg.stencilZfail === 0.U) &&
     (io.cfg.stencilZpass === 0.U))
  // Conservative Hi-Z is defined for the test-only early-Z path with a
  // monotone depth compare, no clear/resolve and an invariant stencil state.
  // Non-monotone compares (NEVER/EQUAL/NOTEQUAL) and mutating stencil ops
  // fault 3 loudly rather than silently disabling Hi-Z; the ICD keeps its
  // exact per-fragment early-Z path for those compares and defers mutating
  // stencil pipelines to late-Z.
  val stencilShadowOk = c.ropWide.B && fullStencilShadow
  val stencilTileRejectEnabled =
    !(stencilShadowOk && io.cfg.stencilEnable && !stencilNoWrite)
  val hzCfgOk = io.cfg.earlyZ && io.cfg.depthEnable &&
    !io.cfg.depthWrite &&
    (!io.cfg.stencilEnable || stencilNoWrite ||
      (stencilShadowOk && io.cfg.stencilSfail === 0.U &&
       io.cfg.stencilZfail === 0.U)) &&
    !io.cfg.clearMask.orR &&
    !io.cfg.resolveEnable &&
    (io.cfg.depthFunc === 0.U || io.cfg.depthFunc === 1.U ||
     io.cfg.depthFunc === 2.U || io.cfg.depthFunc === 4.U ||
     io.cfg.depthFunc === 5.U) &&
    cfgHzTileCount <= HzTileCapacity.U
  // 4x/8x MSAA supports all four ROP v2 colour formats (RGBA8, RGB10A2,
  // sRGB8_ALPHA8 and 64-bit RGBA16) and D24S8/D32 stencil. A resolve requires
  // 4x/8x; stencil with the stencil-less D24 format and unsupported resolve
  // modes are rejected loudly instead of silently falling back.
  val cfgFmtNoStencil = io.cfg.depthFormat === 0.U ||
    io.cfg.depthFormat === 3.U || io.cfg.depthFormat === 4.U
  val cfgFmtS8 = io.cfg.depthFormat === 5.U
  val cfgFmtNew = io.cfg.depthFormat > 2.U
  val unsupported = ((io.cfg.stencilEnable || io.cfg.clearMask(2)) &&
                     cfgFmtNoStencil) ||
    (cfgFmtS8 && (io.cfg.depthEnable || io.cfg.depthWrite ||
                  io.cfg.clearMask(1) || io.cfg.depthBoundsEnable)) ||
    io.cfg.depthFormat > 5.U ||
    badFormatCode ||
    // RGBA32F: 1x blend/replace or bounded 4x/8x MSAA replace; multiple
    // RGBA32F targets allowed at 1x (line-1 source slots) but not with MSAA
    // or batched multi-target clear; depth/stencil resolve and alpha-to-*
    // reject loudly.
    (anyFmt4 && ((multipleFmt4 && cfgMsaa) ||
      (io.cfg.resolveEnable && !cfgMsaa) ||
      cfgDepthResolve || cfgStencilResolve ||
      io.cfg.alphaToCoverage || io.cfg.alphaToOne ||
      (isClear && (io.cfg.colorCount > 1.U)))) ||
    extFloatBlendBad || extResolveBad || extAlphaBad ||
    clearWideMrtBad ||
    // R8/R8G8 are 1x replace/mask colour targets: no blend/logic word,
    // MSAA, resolve, alpha-to-* or opt-in full/wide grouping.
    (anyNarrow && (cfgMsaa || io.cfg.resolveEnable ||
      cfgDepthResolve || cfgStencilResolve ||
      io.cfg.alphaToCoverage || io.cfg.alphaToOne || narrowBlendBad ||
      (c.ropWide.B && fullCtl =/= 0.U))) ||
    // A zero-colour job has no colour target to clear or resolve.
    (io.cfg.colorCount === 0.U &&
      (io.cfg.clearMask(0) || io.cfg.resolveEnable)) ||
    (cfgFmtNew && (cfgMsaa ||
      io.cfg.resolveEnable || cfgDepthResolve || cfgStencilResolve ||
      (c.ropWide.B && (io.cfg.wideMode === 1.U || fullCtl =/= 0.U)) ||
      (c.ropAtom.B && atomMode === 1.U))) ||
    (io.cfg.resolveEnable && !cfgMsaa) ||
    ((cfgDepthResolve || cfgStencilResolve) && !cfgMsaa) ||
    io.cfg.resolveDepthMode > 4.U ||
    io.cfg.resolveStencilMode > 4.U ||
    io.cfg.resolveStencilMode === 2.U ||
    (cfgStencilResolve && io.cfg.depthFormat === 0.U) ||
    // G6.9 MRT: secondary 8/16-byte targets are supported on the 1x
    // two-line record path (line 1 has one 16-byte source slot per target);
    // MSAA keeps the legacy two-line layout and rejects them loudly.
    (mrt && wideMrtMsaaBad) ||
    // G6.3/G6.3f early-Z is the bounded 1x/4x/8x test-only pass. All eight
    // stencil compares/read masks on D24S8/D32S8 apply when the attachment is
    // invariant across the pass (no effective stencil write); mutating
    // stencil ops are rejected loudly rather than dropping their writes. All
    // eight depth compares are tested exactly per fragment/sample here; Hi-Z
    // separately stays restricted to monotone depth compares.
    (io.cfg.earlyZ &&
      ((io.cfg.stencilEnable && !stencilNoWrite && !stencilShadowOk) ||
       io.cfg.clearMask.orR || io.cfg.resolveEnable ||
       cfgDepthResolve || cfgStencilResolve)) ||
    // G6.3b/G6.3f Hi-Z: monotone depth and invariant stencil (when enabled)
    // on the test-only path; every other combination faults loudly.
    (io.cfg.hizEnable && !hzCfgOk) ||
    // G6.9b: the early-Z pass is depth-test-only and never updates the query
    // counter; arming a query address on it is a loud configuration error.
    (io.cfg.earlyZ && io.cfg.queryAddr =/= 0.U) ||
    // G6.5h: alpha-to-coverage/alpha-to-one are 4x/8x MSAA fragment-job
    // features; 1x/other counts, clear and early-Z jobs fault loudly.
    ((io.cfg.alphaToCoverage || io.cfg.alphaToOne) &&
      (!cfgMsaa || isClear || io.cfg.earlyZ)) ||
    // G6.5j wide profile selector: reserved modes 2/3 and mode 1 on a
    // build compiled without the opt-in profile fault 3 loudly.
    (io.cfg.wideMode > 1.U) ||
    ((io.cfg.wideMode === 1.U) && !c.ropWide.B) ||
    // The opt-in wide/grouping profiles assume depth formats 0..2; S8
    // stencil-only stays on the exact serial default path.
    ((io.cfg.wideMode === 1.U) && (io.cfg.depthFormat === 3.U)) ||
    ((io.cfg.wideMode === 1.U) && (io.cfg.wideGroup > 1.U)) ||
    // G6.5j.3 wide early-Z selector: mode 3 reserved under wide profile;
    // mode 0 keeps the serial fallback and is ignored when wide mode is off.
    ((io.cfg.wideMode === 1.U) && (io.cfg.wide3Mode > 2.U)) ||
    // G6.5j.4a wide MSAA/Hi-Z selector: mode 3 reserved under wide profile;
    // mode 0 keeps the serial fallback/ignored selector when wide mode is off.
    ((io.cfg.wideMode === 1.U) && (io.cfg.wide4Mode > 2.U)) ||
    // G6.5j.4c wide 8x MSAA normal selector: mode 3, reserved ROP_WIDE4_CTL
    // bits [31:4], and simultaneous early-Z/normal selectors fault 3 under
    // wide mode 1; every selector is ignored when wide mode is 0.
    ((io.cfg.wideMode === 1.U) && (wide4NormalMode > 2.U)) ||
    ((io.cfg.wideMode === 1.U) && wide4Reserved) ||
    ((io.cfg.wideMode === 1.U) && (io.cfg.wide4Mode =/= 0.U) &&
      (wide4NormalMode =/= 0.U)) ||
    // G6.5j.4b opt-in atomic selector: reserved modes/formats/ops/bits fault
    // 3 before touching memory. Mode 0 ignores the format/op fields.
    atomBad ||
    // Batch 13: atom mode 1 rejects unsupported attachment/job combinations
    // loudly instead of silently falling back to the serial ROP.
    (c.ropAtom.B && (atomMode === 1.U) && !atomBad &&
      ((io.cfg.colorFormat =/= 0.U) || (io.cfg.colorCount =/= 1.U) ||
       (io.cfg.samples =/= 1.U) || (io.cfg.depthFormat === 3.U) ||
       isClear || io.cfg.earlyZ ||
       io.cfg.hizEnable || io.cfg.resolveEnable || cfgDepthResolve ||
       cfgStencilResolve || io.cfg.alphaToCoverage || io.cfg.alphaToOne)) ||
    // Batch 13 G6 full-width ROP breadth controls: reserved bits/encodings,
    // unsupported extended blend configs, invalid partial rects/masks and
    // attachment aliasing fault 3 before memory.
    (c.ropWide.B && (fullCtlReserved || fullGroupBad || fullExtBad ||
      fullRectBad || fullResolveMaskBad ||
      (fullAliasCheck && fullAliasBad))) ||
    (c.ropWide.B && anyExtAny &&
      ((io.cfg.wideMode === 1.U) || (c.ropWide.B && fullCtl =/= 0.U))) ||
    ext2FieldBad || ext2LogicBad || ext2ComboBad

  // ------------------------------------------------------ fast-clear pattern
  val clearFmt4Words = Seq(
    clearColor0(31, 0), clearColor0(63, 32),
    clearColor1(31, 0), clearColor1(63, 32))
  val clrColor4Data = VecInit(Seq.tabulate(16)(i =>
    clearColor0V(clrPhase))).asUInt
  val clrColor8Data = VecInit(Seq.tabulate(16)(
    i => if (i % 2 == 0) clearColor0V(clrPhase)
         else clearColor1(31, 0))).asUInt
  val clrColor16Data = VecInit(Seq.tabulate(16)(
    i => clearFmt4Words(i % 4))).asUInt
  // 1-byte R8 and 2-byte R8G8 clears fill the 64-byte line with the low
  // bytes of the active target's clear word (R, or R then G).
  val clrColorR8Data = VecInit(Seq.fill(64)(
    clearColor0V(clrPhase)(7, 0))).asUInt
  val clrColorR8G8Data = VecInit(Seq.tabulate(64)(
    i => if ((i & 1) == 0) clearColor0V(clrPhase)(7, 0)
         else clearColor0V(clrPhase)(15, 8))).asUInt
  val clrDepthData = VecInit(Seq.fill(16)(clrDepth)).asUInt
  val clrDepth16Data = VecInit(Seq.fill(16)(
    Cat(clrDepth(15, 0), clrDepth(15, 0)))).asUInt
  val clrPackedStencilData =
    VecInit(Seq.fill(16)(Cat(clrStencil, 0.U(24.W)))).asUInt
  val clrStencilData = VecInit(Seq.fill(64)(clrStencil)).asUInt

  // Byte-count shifts for the clear length: RGBA8/RGBA16 colour, D24/D32
  // depth, and packed D24S8 vs separate u8 stencil. MSAA multiplies colour
  // and depth by N (N*4 bytes/pixel) and separate stencil by N bytes/pixel.
  def clrColorShift(m: Bool, is8: Bool, fmt: UInt): UInt = {
    val bpp = colorFormatBytes(fmt)
    val logB = Mux(bpp === 1.U(32.W), 0.U(4.W),
               Mux(bpp === 2.U(32.W), 1.U(4.W),
                 Mux(bpp === 4.U(32.W), 2.U(4.W),
                   Mux(bpp === 8.U(32.W), 3.U(4.W), 4.U(4.W)))))
    logB + Mux(m, Mux(is8, 3.U(4.W), 2.U(4.W)), 0.U(4.W))
  }
  def clrDepthShift(m: Bool, is8: Bool, fmt: UInt): UInt =
    Mux(fmt === 3.U, 1.U, Mux(m, Mux(is8, 5.U, 4.U), 2.U))
  def clrStencilShift(m: Bool, is8: Bool, sep: Bool): UInt =
    Mux(sep, Mux(m, Mux(is8, 3.U, 2.U), 0.U),
             Mux(m, Mux(is8, 5.U, 4.U), 2.U))

  val AllBytes = "hFFFFFFFFFFFFFFFF".U(64.W)
  val Depth24Mask = "h7777777777777777".U(64.W)
  val StencilPackedMask = "h8888888888888888".U(64.W)
  val StencilByteMask = "hFFFFFFFFFFFFFFFF".U(64.W) // one byte per pixel

  // Clear phases: 0..3 colour target `clrPhase`, 4 depth, 5 stencil.
  val clrIsColor = clrPhase < 4.U
  val clrFieldMask = Mux(clrIsColor, AllBytes,
    Mux(clrPhase === 4.U,
      Mux(depthFormat === 2.U || depthFmtD16, AllBytes, Depth24Mask),
      Mux(depthFormat === 1.U, StencilPackedMask, StencilByteMask)))
  val clrFmt = colorFormatV(clrPhase(1, 0))
  val clrBpp = colorFormatBytes(clrFmt)
  val clrData = Mux(clrIsColor,
    Mux(clrBpp === 1.U(32.W), clrColorR8Data,
      Mux(clrBpp === 2.U(32.W), clrColorR8G8Data,
        Mux(clrBpp === 4.U(32.W), clrColor4Data,
          Mux(clrBpp === 8.U(32.W), clrColor8Data, clrColor16Data)))),
    Mux(clrPhase === 4.U,
      Mux(depthFmtD16, clrDepth16Data, clrDepthData),
      Mux(depthFormat === 1.U, clrPackedStencilData, clrStencilData)))

  def clrValidMask: UInt = {
    val start = Mux(clrAddr < clrBase, (clrBase - clrAddr)(6, 0), 0.U(7.W))
    val end = Mux(clrAddr + 64.U > clrEnd, (clrEnd - clrAddr)(6, 0), 64.U(7.W))
    val fromStart = (~0.U(64.W) << start)(63, 0)
    val belowEnd = (Fill(64, 1.U) >> (64.U - end))(63, 0)
    fromStart & belowEnd
  }

  def startClear(p: UInt, base: UInt, bytes: UInt): Unit = {
    clrPhase := p
    clrBase := base
    clrBytes := bytes
    clrAddr := alignDown64(base)
    clrEnd := base + bytes.pad(c.addrBits)
    state := sClearWr
  }

  def stencilClearBase: UInt =
    Mux(sepStencilFmt, stencilBase, depthBase)
  def stencilClearBytes: UInt =
    clrNpix << clrStencilShift(msaa, msaa8, sepStencilFmt)

  // Partial-rectangle cursor helpers (arbitrary x/y/w/h). Row-band and full
  // rectangles keep the original contiguous linear paths/cycles.
  def resolveRestart(): Unit = {
    resolvePix := fullResolveStart
    when(full2D) {
      rectCurX := fullRectXReg.pad(32)
      rectCurY := fullRectY.pad(32)
    }
  }
  def resolveDone: Bool =
    Mux(full2D,
      (rectCurX + 1.U === fullRectXReg.pad(32) + fullRectWReg.pad(32)) &&
      (rectCurY + 1.U === fullRectY.pad(32) + fullRectRows.pad(32)),
      resolvePix + 1.U === fullResolveEnd)
  def resolveAdvance(): Unit = {
    when(full2D) {
      when(rectCurX + 1.U === fullRectXReg.pad(32) + fullRectWReg.pad(32)) {
        rectCurX := fullRectXReg.pad(32)
        rectCurY := rectCurY + 1.U
        resolvePix := ((rectCurY + 1.U) * width.pad(32) +
          fullRectXReg.pad(32))(31, 0)
      }.otherwise {
        rectCurX := rectCurX + 1.U
        resolvePix := resolvePix + 1.U
      }
    }.otherwise {
      resolvePix := resolvePix + 1.U
    }
  }
  def clearRowShift(p: UInt): UInt =
    Mux(p < 4.U, clrColorShift(msaa, msaa8, colorFormatV(p(1, 0))),
      Mux(p === 4.U, clrDepthShift(msaa, msaa8, depthFormat),
        clrStencilShift(msaa, msaa8, sepStencilFmt)))
  def clearRowBase(p: UInt): UInt =
    Mux(p < 4.U, colorBaseV(p(1, 0)),
      Mux(p === 4.U, depthBase, stencilClearBase))
  def startClearRow(p: UInt, row: UInt): Unit = {
    val sh = clearRowShift(p)
    val rowPix = ((fullRectY.pad(32) + row.pad(16).pad(32)) *
      width.pad(32) + fullRectXReg.pad(32))(31, 0)
    val base = clearRowBase(p) + (rowPix << sh).pad(c.addrBits)
    val bytes = (fullRectWReg.pad(32) << sh)(31, 0)
    startClear(p, base, bytes)
  }
  def startClearPhase(p: UInt): Unit = {
    when(clr2D) {
      startClearRow(p, 0.U)
    }.otherwise {
      val clrStartPix = Mux(fullRectActive,
        (fullRectY.pad(32) * width.pad(32))(31, 0), 0.U(32.W))
      val clrPixLatched = (width.pad(32) *
        Mux(fullRectActive, fullRectRows, height).pad(32))(31, 0)
      val sh = clearRowShift(p)
      startClear(p, clearRowBase(p) +
        (clrStartPix << sh).pad(c.addrBits),
        clrPixLatched << sh)
    }
  }

  // ------------------------------------------- G6.5j.4b atomic group helpers
  def aPixelOf(k: Int): UInt =
    (aY(k).pad(32) * width.pad(32) + aX(k).pad(32))(31, 0)
  def aColorAddrOf(k: Int): UInt =
    colorBaseV(0) + (aPixelOf(k) << atomStrideShift).pad(c.addrBits)
  val aColorLineV = VecInit((0 until 4).map(k =>
    alignDown64(aColorAddrOf(k))))
  val aWordIdxV = VecInit((0 until 4).map(k => aColorAddrOf(k)(5, 2)))
  val aOffV = VecInit((0 until 4).map(k => aColorAddrOf(k)(5, 0)))
  val aPixelV = VecInit((0 until 4).map(k => aPixelOf(k)))
  def aSameColor(k: Int, j: Int): Bool = aColorLineV(k) === aColorLineV(j)
  def aSamePixel(k: Int, j: Int): Bool = aPixelV(k) === aPixelV(j)
  val aFirstV = VecInit((0 until 4).map(k =>
    (0 until k).map(j => !aSameColor(k, j)).reduceOption(_ && _)
      .getOrElse(true.B)))

  // ---------------------------------------------------------------- control
  switch(state) {
    is(sIdle) {
      when(io.start && !busy) {
        val npix = io.cfg.widthIn * io.cfg.heightIn
        fragBase := io.cfg.fragBase
        colorBase := io.cfg.colorBase
        depthBase := io.cfg.depthBase
        stencilBase := io.cfg.stencilBase
        fragCount := io.cfg.fragCount
        width := io.cfg.widthIn
        height := io.cfg.heightIn
        depthEnable := io.cfg.depthEnable
        depthWrite := io.cfg.depthWrite
        depthFunc := io.cfg.depthFunc
        blendMode := io.cfg.blendMode(31, 0)
        writeMask := io.cfg.writeMask
        colorFormat := io.cfg.colorFormat
        depthFormat := io.cfg.depthFormat
        stencilEnable := io.cfg.stencilEnable
        stencilFunc := io.cfg.stencilFunc
        stencilRef := io.cfg.stencilRef
        stencilRefPerFrag := cfgStencilRefPerFrag
        stencilReadMask := io.cfg.stencilReadMask
        stencilWriteMask := io.cfg.stencilWriteMask
        stencilSfail := io.cfg.stencilSfail
        stencilZfail := io.cfg.stencilZfail
        stencilZpass := io.cfg.stencilZpass
        clearMask := io.cfg.clearMask
        clearColor0 := io.cfg.clearColor0
        clearColor1 := io.cfg.clearColor1
        clearDepth := io.cfg.clearDepth
        clearStencil := io.cfg.clearStencil
        samples := io.cfg.samples
        sampleMask := io.cfg.sampleMask
        alphaToCoverage := io.cfg.alphaToCoverage
        alphaToOne := io.cfg.alphaToOne
        resolveBase := io.cfg.resolveBase
        resolveBaseV := VecInit(Seq(io.cfg.resolveBase, io.cfg.resolveBase1,
                                    io.cfg.resolveBase2, io.cfg.resolveBase3))
        resolveEnable := io.cfg.resolveEnable
        resolveTarget := 0.U
        latDepthResolveMode := io.cfg.resolveDepthMode
        latStencilResolveMode := io.cfg.resolveStencilMode
        latDepthResolveBase := io.cfg.resolveDepthBase
        latStencilResolveBase := io.cfg.resolveStencilBase
        earlyZ := io.cfg.earlyZ
        countOut := io.cfg.countOut
        depthBoundsEnable := io.cfg.depthBoundsEnable
        depthBoundsMin := io.cfg.depthBoundsMin
        depthBoundsMax := io.cfg.depthBoundsMax
        depthBias := io.cfg.depthBias
        hizEnable := io.cfg.hizEnable
        queryAddr := io.cfg.queryAddr
        querySamples := 0.U
        queryLast := 0.U
        queryLine := 0.U
        colorCount := io.cfg.colorCount
        colorBaseV := VecInit(Seq(io.cfg.colorBase, io.cfg.colorBase1,
                                  io.cfg.colorBase2, io.cfg.colorBase3))
        colorFormatV := VecInit(Seq(io.cfg.colorFormat, io.cfg.colorFormat1,
                                    io.cfg.colorFormat2, io.cfg.colorFormat3))
        blendModeV := VecInit(Seq(io.cfg.blendMode(31, 0),
                                  io.cfg.blendMode1(31, 0),
                                  io.cfg.blendMode2(31, 0),
                                  io.cfg.blendMode3(31, 0)))
        latExtConst := Cat(io.cfg.blendMode1(63, 32),
                           io.cfg.blendMode(63, 32))
        writeMaskV := VecInit(Seq(io.cfg.writeMask, io.cfg.writeMask1,
                                  io.cfg.writeMask2, io.cfg.writeMask3))
        clearColor0V := VecInit(Seq(io.cfg.clearColor0(31, 0),
                                    io.cfg.clearColor0_1,
                                    io.cfg.clearColor0_2,
                                    io.cfg.clearColor0_3))
        colorIdx := 0.U
        zHzTiles := 0.U
        zHzTilesRejected := 0.U
        zHzFragsSkipped := 0.U
        zHzCycles := 0.U
        zHzL1Tiles := 0.U
        zHzL1TilesRejected := 0.U
        zHzL2Tiles := 0.U
        zHzL2TilesRejected := 0.U
        zHzLevels := 0.U
        hzRejectedMask := 0.U
        hzL1RejectedMask := 0.U
        hzL2RejectedMask := 0.U
        hzActive := false.B
        hzRedInit := false.B
        hzChild := 0.U
        when(io.cfg.earlyZ) {
          zTested := io.cfg.fragCount
          zRejected := 0.U
          zShaded := 0.U
          zCycles := 0.U
        }
        fragLine := 0.U
        fragSideLine := 0.U
        fragExtLine := 0.U
        fragCoverage := 0.U
        samplePass := 0.U
        sampleStencilDirty := 0.U
        for (s <- 0 until 8) { sampleStencilNew(s) := 0.U }
        clrNpix := (io.cfg.widthIn.pad(32) *
          Mux(fullPartial && fullRectNonZero, fullRectHCfg.pad(16),
              io.cfg.heightIn).pad(32))(31, 0)
        clrMask := io.cfg.clearMask
        clrColor0 := io.cfg.clearColor0
        clrColor1 := io.cfg.clearColor1
        clrDepth := io.cfg.clearDepth
        clrStencil := io.cfg.clearStencil
        clrPhase := 0.U
        idx := 0.U
        passed := 0.U
        cleared := 0.U
        clearLines := 0.U
        cycles := 0.U
        // G6.5j precompute pair-path eligibility from the job configuration.
        val cfgWideOk = c.ropWide.B && (io.cfg.wideMode === 1.U)
        val fullExtBlendJob = c.ropWide.B && fullExtBlend
        val fullGroupJob = c.ropWide.B && (fullGroupLanes =/= 0.U)
        val fullShadowJob = c.ropWide.B && fullStencilShadow
        val cfgWideEligible =
          cfgWideOk && !cfgStencilRefPerFrag &&
          !isClear && !io.cfg.earlyZ && !io.cfg.hizEnable &&
          !msaaMode && !io.cfg.resolveEnable &&
          !cfgDepthResolve && !cfgStencilResolve &&
          io.cfg.colorCount === 1.U &&
          (io.cfg.colorFormat =/= 4.U) &&
          !isNarrowColorFormat(io.cfg.colorFormat) &&
          !fullGroupJob
        val cfgWidePair =
          cfgWideEligible && (io.cfg.wideGroup === 0.U) &&
          io.cfg.fragCount >= 2.U
        val cfgWideQuad =
          cfgWideEligible && (io.cfg.wideGroup === 1.U) &&
          io.cfg.fragCount >= 4.U
        // G6.5j.3 opt-in bounded early-Z pairing: only 1x non-Hi-Z early-Z
        // jobs are wide-eligible; Hi-Z/MSAA/ineligible jobs keep the exact
        // serial path and report fallback evidence.
        val cfgWide3Ok = c.ropWide.B && (io.cfg.wideMode === 1.U) &&
          (io.cfg.wide3Mode =/= 0.U)
        val cfgWide3Eligible =
          cfgWide3Ok && !cfgStencilRefPerFrag && io.cfg.earlyZ && !isClear &&
          (io.cfg.samples === 1.U) && !io.cfg.hizEnable &&
          !io.cfg.resolveEnable && !cfgDepthResolve && !cfgStencilResolve &&
          (io.cfg.colorFormat =/= 4.U) &&
          !isNarrowColorFormat(io.cfg.colorFormat) &&
          !fullGroupJob && !fullShadowJob
        val cfgWide3Pair =
          cfgWide3Eligible && (io.cfg.wide3Mode === 1.U) &&
          io.cfg.fragCount >= 2.U
        val cfgWide3Quad =
          cfgWide3Eligible && (io.cfg.wide3Mode === 2.U) &&
          io.cfg.fragCount >= 4.U
        // G6.5j.4a opt-in bounded 4x MSAA early-Z/Hi-Z grouping: only
        // in-bounds full 4x MSAA early-Z fragment groups with optional Hi-Z
        // are wide-eligible; clear/resolve/MRT/other jobs stay serial.
        val cfgWide4EarlyOk = c.ropWide.B && (io.cfg.wideMode === 1.U) &&
          (io.cfg.wide4Mode =/= 0.U)
        val cfgWide4NormalOk = c.ropWide.B && (io.cfg.wideMode === 1.U) &&
          (wide4NormalMode =/= 0.U)
        val cfgWide4Ok = cfgWide4EarlyOk || cfgWide4NormalOk ||
          (c.ropWide.B && (io.cfg.wideMode === 1.U) && wide4Reserved)
        val cfgWide4Eligible =
          cfgWide4EarlyOk && !cfgStencilRefPerFrag &&
          (wide4NormalMode === 0.U) &&
          io.cfg.earlyZ && !isClear &&
          msaaMode && !io.cfg.resolveEnable &&
          !cfgDepthResolve && !cfgStencilResolve &&
          io.cfg.colorCount === 1.U && !mrt &&
          (io.cfg.colorFormat =/= 4.U) &&
          !isNarrowColorFormat(io.cfg.colorFormat) &&
          !io.cfg.alphaToCoverage && !io.cfg.alphaToOne &&
          !fullGroupJob && !fullShadowJob
        val cfgWide4Pair =
          cfgWide4Eligible && (io.cfg.wide4Mode === 1.U) &&
          io.cfg.fragCount >= 2.U
        val cfgWide4Quad =
          cfgWide4Eligible && (io.cfg.wide4Mode === 2.U) &&
          io.cfg.fragCount >= 4.U
        val cfgWide4Group = cfgWide4Pair || cfgWide4Quad
        // G6.5j.4c opt-in bounded 8x MSAA normal-fragment grouping: only
        // in-bounds 8x single-target normal fragment jobs are eligible;
        // early-Z/Hi-Z, clear, resolve, MRT, alpha-to-coverage/one, 1x/4x
        // and ineligible tails stay on the exact serial path.
        val cfgWide8Eligible =
          cfgWide4NormalOk && !cfgStencilRefPerFrag &&
          (io.cfg.wide4Mode === 0.U) &&
          !io.cfg.earlyZ && !io.cfg.hizEnable && !isClear &&
          msaaMode && !io.cfg.resolveEnable &&
          !cfgDepthResolve && !cfgStencilResolve &&
          (io.cfg.colorFormat =/= 4.U) &&
          !isNarrowColorFormat(io.cfg.colorFormat) &&
          !io.cfg.alphaToCoverage && !io.cfg.alphaToOne &&
          !fullGroupJob
        val cfgWide8Pair =
          cfgWide8Eligible && (wide4NormalMode === 1.U) &&
          io.cfg.fragCount >= 2.U
        val cfgWide8Quad =
          cfgWide8Eligible && (wide4NormalMode === 2.U) &&
          io.cfg.fragCount >= 4.U
        val cfgWide8Group = cfgWide8Pair || cfgWide8Quad
        // G6.5j.4b atomic colour RMW eligibility: valid mode 1, legacy 32-bit
        // RGBA8-storage layout, single 1x target, no clear/early-Z/Hi-Z/
        // resolve/alpha; depth/stencil are allowed on the strict serial atomic
        // path, while depth/stencil-less full 4-fragment groups take the
        // line-buffered group path. Other jobs stay on the existing serial
        // path as fallback evidence.
        val cfgAtomModeValid = c.ropAtom.B && (atomMode === 1.U) && !atomBad
        val cfgAtomJobOk = cfgAtomModeValid
        val cfgAtomAccepted = cfgAtomModeValid && !badConfig && !unsupported
        val cfgAtomFallback = false.B
        val cfgAtomGroup = cfgAtomAccepted && !cfgStencilRefPerFrag &&
          !io.cfg.depthEnable && !io.cfg.stencilEnable &&
          (io.cfg.fragCount >= 4.U)
        atomJobs := Mux(cfgAtomAccepted, 1.U, 0.U)
        atomFastJobs := 0.U
        atomGroups := 0.U
        atomFastFrags := 0.U
        atomSerialFrags := 0.U
        atomFallbackJobs := Mux(cfgAtomFallback, 1.U, 0.U)
        atomFallbackFrags := Mux(cfgAtomFallback, io.cfg.fragCount, 0.U)
        atomLineLoads := 0.U
        atomLineHits := 0.U
        atomLineWrites := 0.U
        atomHazardGroups := 0.U
        atomCollisions := 0.U
        atomUpdates := 0.U
        atomMaskSkips := 0.U
        atomCasOk := 0.U
        atomCasFail := 0.U
        atomRejects := Mux(atomBad, 1.U, 0.U)
        atomActive := cfgAtomAccepted
        atomSerialActive := cfgAtomAccepted
        atomFallbackActive := false.B
        aRecIdx := 0.U
        aStep := 0.U
        for (k <- 0 until 4) {
          aX(k) := 0.U
          aY(k) := 0.U
          aSrc(k) := 0.U
          aCmp(k) := 0.U
          aSrc64(k) := 0.U
          aCmp64(k) := 0.U
          aLineData(k) := 0.U
          aStrb(k) := 0.U
          aDirty(k) := false.B
        }
        // Batch 13 G6 full-width ROP breadth per-job state/evidence.
        val fullJobOn = c.ropWide.B && (fullCtl =/= 0.U)
        val fullRectOn = c.ropWide.B && fullPartial && fullRectNonZero
        val fullRectYLocal = Mux(fullRectOn, fullRectYCfg.pad(16),
                                 io.cfg.heightIn)
        val fullRectRowsLocal = Mux(fullRectOn, fullRectHCfg.pad(16),
                                    io.cfg.heightIn)
        val fullRectXLocal = Mux(fullRectOn, fullRectX.pad(16), 0.U(16.W))
        val fullRectWLocal = Mux(fullRectOn, fullRectWCfg.pad(16),
                                 io.cfg.widthIn)
        fullRectXReg := fullRectXLocal
        fullRectWReg := fullRectWLocal
        val fullPixStart = Mux(fullRectOn,
          (fullRectYCfg.pad(32) * io.cfg.widthIn.pad(32) +
            fullRectX.pad(32))(31, 0),
          0.U(32.W))
        val fullPixEnd = Mux(fullRectOn,
          ((fullRectYCfg.pad(32) + fullRectHCfg.pad(32)) *
            io.cfg.widthIn.pad(32))(31, 0),
          (io.cfg.widthIn.pad(32) * io.cfg.heightIn.pad(32))(31, 0))
        fullResolveStart := fullPixStart
        fullResolveEnd := fullPixEnd
        rectCurX := fullRectXLocal.pad(32)
        rectCurY := fullRectYLocal.pad(32)
        fullJobs := Mux(fullJobOn && !badConfig && !unsupported, 1.U, 0.U)
        fullGroups := 0.U
        fullFastFrags := 0.U
        fullFallbackFrags := 0.U
        fullHazards := 0.U
        fullCollisions := 0.U
        fullRejects := Mux(c.ropWide.B && (fullCtlReserved || fullGroupBad ||
          fullExtBad || fullRectBad || fullResolveMaskBad ||
          (fullAliasCheck && fullAliasBad)), 1.U, 0.U)
        fullJobEnabled := fullJobOn
        val fullOctNormalNow = c.ropWide.B && (fullGroupLanes === 1.U) &&
          !cfgStencilRefPerFrag &&
          !io.cfg.earlyZ && !isClear && (io.cfg.samples === 1.U) &&
          (io.cfg.colorCount === 1.U) && (io.cfg.colorFormat =/= 4.U) &&
          !isNarrowColorFormat(io.cfg.colorFormat) &&
          (io.cfg.fragCount >= 8.U)
        val fullOctEarlyNow = c.ropWide.B && (fullGroupLanes === 2.U) &&
          !cfgStencilRefPerFrag &&
          io.cfg.earlyZ && !isClear && (io.cfg.samples === 1.U) &&
          (io.cfg.colorFormat =/= 4.U) &&
          !isNarrowColorFormat(io.cfg.colorFormat) &&
          !fullShadowJob && (io.cfg.fragCount >= 8.U)
        // Selector 3: oct-lane (8-fragment) 4x/8x MSAA normal/MRT grouping.
        // Ineligible attachments/jobs fall back to the serial path with
        // fullFallbackFrags evidence.
        val fullOctMsaaEligible = c.ropWide.B && (fullGroupLanes === 3.U) &&
          !cfgStencilRefPerFrag &&
          !io.cfg.earlyZ && !io.cfg.hizEnable && !isClear && msaaMode &&
          !io.cfg.resolveEnable && !cfgDepthResolve && !cfgStencilResolve &&
          !io.cfg.alphaToCoverage && !io.cfg.alphaToOne
        val fullOctMsaaNow = fullOctMsaaEligible &&
          (io.cfg.fragCount >= 8.U)
        fullOctNormal := fullOctNormalNow
        fullOctEarly := fullOctEarlyNow
        fullStencilShadowActive := c.ropWide.B && fullStencilShadow
        fullPartialActive := c.ropWide.B && fullPartial
        fullSkipZeroBase := fullSkipZeroCfg
        fullResolveMask := fullResolveMaskCfg
        fullRectActive := fullRectOn
        fullRectY := fullRectYLocal
        fullRectRows := fullRectRowsLocal
        resolvePix := fullPixStart
        full2D := fullRectOn &&
          ((fullRectXLocal =/= 0.U) ||
           (fullRectWLocal =/= io.cfg.widthIn))
        clr2D := fullRectOn &&
          ((fullRectXLocal =/= 0.U) ||
           (fullRectWLocal =/= io.cfg.widthIn))
        latFullExtBlend := c.ropWide.B && fullExtBlend
        latFullConst := fullConst
        latFullBlend := fullBlendV
        o8RecIdx := 0.U
        o8Step := 0.U
        o8HzIdx := 0.U
        o8LoadStep := 0.U
        o8OutIdx := 0.U
        for (k <- 0 until 8) {
          o8Pass(k) := false.B
          o8HzReject(k) := false.B
          o8DStrb(k) := 0.U
          o8DDirty(k) := false.B
          o8SStrb(k) := 0.U
          o8SDirty(k) := false.B
          o8CStrb(k) := 0.U
          o8CDirty(k) := false.B
        }
        wideJobEnabled := cfgWideOk
        widePairActive := cfgWidePair
        latWideGroup := io.cfg.wideGroup
        wide3Selected := cfgWide3Ok
        eLanes := Mux(io.cfg.wide3Mode === 2.U, 4.U(3.W), 2.U(3.W))
        wide3Jobs := Mux(cfgWide3Ok, 1.U, 0.U)
        wide3FastJobs := 0.U
        wide3Groups := 0.U
        wide3FastFrags := 0.U
        wide3PassedFrags := 0.U
        wide3FallbackFrags := 0.U
        wide3HazardGroups := 0.U
        wide3Collisions := 0.U
        wide4Selected := cfgWide4Ok
        wide4Eligible := cfgWide4Eligible
        wide4GroupStart := cfgWide4Group
        wide4Lanes := Mux(io.cfg.wide4Mode === 2.U, 4.U(3.W), 2.U(3.W))
        wide8GroupStart := cfgWide8Group || fullOctMsaaNow
        wide8Lanes := Mux(fullOctMsaaNow, 8.U(4.W),
          Mux(wide4NormalMode === 2.U, 4.U(4.W), 2.U(4.W)))
        m8FullCounters := fullOctMsaaNow
        m8RecIdx := 0.U
        m8Side := false.B
        m8LoadStep := 0.U
        m8LaneIdx := 0.U
        m8Step := 0.U
        for (k <- 0 until 8) {
          m8FragLine(k) := 0.U
          m8SideLine(k) := 0.U
          m8Cov(k) := 0.U
          m8Pass(k) := false.B
          m8SamplePass(k) := 0.U
          m8DData(k) := 0.U
          m8DStrb(k) := 0.U
          m8DDirty(k) := false.B
          m8SData(k) := 0.U
          m8SStrb(k) := 0.U
          m8SDirty(k) := false.B
          m8CData(k) := 0.U
          m8CStrb(k) := 0.U
          m8CDirty(k) := false.B
        }
        wide4Jobs := Mux(cfgWide4Ok, 1.U, 0.U)
        wide4FastJobs := 0.U
        wide4Groups := 0.U
        wide4FastFrags := 0.U
        wide4PassedFrags := 0.U
        wide4RejectedFrags := 0.U
        wide4FallbackFrags := 0.U
        wide4HazardGroups := 0.U
        wide4Collisions := 0.U
        wide4HzSkips := 0.U
        w4RecIdx := 0.U
        w4Side := false.B
        w4LoadStep := 0.U
        w4HzIdx := 0.U
        w4OutIdx := 0.U
        w4OutSide := false.B
        for (k <- 0 until 4) {
          w4FragLine(k) := 0.U
          w4SideLine(k) := 0.U
          w4DepthData(k) := 0.U
          w4StencilData(k) := 0.U
          w4ZeroCov(k) := false.B
          w4HzReject(k) := false.B
          w4Pass(k) := false.B
        }
        eRecIdx := 0.U
        eOutIdx := 0.U
        eStep := 0.U
        for (k <- 0 until 4) {
          eLine(k) := 0.U
          ePass(k) := false.B
        }
        wideJobs := Mux(cfgWideOk, 1.U, 0.U)
        wideFastJobs := 0.U
        widePairs := 0.U
        wideFastFrags := 0.U
        wideFallbackFrags := 0.U
        wideHazardPairs := 0.U
        wideCollisions := 0.U
        wideColorSkips := 0.U
        wide2FastJobs := 0.U
        wide2Quads := 0.U
        wide2FastFrags := 0.U
        wide2FallbackFrags := 0.U
        wide2HazardQuads := 0.U
        wide2Collisions := 0.U
        qRecIdx := 0.U
        qStep := 0.U
        for (k <- 0 until 4) {
          qPass(k) := false.B
          qdStrb(k) := 0.U
          qdDirty(k) := false.B
          qsStrb(k) := 0.U
          qsDirty(k) := false.B
          qcStrb(k) := 0.U
          qcDirty(k) := false.B
        }
        fault := 0.U
        fragPass := false.B
        stencilDirty := false.B
        depthDirty := false.B
        busy := true.B
        when(badConfig) {
          fault := 1.U
          state := sFinish
        }.elsewhen(unsupported) {
          fault := 3.U
          state := sFinish
        }.elsewhen(isClear) {
          val cfgMsaaLocal = cfgMsaa
          val cfgIs8 = io.cfg.samples === 8.U
          val clrPix =
            (fullRectWLocal.pad(32) * fullRectRowsLocal.pad(32))(31, 0)
          cleared := clrPix
          val colorShift0 = clrColorShift(cfgMsaaLocal, cfgIs8,
                                          io.cfg.colorFormat)
          val sepStencilCfg = io.cfg.depthFormat === 2.U ||
            io.cfg.depthFormat === 5.U
          val depthShift0 = clrDepthShift(cfgMsaaLocal, cfgIs8,
                                          io.cfg.depthFormat)
          val stShift0 = clrStencilShift(
            cfgMsaaLocal, cfgIs8, sepStencilCfg)
          val stBase = Mux(sepStencilCfg, io.cfg.stencilBase,
                           io.cfg.depthBase)
          clrRows := fullRectRowsLocal
          clrRow := 0.U
          val firstPhase = Mux(io.cfg.clearMask(0), 0.U(3.W),
            Mux(io.cfg.clearMask(1), 4.U(3.W), 5.U(3.W)))
          val firstShift = Mux(firstPhase < 4.U, colorShift0,
            Mux(firstPhase === 4.U, depthShift0, stShift0))
          val firstBase = Mux(firstPhase < 4.U,
            io.cfg.colorBase +
              (fullPixStart << firstShift).pad(c.addrBits),
            Mux(firstPhase === 4.U,
              io.cfg.depthBase +
                (fullPixStart << firstShift).pad(c.addrBits),
              stBase + (fullPixStart << firstShift).pad(c.addrBits)))
          val firstBytes = Mux(
            fullRectOn &&
              ((fullRectXLocal =/= 0.U) ||
               (fullRectWLocal =/= io.cfg.widthIn)),
            (fullRectWLocal.pad(32) << firstShift)(31, 0),
            clrPix << firstShift)
          startClear(firstPhase, firstBase, firstBytes)
        }.elsewhen(io.cfg.fragCount === 0.U) {
          // An empty MSAA job still resolves the (cleared/loaded) colour,
          // depth and/or stencil attachments.
          when(cfgMsaa &&
               (io.cfg.resolveEnable || cfgDepthResolve ||
                cfgStencilResolve)) {
            resolvePix := fullPixStart
            resolveTarget := 0.U
            state := Mux(io.cfg.resolveEnable, sResolveReq,
                         Mux(cfgDepthResolve, sDResReq, sSResReq))
          }.otherwise {
            state := sFinish
          }
        }.elsewhen(io.cfg.hizEnable) {
          // Build the 8x8 base min/max table from the current depth
          // attachment and then reduce it into the 16x16 and 32x32 levels
          // before the first fragment is examined.
          hzActive := true.B
          hzTilesX := cfgHzTilesX.pad(16)
          hzTilesY := cfgHzTilesY.pad(16)
          hzTileCount := cfgHzTileCount
          hzTiles1X := cfgHzTiles1X.pad(16)
          hzTiles1Y := cfgHzTiles1Y.pad(16)
          hzTile1Count := cfgHzTile1Count
          hzTiles2X := cfgHzTiles2X.pad(16)
          hzTiles2Y := cfgHzTiles2Y.pad(16)
          hzTile2Count := cfgHzTile2Count
          hzTile := 0.U
          hzTile1 := 0.U
          hzTile2 := 0.U
          hzChild := 0.U
          hzRedInit := false.B
          hzPix := 0.U
          state := sHzBuildStart
        }.otherwise {
          state := Mux(fullOctNormalNow || fullOctEarlyNow, sO8FragReq,
            Mux(fullOctMsaaNow || cfgWide8Group, sM8FragReq,
              Mux(cfgAtomGroup, sAGFragReq,
                Mux(cfgWide4Group, sW4FragReq,
                  Mux(cfgWide4Ok, sFragReq,
                    Mux(cfgWide3Pair || cfgWide3Quad, sEFragReq,
                      Mux(cfgWideQuad, sQFragReq,
                        Mux(cfgWidePair, sWFragReq0, sFragReq))))))))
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
        fragLine := line
        fragX := wordOf(line, 0)
        fragY := wordOf(line, 1)
        fragDepth := wordOf(line, 2)
        fragColor := wordOf(line, 6)
        fragColor1 := wordOf(line, 9)
        fragColor2 := wordOf(line, 10)
        fragColor3 := wordOf(line, 11)
        fragColor64 := Cat(wordOf(line, 8), wordOf(line, 7))
        val fx = wordOf(line, 0)
        val fy = wordOf(line, 1)
        val hzInBounds = hzActive &&
          (fx < io.cfg.widthIn.pad(32)) && (fy < io.cfg.heightIn.pad(32))
        val bx = fx >> 3
        val by = fy >> 3
        val lx = bx >> 1
        val ly = by >> 1
        val mx = lx >> 1
        val my = ly >> 1
        val baseIdx = by * hzTilesX.pad(32) + bx
        val l1Idx = ly * hzTiles1X.pad(32) + lx
        val l2Idx = my * hzTiles2X.pad(32) + mx
        hzReadAddr := Mux(hzInBounds, baseIdx(7, 0), 0.U)
        hz1ReadAddr := Mux(hzInBounds, l1Idx(5, 0), 0.U)
        hz2ReadAddr := Mux(hzInBounds, l2Idx(3, 0), 0.U)
        hzBaseTile := baseIdx(7, 0)
        hzL1Tile := l1Idx(5, 0)
        hzL2Tile := l2Idx(3, 0)
        state := Mux(msaa, sSampleReq,
          Mux(extSrcMode, sFragExtReq,
            Mux(hzActive, sHzLookup, sFragCheck)))
      }
    }

    is(sFragExtReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragExtAddr
      when(io.mem.req.ready) { state := sFragExtWait }
    }

    is(sFragExtWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        fragExtLine := io.mem.resp.bits.data
        state := Mux(hzActive, sHzLookup, sFragCheck)
      }
    }

    // MSAA side record: coverage plus the per-sample depths (4 or 8 words).
    is(sSampleReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragAddr + 64.U
      when(io.mem.req.ready) { state := sSampleWait }
    }

    is(sSampleWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        fragSideLine := line
        fragCoverage := wordOf(line, 0)(7, 0)
        for (s <- 0 until 8) { fragSampleDepth(s) := wordOf(line, s + 1) }
        state := Mux(hzActive, sHzLookup, sFragCheck)
      }
    }

    is(sFragCheck) {
      val needDepthRead = depthEnable ||
        (stencilEnable && depthFormat === 1.U)
      val needStencilRead = stencilEnable && sepStencilFmt
      when(fragX >= width.pad(32) || fragY >= height.pad(32)) {
        fault := 2.U
        state := sFinish
      }.otherwise {
        // Serial atomic fallback evidence counts in-range fragments completed
        // by the strict per-fragment path (tails, depth/stencil jobs, and
        // out-of-range group fallback lanes before the faulting lane).
        when(atomSerialActive) {
          atomSerialFrags := atomSerialFrags + 1.U
        }
        when(msaa &&
             (fragCoverageEff & sampleMask).orR === false.B) {
          state := sNext
        }.elsewhen(needDepthRead) {
          auxPhase := 0.U
          state := sAuxReq
        }.elsewhen(needStencilRead) {
          auxPhase := 1.U
          state := sAuxReq
        }.otherwise {
          state := sTest
        }
      }
    }

    // -------------------------------------------------------- auxiliary read
    is(sAuxReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := Mux(auxPhase === 0.U, depthLineAddr, stencilLineAddr)
      when(io.mem.req.ready) { state := sAuxWait }
    }

    is(sAuxWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(auxPhase === 0.U) { depthLine := io.mem.resp.bits.data }
          .otherwise { stencilLine := io.mem.resp.bits.data }
        val needStencilRead = stencilEnable && sepStencilFmt
        when(auxPhase === 0.U && needStencilRead) {
          auxPhase := 1.U
          state := sAuxReq
        }.otherwise {
          state := sTest
        }
      }
    }

    // ------------------------------------------------- stencil + depth test
    is(sTest) {
      colorIdx := 0.U
      val depthWord = readWord(depthLine, depthWordIdx)
      val dstDepth = depthValueFromWord(depthWord, depthAddr)
      val srcDepth = finalDepth(fragDepth)
      val stencilVal = Mux(sepStencilFmt,
                           readByte(stencilLine, stencilByteIdx), depthWord(31, 24))
      val stRefEff = stencilRefOf(fragLine)
      val stencilOk = Mux(stencilEnable,
                          stencilPass(stencilVal, stRefEff), true.B)
      val depthOk = Mux(depthEnable,
        depthPass(srcDepth, dstDepth) && depthBoundsPass(srcDepth), true.B)
      val pass = stencilOk && depthOk

      // ---- 4x/8x: per-sample stencil + depth test ---------------------
      val maskCov = fragCoverageEff & sampleMask
      def sampleSrc(s: Int): UInt = finalDepth(fragSampleDepth(s))
      def sampleDstWord(s: Int): UInt = readWord(depthLine, depthWordIdx + s.U)
      def sampleDst(s: Int): UInt = {
        val w = sampleDstWord(s)
        Mux(depthFormat === 2.U, w, w(23, 0).pad(32))
      }
      def sampleStencilVal(s: Int): UInt =
        Mux(sepStencilFmt,
            readByte(stencilLine, stencilByteIdx + s.U),
            sampleDstWord(s)(31, 24))
      val samplePassW = Wire(Vec(8, Bool()))
      val sampleStencilMergedW = Wire(Vec(8, UInt(8.W)))
      val sampleStencilDirtyW = Wire(Vec(8, Bool()))
      for (s <- 0 until 8) {
        val covered = maskCov(s) && (s.U < sampleCount)
        val sd = sampleSrc(s)
        val dOk = Mux(depthEnable,
          depthPass(sd, sampleDst(s)) && depthBoundsPass(sd), true.B)
        val sv = sampleStencilVal(s)
        val sOk = Mux(stencilEnable, stencilPass(sv, stRefEff), true.B)
        val op = Mux(!sOk, stencilSfail, Mux(dOk, stencilZpass, stencilZfail))
        val raw = stencilApply(op, sv, stRefEff)
        val merged = (raw & stencilWriteMask) | (sv & ~stencilWriteMask)
        sampleStencilMergedW(s) := merged
        sampleStencilDirtyW(s) :=
          covered && stencilEnable && (merged =/= sv)
        samplePassW(s) := covered && sOk && dOk
      }
      val samplePassBits = samplePassW.asUInt
      val anyPass = samplePassBits.orR
      val sampleStencilDirtyBits = sampleStencilDirtyW.asUInt
      val msaaDepthDirty = depthEnable && depthWrite && anyPass
      val stencilOp1x = Mux(!stencilOk, stencilSfail,
                            Mux(depthOk, stencilZpass, stencilZfail))
      val rawSt1x = stencilApply(stencilOp1x, stencilVal, stRefEff)
      val mergedSt1x = (rawSt1x & stencilWriteMask) |
        (stencilVal & ~stencilWriteMask)
      val sDirty1x = stencilEnable && (mergedSt1x =/= stencilVal)

      when(earlyZ) {
        // Test-only pass: reject fragments that fail either the stencil or
        // depth test against the invariant attachments. With the opt-in
        // stencil-shadow mode, mutating stencil ops write through to the
        // real stencil attachment in strict stream order while depth/colour
        // remain untouched; survivors are compacted for the late-Z pass.
        val ezPass = Mux(msaa, anyPass, pass)
        fragPass := ezPass
        val shadowDirty = fullStencilShadowActive && stencilEnable &&
          Mux(msaa, sampleStencilDirtyBits.orR, sDirty1x)
        when(shadowDirty) {
          when(msaa) {
            for (s <- 0 until 8) {
              sampleStencilNew(s) := sampleStencilMergedW(s)
            }
            sampleStencilDirty := sampleStencilDirtyBits
          }.otherwise {
            stencilOld := stencilVal
            stencilNew := mergedSt1x
            stencilDirty := sDirty1x
          }
          state := sEzStencilWr
        }.otherwise {
          state := Mux(ezPass, sEzWr, sNext)
        }
      }.elsewhen(msaa) {
        samplePass := samplePassBits
        for (s <- 0 until 8) { sampleStencilNew(s) := sampleStencilMergedW(s) }
        sampleStencilDirty := sampleStencilDirtyBits
        fragPass := anyPass
        val sepStencilWrite = sepStencilFmt && sampleStencilDirtyBits.orR
        val packedStencilWrite = (depthFormat === 1.U) &&
          sampleStencilDirtyBits.orR
        stencilDirty := sepStencilWrite
        depthDirty := msaaDepthDirty || packedStencilWrite
        when(sepStencilWrite) {
          state := sStencilWr
        }.elsewhen(msaaDepthDirty || packedStencilWrite) {
          state := sDepthWr
        }.otherwise {
          state := Mux(anyPass, sColorReq, sNext)
        }
      }.otherwise {
        val sDirty = sDirty1x
        val merged = mergedSt1x
        val dDirty = depthEnable && depthWrite && stencilOk && depthOk
        val packed = depthFormat === 1.U
        val sepStencilWrite = sepStencilFmt && sDirty
        val packedWrite = packed && (sDirty || dDirty)
        val plainDepthWrite = (depthFormat =/= 1.U) && dDirty

        stencilOld := stencilVal
        stencilNew := merged
        stencilDirty := sDirty
        depthDirty := dDirty
        fragPass := pass

        when(sepStencilWrite) {
          state := sStencilWr
        }.elsewhen(packedWrite || plainDepthWrite) {
          state := sDepthWr
        }.otherwise {
          state := Mux(pass, sColorReq, sNext)
        }
      }
    }

    // ------------------------------------------------------- stencil write
    is(sStencilWr) {
      when(msaa) {
        // Separate u8 stencil array: one byte per sample, all samples of a
        // pixel live in one 64-byte line because stencilBase is N-byte
        // aligned. Build the 64-byte line byte by byte so the byte strobes
        // cover the whole 512-bit line (sample bytes are anywhere in 0..63).
        val bytes = Wire(Vec(64, UInt(8.W)))
        val strbBits = Wire(Vec(64, Bool()))
        for (i <- 0 until 64) {
          val oldByte = (stencilLine >> (i * 8))(7, 0)
          val hits = (0 until 8).map { s =>
            val byteIndex = stencilByteIdx.pad(10) + s.U
            val hit = sampleStencilDirty(s) && (byteIndex === i.U)
            (hit, sampleStencilNew(s))
          }
          bytes(i) := hits.foldLeft(oldByte) {
            case (acc, (hit, v)) => Mux(hit, v, acc)
          }
          strbBits(i) := hits.map(_._1).reduce(_ || _)
        }
        io.mem.req.bits.data := bytes.asUInt
        io.mem.req.bits.strb := strbBits.asUInt
      }.otherwise {
        val data = replaceByte(stencilLine, stencilByteIdx, stencilNew)
        io.mem.req.bits.data := data
        io.mem.req.bits.strb := (1.U(64.W) << stencilByteIdx)(63, 0)
      }
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := stencilLineAddr
      when(io.mem.req.ready) { state := sStencilWrWait }
    }

    is(sStencilWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(depthDirty) { state := sDepthWr }
          .otherwise { state := Mux(fragPass, sColorReq, sNext) }
      }
    }

    // ---------------- Batch 13 stencil-shadow early-Z write-through state
    is(sEzStencilWr) {
      when(msaa) {
        when(depthFormat === 1.U) {
          val words = Wire(Vec(16, UInt(32.W)))
          for (i <- 0 until 16) { words(i) := wordOf(depthLine, i) }
          val strb = Wire(Vec(16, UInt(4.W)))
          for (i <- 0 until 16) { strb(i) := 0.U }
          for (s <- 0 until 8) {
            when(sampleStencilDirty(s)) {
              val widx = (depthWordIdx + s.U)(3, 0)
              words(widx) := Cat(sampleStencilNew(s),
                                 readWord(depthLine, widx)(23, 0))
              for (i <- 0 until 16) {
                when(widx === i.U) { strb(i) := 0x8.U(4.W) }
              }
            }
          }
          io.mem.req.bits.data := words.asUInt
          io.mem.req.bits.strb := Cat(strb.reverse).asUInt
          io.mem.req.bits.addr := depthLineAddr
        }.otherwise {
          val bytes = Wire(Vec(64, UInt(8.W)))
          val strbBits = Wire(Vec(64, Bool()))
          for (i <- 0 until 64) {
            val oldByte = (stencilLine >> (i * 8))(7, 0)
            val hits = (0 until 8).map { s =>
              val byteIndex = stencilByteIdx.pad(10) + s.U
              val hit = sampleStencilDirty(s) && (byteIndex === i.U)
              (hit, sampleStencilNew(s))
            }
            bytes(i) := hits.foldLeft(oldByte) {
              case (acc, (hit, v)) => Mux(hit, v, acc)
            }
            strbBits(i) := hits.map(_._1).reduce(_ || _)
          }
          io.mem.req.bits.data := bytes.asUInt
          io.mem.req.bits.strb := strbBits.asUInt
          io.mem.req.bits.addr := stencilLineAddr
        }
      }.otherwise {
        when(depthFormat === 1.U) {
          val oldW = readWord(depthLine, depthWordIdx)
          io.mem.req.bits.data := replaceWord(depthLine, depthWordIdx,
            Cat(stencilNew, oldW(23, 0)))
          io.mem.req.bits.strb :=
            (8.U(64.W) << (depthWordIdx << 2))(63, 0)
          io.mem.req.bits.addr := depthLineAddr
        }.otherwise {
          io.mem.req.bits.data := replaceByte(stencilLine, stencilByteIdx,
                                              stencilNew)
          io.mem.req.bits.strb :=
            (1.U(64.W) << stencilByteIdx)(63, 0)
          io.mem.req.bits.addr := stencilLineAddr
        }
      }
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      when(io.mem.req.ready) { state := sEzStencilWrWait }
    }

    is(sEzStencilWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        state := Mux(fragPass, sEzWr, sNext)
      }
    }

    // --------------------------------------------------- early-Z compaction
    // Write the surviving record to the next output slot (in place: the
    // destination index never runs ahead of the source index, so an unread
    // record is never overwritten). This is a full 64-byte line write.
    is(sEzWr) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := fragBase +
        Mux(msaa, (passed << 7), (passed << 6))
      io.mem.req.bits.data := fragLine
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sEzWrWait }
    }

    is(sEzWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(msaa) { state := sEzSideWr }.otherwise {
          passed := passed + 1.U
          state := sNext
        }
      }
    }

    // MSAA records are two 64-byte lines; compact the side line (coverage and
    // per-sample depths) at the same destination index right after line 0.
    is(sEzSideWr) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := fragBase + (passed << 7) + 64.U
      io.mem.req.bits.data := fragSideLine
      io.mem.req.bits.strb := Fill(64, 1.U)
      when(io.mem.req.ready) { state := sEzSideWrWait }
    }

    is(sEzSideWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        passed := passed + 1.U
        state := sNext
      }
    }

    is(sEzCountWr) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := alignDown64(countOut)
      io.mem.req.bits.data := VecInit(Seq.fill(16)(passed)).asUInt
      io.mem.req.bits.strb :=
        (0xF.U(64.W) << (countOut(5, 2) << 2))(63, 0)
      when(io.mem.req.ready) { state := sEzCountWrWait }
    }

    is(sEzCountWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) { state := sFinish }
    }

    // ---------------------------------------------------- Hi-Z tile build
    // Walk the depth (and, for D32S8, separate stencil) attachment in 8x8
    // tiles, one pixel per step with one-line caches, and store
    // {stencil max, stencil min, depth max, depth min} per tile. A fresh build
    // per early-Z job is the invalidation policy: the table never outlives the
    // job, so attachment changes and prior writes cannot make it stale.
    is(sHzBuildStart) {
      when(hzTile >= hzTileCount) {
        zHzTiles := hzTileCount
        hzTile1 := 0.U
        hzChild := 0.U
        hzRedInit := false.B
        state := sHzL1Req
      }.otherwise {
        hzPix := 0.U
        hzMin := 0.U
        hzMax := 0.U
        hzStMin := 0.U
        hzStMax := 0.U
        hzHaveLine := false.B
        hzHaveStLine := false.B
        state := sHzBuildPix
      }
    }

    is(sHzBuildPix) {
      val tileX = hzTile % hzTilesX.pad(32)
      val tileY = hzTile / hzTilesX.pad(32)
      val px = ((tileX << 3) + hzPix(2, 0))(15, 0)
      val py = ((tileY << 3) + hzPix(6, 3))(15, 0)
      val valid = (px < width) && (py < height)
      val lin = (py * width.pad(32) + px.pad(32))(31, 0)
      val addr = hzPixelAddr(lin)
      val lineAddr = alignDown64(addr)
      val stAddr = hzStencilAddr(lin)
      val stLineAddr = alignDown64(stAddr)
      val lastPix = hzPix === 63.U
      when(!valid) {
        when(lastPix) {
          hizMem.write(hzTile(7, 0),
                       Cat(hzStMax, hzStMin, hzMax, hzMin))
          hzTile := hzTile + 1.U
          hzPix := 0.U
          hzHaveLine := false.B
          hzHaveStLine := false.B
          state := sHzBuildStart
        }.otherwise {
          hzPix := hzPix + 1.U
          state := sHzBuildPix
        }
      }.elsewhen(!(hzHaveLine && (lineAddr === hzLineAddr))) {
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := lineAddr
        hzLineAddr := lineAddr
        hzWaitStencil := false.B
        when(io.mem.req.ready) { state := sHzBuildWait }
      }.elsewhen(hzSepStencil && !(hzHaveStLine && (stLineAddr === hzStLineAddr))) {
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := stLineAddr
        hzStLineAddr := stLineAddr
        hzWaitStencil := true.B
        when(io.mem.req.ready) { state := sHzBuildWait }
      }.otherwise {
        val (pLo, pHi) = hzPixelBounds(hzLine, addr)
        val (pSLo, pSHi) = hzPixelStencilBounds(hzLine, hzStLine, addr, stAddr)
        val lo = Mux(hzPix === 0.U, pLo, Mux(pLo < hzMin, pLo, hzMin))
        val hi = Mux(hzPix === 0.U, pHi, Mux(pHi > hzMax, pHi, hzMax))
        val slo = Mux(hzPix === 0.U, pSLo, Mux(pSLo < hzStMin, pSLo, hzStMin))
        val shi = Mux(hzPix === 0.U, pSHi, Mux(pSHi > hzStMax, pSHi, hzStMax))
        hzMin := lo
        hzMax := hi
        hzStMin := slo
        hzStMax := shi
        when(lastPix) {
          hizMem.write(hzTile(7, 0), Cat(shi, slo, hi, lo))
          hzTile := hzTile + 1.U
          hzPix := 0.U
          hzHaveLine := false.B
          hzHaveStLine := false.B
          state := sHzBuildStart
        }.otherwise {
          hzPix := hzPix + 1.U
          state := sHzBuildPix
        }
      }
    }

    is(sHzBuildWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(hzWaitStencil) {
          hzStLine := io.mem.resp.bits.data
          hzHaveStLine := true.B
        }.otherwise {
          hzLine := io.mem.resp.bits.data
          hzHaveLine := true.B
        }
        state := sHzBuildPix
      }
    }

    // ---------------------------------------------- Hi-Z reduction levels
    // Reduce the 8x8 base table (four children per parent) into the 16x16
    // level, then the 16x16 table into the 32x32 level. Each parent entry is
    // the exact min/max over its valid children (edge parents with missing
    // children simply ignore the out-of-range slots).
    is(sHzL1Req) {
      val tx = hzTile1 % hzTiles1X.pad(32)
      val ty = hzTile1 / hzTiles1X.pad(32)
      val cx = (tx << 1) + hzChild(0)
      val cy = (ty << 1) + hzChild(1)
      val valid = (cx < hzTilesX.pad(32)) && (cy < hzTilesY.pad(32))
      hzReadAddr := Mux(valid,
        (cy * hzTilesX.pad(32) + cx)(7, 0), 0.U)
      state := sHzL1Wait
    }

    is(sHzL1Wait) { state := sHzL1Acc }

    is(sHzL1Acc) {
      val tx = hzTile1 % hzTiles1X.pad(32)
      val ty = hzTile1 / hzTiles1X.pad(32)
      val cx = (tx << 1) + hzChild(0)
      val cy = (ty << 1) + hzChild(1)
      val valid = (cx < hzTilesX.pad(32)) && (cy < hzTilesY.pad(32))
      val lo = hzReadData(31, 0)
      val hi = hzReadData(63, 32)
      val slo = hzReadData(71, 64)
      val shi = hzReadData(79, 72)
      val nMin = Mux(!valid, hzRedMin,
        Mux(!hzRedInit, lo, Mux(lo < hzRedMin, lo, hzRedMin)))
      val nMax = Mux(!valid, hzRedMax,
        Mux(!hzRedInit, hi, Mux(hi > hzRedMax, hi, hzRedMax)))
      val nSMin = Mux(!valid, hzRedStMin,
        Mux(!hzRedInit, slo, Mux(slo < hzRedStMin, slo, hzRedStMin)))
      val nSMax = Mux(!valid, hzRedStMax,
        Mux(!hzRedInit, shi, Mux(shi > hzRedStMax, shi, hzRedStMax)))
      hzRedMin := nMin
      hzRedMax := nMax
      hzRedStMin := nSMin
      hzRedStMax := nSMax
      when(valid) { hzRedInit := true.B }
      when(hzChild === 3.U) {
        hiz1Mem.write(hzTile1(5, 0), Cat(nSMax, nSMin, nMax, nMin))
        hzChild := 0.U
        hzRedInit := false.B
        when(hzTile1 + 1.U === hzTile1Count) {
          zHzL1Tiles := hzTile1Count
          hzTile2 := 0.U
          state := sHzL2Req
        }.otherwise {
          hzTile1 := hzTile1 + 1.U
          state := sHzL1Req
        }
      }.otherwise {
        hzChild := hzChild + 1.U
        state := sHzL1Req
      }
    }

    is(sHzL2Req) {
      val tx = hzTile2 % hzTiles2X.pad(32)
      val ty = hzTile2 / hzTiles2X.pad(32)
      val cx = (tx << 1) + hzChild(0)
      val cy = (ty << 1) + hzChild(1)
      val valid = (cx < hzTiles1X.pad(32)) && (cy < hzTiles1Y.pad(32))
      hz1ReadAddr := Mux(valid,
        (cy * hzTiles1X.pad(32) + cx)(5, 0), 0.U)
      state := sHzL2Wait
    }

    is(sHzL2Wait) { state := sHzL2Acc }

    is(sHzL2Acc) {
      val tx = hzTile2 % hzTiles2X.pad(32)
      val ty = hzTile2 / hzTiles2X.pad(32)
      val cx = (tx << 1) + hzChild(0)
      val cy = (ty << 1) + hzChild(1)
      val valid = (cx < hzTiles1X.pad(32)) && (cy < hzTiles1Y.pad(32))
      val lo = hz1ReadData(31, 0)
      val hi = hz1ReadData(63, 32)
      val slo = hz1ReadData(71, 64)
      val shi = hz1ReadData(79, 72)
      val nMin = Mux(!valid, hzRedMin,
        Mux(!hzRedInit, lo, Mux(lo < hzRedMin, lo, hzRedMin)))
      val nMax = Mux(!valid, hzRedMax,
        Mux(!hzRedInit, hi, Mux(hi > hzRedMax, hi, hzRedMax)))
      val nSMin = Mux(!valid, hzRedStMin,
        Mux(!hzRedInit, slo, Mux(slo < hzRedStMin, slo, hzRedStMin)))
      val nSMax = Mux(!valid, hzRedStMax,
        Mux(!hzRedInit, shi, Mux(shi > hzRedStMax, shi, hzRedStMax)))
      hzRedMin := nMin
      hzRedMax := nMax
      hzRedStMin := nSMin
      hzRedStMax := nSMax
      when(valid) { hzRedInit := true.B }
      when(hzChild === 3.U) {
        hiz2Mem.write(hzTile2(3, 0), Cat(nSMax, nSMin, nMax, nMin))
        hzChild := 0.U
        hzRedInit := false.B
        when(hzTile2 + 1.U === hzTile2Count) {
          zHzL2Tiles := hzTile2Count
          zHzLevels := 3.U
          state := Mux(fullOctEarly, sO8FragReq,
            Mux(wide4GroupStart, sW4FragReq, sFragReq))
        }.otherwise {
          hzTile2 := hzTile2 + 1.U
          state := sHzL2Req
        }
      }.otherwise {
        hzChild := hzChild + 1.U
        state := sHzL2Req
      }
    }

    // -------------------------------------------------- Hi-Z tile rejection
    is(sHzLookup) {
      state := sHzCheck
    }

    is(sHzCheck) {
      val maskCovHz = fragCoverageEff & sampleMask
      // Monotone depth compares only (EQUAL/NOTEQUAL/NEVER with Hi-Z are
      // rejected up front). LESS/LEQUAL reject when the source is at/above
      // the tile maximum; GREATER/GEQUAL reject when it is at/below the tile
      // minimum. At 4x/8x the tile can reject a fragment only when EVERY
      // covered, unmasked sample provably fails against the tile depth bound.
      // A tile whose stencil min/max proves every stored stencil value fails
      // the stencil compare can also reject without a depth read: then no
      // covered sample can pass both the depth and stencil tests.
      def rejEntry(entry: UInt): Bool = {
        val tMax = entry(63, 32)
        val tMin = entry(31, 0)
        def rejSrc(srcV: UInt): Bool =
          MuxLookup(depthFunc, false.B)(Seq(
            0.U -> (srcV >= tMax),
            1.U -> (srcV > tMax),
            4.U -> (srcV <= tMin),
            5.U -> (srcV < tMin)
          ))
        val rej1x = rejSrc(finalDepth(fragDepth))
        val sampleRej = (0 until 8).map { s =>
          val active = s.U < sampleCount && maskCovHz(s)
          val r = rejSrc(finalDepth(fragSampleDepth(s)))
          !active || r
        }.reduce(_ && _)
        Mux(msaa, sampleRej, rej1x) || (stencilTileRejectEnabled && stencilTileAllFail(entry))
      }
      val rej2 = rejEntry(hz2ReadData)
      val rej1 = rejEntry(hz1ReadData)
      val rej0 = rejEntry(hzReadData)
      val hit2 = hzActive && rej2
      val hit1 = hzActive && !rej2 && rej1
      val hit0 = hzActive && !rej2 && !rej1 && rej0
      val reject = hit2 || hit1 || hit0
      val baseAlready = hzRejectedMask(hzBaseTile)
      val l1Already = hzL1RejectedMask(hzL1Tile)
      val l2Already = hzL2RejectedMask(hzL2Tile)
      when(fragX >= width.pad(32) || fragY >= height.pad(32)) {
        state := sFragCheck
      }.elsewhen(msaa && maskCovHz.orR === false.B) {
        // No covered sample survives the pipeline mask: the exact path skips
        // the record without charging a tile rejection.
        state := sFragCheck
      }.elsewhen(reject) {
        zHzFragsSkipped := zHzFragsSkipped + 1.U
        when(!baseAlready) {
          zHzTilesRejected := zHzTilesRejected + 1.U
          hzRejectedMask := hzRejectedMask | (1.U(HzTileCapacity.W) << hzBaseTile)
        }
        when(hit2 && !l2Already) {
          zHzL2TilesRejected := zHzL2TilesRejected + 1.U
          hzL2RejectedMask := hzL2RejectedMask | (1.U(HzL2Capacity.W) << hzL2Tile)
        }
        when(hit1 && !l1Already) {
          zHzL1TilesRejected := zHzL1TilesRejected + 1.U
          hzL1RejectedMask := hzL1RejectedMask | (1.U(HzL1Capacity.W) << hzL1Tile)
        }
        // No depth read and no compaction: a level bound proves every
        // fragment in that tile fails, so the record is simply skipped.
        state := sNext
      }.otherwise {
        // Uncertain tile: fall back to the exact per-fragment test.
        state := sFragCheck
      }
    }

    // ---------------------------------------------------------- depth write
    is(sDepthWr) {
      when(msaa) {
        // Update only covered samples whose depth and/or packed stencil
        // changed. Each sample owns its own word inside the 16/32-byte-per-
        // pixel MSAA depth array; D24S8 packs stencil in bits 31:24 of the
        // same per-sample word.
        val words = Wire(Vec(16, UInt(32.W)))
        for (i <- 0 until 16) { words(i) := wordOf(depthLine, i) }
        val strbs = (0 until 8).map { s =>
          val widx = depthWordIdx + s.U
          val old = readWord(depthLine, widx)
          val sd = finalDepth(fragSampleDepth(s))
          val depthHit = Mux(depthEnable && depthWrite, samplePass(s), false.B)
          val stencilHit = (depthFormat === 1.U) && sampleStencilDirty(s)
          val nd = Mux(depthFormat === 1.U,
            Cat(Mux(stencilHit, sampleStencilNew(s), old(31, 24)),
                Mux(depthHit, sd(23, 0), old(23, 0))),
            Mux(depthFormat === 2.U,
                Mux(depthHit, sd, old),
                Cat(old(31, 24),
                    Mux(depthHit, sd(23, 0), old(23, 0)))))
          val dirty = depthHit || stencilHit
          for (i <- 0 until 16) {
            when((widx === i.U) && dirty) { words(i) := nd }
          }
          val byteMask = Mux(dirty,
            Mux((depthFormat === 1.U) || (depthFormat === 2.U),
                0xF.U(4.W), 0x7.U(4.W)),
            0.U(4.W))
          Mux(dirty,
              (byteMask.pad(64) << (widx << 2))(63, 0),
              0.U(64.W))
        }
        io.mem.req.valid := true.B
        io.mem.req.bits.write := true.B
        io.mem.req.bits.addr := depthLineAddr
        io.mem.req.bits.data := words.asUInt
        io.mem.req.bits.strb := strbs.reduce(_ | _)
      }.otherwise {
        val depthWord = readWord(depthLine, depthWordIdx)
        val srcDepth = finalDepth(fragDepth)
        when(depthFmtD16) {
          // D16: two little-endian u16 values share each 32-bit word; write
          // only the addressed half with a two-byte strobe.
          val d16 = srcDepth(15, 0)
          val newWord = Mux(depthAddr(1),
            Cat(d16, depthWord(15, 0)),
            Cat(depthWord(31, 16), d16))
          io.mem.req.valid := true.B
          io.mem.req.bits.write := true.B
          io.mem.req.bits.addr := depthLineAddr
          io.mem.req.bits.data := replaceWord(depthLine, depthWordIdx, newWord)
          io.mem.req.bits.strb :=
            (0x3.U(64.W) << depthAddr(5, 0))(63, 0)
        }.otherwise {
          val srcDepthLow = srcDepth(23, 0)
          val newDepth = Mux(depthDirty, srcDepthLow, depthWord(23, 0))
          val newStencil = Mux(stencilDirty, stencilNew, stencilOld)
          val packedWord = Cat(newStencil, newDepth)
          val packedMask = Mux(depthDirty, 0x7.U(4.W), 0.U(4.W)) |
            Mux(stencilDirty, 0x8.U(4.W), 0.U(4.W))
          val data = MuxLookup(depthFormat,
                               Cat(depthWord(31, 24), srcDepthLow))(
            Seq(
              0.U -> Cat(depthWord(31, 24), srcDepthLow),
              1.U -> packedWord,
              2.U -> srcDepth
            )
          )
          val bytes = MuxLookup(depthFormat, 0x7.U(4.W))(
            Seq(0.U -> 0x7.U(4.W), 1.U -> packedMask, 2.U -> 0xF.U(4.W))
          )
          io.mem.req.valid := true.B
          io.mem.req.bits.write := true.B
          io.mem.req.bits.addr := depthLineAddr
          io.mem.req.bits.data := replaceWord(depthLine, depthWordIdx, data)
          io.mem.req.bits.strb := pixelStrb(bytes, depthWordIdx)
        }
      }
      when(io.mem.req.ready) { state := sDepthWrWait }
    }

    is(sDepthWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        state := Mux(fragPass, sColorReq, sNext)
      }
    }

    // ------------------------------------------------------------ color blend
    is(sColorReq) {
      when(colorCount === 0.U) {
        // Zero-colour job: no colour target to read or write.
        state := sColorCheck
      }.elsewhen((wideJobEnabled || atomSerialActive) &&
           writeMaskV(colorIdx).orR === false.B) {
        // G6.5j wide profile / G6.5j.4b atomic path: a target whose channel
        // mask writes nothing needs no colour read/modify/write; sColorCheck
        // still counts passing fragments/samples and advances the target.
        when(wideJobEnabled) { wideColorSkips := wideColorSkips + 1.U }
        when(atomSerialActive) { atomMaskSkips := atomMaskSkips + 1.U }
        state := sColorCheck
      }.elsewhen(isNarrowColorFormat(colorFormatV(colorIdx)) &&
           (writeMaskV(colorIdx) & colorFormatPresentMask(
             colorFormatV(colorIdx))).orR === false.B) {
        // R8/R8G8: mask bits for absent channels write nothing, so avoid the
        // colour line read entirely while still counting/advancing the target.
        state := sColorCheck
      }.elsewhen(isExtColorFormat(colorFormatV(colorIdx)) &&
           (writeMaskV(colorIdx) & colorFormatPresentMask(
             colorFormatV(colorIdx))).orR === false.B) {
        state := sColorCheck
      }.otherwise {
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := Mux(atomSerialActive,
          alignDown64(atomElemAddrOf(pixel)), colorLineAddr)
        when(io.mem.req.ready) {
          when(atomSerialActive) {
            atomLineLoads := atomLineLoads + 1.U
          }
          state := sColorWait
        }
      }
    }

    is(sColorWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        colorLine := io.mem.resp.bits.data
        when(curExtNeedSecond) {
          state := sExtRead1
        }.otherwise {
          state := sColorCheck
        }
      }
    }

    is(sExtRead1) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := false.B
      io.mem.req.bits.addr := colorLineAddr + 64.U
      when(io.mem.req.ready) { state := sExtRead1Wait }
    }
    is(sExtRead1Wait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        extLine1 := io.mem.resp.bits.data
        state := sColorCheck
      }
    }

    is(sColorCheck) {
      // The depth/coverage test runs once per fragment; `passed` must not be
      // counted once per render target. `querySamples` is the Vulkan
      // occlusion-query count: one per passed fragment at 1x and the popcount
      // of the per-sample pass mask at 4x/8x.
      when(fragPass && colorIdx === 0.U) {
        passed := passed + 1.U
        querySamples := querySamples +
          Mux(msaa, PopCount(samplePass).pad(32), 1.U)
      }
      when(colorCount === 0.U) { state := sNext }
        .elsewhen((writeMaskV(colorIdx) &
                   colorFormatPresentMask(colorFormatV(colorIdx))).orR) {
          when(isExtColorFormat(colorFormatV(colorIdx))) {
            extWork0 := colorLine
            extWork1 := extLine1
            extStrb0 := 0.U
            extStrb1 := 0.U
            extSampleIdx := 0.U
            state := sExtSample
          }.otherwise {
            state := sColorWr
          }
        }.otherwise { state := sColorAdvance }
    }

    is(sColorWr) {
      val idxWord = colorWordIdx
      val curMask = writeMaskV(colorIdx)
      val curMaskEff = curMask & colorFormatPresentMask(colorFormatV(colorIdx))
      val curWord = blendModeV(colorIdx)
      val curFmt = colorFormatV(colorIdx)
      val oldExtSel = c.ropWide.B && latFullExtBlend
      val oldExtCfg = latFullBlend(colorIdx)
      // Source 1 is carried in fragment-record words 12/13 (target 0 only;
      // RGBA32F with a dual-source output is rejected before staging).
      val src1_32 = Mux(colorIdx === 0.U, wordOf(fragLine, 12), 0.U(32.W))
      val src1_64 = Mux(colorIdx === 0.U,
        Cat(wordOf(fragLine, 13), wordOf(fragLine, 12)), 0.U(64.W))
      val atomAddrNow = atomElemAddrOf(pixel)
      val atomDstNow = atomReadElem(colorLine, atomAddrNow)
      val atomCmp = wordOf(fragLine, 4)
      val atomCmp64Now = Cat(wordOf(fragLine, 5), wordOf(fragLine, 4))
      // G6.5h alpha-to-one: replace each target's source alpha with 1.0 in
      // its storage format before blending/storage. Coverage above used the
      // unmodified target-0 alpha.
      val src32One = Mux(alphaToOne,
        Mux(curFmt === 1.U, curSrcColor | "hC0000000".U(32.W),
            curSrcColor | "hFF000000".U(32.W)),
        curSrcColor)
      // RGBA16 source: 1x extended-source jobs place each target's encoded
      // 64-bit source in its line-1 slot; legacy single-target jobs keep
      // fragment words 7/8.
      val slotBase64 = (colorIdx << 2)(3, 0)
      val slot64Lo = readWord(fragExtLine, slotBase64)
      val slot64Hi = readWord(fragExtLine, (slotBase64 + 1.U)(3, 0))
      val line64Src = Cat(slot64Hi, slot64Lo)
      val src64Sel = Mux(extSrcMode && !msaa, line64Src, fragColor64)
      val src64One = Mux(alphaToOne,
        src64Sel | "hFFFF000000000000".U(64.W), src64Sel)
      when(atomSerialActive) {
        // G6.5j.4b/batch-13 strict serial atomic colour RMW (depth/stencil
        // jobs, 1..3 tails and out-of-range fallback lanes). Exact order.
        val atomOut32 = atomApplyWord(atomDstNow(31, 0), fragColor, atomCmp,
                                      atomFormat, atomOp, curMask)
        val atomOut64 = Mux(atomFormat === 5.U,
          atomApply64(atomDstNow, fragColor64, atomCmp64Now, atomOp, curMask),
          atomOut32.pad(64))
        io.mem.req.bits.data :=
          atomReplaceElem(colorLine, atomAddrNow, atomOut64)
        io.mem.req.bits.strb :=
          atomStrobe64(atomAddrNow, atomFormat, curMask)
      }.otherwise {
      when(msaa) {
        // Per-sample colour words: 32-bit formats store one word/sample,
        // RGBA16 stores two words/sample, RGBA32F stores four words/sample
        // (one 64-byte line per 4x pixel). Only passing covered samples
        // change; the write is a single line with their strobes ORed.
        val words = Wire(Vec(16, UInt(32.W)))
        for (i <- 0 until 16) { words(i) := wordOf(colorLine, i) }
        when(curFmt === 4.U) {
          val strobes = Wire(Vec(16, UInt(4.W)))
          for (i <- 0 until 16) { strobes(i) := 0.U(4.W) }
          val srcWords = VecInit((0 until 4).map(k =>
            wordOf(fragLine, 12 + k)))
          for (s <- 0 until 8) {
            when(samplePass(s) && (s.U < sampleCount)) {
              for (k <- 0 until 4) {
                val widx = (idxWord + (4 * s + k).U)(3, 0)
                when(curMask(k)) {
                  words(widx) := srcWords(k)
                  strobes(widx) := 0xF.U(4.W)
                }
              }
            }
          }
          io.mem.req.bits.data := words.asUInt
          io.mem.req.bits.strb := Cat(strobes.reverse).asUInt
        }.elsewhen(curFmt === 3.U) {
          for (s <- 0 until 8) {
            when(samplePass(s)) {
              val widx = (idxWord + (2 * s).U)(3, 0)
              val widx1 = (idxWord + (2 * s + 1).U)(3, 0)
              val d0 = readWord(colorLine, widx)
              val d1 = readWord(colorLine, widx1)
              val (b0, b1) = blend16Select(src64One, src1_64, Cat(d1, d0),
                curWord, oldExtCfg, latFullConst, latExtConst, curMask,
                oldExtSel)
              words(widx) := b0
              words(widx1) := b1
            }
          }
          val bstrbs = (0 until 8).map { s =>
            val widx = (idxWord + (2 * s).U)(3, 0)
            Mux(samplePass(s),
                (bytePairMask(curMask).pad(64) << (widx << 2))(63, 0),
                0.U(64.W))
          }
          io.mem.req.bits.data := words.asUInt
          io.mem.req.bits.strb := bstrbs.reduce(_ | _)
        }.otherwise {
          for (s <- 0 until 8) {
            when(samplePass(s)) {
              val widx = (idxWord + s.U)(3, 0)
              val dst = readWord(colorLine, widx)
              val blended = Mux(curFmt === 1.U,
                blend10Select(src32One, src1_32, dst, curWord, oldExtCfg,
                  latFullConst, latExtConst, curMask, oldExtSel),
                blend8Select(src32One, src1_32, dst, curWord, oldExtCfg,
                  latFullConst, latExtConst, curMask, curFmt, oldExtSel))
              words(widx) := blended
            }
          }
          val mstrbMask = Mux(curFmt === 1.U, 0xF.U(4.W), curMask)
          val mstrbs = (0 until 8).map { s =>
            val widx = (idxWord + s.U)(3, 0)
            Mux(samplePass(s),
                (mstrbMask.pad(64) << (widx << 2))(63, 0),
                0.U(64.W))
          }
          io.mem.req.bits.data := words.asUInt
          io.mem.req.bits.strb := mstrbs.reduce(_ | _)
        }
      }.otherwise {
        when(curFmt === 4.U) {
          // 128-bit RGBA32F replace: raw IEEE-754 source words in fragment
          // record words 12..15 (R,G,B,A); per-component write mask keeps
          // unselected destination words and strobes only selected 4-byte
          // lanes. Blend/MSAA/resolve were rejected before memory.
          val words = Wire(Vec(16, UInt(32.W)))
          for (i <- 0 until 16) { words(i) := wordOf(colorLine, i) }
          val strobes = Wire(Vec(16, UInt(4.W)))
          for (i <- 0 until 16) { strobes(i) := 0.U(4.W) }
          val srcWords = VecInit((0 until 4).map(k =>
            wordOf(fragLine, 12 + k)))
          for (k <- 0 until 4) {
            val widx = (idxWord + k.U)(3, 0)
            when(curMask(k)) {
              words(widx) := srcWords(k)
              strobes(widx) := 0xF.U(4.W)
            }
          }
          io.mem.req.bits.data := words.asUInt
          io.mem.req.bits.strb := Cat(strobes.reverse).asUInt
        }.elsewhen(curFmt === 3.U) {
          val d0 = readWord(colorLine, idxWord)
          val d1 = readWord(colorLine, (idxWord + 1.U)(3, 0))
          val (n0, n1) = blend16Select(src64One, src1_64, Cat(d1, d0),
            curWord, oldExtCfg, latFullConst, latExtConst, curMask,
            oldExtSel)
          io.mem.req.bits.data := replaceWordPair(colorLine, idxWord, n0, n1)
          io.mem.req.bits.strb :=
            (bytePairMask(curMask).pad(64) << (idxWord << 2))(63, 0)
        }.elsewhen(isNarrowColorFormat(curFmt)) {
          // R8/R8G8 1x replace/write-mask: byte-addressed pixels with
          // present-channel strobes only (absent G/B/A bits are ignored).
          val byteIdx = colorAddr(5, 0)
          val byteIdx1 = (byteIdx + 1.U)(5, 0)
          val srcR = curSrcColor(7, 0)
          val srcG = curSrcColor(15, 8)
          val data0 = replaceByte(colorLine, byteIdx, srcR)
          val data = Mux(curFmt === 6.U,
            replaceByte(data0, byteIdx1, srcG), data0)
          val bit0 = curMaskEff(0)
          val bit1 = Mux(curFmt === 6.U, curMaskEff(1), false.B)
          val baseStrb = Cat(Fill(62, 0.U(1.W)), bit1, bit0)
          io.mem.req.bits.data := data
          io.mem.req.bits.strb := (baseStrb << byteIdx)(63, 0)
        }.otherwise {
          val dst = readWord(colorLine, idxWord)
          val blended = Mux(curFmt === 1.U,
            blend10Select(src32One, src1_32, dst, curWord, oldExtCfg,
              latFullConst, latExtConst, curMask, oldExtSel),
            blend8Select(src32One, src1_32, dst, curWord, oldExtCfg,
              latFullConst, latExtConst, curMask, curFmt, oldExtSel))
          // The 10:10:10:2 fields are not byte-aligned, so an enabled field
          // writes the whole 32-bit pixel word (disabled fields carry the
          // destination value).
          val strbMask = Mux(curFmt === 1.U, 0xF.U(4.W), curMask)
          io.mem.req.bits.data := replaceWord(colorLine, idxWord, blended)
          io.mem.req.bits.strb := pixelStrb(strbMask, idxWord)
        }
      }
      }
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := Mux(atomSerialActive,
        alignDown64(atomAddrNow), colorLineAddr)
      when(io.mem.req.ready) {
        when(atomSerialActive) {
          atomLineWrites := atomLineWrites + 1.U
          atomUpdates := atomUpdates + 1.U
          when(atomOp === 7.U && atomMaskEffNz(atomFormat, curMask)) {
            val eq = Mux(atomFormat === 5.U,
              atomDstNow === atomCmp64Now,
              Mux((atomFormat === 2.U) || (atomFormat === 4.U),
                atomDstNow(15, 0) === atomCmp(15, 0),
                atomDstNow(31, 0) === atomCmp))
            when(eq) { atomCasOk := atomCasOk + 1.U }
              .otherwise { atomCasFail := atomCasFail + 1.U }
          }
        }
        state := sColorWrWait
      }
    }

    is(sColorWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) { state := sColorAdvance }
    }

    // -------------------- generic extended colour per-sample path
    is(sExtSample) {
      val eFmt = colorFormatV(colorIdx)
      val eBpp = colorFormatBytes(eFmt)
      val eMask = writeMaskV(colorIdx)
      val ePresent = colorFormatPresentMask(eFmt)
      val eMaskAny = (eMask & ePresent).orR
      val eSamples = Mux(msaa, sampleCount, 1.U(4.W))
      // Compute the sample start in bytes within the combined two-line window.
      val eSampleOff = (extSampleIdx.pad(8) * eBpp.pad(8))(7, 0)
      val eComb = (Mux(curExtNeedSecond, 0.U(8.W),
                       colorAddr(5, 0).pad(8)) + eSampleOff)(7, 0)
      val eLineSel = curExtNeedSecond && (eComb >= 64.U(8.W))
      val eLineOff = Mux(eLineSel, (eComb - 64.U)(5, 0), eComb(5, 0))
      val eLineData = Mux(eLineSel, extWork1, extWork0)
      val eOldPix = extLineGetPixel(eLineData, eLineOff)
      val eWord = blendModeV(colorIdx)
      val eLogicEn = eWord(31) && eWord(30)
      val eIsFloat = fmtIsExtFloat(eFmt)
      val eFloatBlend = extSrcMode && eIsFloat &&
        floatBlendWordActive(eWord) && !eLogicEn
      val eUseLine1 = extSrcMode && ((eBpp > 4.U) || eFloatBlend)
      val slotBase = (colorIdx << 2)(3, 0)
      val slotW0 = readWord(fragExtLine, slotBase)
      val slotW1 = readWord(fragExtLine, (slotBase + 1.U)(3, 0))
      val slotW2 = readWord(fragExtLine, (slotBase + 2.U)(3, 0))
      val slotW3 = readWord(fragExtLine, (slotBase + 3.U)(3, 0))
      val slot64 = Cat(slotW1, slotW0)
      val slot128 = Cat(slotW3, slotW2, slotW1, slotW0)
      val eSrc64 = Cat(wordOf(fragLine, 13), wordOf(fragLine, 12))
      val eSrc128 = Cat(wordOf(fragLine, 15), wordOf(fragLine, 14),
                        wordOf(fragLine, 13), wordOf(fragLine, 12))
      val lineSrc = Mux(eBpp === 16.U(32.W), slot128,
                        Cat(0.U(64.W), slot64))
      val eSrc = Mux(eUseLine1 && (eBpp > 4.U),
                  lineSrc,
                  Mux(eBpp <= 4.U(32.W), Cat(0.U(96.W), curSrcColor),
                    Mux(eBpp === 8.U(32.W), Cat(0.U(64.W), eSrc64),
                      eSrc128)))
      val eSrc1 = Mux(colorIdx === 0.U, wordOf(fragLine, 12), 0.U(32.W))
      val eActive = Mux(msaa, samplePass(extSampleIdx(2, 0)), fragPass)
      val eWrite = eActive && eMaskAny
      when(eFloatBlend) {
        // 1x-only sequential four-channel binary32 blend datapath.
        when(eWrite) {
          floatFmt := eFmt
          floatOldPix := eOldPix
          floatAcc := eOldPix
          floatSrcW := VecInit(Seq(slotW0, slotW1, slotW2, slotW3))
          floatMask := eMask
          floatWord := eWord
          floatLineData := eLineData
          floatLineSel := eLineSel
          floatLineOff := eLineOff
          floatBpp := eBpp
          floatActive := true.B
          floatCh := 0.U
          state := sExtFloatCh
        }.otherwise {
          state := sExtWrite0
        }
      }.otherwise {
        val eApplied = extApplyColor(eFmt, eOldPix, eSrc, eSrc1, eMask,
          blendModeV(colorIdx), latExtConst, alphaToOne)
        val eLineNew = extLinePutPixel(eLineData, eLineOff, eBpp,
                                       eApplied(127, 0))
        val eStrb = extLineStrobe(eLineOff, eBpp)
        when(eWrite) {
          when(eLineSel) {
            extWork1 := eLineNew
            extStrb1 := extStrb1 | eStrb
          }.otherwise {
            extWork0 := eLineNew
            extStrb0 := extStrb0 | eStrb
          }
        }
        when(extSampleIdx + 1.U === eSamples) {
          state := sExtWrite0
        }.otherwise {
          extSampleIdx := extSampleIdx + 1.U
        }
      }
    }

    is(sExtFloatCh) {
      val fNew = f32BlendChannel(floatFmt, floatOldPix, floatAcc,
        (0 until 4).map(i => floatSrcW(i)), floatCh, floatMask, floatWord,
        latExtConst)
      floatAcc := fNew
      when(floatCh === 3.U) {
        when(floatActive) {
          val eLineNew = extLinePutPixel(floatLineData, floatLineOff,
            floatBpp, fNew)
          val eStrb = extLineStrobe(floatLineOff, floatBpp)
          when(floatLineSel) {
            extWork1 := eLineNew
            extStrb1 := extStrb1 | eStrb
          }.otherwise {
            extWork0 := eLineNew
            extStrb0 := extStrb0 | eStrb
          }
        }
        state := sExtWrite0
      }.otherwise {
        floatCh := floatCh + 1.U
      }
    }

    is(sExtWrite0) {
      when(extStrb0.orR) {
        io.mem.req.valid := true.B
        io.mem.req.bits.write := true.B
        io.mem.req.bits.addr := colorLineAddr
        io.mem.req.bits.data := extWork0
        io.mem.req.bits.strb := extStrb0
        when(io.mem.req.ready) { state := sExtWrite0Wait }
      }.elsewhen(extStrb1.orR) {
        state := sExtWrite1
      }.otherwise {
        state := sColorAdvance
      }
    }
    is(sExtWrite0Wait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        state := Mux(extStrb1.orR, sExtWrite1, sColorAdvance)
      }
    }
    is(sExtWrite1) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := colorLineAddr + 64.U
      io.mem.req.bits.data := extWork1
      io.mem.req.bits.strb := extStrb1
      when(io.mem.req.ready) { state := sExtWrite1Wait }
    }
    is(sExtWrite1Wait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) { state := sColorAdvance }
    }

    // Advance the batched MRT cursor: every target reuses the same depth-test
    // decision and the same fragment record, never replaying the stream.
    is(sColorAdvance) {
      // Compare before incrementing: Chisel's `+` truncates to the operand
      // width, so `colorIdx + 1.U` wraps 3 -> 0 and would loop forever.
      when(colorCount === 0.U) {
        state := sNext
      }.elsewhen(colorIdx < colorCount - 1.U) {
        colorIdx := colorIdx + 1.U
        state := sColorReq
      }.otherwise {
        state := sNext
      }
    }

    // ----------------------------------------------------------------- next
    is(sNext) {
      when(fullJobEnabled) {
        fullFallbackFrags := fullFallbackFrags + 1.U
      }
      when(wideJobEnabled) {
        wideFallbackFrags := wideFallbackFrags + 1.U
        when(latWideGroup === 1.U) {
          wide2FallbackFrags := wide2FallbackFrags + 1.U
        }
      }
      when(wide3Selected) {
        wide3FallbackFrags := wide3FallbackFrags + 1.U
      }
      when(wide4Selected) {
        wide4FallbackFrags := wide4FallbackFrags + 1.U
      }
      when(idx + 1.U === fragCount) {
        when(earlyZ && countOut =/= 0.U) {
          state := sEzCountWr
        }.elsewhen(msaa &&
                   (resolveEnable || latDepthResolveMode =/= 0.U ||
                    latStencilResolveMode =/= 0.U)) {
          resolveRestart()
          resolveTarget := 0.U
          state := Mux(resolveEnable, sResolveReq,
                       Mux(latDepthResolveMode =/= 0.U, sDResReq,
                           sSResReq))
        }.elsewhen(queryAddr =/= 0.U) {
          state := sQueryRead
        }.otherwise {
          state := sFinish
        }
      }.otherwise {
        idx := idx + 1.U
        state := sFragReq
      }
    }

    // ------------------------------------------------- Nx->1x colour resolve
    // Exact per-channel average of the stored samples, rounded to nearest:
    // RGBA8/sRGB8_ALPHA8 average each stored 8-bit channel byte (sRGB stays
    // encoded), RGB10A2 averages its 10:10:10:2 fields, RGBA16 averages its
    // four 16-bit fields. N = 4 or 8.
    is(sResolveReq) {
      when(fullSkipZeroBase && curResolveBase === 0.U) {
        when(resolveTarget < colorCount - 1.U) {
          resolveTarget := resolveTarget + 1.U
          resolveRestart()
        }.elsewhen(latDepthResolveMode =/= 0.U) {
          resolveRestart()
          state := sDResReq
        }.elsewhen(latStencilResolveMode =/= 0.U) {
          resolveRestart()
          state := sSResReq
        }.elsewhen(queryAddr =/= 0.U) {
          state := sQueryRead
        }.otherwise {
          state := sFinish
        }
      }.otherwise {
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := alignDown64(resolveColorAddr)
        when(io.mem.req.ready) { state := sResolveWait }
      }
    }

    is(sResolveWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        colorLine := io.mem.resp.bits.data
        when(resolveNeedSecond) {
          state := sResolveRead1
        }.otherwise {
          state := sResolveWr
        }
      }
    }

    is(sResolveRead1) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := false.B
      io.mem.req.bits.addr := alignDown64(resolveColorAddr) + 64.U
      when(io.mem.req.ready) { state := sResolveRead1Wait }
    }
    is(sResolveRead1Wait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        resolveLine1 := io.mem.resp.bits.data
        state := sResolveWr
      }
    }

    is(sResolveWr) {
      val base = resolveColorAddr(5, 2)
      val effMask = Mux(fullPartialActive && fullResolveMask =/= 0.U,
        fullResolveMask & fullCoverageMask, fullCoverageMask)
      val selCnt = PopCount(effMask).pad(32)
      def selected(s: Int): Bool = (s.U < sampleCount) && effMask(s)
      def divRound(sum: UInt, cnt: UInt, w: Int): UInt = {
        val cases = (1 to 8).map { c =>
          val q = ((sum + (c / 2).U(32.W)) / c.U(32.W))(w - 1, 0)
          c.U(32.W) -> q
        }
        MuxLookup(cnt, 0.U(w.W))(cases)
      }
      def avgCh8(shift: Int): UInt = {
        val sum = (0 until 8).map { s =>
          Mux(selected(s),
              readWord(colorLine, (base + s.U)(3, 0))(shift + 7, shift).pad(32),
              0.U(32.W))
        }.reduce(_ +& _)
        divRound(sum, selCnt, 8)
      }
      def avgField10(off: Int, w: Int): UInt = {
        val sum = (0 until 8).map { s =>
          val word = readWord(colorLine, (base + s.U)(3, 0))
          Mux(selected(s),
              word(off + w - 1, off).pad(32), 0.U(32.W))
        }.reduce(_ +& _)
        divRound(sum, selCnt, w)
      }
      def avgField16(shift: Int): UInt = {
        val sum = (0 until 8).map { s =>
          val lo = readWord(colorLine, (base + (2 * s).U)(3, 0))
          val hi = readWord(colorLine, (base + (2 * s + 1).U)(3, 0))
          val v = Cat(hi, lo)
          Mux(selected(s), v(shift + 15, shift).pad(32), 0.U(32.W))
        }.reduce(_ +& _)
        divRound(sum, selCnt, 16)
      }
      val out8 = Cat(avgCh8(24), avgCh8(16), avgCh8(8), avgCh8(0))
      val out10 = Cat(avgField10(30, 2), avgField10(20, 10),
                      avgField10(10, 10), avgField10(0, 10))
      val outLo = Cat(avgField16(16), avgField16(0))
      val outHi = Cat(avgField16(48), avgField16(32))
      val out32 = Mux(resolveFmt === 1.U, out10, out8)
      def avgFloat32(ch: Int): UInt = {
        val zeroWord = 0.U(32.W)
        val sum = (0 until 8).foldLeft(zeroWord) { (acc, s) =>
          val widxAll = (base.pad(6) + (4 * s + ch).U(6.W))(4, 0)
          val useL1 = resolveNeedSecond && (widxAll >= 16.U)
          val w0 = readWord(colorLine, widxAll(3, 0))
          val w1 = readWord(resolveLine1, (widxAll - 16.U)(3, 0))
          val sw = Mux(selected(s), Mux(useL1, w1, w0), zeroWord)
          fp32Add(acc, sw)
        }
        fp32DivPow2(sum, Mux(selCnt === 8.U, 3.U(8.W), 2.U(8.W)))
      }
      val outF4 = VecInit((0 until 4).map(c => avgFloat32(c)))
      val addr4 = curResolveBase + (resolvePix << 2)
      val addr8 = curResolveBase + (resolvePix << 3)
      val addr16 = curResolveBase + (resolvePix << 4)
      val addr = Mux(resolveFmt === 4.U, addr16,
        Mux(resolveFmt === 3.U, addr8, addr4))
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := alignDown64(addr)
      when(resolveFmt === 4.U) {
        val dataLine = (0 until 4).foldLeft(0.U(c.dataBits.W)) {
          case (line, k) =>
            replaceWord(line, (addr(5, 2) + k.U)(3, 0), outF4(k))
        }
        io.mem.req.bits.data := dataLine
        io.mem.req.bits.strb :=
          (0xFFFF.U(64.W) << (addr(5, 2) << 2))(63, 0)
      }.elsewhen(resolveFmt === 3.U) {
        io.mem.req.bits.data :=
          replaceWordPair(0.U(c.dataBits.W), addr(5, 2), outLo, outHi)
        io.mem.req.bits.strb :=
          (0xFF.U(64.W) << (addr(5, 2) << 2))(63, 0)
      }.otherwise {
        io.mem.req.bits.data := VecInit(Seq.fill(16)(out32)).asUInt
        io.mem.req.bits.strb :=
          (0xF.U(64.W) << (addr(5, 2) << 2))(63, 0)
      }
      when(io.mem.req.ready) { state := sResolveWrWait }
    }

    is(sResolveWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(resolveDone) {
          when(resolveTarget < colorCount - 1.U) {
            resolveTarget := resolveTarget + 1.U
            resolveRestart()
            state := sResolveReq
          }.elsewhen(latDepthResolveMode =/= 0.U) {
            resolveRestart()
            state := sDResReq
          }.elsewhen(latStencilResolveMode =/= 0.U) {
            resolveRestart()
            state := sSResReq
          }.elsewhen(queryAddr =/= 0.U) {
            state := sQueryRead
          }.otherwise {
            state := sFinish
          }
        }.otherwise {
          resolveAdvance()
          state := sResolveReq
        }
      }
    }

    // ------------------------------------------- depth/stencil Nx->1x resolve
    // Depth resolves to a separate 1x raw-depth u32 per pixel in the ROP's
    // format domain (24-bit raw for D24/D24S8, 32-bit raw for D32); stencil
    // resolves to a separate 1x u8 per pixel. Modes: 1 sample-zero, 2 average
    // (depth only; stencil average faults 3), 3 min, 4 max.
    is(sDResReq) {
      when(fullSkipZeroBase && latDepthResolveBase === 0.U) {
        when(latStencilResolveMode =/= 0.U) {
          resolveRestart()
          state := sSResReq
        }.elsewhen(queryAddr =/= 0.U) {
          state := sQueryRead
        }.otherwise {
          state := sFinish
        }
      }.otherwise {
        val depthResAddr = depthBase +
          (resolvePix.pad(c.addrBits) *
           Mux(msaa8, 32.U(32.W), 16.U(32.W)).pad(c.addrBits))(c.addrBits - 1, 0)
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := alignDown64(depthResAddr)
        when(io.mem.req.ready) { state := sDResWait }
      }
    }

    is(sDResWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        depthLine := io.mem.resp.bits.data
        state := sDResWr
      }
    }

    is(sDResWr) {
      val srcAddr = depthBase +
        (resolvePix.pad(c.addrBits) *
         Mux(msaa8, 32.U(32.W), 16.U(32.W)).pad(c.addrBits))(c.addrBits - 1, 0)
      val srcBase = srcAddr(5, 2)
      val is32 = depthFormat === 2.U
      def rawDepth(s: Int): UInt = {
        val w = readWord(depthLine, (srcBase + s.U)(3, 0))
        Mux(is32, w, w(23, 0).pad(32))
      }
      val effMask = Mux(fullPartialActive && fullResolveMask =/= 0.U,
        fullResolveMask & fullCoverageMask, fullCoverageMask)
      val selCnt = PopCount(effMask).pad(32)
      val firstIdx = PriorityEncoder(effMask)
      def selected(s: Int): Bool = (s.U < sampleCount) && effMask(s)
      val rawV = VecInit((0 until 8).map(s => rawDepth(s)))
      val firstVal = rawV(firstIdx)
      val sum = (0 until 8).map { s =>
        Mux(selected(s), rawDepth(s).pad(36), 0.U(36.W))
      }.reduce(_ +& _)
      val avgW = MuxLookup(selCnt, 0.U(36.W))(
        (1 to 8).map { c =>
          val q = ((sum + (c / 2).U(36.W)) / c.U(36.W))(35, 0)
          c.U(32.W) -> q
        })
      val avg = avgW(31, 0)
      val minv = (0 until 8).foldLeft(firstVal) { (acc, s) =>
        val v = Mux(selected(s), rawDepth(s), firstVal)
        Mux(v < acc, v, acc)
      }
      val maxv = (0 until 8).foldLeft(firstVal) { (acc, s) =>
        val v = Mux(selected(s), rawDepth(s), firstVal)
        Mux(v > acc, v, acc)
      }
      val out = MuxLookup(latDepthResolveMode, firstVal)(Seq(
        1.U -> firstVal,
        2.U -> avg,
        3.U -> minv,
        4.U -> maxv
      ))
      val outMasked = Mux(is32, out, out(23, 0).pad(32))
      val addr = latDepthResolveBase + (resolvePix << 2)
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := alignDown64(addr)
      io.mem.req.bits.data := VecInit(Seq.fill(16)(outMasked)).asUInt
      io.mem.req.bits.strb :=
        (0xF.U(64.W) << (addr(5, 2) << 2))(63, 0)
      when(io.mem.req.ready) { state := sDResWrWait }
    }

    is(sDResWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(resolveDone) {
          when(latStencilResolveMode =/= 0.U) {
            resolveRestart()
            state := sSResReq
          }.elsewhen(queryAddr =/= 0.U) {
            state := sQueryRead
          }.otherwise {
            state := sFinish
          }
        }.otherwise {
          resolveAdvance()
          state := sDResReq
        }
      }
    }

    is(sSResReq) {
      when(fullSkipZeroBase && latStencilResolveBase === 0.U) {
        when(queryAddr =/= 0.U) {
          state := sQueryRead
        }.otherwise {
          state := sFinish
        }
      }.otherwise {
        val packedAddr = depthBase +
          (resolvePix.pad(c.addrBits) *
           Mux(msaa8, 32.U(32.W), 16.U(32.W)).pad(c.addrBits))(c.addrBits - 1, 0)
        val sepAddr = stencilBase +
          (resolvePix.pad(c.addrBits) *
           Mux(msaa8, 8.U(32.W), 4.U(32.W)).pad(c.addrBits))(c.addrBits - 1, 0)
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := alignDown64(
          Mux(depthFormat === 1.U, packedAddr, sepAddr))
        when(io.mem.req.ready) { state := sSResWait }
      }
    }

    is(sSResWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        stencilLine := io.mem.resp.bits.data
        state := sSResWr
      }
    }

    is(sSResWr) {
      val packed = depthFormat === 1.U
      val srcWordBase = (depthBase +
        (resolvePix.pad(c.addrBits) *
         Mux(msaa8, 32.U(32.W), 16.U(32.W)).pad(c.addrBits))(c.addrBits - 1, 0))(5, 2)
      val srcByteBase = (stencilBase +
        (resolvePix.pad(c.addrBits) *
         Mux(msaa8, 8.U(32.W), 4.U(32.W)).pad(c.addrBits))(c.addrBits - 1, 0))(5, 0)
      def stencilVal(s: Int): UInt =
        Mux(packed,
            readWord(stencilLine, (srcWordBase + s.U)(3, 0))(31, 24),
            readByte(stencilLine, (srcByteBase.pad(10) + s.U)(5, 0)))
      val effMask = Mux(fullPartialActive && fullResolveMask =/= 0.U,
        fullResolveMask & fullCoverageMask, fullCoverageMask)
      val firstIdx = PriorityEncoder(effMask)
      def selected(s: Int): Bool = (s.U < sampleCount) && effMask(s)
      val stV = VecInit((0 until 8).map(s => stencilVal(s)))
      val s0 = stV(firstIdx)
      val minv = (0 until 8).foldLeft(s0) { (acc, s) =>
        val v = Mux(selected(s), stencilVal(s), s0)
        Mux(v < acc, v, acc)
      }
      val maxv = (0 until 8).foldLeft(s0) { (acc, s) =>
        val v = Mux(selected(s), stencilVal(s), s0)
        Mux(v > acc, v, acc)
      }
      val out = MuxLookup(latStencilResolveMode, s0)(Seq(
        1.U -> s0,
        3.U -> minv,
        4.U -> maxv
      ))
      val addr = latStencilResolveBase + resolvePix
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := alignDown64(addr)
      io.mem.req.bits.data := VecInit(Seq.fill(64)(out)).asUInt
      io.mem.req.bits.strb := (1.U(64.W) << addr(5, 0))(63, 0)
      when(io.mem.req.ready) { state := sSResWrWait }
    }

    is(sSResWrWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(resolveDone) {
          when(queryAddr =/= 0.U) {
            state := sQueryRead
          }.otherwise {
            state := sFinish
          }
        }.otherwise {
          resolveAdvance()
          state := sSResReq
        }
      }
    }

    // ------------------------------------------------------------ fast clear
    is(sClearWr) {
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := clrAddr
      io.mem.req.bits.data := clrData
      io.mem.req.bits.strb := clrValidMask & clrFieldMask
      when(io.mem.req.ready) { state := sClearWait }
    }

    is(sClearWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) { state := sClearNext }
    }

    is(sClearNext) {
      clearLines := clearLines + 1.U
      when(clrAddr + 64.U >= clrEnd) {
        when(clr2D && (clrRow + 1.U < clrRows)) {
          clrRow := clrRow + 1.U
          startClearRow(clrPhase, clrRow + 1.U)
        }.otherwise {
          when(clr2D) { clrRow := 0.U }
          val next = clrPhase + 1.U
          when(clrPhase < 4.U) {
            when(clrMask(0) && next < colorCount) {
              startClearPhase(next)
            }.elsewhen(clrMask(1)) {
              startClearPhase(4.U)
            }.elsewhen(clrMask(2)) {
              startClearPhase(5.U)
            }.otherwise {
              state := sFinish
            }
          }.elsewhen(clrPhase === 4.U) {
            when(clrMask(2)) {
              startClearPhase(5.U)
            }.otherwise {
              state := sFinish
            }
          }.otherwise {
            state := sFinish
          }
        }
      }.otherwise {
        clrAddr := clrAddr + 64.U
        state := sClearWr
      }
    }

    // ------------------------------------------------- G6.9b query accumulate
    // Read the aligned 64-byte line holding the u64 result, add the 32-bit
    // passed-sample/fragment count with carry into the high word, and write
    // the 8 result bytes back (single-outstanding memory port).
    is(sQueryRead) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := alignDown64(queryAddr)
      when(io.mem.req.ready) { state := sQueryWait }
    }

    is(sQueryWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        queryLine := io.mem.resp.bits.data
        state := sQueryWrite
      }
    }

    is(sQueryWrite) {
      val qWordIdx = queryAddr(5, 2)
      val oldLo = readWord(queryLine, qWordIdx)
      val oldHi = readWord(queryLine, (qWordIdx + 1.U)(3, 0))
      val sum = oldLo.pad(33) + querySamples.pad(33)
      val newLo = sum(31, 0)
      val newHi = oldHi + sum(32)
      io.mem.req.valid := true.B
      io.mem.req.bits.write := true.B
      io.mem.req.bits.addr := alignDown64(queryAddr)
      io.mem.req.bits.data :=
        replaceWordPair(queryLine, qWordIdx, newLo, newHi)
      io.mem.req.bits.strb :=
        (0xFF.U(64.W) << (qWordIdx << 2))(63, 0)
      when(io.mem.req.ready) {
        queryLast := querySamples
        state := sQueryWriteWait
      }
    }

    is(sQueryWriteWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) { state := sFinish }
    }

    // ------------------------------------- G6.5j opt-in wide dual-lane path
    // Two fragment records are loaded into lane registers, their test/apply
    // and blend/apply steps execute together, and each unique attachment line
    // is read once and written once per pair. Lane 1 observes lane 0's updated
    // line buffer (strict in-pair order) so same-pixel/same-line collisions
    // are exact. Out-of-range pairs fall back to the serial path at the same
    // index, preserving the original fault/partial-effect order.
    is(sWFragReq0) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragAddr
      when(io.mem.req.ready) { state := sWFragWait0 }
    }

    is(sWFragWait0) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        wLine0 := line
        wX0 := wordOf(line, 0)
        wY0 := wordOf(line, 1)
        wDepth0 := wordOf(line, 2)
        wColor0 := wordOf(line, 6)
        wColor64_0 := Cat(wordOf(line, 8), wordOf(line, 7))
        state := sWFragReq1
      }
    }

    is(sWFragReq1) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragAddr + 64.U
      when(io.mem.req.ready) { state := sWFragWait1 }
    }

    is(sWFragWait1) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        val lx1 = wordOf(line, 0)
        val ly1 = wordOf(line, 1)
        wLine1 := line
        wX1 := lx1
        wY1 := ly1
        wDepth1 := wordOf(line, 2)
        wColor1 := wordOf(line, 6)
        wColor64_1 := Cat(wordOf(line, 8), wordOf(line, 7))
        when(wX0 >= width.pad(32) || wY0 >= height.pad(32) ||
             lx1 >= width.pad(32) || ly1 >= height.pad(32)) {
          // Preserve serial fault/partial-effect order for out-of-range lanes.
          state := sFragReq
        }.otherwise {
          wdDirty0 := false.B
          wdDirty1 := false.B
          wsDirty0 := false.B
          wsDirty1 := false.B
          wcDirty0 := false.B
          wcDirty1 := false.B
          wdStrb0 := 0.U
          wdStrb1 := 0.U
          wsStrb0 := 0.U
          wsStrb1 := 0.U
          wcStrb0 := 0.U
          wcStrb1 := 0.U
          wPass0 := false.B
          wPass1 := false.B
          wStep := 0.U
          state := sWStep
        }
      }
    }

    is(sWStep) {
      when(wStep === 0.U) {
        when(!wNeedDepthLine) {
          wStep := Mux(wNeedSepStencil, 2.U, 4.U)
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.addr := wDepthLine0
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 1.U) {
        when(wSameDepthLine || !wNeedDepthLine) {
          wStep := Mux(wNeedSepStencil, 2.U, 4.U)
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.addr := wDepthLine1
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 2.U) {
        when(!wNeedSepStencil) {
          wStep := 4.U
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.addr := wStencilLine0
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 3.U) {
        when(!wNeedSepStencil || wSameStencilLine) {
          wStep := 4.U
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.addr := wStencilLine1
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 4.U) {
        // Dual-lane stencil/depth test and in-order line-buffer update.
        val dWord0 = readWord(wdData0, wDepthWordIdx0)
        val sVal0 = Mux(depthFormat === 2.U,
          readByte(wsData0, wStencilByteIdx0), dWord0(31, 24))
        val stOk0 = Mux(stencilEnable, stencilPass(sVal0), true.B)
        val srcD0 = finalDepth(wDepth0)
        val dstD0 = Mux(depthFormat === 2.U, dWord0, dWord0(23, 0).pad(32))
        val depOk0 = Mux(depthEnable,
          depthPass(srcD0, dstD0) && depthBoundsPass(srcD0), true.B)
        val pass0 = stOk0 && depOk0
        val op0 = Mux(!stOk0, stencilSfail,
                      Mux(depOk0, stencilZpass, stencilZfail))
        val rawSt0 = stencilApply(op0, sVal0)
        val mergedSt0 = (rawSt0 & stencilWriteMask) |
          (sVal0 & ~stencilWriteMask)
        val sDirty0 = stencilEnable && (mergedSt0 =/= sVal0)
        val dDirty0 = depthEnable && depthWrite && pass0
        val sepSt0 = wNeedSepStencil && sDirty0
        val wsLine0Out = Mux(sepSt0,
          replaceByte(wsData0, wStencilByteIdx0, mergedSt0), wsData0)
        val wsStrbAdd0 = Mux(sepSt0,
          (1.U(64.W) << wStencilByteIdx0)(63, 0), 0.U(64.W))
        val dWrite0 = dDirty0 || ((depthFormat === 1.U) && sDirty0)
        val dNewWord0 = Mux(depthFormat === 2.U, srcD0,
          Mux(depthFormat === 1.U,
            Cat(Mux(sDirty0, mergedSt0, dWord0(31, 24)),
                Mux(dDirty0, srcD0(23, 0), dWord0(23, 0))),
            Cat(dWord0(31, 24),
                Mux(dDirty0, srcD0(23, 0), dWord0(23, 0)))))
        val dByteMask0 = Mux(depthFormat === 2.U, 0xF.U(4.W),
          Mux(depthFormat === 1.U,
            Mux(dDirty0, 0x7.U(4.W), 0.U(4.W)) |
              Mux(sDirty0, 0x8.U(4.W), 0.U(4.W)),
            0x7.U(4.W)))
        val dStrobe0 = Mux(dWrite0,
          pixelStrb(dByteMask0, wDepthWordIdx0), 0.U(64.W))
        val dLine0Out = Mux(dWrite0,
          replaceWord(wdData0, wDepthWordIdx0, dNewWord0), wdData0)

        // Lane 1 starts from lane 0's updated slot when both share a line.
        val dLine1Base = Mux(wSameDepthLine, dLine0Out, wdData1)
        val sLine1Base = Mux(wSameStencilLine, wsLine0Out, wsData1)
        val dWord1 = readWord(dLine1Base, wDepthWordIdx1)
        val sVal1 = Mux(depthFormat === 2.U,
          readByte(sLine1Base, wStencilByteIdx1), dWord1(31, 24))
        val stOk1 = Mux(stencilEnable, stencilPass(sVal1), true.B)
        val srcD1 = finalDepth(wDepth1)
        val dstD1 = Mux(depthFormat === 2.U, dWord1, dWord1(23, 0).pad(32))
        val depOk1 = Mux(depthEnable,
          depthPass(srcD1, dstD1) && depthBoundsPass(srcD1), true.B)
        val pass1 = stOk1 && depOk1
        val op1 = Mux(!stOk1, stencilSfail,
                      Mux(depOk1, stencilZpass, stencilZfail))
        val rawSt1 = stencilApply(op1, sVal1)
        val mergedSt1 = (rawSt1 & stencilWriteMask) |
          (sVal1 & ~stencilWriteMask)
        val sDirty1 = stencilEnable && (mergedSt1 =/= sVal1)
        val dDirty1 = depthEnable && depthWrite && pass1
        val sepSt1 = wNeedSepStencil && sDirty1
        val wsLine1Updated = Mux(sepSt1,
          replaceByte(sLine1Base, wStencilByteIdx1, mergedSt1), sLine1Base)
        val wsStrbAdd1 = Mux(sepSt1,
          (1.U(64.W) << wStencilByteIdx1)(63, 0), 0.U(64.W))
        val dWrite1 = dDirty1 || ((depthFormat === 1.U) && sDirty1)
        val dNewWord1 = Mux(depthFormat === 2.U, srcD1,
          Mux(depthFormat === 1.U,
            Cat(Mux(sDirty1, mergedSt1, dWord1(31, 24)),
                Mux(dDirty1, srcD1(23, 0), dWord1(23, 0))),
            Cat(dWord1(31, 24),
                Mux(dDirty1, srcD1(23, 0), dWord1(23, 0)))))
        val dByteMask1 = Mux(depthFormat === 2.U, 0xF.U(4.W),
          Mux(depthFormat === 1.U,
            Mux(dDirty1, 0x7.U(4.W), 0.U(4.W)) |
              Mux(sDirty1, 0x8.U(4.W), 0.U(4.W)),
            0x7.U(4.W)))
        val dStrobe1 = Mux(dWrite1,
          pixelStrb(dByteMask1, wDepthWordIdx1), 0.U(64.W))
        val dLine1Updated = Mux(dWrite1,
          replaceWord(dLine1Base, wDepthWordIdx1, dNewWord1), dLine1Base)

        val wdData0Next = Mux(wSameDepthLine, dLine1Updated, dLine0Out)
        val wdData1Next = Mux(wSameDepthLine, wdData1, dLine1Updated)
        val wdStrb0Next = wdStrb0 | dStrobe0 |
          Mux(wSameDepthLine, dStrobe1, 0.U(64.W))
        val wdStrb1Next = wdStrb1 |
          Mux(!wSameDepthLine, dStrobe1, 0.U(64.W))
        val wdDirty0Next = wdDirty0 || dWrite0 ||
          (wSameDepthLine && dWrite1)
        val wdDirty1Next = wdDirty1 || (!wSameDepthLine && dWrite1)
        val wsData0Next = Mux(wSameStencilLine, wsLine1Updated, wsLine0Out)
        val wsData1Next = Mux(wSameStencilLine, wsData1, wsLine1Updated)
        val wsStrb0Next = wsStrb0 | wsStrbAdd0 |
          Mux(wSameStencilLine, wsStrbAdd1, 0.U(64.W))
        val wsStrb1Next = wsStrb1 |
          Mux(!wSameStencilLine, wsStrbAdd1, 0.U(64.W))
        val wsDirty0Next = wsDirty0 || sepSt0 ||
          (wSameStencilLine && sepSt1)
        val wsDirty1Next = wsDirty1 || (!wSameStencilLine && sepSt1)

        wdData0 := wdData0Next
        wdData1 := wdData1Next
        wdStrb0 := wdStrb0Next
        wdStrb1 := wdStrb1Next
        wdDirty0 := wdDirty0Next
        wdDirty1 := wdDirty1Next
        wsData0 := wsData0Next
        wsData1 := wsData1Next
        wsStrb0 := wsStrb0Next
        wsStrb1 := wsStrb1Next
        wsDirty0 := wsDirty0Next
        wsDirty1 := wsDirty1Next
        wPass0 := pass0
        wPass1 := pass1
        val passCount = Mux(pass0, 1.U(32.W), 0.U) +
          Mux(pass1, 1.U(32.W), 0.U)
        passed := passed + passCount
        querySamples := querySamples + passCount
        val samePixel = wPixel0 === wPixel1
        val colorActive = writeMaskV(0).orR && (pass0 || pass1)
        val hazardPair = samePixel ||
          (wNeedDepthLine && wSameDepthLine) ||
          (wNeedSepStencil && wSameStencilLine) ||
          (colorActive && wSameColorLine)
        when(hazardPair) { wideHazardPairs := wideHazardPairs + 1.U }
        when(samePixel) { wideCollisions := wideCollisions + 1.U }
        when(writeMaskV(0).orR === false.B && (pass0 || pass1)) {
          wideColorSkips := wideColorSkips + passCount
        }
        wStep := 5.U
      }.elsewhen(wStep === 5.U) {
        when(!wdDirty0) {
          wStep := 6.U
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.write := true.B
          io.mem.req.bits.addr := wDepthLine0
          io.mem.req.bits.data := wdData0
          io.mem.req.bits.strb := wdStrb0
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 6.U) {
        when(!wdDirty1) {
          wStep := 7.U
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.write := true.B
          io.mem.req.bits.addr := wDepthLine1
          io.mem.req.bits.data := wdData1
          io.mem.req.bits.strb := wdStrb1
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 7.U) {
        when(!wsDirty0) {
          wStep := 8.U
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.write := true.B
          io.mem.req.bits.addr := wStencilLine0
          io.mem.req.bits.data := wsData0
          io.mem.req.bits.strb := wsStrb0
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 8.U) {
        when(!wsDirty1) {
          wStep := 9.U
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.write := true.B
          io.mem.req.bits.addr := wStencilLine1
          io.mem.req.bits.data := wsData1
          io.mem.req.bits.strb := wsStrb1
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 9.U) {
        when(!((wPass0 || wPass1) && writeMaskV(0).orR)) {
          wStep := 14.U
        }.elsewhen(!(wPass0 && writeMaskV(0).orR)) {
          wStep := 10.U
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.addr := wColorLine0
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 10.U) {
        when(!(wPass1 && writeMaskV(0).orR &&
               !(wPass0 && wSameColorLine))) {
          wStep := 11.U
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.addr := wColorLine1
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 11.U) {
        val fmt = colorFormatV(0)
        val cMask = writeMaskV(0)
        val cMode = blendModeV(0)(3, 0)
        val extCfg = latFullBlend(0)
        val useExt = latFullExtBlend
        val lane0Active = wPass0 && cMask.orR
        val cWord0 = readWord(wcData0, wColorWordIdx0)
        val cWord0Hi = readWord(wcData0, (wColorWordIdx0 + 1.U)(3, 0))
        val (c16N0, c16N1) = blend16Words(wColor64_0,
          Cat(cWord0Hi, cWord0), cMode, cMask)
        val (e16N0, e16N1) = extBlend16Words(wColor64_0,
          Cat(cWord0Hi, cWord0), extCfg, latFullConst, cMask)
        val cLine16_0 = replaceWordPair(wcData0, wColorWordIdx0,
                                        Mux(useExt, e16N0, c16N0),
                                        Mux(useExt, e16N1, c16N1))
        val cStrobe16_0 =
          (bytePairMask(cMask).pad(64) << (wColorWordIdx0 << 2))(63, 0)
        val cBlend32_0 = Mux(fmt === 1.U,
          Mux(useExt,
            extBlend10Word(wColor0, cWord0, extCfg, latFullConst, cMask),
            blend10Word(wColor0, cWord0, cMode, cMask)),
          Mux(useExt,
            extBlend8Word(wColor0, cWord0, extCfg, latFullConst, cMask, fmt),
            blend8Word(wColor0, cWord0, cMode, cMask, fmt)))
        val cLine32_0 = replaceWord(wcData0, wColorWordIdx0, cBlend32_0)
        val cStrobe32_0 = pixelStrb(
          Mux(fmt === 1.U, 0xF.U(4.W), cMask), wColorWordIdx0)
        val cNewLine0 = Mux(fmt === 3.U, cLine16_0, cLine32_0)
        val cStrobeLane0 = Mux(fmt === 3.U, cStrobe16_0, cStrobe32_0)
        val cLine0Out = Mux(lane0Active, cNewLine0, wcData0)
        val cStrbAdd0 = Mux(lane0Active, cStrobeLane0, 0.U(64.W))

        val lane1Slot0 = wPass0 && wSameColorLine && cMask.orR
        val cLine1Base = Mux(lane1Slot0, cLine0Out, wcData1)
        val cWord1 = readWord(cLine1Base, wColorWordIdx1)
        val cWord1Hi = readWord(cLine1Base, (wColorWordIdx1 + 1.U)(3, 0))
        val (c16M0, c16M1) = blend16Words(wColor64_1,
          Cat(cWord1Hi, cWord1), cMode, cMask)
        val (e16M0, e16M1) = extBlend16Words(wColor64_1,
          Cat(cWord1Hi, cWord1), extCfg, latFullConst, cMask)
        val cLine16_1 = replaceWordPair(cLine1Base, wColorWordIdx1,
                                        Mux(useExt, e16M0, c16M0),
                                        Mux(useExt, e16M1, c16M1))
        val cStrobe16_1 =
          (bytePairMask(cMask).pad(64) << (wColorWordIdx1 << 2))(63, 0)
        val cBlend32_1 = Mux(fmt === 1.U,
          Mux(useExt,
            extBlend10Word(wColor1, cWord1, extCfg, latFullConst, cMask),
            blend10Word(wColor1, cWord1, cMode, cMask)),
          Mux(useExt,
            extBlend8Word(wColor1, cWord1, extCfg, latFullConst, cMask, fmt),
            blend8Word(wColor1, cWord1, cMode, cMask, fmt)))
        val cLine32_1 = replaceWord(cLine1Base, wColorWordIdx1, cBlend32_1)
        val cStrobe32_1 = pixelStrb(
          Mux(fmt === 1.U, 0xF.U(4.W), cMask), wColorWordIdx1)
        val cNewLine1 = Mux(fmt === 3.U, cLine16_1, cLine32_1)
        val cStrobeLane1 = Mux(fmt === 3.U, cStrobe16_1, cStrobe32_1)
        val lane1Active = wPass1 && cMask.orR
        val cLine1Out = Mux(lane1Active, cNewLine1, cLine1Base)
        val cStrbAdd1 = Mux(lane1Active, cStrobeLane1, 0.U(64.W))

        wcData0 := Mux(lane1Slot0, cLine1Out, cLine0Out)
        wcData1 := Mux(lane1Slot0, wcData1, cLine1Out)
        wcStrb0 := wcStrb0 | cStrbAdd0 |
          Mux(lane1Slot0, cStrbAdd1, 0.U(64.W))
        wcStrb1 := wcStrb1 |
          Mux(!lane1Slot0, cStrbAdd1, 0.U(64.W))
        wcDirty0 := wcDirty0 || lane0Active ||
          (lane1Slot0 && lane1Active)
        wcDirty1 := wcDirty1 || (!lane1Slot0 && lane1Active)
        wStep := 12.U
      }.elsewhen(wStep === 12.U) {
        when(!wcDirty0) {
          wStep := 13.U
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.write := true.B
          io.mem.req.bits.addr := wColorLine0
          io.mem.req.bits.data := wcData0
          io.mem.req.bits.strb := wcStrb0
          when(io.mem.req.ready) { state := sWWait }
        }
      }.elsewhen(wStep === 13.U) {
        when(!wcDirty1) {
          wStep := 14.U
        }.otherwise {
          io.mem.req.valid := true.B
          io.mem.req.bits.write := true.B
          io.mem.req.bits.addr := wColorLine1
          io.mem.req.bits.data := wcData1
          io.mem.req.bits.strb := wcStrb1
          when(io.mem.req.ready) { state := sWWait }
        }
      }.otherwise {
        state := sWAdvance
      }
    }

    is(sWWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(wStep === 0.U) { wdData0 := io.mem.resp.bits.data }
          .elsewhen(wStep === 1.U) { wdData1 := io.mem.resp.bits.data }
          .elsewhen(wStep === 2.U) { wsData0 := io.mem.resp.bits.data }
          .elsewhen(wStep === 3.U) { wsData1 := io.mem.resp.bits.data }
          .elsewhen(wStep === 9.U) { wcData0 := io.mem.resp.bits.data }
          .elsewhen(wStep === 10.U) { wcData1 := io.mem.resp.bits.data }
        wStep := wStep + 1.U
        state := sWStep
      }
    }

    is(sWAdvance) {
      widePairs := widePairs + 1.U
      wideFastFrags := wideFastFrags + 2.U
      when(idx + 2.U === fragCount) {
        // The pair consumed the final two records.
        state := sWFragEnd
      }.elsewhen(idx + 3.U === fragCount) {
        // One fragment remains: the serial path handles it exactly.
        idx := idx + 2.U
        state := sFragReq
      }.otherwise {
        idx := idx + 2.U
        state := sWFragReq0
      }
    }

    // --------------------------- G6.5j continuation opt-in 4-lane quad path
    // Four 1x single-target normal fragment records are loaded into lane
    // registers; the depth/stencil test and colour blending/apply run as one
    // ordered chain across lanes 0..3, so a later lane observes every earlier
    // lane's updated depth/stencil/colour line when they share a line or
    // pixel. Each unique attachment line is loaded once and written once per
    // quad with the union of the lanes' byte strobes. Out-of-range quads and
    // tails fall back to the serial path at the exact same stream index.
    is(sQFragReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragBase +
        ((idx + qRecIdx.pad(32)) << strideShift)
      when(io.mem.req.ready) { state := sQFragWait }
    }

    is(sQFragWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        qX(qRecIdx) := wordOf(line, 0)
        qY(qRecIdx) := wordOf(line, 1)
        qDepth(qRecIdx) := wordOf(line, 2)
        qColor(qRecIdx) := wordOf(line, 6)
        qColor64(qRecIdx) := Cat(wordOf(line, 8), wordOf(line, 7))
        when(qRecIdx === 3.U) {
          qRecIdx := 0.U
          state := sQCheck
        }.otherwise {
          qRecIdx := qRecIdx + 1.U
          state := sQFragReq
        }
      }
    }

    is(sQCheck) {
      val inBounds = (0 until 4).map(k =>
        (qX(k) < width.pad(32)) && (qY(k) < height.pad(32))).reduce(_ && _)
      when(inBounds) {
        qStep := 0.U
        for (k <- 0 until 4) {
          qPass(k) := false.B
          qdStrb(k) := 0.U
          qdDirty(k) := false.B
          qsStrb(k) := 0.U
          qsDirty(k) := false.B
          qcStrb(k) := 0.U
          qcDirty(k) := false.B
        }
        state := sQStep
      }.otherwise {
        // Preserve serial fault/partial-effect order: process from lane 0.
        state := sFragReq
      }
    }

    is(sQStep) {
      // qStep 0..3: unique depth-line loads; 4..7: unique separate-stencil
      // line loads; 8: ordered 4-lane test/apply; 9..12 / 13..16: unique
      // depth/stencil line writes; 17..20: unique active colour line loads;
      // 21: ordered 4-lane colour blend/apply; 22..25: colour line writes;
      // 26: advance.
      for (k <- 0 until 4) {
        when(qStep === k.U) {
          when(qDepthLoadNeed(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.addr := qDepthLine(k)
            when(io.mem.req.ready) { state := sQWait }
          }.otherwise {
            qStep := qStep + 1.U
          }
        }
        when(qStep === (4 + k).U) {
          when(qStencilLoadNeed(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.addr := qStencilLine(k)
            when(io.mem.req.ready) { state := sQWait }
          }.otherwise {
            qStep := qStep + 1.U
          }
        }
      }

      when(qStep === 8.U) {
        var dUpd: Seq[UInt] = Seq.empty[UInt]
        var sUpd: Seq[UInt] = Seq.empty[UInt]
        var laneDirtyD: Seq[Bool] = Seq.empty[Bool]
        var laneStrbD: Seq[UInt] = Seq.empty[UInt]
        var laneDirtyS: Seq[Bool] = Seq.empty[Bool]
        var laneStrbS: Seq[UInt] = Seq.empty[UInt]
        var lanePass: Seq[Bool] = Seq.empty[Bool]
        for (k <- 0 until 4) {
          val baseD = (0 until k).foldLeft(qdData(k))((acc, j) =>
            Mux(qSameDepth(k, j), dUpd(j), acc))
          val baseS = (0 until k).foldLeft(qsData(k))((acc, j) =>
            Mux(qSameStencil(k, j), sUpd(j), acc))
          val dWord = readWord(baseD, qDepthWordIdx(k))
          val sVal = Mux(depthFormat === 2.U,
            readByte(baseS, qStencilByteIdx(k)), dWord(31, 24))
          val stOk = Mux(stencilEnable, stencilPass(sVal), true.B)
          val srcD = finalDepth(qDepth(k))
          val dstD = Mux(depthFormat === 2.U, dWord, dWord(23, 0).pad(32))
          val depOk = Mux(depthEnable,
            depthPass(srcD, dstD) && depthBoundsPass(srcD), true.B)
          val pass = stOk && depOk
          val op = Mux(!stOk, stencilSfail,
                       Mux(depOk, stencilZpass, stencilZfail))
          val rawSt = stencilApply(op, sVal)
          val mergedSt = (rawSt & stencilWriteMask) |
            (sVal & ~stencilWriteMask)
          val sDirty = stencilEnable && (mergedSt =/= sVal)
          val dDirtyK = depthEnable && depthWrite && pass
          val sepSt = wNeedSepStencil && sDirty
          val sLineK = Mux(sepSt,
            replaceByte(baseS, qStencilByteIdx(k), mergedSt), baseS)
          val sStrbK = Mux(sepSt,
            (1.U(64.W) << qStencilByteIdx(k))(63, 0), 0.U(64.W))
          val dWrite = dDirtyK || ((depthFormat === 1.U) && sDirty)
          val dNewWord = Mux(depthFormat === 2.U, srcD,
            Mux(depthFormat === 1.U,
              Cat(Mux(sDirty, mergedSt, dWord(31, 24)),
                  Mux(dDirtyK, srcD(23, 0), dWord(23, 0))),
              Cat(dWord(31, 24),
                  Mux(dDirtyK, srcD(23, 0), dWord(23, 0)))))
          val dByteMask = Mux(depthFormat === 2.U, 0xF.U(4.W),
            Mux(depthFormat === 1.U,
              Mux(dDirtyK, 0x7.U(4.W), 0.U(4.W)) |
                Mux(sDirty, 0x8.U(4.W), 0.U(4.W)),
              0x7.U(4.W)))
          val dLineK = Mux(dWrite,
            replaceWord(baseD, qDepthWordIdx(k), dNewWord), baseD)
          val dStrbK = Mux(dWrite,
            pixelStrb(dByteMask, qDepthWordIdx(k)), 0.U(64.W))
          dUpd = dUpd :+ dLineK
          sUpd = sUpd :+ sLineK
          laneDirtyD = laneDirtyD :+ dWrite
          laneStrbD = laneStrbD :+ dStrbK
          laneDirtyS = laneDirtyS :+ sepSt
          laneStrbS = laneStrbS :+ sStrbK
          lanePass = lanePass :+ pass
          qPass(k) := pass
        }
        for (k <- 0 until 4) {
          val finalD = (k + 1 until 4).foldLeft(dUpd(k))((acc, j) =>
            Mux(qSameDepth(j, k), dUpd(j), acc))
          val dirtyD = (k + 1 until 4).foldLeft(laneDirtyD(k))((acc, j) =>
            acc || Mux(qSameDepth(j, k), laneDirtyD(j), false.B))
          val strbD = (k + 1 until 4).foldLeft(laneStrbD(k))((acc, j) =>
            acc | Mux(qSameDepth(j, k), laneStrbD(j), 0.U(64.W)))
          when(qFirstDepth(k)) {
            qdData(k) := finalD
            qdDirty(k) := dirtyD
            qdStrb(k) := strbD
          }.otherwise {
            qdDirty(k) := false.B
            qdStrb(k) := 0.U
          }
          val finalS = (k + 1 until 4).foldLeft(sUpd(k))((acc, j) =>
            Mux(qSameStencil(j, k), sUpd(j), acc))
          val dirtyS = (k + 1 until 4).foldLeft(laneDirtyS(k))((acc, j) =>
            acc || Mux(qSameStencil(j, k), laneDirtyS(j), false.B))
          val strbS = (k + 1 until 4).foldLeft(laneStrbS(k))((acc, j) =>
            acc | Mux(qSameStencil(j, k), laneStrbS(j), 0.U(64.W)))
          when(wNeedSepStencil && qFirstStencil(k)) {
            qsData(k) := finalS
            qsDirty(k) := dirtyS
            qsStrb(k) := strbS
          }.otherwise {
            qsDirty(k) := false.B
            qsStrb(k) := 0.U
          }
        }
        val passCount = lanePass
          .map(p => Mux(p, 1.U(32.W), 0.U(32.W)))
          .reduce(_ + _)
        passed := passed + passCount
        querySamples := querySamples + passCount
        val samePixelAny = (for (i <- 0 until 4; j <- i + 1 until 4)
          yield qSamePixel(i, j)).reduce(_ || _)
        val sameDepthAny = wNeedDepthLine &&
          (for (i <- 0 until 4; j <- i + 1 until 4)
            yield qSameDepth(i, j)).reduce(_ || _)
        val sameStencilAny = wNeedSepStencil &&
          (for (i <- 0 until 4; j <- i + 1 until 4)
            yield qSameStencil(i, j)).reduce(_ || _)
        val sameColorAny = (for (i <- 0 until 4; j <- i + 1 until 4)
          yield (lanePass(i) && lanePass(j) && writeMaskV(0).orR &&
                 qSameColor(i, j))).reduce(_ || _)
        val hazardQuad = samePixelAny || sameDepthAny ||
          sameStencilAny || sameColorAny
        when(hazardQuad) { wide2HazardQuads := wide2HazardQuads + 1.U }
        when(samePixelAny) { wide2Collisions := wide2Collisions + 1.U }
        when(writeMaskV(0).orR === false.B &&
             (lanePass(0) || lanePass(1) || lanePass(2) || lanePass(3))) {
          wideColorSkips := wideColorSkips + passCount
        }
        qStep := 9.U
      }

      for (k <- 0 until 4) {
        when(qStep === (9 + k).U) {
          when(qdDirty(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.write := true.B
            io.mem.req.bits.addr := qDepthLine(k)
            io.mem.req.bits.data := qdData(k)
            io.mem.req.bits.strb := qdStrb(k)
            when(io.mem.req.ready) { state := sQWait }
          }.otherwise {
            qStep := qStep + 1.U
          }
        }
        when(qStep === (13 + k).U) {
          when(qsDirty(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.write := true.B
            io.mem.req.bits.addr := qStencilLine(k)
            io.mem.req.bits.data := qsData(k)
            io.mem.req.bits.strb := qsStrb(k)
            when(io.mem.req.ready) { state := sQWait }
          }.otherwise {
            qStep := qStep + 1.U
          }
        }
        when(qStep === (17 + k).U) {
          when(qColorLoadNeed(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.addr := qColorLine(k)
            when(io.mem.req.ready) { state := sQWait }
          }.otherwise {
            qStep := qStep + 1.U
          }
        }
      }

      when(qStep === 21.U) {
        val cMask = writeMaskV(0)
        val fmt = colorFormatV(0)
        val cMode = blendModeV(0)(3, 0)
        val extCfg = latFullBlend(0)
        val useExt = latFullExtBlend
        var cUpd: Seq[UInt] = Seq.empty[UInt]
        var laneStrbC: Seq[UInt] = Seq.empty[UInt]
        var laneDirtyC: Seq[Bool] = Seq.empty[Bool]
        for (k <- 0 until 4) {
          val active = qPass(k) && cMask.orR
          val base = (0 until k).foldLeft(qcData(k))((acc, j) =>
            Mux(laneDirtyC(j) && qSameColor(k, j), cUpd(j), acc))
          val cWord = readWord(base, qColorWordIdx(k))
          val cWordHi = readWord(base, (qColorWordIdx(k) + 1.U)(3, 0))
          val (c16N0, c16N1) = blend16Words(qColor64(k),
            Cat(cWordHi, cWord), cMode, cMask)
          val (e16N0, e16N1) = extBlend16Words(qColor64(k),
            Cat(cWordHi, cWord), extCfg, latFullConst, cMask)
          val cLine16 = replaceWordPair(base, qColorWordIdx(k),
                                        Mux(useExt, e16N0, c16N0),
                                        Mux(useExt, e16N1, c16N1))
          val cStrobe16 =
            (bytePairMask(cMask).pad(64) << (qColorWordIdx(k) << 2))(63, 0)
          val cBlend32 = Mux(fmt === 1.U,
            Mux(useExt,
              extBlend10Word(qColor(k), cWord, extCfg, latFullConst, cMask),
              blend10Word(qColor(k), cWord, cMode, cMask)),
            Mux(useExt,
              extBlend8Word(qColor(k), cWord, extCfg, latFullConst, cMask,
                            fmt),
              blend8Word(qColor(k), cWord, cMode, cMask, fmt)))
          val cLine32 = replaceWord(base, qColorWordIdx(k), cBlend32)
          val cStrobe32 = pixelStrb(
            Mux(fmt === 1.U, 0xF.U(4.W), cMask), qColorWordIdx(k))
          val newLine = Mux(fmt === 3.U, cLine16, cLine32)
          val strbLane = Mux(fmt === 3.U, cStrobe16, cStrobe32)
          cUpd = cUpd :+ Mux(active, newLine, base)
          laneStrbC = laneStrbC :+
            Mux(active, strbLane, 0.U(64.W))
          laneDirtyC = laneDirtyC :+ active
        }
        for (k <- 0 until 4) {
          val finalC = (k + 1 until 4).foldLeft(cUpd(k))((acc, j) =>
            Mux(laneDirtyC(j) && qSameColor(j, k), cUpd(j), acc))
          val dirtyC = (k + 1 until 4).foldLeft(laneDirtyC(k))((acc, j) =>
            acc || (laneDirtyC(j) && qSameColor(j, k)))
          val strbC = (k + 1 until 4).foldLeft(laneStrbC(k))((acc, j) =>
            acc | Mux(laneDirtyC(j) && qSameColor(j, k),
                      laneStrbC(j), 0.U(64.W)))
          when(qColorActive(k) && qFirstActiveColor(k)) {
            qcData(k) := finalC
            qcDirty(k) := dirtyC
            qcStrb(k) := strbC
          }.otherwise {
            qcDirty(k) := false.B
            qcStrb(k) := 0.U
          }
        }
        qStep := 22.U
      }

      for (k <- 0 until 4) {
        when(qStep === (22 + k).U) {
          when(qcDirty(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.write := true.B
            io.mem.req.bits.addr := qColorLine(k)
            io.mem.req.bits.data := qcData(k)
            io.mem.req.bits.strb := qcStrb(k)
            when(io.mem.req.ready) { state := sQWait }
          }.otherwise {
            qStep := qStep + 1.U
          }
        }
      }

      when(qStep === 26.U) { state := sQAdvance }
    }

    is(sQWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(qStep < 4.U) {
          qdData(qStep(1, 0)) := io.mem.resp.bits.data
        }.elsewhen(qStep < 8.U) {
          qsData((qStep - 4.U)(1, 0)) := io.mem.resp.bits.data
        }.elsewhen(qStep >= 17.U && qStep < 21.U) {
          qcData((qStep - 17.U)(1, 0)) := io.mem.resp.bits.data
        }
        qStep := qStep + 1.U
        state := sQStep
      }
    }

    is(sQAdvance) {
      wide2Quads := wide2Quads + 1.U
      wide2FastFrags := wide2FastFrags + 4.U
      when(idx + 4.U === fragCount) {
        state := sWFragEnd
      }.elsewhen(idx + 8.U <= fragCount) {
        idx := idx + 4.U
        qRecIdx := 0.U
        state := sQFragReq
      }.otherwise {
        // 1..3 trailing records are completed by the serial path.
        idx := idx + 4.U
        qRecIdx := 0.U
        state := sFragReq
      }
    }

    // ---------------- G6.5j.3 opt-in bounded wide early-Z pairing path
    // 1x non-Hi-Z early-Z jobs fetch 2 or 4 consecutive 64-byte records into
    // lane registers, load each unique depth/optional-stencil line once,
    // evaluate all lanes' invariant test in one cycle and compact surviving
    // records in exact stream order. No attachment writes are issued, so
    // shared-pixel/shared-line lanes need no forwarding chain; unique line
    // reads are shared and survivors are written once each into their
    // compacted slots. Out-of-range groups and 1..3 tails fall back to the
    // exact serial path at the same stream index.
    is(sEFragReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragBase +
        ((idx + eRecIdx.pad(32)) << strideShift)
      when(io.mem.req.ready) { state := sEFragWait }
    }

    is(sEFragWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        eLine(eRecIdx) := line
        qX(eRecIdx) := wordOf(line, 0)
        qY(eRecIdx) := wordOf(line, 1)
        qDepth(eRecIdx) := wordOf(line, 2)
        when(eRecIdx.pad(3) + 1.U === eLanes) {
          eRecIdx := 0.U
          state := sECheck
        }.otherwise {
          eRecIdx := eRecIdx + 1.U
          state := sEFragReq
        }
      }
    }

    is(sECheck) {
      val inBounds = (0 until 4).map { k =>
        val active = k.U(3.W) < eLanes
        !active || ((qX(k) < width.pad(32)) &&
                    (qY(k) < height.pad(32)))
      }.reduce(_ && _)
      when(inBounds) {
        eStep := 0.U
        state := sELoad
      }.otherwise {
        // Preserve serial fault/partial-effect order for out-of-range lanes.
        state := sFragReq
      }
    }

    is(sELoad) {
      // Load each unique depth line (lanes 0..3 request slots) and unique
      // separate-stencil line (slots 4..7) once, in lane order.
      val act = VecInit((0 until 8).map { i =>
        val k = i % 4
        if (i < 4) {
          (k.U(3.W) < eLanes) && qDepthLoadNeed(k)
        } else {
          (k.U(3.W) < eLanes) && qStencilLoadNeed(k)
        }
      })
      val take = VecInit((0 until 8).map(i =>
        (i.U(4.W) >= eStep) && act(i)))
      when(take.asUInt.orR) {
        val pick = PriorityEncoder(take.asUInt)
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := Mux(pick < 4.U(4.W),
          qDepthLine(pick(1, 0)), qStencilLine(pick(1, 0)))
        when(io.mem.req.ready) {
          eStep := pick.pad(4)
          state := sELoadWait
        }
      }.otherwise {
        state := sETest
      }
    }

    is(sELoadWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(eStep < 4.U) {
          qdData(eStep(1, 0)) := io.mem.resp.bits.data
        }.otherwise {
          qsData((eStep - 4.U)(1, 0)) := io.mem.resp.bits.data
        }
        eStep := eStep + 1.U
        state := sELoad
      }
    }

    is(sETest) {
      val inLane = (0 until 4).map(k => k.U(3.W) < eLanes)
      val lanePassW = Wire(Vec(4, Bool()))
      for (k <- 0 until 4) {
        val dLine = (0 to k).foldLeft(qdData(k)) { (acc, j) =>
          Mux(qDepthLoadNeed(j) && qSameDepth(k, j), qdData(j), acc)
        }
        val sLine = (0 to k).foldLeft(qsData(k)) { (acc, j) =>
          Mux(qStencilLoadNeed(j) && qSameStencil(k, j),
              qsData(j), acc)
        }
        val dWord = readWord(dLine, qDepthWordIdx(k))
        val sVal = Mux(depthFormat === 2.U,
          readByte(sLine, qStencilByteIdx(k)), dWord(31, 24))
        val stOk = Mux(stencilEnable, stencilPass(sVal), true.B)
        val srcD = finalDepth(qDepth(k))
        val dstD = Mux(depthFormat === 2.U, dWord, dWord(23, 0).pad(32))
        val depOk = Mux(depthEnable,
          depthPass(srcD, dstD) && depthBoundsPass(srcD), true.B)
        lanePassW(k) := inLane(k) && stOk && depOk
        ePass(k) := inLane(k) && stOk && depOk
      }
      val passCount = lanePassW
        .map(p => Mux(p, 1.U(32.W), 0.U(32.W)))
        .reduce(_ + _)
      val samePixelAny = (for (i <- 0 until 4; j <- i + 1 until 4)
        yield inLane(i) && inLane(j) && qSamePixel(i, j))
        .reduce(_ || _)
      val sameDepthAny = wNeedDepthLine &&
        (for (i <- 0 until 4; j <- i + 1 until 4)
          yield inLane(i) && inLane(j) && qSameDepth(i, j))
        .reduce(_ || _)
      val sameStencilAny = wNeedSepStencil &&
        (for (i <- 0 until 4; j <- i + 1 until 4)
          yield inLane(i) && inLane(j) && qSameStencil(i, j))
        .reduce(_ || _)
      val hazardGroup = samePixelAny || sameDepthAny || sameStencilAny
      wide3Groups := wide3Groups + 1.U
      wide3FastFrags := wide3FastFrags + eLanes.pad(32)
      wide3PassedFrags := wide3PassedFrags + passCount
      when(hazardGroup) { wide3HazardGroups := wide3HazardGroups + 1.U }
      when(samePixelAny) { wide3Collisions := wide3Collisions + 1.U }
      eOutIdx := 0.U
      state := sECompact
    }

    is(sECompact) {
      val pend = VecInit((0 until 4).map(k =>
        (k.U(3.W) < eLanes) && (k.U(3.W) >= eOutIdx) && ePass(k)))
      when(pend.asUInt.orR) {
        val pick = PriorityEncoder(pend.asUInt)
        io.mem.req.valid := true.B
        io.mem.req.bits.write := true.B
        io.mem.req.bits.addr := fragBase + (passed << strideShift)
        io.mem.req.bits.data := eLine(pick(1, 0))
        io.mem.req.bits.strb := Fill(64, 1.U)
        when(io.mem.req.ready) {
          eOutIdx := pick.pad(3) + 1.U
          state := sECompactWait
        }
      }.otherwise {
        state := sEAdvance
      }
    }

    is(sECompactWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        passed := passed + 1.U
        state := sECompact
      }
    }

    is(sEAdvance) {
      val nextIdx = idx + eLanes.pad(32)
      when(nextIdx === fragCount) {
        state := sWFragEnd
      }.elsewhen(nextIdx + eLanes.pad(32) <= fragCount) {
        idx := nextIdx
        eRecIdx := 0.U
        state := sEFragReq
      }.otherwise {
        // 1..3 trailing records run through the exact serial path.
        idx := nextIdx
        eRecIdx := 0.U
        state := sFragReq
      }
    }

    // ---------------- G6.5j.4a opt-in bounded wide 4x MSAA early-Z grouping
    // Eligible 4x MSAA early-Z (optional Hi-Z) jobs fetch 2 or 4 consecutive
    // 128-byte records (line 0 + side line) into lane registers. Whole-group
    // bounds precheck preserves the exact serial fault index: any bad lane
    // falls back to the serial stream at the group start. Optional Hi-Z tile
    // lookup runs in lane order with the same masks/counters as serial, then
    // each unique depth/stencil line is read once for active lanes, all lanes'
    // per-sample tests evaluate together, and surviving records compact both
    // lines in exact stream order. Tails and ineligible jobs use sFragReq.
    is(sW4FragReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragBase +
        ((idx + w4RecIdx.pad(32)) << 7) + Mux(w4Side, 64.U, 0.U)
      when(io.mem.req.ready) { state := sW4FragWait }
    }

    is(sW4FragWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(w4Side) {
          w4SideLine(w4RecIdx(1, 0)) := io.mem.resp.bits.data
          w4Side := false.B
          when(w4RecIdx + 1.U === wide4Lanes) {
            w4RecIdx := 0.U
            state := sW4Check
          }.otherwise {
            w4RecIdx := w4RecIdx + 1.U
            state := sW4FragReq
          }
        }.otherwise {
          w4FragLine(w4RecIdx(1, 0)) := io.mem.resp.bits.data
          w4Side := true.B
          state := sW4FragReq
        }
      }
    }

    is(sW4Check) {
      val inBounds = (0 until 4).map { k =>
        val active = k.U(3.W) < wide4Lanes
        !active || ((w4FragWord(k.U(3.W), 0) < width.pad(32)) &&
                    (w4FragWord(k.U(3.W), 1) < height.pad(32)))
      }.reduce(_ && _)
      when(inBounds) {
        val covW = VecInit((0 until 4).map { k =>
          val cov = w4SideWord(k.U(3.W), 0)(7, 0) &
            sampleMask & fullCoverageMask
          (k.U(3.W) >= wide4Lanes) || (cov.orR === false.B)
        })
        for (k <- 0 until 4) { w4ZeroCov(k) := covW(k) }
        when(hizEnable) {
          val firstActive = VecInit((0 until 4).map { k =>
            (k.U(3.W) < wide4Lanes) && !covW(k)
          })
          when(firstActive.asUInt.orR) {
            val first = PriorityEncoder(firstActive.asUInt)
            val x = w4X(first)
            val y = w4Y(first)
            val bx = x >> 3
            val by = y >> 3
            val lx = bx >> 1
            val ly = by >> 1
            val mx = lx >> 1
            val my = ly >> 1
            val baseIdx = by * hzTilesX.pad(32) + bx
            val l1Idx = ly * hzTiles1X.pad(32) + lx
            val l2Idx = my * hzTiles2X.pad(32) + mx
            hzReadAddr := baseIdx(7, 0)
            hz1ReadAddr := l1Idx(5, 0)
            hz2ReadAddr := l2Idx(3, 0)
            w4HzIdx := first
            state := sW4HzWait
          }.otherwise {
            state := sW4Load
          }
        }.otherwise {
          state := sW4Load
        }
      }.otherwise {
        // Whole-group fallback at the same stream index preserves serial
        // partial effects and fault 2 for every earlier lane.
        state := sFragReq
      }
    }

    is(sW4HzWait) { state := sW4HzCheck }

    is(sW4HzCheck) {
      val k = w4HzIdx(1, 0)
      val x = w4X(k)
      val y = w4Y(k)
      val maskCovHz = w4SideWord(k, 0)(7, 0) & sampleMask & fullCoverageMask
      def rejEntry(entry: UInt): Bool = {
        val tMax = entry(63, 32)
        val tMin = entry(31, 0)
        def rejSrc(srcV: UInt): Bool =
          MuxLookup(depthFunc, false.B)(Seq(
            0.U -> (srcV >= tMax),
            1.U -> (srcV > tMax),
            4.U -> (srcV <= tMin),
            5.U -> (srcV < tMin)
          ))
        val sampleRej = (0 until 8).map { s =>
          val active = (s.U < sampleCount) && maskCovHz(s)
          val r = rejSrc(finalDepth(w4SideWord(k, s + 1)))
          !active || r
        }.reduce(_ && _)
        sampleRej || (stencilTileRejectEnabled && stencilTileAllFail(entry))
      }
      val rej2 = rejEntry(hz2ReadData)
      val rej1 = rejEntry(hz1ReadData)
      val rej0 = rejEntry(hzReadData)
      val hit2 = hzActive && rej2
      val hit1 = hzActive && !rej2 && rej1
      val hit0 = hzActive && !rej2 && !rej1 && rej0
      val reject = hit2 || hit1 || hit0
      val bx = x >> 3
      val by = y >> 3
      val lx = bx >> 1
      val ly = by >> 1
      val mx = lx >> 1
      val my = ly >> 1
      val baseIdx = by * hzTilesX.pad(32) + bx
      val l1Idx = ly * hzTiles1X.pad(32) + lx
      val l2Idx = my * hzTiles2X.pad(32) + mx
      val baseTile = baseIdx(7, 0)
      val l1Tile = l1Idx(5, 0)
      val l2Tile = l2Idx(3, 0)
      val baseAlready = hzRejectedMask(baseTile)
      val l1Already = hzL1RejectedMask(l1Tile)
      val l2Already = hzL2RejectedMask(l2Tile)
      when(reject) {
        w4HzReject(k) := true.B
        wide4HzSkips := wide4HzSkips + 1.U
        zHzFragsSkipped := zHzFragsSkipped + 1.U
        when(!baseAlready) {
          zHzTilesRejected := zHzTilesRejected + 1.U
          hzRejectedMask := hzRejectedMask |
            (1.U(HzTileCapacity.W) << baseTile)
        }
        when(hit2 && !l2Already) {
          zHzL2TilesRejected := zHzL2TilesRejected + 1.U
          hzL2RejectedMask := hzL2RejectedMask |
            (1.U(HzL2Capacity.W) << l2Tile)
        }
        when(hit1 && !l1Already) {
          zHzL1TilesRejected := zHzL1TilesRejected + 1.U
          hzL1RejectedMask := hzL1RejectedMask |
            (1.U(HzL1Capacity.W) << l1Tile)
        }
      }
      val after = w4HzIdx + 1.U
      val nextActive = VecInit((0 until 4).map { j =>
        (j.U(3.W) >= after) && (j.U(3.W) < wide4Lanes) && !w4ZeroCov(j)
      })
      when(nextActive.asUInt.orR) {
        val next = PriorityEncoder(nextActive.asUInt)
        val nx = w4X(next)
        val ny = w4Y(next)
        val nbx = nx >> 3
        val nby = ny >> 3
        val nlx = nbx >> 1
        val nly = nby >> 1
        val nmx = nlx >> 1
        val nmy = nly >> 1
        val nBase = nby * hzTilesX.pad(32) + nbx
        val nL1 = nly * hzTiles1X.pad(32) + nlx
        val nL2 = nmy * hzTiles2X.pad(32) + nmx
        hzReadAddr := nBase(7, 0)
        hz1ReadAddr := nL1(5, 0)
        hz2ReadAddr := nL2(3, 0)
        w4HzIdx := next
        state := sW4HzWait
      }.otherwise {
        state := sW4Load
      }
    }

    is(sW4Load) {
      val take = VecInit((0 until 8).map { i =>
        val need = if (i < 4) w4DepthLoadNeed(i)
                   else w4StencilLoadNeed(i - 4)
        (i.U(4.W) >= w4LoadStep) && need
      })
      when(take.asUInt.orR) {
        val pick = PriorityEncoder(take.asUInt)
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := Mux(pick < 4.U,
          w4DepthLine(pick(1, 0)),
          w4StencilLine((pick - 4.U)(1, 0)))
        when(io.mem.req.ready) {
          w4LoadStep := pick.pad(4)
          state := sW4LoadWait
        }
      }.otherwise {
        state := sW4Test
      }
    }

    is(sW4LoadWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(w4LoadStep < 4.U) {
          w4DepthData(w4LoadStep(1, 0)) := io.mem.resp.bits.data
        }.otherwise {
          w4StencilData((w4LoadStep - 4.U)(1, 0)) := io.mem.resp.bits.data
        }
        val remaining = VecInit((0 until 8).map { i =>
          val need = if (i < 4) w4DepthLoadNeed(i)
                     else w4StencilLoadNeed(i - 4)
          (i.U(4.W) > w4LoadStep) && need
        })
        w4LoadStep := w4LoadStep + 1.U
        state := Mux(remaining.asUInt.orR, sW4Load, sW4Test)
      }
    }

    is(sW4Test) {
      val lanePass = Wire(Vec(4, Bool()))
      for (k <- 0 until 4) {
        val active = (k.U(3.W) < wide4Lanes) &&
          !w4ZeroCov(k) && !w4HzReject(k)
        val cov = w4SideWord(k.U(3.W), 0)(7, 0) &
          sampleMask & fullCoverageMask
        val dLine = (0 to k).foldLeft(w4DepthData(k)) { (acc, j) =>
          Mux(w4DepthLoadNeed(j) &&
              (w4DepthLine(k.U(3.W)) === w4DepthLine(j.U(3.W))),
              w4DepthData(j), acc)
        }
        val sLine = (0 to k).foldLeft(w4StencilData(k)) { (acc, j) =>
          Mux(w4StencilLoadNeed(j) &&
              (w4StencilLine(k.U(3.W)) === w4StencilLine(j.U(3.W))),
              w4StencilData(j), acc)
        }
        val sampleOk = (0 until 8).map { s =>
          val covered = cov(s) && active && (s.U < sampleCount)
          val dW = readWord(dLine, w4DepthWordIdx(k.U(3.W)) + s.U)
          val dstD = Mux(depthFormat === 2.U, dW, dW(23, 0).pad(32))
          val sVal = Mux(depthFormat === 2.U,
            readByte(sLine, w4StencilByteIdx(k.U(3.W)) + s.U),
            dW(31, 24))
          val stOk = Mux(stencilEnable, stencilPass(sVal), true.B)
          val srcD = finalDepth(w4SideWord(k.U(3.W), s + 1))
          val depOk = Mux(depthEnable,
            depthPass(srcD, dstD) && depthBoundsPass(srcD), true.B)
          covered && stOk && depOk
        }
        lanePass(k) := active && sampleOk.reduce(_ || _)
        w4Pass(k) := active && sampleOk.reduce(_ || _)
      }
      val passCount = (0 until 4).map(k =>
        Mux(lanePass(k), 1.U(32.W), 0.U(32.W))).reduce(_ + _)
      val samePixelAny = (for (i <- 0 until 4; j <- i + 1 until 4)
        yield (i.U(3.W) < wide4Lanes) && (j.U(3.W) < wide4Lanes) &&
          (w4Pixel(i.U(3.W)) === w4Pixel(j.U(3.W))))
        .reduceOption(_ || _).getOrElse(false.B)
      val depthActive = (0 until 4).map(k =>
        (k.U(3.W) < wide4Lanes) && !w4ZeroCov(k) && !w4HzReject(k) &&
          w4NeedDepthLine)
      val sameDepthAny = w4NeedDepthLine &&
        (for (i <- 0 until 4; j <- i + 1 until 4)
          yield depthActive(i) && depthActive(j) &&
            (w4DepthLine(i.U(3.W)) === w4DepthLine(j.U(3.W))))
          .reduceOption(_ || _).getOrElse(false.B)
      val stencilActive = (0 until 4).map(k =>
        (k.U(3.W) < wide4Lanes) && !w4ZeroCov(k) && !w4HzReject(k) &&
          w4NeedSepStencil)
      val sameStencilAny = w4NeedSepStencil &&
        (for (i <- 0 until 4; j <- i + 1 until 4)
          yield stencilActive(i) && stencilActive(j) &&
            (w4StencilLine(i.U(3.W)) === w4StencilLine(j.U(3.W))))
          .reduceOption(_ || _).getOrElse(false.B)
      val hazardGroup = samePixelAny || sameDepthAny || sameStencilAny
      wide4Groups := wide4Groups + 1.U
      wide4FastFrags := wide4FastFrags + wide4Lanes.pad(32)
      wide4PassedFrags := wide4PassedFrags + passCount
      wide4RejectedFrags := wide4RejectedFrags +
        (wide4Lanes.pad(32) - passCount)
      when(hazardGroup) { wide4HazardGroups := wide4HazardGroups + 1.U }
      when(samePixelAny) { wide4Collisions := wide4Collisions + 1.U }
      w4OutIdx := 0.U
      w4OutSide := false.B
      state := sW4Compact
    }

    is(sW4Compact) {
      when(w4OutSide) {
        io.mem.req.valid := true.B
        io.mem.req.bits.write := true.B
        io.mem.req.bits.addr := fragBase +
          (passed << 7).pad(c.addrBits) + 64.U
        io.mem.req.bits.data := w4SideLine(w4OutIdx(1, 0))
        io.mem.req.bits.strb := Fill(64, 1.U)
        when(io.mem.req.ready) { state := sW4CompactWait }
      }.otherwise {
        val remaining = VecInit((0 until 4).map(k =>
          (k.U(3.W) >= w4OutIdx) && (k.U(3.W) < wide4Lanes) &&
            w4Pass(k)))
        when(!remaining.asUInt.orR) {
          state := sW4Advance
        }.otherwise {
          val pick = PriorityEncoder(remaining.asUInt)
          io.mem.req.valid := true.B
          io.mem.req.bits.write := true.B
          io.mem.req.bits.addr := fragBase +
            (passed << 7).pad(c.addrBits)
          io.mem.req.bits.data := w4FragLine(pick(1, 0))
          io.mem.req.bits.strb := Fill(64, 1.U)
          when(io.mem.req.ready) {
            w4OutIdx := pick.pad(3)
            state := sW4CompactWait
          }
        }
      }
    }

    is(sW4CompactWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(!w4OutSide) {
          w4OutSide := true.B
          state := sW4Compact
        }.otherwise {
          passed := passed + 1.U
          w4OutIdx := w4OutIdx + 1.U
          w4OutSide := false.B
          val nextOut = w4OutIdx + 1.U
          val more = VecInit((0 until 4).map(k =>
            (k.U(3.W) >= nextOut) && (k.U(3.W) < wide4Lanes) &&
              w4Pass(k)))
          state := Mux(more.asUInt.orR, sW4Compact, sW4Advance)
        }
      }
    }

    is(sW4Advance) {
      val nextIdx = idx + wide4Lanes.pad(32)
      when(nextIdx === fragCount) {
        state := sWFragEnd
      }.elsewhen(nextIdx + wide4Lanes.pad(32) <= fragCount) {
        idx := nextIdx
        w4RecIdx := 0.U
        w4Side := false.B
        w4LoadStep := 0.U
        w4HzIdx := 0.U
        w4OutIdx := 0.U
        w4OutSide := false.B
        for (k <- 0 until 4) {
          w4ZeroCov(k) := false.B
          w4HzReject(k) := false.B
          w4Pass(k) := false.B
        }
        state := sW4FragReq
      }.otherwise {
        // 1..3 trailing records run through the exact serial path.
        idx := nextIdx
        state := sFragReq
      }
    }

    // -------- G6.5j.4b opt-in bounded per-fragment atomic colour RMW path
    // Eligible 1x single-target jobs with no depth/stencil process full
    // 4-fragment groups. Each group loads its four records, checks all lanes
    // in bounds before any write, loads each unique colour line once (lane
    // slots 0..3), applies the four atomic ops in strict lane order with
    // forwarding for shared lines/pixels, and writes each touched unique line
    // once with the union of lane byte strobes. Out-of-range groups and 1..3
    // tails fall back to the strict serial atomic path at the same index.
    is(sAGFragReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragBase +
        ((idx + aRecIdx.pad(32)) << 6)
      when(io.mem.req.ready) { state := sAGFragWait }
    }

    is(sAGFragWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        aX(aRecIdx) := wordOf(line, 0)
        aY(aRecIdx) := wordOf(line, 1)
        aCmp(aRecIdx) := wordOf(line, 4)
        aSrc(aRecIdx) := wordOf(line, 6)
        aCmp64(aRecIdx) := Cat(wordOf(line, 5), wordOf(line, 4))
        aSrc64(aRecIdx) := Cat(wordOf(line, 8), wordOf(line, 7))
        when(aRecIdx === 3.U) {
          aRecIdx := 0.U
          state := sAGCheck
        }.otherwise {
          aRecIdx := aRecIdx + 1.U
          state := sAGFragReq
        }
      }
    }

    is(sAGCheck) {
      val inBounds = (0 until 4).map(k =>
        (aX(k) < width.pad(32)) && (aY(k) < height.pad(32)))
        .reduce(_ && _)
      when(inBounds) {
        aStep := 0.U
        state := sAGLoad
      }.otherwise {
        // Whole-group fallback at the same stream index preserves serial
        // fault 2 and earlier lane partial effects.
        state := sFragReq
      }
    }

    is(sAGLoad) {
      when(aStep === 4.U) {
        state := sAGApply
      }.elsewhen(aFirstV(aStep(1, 0))) {
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := aColorLineV(aStep(1, 0))
        when(io.mem.req.ready) {
          atomLineLoads := atomLineLoads + 1.U
          state := sAGLoadWait
        }
      }.otherwise {
        aStep := aStep + 1.U
      }
    }

    is(sAGLoadWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        aLineData(aStep(1, 0)) := io.mem.resp.bits.data
        aStep := aStep + 1.U
        state := sAGLoad
      }
    }

    is(sAGApply) {
      var after: Seq[UInt] = Seq.empty
      var dstVals: Seq[UInt] = Seq.empty
      val maskRaw = writeMaskV(0)
      for (k <- 0 until 4) {
        val base = (0 until k).foldLeft(aLineData(k)) { (acc, j) =>
          Mux(aSameColor(k, j), after(j), acc)
        }
        val addr = aColorAddrOf(k)
        val dst = atomReadElem(base, addr)
        dstVals = dstVals :+ dst
        val src64 = Mux(atomFormat === 5.U, aSrc64(k), aSrc(k).pad(64))
        val cmp64 = Mux(atomFormat === 5.U, aCmp64(k), aCmp(k).pad(64))
        val out32 = atomApplyWord(dst(31, 0), src64(31, 0), cmp64(31, 0),
                                  atomFormat, atomOp, maskRaw)
        val out64 = Mux(atomFormat === 5.U,
          atomApply64(dst, src64, cmp64, atomOp, maskRaw), out32.pad(64))
        after = after :+ atomReplaceElem(base, addr, out64)
      }
      val maskNz = maskRaw.orR
      val effNz = atomMaskEffNz(atomFormat, maskRaw)
      val bmask8 = atomByteMask8(atomFormat, maskRaw)
      val anySameLine = (for (i <- 0 until 4; j <- i + 1 until 4)
        yield aSameColor(i, j)).reduce(_ || _)
      val anySamePixel = (for (i <- 0 until 4; j <- i + 1 until 4)
        yield aSamePixel(i, j)).reduce(_ || _)
      when(anySameLine || anySamePixel) {
        atomHazardGroups := atomHazardGroups + 1.U
      }
      when(anySamePixel) { atomCollisions := atomCollisions + 1.U }
      val unique = PopCount(aFirstV.asUInt).pad(32)
      atomLineHits := atomLineHits + (4.U - unique)
      when(maskNz) {
        atomUpdates := atomUpdates + 4.U
        when(atomOp === 7.U && effNz) {
          val eqs = VecInit((0 until 4).map { k =>
            Mux(atomFormat === 5.U, dstVals(k) === aCmp64(k),
              Mux((atomFormat === 2.U) || (atomFormat === 4.U),
                dstVals(k)(15, 0) === aCmp(k)(15, 0),
                dstVals(k)(31, 0) === aCmp(k)))
          })
          val ok = PopCount(eqs.asUInt).pad(32)
          atomCasOk := atomCasOk + ok
          atomCasFail := atomCasFail + (4.U - ok)
        }
      }.otherwise {
        atomMaskSkips := atomMaskSkips + 4.U
      }
      atomGroups := atomGroups + 1.U
      atomFastFrags := atomFastFrags + 4.U
      for (k <- 0 until 4) {
        val finalLine = (k + 1 until 4).foldLeft(after(k)) { (acc, j) =>
          Mux(aSameColor(k, j), after(j), acc)
        }
        val strbK = (0 until 4).map { j =>
          Mux(aSameColor(k, j),
              (bmask8.pad(64) << aOffV(j))(63, 0), 0.U(64.W))
        }.reduce(_ | _)
        aLineData(k) := finalLine
        aStrb(k) := strbK
        aDirty(k) := aFirstV(k) && strbK.orR
      }
      aStep := 0.U
      state := sAGWrite
    }

    is(sAGWrite) {
      when(aStep === 4.U) {
        state := sAGAdvance
      }.elsewhen(aFirstV(aStep(1, 0)) && aDirty(aStep(1, 0))) {
        io.mem.req.valid := true.B
        io.mem.req.bits.write := true.B
        io.mem.req.bits.addr := aColorLineV(aStep(1, 0))
        io.mem.req.bits.data := aLineData(aStep(1, 0))
        io.mem.req.bits.strb := aStrb(aStep(1, 0))
        when(io.mem.req.ready) {
          atomLineWrites := atomLineWrites + 1.U
          state := sAGWriteWait
        }
      }.otherwise {
        aStep := aStep + 1.U
      }
    }

    is(sAGWriteWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        aStep := aStep + 1.U
        state := sAGWrite
      }
    }

    is(sAGAdvance) {
      val nextIdx = idx + 4.U
      passed := passed + 4.U
      querySamples := querySamples + 4.U
      when(nextIdx === fragCount) {
        state := sWFragEnd
      }.elsewhen(nextIdx + 4.U <= fragCount) {
        idx := nextIdx
        aRecIdx := 0.U
        aStep := 0.U
        for (k <- 0 until 4) {
          aDirty(k) := false.B
          aStrb(k) := 0.U
        }
        state := sAGFragReq
      }.otherwise {
        // 1..3 trailing records run through the strict serial atomic path.
        idx := nextIdx
        state := sFragReq
      }
    }

    // ---------------- G6.5j.4c opt-in bounded wide 8x MSAA normal grouping
    // Eligible 8x MSAA single-target normal fragment jobs fetch 2 or 4
    // consecutive 128-byte records (record + side line), precheck whole-group
    // bounds (out-of-range groups fall back to serial at the same index),
    // load each unique active depth/optional-separate-stencil line once,
    // evaluate lanes 0..N-1 one at a time through the per-attachment owner
    // line buffers so later lanes observe earlier same-pixel/same-line
    // updates, write each unique dirty depth/stencil line once with the union
    // of lanes' byte strobes, then load/blend/write unique colour lines with
    // per-sample exact ordering and union strobes. Tails and ineligible jobs
    // use sFragReq. The owner lane of each attachment line is the first active
    // lane touching it, so every unique line is loaded once and written once.
    is(sM8FragReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragBase +
        ((idx + m8RecIdx.pad(32)) << 7) + Mux(m8Side, 64.U, 0.U)
      when(io.mem.req.ready) { state := sM8FragWait }
    }

    is(sM8FragWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(m8Side) {
          m8SideLine(m8RecIdx(2, 0)) := io.mem.resp.bits.data
          m8Side := false.B
          when(m8RecIdx + 1.U === wide8Lanes) {
            m8RecIdx := 0.U
            state := sM8Check
          }.otherwise {
            m8RecIdx := m8RecIdx + 1.U
            state := sM8FragReq
          }
        }.otherwise {
          m8FragLine(m8RecIdx(2, 0)) := io.mem.resp.bits.data
          m8Side := true.B
          state := sM8FragReq
        }
      }
    }

    is(sM8Check) {
      val inBounds = (0 until 8).map { k =>
        val active = k.U(4.W) < wide8Lanes
        !active || ((m8X(k.U(4.W)) < width.pad(32)) &&
                    (m8Y(k.U(4.W)) < height.pad(32)))
      }.reduce(_ && _)
      when(inBounds) {
        for (k <- 0 until 8) {
          val cov = m8SideWord(k.U(4.W), 0)(7, 0) & sampleMask &
            fullCoverageMask
          m8Cov(k) := Mux(k.U(4.W) < wide8Lanes, cov, 0.U)
          m8Pass(k) := false.B
          m8SamplePass(k) := 0.U
          m8DStrb(k) := 0.U
          m8DDirty(k) := false.B
          m8SStrb(k) := 0.U
          m8SDirty(k) := false.B
          m8CStrb(k) := 0.U
          m8CDirty(k) := false.B
        }
        m8Target := 0.U
        m8LoadStep := 0.U
        m8LaneIdx := 0.U
        m8Step := 0.U
        state := sM8Load
      }.otherwise {
        // Whole-group fallback at the same stream index preserves serial
        // partial effects and fault 2 for every earlier lane.
        state := sFragReq
      }
    }

    is(sM8Load) {
      val take = VecInit((0 until 16).map { i =>
        val need = if (i < 8) m8DepthLoadNeedV(i)
                   else m8StencilLoadNeedV(i - 8)
        (i.U(5.W) >= m8LoadStep) && need
      })
      when(take.asUInt.orR) {
        val pick = PriorityEncoder(take.asUInt)
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := Mux(pick < 8.U,
          m8DepthLine(pick(2, 0)),
          m8StencilLine((pick - 8.U)(2, 0)))
        when(io.mem.req.ready) {
          m8LoadStep := pick.pad(5)
          state := sM8LoadWait
        }
      }.otherwise {
        m8LaneIdx := 0.U
        state := sM8LaneTest
      }
    }

    is(sM8LoadWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(m8LoadStep < 8.U) {
          m8DData(m8LoadStep(2, 0)) := io.mem.resp.bits.data
        }.otherwise {
          m8SData((m8LoadStep - 8.U)(2, 0)) := io.mem.resp.bits.data
        }
        val remaining = VecInit((0 until 16).map { i =>
          val need = if (i < 8) m8DepthLoadNeedV(i)
                     else m8StencilLoadNeedV(i - 8)
          (i.U(5.W) > m8LoadStep) && need
        })
        m8LoadStep := m8LoadStep + 1.U
        state := Mux(remaining.asUInt.orR, sM8Load, sM8LaneTest)
      }
    }

    is(sM8LaneTest) {
      val k = m8LaneIdx
      val active = m8ActiveV(k(2, 0))
      val covK = m8Cov(k(2, 0))
      val needD = m8NeedDepthV(k(2, 0))
      val needS = m8NeedStencilV(k(2, 0))
      val candD = VecInit((0 until 8).map(j =>
        m8DepthLoadNeedV(j) &&
          (m8DepthLine(j.U(4.W)) === m8DepthLine(k)))).asUInt
      val candS = VecInit((0 until 8).map(j =>
        m8StencilLoadNeedV(j) &&
          (m8StencilLine(j.U(4.W)) === m8StencilLine(k)))).asUInt
      val ownerD = PriorityEncoder(candD)
      val ownerS = PriorityEncoder(candS)
      val baseD = m8DData(ownerD(2, 0))
      val baseS = m8SData(ownerS(2, 0))

      var lineD = baseD
      var lineS = baseS
      var strbD = 0.U(64.W)
      var strbS = 0.U(64.W)
      var dirtyD = false.B
      var dirtyS = false.B
      var samplePassBits = 0.U(8.W)
      for (s <- 0 until 8) {
        val covered = active && covK(s) && (s.U < sampleCount)
        val dWidx = (m8DepthWordIdx(k) + s.U)(3, 0)
        val oldW = readWord(lineD, dWidx)
        val dstD = Mux(depthFormat === 2.U, oldW, oldW(23, 0).pad(32))
        val sBidx = (m8StencilByteIdx(k) + s.U)(5, 0)
        val sVal = Mux(depthFormat === 2.U, readByte(lineS, sBidx),
                       oldW(31, 24))
        val stOk = Mux(stencilEnable, stencilPass(sVal), true.B)
        val srcD = finalDepth(m8SideWord(k, s + 1))
        val depOk = Mux(depthEnable,
          depthPass(srcD, dstD) && depthBoundsPass(srcD), true.B)
        val passS = covered && stOk && depOk
        samplePassBits = samplePassBits |
          Mux(passS, (1.U(8.W) << s), 0.U(8.W))
        val op = Mux(!stOk, stencilSfail,
          Mux(depOk, stencilZpass, stencilZfail))
        val rawSt = stencilApply(op, sVal)
        val mergedSt = (rawSt & stencilWriteMask) |
          (sVal & ~stencilWriteMask)
        val sDirty = covered && stencilEnable && (mergedSt =/= sVal)
        val depthHit = passS && depthEnable && depthWrite
        val newWord = Mux(depthFormat === 2.U,
          Mux(depthHit, srcD, oldW),
          Mux(depthFormat === 1.U,
            Cat(Mux(sDirty, mergedSt, oldW(31, 24)),
                Mux(depthHit, srcD(23, 0), oldW(23, 0))),
            Cat(oldW(31, 24),
                Mux(depthHit, srcD(23, 0), oldW(23, 0)))))
        val wordDirty = depthHit || ((depthFormat === 1.U) && sDirty)
        lineD = Mux(wordDirty, replaceWord(lineD, dWidx, newWord), lineD)
        val dByteMask = Mux(depthFormat === 0.U, 0x7.U(4.W), 0xF.U(4.W))
        strbD = strbD | Mux(wordDirty,
          pixelStrb(dByteMask, dWidx), 0.U(64.W))
        dirtyD = dirtyD || wordDirty
        val sepDirty = (depthFormat === 2.U) && sDirty
        lineS = Mux(sepDirty, replaceByte(lineS, sBidx, mergedSt), lineS)
        strbS = strbS | Mux(sepDirty,
          (1.U(64.W) << sBidx)(63, 0), 0.U(64.W))
        dirtyS = dirtyS || sepDirty
      }
      val lanePass = active && samplePassBits.orR
      for (j <- 0 until 8) {
        when(m8LaneIdx === j.U) {
          m8Pass(j) := lanePass
          m8SamplePass(j) := samplePassBits
        }
      }
      when(active && needD) {
        for (j <- 0 until 8) {
          when(ownerD === j.U) {
            m8DData(j) := lineD
            m8DStrb(j) := m8DStrb(j) | strbD
            m8DDirty(j) := m8DDirty(j) || dirtyD
          }
        }
      }
      when(active && needS) {
        for (j <- 0 until 8) {
          when(ownerS === j.U) {
            m8SData(j) := lineS
            m8SStrb(j) := m8SStrb(j) | strbS
            m8SDirty(j) := m8SDirty(j) || dirtyS
          }
        }
      }
      when(lanePass) {
        passed := passed + 1.U
        querySamples := querySamples + PopCount(samplePassBits).pad(32)
        when(!m8FullCounters) {
          wide4PassedFrags := wide4PassedFrags + 1.U
          when(writeMaskV(0).orR === false.B) {
            wideColorSkips := wideColorSkips + 1.U
          }
        }
      }.otherwise {
        when(!m8FullCounters) {
          wide4RejectedFrags := wide4RejectedFrags + 1.U
        }
      }
      when(m8LaneIdx +& 1.U === wide8Lanes) {
        m8Step := 0.U
        state := sM8Step
      }.otherwise {
        m8LaneIdx := m8LaneIdx + 1.U
      }
    }

    is(sM8Step) {
      val lanes8 = wide8Lanes === 8.U
      val sBase = Mux(lanes8, 8.U(6.W), 4.U(6.W))
      val cBase = Mux(lanes8, 16.U(6.W), 8.U(6.W))
      val cwBase = Mux(lanes8, 25.U(6.W), 13.U(6.W))
      val laneStep = Mux(lanes8, 24.U(6.W), 12.U(6.W))
      val nextStep = Mux(lanes8, 33.U(6.W), 17.U(6.W))
      for (k <- 0 until 8) {
        val guard = if (k < 4) true.B else lanes8
        when(guard && (m8Step === k.U(6.W))) {
          when(m8DepthLoadNeedV(k) && m8DDirty(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.write := true.B
            io.mem.req.bits.addr := m8DepthLine(k.U(4.W))
            io.mem.req.bits.data := m8DData(k)
            io.mem.req.bits.strb := m8DStrb(k)
            when(io.mem.req.ready) { state := sM8Wait }
          }.otherwise {
            m8Step := m8Step + 1.U
          }
        }
        when(guard && (m8Step === (sBase + k.U(6.W)))) {
          when(m8StencilLoadNeedV(k) && m8SDirty(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.write := true.B
            io.mem.req.bits.addr := m8StencilLine(k.U(4.W))
            io.mem.req.bits.data := m8SData(k)
            io.mem.req.bits.strb := m8SStrb(k)
            when(io.mem.req.ready) { state := sM8Wait }
          }.otherwise {
            m8Step := m8Step + 1.U
          }
        }
        when(guard && (m8Step === (cBase + k.U(6.W)))) {
          when(m8ColorLoadNeedV(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.addr := m8ColorLine(k.U(4.W), m8Target)
            when(io.mem.req.ready) { state := sM8Wait }
          }.otherwise {
            m8Step := m8Step + 1.U
          }
        }
        when(guard && (m8Step === (cwBase + k.U(6.W)))) {
          when(m8ColorLoadNeedV(k) && m8CDirty(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.write := true.B
            io.mem.req.bits.addr := m8ColorLine(k.U(4.W), m8Target)
            io.mem.req.bits.data := m8CData(k)
            io.mem.req.bits.strb := m8CStrb(k)
            when(io.mem.req.ready) { state := sM8Wait }
          }.otherwise {
            m8Step := m8Step + 1.U
          }
        }
      }
      when(m8Step === laneStep) {
        m8LaneIdx := 0.U
        state := sM8ColorLane
      }
      when(m8Step === nextStep) {
        when((m8Target +& 1.U) < colorCount) {
          m8Target := m8Target + 1.U
          m8Step := cBase
          for (k <- 0 until 8) {
            m8CData(k) := 0.U
            m8CStrb(k) := 0.U
            m8CDirty(k) := false.B
          }
        }.otherwise {
          state := sM8Advance
        }
      }
    }

    is(sM8Wait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        val cBase = Mux(wide8Lanes === 8.U, 16.U(6.W), 8.U(6.W))
        when(m8Step >= cBase &&
             m8Step < (cBase + wide8Lanes.pad(6))) {
          m8CData((m8Step - cBase)(2, 0)) := io.mem.resp.bits.data
        }
        m8Step := m8Step + 1.U
        state := sM8Step
      }
    }

    is(sM8ColorLane) {
      val k = m8LaneIdx
      val t = m8Target
      val activeC = m8ColorActiveAt(k)
      val candC = VecInit((0 until 8).map(j =>
        m8ColorLoadNeedV(j) &&
          (m8ColorLine(j.U(4.W), t) === m8ColorLine(k, t)))).asUInt
      val ownerC = PriorityEncoder(candC)
      val baseC = m8CData(ownerC(2, 0))
      val fmt = m8FmtOf(t)
      val mode = blendModeV(t)(3, 0)
      val mask = writeMaskV(t)
      val extCfg = latFullBlend(t)
      val useExt = latFullExtBlend
      val src32 = m8SrcWord(k, t)
      val src64 = Cat(m8FragWord(k, 8), m8FragWord(k, 7))
      val sp = m8SamplePass(k(2, 0))
      var lineC = baseC
      var strbC = 0.U(64.W)
      for (s <- 0 until 8) {
        val take = activeC && sp(s) && (s.U < sampleCount)
        val widx32 = (m8ColorWordIdx(k, t) + s.U)(3, 0)
        val old32 = readWord(lineC, widx32)
        val blend32 = Mux(fmt === 1.U,
          Mux(useExt,
            extBlend10Word(src32, old32, extCfg, latFullConst, mask),
            blend10Word(src32, old32, mode, mask)),
          Mux(useExt,
            extBlend8Word(src32, old32, extCfg, latFullConst, mask, fmt),
            blend8Word(src32, old32, mode, mask, fmt)))
        val line32 = replaceWord(lineC, widx32, blend32)
        val strb32 = pixelStrb(Mux(fmt === 1.U, 0xF.U(4.W), mask), widx32)
        val widx16 = (m8ColorWordIdx(k, t) + (2 * s).U)(3, 0)
        val d0 = readWord(lineC, widx16)
        val d1 = readWord(lineC, (widx16 + 1.U)(3, 0))
        val (n0, n1) = blend16Words(src64, Cat(d1, d0), mode, mask)
        val (e0, e1) = extBlend16Words(src64, Cat(d1, d0), extCfg,
                                       latFullConst, mask)
        val line16 = replaceWordPair(lineC, widx16,
          Mux(useExt, e0, n0), Mux(useExt, e1, n1))
        val strb16 =
          (bytePairMask(mask).pad(64) << (widx16 << 2))(63, 0)
        lineC = Mux(take, Mux(fmt === 3.U, line16, line32), lineC)
        strbC = strbC | Mux(take, Mux(fmt === 3.U, strb16, strb32),
                            0.U(64.W))
      }
      when(activeC) {
        for (j <- 0 until 8) {
          when(ownerC === j.U) {
            m8CData(j) := lineC
            m8CStrb(j) := m8CStrb(j) | strbC
            m8CDirty(j) := true.B
          }
        }
      }
      when(m8LaneIdx +& 1.U === wide8Lanes) {
        m8Step := Mux(wide8Lanes === 8.U, 25.U(6.W), 13.U(6.W))
        state := sM8Step
      }.otherwise {
        m8LaneIdx := m8LaneIdx + 1.U
      }
    }

    is(sM8Advance) {
      val samePixelAny = (for (i <- 0 until 8; j <- i + 1 until 8)
        yield (i.U(4.W) < wide8Lanes) && (j.U(4.W) < wide8Lanes) &&
          (m8Pixel(i.U(4.W)) === m8Pixel(j.U(4.W))))
        .reduceOption(_ || _).getOrElse(false.B)
      val sameDepthAny = m8NeedDepthLine &&
        (for (i <- 0 until 8; j <- i + 1 until 8)
          yield m8NeedDepthV(i) && m8NeedDepthV(j) &&
            (m8DepthLine(i.U(4.W)) === m8DepthLine(j.U(4.W))))
        .reduceOption(_ || _).getOrElse(false.B)
      val sameStencilAny = m8NeedSepStencil &&
        (for (i <- 0 until 8; j <- i + 1 until 8)
          yield m8NeedStencilV(i) && m8NeedStencilV(j) &&
            (m8StencilLine(i.U(4.W)) === m8StencilLine(j.U(4.W))))
        .reduceOption(_ || _).getOrElse(false.B)
      val sameColorAny = (for (t <- 0 until 4;
                               i <- 0 until 8; j <- i + 1 until 8)
        yield (t.U(2.W) < colorCount) &&
          m8ColorActiveAtT(i.U(4.W), t.U(2.W)) &&
          m8ColorActiveAtT(j.U(4.W), t.U(2.W)) &&
          (m8ColorLine(i.U(4.W), t.U(2.W)) ===
            m8ColorLine(j.U(4.W), t.U(2.W))))
        .reduceOption(_ || _).getOrElse(false.B)
      val hazardGroup = samePixelAny || sameDepthAny ||
        sameStencilAny || sameColorAny
      when(m8FullCounters) {
        fullGroups := fullGroups + 1.U
        fullFastFrags := fullFastFrags + wide8Lanes.pad(32)
        when(hazardGroup) { fullHazards := fullHazards + 1.U }
        when(samePixelAny) { fullCollisions := fullCollisions + 1.U }
      }.otherwise {
        wide4Groups := wide4Groups + 1.U
        wide4FastFrags := wide4FastFrags + wide8Lanes.pad(32)
        when(hazardGroup) { wide4HazardGroups := wide4HazardGroups + 1.U }
        when(samePixelAny) { wide4Collisions := wide4Collisions + 1.U }
      }
      val nextIdx = idx + wide8Lanes.pad(32)
      when(nextIdx === fragCount) {
        state := sWFragEnd
      }.elsewhen(nextIdx + wide8Lanes.pad(32) <= fragCount) {
        idx := nextIdx
        m8RecIdx := 0.U
        m8Target := 0.U
        m8Side := false.B
        m8LoadStep := 0.U
        m8LaneIdx := 0.U
        m8Step := 0.U
        state := sM8FragReq
      }.otherwise {
        idx := nextIdx
        state := sFragReq
      }
    }

    // ---------------- Batch 13 oct-lane (8-fragment) 1x group paths
    // Normal 1x jobs load 8 consecutive 64-byte records, precheck bounds,
    // load each unique depth/stencil/colour line once, evaluate lanes 0..7
    // in strict stream order through owner-line buffers with forwarding and
    // union byte strobes, then write each dirty line once. Early-Z/Hi-Z 1x
    // jobs load 8 records, run per-lane Hi-Z tile lookups in order, read
    // unique depth/stencil lines, evaluate all lanes and compact surviving
    // records in exact stream order. Tails and ineligible jobs fall back to
    // the exact serial path with fallback evidence.
    is(sO8FragReq) {
      io.mem.req.valid := true.B
      io.mem.req.bits.addr := fragBase +
        ((idx + o8RecIdx.pad(32)) << 6)
      when(io.mem.req.ready) { state := sO8FragWait }
    }

    is(sO8FragWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        val line = io.mem.resp.bits.data
        val ri = o8RecIdx(2, 0)
        o8FragLine(ri) := line
        o8X(ri) := wordOf(line, 0)
        o8Y(ri) := wordOf(line, 1)
        o8Depth(ri) := wordOf(line, 2)
        o8Color(ri) := wordOf(line, 6)
        o8Color64(ri) := Cat(wordOf(line, 8), wordOf(line, 7))
        when(o8RecIdx === 7.U) {
          o8RecIdx := 0.U
          state := sO8Check
        }.otherwise {
          o8RecIdx := o8RecIdx + 1.U
          state := sO8FragReq
        }
      }
    }

    is(sO8Check) {
      val inBounds = (0 until 8).map(k =>
        (o8X(k) < width.pad(32)) && (o8Y(k) < height.pad(32)))
        .reduce(_ && _)
      when(inBounds) {
        for (k <- 0 until 8) {
          o8Pass(k) := false.B
          o8HzReject(k) := false.B
        }
        when(fullOctEarly) {
          when(hizEnable) {
            val x = o8X(0); val y = o8Y(0)
            val bx = x >> 3; val by = y >> 3
            val lx = bx >> 1; val ly = by >> 1
            val mx = lx >> 1; val my = ly >> 1
            val baseIdx = by * hzTilesX.pad(32) + bx
            val l1Idx = ly * hzTiles1X.pad(32) + lx
            val l2Idx = my * hzTiles2X.pad(32) + mx
            hzReadAddr := baseIdx(7, 0)
            hz1ReadAddr := l1Idx(5, 0)
            hz2ReadAddr := l2Idx(3, 0)
            o8HzIdx := 0.U
            state := sO8HzWait
          }.otherwise {
            o8LoadStep := 0.U
            state := sO8ELoad
          }
        }.otherwise {
          for (k <- 0 until 8) {
            o8DStrb(k) := 0.U
            o8DDirty(k) := false.B
            o8SStrb(k) := 0.U
            o8SDirty(k) := false.B
            o8CStrb(k) := 0.U
            o8CDirty(k) := false.B
          }
          o8Step := 0.U
          state := sO8NStep
        }
      }.otherwise {
        state := sFragReq
      }
    }

    is(sO8HzWait) { state := sO8HzCheck }

    is(sO8HzCheck) {
      val k = o8HzIdx(2, 0)
      val x = o8X(k); val y = o8Y(k)
      def rejEntry(entry: UInt): Bool = {
        val tMax = entry(63, 32)
        val tMin = entry(31, 0)
        val rejSrc = MuxLookup(depthFunc, false.B)(Seq(
          0.U -> (finalDepth(o8Depth(k)) >= tMax),
          1.U -> (finalDepth(o8Depth(k)) > tMax),
          4.U -> (finalDepth(o8Depth(k)) <= tMin),
          5.U -> (finalDepth(o8Depth(k)) < tMin)
        ))
        rejSrc || (stencilTileRejectEnabled && stencilTileAllFail(entry))
      }
      val rej2 = rejEntry(hz2ReadData)
      val rej1 = rejEntry(hz1ReadData)
      val rej0 = rejEntry(hzReadData)
      val hit2 = hzActive && rej2
      val hit1 = hzActive && !rej2 && rej1
      val hit0 = hzActive && !rej2 && !rej1 && rej0
      val reject = hit2 || hit1 || hit0
      val bx = x >> 3; val by = y >> 3
      val lx = bx >> 1; val ly = by >> 1
      val mx = lx >> 1; val my = ly >> 1
      val baseIdx = by * hzTilesX.pad(32) + bx
      val l1Idx = ly * hzTiles1X.pad(32) + lx
      val l2Idx = my * hzTiles2X.pad(32) + mx
      val baseTile = baseIdx(7, 0)
      val l1Tile = l1Idx(5, 0)
      val l2Tile = l2Idx(3, 0)
      when(reject) {
        o8HzReject(k) := true.B
        zHzFragsSkipped := zHzFragsSkipped + 1.U
        when(!hzRejectedMask(baseTile)) {
          zHzTilesRejected := zHzTilesRejected + 1.U
          hzRejectedMask := hzRejectedMask |
            (1.U(HzTileCapacity.W) << baseTile)
        }
        when(hit2 && !hzL2RejectedMask(l2Tile)) {
          zHzL2TilesRejected := zHzL2TilesRejected + 1.U
          hzL2RejectedMask := hzL2RejectedMask |
            (1.U(HzL2Capacity.W) << l2Tile)
        }
        when(hit1 && !hzL1RejectedMask(l1Tile)) {
          zHzL1TilesRejected := zHzL1TilesRejected + 1.U
          hzL1RejectedMask := hzL1RejectedMask |
            (1.U(HzL1Capacity.W) << l1Tile)
        }
      }
      val after = o8HzIdx + 1.U
      when(after < 8.U) {
        val nx = o8X(after(2, 0)); val ny = o8Y(after(2, 0))
        val nbx = nx >> 3; val nby = ny >> 3
        val nlx = nbx >> 1; val nly = nby >> 1
        val nmx = nlx >> 1; val nmy = nly >> 1
        val nBase = nby * hzTilesX.pad(32) + nbx
        val nL1 = nly * hzTiles1X.pad(32) + nlx
        val nL2 = nmy * hzTiles2X.pad(32) + nmx
        hzReadAddr := nBase(7, 0)
        hz1ReadAddr := nL1(5, 0)
        hz2ReadAddr := nL2(3, 0)
        o8HzIdx := after
        state := sO8HzWait
      }.otherwise {
        o8LoadStep := 0.U
        state := sO8ELoad
      }
    }

    is(sO8ELoad) {
      val take = VecInit((0 until 16).map { i =>
        val need = if (i < 8) o8ENeedDepth(i) else o8ENeedStencil(i - 8)
        (i.U(5.W) >= o8LoadStep) && need
      })
      when(take.asUInt.orR) {
        val pick = PriorityEncoder(take.asUInt)
        io.mem.req.valid := true.B
        io.mem.req.bits.addr := Mux(pick < 8.U,
          o8DepthLineDyn(pick),
          o8StencilLineDyn(pick - 8.U))
        when(io.mem.req.ready) {
          o8LoadStep := pick.pad(5)
          state := sO8ELoadWait
        }
      }.otherwise {
        state := sO8ETest
      }
    }

    is(sO8ELoadWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(o8LoadStep < 8.U) {
          o8DData(o8LoadStep(2, 0)) := io.mem.resp.bits.data
        }.otherwise {
          o8SData((o8LoadStep - 8.U)(2, 0)) := io.mem.resp.bits.data
        }
        o8LoadStep := o8LoadStep + 1.U
        state := sO8ELoad
      }
    }

    is(sO8ETest) {
      val lanePass = Wire(Vec(8, Bool()))
      for (k <- 0 until 8) {
        val active = !o8HzReject(k)
        val dLine = (0 to k).foldLeft(o8DData(k)) { (acc, j) =>
          Mux(o8ENeedDepth(j) && (o8DepthLine(j) === o8DepthLine(k)),
              o8DData(j), acc)
        }
        val sLine = (0 to k).foldLeft(o8SData(k)) { (acc, j) =>
          Mux(o8ENeedStencil(j) &&
              (o8StencilLine(j) === o8StencilLine(k)),
              o8SData(j), acc)
        }
        val dW = readWord(dLine, o8DepthWordIdx(k))
        val dstD = Mux(depthFormat === 2.U, dW, dW(23, 0).pad(32))
        val sVal = Mux(depthFormat === 2.U,
          readByte(sLine, o8StencilByteIdx(k)), dW(31, 24))
        val stOk = Mux(stencilEnable, stencilPass(sVal), true.B)
        val srcD = finalDepth(o8Depth(k))
        val depOk = Mux(depthEnable,
          depthPass(srcD, dstD) && depthBoundsPass(srcD), true.B)
        lanePass(k) := active && stOk && depOk
        o8Pass(k) := active && stOk && depOk
      }
      val samePixelAny = (for (i <- 0 until 8; j <- i + 1 until 8)
        yield o8Pixel(i) === o8Pixel(j)).reduce(_ || _)
      val sameDepthAny = o8NeedDepthLine &&
        (for (i <- 0 until 8; j <- i + 1 until 8)
          yield o8DepthLine(i) === o8DepthLine(j)).reduce(_ || _)
      val sameStencilAny = o8NeedSepStencil &&
        (for (i <- 0 until 8; j <- i + 1 until 8)
          yield o8StencilLine(i) === o8StencilLine(j)).reduce(_ || _)
      fullGroups := fullGroups + 1.U
      fullFastFrags := fullFastFrags + 8.U
      when(samePixelAny || sameDepthAny || sameStencilAny) {
        fullHazards := fullHazards + 1.U
      }
      when(samePixelAny) { fullCollisions := fullCollisions + 1.U }
      o8OutIdx := 0.U
      state := sO8ECompact
    }

    is(sO8ECompact) {
      val remaining = VecInit((0 until 8).map(k =>
        (k.U(4.W) >= o8OutIdx) && o8Pass(k)))
      when(remaining.asUInt.orR) {
        val pick = PriorityEncoder(remaining.asUInt)
        io.mem.req.valid := true.B
        io.mem.req.bits.write := true.B
        io.mem.req.bits.addr := fragBase + (passed << 6)
        io.mem.req.bits.data := o8FragLine(pick(2, 0))
        io.mem.req.bits.strb := Fill(64, 1.U)
        when(io.mem.req.ready) {
          o8OutIdx := pick.pad(4) + 1.U
          state := sO8ECompactWait
        }
      }.otherwise {
        state := sO8Advance
      }
    }

    is(sO8ECompactWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        passed := passed + 1.U
        state := sO8ECompact
      }
    }

    is(sO8NStep) {
      for (k <- 0 until 8) {
        when(o8Step === k.U) {
          when(o8NNeedDepth(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.addr := o8DepthLine(k)
            when(io.mem.req.ready) { state := sO8NWait }
          }.otherwise { o8Step := o8Step + 1.U }
        }
        when(o8Step === (8 + k).U) {
          when(o8NNeedStencil(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.addr := o8StencilLine(k)
            when(io.mem.req.ready) { state := sO8NWait }
          }.otherwise { o8Step := o8Step + 1.U }
        }
        when(o8Step === (17 + k).U) {
          when(o8DDirty(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.write := true.B
            io.mem.req.bits.addr := o8DepthLine(k)
            io.mem.req.bits.data := o8DData(k)
            io.mem.req.bits.strb := o8DStrb(k)
            when(io.mem.req.ready) { state := sO8NWait }
          }.otherwise { o8Step := o8Step + 1.U }
        }
        when(o8Step === (25 + k).U) {
          when(o8SDirty(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.write := true.B
            io.mem.req.bits.addr := o8StencilLine(k)
            io.mem.req.bits.data := o8SData(k)
            io.mem.req.bits.strb := o8SStrb(k)
            when(io.mem.req.ready) { state := sO8NWait }
          }.otherwise { o8Step := o8Step + 1.U }
        }
        when(o8Step === (33 + k).U) {
          when(o8NNeedColor(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.addr := o8ColorLine(k)
            when(io.mem.req.ready) { state := sO8NWait }
          }.otherwise { o8Step := o8Step + 1.U }
        }
        when(o8Step === (42 + k).U) {
          when(o8CDirty(k)) {
            io.mem.req.valid := true.B
            io.mem.req.bits.write := true.B
            io.mem.req.bits.addr := o8ColorLine(k)
            io.mem.req.bits.data := o8CData(k)
            io.mem.req.bits.strb := o8CStrb(k)
            when(io.mem.req.ready) { state := sO8NWait }
          }.otherwise { o8Step := o8Step + 1.U }
        }
      }
      when(o8Step === 16.U) {
        var dUpd: Seq[UInt] = Seq.empty
        var sUpd: Seq[UInt] = Seq.empty
        var laneDirtyD: Seq[Bool] = Seq.empty
        var laneStrbD: Seq[UInt] = Seq.empty
        var laneDirtyS: Seq[Bool] = Seq.empty
        var laneStrbS: Seq[UInt] = Seq.empty
        var lanePass: Seq[Bool] = Seq.empty
        for (k <- 0 until 8) {
          val baseD = (0 until k).foldLeft(o8DData(k)) { (acc, j) =>
            Mux(o8DepthLine(j) === o8DepthLine(k), dUpd(j), acc)
          }
          val baseS = (0 until k).foldLeft(o8SData(k)) { (acc, j) =>
            Mux(o8StencilLine(j) === o8StencilLine(k), sUpd(j), acc)
          }
          val dWord = readWord(baseD, o8DepthWordIdx(k))
          val sVal = Mux(depthFormat === 2.U,
            readByte(baseS, o8StencilByteIdx(k)), dWord(31, 24))
          val stOk = Mux(stencilEnable, stencilPass(sVal), true.B)
          val srcD = finalDepth(o8Depth(k))
          val dstD = Mux(depthFormat === 2.U, dWord, dWord(23, 0).pad(32))
          val depOk = Mux(depthEnable,
            depthPass(srcD, dstD) && depthBoundsPass(srcD), true.B)
          val pass = stOk && depOk
          val op = Mux(!stOk, stencilSfail,
                       Mux(depOk, stencilZpass, stencilZfail))
          val rawSt = stencilApply(op, sVal)
          val mergedSt = (rawSt & stencilWriteMask) |
            (sVal & ~stencilWriteMask)
          val sDirty = stencilEnable && (mergedSt =/= sVal)
          val dDirtyK = depthEnable && depthWrite && pass
          val sepSt = o8NeedSepStencil && sDirty
          val sLineK = Mux(sepSt,
            replaceByte(baseS, o8StencilByteIdx(k), mergedSt), baseS)
          val sStrbK = Mux(sepSt,
            (1.U(64.W) << o8StencilByteIdx(k))(63, 0), 0.U(64.W))
          val dWrite = dDirtyK || ((depthFormat === 1.U) && sDirty)
          val dNewWord = Mux(depthFormat === 2.U, srcD,
            Mux(depthFormat === 1.U,
              Cat(Mux(sDirty, mergedSt, dWord(31, 24)),
                  Mux(dDirtyK, srcD(23, 0), dWord(23, 0))),
              Cat(dWord(31, 24),
                  Mux(dDirtyK, srcD(23, 0), dWord(23, 0)))))
          val dByteMask = Mux(depthFormat === 2.U, 0xF.U(4.W),
            Mux(depthFormat === 1.U,
              Mux(dDirtyK, 0x7.U(4.W), 0.U(4.W)) |
                Mux(sDirty, 0x8.U(4.W), 0.U(4.W)),
              0x7.U(4.W)))
          val dLineK = Mux(dWrite,
            replaceWord(baseD, o8DepthWordIdx(k), dNewWord), baseD)
          val dStrbK = Mux(dWrite,
            pixelStrb(dByteMask, o8DepthWordIdx(k)), 0.U(64.W))
          dUpd = dUpd :+ dLineK
          sUpd = sUpd :+ sLineK
          laneDirtyD = laneDirtyD :+ dWrite
          laneStrbD = laneStrbD :+ dStrbK
          laneDirtyS = laneDirtyS :+ sepSt
          laneStrbS = laneStrbS :+ sStrbK
          lanePass = lanePass :+ pass
          o8Pass(k) := pass
        }
        for (k <- 0 until 8) {
          val firstD = (0 until k).map(j =>
            o8DepthLine(j) =/= o8DepthLine(k))
            .reduceOption(_ && _).getOrElse(true.B)
          val finalD = (k + 1 until 8).foldLeft(dUpd(k)) { (acc, j) =>
            Mux(o8DepthLine(j) === o8DepthLine(k), dUpd(j), acc)
          }
          val dirtyD = (k + 1 until 8).foldLeft(laneDirtyD(k)) { (acc, j) =>
            acc || Mux(o8DepthLine(j) === o8DepthLine(k),
                       laneDirtyD(j), false.B)
          }
          val strbD = (k + 1 until 8).foldLeft(laneStrbD(k)) { (acc, j) =>
            acc | Mux(o8DepthLine(j) === o8DepthLine(k),
                      laneStrbD(j), 0.U(64.W))
          }
          when(o8NeedDepthLine && firstD) {
            o8DData(k) := finalD
            o8DDirty(k) := dirtyD
            o8DStrb(k) := strbD
          }.otherwise {
            o8DDirty(k) := false.B
            o8DStrb(k) := 0.U
          }
          val firstS = (0 until k).map(j =>
            o8StencilLine(j) =/= o8StencilLine(k))
            .reduceOption(_ && _).getOrElse(true.B)
          val finalS = (k + 1 until 8).foldLeft(sUpd(k)) { (acc, j) =>
            Mux(o8StencilLine(j) === o8StencilLine(k), sUpd(j), acc)
          }
          val dirtyS = (k + 1 until 8).foldLeft(laneDirtyS(k)) { (acc, j) =>
            acc || Mux(o8StencilLine(j) === o8StencilLine(k),
                       laneDirtyS(j), false.B)
          }
          val strbS = (k + 1 until 8).foldLeft(laneStrbS(k)) { (acc, j) =>
            acc | Mux(o8StencilLine(j) === o8StencilLine(k),
                      laneStrbS(j), 0.U(64.W))
          }
          when(o8NeedSepStencil && firstS) {
            o8SData(k) := finalS
            o8SDirty(k) := dirtyS
            o8SStrb(k) := strbS
          }.otherwise {
            o8SDirty(k) := false.B
            o8SStrb(k) := 0.U
          }
        }
        val passCount = lanePass
          .map(p => Mux(p, 1.U(32.W), 0.U(32.W)))
          .reduce(_ + _)
        passed := passed + passCount
        querySamples := querySamples + passCount
        val samePixelAny = (for (i <- 0 until 8; j <- i + 1 until 8)
          yield o8Pixel(i) === o8Pixel(j)).reduce(_ || _)
        val sameDepthAny = o8NeedDepthLine &&
          (for (i <- 0 until 8; j <- i + 1 until 8)
            yield o8DepthLine(i) === o8DepthLine(j)).reduce(_ || _)
        val sameStencilAny = o8NeedSepStencil &&
          (for (i <- 0 until 8; j <- i + 1 until 8)
            yield o8StencilLine(i) === o8StencilLine(j)).reduce(_ || _)
        val sameColorAny = writeMaskV(0).orR &&
          (for (i <- 0 until 8; j <- i + 1 until 8)
            yield lanePass(i) && lanePass(j) &&
              (o8ColorLine(i) === o8ColorLine(j))).reduce(_ || _)
        fullGroups := fullGroups + 1.U
        fullFastFrags := fullFastFrags + 8.U
        when(samePixelAny || sameDepthAny || sameStencilAny || sameColorAny) {
          fullHazards := fullHazards + 1.U
        }
        when(samePixelAny) { fullCollisions := fullCollisions + 1.U }
        o8Step := 17.U
      }
      when(o8Step === 41.U) {
        val cMask = writeMaskV(0)
        val cMode = blendModeV(0)(3, 0)
        val fmt = o8Fmt
        val extCfg = latFullBlend(0)
        val useExt = latFullExtBlend
        var cUpd: Seq[UInt] = Seq.empty
        var laneStrbC: Seq[UInt] = Seq.empty
        var laneDirtyC: Seq[Bool] = Seq.empty
        for (k <- 0 until 8) {
          val active = o8Pass(k) && cMask.orR
          val base = (0 until k).foldLeft(o8CData(k)) { (acc, j) =>
            Mux(laneDirtyC(j) && (o8ColorLine(j) === o8ColorLine(k)),
                cUpd(j), acc)
          }
          val cWord = readWord(base, o8ColorWordIdx(k))
          val cWordHi = readWord(base, (o8ColorWordIdx(k) + 1.U)(3, 0))
          val (c16N0, c16N1) = blend16Words(o8Color64(k),
            Cat(cWordHi, cWord), cMode, cMask)
          val (e16N0, e16N1) = extBlend16Words(o8Color64(k),
            Cat(cWordHi, cWord), extCfg, latFullConst, cMask)
          val cLine16 = replaceWordPair(base, o8ColorWordIdx(k),
                                        Mux(useExt, e16N0, c16N0),
                                        Mux(useExt, e16N1, c16N1))
          val cStrobe16 =
            (bytePairMask(cMask).pad(64) << (o8ColorWordIdx(k) << 2))(63, 0)
          val cBlend32 = Mux(fmt === 1.U,
            Mux(useExt,
              extBlend10Word(o8Color(k), cWord, extCfg, latFullConst, cMask),
              blend10Word(o8Color(k), cWord, cMode, cMask)),
            Mux(useExt,
              extBlend8Word(o8Color(k), cWord, extCfg, latFullConst, cMask,
                            fmt),
              blend8Word(o8Color(k), cWord, cMode, cMask, fmt)))
          val cLine32 = replaceWord(base, o8ColorWordIdx(k), cBlend32)
          val cStrobe32 = pixelStrb(
            Mux(fmt === 1.U, 0xF.U(4.W), cMask), o8ColorWordIdx(k))
          val newLine = Mux(fmt === 3.U, cLine16, cLine32)
          val strbLane = Mux(fmt === 3.U, cStrobe16, cStrobe32)
          cUpd = cUpd :+ Mux(active, newLine, base)
          laneStrbC = laneStrbC :+ Mux(active, strbLane, 0.U(64.W))
          laneDirtyC = laneDirtyC :+ active
        }
        for (k <- 0 until 8) {
          val active = o8Pass(k) && cMask.orR
          val firstActive = (0 until k).map { j =>
            !(o8Pass(j) && cMask.orR &&
              (o8ColorLine(j) === o8ColorLine(k)))
          }.reduceOption(_ && _).getOrElse(true.B)
          val finalC = (k + 1 until 8).foldLeft(cUpd(k)) { (acc, j) =>
            Mux(laneDirtyC(j) && (o8ColorLine(j) === o8ColorLine(k)),
                cUpd(j), acc)
          }
          val dirtyC = (k + 1 until 8).foldLeft(laneDirtyC(k)) { (acc, j) =>
            acc || (laneDirtyC(j) &&
              (o8ColorLine(j) === o8ColorLine(k)))
          }
          val strbC = (k + 1 until 8).foldLeft(laneStrbC(k)) { (acc, j) =>
            acc | Mux(laneDirtyC(j) &&
              (o8ColorLine(j) === o8ColorLine(k)),
              laneStrbC(j), 0.U(64.W))
          }
          when(active && firstActive) {
            o8CData(k) := finalC
            o8CDirty(k) := dirtyC
            o8CStrb(k) := strbC
          }.otherwise {
            o8CDirty(k) := false.B
            o8CStrb(k) := 0.U
          }
        }
        o8Step := 42.U
      }
      when(o8Step === 50.U) { state := sO8Advance }
    }

    is(sO8NWait) {
      io.mem.resp.ready := true.B
      when(io.mem.resp.valid) {
        when(o8Step < 8.U) {
          o8DData(o8Step(2, 0)) := io.mem.resp.bits.data
        }.elsewhen(o8Step < 16.U) {
          o8SData((o8Step - 8.U)(2, 0)) := io.mem.resp.bits.data
        }.elsewhen(o8Step >= 33.U && o8Step < 41.U) {
          o8CData((o8Step - 33.U)(2, 0)) := io.mem.resp.bits.data
        }
        o8Step := o8Step + 1.U
        state := sO8NStep
      }
    }

    is(sO8Advance) {
      val nextIdx = idx + 8.U
      when(nextIdx === fragCount) {
        state := sWFragEnd
      }.elsewhen(nextIdx + 8.U <= fragCount) {
        idx := nextIdx
        o8RecIdx := 0.U
        o8Step := 0.U
        state := sO8FragReq
      }.otherwise {
        idx := nextIdx
        state := sFragReq
      }
    }

    is(sWFragEnd) {
      when(earlyZ && countOut =/= 0.U) {
        state := sEzCountWr
      }.elsewhen(queryAddr =/= 0.U) {
        state := sQueryRead
      }.otherwise {
        state := sFinish
      }
    }

    is(sFinish) {
      busy := false.B
      done := true.B
      when(wideJobEnabled) {
        wideFastJobs := Mux(widePairs =/= 0.U, 1.U, 0.U)
        wide2FastJobs := Mux(wide2Quads =/= 0.U, 1.U, 0.U)
      }
      when(wide3Selected) {
        wide3FastJobs := Mux(wide3Groups =/= 0.U, 1.U, 0.U)
      }
      when(wide4Selected) {
        wide4FastJobs := Mux(wide4Groups =/= 0.U, 1.U, 0.U)
      }
      when(atomActive) {
        atomFastJobs := Mux(atomGroups =/= 0.U, 1.U, 0.U)
      }
      when(earlyZ) {
        zShaded := passed
        zRejected := fragCount - passed
        zCycles := cycles
        when(hizEnable) {
          zHzCycles := cycles
        }
      }
      state := sIdle
    }
  }

  // Graphics memory translation fault: stop without issuing any further
  // memory traffic and report a precise translation fault (code 4).
  when(busy && io.memFault =/= 0.U) {
    fault := 4.U
    state := sFinish
  }

  when(busy) { cycles := cycles + 1.U }
}
