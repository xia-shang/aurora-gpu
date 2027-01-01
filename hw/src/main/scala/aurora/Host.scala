package aurora

import chisel3._
import chisel3.util._

/** Simple 32-bit register bus used by the Verilator harness and an AXI4-Lite bridge. */
class HostBus extends Bundle {
  val valid = Output(Bool())
  val write = Output(Bool())
  val addr = Output(UInt(16.W))
  val wdata = Output(UInt(32.W))
  val rdata = Input(UInt(32.W))
  val ready = Input(Bool())
}

/** Coherent host-write aperture (G4.3).
  *
  * An out-of-band host writer (the RV32I SRAM masters in the SoC, or the
  * Verilator backing-store owner) announces a device-memory write here before
  * it commits. The GPU cleans and invalidates the matching L2 line and keeps
  * new device requests out of the L2 while `valid` is high, so a device line
  * fetch can never race a host store into the same 64-byte line.
  *
  * Protocol:
  *   1. the host drives `valid`/`addr` and holds them;
  *   2. the GPU asserts `done` after the line is clean (dirty data written
  *      back) and invalidated;
  *   3. the host commits the store to the backing store;
  *   4. the host drops `valid`; the GPU may accept device requests again.
  *
  * `valid` must stay high until `done` is observed, and no device request can
  * observe the line between step 2 and step 3.
  */
class HostCohPort(c: AuroraConfig) extends Bundle {
  val valid = Output(Bool())
  val addr = Output(UInt(c.addrBits.W))
  val done = Input(Bool())
}

object HostRegs {
  val MAGIC = 0x0000
  val VERSION = 0x0004
  val STATUS = 0x0008
  val CONTROL = 0x000c
  val CODE_ADDR = 0x0010
  val CONST_ADDR = 0x0014
  val GRID = 0x0018
  val BLOCK = 0x001c
  val ENTRY = 0x0020
  val FENCE_SEQ = 0x0024
  val FENCE_ACK = 0x0028
  val IRQ_STATUS = 0x002c
  val FB_BASE = 0x0030
  val FB_WIDTH = 0x0034
  val FB_HEIGHT = 0x0038
  val RASTER_VBASE = 0x0080
  val RASTER_TRIS = 0x0084
  val RASTER_FBASE = 0x0088
  val RASTER_COUNTADDR = 0x008c
  val RASTER_WIDTH = 0x0090
  val RASTER_HEIGHT = 0x0094
  val RASTER_START = 0x0098
  val RASTER_STATUS = 0x009c
  val RASTER_COUNT = 0x00a8
  val SCRATCH0 = 0x0040
  val DBG_PC = 0x0060
  val DBG_STATE = 0x0064
  val DBG_INST_LO = 0x0068
  val DBG_INST_HI = 0x006c
  val DBG_ACTIVE = 0x0070
  val DBG_FLAGS = 0x0074
  val DBG_SCHED0 = 0x00a0
  val DBG_SCHED1 = 0x00a4
  val DBG_GPR1 = 0x00b0
  val DBG_GPR2 = 0x00b4
  val DBG_RETIRED = 0x00b8
  val DBG_GPR8 = 0x00bc
  val DBG_GPR10 = 0x00c0
  val DBG_STORE_ADDR = 0x00c4
  val DBG_STORE_DATA = 0x00c8
  val DBG_STORE_INST_LO = 0x00cc
  val DBG_STORE_INST_HI = 0x00d0
  // Lane coalescer (docs/03-memory-model.md §3.2). The control register and
  // its two L1D counters use the free 32-bit slots between DBG_STORE_INST_HI
  // and the PC history ring; the memory-side counter sits next to ARB_DBG.
  val COALESCE_CTL = 0x00d4     // RW bit0: 1 = group lanes into line requests
  val COALESCE_L1_REQ = 0x00d8  // RO: L1D data requests accepted from the SMs
  val COALESCE_L1_LINE = 0x00dc // RO: of those, full 64-byte line requests
  val COALESCE_L1_MEM = 0x01d4  // RO: L1D -> L2 requests (fills and stores)
  val DBG_PC_HIST = 0x00e0
  val DBG_INST_HIST = 0x0100
  val RASTER_DBG0 = 0x01c0
  val RASTER_DBG1 = 0x01c4
  val RASTER_DBG2 = 0x01c8
  val RASTER_DBG3 = 0x01cc
  val ARB_DBG = 0x01d0
  // ROP block (0x0140..0x0178). The debug register window is dense below
  // 0x0140 (DBG_INST_HIST occupies 0x0100..0x013c), so the suggested
  // 0x0120..0x0140 range was not free; this window is the next free run.
  // All registers are 32-bit, little-endian; config bits live in bit 0.
  val ROP_FRAG_BASE = 0x0140   // 64-byte aligned fragment-record buffer
  val ROP_COLOR_BASE = 0x0144  // u32/pixel, A<<24|B<<16|G<<8|R
  val ROP_DEPTH_BASE = 0x0148  // u32/pixel, depth in bits 23:0
  val ROP_FRAG_COUNT = 0x014c  // fragments in this job
  val ROP_WIDTH = 0x0150
  val ROP_HEIGHT = 0x0154
  val ROP_DEPTH_ENABLE = 0x0158
  val ROP_DEPTH_WRITE = 0x015c
  val ROP_DEPTH_FUNC = 0x0160  // 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER
  val ROP_BLEND_MODE = 0x0164  // 0 none, 1 src-alpha, 2 additive
  val ROP_WRITE_MASK = 0x0168  // bit0 R, bit1 G, bit2 B, bit3 A
  val ROP_START = 0x016c       // write bit0=1 to start
  val ROP_STATUS = 0x0170      // bit0 busy, bit1 done, bit2 fault
  val ROP_PASSED = 0x0174      // fragments that passed the depth test
  val ROP_FAULT = 0x0178       // 0 none, 1 bad cfg, 2 out-of-range fragment

  // G6.4 ROP v2 window (0x0400..0x0434). The legacy ROP block above keeps its
  // register numbers; these registers select the colour/depth format, the
  // stencil state and the fast clear, and expose the v2 counters.
  val ROP_COLOR_FORMAT = 0x0400   // 0 RGBA8, 1 RGB10A2, 2 sRGB8A8, 3 RGBA16, 4 RGBA32F
  // 0 D24, 1 D24S8, 2 D32 + u8 stencil, 3 D16_UNORM, 4 X8_D24_UNORM_PACK32,
  // 5 S8_UINT stencil-only (1x, no depth aspect).
  val ROP_DEPTH_FORMAT = 0x0404
  val ROP_STENCIL_ENABLE = 0x0408 // bit0
  val ROP_STENCIL_FUNC = 0x040c   // [2:0] func, [10:3] ref,
                                  // [18:11] read mask, [26:19] write mask
  val ROP_STENCIL_OPS = 0x0410    // [2:0] sfail, [5:3] zfail, [8:6] zpass
  val ROP_STENCIL_BASE = 0x0414   // u8/pixel stencil buffer (D32 or S8)
  val ROP_CLEAR = 0x0418          // bit0 colour, bit1 depth, bit2 stencil
  val ROP_CLEAR_COLOR0 = 0x041c   // raw storage word (RGBA16: R|G<<16); RGBA32F R
  val ROP_CLEAR_COLOR1 = 0x0420   // raw storage word (RGBA16: B|A<<16); RGBA32F B
  val ROP_CLEAR_DEPTH = 0x0424
  val ROP_CLEAR_STENCIL = 0x0428  // bits 7:0
  val ROP_CLEARED = 0x042c        // RO pixels filled by the last clear job
  val ROP_CLEAR_LINES = 0x0430    // RO 64-byte lines written by the last clear
  val ROP_CYCLES = 0x0434         // RO cycles of the last ROP job
  // G6.5 MSAA: 1, 4 or 8 samples per pixel, a fixed sample mask and the exact
  // Nx->1x colour resolve target. Non-4x/8x jobs keep the legacy layout.
  val ROP_SAMPLES = 0x0438        // RW 1 (legacy), 4 or 8 (fixed-pattern MSAA)
  val ROP_SAMPLE_MASK = 0x043c    // RW bits 7:0 (low N bits at 4x/8x)
  val ROP_RESOLVE_BASE = 0x0440   // RW 1x RGBA8 resolve attachment
  val ROP_RESOLVE_ENABLE = 0x0444 // RW bit0
  // G6.9 multiple render targets (1x, up to four colour attachments). Target 0
  // keeps the legacy colour-base/format/blend/mask registers above.
  // ROP_COLOR_COUNT is 0..4; 0 is a zero-colour depth/stencil-only job.
  val ROP_COLOR_COUNT = 0x0448     // RW 0..4
  val ROP_COLOR_BASE1 = 0x044c     // RW target 1 base
  val ROP_COLOR_BASE2 = 0x0450     // RW target 2 base
  val ROP_COLOR_BASE3 = 0x0454     // RW target 3 base
  val ROP_COLOR_FORMAT1 = 0x0458   // RW target 1 format (0..4, RGBA16 N=1 only)
  val ROP_COLOR_FORMAT2 = 0x045c   // RW target 2 format
  val ROP_COLOR_FORMAT3 = 0x0460   // RW target 3 format
  val ROP_BLEND_MODE1 = 0x0464     // RW target 1 blend mode
  val ROP_BLEND_MODE2 = 0x0468     // RW target 2 blend mode
  val ROP_BLEND_MODE3 = 0x046c     // RW target 3 blend mode
  val ROP_WRITE_MASK1 = 0x0470     // RW target 1 channel mask
  val ROP_WRITE_MASK2 = 0x0474     // RW target 2 channel mask
  val ROP_WRITE_MASK3 = 0x0478     // RW target 3 channel mask
  val ROP_CLEAR_COLOR0_1 = 0x047c  // RW target 1 clear word
  val ROP_CLEAR_COLOR0_2 = 0x0480  // RW target 2 clear word
  val ROP_CLEAR_COLOR0_3 = 0x0484  // RW target 3 clear word
  // G6.12 per-target MSAA resolve bases. `ROP_RESOLVE_BASE` is target 0 and
  // `ROP_RESOLVE_ENABLE` resolves every active target to its own base.
  val ROP_RESOLVE_BASE1 = 0x0488   // RW target 1 1x resolve base
  val ROP_RESOLVE_BASE2 = 0x048c   // RW target 2 1x resolve base
  val ROP_RESOLVE_BASE3 = 0x0490   // RW target 3 1x resolve base
  // G6.9b occlusion queries: the ROP adds each normal job's passed-fragment
  // (1x) or passed-sample (4x/8x) count to the little-endian u64 at this
  // device address. ROP_QUERY_LAST is the count added by the last ROP job.
  val ROP_QUERY_ADDR = 0x0494      // RW result counter address (0 = off)
  val ROP_QUERY_LAST = 0x0498      // RO count added by the last ROP job
  // G6.5 depth/stencil resolve extension: raw 1x u32 depth output base and
  // 1x u8 stencil output base, plus 3-bit mode fields (0 none, 1 sample-zero,
  // 2 average (depth only), 3 min, 4 max). These occupy the free tail of the
  // ROP v2 window before the rasterizer scissor window at 0x0500.
  val ROP_RESOLVE_DEPTH_MODE = 0x049c   // RW depth resolve mode (3 bits)
  val ROP_RESOLVE_STENCIL_MODE = 0x04a0 // RW stencil resolve mode (3 bits)
  val ROP_RESOLVE_DEPTH_BASE = 0x04a4   // RW 1x u32 raw-depth output base
  val ROP_RESOLVE_STENCIL_BASE = 0x04a8 // RW 1x u8 stencil output base
  // G6.5h alpha-to-coverage / alpha-to-one: 4x/8x MSAA fragment jobs only.
  // Coverage uses target-0 source alpha with ordered threshold sample masks;
  // alpha-to-one forces each target's source alpha to its format maximum
  // before blending/storage. Other configurations fault 3 in the ROP.
  val ROP_ALPHA_TO_COVERAGE = 0x04ac    // RW bit0
  val ROP_ALPHA_TO_ONE = 0x04b0         // RW bit0
  // RGBA32F (format 4) clear colour high halves: {ROP_CLEAR_COLOR0_HI,
  // ROP_CLEAR_COLOR0} = {G, R} and {ROP_CLEAR_COLOR1_HI, ROP_CLEAR_COLOR1} =
  // {A, B}, all raw IEEE-754 words. Legacy formats use only the low words.
  val ROP_CLEAR_COLOR0_HI = 0x04b4      // RW RGBA32F G bits
  val ROP_CLEAR_COLOR1_HI = 0x04b8      // RW RGBA32F A bits
  // G6.3 early-Z depth-test-only pass. The job reads the fragment records and
  // the depth attachment, compacts survivors in place, and writes the pass
  // count to ROP_EZ_COUNT_OUT (when non-zero). Counters are RO.
  //
  // These registers live at 0x14e0.., after the L2 slice window: the
  // 0x0300..0x1300 per-CU perf aperture (and therefore 0x4xx) shadows reads,
  // so a read-back counter must sit outside it.
  // G3.5 v2 aggregate L1D geometry/counter window (0x1560..0x159c). The
  // per-CU perf aperture (0x0300..0x1300) is full, so the sector/MSHR
  // counters are summed across CUs here. See docs/perf.md.
  val L1_V2_BASE = 0x1560
  val L1_READ_MISSES = 0x1560
  val L1_WRITE_HITS = 0x1564
  val L1_SECTOR_READS = 0x1568
  val L1_SECTOR_HITS = 0x156c
  val L1_SECTOR_MISSES = 0x1570
  val L1_EVICTIONS = 0x1574
  val L1_MSHR_ALLOCS = 0x1578
  val L1_MSHR_MERGES = 0x157c
  val L1_MSHR_FULL = 0x1580
  val L1_HIT_UNDER_MISS = 0x1584
  val L1_SETS = 0x1588
  val L1_WAYS = 0x158c
  val L1_MSHR_ENTRIES = 0x1590
  val L1_SECTOR_BYTES = 0x1594
  val L1_LINE_BYTES = 0x1598
  val L1_V2_END = 0x15a0

  // G3.5 v2 aggregate L1I geometry/counter window (0x15b0..0x15e8). It follows
  // the L1D v2 block and the Hi-Z counters at 0x15a0..0x15ac; the per-CU perf
  // aperture (0x0300..0x1300) has no free words left. See docs/perf.md.
  val L1I_V2_BASE = 0x15b0
  val L1I_REQS = 0x15b0
  val L1I_HITS = 0x15b4
  val L1I_MISSES = 0x15b8
  val L1I_MEM_REQS = 0x15bc
  val L1I_MEM_BYTES = 0x15c0
  val L1I_MSHR_ALLOCS = 0x15c4
  val L1I_MSHR_MERGES = 0x15c8
  val L1I_MSHR_FULL = 0x15cc
  val L1I_HIT_UNDER_MISS = 0x15d0
  val L1I_LINE_FILLS = 0x15d4
  val L1I_EVICTIONS = 0x15d8
  val L1I_SETS = 0x15dc
  val L1I_WAYS = 0x15e0
  val L1I_MSHR_ENTRIES = 0x15e4
  val L1I_LINE_BYTES = 0x15e8
  val L1I_V2_END = 0x15ec

  val ROP_EARLY_Z = 0x14e0        // RW bit0: run a 1x/4x/8x test-only pass
  val ROP_EZ_COUNT_OUT = 0x14e4   // RW u32 address for the survivor count
  val ROP_EZ_TESTED = 0x14e8      // RO fragments depth-tested by early-Z
  val ROP_EZ_REJECTED = 0x14ec    // RO fragments rejected before FS
  val ROP_EZ_SHADED = 0x14f0      // RO fragments surviving to FS
  val ROP_EZ_CYCLES = 0x14f4      // RO cycles of the last early-Z pass
  // G6.3b depth bounds / constant bias / Hi-Z (0x150c..0x151c control, counters
  // in the free 0x15a0 window after the aggregate L1D v2 counters). Bounds are
  // raw attachment values, inclusive. Bias is a signed integer depth offset.
  val ROP_DEPTH_BOUNDS = 0x150c       // RW bit0 enable
  val ROP_DEPTH_BOUNDS_MIN = 0x1510   // RW inclusive lower bound (raw units)
  val ROP_DEPTH_BOUNDS_MAX = 0x1514   // RW inclusive upper bound (raw units)
  val ROP_DEPTH_BIAS = 0x1518         // RW signed constant bias in depth units
  val ROP_HIZ = 0x151c                // RW bit0 enable conservative 1x/4x/8x Hi-Z
  val ROP_HIZ_TILES = 0x15a0          // RO tiles built by the last early-Z job
  val ROP_HIZ_TILES_REJECTED = 0x15a4 // RO distinct tiles rejected by Hi-Z
  val ROP_HIZ_FRAGS_SKIPPED = 0x15a8  // RO fragments skipped by a tile reject
  val ROP_HIZ_CYCLES = 0x15ac         // RO early-Z cycles with Hi-Z enabled
  // G6.3c multi-level conservative Hi-Z pyramid evidence (0x15ec..0x15fc),
  // in the free tail between the L1I v2 window end and the CP-VM window.
  val ROP_HIZ_L1_TILES = 0x15ec          // RO 16x16 tiles built
  val ROP_HIZ_L1_TILES_REJECTED = 0x15f0 // RO distinct 16x16 tiles rejected
  val ROP_HIZ_L2_TILES = 0x15f4          // RO 32x32 tiles built
  val ROP_HIZ_L2_TILES_REJECTED = 0x15f8 // RO distinct 32x32 tiles rejected
  val ROP_HIZ_LEVELS = 0x15fc            // RO pyramid levels built (0 or 3)

  // G6.2 rasterizer scissor window (0x0500..0x050c). The rectangle is a
  // signed framebuffer offset plus a non-negative extent, like VkRect2D; the
  // rasterizer intersects it with the viewport. Defaults to full-screen.
  val RASTER_SCISSOR_X = 0x0500   // signed framebuffer x
  val RASTER_SCISSOR_Y = 0x0504   // signed framebuffer y
  val RASTER_SCISSOR_W = 0x0508   // width in pixels (0 => empty)
  val RASTER_SCISSOR_H = 0x050c   // height in pixels (0 => empty)
  // bit0: triangle records carry per-vertex Q8.24 attributes (assembler
  // interpolation mode); the rasterizer emits interpolated 1/w and attributes
  // in fragment words 5 and 8..11.
  // bit1: extended 192-byte record with a second Q8.24 block (words 12..15).
  // bit2/bit3: screen-linear (noperspective) interpolation for block 0/1.
  // bit4/bit5: averaged-centroid interpolation for block 0/1 (round-nearest
  // average of the covered sample positions; sample shading overrides it with
  // the selected sample position).
  // G6.2e bits 6/7: third/fourth non-flat varying blocks present (selects the
  // 256-byte triangle record and the 64-byte fragment extension line carrying
  // blocks 2/3); bits 8/9 noperspective for blocks 2/3 and bits 10/11 averaged
  // centroid for blocks 2/3. The extension line is the last fragment line so
  // existing 1x/4x/8x ROP and derivative line offsets stay unchanged.
  val RASTER_INTERP = 0x0510
  // G6.5: 1 (legacy), 4 or 8 (fixed-pattern MSAA). Other values fault the
  // rasterizer (fault 2) instead of silently falling back to 1x.
  val RASTER_SAMPLES = 0x0514
  // G6.2d/G6.5i: bit0 requests ddx/ddy for both interpolated varying blocks.
  // At 1x the derivative line is the second 64-byte line; at 4x/8x MSAA it is
  // the third line after the coverage/sample-depth side record (192-byte
  // record).
  val RASTER_DERIV = 0x0518
  // G6.11 point/line rasterization. RASTER_PRIMKIND selects the record
  // coverage/interpolation rule: 0 triangle (default), 1 point, 2 line.
  // RASTER_POINTSIZE is 16.16 with a 1/16-pixel granularity (1.0..64.0) for
  // point primitives. The ICD drives 1.0 because the AISA compiler subset has
  // no gl_PointSize output; the raw assembler/rasterizer tests can program
  // sizes up to 64.
  val RASTER_PRIMKIND = 0x051c      // 0 triangle, 1 point, 2 line
  val RASTER_POINTSIZE = 0x0520     // 16.16, 1.0..64.0, multiple of 1/16
  // G6.11 wide lines: 16.16 width in 1.0..8.0 (1/16-pixel granularity).
  // Width 1.0 keeps the diamond-exit path; wider lines use the fixed-point
  // butt-capped rectangle test. Ignored for points/triangles.
  val RASTER_LINEWIDTH = 0x0524     // 16.16, 1.0..8.0, multiple of 1/16
  // G6.5 sample-rate shading: bit0 enables per-sample fragment records at
  // 4x/8x MSAA with sample-position interpolation and sample id / full
  // coverage metadata. RASTER_SHADED_SAMPLES selects the shaded subset
  // (0 = all, 1..samples = lowest N covered samples).
  val RASTER_SAMPLE_SHADING = 0x0528 // RW bit0
  // G6.5 fractional sample shading: number of covered samples shaded per
  // pixel under RASTER_SAMPLE_SHADING (0 = all; 1..samples valid; values
  // above the active sample count or non-zero without sample shading fault).
  val RASTER_SHADED_SAMPLES = 0x052c // RW 4 bits
  // Core polygonMode 0 fill / 1 line / 2 point for triangle records, and
  // per-vertex gl_PointSize transport (the assembler appends a point-size line).
  val RASTER_POLYGON_MODE = 0x0530  // RW 0 fill, 1 line, 2 point
  val RASTER_POINT_SIZE_VERTEX = 0x0534 // RW bit0: trailing point-size line
  // Core multiViewport + BuiltIn ViewportIndex (shaderOutputViewportIndex):
  // when the assembler viewport-index offset is non-zero, each triangle
  // record ends with a trailing 64-byte line carrying the selected
  // ViewportIndex/scissor slot (words 0..3 = x, y, width, height). The
  // assembler reads its viewport/scissor slot table from ASM_VP_TABLE.
  val RASTER_PER_TRIANGLE_SCISSOR = 0x0538 // RW bit0: trailing scissor line
  val ASM_VP_INDEX_OFF = 0x053c // RW vertex-output ViewportIndex byte offset
  val ASM_VP_COUNT = 0x0540     // RW 1..16 viewport/scissor slots
  val ASM_VP_TABLE = 0x0544     // RW 64-byte aligned slot-table base
  // Command processor (0x0180..0x01bc). Free run above 0x0178 and below the
  // rasterizer debug registers at 0x01c0. Ring addresses are 40-bit in the
  // hardware but this 32-bit CSR file exposes only the low 32 bits, which is
  // enough for the RV32I SoC; upper bits read as zero and cannot be written.
  // See docs/cp-abi.md §9.3 for the register semantics.
  val CP_ENABLE = 0x0180       // bit0: 1 = command ring owns launches/raster/ROP
  val CP_RING_BASE = 0x0184    // ring base, 64-byte aligned (low 32 bits)
  val CP_RING_SIZE = 0x0188    // ring bytes, power of two, >= 64
  val CP_RING_TAIL = 0x018c    // doorbell: producer byte offset, 16-byte aligned
  val CP_RING_HEAD = 0x0190    // RO: consumer byte offset (CP writeback)
  val CP_FENCE_SEQ_LO = 0x0194 // host fence sequence, low 32 bits
  val CP_FENCE_SEQ_HI = 0x0198 // host fence sequence, high 32 bits
  val CP_FENCE_ACK_LO = 0x019c // RO: completed fence, low 32 bits
  val CP_FENCE_ACK_HI = 0x01a0 // RO: completed fence, high 32 bits
  val CP_IRQ_STATUS = 0x01a4   // RO: bit0 done, bit1 fault, bit2 fence
  val CP_IRQ_MASK = 0x01a8     // per-bit interrupt mask
  val CP_IRQ_CLEAR = 0x01ac    // write bit0=1 to clear the sticky status
  val CP_STATUS = 0x01b0       // bit0 busy, bit1 fault, bit2 enable
  val CP_FAULT = 0x01b4        // RO: 8-bit fault code (see docs/cp-abi.md §7)
  val CP_CLEAR_FAULT = 0x01b8  // write bit0=1 to clear the fault and resume
  val CP_ROP_PASSED = 0x01bc   // RO: fragments passed by the last CP ROP job

  // MMU control and fault window (0x01e0..0x01f8). The MMU is instantiated in
  // every CU when the build sets `useMmu`; these registers are broadcast to all
  // CUs. See docs/mmu-integration.md §3.5.
  // MMU v2 additionally uses the free slot 0x01dc (before the window) for the
  // privilege/SUM/MXR mode and 0x01fc (the last slot) for flush-by-ASID.
  val MMU_PRIV = 0x01dc         // RW bit0 user, bit1 SUM, bit2 MXR
  val MMU_ENABLE = 0x01e0       // RW bit0: 1 = translation active (SATP MODE selects Sv39/bare)
  val MMU_SATP_LO = 0x01e4      // RW satp[31:0] (root PPN)
  val MMU_SATP_HI = 0x01e8      // RW satp[63:32] (MODE in [31:28], ASID in [27:12])
  val MMU_FLUSH = 0x01ec        // W1P: pulses a TLB/PWC flush to all CUs; also clears MMU_FAULT
  val MMU_FAULT = 0x01f0        // RO bit0 valid, bit16 write, bit17 exec/fetch, [15:8] MMU detail, [31:24] ISA fault code
  val MMU_FAULT_ADDR_LO = 0x01f4 // RO faulting virtual address, low 32 bits
  val MMU_FAULT_ADDR_HI = 0x01f8 // RO faulting virtual address, high 32 bits
  val MMU_FLUSH_ASID = 0x01fc   // W: flush the non-global TLB/PWC entries of wdata[8:0]
  // G6.6b texture-unit control. Per-CU caches are invalidated on every launch;
  // the shared opt-in L1T retains lines across launches and relies on
  // coherent host/device-write invalidation, with this W1P bit as the global
  // drop-everything control.
  val TMU_CTL = 0x01d8          // W1P bit0: invalidate texture caches

  // G6.1 primitive assembler window (0x2000..0x2050). This is deliberately
  // outside every existing block window: the 16-bit host bus has no other
  // user above 0x13f4. All viewport/depth values are signed 16.16 fixed
  // point. See docs/vulkan-rtl-backend.md §5.2.
  val ASM_BASE = 0x2000
  val ASM_IN_BASE = 0x2000        // clip-space vertex-shader output base
  val ASM_VCOUNT = 0x2004
  val ASM_IN_STRIDE = 0x2008
  val ASM_TRI_BASE = 0x200c       // packed 128-byte triangle-record output
  val ASM_PRIM_COUNT_ADDR = 0x2010// u32 triangle count written at completion
  val ASM_TV_BASE = 0x2014        // 32-byte transformed original vertices
  val ASM_VP_X = 0x2018           // 16.16
  val ASM_VP_Y = 0x201c           // 16.16
  val ASM_VP_W = 0x2020           // 16.16, > 0
  val ASM_VP_H = 0x2024           // 16.16, > 0
  val ASM_DEPTH_MIN = 0x2028      // 16.16
  val ASM_DEPTH_MAX = 0x202c      // 16.16
  val ASM_CULL = 0x2030           // bit0 front, bit1 back
  val ASM_FRONT_CCW = 0x2034      // bit0: counter-clockwise is front
  val ASM_PROVOKING = 0x2038      // bit0: 1 = last vertex (Vulkan default)
  val ASM_GUARD = 0x203c          // guard-band multiplier 1..4
  val ASM_PAYLOAD_OFF = 0x2040    // flat pending-vertex payload byte offset
  val ASM_START = 0x2044          // write bit0=1 to start
  val ASM_STATUS = 0x2048         // RO bit0 busy, bit1 done, bit2 fault
  val ASM_TRI_COUNT = 0x204c      // RO generated triangle records
  val ASM_DBG = 0x2050            // RO assembler FSM state
  val ASM_ATTR_OFF = 0x2054       // G6.2 varying block byte offset (0 = off)
  val ASM_ATTR2_OFF = 0x2058      // G6.2 second varying block (0 = 128-byte ABI)
  val ASM_ATTR3_OFF = 0x208c      // G6.2e third varying block (selects 256-byte ABI)
  val ASM_ATTR4_OFF = 0x2090      // G6.2e fourth varying block
  val ASM_POINTSIZE_OFF = 0x2094  // gl_PointSize float offset (0 = absent)
  // G6.1b input assembly: 4-bit topology (0 list / 1 strip / 2 fan / 3 point /
  // 4 line list / 5 line strip / 6..9 adjacency), the number of
  // primitives derived from the vertex (or index) count, and the optional
  // index buffer (UINT16/UINT32, firstIndex, vertexOffset, staged base index).
  val ASM_TOPOLOGY = 0x205c
  val ASM_PRIM_COUNT = 0x2060
  val ASM_INDEXED = 0x2064
  val ASM_INDEX_BASE = 0x2068
  val ASM_INDEX_FORMAT = 0x206c  // 0 UINT16, 1 UINT32, 2 UINT8
  val ASM_INDEX_FIRST = 0x2070
  val ASM_VERTEX_OFFSET = 0x2074 // signed
  val ASM_VERTEX_BASE_INDEX = 0x2078
  val ASM_RESTART = 0x207c       // bit0: primitive restart for strips/fans
  // bit0: clamp depth instead of near/far clip; bit1: VK_EXT_depth_clip_control
  // negativeOneToOne (clip z in [-w,w], NDC z [-1,1] -> [0,1]).
  val ASM_DEPTH_CLAMP = 0x2080
  // G6.10 instancing. The assembler loops [0, ASM_INSTANCE_COUNT) itself and
  // reads instance `i`'s vertex-shader records at IN_BASE + i * INSTANCE_STRIDE
  // (bytes). The host runs the vertex stage once per instance and stages the
  // results contiguously, so a single assemble job emits every instance's
  // triangles in instance-major order.
  val ASM_INSTANCE_COUNT = 0x2084 // number of instances (0 = no-op draw)
  val ASM_INSTANCE_STRIDE = 0x2088 // bytes between per-instance vertex blocks
  val ASM_INPUT_COUNT = 0x2098    // logical IA vertices/indices (0 = unknown)
  // StorageInputOutput16: bits 0..3 mark assembler attribute blocks 0..3 as
  // four packed binary16 components instead of four binary32 words.  Bits
  // 4..31 carry the bounded user ClipDistance/CullDistance configuration:
  // [7:4] clip count, [11:8] cull count, [21:12] clip offset, [31:22] cull
  // offset.  Zero counts keep the legacy layout and PA fetch path unchanged.
  val ASM_ATTR16 = 0x209c

  // Performance-counter window (docs/perf.md). The block is deliberately
  // read-mostly: the simulator samples it after a kernel (or a whole script)
  // completes, exactly like a profiler reading a PMU snapshot. `PERF_CTL` is
  // the only write besides the trace/PC-table index registers.
  //
  // Global window 0x0200..0x02bf: aggregate counters over every CU since the
  // last `PERF_CTL` clear, plus the grid/kernel lifetime counters. Per-CU
  // window 0x0300 + 0x100*cu: the same counters for one CU, its per-warp issue
  // counts, its on-chip workgroup trace ring and its PC hotspot table.
  val PERF_BASE = 0x0200
  val PERF_CTL = 0x0200          // W1P bit0: clear all counters, trace and PC tables
  val PERF_CYCLES = 0x0204       // RO cycles with a grid running (sum of kernel spans)
  val PERF_ISSUED = 0x0208       // RO issued warp instructions, all CUs
  val PERF_ISSUE_SLOTS = 0x020c  // RO cycles a ready warp was available to issue
  val PERF_SCHED_BUBBLE = 0x0210 // RO cycles with no ready warp (not at a barrier)
  val PERF_MEM_STALL = 0x0214    // RO no-ready cycles where the only eligible warps
                                 //    are scoreboard-stalled on memory (long scoreboard)
  val PERF_BAR_STALL = 0x0218    // RO cycles with no ready warp because of a barrier
  val PERF_FETCH_STALL = 0x021c  // RO cycles waiting for an instruction-cache response
  val PERF_EXEC_CYCLES = 0x0220  // RO cycles in sExec/sMma
  val PERF_BRANCHES = 0x0224     // RO control instructions executed
  val PERF_FP_INSTS = 0x0228     // RO FP instructions executed
  val PERF_MEM_INSTS = 0x022c    // RO memory instructions executed
  val PERF_ALU_INSTS = 0x0230    // RO ALU instructions executed
  val PERF_MISC_INSTS = 0x0234   // RO MISC instructions executed
  val PERF_MMA_INSTS = 0x0238    // RO MMA instructions executed
  val PERF_KERNELS = 0x023c      // RO completed grids (legacy MMIO launch path)
  val PERF_LAST_KERNEL_CYCLES = 0x0240 // RO duration of the last grid
  val PERF_FENCE_CYCLES = 0x0244 // RO cycles from the last grid start to its fence ack
  val PERF_LAST_GRID = 0x0248    // RO grid dimension of the last grid
  val PERF_LAST_BLOCK = 0x024c   // RO block dimension of the last grid
  val PERF_NUM_CU = 0x0250       // RO instantiated CU count
  val PERF_WARPS_PER_CU = 0x0254 // RO warps per CU
  val PERF_LANES = 0x0258        // RO lanes per warp
  val PERF_WARPS_ACTIVE = 0x025c // RO warp-cycles with a non-exited warp
  val PERF_WG_TOTAL = 0x0260     // RO dispatched workgroups across all CUs
  val PERF_MEM_REQS = 0x0264     // RO top-level memory-port requests (both ports)
  val PERF_MEM_READS = 0x0268    // RO top-level read requests
  val PERF_MEM_WRITES = 0x026c   // RO top-level write requests
  val PERF_MEM_READ_BYTES = 0x0270  // RO bytes read at the memory port
  val PERF_MEM_WRITE_BYTES = 0x0274 // RO strobed bytes written
  val PERF_L1_READ_REQS = 0x0278 // RO L1D read requests (all CUs)
  val PERF_L1_READ_HITS = 0x027c // RO L1D read hits
  val PERF_L1_WRITE_REQS = 0x0280 // RO L1D write requests
  val PERF_L1_ATOMIC_REQS = 0x0284 // RO L1D atomic requests
  val PERF_L1_MEM_REQS = 0x0288  // RO L1D -> memory requests
  val PERF_L1_MEM_BYTES = 0x028c // RO L1D -> memory bytes
  val PERF_I_REQS = 0x0290       // RO instruction-cache requests
  val PERF_I_HITS = 0x0294       // RO instruction-cache hits
  val PERF_I_MEM_REQS = 0x0298   // RO instruction-cache memory requests
  val PERF_I_MEM_BYTES = 0x029c  // RO instruction-cache memory bytes
  val PERF_TRACE_CAP = 0x02a0    // RO workgroup trace capacity per CU
  val PERF_TRACE_OVERFLOW = 0x02a4 // RO any per-CU trace ring overflowed
  val PERF_TEX_INSTS = 0x02a8    // RO TEX-class instructions (fault in this RTL)
  val PERF_SYS_INSTS = 0x02ac    // RO SYS-class instructions (fault in this RTL)
  val PERF_KERNEL_ID = 0x02b0    // RO current kernel sequence number
  // G3.1/G3.6 additions (the last three words before the MCU window).
  val PERF_SB_PENDING_CYCLES = 0x02b4 // RO sum of outstanding memory instructions per warp-cycle
  val PERF_SCHED_ELIGIBLE = 0x02b8    // RO eligible warp-cycles (sum of ready-mask popcount)
  val PERF_SMEM_BANK_CONFLICTS = 0x02bc // RO extra bank cycles from shared-memory conflicts
  // G4.3 GPU-scope fence counters (top-level, all CUs).
  val PERF_GPU_FENCE_OPS = 0x02c0    // RO completed GPU/SYS-scope fences
  val PERF_GPU_FENCE_WAIT_CYCLES = 0x02c4 // RO cycles a GPU/SYS fence waited for the L2
  val PERF_CU_BASE = 0x0300      // per-CU window base, stride 0x100, up to 16 CUs
  val PERF_CU_STRIDE = 0x0100
  val PERF_CU_END = 0x1300

  // Shared-L2 control and counters (0x1300..0x1347). This window sits after
  // the per-CU performance block and is instantiated only when
  // `AuroraConfig.useL2` is set. The write policy is documented in
  // docs/03-memory-model.md §3 and the counters in docs/perf.md §3.3.
  val L2_BASE = 0x1300
  val L2_CTL = 0x1300            // RW bit0 enable, bit1 flush (W1P), bit2 invalidate (W1P)
  val L2_STATUS = 0x1304         // RO bit0 enabled, bit1 flush busy, bit2 flush done sticky,
                                 //    bit3 coh valid, bit4 coh done, bit5 sticky ECC fault
  val L2_REQUESTS = 0x1308       // RO accepted requests from the device masters
  val L2_READS = 0x130c          // RO read requests
  val L2_READ_HITS = 0x1310      // RO read hits
  val L2_READ_MISSES = 0x1314    // RO read misses (line fills + dirty evictions)
  val L2_WRITES = 0x1318         // RO write requests
  val L2_WRITE_HITS = 0x131c     // RO writes absorbed by a dirty line
  val L2_WRITE_MISSES = 0x1320   // RO write-through stores
  val L2_ATOMICS = 0x1324        // RO atomic RMW requests forwarded to memory
  val L2_WRITEBACKS = 0x1328     // RO dirty lines written back (evict/atomic/flush)
  val L2_MEM_REQS = 0x132c       // RO requests to external memory
  val L2_MEM_READS = 0x1330      // RO external reads (line fills + atomic RMW)
  val L2_MEM_WRITES = 0x1334     // RO external writes (write-through + writebacks)
  val L2_MEM_READ_BYTES = 0x1338 // RO external bytes read
  val L2_MEM_WRITE_BYTES = 0x133c// RO external bytes written
  val L2_FLUSH_CYCLES = 0x1340   // RO cycles spent flushing dirty lines
  val L2_LINES = 0x1344          // RO line count (sets * ways)
  val L2_LINE_BYTES = 0x1348     // RO bytes per line
  val L2_SETS = 0x134c           // RO set count (G4.2 set-associative geometry)

  // G4.2 extension window (0x13b0..0x13d7), after the G7 per-context CP block.
  // The base window above was full; these registers expose the associativity/
  // MSHR counters without moving the existing L2 ABI.
  val L2_EXT_BASE = 0x13b0
  val L2_WAYS = 0x13b0           // RO ways per set (1/2/4)
  val L2_MSHR_ENTRIES = 0x13b4   // RO MSHR fill entries
  val L2_MSHR_ALLOCS = 0x13b8    // RO MSHR allocations
  val L2_MSHR_MERGES = 0x13bc    // RO requests merged into an in-flight fill
  val L2_MSHR_FULL = 0x13c0      // RO cycles a miss waited for a free MSHR
  val L2_HIT_UNDER_MISS = 0x13c4 // RO hits serviced while a fill was in flight
  val L2_EVICTIONS = 0x13c8      // RO valid lines evicted by a fill
  val L2_ECC_CORRECTED = 0x13cc  // RO SECDED single-bit corrections logged
  val L2_ECC_UNCORRECTED = 0x13d0// RO SECDED uncorrectable errors detected
  val L2_BANKS = 0x13d4          // RO slices/banks: 0, no banking in this slice

  // G4.3 coherent host-write aperture counters (0x13d8..0x13e8). The counters
  // are free-running since reset. `L2_STATUS` bits 3/4 report the aperture
  // busy/done state. See docs/03-memory-model.md §3.3.
  val L2_COH_BASE = 0x13d8
  val L2_COH_WRITES = 0x13d8        // RO host coherent writes accepted
  val L2_COH_HITS = 0x13dc          // RO of those, host writes that hit a cached line
  val L2_COH_WRITEBACKS = 0x13e0    // RO dirty lines written back before the host write
  val L2_COH_INVALIDATIONS = 0x13e4 // RO cached lines invalidated for the host
  val L2_COH_WAIT_CYCLES = 0x13e8   // RO cycles host writes waited for the L2 to drain

  // G4.2b sector/ECC window (0x13f8..0x140c), in the free slots after the CP
  // hang-watchdog evidence registers. `L2_ECC_CTL`/`L2_ECC_ADDR` inject a
  // fault into the next read of one line; the counters and sticky fault are
  // read-only. See docs/03-memory-model.md §3 and docs/perf.md §3.3.
  val L2_ECC_CTL = 0x13f8        // RW bit0 arm, bit1 double, bit2 clear fault,
                                 //    [11:3] bit index within the 64 B line
  val L2_ECC_ADDR = 0x13fc       // RW target line address (low 32 bits)
  val L2_SECTOR_WRITEBACKS = 0x1400 // RO writebacks using a sector strobe
  val L2_SECTOR_PARTIAL_WRITES = 0x1404 // RO hits that dirtied only some sectors
  val L2_SECTOR_BYTES = 0x1408   // RO bytes per sector (32)
  val L2_ECC_FAULT = 0x140c      // RO bit0 sticky uncorrectable ECC fault

  // G7.6b precise fault evidence window (0x1410..0x1430), after the L2 sector/
  // ECC block. The CP half is per context: select with `CP_CTX_SEL` and read
  // the latency-latched record of that context's last fault. The CU half is
  // CU0's sticky first-fault record (the SoC has one CU). `valid` is the only
  // field that says whether the rest is meaningful. See docs/cp-abi.md §7.2.
  val CP_CTX_FAULT_PC = 0x1410      // RO faulting CU instruction PC
  val CP_CTX_FAULT_ADDR_LO = 0x1414 // RO faulting virtual address [31:0]
  val CP_CTX_FAULT_ADDR_HI = 0x1418 // RO faulting virtual address [63:32]
  val CP_CTX_FAULT_OPCODE = 0x141c  // RO opcode at the faulting command head
  val CP_CTX_FAULT_INFO = 0x1420    // RO bit0 valid, [4:1] ctx, [10:5] lane,
                                    //    [14:11] warp, [16:15] access
  val CU_FAULT = 0x1424             // RO CU0: bit0 valid, [2:1] access,
                                    //    [6:3] warp, [12:7] lane, [23:16] code
  val CU_FAULT_PC = 0x1428          // RO CU0 faulting instruction PC
  val CU_FAULT_ADDR_LO = 0x142c     // RO CU0 faulting virtual address [31:0]
  val CU_FAULT_ADDR_HI = 0x1430     // RO CU0 faulting virtual address [63:32]

  // G4.3 GPU-scope fence counters. They live in the free slots after the
  // precise-fault evidence window; the 0x02c0..0x02ff range is the MCU
  // aperture and cannot carry top-level perf registers.
  val GPU_FENCE_OPS = 0x1434         // RO completed GPU/SYS-scope fences
  val GPU_FENCE_WAIT_CYCLES = 0x1438 // RO cycles GPU/SYS fences waited for the L2
  // A3 shader-cluster configuration readback (0x143c), in the free slot
  // between the GPU-fence and L2-compression windows: [7:0] clusterCUs,
  // [15:8] numClusters, [31:16] reserved. See docs/20 and docs/22.
  val CLUSTER_INFO = 0x143c

  // G4.2b zero/constant sector compression counters (0x1440..0x1450). This
  // window follows the GPU-fence counters. A sector is compressed when its
  // 32 bytes are all zero or all one repeated word; the tag/value then lives
  // in the metadata instead of the data array. See docs/03-memory-model.md §3
  // and docs/perf.md §3.3.
  val L2_COMP_BASE = 0x1440
  val L2_COMP_SECTORS = 0x1440      // RO sectors that became compressed
  val L2_COMP_LINES = 0x1444        // RO fills whose line was fully compressed
  val L2_COMP_DECOMPRESSIONS = 0x1448 // RO compressed sectors expanded by a store
  val L2_COMP_AVOIDED_WRITES = 0x144c // RO sector array writes elided (metadata)
  val L2_COMP_AVOIDED_READS = 0x1450  // RO line array reads elided (all metadata)
  val L2_COMP_END = 0x1454

  // G4.2c hashed-slice window (0x1458..0x14df). `L2_SLICES` reports the
  // configured slice count; per-slice request/hit/miss/fill/eviction counters
  // live at `L2_SLICE_BASE + slice * L2_SLICE_STRIDE` (eight words per slot:
  // requests/hits/misses/fills/evictions plus A3b busy cycles, peak external
  // outstanding and summed response cycles). Scalar `L2_*` counters remain
  // cache-wide sums.
  val L2_SLICES = 0x1458             // RO configured hashed slices (1/2/4/8/16)
  val L2_SLICE_BASE = 0x1460         // RO per-slice counter block, stride 0x20 (slices 0..3)
  val L2_SLICE_STRIDE = 0x20
  val L2_SLICE_END = 0x14e0
  // Extended 16-slot per-slice counter window (0x1b00..0x1cff), in the free
  // tail after the shared-MMU block. It mirrors the same eight words per slot
  // for every configured slice 0..15 so 8/16-slice builds expose every slice;
  // the older 0x1460 window stays as the slices-0..3 ABI alias.
  val L2_SLICE_EX_BASE = 0x1b00
  val L2_SLICE_EX_STRIDE = 0x20
  val L2_SLICE_EX_END = 0x1d00
  // A3b external-port scheduler / banked-slice evidence window
  // (0x1d00..0x1d27), directly after the extended per-slice window.
  val L2_QOS_BASE = 0x1d00
  val L2_QOS_CTL = 0x1d00            // RW bit0 enable row/priority/age scheduler
  val L2_QOS_GRANTS = 0x1d04         // RO external grants while scheduler active
  val L2_QOS_ROW_HITS = 0x1d08       // RO grants whose row matched the open row
  val L2_QOS_ROW_MISSES = 0x1d0c     // RO grants that opened a new row
  val L2_QOS_AGE_PICKS = 0x1d10      // RO grants decided by oldest-wait age
  val L2_QOS_READ_PICKS = 0x1d14     // RO grants to fill/read transactions
  val L2_QOS_WRITE_PICKS = 0x1d18    // RO grants to writeback/write-through
  val L2_QOS_ATOMIC_PICKS = 0x1d1c   // RO grants to atomic RMWs
  val L2_BANK_PARALLEL_CYCLES = 0x1d20 // RO cycles both banks did work
  val L2_BANK_CONFLICT_CYCLES = 0x1d24 // RO cycles slot action stalled on bank
  val L2_QOS_END = 0x1d28

  // G3.5d opt-in sector-fill MSHR evidence window (0x1d40..0x1d78). It lives
  // in the free tail between the A3b scheduler/bank window and the COPY/FILL
  // window at 0x1e00. Counters are zero when sectorFill is disabled.
  val SECTOR_BASE = 0x1d40
  val SECTOR_CFG = 0x1d40           // RO bit0 sectorFill, [8:1] sectors/line
  val SECTOR_L1_FILLS = 0x1d44      // RO L1D fill requests carrying a sector mask
  val SECTOR_L1_FILL_SECTORS = 0x1d48 // RO sectors requested by L1D fills
  val SECTOR_L1_INSTALLS = 0x1d4c   // RO sectors installed into L1D
  val SECTOR_L1_REPLAYS = 0x1d50    // RO L1D follow-up fills for late sectors
  val SECTOR_L1_PARTIAL_FILLS = 0x1d54 // RO L1D fills requesting < all sectors
  val SECTOR_L2_READS = 0x1d58      // RO L2 read sectors requested
  val SECTOR_L2_HITS = 0x1d5c       // RO L2 read sectors already valid
  val SECTOR_L2_MISSES = 0x1d60     // RO L2 read sectors not valid
  val SECTOR_L2_FILLS = 0x1d64      // RO L2 fill transactions
  val SECTOR_L2_FILL_SECTORS = 0x1d68 // RO L2 fill sectors requested
  val SECTOR_L2_INSTALLS = 0x1d6c   // RO sectors installed into L2
  val SECTOR_L2_PARTIAL_FILLS = 0x1d70 // RO L2 fills requesting < all sectors
  val SECTOR_L2_PARTIAL_INSTALLS = 0x1d74 // RO L2 fills installing < all sectors
  val SECTOR_L2_UPGRADES = 0x1d78   // RO L2 partial-line upgrades in place
  val SECTOR_L2_MASK_MERGES = 0x1d7c // RO L2 MSHR merges that widened the mask
  val SECTOR_END = 0x1d80



  // G4.4 bounded two-stage translation window (0x1d80..0x1def), in the free
  // gap between SECTOR_END and the COPY/FILL window at 0x1e00. It exposes
  // the graphics-path two-stage unit's capability, control, sticky fault
  // (including stage attribution and intermediate GPA) and counters. All
  // counters/faults read zero when stage 2 is disabled; the capability word
  // reports zero in builds without the per-engine two-stage path. See
  // docs/mmu-integration.md §9.
  val TS_MMU_BASE = 0x1d80
  val TS_MMU_CAP = 0x1d80            // RO capability/version word
  val TS_MMU_CTL = 0x1d84            // RW bit0: enable stage 2; bit1: nested
                                     //    stage-1 PTE GPA->HPA walk (needs bit0)
  val TS_MMU_S2_SATP_LO = 0x1d88     // RW stage-2 satp[31:0]
  val TS_MMU_S2_SATP_HI = 0x1d8c     // RW stage-2 satp[63:32]
  val TS_MMU_FLUSH = 0x1d90          // W1P bit0: flush both stages
  val TS_MMU_FLUSH_ASID = 0x1d94     // W: flush both stages for ASID wdata[8:0]
  val TS_MMU_STATUS = 0x1d98         // RO [0] enabled, [1] s2 config ok,
                                     //    [2] busy, [3] path available,
                                     //    [4] nested walk active
  val TS_MMU_REQUESTS = 0x1d9c       // RO accepted translated requests
  val TS_MMU_STAGE1_TLB_HITS = 0x1da0
  val TS_MMU_STAGE1_TLB_MISSES = 0x1da4
  val TS_MMU_STAGE2_TLB_HITS = 0x1da8
  val TS_MMU_STAGE2_TLB_MISSES = 0x1dac
  val TS_MMU_STAGE1_WALKS = 0x1db0
  val TS_MMU_STAGE2_WALKS = 0x1db4
  val TS_MMU_WALK_LINES = 0x1db8
  val TS_MMU_TRANSLATIONS = 0x1dbc    // RO completed VA->GPA->HPA translations
  val TS_MMU_STAGE1_FAULTS = 0x1dc0
  val TS_MMU_STAGE2_FAULTS = 0x1dc4
  val TS_MMU_REJECTS = 0x1dc8         // RO stage-2 config/range/nested rejections
  val TS_MMU_LAST_FAULT_INFO = 0x1dcc // RO [7:0] code, [8] valid, [9] write,
                                      //    [10] exec, [12:11] stage
  val TS_MMU_LAST_FAULT_VA_LO = 0x1dd0
  val TS_MMU_LAST_FAULT_VA_HI = 0x1dd4
  val TS_MMU_LAST_FAULT_GPA_LO = 0x1dd8
  val TS_MMU_LAST_FAULT_GPA_HI = 0x1ddc
  val TS_MMU_LAST_FAULT_TAGS = 0x1de0 // RO [8:0] ASID, [16:9] VMID,
                                      //    [21:17] context, [23:22] engine,
                                      //    [25:24] stage
  val TS_MMU_FAULT_CLEAR = 0x1de4     // W1P bit0: clear sticky fault valid
  val TS_MMU_FLUSH_COUNT = 0x1de8
  val TS_MMU_FLUSH_ASID_COUNT = 0x1dec
  val TS_MMU_END = 0x1df0
  val TS_MMU_CAP_VALUE = 0x27193f
  // G6.5j opt-in wide ROP profile evidence window (0x1ed8..0x1efc), in the
  // free tail after the shared-L1T aggregate window and before the graphics-VM
  // window at 0x1f00. `ROP_WIDE_CFG` is RO geometry/capability; `ROP_WIDE_CTL` selects
  // the job profile (bits[1:0]: 0 serial default, 1 wide dual-lane profile;
  // 2/3 reserved and rejected by the ROP with fault 3). Counters are per-job
  // (cleared at each ROP start) and are zero for mode 0.
  val ROP_WIDE_BASE = 0x1ed8
  val ROP_WIDE_CFG = 0x1ed8        // RO bit0 supported, [3:1] lanes, [7:4] ver,
                                   //    [15:8] max frags per pair
  val ROP_WIDE_CTL = 0x1edc        // RW [1:0] profile mode
  val ROP_WIDE_JOBS = 0x1ee0       // RO jobs that ran with wide mode enabled
  val ROP_WIDE_FAST_JOBS = 0x1ee4  // RO jobs that completed >=1 dual-lane pair
  val ROP_WIDE_PAIRS = 0x1ee8      // RO fragment pairs processed dual-lane
  val ROP_WIDE_FAST_FRAGS = 0x1eec // RO fragments processed dual-lane (2*pairs)
  val ROP_WIDE_FALLBACK_FRAGS = 0x1ef0 // RO fragments completed by serial path
  val ROP_WIDE_HAZARD_PAIRS = 0x1ef4   // RO pairs with a shared line/pixel hazard
  val ROP_WIDE_COLLISIONS = 0x1ef8 // RO pairs whose lanes hit the same pixel
  val ROP_WIDE_COLOR_SKIPS = 0x1efc // RO colour RMWs skipped by a zero mask
  val ROP_WIDE_END = 0x1f00
  // G6.5j continuation: opt-in 4-lane quad normal-fragment group control and
  // evidence window in the reserved free tail (0x20e0..0x20ff). `ROP_WIDE2_CFG`
  // is RO geometry/capability; `ROP_WIDE2_CTL` bits[1:0] select the group path
  // (0 legacy 2-lane pair, 1 4-lane quad; 2/3 reserved and fault 3 when wide
  // mode 1 is selected). Counters are per-job and zero for mode 0 or pair mode.
  val ROP_WIDE2_BASE = 0x20e0
  val ROP_WIDE2_CFG = 0x20e0       // RO bit0 quad supported, [3:1] lanes=4,
                                   //    [7:4] ver=1, [15:8] max frags/group=4
  val ROP_WIDE2_CTL = 0x20e4       // RW [1:0] group mode (0 pair, 1 quad)
  val ROP_WIDE2_FAST_JOBS = 0x20e8 // RO jobs completing >=1 quad
  val ROP_WIDE2_QUADS = 0x20ec     // RO 4-lane groups processed
  val ROP_WIDE2_FAST_FRAGS = 0x20f0 // RO fragments processed in groups (4*quads)
  val ROP_WIDE2_FALLBACK_FRAGS = 0x20f4 // RO quad-mode fragments on serial path
  val ROP_WIDE2_HAZARD_QUADS = 0x20f8 // RO quads with a shared line/pixel hazard
  val ROP_WIDE2_COLLISIONS = 0x20fc // RO quads with a same-pixel lane pair
  val ROP_WIDE2_END = 0x2100
  // G6.5j.3 opt-in wide early-Z pairing window in the assigned free
  // reservation 0x2660..0x26bf. `ROP_WIDE3_CFG` is RO geometry/capability;
  // `ROP_WIDE3_CTL` bits[1:0] select 0 serial fallback, 1 2-lane pair,
  // 2 4-lane quad, 3 reserved (fault 3 while wideMode 1 is selected). The
  // eight per-job counters are reset at each ROP_START and read zero unless
  // the wide early-Z selector is active; 1x non-Hi-Z early-Z jobs run wide,
  // other jobs and tails stay on the exact serial path and count fallback.
  val ROP_WIDE3_BASE = 0x2660
  val ROP_WIDE3_CFG = 0x2660        // RO bit0 supported, [3:1] lanes=4|1,
                                   //    [7:4] ver=1, [15:8] max frags/group=4
  val ROP_WIDE3_CTL = 0x2664       // RW [1:0] early-Z group mode
  val ROP_WIDE3_JOBS = 0x2668      // RO jobs ran with wide early-Z selected
  val ROP_WIDE3_FAST_JOBS = 0x266c // RO jobs completing >=1 wide early-Z group
  val ROP_WIDE3_GROUPS = 0x2670    // RO 2/4-lane early-Z groups tested
  val ROP_WIDE3_FAST_FRAGS = 0x2674 // RO fragments tested in wide groups
  val ROP_WIDE3_PASSED_FRAGS = 0x2678 // RO fragments passing in wide groups
  val ROP_WIDE3_FALLBACK_FRAGS = 0x267c // RO fragments completed on serial path
  val ROP_WIDE3_HAZARD_GROUPS = 0x2680 // RO groups sharing a line/pixel
  val ROP_WIDE3_COLLISIONS = 0x2684 // RO groups with a same-pixel lane pair
  val ROP_WIDE3_END = 0x2688
  // G6.5j.4a/4c opt-in wide MSAA grouping window in the reserved free range
  // 0x2720..0x277f (disjoint from A2H_MV_END 0x2720 and G74_BASE 0x2780).
  // `ROP_WIDE4_CFG` is RO geometry/capability; `ROP_WIDE4_CTL` bits[1:0]
  // select 0 serial fallback, 1 2-lane pair, 2 4-lane quad, 3 reserved for
  // 4x MSAA early-Z/Hi-Z jobs, and bits[3:2] select the same modes for
  // in-bounds 8x MSAA single-target normal fragment jobs (bits[31:4]
  // reserved; mode 3/reserved/conflicting selectors fault 3 while wideMode 1
  // is selected and all selectors are ignored in wide mode 0). Counters are
  // per-job, reset at each ROP start, and read zero on a default build.
  // 4x early-Z jobs and 8x normal jobs share the wide4 evidence counters
  // (jobs/fast-jobs/groups/fast-fragments/passed/rejected/fallback/hazards/
  // collisions; HIZ_SKIPS stays 0 for the normal path). Ineligible jobs keep
  // exact serial execution with fallback fragment evidence.
  val ROP_WIDE4_BASE = 0x2720
  val ROP_WIDE4_CFG = 0x2720        // RO bit0 supported, [3:1] lanes=4|1,
                                   //    [7:4] ver=1, [15:8] max frags/group=4
  val ROP_WIDE4_CTL = 0x2724       // RW [1:0] 4x early-Z, [3:2] 8x normal
  val ROP_WIDE4_JOBS = 0x2728      // RO jobs ran with wide4 selected
  val ROP_WIDE4_FAST_JOBS = 0x272c // RO jobs completing >=1 wide4 group
  val ROP_WIDE4_GROUPS = 0x2730    // RO 2/4-lane 4x MSAA early-Z groups
  val ROP_WIDE4_FAST_FRAGS = 0x2734 // RO fragments processed in wide4 groups
  val ROP_WIDE4_PASSED_FRAGS = 0x2738 // RO fragments surviving in wide groups
  val ROP_WIDE4_REJECTED_FRAGS = 0x273c // RO fragments rejected in wide groups
  val ROP_WIDE4_FALLBACK_FRAGS = 0x2740 // RO fragments completed on serial path
  val ROP_WIDE4_HAZARD_GROUPS = 0x2744 // RO groups sharing a line/pixel
  val ROP_WIDE4_COLLISIONS = 0x2748 // RO groups with a same-pixel lane pair
  val ROP_WIDE4_HIZ_SKIPS = 0x274c // RO wide-group fragments skipped by Hi-Z
  val ROP_WIDE4_END = 0x2750
  // G6.5j.4b opt-in bounded per-fragment atomic colour RMW window in the
  // assigned `0x2540..0x259f` reservation (disjoint from every existing
  // window; 22 registers 0x2540..0x258c, END at 0x2590). `ROP_ATOM_CFG` is
  // RO capability: bit0 supported, [3:1] format mask, [7:4] version=1,
  // [15:8] max fragments/group=4, [23:16] op mask low 8 bits (all 8 ops).
  // `ROP_ATOM_CTL` bits[1:0] select 0 off/serial default, 1 atomic RMW, 2/3
  // reserved (fault 3); upper bits are reserved and fault 3 when mode != 0.
  // `ROP_ATOM_OP` selects format bits[2:0] (0 RGBA8_UINT, 1 R32_UINT,
  // 2 R16_UINT, 3 R32_SINT, 4 R16_SINT, 5 bounded RGBA16F EXCH/CAS; 6/7
  // reserved) and op bits[7:4] (0 ADD, 1 MIN, 2 MAX, 3 AND, 4 OR, 5 XOR,
  // 6 EXCH, 7 CAS; 8..15 reserved); bit3 and [31:8] are reserved. All atom
  // counters are per-job, reset at each ROP start and read zero on a default
  // build or mode 0.
  val ROP_ATOM_BASE = 0x2540
  val ROP_ATOM_CFG = 0x2540          // RO capability/geometry
  val ROP_ATOM_CTL = 0x2544          // RW [1:0] mode, reserved bits fault 3
  val ROP_ATOM_OP = 0x2548           // RW [1:0] format, [7:4] op, reserved
  val ROP_ATOM_JOBS = 0x254c         // RO jobs with atomic mode selected
  val ROP_ATOM_FAST_JOBS = 0x2550    // RO jobs completing >=1 group
  val ROP_ATOM_GROUPS = 0x2554       // RO 4-fragment atomic groups
  val ROP_ATOM_FAST_FRAGS = 0x2558   // RO fragments in groups (4*groups)
  val ROP_ATOM_SERIAL_FRAGS = 0x255c // RO fragments on strict serial atomic path
  val ROP_ATOM_FALLBACK_JOBS = 0x2560 // RO mode-1 ineligible fallback jobs
  val ROP_ATOM_FALLBACK_FRAGS = 0x2564 // RO declared fallback fragments
  val ROP_ATOM_LINE_LOADS = 0x2568   // RO unique colour-line loads
  val ROP_ATOM_LINE_HITS = 0x256c    // RO same-line reuse hits within groups
  val ROP_ATOM_LINE_WRITES = 0x2570  // RO colour-line writebacks
  val ROP_ATOM_HAZARD_GROUPS = 0x2574 // RO groups sharing a line or pixel
  val ROP_ATOM_COLLISIONS = 0x2578   // RO groups with a same-pixel lane pair
  val ROP_ATOM_UPDATES = 0x257c      // RO RMW updates with nonzero mask
  val ROP_ATOM_MASK_SKIPS = 0x2580   // RO zero-mask RMW skips
  val ROP_ATOM_CAS_OK = 0x2584       // RO CAS compares matching
  val ROP_ATOM_CAS_FAIL = 0x2588     // RO CAS compares mismatching
  val ROP_ATOM_REJECTS = 0x258c      // RO invalid/reserved atom rejects (0/1)
  val ROP_ATOM_END = 0x2590
  // Batch 13 G6 full-width ROP breadth window in the assigned disjoint
  // `0x2a00..0x2a3f` free range (16 registers, END 0x2a40; disjoint from all
  // earlier windows and from the next batch-13 reservation at 0x2a40).
  // Gated by the opt-in AURORA_ROP_WIDE profile: default builds read zero and
  // ignore writes. CFG bit0 supported, [7:4] max lanes=8, [11:8] version=1,
  // [23:16] feature mask; CTL bit0 ext blend, bit1 stencil shadow, bit2
  // partial attachment, bit3 alias check, bits[5:4] oct-lane selector;
  // BLEND0..3 per-target extended blend config; CONST RGBA8 constant;
  // PARTIAL row-band rect; RESOLVE sample mask/skip-zero; seven per-job
  // counters.
  val ROP_FULL_BASE = 0x2a00
  val ROP_FULL_CFG = 0x2a00
  val ROP_FULL_CTL = 0x2a04
  val ROP_FULL_BLEND0 = 0x2a08
  val ROP_FULL_BLEND1 = 0x2a0c
  val ROP_FULL_BLEND2 = 0x2a10
  val ROP_FULL_BLEND3 = 0x2a14
  val ROP_FULL_CONST = 0x2a18
  val ROP_FULL_PARTIAL = 0x2a1c
  val ROP_FULL_RESOLVE = 0x2a20
  val ROP_FULL_JOBS = 0x2a24
  val ROP_FULL_GROUPS = 0x2a28
  val ROP_FULL_FAST_FRAGS = 0x2a2c
  val ROP_FULL_FALLBACK_FRAGS = 0x2a30
  val ROP_FULL_HAZARDS = 0x2a34
  val ROP_FULL_COLLISIONS = 0x2a38
  val ROP_FULL_REJECTS = 0x2a3c
  val ROP_FULL_END = 0x2a40
  // Default-profile extended ROP blend/logic/dual-source window in the
  // disjoint free 0x2900..0x291f range (8 words, END 0x2920; disjoint from
  // ATSPRI ending 0x2900, MEMHINT/L0I/ROP windows and CQ at 0x2b40).
  // CFG reports capability: bit0 supported, [7:4] max colour targets=4,
  // [11:8] version=1, [23:16] feature mask=0xff. CTL bit0 enables the
  // extended per-target words; reserved CTL bits fault 3 at the next ROP
  // start. CONST0/1 carry 16-bit R G and B A constant channels (UNORM);
  // BLEND0..3 carry the 32-bit per-target word:
  //   bit31 marker, bit30 logic enable, [29:26] logic op, [25:23] alpha op,
  //   [22:20] colour op, [19:15] dst alpha factor, [14:10] src alpha factor,
  //   [9:5] dst colour factor, [4:0] src colour factor.
  val ROP_BLEND_BASE = 0x2900
  val ROP_BLEND_CFG = 0x2900
  val ROP_BLEND_CTL = 0x2904
  val ROP_BLEND_CONST0 = 0x2908
  val ROP_BLEND_CONST1 = 0x290c
  val ROP_BLEND0 = 0x2910
  val ROP_BLEND1 = 0x2914
  val ROP_BLEND2 = 0x2918
  val ROP_BLEND3 = 0x291c
  val ROP_BLEND_END = 0x2920
  // G3.2/G3.1b opt-in banked vector RF / operand-collector evidence and
  // control window (0x20a0..0x20d4), in the free tail between the sector-fill
  // window and the COPY/FILL window. `RF_CFG` reports configured banks /
  // collector entries and the runtime enable, `RF_CTL.bit0` is the runtime
  // collector enable (reset 1 when collector entries are configured, 0 on the
  // default build) and bit1 is W1P clear evidence. Counters are zero on the
  // default unbanked configuration. See docs/perf.md §3.20.
  val RF_BASE = 0x20a0
  val RF_CFG = 0x20a0              // RO [3:0] banks, [7:4] collector entries,
                                   //    bit8 collector enabled
  val RF_CTL = 0x20a4              // RW bit0 collector enable, bit1 W1P clear
  val RF_READS = 0x20a8            // RO vector bank role reads collected
  val RF_UNIFORM_READS = 0x20ac    // RO uniform-file/R0 role reads collected
  val RF_BANK_CONFLICTS = 0x20b0   // RO extra same-bank role reads awaiting replay
  val RF_CONFLICT_CYCLES = 0x20b4  // RO collector cycles with a bank conflict
  val RF_COLLECT_CYCLES = 0x20b8   // RO total collector read-schedule cycles
  val RF_COLLECTOR_ENTERED = 0x20bc // RO instructions captured into collector
  val RF_COLLECTOR_ISSUED = 0x20c0 // RO instructions issued from collector
  val RF_COLLECTOR_BYPASS = 0x20c4 // RO instructions fetched on legacy path
  val RF_COLLECTOR_STALLS = 0x20c8 // RO ready-warp cycles waiting for collector
  val RF_COLLECTOR_DISCARDS = 0x20cc // RO stale collector entries discarded
  val RF_BANKED_WRITES = 0x20d0    // RO 64-bit pairs committed in one cycle
  val RF_LAST_INFO = 0x20d4        // RO [8:0] last needed mask, [12:9] cycles,
                                   //    [20:13] conflicts, [24:21] warp, bit25 valid
  val RF_END = 0x20d8

  // A3.2 opt-in scalar/uniform datapath and scalar export-bus evidence window
  // (0x2480..0x24dc), inside the disjoint 0x2480..0x24df reservation. All
  // words read zero when the scalar export profile is not built; writes are
  // ignored in that build. In the opt-in build `SCALAR_CAP`/`SCALAR_CFG`
  // report capability/geometry, `SCALAR_CTL` validates enable/mode/clear,
  // and the remaining words expose exact per-CU scalar datapath counters plus
  // the bounded 16-record export ring (select a slot with `SCALAR_REC_SEL`,
  // read `SCALAR_REC_META`/`SCALAR_REC_VALUE`, consume FIFO head with
  // `SCALAR_POP`). Unsupported CTL modes and malformed writes reject loudly
  // with sticky fault status, fault count, last-fault code and last-rejected
  // word. See docs/perf.md §3.23 and tests/run_scalar_export_sim.py.
  val SCALAR_BASE = 0x2480
  val SCALAR_CAP = 0x2480          // RO [7:0] version=1, [15:8] depth=16,
                                   //    [23:16] record words=2, [31:24] CUs
  val SCALAR_CFG = 0x2484          // RO bit0 profile built, [15:8] uniform regs,
                                   //    [23:16] scalar ALU ops, [31:24] CUs
  val SCALAR_CTL = 0x2488          // RW bit0 enable, [2:1] mode (0 scalar,
                                   //    1..3 rejected), bit3 W1P clear ring/
                                   //    counters/faults; [31:4] reserved
  val SCALAR_STATUS = 0x248c       // RO bit0 enable, [2:1] mode, bit3 sticky
                                   //    host fault, bit4 ring empty, bit5 full,
                                   //    [15:8] occupancy
  val SCALAR_ACCEPTED = 0x2490     // RO records accepted into export ring
  val SCALAR_POPPED = 0x2494       // RO records popped/consumed by host
  val SCALAR_OCCUPANCY = 0x2498    // RO current ring occupancy (0..16)
  val SCALAR_STALLS = 0x249c       // RO export-request backpressure CU-cycles
  val SCALAR_REJECTS = 0x24a0      // RO export-bus request rejects (invalid mode)
  val SCALAR_FAULTS = 0x24a4       // RO rejected host window writes
  val SCALAR_LAST_FAULT = 0x24a8   // RO [7:0] last host fault code (1 CTL,
                                   //    2 REC_SEL, 3 POP), bit8 sticky
  val SCALAR_LAST_REJECT = 0x24ac  // RO raw last rejected host word
  val SCALAR_INSTS = 0x24b0        // RO scalar uniform ALU instructions (all CUs)
  val SCALAR_READS = 0x24b4        // RO scalar ALU uniform register reads (all CUs)
  val SCALAR_EXPORTS = 0x24b8      // RO accepted scalar export instructions
  val SCALAR_EXPORT_STALLS = 0x24bc // RO UEXP stall cycles waiting for bus
  val SCALAR_INST_REJECTS = 0x24c0 // RO malformed/disabled scalar/export faults
  val SCALAR_LAST_INFO = 0x24c4    // RO [31] valid, [30:27] warp, [26:25] kind
                                   //    (0 alu,1 export,2 reject), [24:20] op,
                                   //    [19:16] aux, [15:0] data/tag
  val SCALAR_HEAD = 0x24c8         // RO export ring head index
  val SCALAR_TAIL = 0x24cc         // RO export ring tail index
  val SCALAR_REC_SEL = 0x24d0      // RW 0..15 host record slot selector
  val SCALAR_REC_META = 0x24d4     // RO selected slot meta {seq,cu,warp,tag}
  val SCALAR_REC_VALUE = 0x24d8    // RO selected slot exported word
  val SCALAR_POP = 0x24dc          // W1P bit0 pop ring head
  val SCALAR_END = 0x24e0

  // G4.4 continuation opt-in bounded remote/device-TLB invalidation protocol
  // window (0x2100..0x215f), directly after the RF window. It exposes the
  // capability/control/doorbell/queue/status/completion/timeout/fault/counters
  // and IRQ state of `TlbInvalidation`. In the default build
  // (`tlbInvalidation=false`) every word reads zero and writes are ignored;
  // the opt-in `AURORA_TLB_INV=1` build also resets `DTLB_CTL` clear so the
  // runtime path stays pass-through until software enables it. See
  // docs/mmu-integration.md §10.
  val DTLB_BASE = 0x2100
  val DTLB_CAP = 0x2100            // RO capability/geometry word
  val DTLB_CTL = 0x2104            // RW bit0 enable, bit1 hold ack, bit2 IRQ en
  val DTLB_DOORBELL = 0x2108       // W1P bit0 enqueue descriptor
  val DTLB_TAGS = 0x210c           // RW [1:0] scope, [10:2] ASID, [18:11] VMID
  val DTLB_VA_LO = 0x2110          // RW descriptor VA[31:0]
  val DTLB_VA_HI = 0x2114          // RW descriptor VA[63:32]
  val DTLB_RANGE = 0x2118          // RW pages [7:0] (1..64)
  val DTLB_TIMEOUT = 0x211c        // RW [15:0] cycles, [19:16] max retries
  val DTLB_STATUS = 0x2120         // RO [0] en, [1] busy, [2] idle, [3] hold,
                                   //    [4] comp irq, [5] fault irq, [6] irq,
                                   //    [7] retrying
  val DTLB_QUEUE_COUNT = 0x2124    // RO pending descriptors 0..4
  val DTLB_QUEUE_TAIL = 0x2128     // RO next enqueue sequence
  val DTLB_QUEUE_ACK = 0x212c      // RO completed sequence
  val DTLB_COMPLETED = 0x2130      // RO retired descriptors
  val DTLB_FLUSH_ALL = 0x2134      // RO clean global invalidations
  val DTLB_FLUSH_ASID = 0x2138     // RO clean ASID invalidations
  val DTLB_FLUSH_VMID = 0x213c     // RO clean VMID invalidations
  val DTLB_FLUSH_VA = 0x2140       // RO clean VA-range invalidations
  val DTLB_TIMEOUTS = 0x2144       // RO timeout events
  val DTLB_DEFERRALS = 0x2148      // RO active drain/ack wait cycles
  val DTLB_FAULTS = 0x214c         // RO fault events
  val DTLB_LAST_FAULT = 0x2150     // RO code/seq/scope/terminal/attempt
  val DTLB_LAST_COMPLETION = 0x2154 // RO seq/scope/stale/fault/retry/epoch
  val DTLB_EPOCH = 0x2158          // RO current/last epoch, stale, retries
  val DTLB_IRQ = 0x215c            // RW mask [1:0], W1C pending [9:8]
  val DTLB_END = 0x2160
  val DTLB_CAP_VALUE = 0x0140043f

  // A5b/A5c bounded COPY/FILL engine evidence window (0x1e00..0x1e73), in the
  // free tail after the extended L2 slice/QoS windows and before the
  // assembler window at 0x2000. Counters are free-running since block reset;
  // the last-* rows describe the most recent COPY/FILL command/fault and the
  // list-* rows the most recent scatter-gather list attempt. See
  // docs/cp-abi.md §9.11 and docs/perf.md §3.16.
  val COPY_BASE = 0x1e00
  val COPY_STATUS = 0x1e00              // RO: [0] busy, [1] last done,
                                        // [2] last fault, [7:4] last ctx,
                                        // [15:8] last opcode, [23:16] last
                                        // fault code, [25:24] last fault access
  val COPY_CMDS = 0x1e04                // RO COPY/FILL commands started
  val COPY_BYTES_COPIED = 0x1e08        // RO cumulative COPY bytes
  val COPY_BYTES_FILLED = 0x1e0c        // RO cumulative FILL bytes
  val COPY_LINE_READS = 0x1e10          // RO cumulative source line reads
  val COPY_LINE_WRITES = 0x1e14         // RO cumulative destination writes
  val COPY_FAULTS = 0x1e18              // RO cumulative COPY/FILL faults
  val COPY_LAST_OP_CTX = 0x1e1c         // RO [7:0] opcode, [11:8] ctx,
                                        //    [12] fill
  val COPY_LAST_SIZE = 0x1e20           // RO last command length bytes
  val COPY_LAST_SRC_LO = 0x1e24         // RO last source address low
  val COPY_LAST_SRC_HI = 0x1e28         // RO last source address high
  val COPY_LAST_DST_LO = 0x1e2c         // RO last destination address low
  val COPY_LAST_DST_HI = 0x1e30         // RO last destination address high
  val COPY_LAST_PATTERN = 0x1e34        // RO last FILL pattern word
  val COPY_LAST_MODE = 0x1e38           // RO last FILL byte-mode bit
  val COPY_LAST_FAULT = 0x1e3c          // RO [7:0] code, [15:8] opcode,
                                        //    [19:16] ctx, [21:20] access
  val COPY_LAST_FAULT_ADDR_LO = 0x1e40  // RO fault address low
  val COPY_LAST_FAULT_ADDR_HI = 0x1e44  // RO fault address high
  val COPY_LAST_CYCLES = 0x1e48         // RO last command cycles
  val COPY_LAST_BYTES = 0x1e4c          // RO last command bytes moved
  val COPY_LAST_LINES_READ = 0x1e50     // RO last command line reads
  val COPY_LAST_LINES_WRITTEN = 0x1e54  // RO last command line writes
  val COPY_LIST_CMDS = 0x1e58           // RO list-mode commands started
  val COPY_LIST_ENTRIES = 0x1e5c        // RO cumulative list entries completed
  val COPY_LIST_LAST_COUNT = 0x1e60     // RO last list declared entry count
  val COPY_LIST_LAST_HEAD = 0x1e64      // RO last list entries completed
  val COPY_LIST_LAST_TAIL = 0x1e68      // RO last list entries validated
  val COPY_LIST_LAST_STATUS = 0x1e6c    // RO [7:0] state, [15:8] index,
                                        //    [23:16] fault code, [31:24] zero
  val COPY_LIST_LAST_BYTES = 0x1e70     // RO last list bytes completed
  val COPY_END = 0x1e74

  // G6.6q opt-in shared L1T texture cache window (0x1e80..0x1ed7 aggregate
  // evidence + 0x1f40..0x1f7f per-requester counters), in the free tail after
  // the COPY/FILL window and before the graphics-VM window at 0x1f00.  The
  // aggregate block mirrors the shared cache counters; `L1T_SHARED_CTL` is
  // W1P bit0 global invalidate and reads back [0] enabled + [7:4] requesters.
  // Per-requester slots are four words (reqs/hits/misses/merges) at
  // `L1T_SHARED_PORT_BASE + port * L1T_SHARED_PORT_STRIDE` for ports 0..3.
  val L1T_SHARED_BASE = 0x1e80
  val L1T_SHARED_CTL = 0x1e80
  val L1T_SHARED_CAPACITY = 0x1e84
  val L1T_SHARED_SETS = 0x1e88
  val L1T_SHARED_WAYS = 0x1e8c
  val L1T_SHARED_MSHRS = 0x1e90
  val L1T_SHARED_REQS = 0x1e94
  val L1T_SHARED_HITS = 0x1e98
  val L1T_SHARED_MISSES = 0x1e9c
  val L1T_SHARED_MERGES = 0x1ea0
  val L1T_SHARED_MSHR_FULL = 0x1ea4
  val L1T_SHARED_FILLS = 0x1ea8
  val L1T_SHARED_EVICTIONS = 0x1eac
  val L1T_SHARED_MEM_REQS = 0x1eb0
  val L1T_SHARED_MEM_BYTES = 0x1eb4
  val L1T_SHARED_INVALIDATIONS = 0x1eb8
  val L1T_SHARED_LINE_INVALIDATIONS = 0x1ebc
  val L1T_SHARED_HOST_INVALIDATIONS = 0x1ec0
  val L1T_SHARED_WRITE_INVALIDATIONS = 0x1ec4
  val L1T_SHARED_INVALIDATED_LINES = 0x1ec8
  val L1T_SHARED_HIT_UNDER_MISS = 0x1ecc
  val L1T_SHARED_ARB_STALL_CYCLES = 0x1ed0
  val L1T_SHARED_RESP_STALL_CYCLES = 0x1ed4
  val L1T_SHARED_END = 0x1ed8
  val L1T_SHARED_PORT_BASE = 0x1f40
  val L1T_SHARED_PORT_STRIDE = 0x10
  val L1T_SHARED_PORT_REQS = 0x1f40
  val L1T_SHARED_PORT_HITS = 0x1f44
  val L1T_SHARED_PORT_MISSES = 0x1f48
  val L1T_SHARED_PORT_MERGES = 0x1f4c
  val L1T_SHARED_PORT_END = 0x1f80

  // G6.6s opt-in bounded multi-slice texture requester evidence window
  // (0x2160..0x21bf, in the reserved free range; disjoint from ATS
  // 0x2100..0x215f, RF 0x20a0..0x20d4, MEMCTL 0x19b0..0x19ff, TS_MMU
  // 0x1d80..0x1def and ROP_WIDE 0x1ed8..0x1efc). Reads return zero when the
  // opt-in profile is not elaborated. CTL bit0 = enabled, [7:4] slices/CU,
  // [15:12] CU count. Per-slice slots are four words (reqs/resps/texels/
  // faults) at base + slice*0x10 for slice ids 0..3.
  val TMU_SLICE_BASE = 0x2160
  val TMU_SLICE_CTL = 0x2160
  val TMU_SLICE_SLICES = 0x2164
  val TMU_SLICE_CUS = 0x2168
  val TMU_SLICE_REQS = 0x216c
  val TMU_SLICE_RESPS = 0x2170
  val TMU_SLICE_TEXELS = 0x2174
  val TMU_SLICE_FAULTS = 0x2178
  val TMU_SLICE_STALLS = 0x217c
  val TMU_SLICE_PORT_BASE = 0x2180
  val TMU_SLICE_PORT_STRIDE = 0x10
  val TMU_SLICE_PORT_REQS = 0x2180
  val TMU_SLICE_PORT_RESPS = 0x2184
  val TMU_SLICE_PORT_TEXELS = 0x2188
  val TMU_SLICE_PORT_FAULTS = 0x218c
  val TMU_SLICE_END = 0x21c0

  // G6.9g/rptmux physical 4-TMU/SM arbitration/contention evidence window
  // (0x2a40..0x2a7f, 16 words; disjoint from ROP_FULL 0x2a00..0x2a3c and
  // VAIOMMU 0x2a80..0x2abc). Read-only; reads return zero when physicalTmus
  // is not > 1. CAP/CTL: [0] enabled, [7:4] physical TMUs per CU, [15:12] CU
  // count. 0x2a44 grant cycles, 0x2a48 contention cycles, 0x2a4c starvation
  // cycles, 0x2a50 max wait age; 0x2a54..0x2a60 per-TMU grants and
  // 0x2a64..0x2a70 per-TMU wait cycles (stable words 0x2a74..0x2a7c read 0).
  val TMU_ARB_BASE = 0x2a40
  val TMU_ARB_CTL = 0x2a40
  val TMU_ARB_GRANT_CYCLES = 0x2a44
  val TMU_ARB_CONTENTION_CYCLES = 0x2a48
  val TMU_ARB_STARVATION_CYCLES = 0x2a4c
  val TMU_ARB_MAX_WAIT_AGE = 0x2a50
  val TMU_ARB_GRANTS_BASE = 0x2a54
  val TMU_ARB_GRANTS_STRIDE = 0x4
  val TMU_ARB_GRANTS_END = 0x2a64
  val TMU_ARB_WAITS_BASE = 0x2a64
  val TMU_ARB_WAITS_STRIDE = 0x4
  val TMU_ARB_WAITS_END = 0x2a74
  val TMU_ARB_END = 0x2a80

  // G6.6q.3 opt-in shared read-only L0 texture line-cache evidence window
  // (0x2600..0x265f, assigned free reservation; disjoint from TMU_SLICE,
  // L1T_SHARED, L2X, SCALAR, A2H and every earlier window). Reads return zero
  // when the opt-in L0 hierarchy is not elaborated. `L0T_SHARED_CTL` is W1P
  // bit0 (invalidate L0 lines only), reading back [0] enabled + [7:4]
  // requester ports. Geometry mirrors the shared L0 configuration; the
  // remaining words are aggregate evidence.
  val L0T_SHARED_BASE = 0x2600
  val L0T_SHARED_CTL = 0x2600
  val L0T_SHARED_CAPACITY = 0x2604
  val L0T_SHARED_SETS = 0x2608
  val L0T_SHARED_WAYS = 0x260c
  val L0T_SHARED_MSHRS = 0x2610
  val L0T_SHARED_REQS = 0x2614
  val L0T_SHARED_HITS = 0x2618
  val L0T_SHARED_MISSES = 0x261c
  val L0T_SHARED_MERGES = 0x2620
  val L0T_SHARED_MSHR_FULL = 0x2624
  val L0T_SHARED_FILLS = 0x2628
  val L0T_SHARED_EVICTIONS = 0x262c
  val L0T_SHARED_L1_REQS = 0x2630
  val L0T_SHARED_L1_BYTES = 0x2634
  val L0T_SHARED_INVALIDATIONS = 0x2638
  val L0T_SHARED_LINE_INVALIDATIONS = 0x263c
  val L0T_SHARED_HOST_INVALIDATIONS = 0x2640
  val L0T_SHARED_WRITE_INVALIDATIONS = 0x2644
  val L0T_SHARED_INVALIDATED_LINES = 0x2648
  val L0T_SHARED_FILL_POISONED = 0x264c
  val L0T_SHARED_HIT_UNDER_MISS = 0x2650
  val L0T_SHARED_RESP_STALL_CYCLES = 0x2654
  val L0T_SHARED_L1_STALL_CYCLES = 0x2658
  val L0T_SHARED_ARB_STALL_CYCLES = 0x265c
  val L0T_SHARED_END = 0x2660

  // G6.6q.4a opt-in shared read-only L0 instruction-line cache evidence
  // window (0x2840..0x289f, assigned free reservation; disjoint from DMAQ
  // ending at 0x2840, MEMHINT at 0x28a0 and every earlier window). Reads
  // return zero when the opt-in L0I cache is not elaborated.
  // `L0I_SHARED_CTL` is W1P bit0 (L0I-only invalidate), bit1 (global
  // invalidate) and, in the G6.6q.4c private-L1I hierarchy profile, bit2
  // (private-L1I-only invalidate); reading back [0] enabled, [7:4] requester
  // ports and [8] hierarchy-enabled. Geometry mirrors the shared L0I
  // configuration; remaining words are aggregate instruction-line evidence.
  val L0I_SHARED_BASE = 0x2840
  val L0I_SHARED_CTL = 0x2840
  val L0I_SHARED_CAPACITY = 0x2844
  val L0I_SHARED_SETS = 0x2848
  val L0I_SHARED_WAYS = 0x284c
  val L0I_SHARED_MSHRS = 0x2850
  val L0I_SHARED_REQS = 0x2854
  val L0I_SHARED_HITS = 0x2858
  val L0I_SHARED_MISSES = 0x285c
  val L0I_SHARED_MERGES = 0x2860
  val L0I_SHARED_MSHR_FULL = 0x2864
  val L0I_SHARED_FILLS = 0x2868
  val L0I_SHARED_EVICTIONS = 0x286c
  val L0I_SHARED_DOWN_REQS = 0x2870
  val L0I_SHARED_DOWN_BYTES = 0x2874
  val L0I_SHARED_INVALIDATIONS = 0x2878
  val L0I_SHARED_LINE_INVALIDATIONS = 0x287c
  val L0I_SHARED_HOST_INVALIDATIONS = 0x2880
  val L0I_SHARED_WRITE_INVALIDATIONS = 0x2884
  val L0I_SHARED_INVALIDATED_LINES = 0x2888
  val L0I_SHARED_FILL_POISONED = 0x288c
  val L0I_SHARED_HIT_UNDER_MISS = 0x2890
  val L0I_SHARED_RESP_STALL_CYCLES = 0x2894
  val L0I_SHARED_DOWN_STALL_CYCLES = 0x2898
  val L0I_SHARED_ARB_STALL_CYCLES = 0x289c
  val L0I_SHARED_END = 0x28a0

  // Graphics virtual-memory translation evidence (0x1f00..0x1f37), in the
  // free tail after the COPY/FILL window and before the assembler window at
  // 0x2000. Covers the rasterizer, ROP and primitive-assembler memory ports.
  // `GFX_VM_LAST_FAULT_CODE` packs bit8 valid, [7:0] detailed walker code (or
  // 9 = unsupported graphics request attribute), bit9 write access, [11:10]
  // engine (0 rasterizer, 1 ROP, 2 assembler) and [19:12] CP context.
  // `GFX_VM_LAST_FAULT_TAGS` mirrors the shared-MMU tag layout.
  val GFX_VM_BASE = 0x1f00
  val GFX_VM_REQUESTS = 0x1f00          // RO graphics line requests translated
  val GFX_VM_TLB_HITS = 0x1f04          // RO graphics TLB hits
  val GFX_VM_TLB_MISSES = 0x1f08        // RO graphics TLB misses (walk starts)
  val GFX_VM_WALKS = 0x1f0c             // RO graphics page walks started
  val GFX_VM_WALK_LINES = 0x1f10        // RO graphics page-table line reads
  val GFX_VM_FAULTS = 0x1f14            // RO graphics translation faults
  val GFX_VM_FLUSH_ASID_COUNT = 0x1f18  // RO graphics flush-by-ASID pulses
  val GFX_VM_FLUSH_ALL_COUNT = 0x1f1c   // RO graphics flush-all pulses
  val GFX_VM_LAST_FAULT_CODE = 0x1f20   // RO bit8 valid, [7:0] code, bit9 write,
                                        //    [11:10] engine, [19:12] context
  val GFX_VM_LAST_FAULT_ADDR_LO = 0x1f24 // RO faulting virtual address [31:0]
  val GFX_VM_LAST_FAULT_ADDR_HI = 0x1f28 // RO faulting virtual address [63:32]
  val GFX_VM_LAST_FAULT_TAGS = 0x1f2c   // RO [8:0] ASID, [16:9] VMID,
                                        //    [21:17] context, [23:22] engine
  val GFX_VM_FAULT_CLEAR = 0x1f30       // W1P bit0: clear the sticky fault valid
  val GFX_VM_SHARED_FAULT_COUNT = 0x1f34 // RO shared-hierarchy graphics faults
  val GFX_VM_END = 0x1f38

  // G7 per-context command-processor window (0x1350..0x13ac). The legacy CP
  // window at 0x0180 always addresses context 0; this bank selects any
  // hardware context with CP_CTX_SEL. The context index is a small bit field,
  // so an out-of-range write is ignored and reads return a zero/neutral
  // value. See docs/cp-abi.md §9.4.
  val CP_CTX_SEL = 0x1350        // RW: selected context index (0..cpContexts-1)
  val CP_CTX_ENABLE = 0x1354     // RW: bit0 enable of the selected context
  val CP_CTX_BASE_LO = 0x1358    // RW: ring base [31:0]
  val CP_CTX_BASE_HI = 0x135c    // RW: ring base [39:32]
  val CP_CTX_SIZE = 0x1360       // RW: ring size in bytes
  val CP_CTX_TAIL = 0x1364       // RW: doorbell / producer byte offset
  val CP_CTX_HEAD = 0x1368       // RO: consumer byte offset
  val CP_CTX_FENCE_SEQ_LO = 0x136c // RW: host fence sequence, low 32 bits
  val CP_CTX_FENCE_SEQ_HI = 0x1370 // RW: host fence sequence, high 32 bits
  val CP_CTX_FENCE_ACK_LO = 0x1374 // RO: completed fence, low 32 bits
  val CP_CTX_FENCE_ACK_HI = 0x1378 // RO: completed fence, high 32 bits
  val CP_CTX_IRQ_STATUS = 0x137c // RO: bit0 done, bit1 fault, bit2 fence
  val CP_CTX_IRQ_MASK = 0x1380   // RW: per-bit interrupt mask
  val CP_CTX_FAULT = 0x1384      // RO: 8-bit fault code
  val CP_CTX_STATUS = 0x1388     // RO: bit0 busy, bit1 fault, bit2 enable, bit3 pending
  val CP_CTX_CLEAR_FAULT = 0x138c // W1P: clear the selected context's fault
  val CP_CTX_IRQ_CLEAR = 0x1390  // W1P: clear the selected context's sticky IRQ
  val CP_CTX_RESET = 0x1394      // W1P: reset the selected context's runtime state
  val CP_CTX_PRIORITY = 0x1398   // RW: 2-bit scheduler priority (3 highest)
  val CP_CTX_PREEMPT = 0x139c    // RW: bit0 boundary-first preempt request
  val CP_CTX_PENDING = 0x13a0    // RO: bitmask of contexts with head != tail
  val CP_CTX_ACTIVE = 0x13a4     // RO: context executing a command (or 0 idle)
  val CP_CTX_COUNT = 0x13a8      // RO: number of hardware contexts
  val CP_CTX_PUBLISHED = 0x13ac  // RO: doorbells rung for the selected context
  // G7.2 per-context GPU page-table state (0x13b0..0x13bc). The selected
  // context's satp/enable is muxed onto the CU MMUs by the CP before that
  // context's first command executes; see docs/cp-abi.md §9.4 and
  // docs/mmu-integration.md §3.6.
  val CP_CTX_PT_ENABLE = 0x13b0   // RW: bit0 translation enable for the selection
  val CP_CTX_PT_SATP_LO = 0x13b4  // RW: satp[31:0] (root PPN)
  val CP_CTX_PT_SATP_HI = 0x13b8  // RW: satp[63:32] (MODE[31:28], ASID[27:12])
  val CP_CTX_PT_VMID = 0x13bc     // RW: software VMID tag (not consumed by the MMU)
  // G7.6 per-context hang watchdog (0x13ec..0x13f4), in the free slots above
  // the G4.3 coherence counters. `CP_CTX_WATCHDOG` is the threshold in CP
  // clock cycles (0 disables); the counter arms only while the selected
  // context owns an in-flight command. A timeout latches `CP_CTX_FAULT=0x48`,
  // sets `CP_CTX_STATUS` bit4 and records the head/opcode evidence below.
  val CP_CTX_WATCHDOG = 0x13ec    // RW: hang threshold cycles, 0 = disabled
  val CP_CTX_HANG_HEAD = 0x13f0   // RO: head of the hung command
  val CP_CTX_HANG_OPCODE = 0x13f4 // RO: opcode at the hung head (0 = no header)

  // G7.7 mid-grid preemption/context-restore evidence (0x14f8..0x1508), in the
  // free slots after the early-Z window. Context selection uses CP_CTX_SEL.
  // `CP_CTX_PREEMPT` remains the request: for a DISPATCH it stops after the
  // current workgroup drains (never inside a workgroup); clearing it (or a
  // write to `CP_CTX_RESUME`) resumes the saved next-WG cursor. See
  // docs/cp-abi.md §9.5.
  val CP_CTX_WG_PROGRESS = 0x14f8    // RO next WG: live while running, saved while paused
  val CP_CTX_SAVED_WG = 0x14fc       // RO saved next-WG cursor (when status bit0)
  val CP_CTX_PREEMPT_STATUS = 0x1500 // RO bit0 paused, bit1 resumed, bit2 deferred, bit3 unsupported
  val CP_CTX_PREEMPT_CYCLES = 0x1504 // RO request-to-pause drain cycles (or command boundary)
  val CP_CTX_RESUME = 0x1508         // W1P: release the selected context's preempt request

  // A1a CP unified virtual memory translation evidence and shootdown window (0x1600..0x1633),
  // in the free tail after the L1I v2 counters. Counters are free-running
  // since reset. `CP_VM_FLUSH`/`CP_VM_FLUSH_ASID` pulse the CP-side TLB/PWC;
  // the automatic context-switch shootdown still uses the ASID->satp shadow.
  val CP_VM_BASE = 0x1600
  val CP_VM_REQUESTS = 0x1600           // RO CP accesses sent through the CP-VM unit
  val CP_VM_TLB_HITS = 0x1604           // RO CP-VM TLB hits
  val CP_VM_TLB_MISSES = 0x1608         // RO CP-VM TLB misses (walk starts)
  val CP_VM_WALKS = 0x160c              // RO page walks started
  val CP_VM_WALK_LINES = 0x1610         // RO page-table line reads (shared L2 path)
  val CP_VM_FAULTS = 0x1614             // RO CP-VM translation faults
  val CP_VM_FLUSH_ASID_COUNT = 0x1618   // RO flush-by-ASID pulses applied to CP-VM
  val CP_VM_FLUSH_ALL_COUNT = 0x161c    // RO flush-all pulses applied to CP-VM
  val CP_VM_LAST_FAULT_CODE = 0x1620    // RO bit8 valid, [7:0] detailed MMU code
  val CP_VM_LAST_FAULT_ADDR_LO = 0x1624 // RO last CP-VM faulting virtual address [31:0]
  val CP_VM_LAST_FAULT_ADDR_HI = 0x1628 // RO last CP-VM faulting virtual address [63:32]
  val CP_VM_FLUSH = 0x162c              // W1P bit0: flush-all CP-VM TLB/PWC
  val CP_VM_FLUSH_ASID = 0x1630         // W: flush CP-VM non-global entries of wdata[8:0]
  val CP_VM_END = 0x1634

  // A1b additive packet-stream ring ABI (0x1640..0x165c), in the free tail
  // after the CP-VM window and before the assembler window at 0x2000.
  // Context-scoped rows use CP_CTX_SEL like the rest of the CP bank.
  val CP_PKT_BASE = 0x1640
  val CP_PKT_CAP = 0x1640             // RO: [7:0] version, [11:8] header type,
                                      //     [19:12] max payload dwords
  val CP_PKT_OPCODES = 0x1644         // RO: supported packet opcode bitmap
  val CP_CTX_RING_MODE = 0x1648       // RW: selected context bit0 1=packet stream
  val CP_PKT_PACKETS = 0x164c         // RO: packets decoded (header+payload)
  val CP_PKT_PAYLOAD_DWORDS = 0x1650  // RO: payload dwords consumed
  val CP_PKT_FAULTS = 0x1654          // RO: packet validation faults (0x4c..0x51)
  val CP_CTX_FAULT_PKT_HDR = 0x1658   // RO: selected ctx raw faulting header
  val CP_CTX_FAULT_PKT_OFF = 0x165c   // RO: selected ctx faulting ring offset
  val CP_PKT_END = 0x1660

  // G6.9c conditional-rendering status window (0x1660..0x1663), following the
  // packet-stream block. Context-scoped: select with CP_CTX_SEL.
  val CP_COND_BASE = 0x1660
  val CP_CTX_COND = 0x1660            // RO: [0] active, [1] skipping,
                                      //     [2] inverted, [3] predicate != 0
  val CP_COND_END = 0x1664
  // Host-path 3-D launch shape window (0x1664..0x1678), in the free slots
  // between the conditional-status word and the firmware scheduler evidence.
  // Legacy GRID/BLOCK (0x0018/0x001c) stay 1-D totals: writing GRID sets
  // (grid_x, 1, 1) and writing BLOCK sets (block_x, 1, 1), so old 1-D
  // programs are unchanged. Each axis is validated at CONTROL.start: grid
  // axes 1..65535 with a total product <= 2^32-1, block axes 1..128 with a
  // product in 1..128.
  val LAUNCH3D_BASE = 0x1664
  val GRID_X = 0x1664                 // RW launch workgroups in x (1..65535)
  val GRID_Y = 0x1668                 // RW launch workgroups in y (1..65535)
  val GRID_Z = 0x166c                 // RW launch workgroups in z (1..65535)
  val BLOCK_X = 0x1670                // RW threads per workgroup in x (1..128)
  val BLOCK_Y = 0x1674                // RW threads per workgroup in y (1..128)
  val BLOCK_Z = 0x1678                // RW threads per workgroup in z (1..128)
  val LAUNCH3D_END = 0x167c
  // A1c dedicated queue-engine class per context (selected by CP_CTX_SEL) at
  // 0x1740 (after the kernel-ring window; 0x1668 is the 3-D GRID_Y slot) and
  // free-running per-engine evidence window at 0x16e0..0x1704.
  val CP_CTX_ENGINE = 0x1740         // RW: selected ctx engine class: 0 shared/legacy, 1 graphics, 2 compute
  val CP_ENG_BASE = 0x16e0
  val CP_ENG_STATE = 0x16e0          // RO: [0] gfx runnable, [1] cmp runnable, [2] active is compute,
                                     // [15:8] gfx pending ctx mask, [23:16] cmp pending ctx mask
  val CP_ENG_GFX_RETIRED = 0x16e4    // RO graphics-class commands retired
  val CP_ENG_CMP_RETIRED = 0x16e8    // RO compute-class commands retired
  val CP_ENG_GFX_PENDING_CYCLES = 0x16ec // RO cycles with a runnable graphics command
  val CP_ENG_CMP_PENDING_CYCLES = 0x16f0 // RO cycles with a runnable compute command
  val CP_ENG_BOTH_PENDING_CYCLES = 0x16f4 // RO cycles both engine classes had runnable work
  val CP_ENG_SWITCHES = 0x16f8       // RO arbitration switches between engine classes
  val CP_ENG_SERIAL_CYCLES = 0x16fc  // RO cycles the active engine blocked the pending other engine
  val CP_ENG_GFX_FAULTS = 0x1700     // RO graphics-class context faults
  val CP_ENG_CMP_FAULTS = 0x1704     // RO compute-class context faults
  val CP_ENG_END = 0x1708

  // A1c kernel command-interface ring evidence mirrors (firmware-owned, host
  // read-only). The window is disjoint from the CP engine and MCU windows.
  val KCMD_BASE = 0x1710
  val KCMD_STATE = 0x1710            // RO [0] configured, [1] pending, [2] fault,
                                     // [7:4] active-engine mask, [15:8] active q mask
  val KCMD_HEAD = 0x1714             // RO ring consumer byte offset
  val KCMD_TAIL = 0x1718             // RO ring producer tail
  val KCMD_DOORBELLS = 0x171c        // RO mailbox doorbells accepted
  val KCMD_CMDS = 0x1720             // RO kernel ring commands processed
  val KCMD_FAULTS = 0x1724           // RO kernel ring command faults latched
  val KCMD_LAST_FAULT = 0x1728       // RO [7:0] fault code, [15:8] last processed opcode,
                                     // [23:16] last processed qid, [31:24] reserved
  val KCMD_FAULT_OFF = 0x172c        // RO ring offset of last faulted command
  val KCMD_ENGINE_ACTIVE = 0x1730    // RO active queue mask per engine: [7:0] shared,
                                     // [15:8] graphics, [23:16] compute
  val KCMD_RING_BASE = 0x1734        // RO configured ring base low 32 bits
  val KCMD_RING_SIZE = 0x1738        // RO configured ring size bytes
  val KCMD_LAST_QID = 0x173c         // RO [7:0] qid, [15:8] opcode of last processed cmd
  val KCMD_END = 0x1740
  // A2b time-slice quantum and host/user-mode doorbell window
  // (0x1760..0x178f), in the free tail after CP_CTX_ENGINE and before the
  // primitive-assembler window at 0x2000. The scheduler quantum and evidence
  // counters are firmware-owned host read-only mirrors; DOORBELL_PENDING is
  // the RTL-latched service mask and DOORBELL_RING is the host write trigger.
  val A2B_BASE = 0x1760
  val A2B_SCHED_QUANTUM = 0x1760       // RO configured quantum cycles (0 = off)
  val A2B_SCHED_SLICES = 0x1764        // RO time-slice dispatch/resume events
  val A2B_SCHED_QUANTUM_EXPIRIES = 0x1768 // RO quantum expiry decisions
  val A2B_SCHED_SLICE_CYCLES = 0x176c  // RO measured cycles of the last slice
  val A2B_SCHED_MAX_SLICE_CYCLES = 0x1770 // RO worst measured slice cycles
  val A2B_SCHED_PREEMPT_DEFERRED = 0x1774 // RO command-boundary fallback pauses
  val A2B_DOORBELL_ACCEPTED = 0x1778   // RO accepted host doorbell requests
  val A2B_DOORBELL_INVALID = 0x177c    // RO validation-rejected doorbells
  val A2B_DOORBELL_FAULTS = 0x1780     // RO malformed host doorbell faults
  val A2B_DOORBELL_LAST = 0x1784       // RO [3:0] qid, [7:4] reason,
                                       //    [15:8] owner, [17:16] engine
  val A2B_DOORBELL_PENDING = 0x1788    // RO RTL-latched pending bitmask
  val A2B_DOORBELL_RING = 0x178c       // W [7:0] queue bitmask, [9:8] engine,
                                       //   [23:16] owner token
  val A2B_END = 0x1790

  // A2c firmware packet-producer evidence and persistent boot/update/rollback
  // metadata window (0x17a0..0x184f). It lives in the free tail between the
  // A2b window and the assembler window at 0x2000. Packet registers mirror
  // firmware counters for ring base/tail/head/count evidence; boot slot blocks
  // are 12 words each (flags, version, length, payload address, SHA-256
  // digest words 0..7) and the rollback floor is monotonic. See
  // docs/11-gpu-mcu.md §3.1e/§4.12/§4.13.
  val A2C_BASE = 0x17a0
  val A2C_PKT_JOBS = 0x17a0
  val A2C_PKT_BUILT = 0x17a4
  val A2C_PKT_DWORDS = 0x17a8
  val A2C_PKT_LAST = 0x17ac
  val A2C_PKT_TAIL = 0x17b0
  val A2C_PKT_HEAD = 0x17b4
  val A2C_PKT_BASE = 0x17b8
  val A2C_PKT_BYTES = 0x17bc
  val A2C_PKT_FENCE = 0x17c0
  val A2C_BOOT_SLOT0_FLAGS = 0x17c4
  val A2C_BOOT_SLOT0_VERSION = 0x17c8
  val A2C_BOOT_SLOT0_LEN = 0x17cc
  val A2C_BOOT_SLOT0_ADDR = 0x17d0
  val A2C_BOOT_SLOT0_HASH = 0x17d4
  val A2C_BOOT_SLOT1_FLAGS = 0x17f4
  val A2C_BOOT_SLOT1_VERSION = 0x17f8
  val A2C_BOOT_SLOT1_LEN = 0x17fc
  val A2C_BOOT_SLOT1_ADDR = 0x1800
  val A2C_BOOT_SLOT1_HASH = 0x1804
  val A2C_BOOT_ROLLBACK_CTR = 0x1824
  val A2C_BOOT_ROLLBACK_COUNT = 0x1828
  val A2C_BOOT_UPDATE_ACCEPTED = 0x182c
  val A2C_BOOT_UPDATE_REJECTED = 0x1830
  val A2C_BOOT_DOWNGRADE_REJECTED = 0x1834
  val A2C_BOOT_LAST_STATUS = 0x1838
  val A2C_BOOT_LAST_VERSION = 0x183c
  val A2C_BOOT_LAST_FAULT = 0x1840
  val A2C_BOOT_COUNT = 0x1844
  val A2C_END = 0x1850
  // A1d shared GPU MMU/TLB hierarchy evidence and shootdown control window
  // (0x1880..0x18eb), in the free tail between A2c and the assembler window.
  // 0x18e8 stores MCU-engine fault attribution (G4.4.4b opt-in shared path).
  // Zero/read-only in builds without `sharedMmu`; controls are W1P/W writes.
  val SH_MMU_BASE = 0x1880
  val SH_MMU_REQUESTS = 0x1880
  val SH_MMU_TLB_HITS = 0x1884
  val SH_MMU_TLB_MISSES = 0x1888
  val SH_MMU_WALKS = 0x188c
  val SH_MMU_PWC_HITS = 0x1890
  val SH_MMU_WALK_LINES = 0x1894
  val SH_MMU_FAULTS = 0x1898
  val SH_MMU_SHOOTDOWNS = 0x189c
  val SH_MMU_FLUSH_ALL_COUNT = 0x18a0
  val SH_MMU_FLUSH_ASID_COUNT = 0x18a4
  val SH_MMU_FLUSH_VMID_COUNT = 0x18a8
  val SH_MMU_INVALIDATED = 0x18ac
  val SH_MMU_DRAIN_CYCLES = 0x18b0
  val SH_MMU_MAX_DRAIN = 0x18b4
  val SH_MMU_LAST_FAULT_INFO = 0x18b8
  val SH_MMU_LAST_FAULT_TAGS = 0x18bc
  val SH_MMU_LAST_FAULT_ADDR_LO = 0x18c0
  val SH_MMU_LAST_FAULT_ADDR_HI = 0x18c4
  val SH_MMU_FAULT_CP = 0x18c8
  val SH_MMU_FAULT_CU_DATA = 0x18cc
  val SH_MMU_FAULT_CU_FETCH = 0x18d0
  val SH_MMU_STATUS = 0x18d4
  val SH_MMU_FLUSH_ALL = 0x18d8
  val SH_MMU_FLUSH_ASID = 0x18dc
  val SH_MMU_FLUSH_VMID = 0x18e0
  val SH_MMU_VMID = 0x18e4
  val SH_MMU_FAULT_MCU = 0x18e8
  val SH_MMU_END = 0x18ec
  // A2d queue-state persistence and device-memory completion queue evidence
  // (0x1900..0x197f), in the free tail after the shared MMU window and before the assembler
  // window at 0x2000. Persistent queue slots and the global scheduler state
  // are RTL registers that survive an MCU_CTL reset; the host selects one
  // persisted slot with A2D_QDESC_SEL and may explicitly wipe the persisted
  // state with A2D_PERSIST_CTL bit0 (W1P). Completion-ring configuration and
  // the last-record/tail/count evidence are firmware-owned host read-only
  // mirrors. See docs/11-gpu-mcu.md section 3.1f and section 4.14.
  val A2D_BASE = 0x1900
  val A2D_PERSIST_CTL = 0x1900        // W1P bit0: wipe persisted queue state
  val A2D_PERSIST_VALID = 0x1904      // RO bitmask of valid persisted slots
  val A2D_PERSIST_WIPE_COUNT = 0x1908 // RO explicit persist wipe events
  val A2D_QDESC_SEL = 0x190c          // RW host selector for the slot readback
  val A2D_QDESC_META = 0x1910         // RO [3:0] state, [4] enabled, [12:5] owner,
                                      //    [14:13] priority, [15] packet, [16] pt,
                                      //    [18:17] engine, [19] resume, [27:20] vmid,
                                      //    [31] valid
  val A2D_QDESC_BASE_LO = 0x1914      // RO persisted ring base [31:0]
  val A2D_QDESC_BASE_HI = 0x1918      // RO persisted ring base [39:32]
  val A2D_QDESC_SIZE = 0x191c         // RO persisted ring size bytes
  val A2D_QDESC_TAIL = 0x1920         // RO persisted producer tail bytes
  val A2D_QDESC_FENCE_LO = 0x1924     // RO persisted fence low
  val A2D_QDESC_FENCE_HI = 0x1928     // RO persisted fence high
  val A2D_QDESC_SATP_LO = 0x192c      // RO persisted VM root low
  val A2D_QDESC_SATP_HI = 0x1930      // RO persisted VM root high
  val A2D_QDESC_AUX = 0x1934          // RO [7:0] fault code, [15:8] dispatch seq
  val A2D_PERSIST_RESTORED = 0x1938   // RO slots restored on the last boot
  val A2D_PERSIST_RESTORE_FAULTS = 0x193c // RO slots rejected/faulted at boot
  val A2D_PERSIST_LAST_FAULT = 0x1940 // RO [7:0] code, [15:8] qid, [23:16] state
  val A2D_PERSIST_GSTATE = 0x1944     // RO persisted scheduler enabled bit
  val A2D_PERSIST_QUANTUM = 0x1948    // RO persisted time-slice quantum cycles
  val A2D_RESERVED_0 = 0x194c         // RO reserved zero
  val A2D_CQ_BASE_LO = 0x1950         // RO completion ring base low
  val A2D_CQ_BASE_HI = 0x1954         // RO completion ring base high
  val A2D_CQ_SIZE = 0x1958            // RO completion ring size bytes
  val A2D_CQ_ENTRY_SIZE = 0x195c      // RO completion record stride bytes (32/64)
  val A2D_CQ_TAIL = 0x1960            // RO next completion record write offset
  val A2D_CQ_COUNT = 0x1964           // RO completion records written
  val A2D_CQ_SEQ = 0x1968             // RO next completion record sequence
  val A2D_CQ_FAULTS = 0x196c          // RO completion config/address faults
  val A2D_CQ_STATUS = 0x1970          // RO bit0 configured, bit1 fault latched
  val A2D_CQ_LAST_FAULT = 0x1974      // RO [7:0] code, [15:8] source (0 mailbox, 1 kernel ring)
  val A2D_CQ_LAST_RECORD = 0x1978     // RO packed w1 of the last completion record
  val A2D_RESERVED_1 = 0x197c         // RO reserved zero
  val A2D_END = 0x1980
  // G4.2f cache-policy hints and ECC scrub-on-read evidence window
  // (0x1980..0x19af), in the free tail after A2d and before the A2e
  // completion-queue window at 0x1a00. See docs/03-memory-model.md §3 and
  // docs/perf.md §3.17.
  val L2_POLICY_BASE = 0x1980
  val L2_POLICY_CTL = 0x1980          // RW [1:0] 0 default, 1 evict-first,
                                      //    2 no-allocate/write-through;
                                      //    bit2 clear fault (W1P); other
                                      //    bits/value 3 rejected loudly
  val L2_POLICY_STATUS = 0x1984       // RO [1:0] applied policy, bit2 sticky
                                      //    rejected-write fault
  val L2_POLICY_FAULTS = 0x1988       // RO rejected policy writes
  val L2_POLICY_LAST = 0x198c         // RO last rejected raw value
  val L2_POLICY_BYPASS_FILLS = 0x1990 // RO no-allocate bypass fills
  val L2_POLICY_EVICT_FIRST = 0x1994  // RO evict-first installs/hits
  val L2_POLICY_END = 0x1998
  val L2_SCRUB_BASE = 0x1998
  val L2_SCRUB_CTL = 0x1998           // RW bit0 enable (reset 1), bit1 clear
                                      //    fault (W1P), bit2 inject fault on
                                      //    next scrub; [31:3] rejected
  val L2_SCRUB_STATUS = 0x199c        // RO bit0 enable, bit1 busy, bit2 sticky
                                      //    scrub/control fault
  val L2_SCRUB_SCHEDULED = 0x19a0     // RO scrub writebacks queued
  val L2_SCRUB_COMPLETED = 0x19a4     // RO scrub writebacks completed
  val L2_SCRUB_ARRAY_REPAIRS = 0x19a8 // RO array codeword repairs
  val L2_SCRUB_FAULTS = 0x19ac        // RO rejected controls + scrub failures
  val L2_SCRUB_END = 0x19b0

  // G4.2g opt-in bounded external memory controller window (0x19b0..0x19ff),
  // in the free tail between the G4.2f scrub block and the A2e HWCQ window at
  // 0x1a00. The profile is built with AuroraConfig.memCtl / AURORA_MEMCTL=1;
  // when it is not built this window reads zero and writes are ignored.
  // `MEMCTL_CTL` is validated: bits [0] enable, [1] refresh enable, [2] aging
  // enable, [3] force-refresh W1P, [5:4] line mode (only 0 = 64 B accepted;
  // 1 = 128 B is an unsupported-mode loud rejection), [6] clear sticky fault
  // W1P, [7] clear counters W1P; any reserved bit [31:8] is rejected loudly
  // with sticky fault + count + last raw value. See docs/03-memory-model.md
  // and docs/perf.md.
  val MEMCTL_BASE = 0x19b0
  val MEMCTL_CAP = 0x19b0             // RO capability/geometry/timing fields
  val MEMCTL_CTL = 0x19b4             // RW validated control (see above)
  val MEMCTL_STATUS = 0x19b8          // RO [0] en, [1] busy, [2] refresh active,
                                      //    [3] refresh due, [4] sticky fault,
                                      //    [11:8] queued, [15:12] open rows,
                                      //    [17:16] unused/zero
  val MEMCTL_FAULTS = 0x19bc          // RO rejected control writes
  val MEMCTL_LAST = 0x19c0            // RO last rejected raw control value
  val MEMCTL_REQUESTS = 0x19c4        // RO requests accepted into the queue
  val MEMCTL_ROW_HITS = 0x19c8        // RO grants whose bank row was open
  val MEMCTL_ROW_MISSES = 0x19cc      // RO grants that opened a new row
  val MEMCTL_BANK_CONFLICTS = 0x19d0  // RO same-bank competitors at grant
  val MEMCTL_REFRESHES = 0x19d4       // RO refresh intervals started
  val MEMCTL_REFRESH_DEFERRED = 0x19d8 // RO cycles refresh waited behind busy
  val MEMCTL_AGING_PICKS = 0x19dc     // RO aged-request grants
  val MEMCTL_READ_GRANTS = 0x19e0     // RO read grants (fills)
  val MEMCTL_WRITE_GRANTS = 0x19e4    // RO write grants (writeback/through)
  val MEMCTL_ATOMIC_GRANTS = 0x19e8   // RO atomic RMW grants
  val MEMCTL_QUEUE_CYCLES = 0x19ec    // RO queued-request occupancy cycles
  val MEMCTL_MAX_QUEUE = 0x19f0       // RO peak queued requests (bounded 4)
  val MEMCTL_ACTIVE_CYCLES = 0x19f4   // RO cycles an external txn was active
  val MEMCTL_REFRESH_ACTIVE_CYCLES = 0x19f8 // RO cycles refresh was active
  val MEMCTL_LAST_ADDR_LO = 0x19fc    // RO low 32 bits of last granted addr
  val MEMCTL_END = 0x1a00
  // A2e hardware completion-queue writer/DMA window (0x1a00..0x1a7f), in the
  // free tail between A2d and the extended L2 slice window at 0x1b00. The
  // engine has its own DMA path on the MCU aperture master/device IOMMU and
  // writes little-endian 32/64-byte completion records from host-configured
  // base/size/entry registers. Firmware submits scheduler completion events
  // through a mirrored MCU MMIO block when this window's enabled status bit is
  // set; otherwise the legacy A2d firmware-write path is used. See
  // docs/11-gpu-mcu.md section 3.1g and section 4.15.
  val HWCQ_BASE = 0x1a00
  val HWCQ_CTL = 0x1a00           // RW bit0 enable the hardware CQ engine
  val HWCQ_CMD = 0x1a04           // W1P: bit0 apply cfg, bit1 wipe state,
                                  //    bit2 reset/abort engine (reads 0)
  val HWCQ_CFG_BASE_LO = 0x1a08   // RW staged completion-ring base low
  val HWCQ_CFG_BASE_HI = 0x1a0c   // RW staged base high (must be 0)
  val HWCQ_CFG_SIZE = 0x1a10      // RW staged ring size bytes (pow2 64..16MiB)
  val HWCQ_CFG_ENTRY_SIZE = 0x1a14 // RW staged entry stride (32 or 64)
  val HWCQ_BASE_LO = 0x1a18       // RO active completion-ring base low
  val HWCQ_BASE_HI = 0x1a1c       // RO active completion-ring base high
  val HWCQ_SIZE = 0x1a20          // RO active completion-ring size bytes
  val HWCQ_ENTRY_SIZE = 0x1a24    // RO active entry stride bytes
  val HWCQ_STATUS = 0x1a28        // RO bit0 configured, bit1 enabled,
                                  //    bit2 DMA busy, bit3 fault latched,
                                  //    bit4 event done, bit5 IRQ pending,
                                  //    bit7 masked IRQ line asserted
  val HWCQ_TAIL = 0x1a2c          // RO next completion record write offset
  val HWCQ_COUNT = 0x1a30         // RO records committed since apply/wipe
  val HWCQ_SEQ = 0x1a34           // RO next completion record sequence
  val HWCQ_LAST_RECORD = 0x1a38   // RO packed w1 of last committed record
  val HWCQ_FAULTS = 0x1a3c        // RO config/event/DMA fault count
  val HWCQ_LAST_FAULT = 0x1a40    // RO [7:0] code, [15:8] source
                                  //    (0 host config, 1 firmware event,
                                  //    2 DMA/engine), [23:16] field
  val HWCQ_FAULT_ADDR_LO = 0x1a44 // RO failing base/target low or event w1
  val HWCQ_FAULT_ADDR_HI = 0x1a48 // RO failing base/target high
  val HWCQ_FAULT_DATA = 0x1a4c    // RO offending size/entry/value/word index
  val HWCQ_IRQ_STATUS = 0x1a50    // RO bit0 completion pending, bit1 fault
  val HWCQ_IRQ_MASK = 0x1a54      // RW bit0 completion IRQ, bit1 fault IRQ
  val HWCQ_IRQ_CLEAR = 0x1a58     // W1P clear IRQ status bits [1:0]
  val HWCQ_WRITES = 0x1a5c        // RO completed DMA dword writes
  val HWCQ_LAST_CYCLES = 0x1a60   // RO cycles of last committed record
  val HWCQ_COMMITS = 0x1a64       // RO total committed records
  val HWCQ_CFG_COUNT = 0x1a68     // RO valid configs applied
  val HWCQ_ABORTS = 0x1a6c        // RO active records aborted by cmd/disable
  val HWCQ_END = 0x1a80

  // A2g bounded multi-entry completion-event queue and interrupt-coalescing
  // extension window (0x1a80..0x1aff), directly after HWCQ and before the
  // extended L2 slice window at 0x1b00. Queue depth is 8 pending staged
  // events plus one active DMA record. Event staging is shared with the
  // firmware mirror so host-directed validation exercises the same queue path.
  // Completion IRQ coalescing is opt-in (disabled = legacy immediate raise);
  // fault IRQ remains immediate. See docs/11-gpu-mcu.md section 3.1h/4.16.
  val EVQ_BASE = 0x1a80
  val EVQ_CTL = 0x1a80              // RW bit0 enable completion IRQ coalescing
  val EVQ_THRESHOLD = 0x1a84        // RW completion coalesce threshold 1..16
  val EVQ_TIMER = 0x1a88            // RW completion coalesce timer cycles (0=off)
  val EVQ_PERSIST_CTL = 0x1a8c      // RW bit0 opt-in HWCQ config across warm reset
  val EVQ_STATUS = 0x1a90           // RO bit0 queue_empty, bit1 queue_full,
                                    //    bit2 dma_busy, bit3 engine_busy,
                                    //    bit4 coalesce_pending,
                                    //    bit5 coalesce_timer_active,
                                    //    bit6 coalesce_enabled,
                                    //    bit7 completion_irq_pending,
                                    //    bit8 persist_enabled,
                                    //    bit9 fault_latched
  val EVQ_QUEUE_COUNT = 0x1a94      // RO pending staged events in FIFO (0..8)
  val EVQ_QUEUE_DEPTH = 0x1a98      // RO FIFO capacity (8)
  val EVQ_ENQUEUED = 0x1a9c         // RO cumulative accepted event submissions
  val EVQ_DISCARDED = 0x1aa0        // RO queued events discarded by abort/fault
  val EVQ_FULL_REJECTS = 0x1aa4     // RO submissions rejected while FIFO full
  val EVQ_HIGH_WATER = 0x1aa8       // RO peak pending queue count since reset
  val EVQ_IRQ_PENDING = 0x1aac      // RO completion events awaiting W1C
  val EVQ_IRQ_EVENTS = 0x1ab0       // RO cumulative completion events counted
  val EVQ_IRQ_RAISED = 0x1ab4       // RO cumulative completion IRQ raises
  val EVQ_IRQ_THRESHOLD_HITS = 0x1ab8 // RO raises by threshold
  val EVQ_IRQ_TIMER_HITS = 0x1abc   // RO raises by timer expiry
  val EVQ_IRQ_LAST_CYCLES = 0x1ac0  // RO cycles from first pending to last raise
  val EVQ_IRQ_CLEAR = 0x1ac4        // W1P alias of HWCQ_IRQ_CLEAR bits [1:0]
  val EVQ_EV_W1 = 0x1ac8            // RW shared event staging word 1
  val EVQ_EV_HEAD = 0x1acc          // RW shared event staged head
  val EVQ_EV_PAYLOAD = 0x1ad0       // RW shared event staged payload
  val EVQ_EV_FENCE_LO = 0x1ad4      // RW shared event staged fence low
  val EVQ_EV_FENCE_HI = 0x1ad8      // RW shared event staged fence high
  val EVQ_EV_SUBMIT = 0x1adc        // W1P bit0 submit shared staged event
  val EVQ_EV_RESULT = 0x1ae0        // RO last submit result (0 accepted)
  val EVQ_END = 0x1b00
  // A2f mid-workgroup compute checkpoint/restore window (0x1f80..0x1fff), in
  // the free tail after the shared-L1T per-requester window and before the
  // assembler window at 0x2000.
  // The opt-in profile is off by default; when enabled per context a preempt
  // request on a DISPATCH quiesces at a safe instruction boundary and spills
  // the full SIMT state + touched shared-memory words to the configured GPU/
  // system-memory window through the CU spill master/arbiter/L2 path. The
  // row described by CP_CTX_PREEMPT_STATUS bit4 is resumed by re-launching
  // the same workgroup with restore. Evidence/faults are sticky until
  // A2F_CTL bit1 clears them (or block reset). See docs/cp-abi.md section 9.6.
  val A2F_BASE = 0x1f80
  val A2F_CTL = 0x1f80            // RW bit0 global enable; bit1 clear evidence
  val A2F_CTX_SEL = 0x1f84        // RW selected context for spill config
  val A2F_SPILL_BASE_LO = 0x1f88  // RW selected ctx spill base [31:0]
  val A2F_SPILL_BASE_HI = 0x1f8c  // RW selected ctx spill base [39:32]
  val A2F_SPILL_SIZE = 0x1f90     // RW selected ctx spill budget bytes
  val A2F_CTX_CTL = 0x1f94        // RW bit0 per-ctx enable; bit1 wipe ctx state
  val A2F_STATUS = 0x1f98         // RO bit0 global, bit1 any ctx enabled,
                                  //    bit2 busy, bit3 last checkpoint valid,
                                  //    bit4 last restore valid, bit5 fault
  val A2F_FAULT = 0x1f9c          // RO [7:0] last reject/fault code, [15:8] ctx
  val A2F_LAST_CTX = 0x1fa0       // RO last checkpoint/restore context
  val A2F_LAST_WG = 0x1fa4        // RO last checkpoint wgId
  val A2F_LAST_PC = 0x1fa8        // RO last checkpoint saved PC (warp 0)
  val A2F_LAST_ACTIVE = 0x1fac    // RO last checkpoint active mask (warp 0)
  val A2F_LAST_WARPS = 0x1fb0     // RO last checkpoint active warp count
  val A2F_CHECKPOINTS = 0x1fb4    // RO accepted mid-WG checkpoints
  val A2F_RESTORES = 0x1fb8       // RO completed mid-WG restores
  val A2F_REJECTS = 0x1fbc        // RO rejected checkpoint attempts
  val A2F_FAULTS = 0x1fc0         // RO restore faults
  val A2F_BYTES_SPILLED = 0x1fc4  // RO cumulative spill bytes written
  val A2F_BYTES_RESTORED = 0x1fc8 // RO cumulative restore bytes read
  val A2F_LAST_CYCLES = 0x1fcc    // RO last checkpoint spill cycles
  val A2F_LAST_SMEM_WORDS = 0x1fd0 // RO last checkpoint touched LDS words
  val A2F_LAST_STATE_WORDS = 0x1fd4 // RO state words in the spill format
  val A2F_LAST_SEQ = 0x1fd8       // RO accepted checkpoint sequence
  val A2F_LAST_RESTORE_WG = 0x1fdc // RO last restored wgId
  val A2F_LAST_RESTORE_PC = 0x1fe0 // RO last restored PC
  val A2F_LAST_FAULT_PC = 0x1fe4  // RO faulting PC of last reject/fault
  val A2F_LAST_SPILL_BASE_LO = 0x1fe8 // RO base used by last checkpoint
  val A2F_LAST_SPILL_BASE_HI = 0x1fec // RO base high used by last checkpoint
  val A2F_LAST_SPILL_BYTES = 0x1ff0 // RO bytes written by last checkpoint
  val A2F_CTX_STATE = 0x1ff4      // RO selected ctx: [0] enable, [1] global,
                                  //    [2] ctx checkpoint valid, [3] base aligned,
                                  //    [4] size non-zero
  val A2F_VERSION = 0x1ff8        // RO 0x0001_0000
  val A2F_RESERVED = 0x1ffc       // RO reserved zero
  val A2F_END = 0x2000

  // A5d opt-in bounded asynchronous COPY/FILL DMA engine window
  // (0x2200..0x22cf), after the primitive-assembler and RF windows and disjoint from
  // every existing aperture (0x1d80..0x1def stays reserved).  The engine owns
  // an independent 64-byte-line memory master joined to the shared L2 path,
  // fetches COPY/FILL/list descriptors from a host-configured physical ring,
  // writes 32-byte little-endian completion records to a completion ring and
  // exposes independent status/fence/IRQ/counter/fault evidence.  The reset
  // default is disabled with every legacy path unchanged.  See docs/cp-abi.md
  // §9.13 and docs/03-memory-model.md §3.18.
  val DMA_BASE = 0x2200
  val DMA_CAP = 0x2200              // RO: [7:0] version 1, [15:8] descriptor
                                    //     bytes 64, [23:16] max list 16,
                                    //     [31:24] max KiB 64
  val DMA_CTL = 0x2204              // RW bit0 enable; bit1 translation request
                                    //     is unsupported and rejected 0x5d
  val DMA_CMD = 0x2208              // W1P: bit0 abort active, bit1 wipe runtime
                                    //     state (idle only), bit2 soft reset
                                    //     all config/counters, bit3 clear fault
  val DMA_STATUS = 0x220c           // RO: [0] enable, [1] busy, [2] fault
                                    //     latched, [3] IRQ line, [4] ring
                                    //     pending, [5] CQ configured,
                                    //     [6] last op fault, [7] aborted
  val DMA_IRQ_STATUS = 0x2210       // RO sticky: bit0 done, bit1 fault,
                                    //     bit2 fence reached, bit3 abort
  val DMA_IRQ_MASK = 0x2214         // RW bits [3:0]
  val DMA_IRQ_CLEAR = 0x2218        // W1C bits [3:0]
  val DMA_RING_BASE_LO = 0x221c     // RW descriptor ring base [31:0]
  val DMA_RING_BASE_HI = 0x2220     // RW descriptor ring base [63:32],
                                    //     upper bits above addrBits fault
  val DMA_RING_SIZE = 0x2224        // RW power-of-two bytes 64..16 MiB
  val DMA_RING_TAIL = 0x2228        // RO accepted producer tail byte offset
  val DMA_RING_HEAD = 0x222c        // RO consumer head byte offset
  val DMA_DOORBELL = 0x2230         // W: new 64-byte-aligned producer tail
  val DMA_DOORBELLS = 0x2234        // RO accepted doorbell writes
  val DMA_REJECTS = 0x2238          // RO rejected doorbells/config writes
  val DMA_FENCE_SEQ_LO = 0x223c     // RW completed-descriptor target [31:0]
  val DMA_FENCE_SEQ_HI = 0x2240     // RW target [63:32]
  val DMA_FENCE_ACK_LO = 0x2244     // RO contiguous completed descriptors [31:0]
  val DMA_FENCE_ACK_HI = 0x2248     // RO ack [63:32]
  val DMA_CQ_BASE_LO = 0x224c       // RW completion ring base [31:0]
  val DMA_CQ_BASE_HI = 0x2250       // RW completion ring base [63:32]
  val DMA_CQ_SIZE = 0x2254          // RW power-of-two bytes 32..16 MiB (0 off)
  val DMA_CQ_TAIL = 0x2258          // RO next completion record byte offset
  val DMA_CQ_COUNT = 0x225c         // RO completion records committed
  val DMA_CQ_SEQ = 0x2260           // RO next completion record sequence
  val DMA_CQ_LAST_RECORD = 0x2264   // RO packed w1 of last committed record
  val DMA_CQ_FAULTS = 0x2268        // RO completion-record write faults
  val DMA_COMPLETIONS = 0x226c      // RO successfully completed descriptors
  val DMA_ABORTS = 0x2270           // RO aborted active operations
  val DMA_FAULT_COUNT = 0x2274      // RO cumulative op/config faults
  val DMA_LAST_FAULT = 0x2278       // RO [7:0] code, [15:8] source (0 op,
                                    //     1 config/control), [23:16] detail/
                                    //     list index, [31:24] opcode
  val DMA_LAST_FAULT_ADDR_LO = 0x227c // RO fault address [31:0]
  val DMA_LAST_FAULT_ADDR_HI = 0x2280 // RO fault address [63:32]
  val DMA_LAST_DESC_LO = 0x2284     // RO last descriptor address [31:0]
  val DMA_LAST_DESC_HI = 0x2288     // RO last descriptor address [63:32]
  val DMA_LAST_SRC_LO = 0x228c      // RO last source address [31:0]
  val DMA_LAST_SRC_HI = 0x2290      // RO last source address [63:32]
  val DMA_LAST_DST_LO = 0x2294      // RO last destination address [31:0]
  val DMA_LAST_DST_HI = 0x2298      // RO last destination address [63:32]
  val DMA_LAST_LEN = 0x229c         // RO last descriptor length field
  val DMA_LAST_BYTES = 0x22a0       // RO bytes moved by last descriptor
  val DMA_LAST_CYCLES = 0x22a4      // RO cycles of last descriptor
  val DMA_LAST_OP = 0x22a8          // RO packed status word == record w1
  val DMA_BYTES_COPIED = 0x22ac     // RO cumulative COPY bytes
  val DMA_BYTES_FILLED = 0x22b0     // RO cumulative FILL bytes
  val DMA_LINE_READS = 0x22b4       // RO cumulative data line reads
  val DMA_LINE_WRITES = 0x22b8      // RO cumulative data line writes
  val DMA_LIST_CMDS = 0x22bc        // RO list-mode descriptors completed
  val DMA_LIST_ENTRIES = 0x22c0     // RO list entries executed
  val DMA_ACTIVE_CYCLES = 0x22c4    // RO cycles engine busy
  val DMA_OVERLAP_COMPUTE_CYCLES = 0x22c8 // RO busy cycles with compute active
  val DMA_OVERLAP_GRAPHICS_CYCLES = 0x22cc // RO busy cycles with graphics active
  val DMA_END = 0x22d0

  // A5d.3 second bounded asynchronous COPY/FILL/list DMA queue window
  // (0x27e0..0x283f, 24 registers). The compact view exposes the second
  // queue's enable/control/status/IRQ, ring geometry/doorbell counters,
  // fence sequence/ack, completion-ring geometry/tail and last fault record
  // at the assigned disjoint reservation; it shares the single serialized
  // descriptor execution path with the legacy queue via fair round-robin
  // scheduling. Geometry and descriptor/completion semantics match the
  // legacy DMA rows; the compact view omits last-descriptor/counter evidence
  // and maps the final word to DMA_LAST_FAULT (the completion record in
  // device memory carries the full descriptor/fault-address evidence).
  // Legacy DMA window offsets and meanings are unchanged.
  val DMAQ_BASE = 0x27e0
  val DMAQ_CAP = 0x27e0            // RO: version 1, descriptor 64, queue
                                    //     contexts 2, max KiB 64
  val DMAQ_CTL = 0x27e4            // RW bit0 enable; bit1 translation request
  val DMAQ_CMD = 0x27e8            // W1P bit0 abort, bit1 wipe, bit2 reset,
                                    //     bit3 clear fault/abort hold
  val DMAQ_STATUS = 0x27ec         // RO same bits as DMA_STATUS for queue 1
  val DMAQ_IRQ_STATUS = 0x27f0     // RO sticky bits 3:0
  val DMAQ_IRQ_MASK = 0x27f4       // RW bits 3:0
  val DMAQ_IRQ_CLEAR = 0x27f8      // W1C bits 3:0
  val DMAQ_RING_BASE_LO = 0x27fc   // RW descriptor ring base [31:0]
  val DMAQ_RING_BASE_HI = 0x2800   // RW descriptor ring base [63:32]
  val DMAQ_RING_SIZE = 0x2804      // RW power-of-two bytes 64..16 MiB
  val DMAQ_RING_TAIL = 0x2808      // RO accepted producer tail
  val DMAQ_RING_HEAD = 0x280c      // RO consumer head
  val DMAQ_DOORBELL = 0x2810       // W new 64-byte-aligned producer tail
  val DMAQ_DOORBELLS = 0x2814      // RO accepted doorbells
  val DMAQ_REJECTS = 0x2818        // RO rejected doorbells/config writes
  val DMAQ_FENCE_SEQ_LO = 0x281c   // RW target [31:0]
  val DMAQ_FENCE_SEQ_HI = 0x2820   // RW target [63:32]
  val DMAQ_FENCE_ACK_LO = 0x2824   // RO contiguous completions [31:0]
  val DMAQ_FENCE_ACK_HI = 0x2828   // RO ack [63:32]
  val DMAQ_CQ_BASE_LO = 0x282c     // RW completion ring base [31:0]
  val DMAQ_CQ_BASE_HI = 0x2830     // RW completion ring base [63:32]
  val DMAQ_CQ_SIZE = 0x2834        // RW power-of-two bytes 32..16 MiB
  val DMAQ_CQ_TAIL = 0x2838        // RO next completion record byte offset
  val DMAQ_LAST_FAULT = 0x283c     // RO last fault word (same packing as
                                    //     DMA_LAST_FAULT)
  val DMAQ_END = 0x2840

  // A2h opt-in hardware-protected queue doorbell and message-signalled
  // interrupt window (0x24e0..0x253f, 24 registers). The doorbell side owns
  // an eight-slot RTL queue table with write-only owner keys, arm/disarm
  // locking, 4-bit generation and per-queue result/tail state; the message
  // interrupt side validates one 32-bit target address/data pair and issues
  // a real 4-byte device-memory write through its own line master. Pending,
  // mask and W1C acknowledge semantics are sticky and independent of the
  // legacy A2b firmware-serviced doorbell and line IRQ paths. See
  // docs/11-gpu-mcu.md §3.1i/§4.17 and docs/perf.md §3.23.
  val A2H_BASE = 0x24e0
  val A2H_CAP = 0x24e0            // RO [7:0] version 1, [15:8] queues 8,
                                  //    bit16 owner validation, bit17 MSI,
                                  //    bit18 external IRQ source
  val A2H_CTL = 0x24e4            // RW bit0 doorbell enable, bit1 MSI enable;
                                  //    bit2 W1P clear fault evidence; other
                                  //    bits reserved and fault loudly
  val A2H_STATUS = 0x24e8         // RO bit0 doorbell enable, bit1 MSI enable,
                                  //    bit2 any queue armed, bit3 any pending,
                                  //    bit4 pending delivery waiting, bit5 MSI
                                  //    write busy, bit6 fault latched, bit7
                                  //    unmasked pending IRQ line
  val A2H_FAULTS = 0x24ec         // RO cumulative rejected doorbell/config faults
  val A2H_LAST_FAULT = 0x24f0     // RO [7:0] code, [15:8] source, [23:16] qid,
                                  //    [31:24] detail/reason
  val A2H_FAULT_ADDR_LO = 0x24f4  // RO fault address low
  val A2H_FAULT_ADDR_HI = 0x24f8  // RO fault address high
  val A2H_FAULT_DATA = 0x24fc     // RO offending write/word
  val A2H_Q_SEL = 0x2500          // RW selected queue 0..7
  val A2H_Q_BASE_LO = 0x2504      // RW selected queue ring base [31:0]
  val A2H_Q_SIZE = 0x2508         // RW selected queue ring size bytes
  val A2H_Q_OWNER = 0x250c        // WO selected queue owner key [7:0] (reads 0)
  val A2H_Q_ATTR = 0x2510         // RW [1:0] engine class, [31:24] base[39:32]
  val A2H_Q_ARM = 0x2514          // W1P bit0 arm/configure, bit1 disarm
  val A2H_Q_STATE = 0x2518        // RO selected queue: [0] armed, [1] tail valid,
                                  //    [3:2] engine, [7:4] generation,
                                  //    [15:8] last doorbell reason, [31:16] tail
  val A2H_DB_RING = 0x251c        // W [3:0] qid, [7:4] generation,
                                  //   [15:8] owner key, [31:16] tail bytes
  val A2H_DB_ACCEPTED = 0x2520    // RO accepted protected doorbells
  val A2H_MSI_ADDR_LO = 0x2524    // RW message target [31:0] (4-byte aligned,
                                  //    nonzero, < 0x1000_0000)
  val A2H_MSI_ADDR_HI = 0x2528    // RW must be 0 (64-bit targets fault loudly)
  val A2H_MSI_DATA = 0x252c       // RW 32-bit message data
  val A2H_MSI_MASK = 0x2530       // RW bits [1:0] per-source mask (1=masked),
                                  //    reset 0x3
  val A2H_MSI_PENDING = 0x2534    // RO sticky pending: bit0 doorbell accepted,
                                  //    bit1 fault/device IRQ event
  val A2H_MSI_ACK = 0x2538        // W1P bits [1:0] acknowledge pending/sent
  val A2H_MSI_DELIVERED = 0x253c  // RO delivered message writes
  val A2H_END = 0x2540
  val A2H_CAP_VALUE = 0x00070801L

  // A2h.2 opt-in bounded multi-vector message-interrupt table
  // (0x26c0..0x271f, 24 registers). Eight vectors each own a validated
  // 32-bit target/data pair, per-vector enable/mask, sticky pending/W1C
  // acknowledge and delivered counter; ten sources (eight per-queue
  // accepted doorbells, fault, external device IRQ edge) route through a
  // 3-bit-per-source route table with a per-source mask. Delivery arbitrates
  // the lowest eligible vector and shares the legacy A2H line master
  // (legacy has priority when both are eligible), issuing a real 4-byte
  // strobed device-memory write. Reset state is disabled/masked, so the
  // legacy A2H single-vector window and every default cycle contract are
  // unchanged. See docs/11-gpu-mcu.md §3.1j/§4.18 and docs/cp-abi.md §9.16.
  val A2H_MV_BASE = 0x26c0
  val A2H_MV_CAP = 0x26c0          // RO [7:0] version 1, [15:8] vectors 8,
                                   //    [23:16] sources 10, [31:24] feature
                                   //    flags 0x07 (routing, per-vector
                                   //    enable/mask, per-vector counters)
  val A2H_MV_CTL = 0x26c4          // RW bit0 engine enable; bit1 W1P clear
                                   //    fault latch/evidence; bits [31:2]
                                   //    reserved and fault loudly
  val A2H_MV_STATUS = 0x26c8       // RO bit0 enable, bit1 any vector enabled,
                                   //    bit2 any pending, bit3 eligible
                                   //    pending, bit4 write busy, bit5 fault
                                   //    latched, bit6 unmasked pending IRQ
  val A2H_MV_FAULTS = 0x26cc       // RO cumulative multi-vector faults
  val A2H_MV_LAST_FAULT = 0x26d0   // RO [7:0] code 0x69, [15:8] source 3,
                                   //    [23:16] vector/raw id, [31:24] detail
  val A2H_MV_FAULT_ADDR_LO = 0x26d4 // RO fault address low
  val A2H_MV_FAULT_ADDR_HI = 0x26d8 // RO fault address high
  val A2H_MV_FAULT_DATA = 0x26dc   // RO offending write/word
  val A2H_MV_VEC_SEL = 0x26e0      // RW selected vector 0..7
  val A2H_MV_VEC_ADDR_LO = 0x26e4  // RW selected vector target [31:0]
  val A2H_MV_VEC_ADDR_HI = 0x26e8  // RW must be 0 (wider targets fault)
  val A2H_MV_VEC_DATA = 0x26ec     // RW selected vector 32-bit data word
  val A2H_MV_VEC_ENABLE = 0x26f0   // RW bits [7:0] per-vector enable, reset 0
  val A2H_MV_VEC_MASK = 0x26f4     // RW bits [7:0] per-vector mask (1=masked),
                                   //    reset 0xff
  val A2H_MV_VEC_PENDING = 0x26f8  // RO bits [7:0] sticky per-vector pending
  val A2H_MV_VEC_ACK = 0x26fc      // W1P bits [7:0] W1C pending/sent; busy or
                                   //    reserved bits fault
  val A2H_MV_VEC_DELIVERED = 0x2700 // RO selected vector delivered count
  val A2H_MV_VEC_STATE = 0x2704    // RO selected vector [0] enable, [1] mask,
                                   //    [2] pending, [3] sent
  val A2H_MV_SRC_ROUTE = 0x2708    // RW 10 x 3-bit source->vector routes
                                   //    (bits [29:0]); [31:30] reserved
  val A2H_MV_SRC_MASK = 0x270c     // RW bits [9:0] per-source mask (1=masked),
                                   //    reset 0x3ff
  val A2H_MV_DELIVERED_TOTAL = 0x2710 // RO completed vector message writes
  val A2H_MV_LAST_VEC = 0x2714     // RO bit3 valid, [2:0] last delivered vector
  val A2H_MV_LAST_SOURCE = 0x2718  // RO bit16 valid, [10:8] routed vector,
                                   //    [3:0] source id
  val A2H_MV_RESERVED = 0x271c     // RO reserved zero
  val A2H_MV_END = 0x2720
  val A2H_MV_CAP_VALUE = 0x070A0801L

  // G6.6q.4b opt-in MMU-translated texture-address evidence and control window
  // (0x268c..0x26bf, the assigned disjoint free reservation after ROP_WIDE3
  // 0x2660..0x2688 and before A2h.2 at 0x26c0). Default builds read zero and
  // ignore writes; the opt-in `AURORA_TEX_MMU=1` build elaborates descriptor-
  // provided Sv39 texture line translation through the CU/shared-MMU
  // TLB/PWC and resets CTL.enable=1. `TEX_MMU_CTL` bit0 enables translation
  // descriptors (disabling rejects descriptor mode 1 loudly); bit1 (W1P)
  // clears the sticky last-fault valid bit. Descriptor-format rejections and
  // translation page faults both keep the existing texture response code
  // (1 = descriptor/format, 3 = page fault); this window exposes the detailed
  // walker code, guest VA, ASID/VMID and lane.
  val TEX_MMU_BASE = 0x268c
  val TEX_MMU_CAP = 0x268c            // RO [0] built, [1] Sv39, [2] desc
                                      //    root/ASID/VMID, [3] uncompressed
                                      //    only, [4] TEX/TLD/TXL, [11:8] ASID
                                      //    bits 9, [15:12] version 1,
                                      //    [23:16] max VA bits 39,
                                      //    [31:24] root PPN bits 28
  val TEX_MMU_CTL = 0x2690            // RW bit0 enable (reset 1), bit1 W1P
                                      //    clear last-fault valid; reserved
                                      //    write bits must be zero
  val TEX_MMU_REQUESTS = 0x2694       // RO translated texture line requests
  val TEX_MMU_MAPPED = 0x2698         // RO successful texture translations
  val TEX_MMU_TLB_HITS = 0x269c       // RO TLB hits attributed to texture
  val TEX_MMU_WALKS = 0x26a0          // RO TLB misses entering the walker
  val TEX_MMU_FAULTS = 0x26a4         // RO translation page faults
  val TEX_MMU_REJECTS = 0x26a8        // RO descriptor/format rejections
  val TEX_MMU_FLUSHES = 0x26ac        // RO MMU flush pulses applied to texture
  val TEX_MMU_LAST_FAULT_INFO = 0x26b0 // RO [7:0] detailed code, bit8 valid,
                                      //    [10:9] kind (0 translation, 1
                                      //    descriptor/format), [16:11] lane
  val TEX_MMU_LAST_FAULT_ADDR_LO = 0x26b4 // RO faulting VA/descriptor base low
  val TEX_MMU_LAST_FAULT_ADDR_HI = 0x26b8 // RO faulting VA/descriptor base high
  val TEX_MMU_LAST_FAULT_TAGS = 0x26bc // RO [8:0] ASID, [16:9] VMID,
                                      //    [24:17] CU index
  val TEX_MMU_END = 0x26c0
  val TEX_MMU_CAP_VALUE = 0x1C27191FL

  // A5d.2 opt-in physical graphics/compute pipeline overlap and multi-queue
  // async evidence window (0x2360..0x23bf).  Runtime bit A5D2_CTL.bit0 parks a
  // graphics DRAW on its autonomous fixed-function raster/early-Z/ROP stages
  // and lets independent compute-class queue contexts run on a second
  // physical command engine with independent heads/fences/IRQs.  Reserved
  // control bits and writes while the CP is busy are rejected loudly; a
  // same-line write hazard between the two pipelines faults both contexts
  // with CP fault 0x5f.  Reset default is disabled and every legacy path and
  // cycle contract is unchanged.  See docs/cp-abi.md section 9.17.
  val A5D2_BASE = 0x2360
  val A5D2_CAP = 0x2360             // RO [7:0] version 1, [15:8] physical
                                    //    pipelines 2, [23:16] queue contexts 2,
                                    //    [31:24] hazard guard 1
  val A5D2_CTL = 0x2364             // RW bit0 enable overlap; bit1 W1P clear
                                    //    counters/evidence/hazard latch;
                                    //    bits 31:2 reserved (reject 0x5f)
  val A5D2_STATUS = 0x2368          // RO [0] enabled, [1] parked graphics
                                    //    DRAW, [2] graphics fixed-function
                                    //    active, [3] graphics engine busy,
                                    //    [4] compute engine busy, [5] hazard
                                    //    latched, [6] overlap cycles observed,
                                    //    [7] config reject latched
  val A5D2_REJECTS = 0x236c         // RO rejected config/control writes
  val A5D2_FAULT = 0x2370           // RO [7:0] last overlap fault/reject code
  val A5D2_LAST_REJECT = 0x2374     // RO [3:0] reject detail: 1 reserved CTL
                                    //    bits, 2 write while busy, 3 write to
                                    //    read-only/reserved A5D2 register
  val A5D2_PARKS = 0x2378           // RO graphics commands parked
  val A5D2_PARKED_CYCLES = 0x237c   // RO cycles a graphics command was parked
  val A5D2_GFX_FIXED_CYCLES = 0x2380 // RO parked cycles in fixed-function stage
  val A5D2_OVERLAP_CYCLES = 0x2384  // RO parked fixed-function cycles with
                                    //    the compute engine busy
  val A5D2_BOTH_BUSY_CYCLES = 0x2388 // RO cycles both physical engines busy
  val A5D2_BRAID_RETIRED = 0x238c   // RO compute commands retired while a
                                    //    graphics command was parked
  val A5D2_HAZARD_COUNT = 0x2390    // RO overlapping same-line write hazards
  val A5D2_HAZARD_LINE_LO = 0x2394  // RO faulting line address [31:0]
  val A5D2_HAZARD_LINE_HI = 0x2398  // RO faulting line address [63:32]
  val A5D2_LAST_PARK_CTX = 0x239c   // RO last parked graphics context
  val A5D2_LAST_PARK_OPCODE = 0x23a0 // RO last parked opcode (DRAW=2)
  val A5D2_END = 0x23c0

  // G4.2g.2 opt-in L2 line/compressed-backing/sideband window
  // (0x2420..0x247f), in the assigned disjoint tail after the A5d async DMA
  // window. Disabled/default builds read zero and ignore writes. In an
  // opt-in build the control word is validated loudly: line mode [5:4] must
  // match the compiled geometry (0=64 B, 1=128 B; 2/3 and mismatches reject),
  // compressed-backing enable bit0 may only request a built sidecar, bits
  // [3:1]/[31:8] reserve, bit6 clears the sticky fault and bit7 clears the
  // extension counters.
  val L2X_BASE = 0x2420
  val L2X_CAP = 0x2420             // RO [0] built, [1] 128 B line, [2] comp
                                   //    backing, [3] sideband, [7:4] line B/16,
                                   //    [11:8] comp entries, [15:12] sectors,
                                   //    [31:24] version=1
  val L2X_CTL = 0x2424             // RW bit0 comp backing enable, [5:4] line
                                   //    mode (0=64,1=128), bit6 clear fault W1P,
                                   //    bit7 clear counters W1P
  val L2X_STATUS = 0x2428          // RO [0] line128 active, [1] comp enabled,
                                   //    [2] sideband built, [3] sticky fault,
                                   //    [4] comp busy, [5] comp draining
  val L2X_FAULTS = 0x242c          // RO rejected control writes
  val L2X_LAST = 0x2430            // RO last rejected raw control value
  val L2X_LINE_BYTES = 0x2434      // RO active line size (64 or 128)
  val L2X_LINE_SECTORS = 0x2438    // RO 32 B sectors per line (2 or 4)
  val L2X_LINE_BEATS = 0x243c      // RO external 64 B beats per line (1 or 2)
  val L2X_SETS = 0x2440            // RO L2 sets (per-slice for slice=1)
  val L2X_L2_BUSY_CYCLES = 0x2444  // RO L2 slice busy cycles
  val L2X_SIDEBAND_REQS = 0x2448   // RO requests carrying a valid sideband
  val L2X_SIDEBAND_REJECTS = 0x244c // RO reserved sideband values rejected
  val L2X_COMP_ENTRIES = 0x2450    // RO compressed backing table entries
  val L2X_COMP_OCCUPANCY = 0x2454  // RO live compressed entries
  val L2X_COMP_PEAK = 0x2458       // RO peak compressed entries
  val L2X_COMP_WRITES = 0x245c     // RO writes absorbed as compressed
  val L2X_COMP_AVOID_WRITES = 0x2460 // RO backing writes elided
  val L2X_COMP_AVOID_WRITE_BYTES = 0x2464 // RO backing write bytes elided
  val L2X_COMP_READ_HITS = 0x2468  // RO reads served from compressed table
  val L2X_COMP_AVOID_READS = 0x246c // RO backing reads elided
  val L2X_COMP_AVOID_READ_BYTES = 0x2470 // RO backing read bytes elided
  val L2X_COMP_EXPANSIONS = 0x2474 // RO entries expanded to backing
  val L2X_COMP_DRAINS = 0x2478     // RO entries drained at a flush boundary
  val L2X_COMP_BACKING_REQS = 0x247c // RO backing operations forwarded
  val L2X_END = 0x2480

  // G4.2g.3 opt-in request cache-policy hint emission window
  // (0x28a0..0x28c3), in the assigned disjoint free reservation
  // 0x28a0..0x28ff. Disabled/default builds read zero and ignore writes.
  // Built/profiled only with `AuroraConfig.l2PolicySideband`. The control
  // enables per-direction hints for the CP COPY/FILL line adapter and the
  // asynchronous DMA COPY/FILL data-line engine: each 3-bit field uses the
  // G4.2g.2 encoding (0 inherit, 1 default, 2 evict-first, 3 no-allocate;
  // 4..7 reserved and rejected loudly by the L2 when emitted). Bits [31:16]
  // and the per-request reserved encodings are loud-fault: a reserved control
  // write keeps the previous controls with sticky status/fault count/last
  // raw word; a reserved hint emitted to the L2 raises the L2X sideband
  // sticky fault/reject counters and completes with the global-policy
  // fallback. Bit 14 clears the sticky control fault (W1P); bit 15 clears
  // the emission counters (W1P).
  val MEMHINT_BASE = 0x28a0
  val MEMHINT_CAP = 0x28a0          // RO [0] built, bit1 CP COPY/FILL,
                                    //    bit2 DMA COPY/FILL, [15:8] field
                                    //    width 3, [23:16] valid encodings 4,
                                    //    [31:24] version 1
  val MEMHINT_CTL = 0x28a4          // RW bit0 CP enable, bit1 DMA enable,
                                    //    [4:2] CP read policy, [7:5] CP write
                                    //    policy, [10:8] DMA read policy,
                                    //    [13:11] DMA write policy, bit14 clear
                                    //    control fault W1P, bit15 clear
                                    //    emission counters W1P; [31:16] reject
  val MEMHINT_STATUS = 0x28a8       // RO bit0 built, bit1 CP enable, bit2 DMA
                                    //    enable, bit3 sticky control fault,
                                    //    bit4..7 CP read/write and DMA
                                    //    read/write policy nonzero
  val MEMHINT_FAULTS = 0x28ac       // RO rejected control writes (sticky)
  val MEMHINT_LAST = 0x28b0         // RO last rejected raw control word
  val MEMHINT_CP_READ_REQS = 0x28b4 // RO emitted CP COPY/FILL read hints
  val MEMHINT_CP_WRITE_REQS = 0x28b8 // RO emitted CP COPY/FILL write hints
  val MEMHINT_DMA_READ_REQS = 0x28bc // RO emitted DMA COPY/FILL read hints
  val MEMHINT_DMA_WRITE_REQS = 0x28c0 // RO emitted DMA COPY/FILL write hints
  val MEMHINT_END = 0x28c4

  // G4.4.4c opt-in bounded ATS/PRI-style page-request and invalidation
  // service window (0x28c4..0x28ff, 15 32-bit registers; last word 0x28fc,
  // end sentinel 0x2900). It occupies the assigned free reservation directly
  // after MEMHINT (ends 0x28c4) and is disjoint from every earlier window.
  // Default builds elaborate no module, read zero in this window and ignore
  // writes; the opt-in `AURORA_ATS_PRI=1` profile elaborates `AtsPri` with
  // `ATSPRI_CTL.bit0` reset clear and coordinates PRGI invalidations with the
  // SharedMmu/TlbInvalidation/graphics/device-IOMMU flush paths. See
  // docs/mmu-integration.md §12.
  val ATSPRI_BASE = 0x28c4
  val ATSPRI_CAP = 0x28c4             // RO capability/geometry/version
  val ATSPRI_CTL = 0x28c8             // RW bit0 enable, bit1 hold, bit2 IRQ en
  val ATSPRI_DOORBELL = 0x28cc        // W1P bit0 enqueue current descriptor
  val ATSPRI_DESC = 0x28d0            // RW opcode/access/perm/form/scope/
                                      //    ASID/VMID/user/reserved
  val ATSPRI_VA_LO = 0x28d4           // RW descriptor VA[31:0]
  val ATSPRI_VA_HI = 0x28d8           // RW descriptor VA[63:32]
  val ATSPRI_RANGE_TIMEOUT = 0x28dc   // RW [7:0] pages, [23:8] timeout,
                                      //    [27:24] max retries, [31:28] rsvd
  val ATSPRI_STATUS = 0x28e0          // RO en/busy/idle/hold/irq/retry/state
  val ATSPRI_QUEUE = 0x28e4           // RO count/tail/head/peak
  val ATSPRI_COMPLETED = 0x28e8       // RO retired descriptors
  val ATSPRI_COUNTERS = 0x28ec        // RO PRG/PRGI ok, timeouts, retries
  val ATSPRI_EVENTS = 0x28f0          // RO faults, rejects, backpressure, stale
  val ATSPRI_LAST_COMPLETION = 0x28f4 // RO seq/op/scope/resp/stale/epoch
  val ATSPRI_LAST_FAULT = 0x28f8      // RO code/seq/op/scope/terminal/attempt
  val ATSPRI_IRQ = 0x28fc             // RW mask [1:0], W1C pending [9:8]
  val ATSPRI_END = 0x2900
  val ATSPRI_CAP_VALUE = 0x014004ff

  // G4.4.4d opt-in 48-bit/four-level VA, hardware A/D, nested two-stage and
  // scanout translation window (free disjoint 0x2a80..0x2abf, 16 words).
  // Default builds elaborate no Vaiommu service: reads return zero and
  // writes are ignored.
  val VAIOMMU_BASE = 0x2a80
  val VAIOMMU_CAP = 0x2a80
  val VAIOMMU_CTL = 0x2a84
  val VAIOMMU_CMD = 0x2a88
  val VAIOMMU_DESC = 0x2a8c
  val VAIOMMU_VA_LO = 0x2a90
  val VAIOMMU_VA_HI = 0x2a94
  val VAIOMMU_SATP1_LO = 0x2a98
  val VAIOMMU_SATP1_HI = 0x2a9c
  val VAIOMMU_SATP2_LO = 0x2aa0
  val VAIOMMU_SATP2_HI = 0x2aa4
  val VAIOMMU_CFG = 0x2aa8
  val VAIOMMU_RANGE = 0x2aac
  val VAIOMMU_STATUS = 0x2ab0
  val VAIOMMU_RESULT_LO = 0x2ab4
  val VAIOMMU_GPA_LO = 0x2ab8
  val VAIOMMU_DIAG = 0x2abc
  val VAIOMMU_END = 0x2ac0
  val VAIOMMU_CAP_VALUE = 0x014040ff

  // G4.4.4a opt-in bounded cross-engine coherent I/O invalidation and fence
  // broadcast coordinator window (0x25a0..0x25ff, 24 registers). Disjoint
  // from the A2h doorbell/MSI window (ends 0x2540), the G6.6q.3 shared L0T
  // window (starts 0x2600) and every earlier block. Default builds read zero
  // and ignore writes; the opt-in `AURORA_COH_IO=1` build elaborates
  // `CohIoCoordinator` with `COH_IO_CTL.bit0` reset clear. See
  // docs/mmu-integration.md §11.
  val COH_IO_BASE = 0x25a0
  val COH_IO_CAP = 0x25a0            // RO capability/geometry word
  val COH_IO_CTL = 0x25a4            // RW bit0 enable, bit1 hold ack, bit2 IRQ en
  val COH_IO_DOORBELL = 0x25a8       // W1P bit0 enqueue current descriptor
  val COH_IO_DESC = 0x25ac           // RW [1:0] cmd, [5:2] domain, [7:6] rsvd,
                                     //    [15:8] epoch, [23:16] master mask,
                                     //    [31:24] reserved zero
  val COH_IO_TIMEOUT = 0x25b0        // RW [15:0] wait cycles (0->1),
                                     //    [19:16] max retries, [31:20] reserved
  val COH_IO_FENCE_SEQ = 0x25b4      // RW 32-bit fence sequence captured on enqueue
  val COH_IO_FENCE_ACK = 0x25b8      // RO last cleanly completed fence sequence
  val COH_IO_STATUS = 0x25bc         // RO [0] en, [1] busy, [2] idle, [3] hold,
                                     //    [4] comp irq, [5] fault irq, [6] irq,
                                     //    [7] retrying, [11:8] active master id
  val COH_IO_QUEUE_COUNT = 0x25c0    // RO pending commands 0..4
  val COH_IO_QUEUE_SEQ = 0x25c4      // RO [7:0] tail seq, [15:8] ack seq
  val COH_IO_COMPLETED = 0x25c8      // RO retired commands (clean/stale/faulted)
  val COH_IO_INVALIDATES = 0x25cc    // RO clean invalidate commands applied
  val COH_IO_FLUSHES = 0x25d0        // RO clean flush commands applied
  val COH_IO_FENCES = 0x25d4         // RO clean fence commands applied
  val COH_IO_ACK_CP = 0x25d8         // RO accepted CP master acknowledgements
  val COH_IO_ACK_CU = 0x25dc         // RO accepted CU-master-group acknowledgements
  val COH_IO_ACK_MCU = 0x25e0        // RO accepted MCU master acknowledgements
  val COH_IO_ACK_DMA = 0x25e4        // RO accepted DMA master acknowledgements
  val COH_IO_TIMEOUTS = 0x25e8       // RO wait timeout events
  val COH_IO_FAULTS = 0x25ec         // RO fault events (rejects + timeouts)
  val COH_IO_LAST_FAULT = 0x25f0     // RO [7:0] code, [15:8] seq,
                                     //    [19:16] master, [23:20] domain,
                                     //    [25:24] cmd, bit26 terminal,
                                     //    [31:27] attempt
  val COH_IO_LAST_COMPLETION = 0x25f4 // RO [7:0] seq, [9:8] cmd,
                                      //    [13:10] domain, bit14 stale,
                                      //    bit15 faulted, bit16 exhausted,
                                      //    [20:17] retries used,
                                      //    [28:21] request epoch
  val COH_IO_EPOCH = 0x25f8          // RO [7:0] applied epoch, [15:8] last
                                     //    request epoch, [23:16] stale count,
                                     //    [31:24] total retries
  val COH_IO_IRQ = 0x25fc            // RW [1:0] mask, W1C [9:8] clear pending
  val COH_IO_END = 0x2600
  val COH_IO_CAP_VALUE = 0x010f04ff

  // S5.x coarse memory/coherence/DRAM fabric combined evidence/control
  // window (0x2ac0..0x2aff, 16 32-bit words). This is the disjoint free
  // reservation assigned to the memfabric task; every earlier window ends at
  // or below 0x2ac0 (batch 13 windows: 0x2ac0..0x2aff). Default builds read
  // zero and ignore writes. Writes are validated loudly: reserved bits/fields
  // latch a sticky fault, fault count and last raw word while the previous
  // controls stay unchanged.
  val FABRIC_BASE = 0x2ac0
  val FABRIC_CAP = 0x2ac0            // RO [4:0] slice flags, [11:8] version 1
  val FABRIC_CTL = 0x2ac4            // RW bit0 fabric snoop mode, bit1 general
                                     //    compression enable, bit2 clear fault
  val FABRIC_STATUS = 0x2ac8         // RO [0] memctl busy, [1] refresh active,
                                     //    [7:4] open-row mask, [8] snoop active,
                                     //    [9] l1 write-back built, [10] fabric
                                     //    mode, bit16 sticky fault
  val FABRIC_FAULTS = 0x2acc         // RO rejected writes + fabric faults
  val FABRIC_LAST = 0x2ad0           // RO last rejected raw control word
  val FABRIC_SNOOP_ADDR_LO = 0x2ad4  // RW snoop line address [31:0]
  val FABRIC_SNOOP_ADDR_HI = 0x2ad8  // RW snoop line address [39:32], [31:8]
                                     //    reserved (rejected loudly)
  val FABRIC_MEMCTL_PACK = 0x2adc    // RO [7:0] peak outstanding, [15:8] max
                                     //    queue, [23:16] reordered grants low8,
                                     //    [31:24] fairness picks low8
  val FABRIC_MEMCTL_BANK_WAIT = 0x2ae0 // RO cycles requests waited on busy bank
  val FABRIC_SNOOPS = 0x2ae4         // RO completed fabric SNOOP commands
  val FABRIC_POLICY_EMITS = 0x2ae8   // RO shader in-instruction policy emits
  val FABRIC_L1_WRITEBACKS = 0x2aec  // RO L1D write-back operations issued
  val FABRIC_L1_EVICTIONS = 0x2af0   // RO dirty L1D evictions/writebacks
  val FABRIC_COMP_GENERAL = 0x2af4   // RO general compressed backing writes
  val FABRIC_COMP_FAULTS = 0x2af8    // RO compressed backing metadata faults
  val FABRIC_COMP_ADDR = 0x2afc      // RW metadata-inject target address low32
  val FABRIC_END = 0x2b00
  val FABRIC_CAP_VALUE = 0x0000011f
  val A2F_VERSION_VALUE = 0x00010000L
  // A3b pipelined L2/fabric evidence window (0x16c0..0x16df), in the free tail
  // after the conditional-rendering and firmware scheduler windows. The
  // per-slice slots at 0x1460 also expose words 5..7 (busy cycles, peak
  // outstanding and response cycles) for each slice.
  val L2_PIPE_BASE = 0x16c0
  val L2_PIPE_CFG = 0x16c0          // RO bit0 pipe enabled, [7:4] depth,
                                    //    [12:8] configured slices (5 bits)
  val L2_PIPE_MAX_OUT = 0x16c4      // RO peak external transactions in flight
  val L2_PIPE_BUSY_CYCLES = 0x16c8  // RO cycles with >=1 external txn in flight
  val L2_PIPE_RESP_CYCLES = 0x16cc  // RO summed issue-to-response latency
  val L2_PIPE_RESP_COUNT = 0x16d0   // RO completed external responses
  val L2_PIPE_INFLIGHT_CYCLES = 0x16d4 // RO sum of in-flight count per cycle
  val L2_PIPE_CONFLICT_STALLS = 0x16d8 // RO cycles head blocked by same-line/atomic ordering
  val L2_PIPE_DEPTH_STALLS = 0x16dc // RO cycles head blocked on full/pipe depth
  val L2_PIPE_END = 0x16e0

  // A2 firmware queue scheduler evidence window (0x1680..0x16af), in the
  // free tail after the packet-stream block. Firmware-owned counters/mirrors
  // written by the MCU scheduler and read by the host.
  val MCU_SCHED_BASE = 0x1680
  val MCU_SCHED_STATE = 0x1680        // RO [0] enabled, [7:4] active q,
                                      //    [11:8] last done, [15:12] last dispatch,
                                      //    [19:16] CP context owner mask
  val MCU_SCHED_SUBMITS = 0x1684      // RO queue doorbells accepted
  val MCU_SCHED_DISPATCHES = 0x1688   // RO queue dispatches to the CP
  val MCU_SCHED_COMPLETIONS = 0x168c  // RO completed queues
  val MCU_SCHED_PREEMPTIONS = 0x1690  // RO honored workgroup-boundary preemptions
  val MCU_SCHED_FAULTS = 0x1694       // RO faulted queues
  val MCU_SCHED_QSTATE = 0x1698       // RO 4-bit state per queue, 8 queues
  val MCU_SCHED_ORDER = 0x169c        // RO last 8 dispatch queue ids, 4 bits each
  val MCU_SCHED_CP_IRQS = 0x16a0      // RO CP IRQ events observed by scheduler
  val MCU_SCHED_LAST_FAULT = 0x16a4   // RO [7:0] queue, [15:8] CP fault code
  val MCU_SCHED_PREEMPT_INFO = 0x16a8 // RO [7:0] queue, [15:8] saved WG,
                                      //    [23:16] CP preempt status
  val MCU_SCHED_PREEMPT_CYCLES = 0x16ac // RO last CP preempt drain cycles
  val MCU_SCHED_END = 0x16b0

  // GPU firmware/front-end MCU window (0x02c0..0x02ff). This is the 16-register
  // host interface to the PicoRV32 control processor: boot/reset, firmware RAM
  // download, mailbox, IRQ, context/preemption, and the GPU-memory aperture
  // base. The MCU can also own the CP configuration (`MCU_CTL.cp_owner`);
  // see docs/11-gpu-mcu.md for the full firmware/control-plane ABI.
  val MCU_BASE = 0x02c0
  val MCU_CTL = 0x02c0        // RW bit0 enable/boot, bit1 reset, bit2 clear trap,
                              //    bit3 CP-ownership handover
  val MCU_STATUS = 0x02c4     // RO bit0 enabled, bit1 fw_ready, bit2 trap,
                              //    bit3 command pending, bit4 reply pending,
                              //    bit5 host IRQ, bit6 MCU IRQ, bit7 CP owner
  val MCU_HEARTBEAT = 0x02c8  // RO firmware heartbeat
  val MCU_MBOX_IN = 0x02cc    // RW host -> MCU command argument
  val MCU_MBOX_IN_CTL = 0x02d0 // RW write bit0=1, opcode in [15:8]
  val MCU_MBOX_OUT = 0x02d4   // RO MCU -> host reply argument
  val MCU_MBOX_OUT_CTL = 0x02d8 // RO bit0 valid, bit1 error, [15:8] status;
                              //    write bit0=1 to clear
  val MCU_IRQ_STATUS = 0x02dc // RO bit0 command, bit1 reply, bit2 trap
  val MCU_IRQ_MASK = 0x02e0   // RW bit0 MCU IRQ to core, bit1 host IRQ
  val MCU_RAM_ADDR = 0x02e4   // RW firmware SRAM byte address (word aligned)
  val MCU_RAM_DATA = 0x02e8   // RW firmware SRAM load data
  val MCU_RAM_WE = 0x02ec     // W1P write RAM_DATA at RAM_ADDR and auto-increment
  val MCU_MEM_BASE_LO = 0x02f0 // RW GPU aperture base [31:0]
  val MCU_MEM_BASE_HI = 0x02f4 // RW GPU aperture base [39:32]
  val MCU_CONTEXT = 0x02f8    // RO current context [15:0], switches [31:16]
  val MCU_PREEMPT = 0x02fc    // W1P bit0 request switch; RO bit0 pending,
                              //    bit1 acknowledged
  val MCU_END = 0x0300

  // G7.4 MCU idle/power and interrupt-diagnostics window (0x1520..0x155f).
  // The original 16-register MCU window above is full and the G7.4 evidence
  // needs full 32-bit counters, so this second small aperture follows the L2
  // slice and early-Z windows (which end at 0x14f4). It is RTL/firmware only; the gem5
  // functional MCU model keeps the original window. See docs/11-gpu-mcu.md §3.5.
  val MCU_EXT_BASE = 0x1520
  val MCU_EXT_IDLE_CTL = 0x1520       // RW bit0 enable, [15:8] quiet threshold
  val MCU_EXT_IDLE_STATUS = 0x1524    // RO bit0 idle, bit1 wake pending,
                                      //    bit2 clock-gated model, [7:4] state
  val MCU_EXT_IDLE_COUNT = 0x1528     // RO idle entries
  val MCU_EXT_WAKE_COUNT = 0x152c     // RO idle exits caused by a wake event
  val MCU_EXT_IDLE_CYCLES = 0x1530    // RO MCU cycles spent idle
  val MCU_EXT_WAKE_LAT_LAST = 0x1534  // RO cycles from wake event to idle exit
  val MCU_EXT_WAKE_LAT_MAX = 0x1538   // RO worst observed wake latency
  val MCU_EXT_IRQ_NEST_MAX = 0x153c   // RO deepest software nested IRQ depth
  val MCU_EXT_IRQ_COUNT = 0x1540      // RO handler entries
  val MCU_EXT_IRQ_PENDING_NEST = 0x1544 // RO IRQs that arrived during a handler
  val MCU_EXT_IRQ_LOST = 0x1548       // RO commands/IRQs dropped (must stay 0)
  val MCU_EXT_IRQ_ORDER = 0x154c      // RO last four IRQ sources, 2 bits each
  val MCU_EXT_CP_BUSY_MASK = 0x1550   // RO context-activity bitmask (per CP ring)
  val MCU_EXT_IRQ_NESTED_TOTAL = 0x1554 // RO nested dispatches serviced
  val MCU_EXT_BOOT_INFO = 0x1558      // RO firmware version / update status
  val MCU_EXT_END = 0x155c

  // G7.4 service-split ownership/access-control and isolated evidence window
  // (0x2780..0x27df), in the assigned disjoint tail after the scalar export
  // window. Two logical service channels (PM power/clock, SEC update/security)
  // have independent ownership, one-shot authorization, state, counters and
  // fault evidence; see docs/11-gpu-mcu.md §3.1j/§4.9.
  val G74_BASE = 0x2780
  val G74_CAP = 0x2780                // RO [7:0] version=1, [11:8] services=2,
                                      //    [15:12] regs/service=10,
                                      //    [23:16] owner bits=8
  val G74_STATUS = 0x2784             // RO [0] pm locked, [1] sec locked,
                                      //    [2] pm auth pending, [3] sec auth,
                                      //    [4] pm fault latched, [5] sec fault
  val G74_RESERVED0 = 0x2788          // RO reserved zero
  val G74_RESERVED1 = 0x278c          // RO reserved zero
  val G74_PM_STATE = 0x2790           // RO [0] locked, [1] auth pending,
                                      //    [2] fault latched, [15:8] owner,
                                      //    [23:16] last error, [31:24] last op
  val G74_PM_COUNTERS = 0x2794        // RO [7:0] accepted, [15:8] rejected,
                                      //    [23:16] faults, [31:24] auth grants
  val G74_PM_LAST_ACCEPT = 0x2798     // RO [7:0] op, [15:8] status,
                                      //    [23:16] service id
  val G74_PM_LAST_ACCEPT_ARG = 0x279c // RO last accepted command argument
  val G74_PM_LAST_REJECT = 0x27a0     // RO [7:0] op, [15:8] error,
                                      //    [23:16] source, [31:24] service id
  val G74_PM_LAST_REJECT_ARG = 0x27a4 // RO last rejected command argument
  val G74_PM_LAST_FAULT = 0x27a8      // RO [7:0] code, [15:8] op,
                                      //    [23:16] service id, [31:24] source
  val G74_PM_DOMAIN_STATE = 0x27ac    // RO functional PWR_CTL value
  val G74_PM_LAST_AUTH = 0x27b0       // RO [7:0] result, [15:8] owner,
                                      //    [31:24] service id
  val G74_PM_RESERVED = 0x27b4        // RO reserved zero
  val G74_SEC_STATE = 0x27b8          // RO same layout as PM_STATE
  val G74_SEC_COUNTERS = 0x27bc       // RO same layout as PM_COUNTERS
  val G74_SEC_LAST_ACCEPT = 0x27c0    // RO same layout as PM_LAST_ACCEPT
  val G74_SEC_LAST_ACCEPT_ARG = 0x27c4
  val G74_SEC_LAST_REJECT = 0x27c8
  val G74_SEC_LAST_REJECT_ARG = 0x27cc
  val G74_SEC_LAST_FAULT = 0x27d0
  val G74_SEC_DOMAIN_STATE = 0x27d4   // RO [7:0] active ver, [15:8] floor,
                                      //    [23:16] last status, [31:24] slot
  val G74_SEC_LAST_AUTH = 0x27d8
  val G74_SEC_RESERVED = 0x27dc       // RO reserved zero
  val G74_END = 0x27e0
  val G74_CAP_VALUE = 0x0008A201L

  // G7.4b bounded scatter-gather multi-ring hardware completion-queue
  // writer/DMA window (0x2b40..0x2b7f, 16 registers). The engine shares the
  // existing ProtectedDoorbell line master and is disabled at reset, so the
  // default profile and every checked-in cycle contract are unchanged. Four
  // independent power-of-two rings accept DMA records described by a
  // contiguous array of 32-byte scatter-gather entries in device memory.
  val CQ_BASE = 0x2b40
  val CQ_CAP = 0x2b40                // RO version/rings/max words/max entries
  val CQ_CTL = 0x2b44                // RW bit0 enable, bit1 irq enable;
                                     //    W1P bit2 clear fault, bit3 clear irq,
                                     //    bit4 abort, bit5 wipe selected ring,
                                     //    bit6 wipe all rings, bit7 reset engine
  val CQ_STATUS = 0x2b48             // RO enable/busy/fault/irq/done/aborted,
                                     //    ring irq/full masks, last ring
  val CQ_FAULTS = 0x2b4c             // RO cumulative control/config/SG faults
  val CQ_LAST_FAULT = 0x2b50         // RO [7:0] code, [15:8] source,
                                     //    [23:16] ring/sel, [31:24] detail
  val CQ_FAULT_ADDR_LO = 0x2b54      // RO offending guest/physical address low
  val CQ_FAULT_ADDR_HI = 0x2b58      // RO offending address high
  val CQ_FAULT_DATA = 0x2b5c         // RO offending value/word/length
  val CQ_RING_SEL = 0x2b60           // RW selected ring 0..3
  val CQ_RING_BASE_LO = 0x2b64       // RW selected ring base low
  val CQ_RING_BASE_HI = 0x2b68       // RW selected ring base high (must be 0)
  val CQ_RING_CFG = 0x2b6c           // RW selected ring size bytes (pow2 64..64K)
  val CQ_RING_STATE = 0x2b70         // RO selected ring: tail bytes[15:0],
                                     //    record count[31:16]
  val CQ_SG_ADDR_LO = 0x2b74         // RW SG list base low (32-byte aligned)
  val CQ_SG_ADDR_HI = 0x2b78         // RW SG list base high (must be 0)
  val CQ_SG_CTL = 0x2b7c             // W count[4:0] 1..16 submit; read
                                     //    submitted[15:0] | last latency[31:16]
  val CQ_END = 0x2b80
  val CQ_CAP_VALUE = 0x00108401L

  // Core pipeline-statistics hardware counter window (0x2c00..0x2c17),
  // assigned after the CQ block. PS_ADDR is the base of the packed u64 query
  // result, PS_MASK the enabled VkQueryPipelineStatisticFlagBits mask, PS_KIND
  // selects the host launch stage (0 none, 1 compute, 2 vertex, 3 fragment),
  // and PS_CMD writes bit0 = add pending counters, bit1 = zero PS_ZERO_WORDS
  // results, bit2 = clear pending/status. The PipelineStats module performs
  // the device-memory read-modify-write/strobe writes.
  val PS_BASE = 0x2c00
  val PS_ADDR = 0x2c00            // RW packed result base address
  val PS_MASK = 0x2c04            // RW 11-bit pipeline-statistics mask
  val PS_KIND = 0x2c08            // RW host kernel stage kind (0..3)
  val PS_CMD = 0x2c0c             // W1P bit0 add, bit1 zero, bit2 clear
  val PS_ZERO_WORDS = 0x2c10      // RW u64 words to zero on PS_CMD.bit1
  val PS_STATUS = 0x2c14          // RO bit0 busy, bit1 done, bit2 fault
  val PS_END = 0x2c18

  // Hardware protected-device-memory range table and access filter window
  // (0x2f00..0x2f3f, 16 registers). The top-only ProtectedMemory module sits
  // between the memory arbiter and the L2/external path; it is combinational
  // pass-through while CTL.bit0 is clear (reset default), so all default
  // cycle/ABI contracts are unchanged.
  val PMEM_BASE = 0x2f00
  val PMEM_CAP = 0x2f00           // RO "PM" | ranges 64 | version 1
  val PMEM_CTL = 0x2f04           // RW bit0 enable, bit1 force protected,
                                  //    bit2 CP ctx-mask mode, bit3 W1P clear
  val PMEM_STATUS = 0x2f08        // RO enable/force/ctx/fault/valid-range count
  val PMEM_FAULTS = 0x2f0c        // RO cumulative config + access faults
  val PMEM_LAST_FAULT = 0x2f10    // RO [7:0] code, [15:8] source,
                                  //    bit16 write, [23:17] detail
  val PMEM_FAULT_ADDR_LO = 0x2f14 // RO faulting line address [31:0]
  val PMEM_FAULT_ADDR_HI = 0x2f18 // RO faulting line address [63:32]
  val PMEM_FAULT_DATA = 0x2f1c    // RO raw config write data
  val PMEM_RANGE_SEL = 0x2f20     // RW selected range 0..63
  val PMEM_RANGE_BASE_LO = 0x2f24 // RW selected range base [31:0] (staged)
  val PMEM_RANGE_BASE_HI = 0x2f28 // RW selected range base [63:32] (staged)
  val PMEM_RANGE_SIZE = 0x2f2c    // RW selected range size bytes (staged)
  val PMEM_RANGE_CMD = 0x2f30     // W bit0 commit, bit1 clear (read 0)
  val PMEM_RANGE_STATE = 0x2f34   // RO selected range valid
  val PMEM_CTX_PROT_MASK = 0x2f38 // RW protected CP context bitmask
  val PMEM_RESERVED = 0x2f3c      // RO 0, writes ignored
  val PMEM_END = 0x2f40
  val PMEM_CAP_VALUE = 0x504d4001L

  // Per-CU window offsets (relative to PERF_CU_BASE + 0x100*cu).
  val PERF_CU_CYCLES = 0x0000
  val PERF_CU_WARPS_ACTIVE = 0x0004
  val PERF_CU_ISSUED = 0x0008
  val PERF_CU_ISSUE_SLOTS = 0x000c
  val PERF_CU_SCHED_BUBBLE = 0x0010
  val PERF_CU_MEM_STALL = 0x0014
  val PERF_CU_BAR_STALL = 0x0018
  val PERF_CU_FETCH_STALL = 0x001c
  val PERF_CU_EXEC_CYCLES = 0x0020
  val PERF_CU_BRANCHES = 0x0024
  val PERF_CU_FP_INSTS = 0x0028
  val PERF_CU_MEM_INSTS = 0x002c
  val PERF_CU_ALU_INSTS = 0x0030
  val PERF_CU_MISC_INSTS = 0x0034
  val PERF_CU_MMA_INSTS = 0x0038
  val PERF_CU_TEX_INSTS = 0x003c
  val PERF_CU_SYS_INSTS = 0x0040
  val PERF_CU_WG_DONE = 0x0044
  val PERF_CU_WARP_ISSUED = 0x0048 // [0x0048..0x0064]: 8 warp counters
  val PERF_CU_TRACE_COUNT = 0x0068
  val PERF_CU_TRACE_CAP = 0x006c
  val PERF_CU_TRACE_OVERFLOW = 0x0070
  val PERF_CU_TRACE_INDEX = 0x0074  // RW trace-read index
  val PERF_CU_TRACE_WG = 0x0078     // RO trace entry wgId
  val PERF_CU_TRACE_KERNEL = 0x007c // RO trace entry kernel|flags<<8
  val PERF_CU_TRACE_START_LO = 0x0080
  val PERF_CU_TRACE_START_HI = 0x0084
  val PERF_CU_TRACE_END_LO = 0x0088
  val PERF_CU_TRACE_END_HI = 0x008c
  val PERF_CU_PC_INDEX = 0x0090     // RW PC-table index
  val PERF_CU_PC_TAG = 0x0094       // RO PC of the indexed hotspot entry
  val PERF_CU_PC_COUNT = 0x0098     // RO executed-instruction count of that PC
  val PERF_CU_PC_ENTRIES = 0x009c   // RO number of valid hotspot entries
  val PERF_CU_L1_READ_REQS = 0x00a0
  val PERF_CU_L1_READ_HITS = 0x00a4
  val PERF_CU_L1_WRITE_REQS = 0x00a8
  val PERF_CU_L1_ATOMIC_REQS = 0x00ac
  val PERF_CU_L1_MEM_REQS = 0x00b0
  val PERF_CU_L1_MEM_BYTES = 0x00b4
  val PERF_CU_I_REQS = 0x00b8
  val PERF_CU_I_HITS = 0x00bc
  val PERF_CU_I_MEM_REQS = 0x00c0
  val PERF_CU_I_MEM_BYTES = 0x00c4
  // G3.1 scoreboard / scheduler and G3.6 shared-memory bank counters.
  val PERF_CU_SB_DISPATCHES = 0x00c8
  val PERF_CU_SB_COMPLETES = 0x00cc
  val PERF_CU_SB_PENDING = 0x00d0
  val PERF_CU_SB_MAX_PENDING = 0x00d4
  val PERF_CU_SCHED_ELIGIBLE = 0x00d8
  val PERF_CU_SCHED_GRANTS = 0x00dc
  val PERF_CU_SMEM_BANK_CONFLICTS = 0x00e0
  val PERF_CU_SMEM_BANK_ACCESSES = 0x00e4
  val PERF_CU_SMEM_BANK_CYCLES = 0x00e8
  val PERF_CU_SMEM_WARP_ACCESSES = 0x00ec
  // G6.6b per-CU texture-unit counters.
  val PERF_CU_TMU_REQS = 0x00f0
  val PERF_CU_TMU_HITS = 0x00f4
  val PERF_CU_TMU_MISSES = 0x00f8
  val PERF_CU_TMU_TEXELS = 0x00fc

  val MAGIC_VALUE = 0x4155524fL // "AURO"
  val VERSION_VALUE = 0x00010000L
}
