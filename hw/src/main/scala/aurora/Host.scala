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
  val MMU_ENABLE = 0x01e0       // RW bit0: 1 = translation active (SATP MODE selects Sv39/bare)
  val MMU_SATP_LO = 0x01e4      // RW satp[31:0] (root PPN)
  val MMU_SATP_HI = 0x01e8      // RW satp[63:32] (MODE in [31:28])
  val MMU_FLUSH = 0x01ec        // W1P: pulses a TLB/PWC flush to all CUs; also clears MMU_FAULT
  val MMU_FAULT = 0x01f0        // RO bit0 valid, bit16 write, [15:8] MMU detail, [31:24] ISA fault code
  val MMU_FAULT_ADDR_LO = 0x01f4 // RO faulting virtual address, low 32 bits
  val MMU_FAULT_ADDR_HI = 0x01f8 // RO faulting virtual address, high 32 bits
  val MAGIC_VALUE = 0x4155524fL // "AURO"
  val VERSION_VALUE = 0x00010000L
}
