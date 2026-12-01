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
  val DBG_PC_HIST = 0x00e0
  val DBG_INST_HIST = 0x0100
  val RASTER_DBG0 = 0x01c0
  val RASTER_DBG1 = 0x01c4
  val RASTER_DBG2 = 0x01c8
  val RASTER_DBG3 = 0x01cc
  val ARB_DBG = 0x01d0
  val MAGIC_VALUE = 0x4155524fL // "AURO"
  val VERSION_VALUE = 0x00010000L
}
