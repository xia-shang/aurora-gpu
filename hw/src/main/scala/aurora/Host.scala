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
  val SCRATCH0 = 0x0040
  val DBG_PC = 0x0060
  val DBG_STATE = 0x0064
  val DBG_INST_LO = 0x0068
  val DBG_INST_HI = 0x006c
  val DBG_ACTIVE = 0x0070
  val DBG_FLAGS = 0x0074
  val DBG_SCHED0 = 0x00a0
  val DBG_SCHED1 = 0x00a4
  val MAGIC_VALUE = 0x4155524fL // "AURO"
  val VERSION_VALUE = 0x00010000L
}
