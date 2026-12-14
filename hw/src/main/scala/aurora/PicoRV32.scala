package aurora

import chisel3._
import chisel3.util._
import chisel3.experimental.{IntParam, Param}

/** PicoRV32 as a Chisel BlackBox.
  *
  * The core itself is **not** vendored: it is the pinned git submodule at
  * `thirdparty/picorv32` (YosysHQ/picorv32, ISC license) and the RTL build
  * adds `thirdparty/picorv32/picorv32.v` to the Verilator file list.  The
  * BlackBox only declares the ports this design uses; PCPI and the look-ahead
  * interface are tied off by [[GpuMcu]].
  *
  * This is the GPU-internal firmware/front-end processor, not a host CPU: it
  * boots from its private 16 KiB SRAM, owns the GPU context/scheduler state,
  * and drives the command processor ring through the MMIO window described in
  * `docs/11-gpu-mcu.md`.
  */
class PicoRV32Core extends BlackBox(Map(
  "ENABLE_COUNTERS" -> IntParam(1),
  "ENABLE_COUNTERS64" -> IntParam(1),
  "ENABLE_REGS_16_31" -> IntParam(1),
  "ENABLE_REGS_DUALPORT" -> IntParam(1),
  "LATCHED_MEM_RDATA" -> IntParam(0),
  "TWO_STAGE_SHIFT" -> IntParam(1),
  "BARREL_SHIFTER" -> IntParam(0),
  "TWO_CYCLE_COMPARE" -> IntParam(0),
  "TWO_CYCLE_ALU" -> IntParam(0),
  "COMPRESSED_ISA" -> IntParam(0),
  "CATCH_MISALIGN" -> IntParam(1),
  "CATCH_ILLINSN" -> IntParam(1),
  "ENABLE_PCPI" -> IntParam(0),
  "ENABLE_MUL" -> IntParam(0),
  "ENABLE_FAST_MUL" -> IntParam(0),
  "ENABLE_DIV" -> IntParam(0),
  "ENABLE_IRQ" -> IntParam(1),
  "ENABLE_IRQ_QREGS" -> IntParam(1),
  "ENABLE_IRQ_TIMER" -> IntParam(0),
  "ENABLE_TRACE" -> IntParam(0),
  "REGS_INIT_ZERO" -> IntParam(1),
  "MASKED_IRQ" -> IntParam(BigInt(0)),
  "LATCHED_IRQ" -> IntParam(BigInt("ffffffff", 16)),
  "PROGADDR_RESET" -> IntParam(BigInt(0)),
  "PROGADDR_IRQ" -> IntParam(BigInt(0x10)),
  "STACKADDR" -> IntParam(BigInt(0x3f00))
)) {
  override def desiredName = "picorv32"

  val io = IO(new Bundle {
    val clk = Input(Clock())
    val resetn = Input(Bool())
    val trap = Output(Bool())

    // Native memory bus (valid/ready handshake; address stays stable until
    // mem_ready). PicoRV32 holds mem_valid until the response is accepted.
    val mem_valid = Output(Bool())
    val mem_instr = Output(Bool())
    val mem_ready = Input(Bool())
    val mem_addr = Output(UInt(32.W))
    val mem_wdata = Output(UInt(32.W))
    val mem_wstrb = Output(UInt(4.W))
    val mem_rdata = Input(UInt(32.W))

    // Look-ahead interface (unused by GpuMcu; declared so the Verilog port is
    // connected rather than dangling).
    val mem_la_read = Output(Bool())
    val mem_la_write = Output(Bool())
    val mem_la_addr = Output(UInt(32.W))
    val mem_la_wdata = Output(UInt(32.W))
    val mem_la_wstrb = Output(UInt(4.W))

    // PCPI (unused: RV32I only).
    val pcpi_valid = Output(Bool())
    val pcpi_insn = Output(UInt(32.W))
    val pcpi_rs1 = Output(UInt(32.W))
    val pcpi_rs2 = Output(UInt(32.W))
    val pcpi_wr = Input(Bool())
    val pcpi_rd = Input(UInt(32.W))
    val pcpi_wait = Input(Bool())
    val pcpi_ready = Input(Bool())

    // IRQ interface. irq is only asserted when the firmware enables it.
    val irq = Input(UInt(32.W))
    val eoi = Output(UInt(32.W))

    // Optional trace interface (disabled by parameter).
    val trace_valid = Output(Bool())
    val trace_data = Output(UInt(36.W))
  })
}

/** CP configuration owned by the MCU while `MCU_CTL.cp_owner` is set.
  *
  * G7 exposes all hardware ring contexts to firmware. The MCU programs one
  * context at a time through its existing CP register shadow plus
  * `CP_CTX_SEL`; `rings` carries the complete per-context configuration to
  * `AuroraTop`, which muxes it with the host's per-context CSR bank.
  */
class McuCpCtrl(c: AuroraConfig) extends Bundle {
  val rings = Vec(c.cpContexts, new CpRingConfig(c))
  /** Context selected by the firmware CP shadow window. */
  val ctxSel = UInt(log2Ceil(c.cpContexts).W)
}

/** Read-only CP status observed by the MCU scheduler/firmware. */
class McuCpStatus(c: AuroraConfig) extends Bundle {
  val rings = Vec(c.cpContexts, new CpRingStatus)
  val ropPassed = UInt(32.W)
  /** Context currently executing a command (diagnostics). */
  val activeCtx = UInt(log2Ceil(c.cpContexts).W)
  /** Per-context workgroup-boundary preemption evidence (G7.7). */
  val preemptProgress = Vec(c.cpContexts, UInt(32.W))
  val preemptSavedWg = Vec(c.cpContexts, UInt(32.W))
  val preemptStatus = Vec(c.cpContexts, UInt(8.W))
  val preemptCycles = Vec(c.cpContexts, UInt(32.W))
}
