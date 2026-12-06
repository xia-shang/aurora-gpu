package aurora

import chisel3._
import chisel3.util._

/** MCU-internal MMIO offsets (firmware view), relative to 0x4000_0000?  No:
  * the PicoRV32 address map is flat 32-bit and the window starts at 0x4000.
  *
  *   0x0000 - 0x3fff  private firmware SRAM (16 KiB, boot vector at 0)
  *   0x4000 - 0x40ff  MCU control/status + CP shadow (this object)
  *   0x8000_0000 +   GPU/system-memory aperture (256 MiB, base from
  *                    MCU_MEM_BASE, default 0 -> system addresses 0..256 MiB)
  */
object McuMmio {
  val STATUS = 0x00          // RO/RW: bit0 fw_ready; write bit0=1 sets ready
  val HEARTBEAT = 0x04       // RW: firmware heartbeat counter/value
  val MBOX_IN = 0x08         // RO: host command argument
  val MBOX_IN_CTL = 0x0c     // RO: bit0 valid, bits[15:8] opcode
  val MBOX_IN_ACK = 0x10     // W1P: clear the host command valid bit
  val MBOX_OUT = 0x14        // RW: reply argument
  val MBOX_OUT_SET = 0x18    // W1P: bit0 valid, bit1 error, [15:8] status
  val IRQ_STATUS = 0x1c      // RO: bit0 command pending, bit1 reply, bit2 trap
  val IRQ_CLEAR = 0x20       // W1P: bit0 clear command pending, bit1 reply IRQ
  val MEM_BASE_LO = 0x24     // RW: GPU aperture base [31:0]
  val MEM_BASE_HI = 0x28     // RW: GPU aperture base [39:32]
  val GPU_STATUS = 0x2c      // RO: AuroraTop STATUS (busy/done/fault)
  val GPU_LAUNCH = 0x30      // W1P: legacy direct-launch doorbell (bring-up)
  val CONTEXT_ID = 0x34      // RW: current GPU context id (software)
  val CONTEXT_SWITCHES = 0x38 // RW: completed context switches (software)
  val PREEMPT = 0x3c         // RO: bit0 host preemption request pending
  val PREEMPT_ACK = 0x40     // W1P: acknowledge a preemption request
  val CP_ENABLE = 0x44       // RW: CP enable shadow
  val CP_RING_BASE = 0x48    // RW: CP ring base [31:0]
  val CP_RING_BASE_HI = 0x4c // RW: CP ring base [39:32]
  val CP_RING_SIZE = 0x50    // RW: CP ring size in bytes
  val CP_RING_TAIL = 0x54    // RW: CP doorbell / producer offset
  val CP_RING_HEAD = 0x58    // RO: CP consumer offset
  val CP_FENCE_SEQ_LO = 0x5c // RW: host fence sequence low
  val CP_FENCE_SEQ_HI = 0x60 // RW: host fence sequence high
  val CP_FENCE_ACK_LO = 0x64 // RO: completed fence low
  val CP_FENCE_ACK_HI = 0x68 // RO: completed fence high
  val CP_IRQ_STATUS = 0x6c   // RO: CP sticky IRQ status
  val CP_IRQ_MASK = 0x70     // RW: CP IRQ mask
  val CP_IRQ_CLEAR = 0x74    // W1P: clear CP sticky IRQ status
  val CP_STATUS = 0x78       // RO: bit0 busy, bit1 fault, bit2 enable
  val CP_FAULT = 0x7c        // RO: CP 8-bit fault code
  val CP_CLEAR_FAULT = 0x80  // W1P: clear CP fault and resume at the same head
  val CP_ROP_PASSED = 0x84   // RO: fragments passed by the last CP ROP job
  val CP_OWNER = 0x88        // RO: bit0 = MCU owns the CP configuration
  val SCHED_STATE = 0x8c     // RW: firmware scheduler state (software)
  // G7: per-context CP window. The existing CP_RING_*/FENCE_*/STATUS/FAULT
  // registers above operate on the context selected here. Context 0 is the
  // reset default, so a firmware that never writes the selector keeps the
  // single-ring ABI.
  val CP_CTX_SEL = 0x90      // RW: selected context index (0..cpContexts-1)
  val CP_CTX_PRIORITY = 0x94 // RW: 2-bit scheduler priority of the selection
  val CP_CTX_PREEMPT = 0x98  // RW: bit0 boundary-first preempt of the selection
  val CP_CTX_RESET = 0x9c    // W1P: reset the selected context's runtime state
  val CP_CTX_COUNT = 0xa0    // RO: number of hardware ring contexts
}

/** GPU firmware/front-end processor subsystem.
  *
  * The MCU is a real GPU-internal control processor, not a register model:
  * PicoRV32 executes firmware from a private 16 KiB SRAM, owns the context /
  * scheduler state, can reconfigure the command processor and ring, ring the
  * doorbell, wait for fences, and observe CP faults/IRQs.  It also has a
  * 256 MiB aperture into GPU/system memory through the existing top-level
  * memory arbiter (so it can read descriptors/ring memory and firmware data
  * in place).
  *
  * Host <-> MCU interface:
  *   - a 16-register MMIO window (host map at 0x02c0..0x02ff) for boot, RAM
  *     load, mailbox, IRQ, context and preemption; and
  *   - a shared-memory mailbox ABI implemented by the firmware (see
  *     `sw/gpu-fw/gpu_mcu.h` and `docs/11-gpu-mcu.md`).
  *
  * When `MCU_CTL.cp_owner` is set, the CP configuration inputs come from the
  * MCU shadow registers instead of the host CP MMIO registers.  The host can
  * take ownership back at any time; the MCU keeps its shadow state.
  */
class GpuMcu(c: AuroraConfig, ramBytes: Int = 16 * 1024) extends Module {
  require(ramBytes >= 4096 && (ramBytes & (ramBytes - 1)) == 0,
    "firmware SRAM must be a power of two and at least 4 KiB")
  require(c.addrBits >= 32 && c.addrBits <= 64)

  val ramWords = ramBytes / 4
  val idxBits = log2Ceil(ramWords)
  val hiBaseBits = c.addrBits - 32
  val ramBytesU = ramBytes.U(32.W)

  val io = IO(new Bundle {
    /** Host CSR window (top gates it to the MCU address range). */
    val host = Flipped(new HostBus)
    /** Aperture into GPU/system memory, joined to the top-level arbiter. */
    val mem = new AuroraMemPort(c)
    /** CP configuration shadow (used when `cpOwner` is set). */
    val cp = Output(new McuCpCtrl(c))
    /** CP status observed by the firmware. */
    val cpStatus = Input(new McuCpStatus(c))
    /** MCU is the CP configuration owner. */
    val cpOwner = Output(Bool())
    /** Interrupt to the host (mailbox reply / trap; gated by IRQ_MASK). */
    val irq = Output(Bool())
    /** One-cycle legacy direct-launch doorbell (bring-up path). */
    val gpuLaunch = Output(Bool())
    /** AuroraTop legacy STATUS register (busy/done/fault). */
    val gpuStatus = Input(UInt(32.W))
    /** Sticky trap for debug visibility. */
    val dbgTrap = Output(Bool())
  })

  // ---------------------------------------------------------- host-visible state
  val enabled = RegInit(false.B)
  val fwReady = RegInit(false.B)
  val trapSeen = RegInit(false.B)
  val heartbeat = RegInit(0.U(32.W))
  val mboxInData = RegInit(0.U(32.W))
  val mboxInOpcode = RegInit(0.U(8.W))
  val mboxInValid = RegInit(false.B)
  val mboxOutData = RegInit(0.U(32.W))
  val mboxOutValid = RegInit(false.B)
  val mboxOutError = RegInit(false.B)
  val mboxOutStatus = RegInit(0.U(8.W))
  val irqToHost = RegInit(false.B)
  val irqMask = RegInit(0.U(32.W))
  val hostRamAddr = RegInit(0.U(32.W))
  val hostRamData = RegInit(0.U(32.W))
  val memBase = RegInit(0.U(c.addrBits.W))
  val cpOwner = RegInit(false.B)
  val preemptReq = RegInit(false.B)
  val preemptAck = RegInit(false.B)
  val contextId = RegInit(0.U(16.W))
  val contextSwitches = RegInit(0.U(16.W))

  // CP shadow registers. They mirror the host CP CSR window per hardware
  // context; the firmware selects a context with `CP_CTX_SEL` and programs
  // the same register names as before (context 0 by default).
  val nCpCtx = c.cpContexts
  val cpCtxBits = log2Ceil(nCpCtx)
  val cpCtxSel = RegInit(0.U(cpCtxBits.W))
  val cpEnable = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpRingBase = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(c.addrBits.W))))
  val cpRingSize = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(32.W))))
  val cpRingTail = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(32.W))))
  val cpFenceSeq = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(64.W))))
  val cpIrqMask = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(4.W))))
  val cpPriority = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(2.W))))
  val cpPreempt = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpIrqClearPulse = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpClearFaultPulse = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpResetPulse = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val gpuLaunchPulse = RegInit(false.B)

  // The host drives RAM_WE while the core is held in reset; the MCU owns the
  // RAM while running.  This wire is asserted by the host write decode below.
  val hostRamWe = WireDefault(false.B)

  // ------------------------------------------------------------- core wiring
  val core = Module(new PicoRV32Core)
  core.io.clk := clock
  core.io.resetn := !(reset.asBool) && enabled
  core.io.pcpi_wr := false.B
  core.io.pcpi_rd := 0.U(32.W)
  core.io.pcpi_wait := false.B
  core.io.pcpi_ready := false.B
  core.io.irq := Cat(mboxInValid && irqMask(0), 0.U(31.W))

  trapSeen := trapSeen || core.io.trap
  for (i <- 0 until nCpCtx) {
    cpIrqClearPulse(i) := false.B
    cpClearFaultPulse(i) := false.B
    cpResetPulse(i) := false.B
  }
  gpuLaunchPulse := false.B

  // ------------------------------------------------------------- host decode
  val hostSel = io.host.addr >= HostRegs.MCU_BASE.U(16.W) &&
    io.host.addr < HostRegs.MCU_END.U(16.W)

  val hostRdata = WireDefault(0.U(32.W))
  when(hostSel) {
    hostRdata := MuxLookup(io.host.addr, 0.U(32.W))(Seq(
      HostRegs.MCU_CTL.U(16.W) ->
        Cat(0.U(28.W), cpOwner, 0.U(2.W), enabled),
      HostRegs.MCU_STATUS.U(16.W) ->
        Cat(0.U(24.W), cpOwner, mboxInValid && irqMask(0), irqToHost,
            mboxOutValid, mboxInValid, trapSeen, fwReady, enabled),
      HostRegs.MCU_HEARTBEAT.U(16.W) -> heartbeat,
      HostRegs.MCU_MBOX_IN.U(16.W) -> mboxInData,
      HostRegs.MCU_MBOX_IN_CTL.U(16.W) ->
        Cat(0.U(16.W), mboxInOpcode, 0.U(7.W), mboxInValid),
      HostRegs.MCU_MBOX_OUT.U(16.W) -> mboxOutData,
      HostRegs.MCU_MBOX_OUT_CTL.U(16.W) ->
        Cat(0.U(16.W), mboxOutStatus, 0.U(6.W), mboxOutError, mboxOutValid),
      HostRegs.MCU_IRQ_STATUS.U(16.W) ->
        Cat(0.U(29.W), trapSeen, irqToHost, mboxInValid),
      HostRegs.MCU_IRQ_MASK.U(16.W) -> irqMask,
      HostRegs.MCU_RAM_ADDR.U(16.W) -> hostRamAddr,
      HostRegs.MCU_RAM_DATA.U(16.W) -> hostRamData,
      HostRegs.MCU_MEM_BASE_LO.U(16.W) -> memBase(31, 0),
      HostRegs.MCU_MEM_BASE_HI.U(16.W) ->
        Cat(0.U((32 - hiBaseBits).W), memBase(c.addrBits - 1, 32)),
      HostRegs.MCU_CONTEXT.U(16.W) -> Cat(contextSwitches, contextId),
      HostRegs.MCU_PREEMPT.U(16.W) -> Cat(0.U(30.W), preemptAck, preemptReq)
    ))
  }
  io.host.rdata := hostRdata
  io.host.ready := true.B

  when(io.host.valid && io.host.write && hostSel) {
    switch(io.host.addr) {
      is(HostRegs.MCU_CTL.U(16.W)) {
        when(io.host.wdata(0)) { enabled := true.B }
        when(io.host.wdata(1)) {
          enabled := false.B
          fwReady := false.B
          trapSeen := false.B
          heartbeat := 0.U
          mboxInValid := false.B
          mboxOutValid := false.B
          mboxOutError := false.B
          irqToHost := false.B
          preemptReq := false.B
          preemptAck := false.B
          cpOwner := false.B
        }
        when(io.host.wdata(2)) { trapSeen := false.B }
        cpOwner := io.host.wdata(3)
      }
      is(HostRegs.MCU_MBOX_IN.U(16.W)) { mboxInData := io.host.wdata }
      is(HostRegs.MCU_MBOX_IN_CTL.U(16.W)) {
        when(io.host.wdata(0)) {
          mboxInValid := true.B
          mboxInOpcode := io.host.wdata(15, 8)
        }
        when(io.host.wdata(1)) { mboxInValid := false.B }
      }
      is(HostRegs.MCU_MBOX_OUT_CTL.U(16.W)) {
        when(io.host.wdata(0)) {
          mboxOutValid := false.B
          irqToHost := false.B
        }
      }
      is(HostRegs.MCU_IRQ_MASK.U(16.W)) { irqMask := io.host.wdata }
      is(HostRegs.MCU_RAM_ADDR.U(16.W)) {
        hostRamAddr := Cat(io.host.wdata(29, 0), 0.U(2.W))
      }
      is(HostRegs.MCU_RAM_DATA.U(16.W)) { hostRamData := io.host.wdata }
      is(HostRegs.MCU_RAM_WE.U(16.W)) {
        when(!enabled) {
          hostRamWe := true.B
          hostRamAddr := hostRamAddr + 4.U
        }
      }
      is(HostRegs.MCU_MEM_BASE_LO.U(16.W)) {
        memBase := Cat(memBase(c.addrBits - 1, 32), io.host.wdata)
      }
      is(HostRegs.MCU_MEM_BASE_HI.U(16.W)) {
        memBase := Cat(io.host.wdata(hiBaseBits - 1, 0), memBase(31, 0))
      }
      is(HostRegs.MCU_PREEMPT.U(16.W)) {
        when(io.host.wdata(0)) {
          preemptReq := true.B
          preemptAck := false.B
        }
        when(io.host.wdata(1)) { preemptAck := false.B }
      }
    }
  }

  // ----------------------------------------------------------- private SRAM
  // Four byte-lane memories: combinational read, masked (byte-strobed) write.
  // A production implementation would use a registered-read block RAM; the
  // board-level contract (PicoRV32 mem_valid/mem_ready) is identical.
  val ram0 = Mem(ramWords, UInt(8.W))
  val ram1 = Mem(ramWords, UInt(8.W))
  val ram2 = Mem(ramWords, UInt(8.W))
  val ram3 = Mem(ramWords, UInt(8.W))

  val memAddr = core.io.mem_addr
  val memValid = core.io.mem_valid
  val isLocal = memAddr < ramBytesU
  val isMmio = memAddr >= 0x4000.U(32.W) && memAddr < 0x4100.U(32.W)
  val isExt = memAddr >= "h80000000".U(32.W)
  val isUnknown = !isLocal && !isMmio && !isExt

  val ramIdx = memAddr(idxBits + 1, 2)
  val ramRdata = Cat(ram3.read(ramIdx), ram2.read(ramIdx),
                     ram1.read(ramIdx), ram0.read(ramIdx))

  // ------------------------------------------------------------ MCU MMIO
  val mmioOff = memAddr(7, 0)
  val cpSelStatus = io.cpStatus.rings(cpCtxSel)
  val anyCpBusy = io.cpStatus.rings.map(_.busy).reduce(_ || _)
  val mmioRdata = MuxLookup(mmioOff, 0.U(32.W))(Seq(
    McuMmio.STATUS.U(8.W) ->
      Cat(0.U(26.W), cpOwner, preemptReq, trapSeen, mboxOutValid,
          mboxInValid, fwReady),
    McuMmio.HEARTBEAT.U(8.W) -> heartbeat,
    McuMmio.MBOX_IN.U(8.W) -> mboxInData,
    McuMmio.MBOX_IN_CTL.U(8.W) -> Cat(0.U(16.W), mboxInOpcode, 0.U(7.W), mboxInValid),
    McuMmio.MBOX_OUT.U(8.W) -> mboxOutData,
    McuMmio.IRQ_STATUS.U(8.W) ->
      Cat(0.U(28.W), preemptReq, trapSeen, irqToHost, mboxInValid),
    McuMmio.MEM_BASE_LO.U(8.W) -> memBase(31, 0),
    McuMmio.MEM_BASE_HI.U(8.W) ->
      Cat(0.U((32 - hiBaseBits).W), memBase(c.addrBits - 1, 32)),
    McuMmio.GPU_STATUS.U(8.W) -> io.gpuStatus,
    McuMmio.CONTEXT_ID.U(8.W) -> Cat(0.U(16.W), contextId),
    McuMmio.CONTEXT_SWITCHES.U(8.W) -> Cat(0.U(16.W), contextSwitches),
    McuMmio.PREEMPT.U(8.W) -> Cat(0.U(31.W), preemptReq),
    McuMmio.CP_ENABLE.U(8.W) -> Cat(0.U(31.W), cpEnable(cpCtxSel)),
    McuMmio.CP_RING_BASE.U(8.W) -> cpRingBase(cpCtxSel)(31, 0),
    McuMmio.CP_RING_BASE_HI.U(8.W) ->
      Cat(0.U((32 - hiBaseBits).W), cpRingBase(cpCtxSel)(c.addrBits - 1, 32)),
    McuMmio.CP_RING_SIZE.U(8.W) -> cpRingSize(cpCtxSel),
    McuMmio.CP_RING_TAIL.U(8.W) -> cpRingTail(cpCtxSel),
    McuMmio.CP_RING_HEAD.U(8.W) -> cpSelStatus.head,
    McuMmio.CP_FENCE_SEQ_LO.U(8.W) -> cpFenceSeq(cpCtxSel)(31, 0),
    McuMmio.CP_FENCE_SEQ_HI.U(8.W) -> cpFenceSeq(cpCtxSel)(63, 32),
    McuMmio.CP_FENCE_ACK_LO.U(8.W) -> cpSelStatus.fenceAck(31, 0),
    McuMmio.CP_FENCE_ACK_HI.U(8.W) -> cpSelStatus.fenceAck(63, 32),
    McuMmio.CP_IRQ_STATUS.U(8.W) -> Cat(0.U(28.W), cpSelStatus.irqStatus),
    McuMmio.CP_IRQ_MASK.U(8.W) -> Cat(0.U(28.W), cpIrqMask(cpCtxSel)),
    McuMmio.CP_STATUS.U(8.W) ->
      Cat(0.U(28.W), cpSelStatus.pending, cpSelStatus.enable,
          cpSelStatus.fault, anyCpBusy),
    McuMmio.CP_FAULT.U(8.W) -> Cat(0.U(24.W), cpSelStatus.faultCode),
    McuMmio.CP_ROP_PASSED.U(8.W) -> io.cpStatus.ropPassed,
    McuMmio.CP_OWNER.U(8.W) -> Cat(0.U(31.W), cpOwner),
    McuMmio.SCHED_STATE.U(8.W) -> 0.U(32.W),
    McuMmio.CP_CTX_SEL.U(8.W) -> Cat(0.U((32 - cpCtxBits).W), cpCtxSel),
    McuMmio.CP_CTX_PRIORITY.U(8.W) ->
      Cat(0.U(30.W), cpPriority(cpCtxSel)),
    McuMmio.CP_CTX_PREEMPT.U(8.W) ->
      Cat(0.U(31.W), cpPreempt(cpCtxSel)),
    McuMmio.CP_CTX_RESET.U(8.W) -> 0.U(32.W),
    McuMmio.CP_CTX_COUNT.U(8.W) -> nCpCtx.U(32.W)
  ))

  when(memValid && isMmio && (core.io.mem_wstrb =/= 0.U) && !core.io.mem_instr) {
    switch(mmioOff) {
      is(McuMmio.STATUS.U(8.W)) { when(core.io.mem_wdata(0)) { fwReady := true.B } }
      is(McuMmio.HEARTBEAT.U(8.W)) { heartbeat := core.io.mem_wdata }
      is(McuMmio.MBOX_IN_ACK.U(8.W)) {
        when(core.io.mem_wdata(0)) { mboxInValid := false.B }
      }
      is(McuMmio.MBOX_OUT.U(8.W)) { mboxOutData := core.io.mem_wdata }
      is(McuMmio.MBOX_OUT_SET.U(8.W)) {
        when(core.io.mem_wdata(0)) {
          mboxOutValid := true.B
          mboxOutError := core.io.mem_wdata(1)
          mboxOutStatus := core.io.mem_wdata(15, 8)
          irqToHost := true.B
        }.otherwise {
          mboxOutValid := false.B
        }
      }
      is(McuMmio.IRQ_CLEAR.U(8.W)) {
        when(core.io.mem_wdata(0)) { mboxInValid := false.B }
        when(core.io.mem_wdata(1)) { irqToHost := false.B }
      }
      is(McuMmio.MEM_BASE_LO.U(8.W)) {
        memBase := Cat(memBase(c.addrBits - 1, 32), core.io.mem_wdata)
      }
      is(McuMmio.MEM_BASE_HI.U(8.W)) {
        memBase := Cat(core.io.mem_wdata(hiBaseBits - 1, 0), memBase(31, 0))
      }
      is(McuMmio.GPU_LAUNCH.U(8.W)) {
        when(core.io.mem_wdata(0)) { gpuLaunchPulse := true.B }
      }
      is(McuMmio.CONTEXT_ID.U(8.W)) { contextId := core.io.mem_wdata(15, 0) }
      is(McuMmio.CONTEXT_SWITCHES.U(8.W)) {
        contextSwitches := core.io.mem_wdata(15, 0)
      }
      is(McuMmio.PREEMPT_ACK.U(8.W)) {
        when(core.io.mem_wdata(0)) {
          preemptReq := false.B
          preemptAck := true.B
        }
      }
      is(McuMmio.CP_ENABLE.U(8.W)) { cpEnable(cpCtxSel) := core.io.mem_wdata(0) }
      is(McuMmio.CP_RING_BASE.U(8.W)) {
        cpRingBase(cpCtxSel) :=
          Cat(cpRingBase(cpCtxSel)(c.addrBits - 1, 32), core.io.mem_wdata)
      }
      is(McuMmio.CP_RING_BASE_HI.U(8.W)) {
        cpRingBase(cpCtxSel) :=
          Cat(core.io.mem_wdata(hiBaseBits - 1, 0), cpRingBase(cpCtxSel)(31, 0))
      }
      is(McuMmio.CP_RING_SIZE.U(8.W)) { cpRingSize(cpCtxSel) := core.io.mem_wdata }
      is(McuMmio.CP_RING_TAIL.U(8.W)) { cpRingTail(cpCtxSel) := core.io.mem_wdata }
      is(McuMmio.CP_FENCE_SEQ_LO.U(8.W)) {
        cpFenceSeq(cpCtxSel) :=
          Cat(cpFenceSeq(cpCtxSel)(63, 32), core.io.mem_wdata)
      }
      is(McuMmio.CP_FENCE_SEQ_HI.U(8.W)) {
        cpFenceSeq(cpCtxSel) :=
          Cat(core.io.mem_wdata, cpFenceSeq(cpCtxSel)(31, 0))
      }
      is(McuMmio.CP_IRQ_MASK.U(8.W)) { cpIrqMask(cpCtxSel) := core.io.mem_wdata(3, 0) }
      is(McuMmio.CP_IRQ_CLEAR.U(8.W)) {
        when(core.io.mem_wdata(0)) { cpIrqClearPulse(cpCtxSel) := true.B }
      }
      is(McuMmio.CP_CLEAR_FAULT.U(8.W)) {
        when(core.io.mem_wdata(0)) { cpClearFaultPulse(cpCtxSel) := true.B }
      }
      is(McuMmio.SCHED_STATE.U(8.W)) { /* software scratch; no hardware state */ }
      is(McuMmio.CP_CTX_SEL.U(8.W)) {
        when(core.io.mem_wdata(cpCtxBits - 1, 0) <= (nCpCtx - 1).U) {
          cpCtxSel := core.io.mem_wdata(cpCtxBits - 1, 0)
        }
      }
      is(McuMmio.CP_CTX_PRIORITY.U(8.W)) {
        cpPriority(cpCtxSel) := core.io.mem_wdata(1, 0)
      }
      is(McuMmio.CP_CTX_PREEMPT.U(8.W)) {
        cpPreempt(cpCtxSel) := core.io.mem_wdata(0)
      }
      is(McuMmio.CP_CTX_RESET.U(8.W)) {
        when(core.io.mem_wdata(0)) { cpResetPulse(cpCtxSel) := true.B }
      }
    }
  }

  // ------------------------------------------------------------- SRAM writes
  val mcuWr = memValid && isLocal && (core.io.mem_wstrb =/= 0.U)
  val hostWr = hostRamWe && !enabled
  val wrEn = mcuWr || hostWr
  val wrIdx = Mux(mcuWr, ramIdx, hostRamAddr(idxBits + 1, 2))
  val wrData = Mux(mcuWr, core.io.mem_wdata, hostRamData)
  val wrStrb = Mux(mcuWr, core.io.mem_wstrb, 0xf.U(4.W))
  when(wrEn) {
    when(wrStrb(0)) { ram0.write(wrIdx, wrData(7, 0)) }
    when(wrStrb(1)) { ram1.write(wrIdx, wrData(15, 8)) }
    when(wrStrb(2)) { ram2.write(wrIdx, wrData(23, 16)) }
    when(wrStrb(3)) { ram3.write(wrIdx, wrData(31, 24)) }
  }

  // ------------------------------------------------------- external aperture
  // One outstanding line request.  Reads fetch a 64-byte line and return the
  // selected 32-bit word; writes emit a strobed 64-byte beat with only the
  // target word's bytes enabled.  The aperture offset is 28 bits (256 MiB)
  // added to MCU_MEM_BASE.
  val eIdle :: eReq :: eWait :: Nil = Enum(3)
  val extState = RegInit(eIdle)
  val extAddr = Reg(UInt(32.W))
  val extWord = Reg(UInt(4.W))
  val extWrite = Reg(Bool())
  val extWstrb = Reg(UInt(4.W))
  val extWdata = Reg(UInt(32.W))
  val extRdata = Reg(UInt(32.W))

  // Requests on the Aurora memory port are 64-byte lines: align the line
  // address down and use `extWord` to select the requested word out of the
  // response.  (Passing the unaligned word address made every access whose
  // offset in the line was non-zero return a different word, e.g. a descriptor
  // read at +4 returned the word at +8.)
  val extLineOff = Cat(extAddr(27, 6), 0.U(6.W))
  val extAddr40 = (memBase + Cat(0.U(12.W), extLineOff))(c.addrBits - 1, 0)
  val extWdata512 = VecInit((0 until 16).map(i =>
    Mux(extWord === i.U, extWdata, 0.U(32.W)))).asUInt
  val extStrb64 = VecInit((0 until 16).map(i =>
    Mux(extWord === i.U, extWstrb, 0.U(4.W)))).asUInt
  val extRespWord = VecInit((0 until 16).map(i =>
    io.mem.resp.bits.data(32 * i + 31, 32 * i)))(extWord)

  switch(extState) {
    is(eIdle) {
      when(memValid && isExt) {
        extAddr := memAddr
        extWord := memAddr(5, 2)
        extWrite := core.io.mem_wstrb =/= 0.U
        extWstrb := core.io.mem_wstrb
        extWdata := core.io.mem_wdata
        extState := eReq
      }
    }
    is(eReq) {
      when(io.mem.req.ready) { extState := eWait }
    }
    is(eWait) {
      when(io.mem.resp.valid) {
        extRdata := extRespWord
        extState := eIdle
      }
    }
  }

  io.mem.req.valid := extState === eReq
  io.mem.req.bits.write := extWrite
  io.mem.req.bits.addr := extAddr40
  io.mem.req.bits.data := extWdata512
  io.mem.req.bits.strb := extStrb64
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.resp.ready := extState === eWait

  val extRespNow = (extState === eWait) && io.mem.resp.valid
  core.io.mem_rdata := Mux(isLocal, ramRdata,
    Mux(isMmio, mmioRdata,
      Mux(extRespNow, extRespWord, Mux(isUnknown, 0.U(32.W), extRdata))))
  core.io.mem_ready := (memValid && (isLocal || isMmio || isUnknown)) || extRespNow

  // ---------------------------------------------------------- status / CP wiring
  for (i <- 0 until nCpCtx) {
    io.cp.rings(i).enable := cpEnable(i)
    io.cp.rings(i).base := cpRingBase(i)
    io.cp.rings(i).size := cpRingSize(i)
    io.cp.rings(i).tail := cpRingTail(i)
    io.cp.rings(i).fenceSeq := cpFenceSeq(i)
    io.cp.rings(i).irqMask := cpIrqMask(i)
    io.cp.rings(i).priority := cpPriority(i)
    io.cp.rings(i).preempt := cpPreempt(i)
    io.cp.rings(i).reset := cpResetPulse(i)
    io.cp.rings(i).clearFault := cpClearFaultPulse(i)
    io.cp.rings(i).irqClear := cpIrqClearPulse(i)
  }
  io.cp.ctxSel := cpCtxSel
  io.cpOwner := cpOwner
  io.gpuLaunch := gpuLaunchPulse
  io.dbgTrap := core.io.trap
  io.irq := (irqToHost && irqMask(1)) || (trapSeen && irqMask(2))
}
