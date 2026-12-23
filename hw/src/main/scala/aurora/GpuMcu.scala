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
  val LEGACY_SCRATCH = 0x8c   // RW: legacy firmware scratch (no hardware state)
  // G7: per-context CP window. The existing CP_RING_*/FENCE_*/STATUS/FAULT
  // registers above operate on the context selected here. Context 0 is the
  // reset default, so a firmware that never writes the selector keeps the
  // single-ring ABI.
  val CP_CTX_SEL = 0x90      // RW: selected context index (0..cpContexts-1)
  val CP_CTX_PRIORITY = 0x94 // RW: 2-bit scheduler priority of the selection
  val CP_CTX_PREEMPT = 0x98  // RW: bit0 boundary-first preempt of the selection
  val CP_CTX_RESET = 0x9c    // W1P: reset the selected context's runtime state
  val CP_CTX_COUNT = 0xa0    // RO: number of hardware ring contexts

  // G4.5 device IOMMU for the MCU aperture (docs/11-gpu-mcu.md §3.4 and
  // docs/mmu-integration.md §7). The aperture IOVA is `MEM_BASE + offset`;
  // when the IOMMU is enabled it is translated per the selected PASID before
  // the line request reaches the top-level arbiter. G4.4.4b extends CTRL with
  // opt-in bit1 shared-MMU mode and packs the 8-bit shared VMID into PASID
  // bits[10:3]; the legacy bit0-only path and reset bypass are unchanged.
  val IOMMU_CTL = 0xa4            // RW bit0: global enable; bit1: shared mode
  val IOMMU_PASID = 0xa8          // RW bits[2:0]: PASID; [10:3]: shared VMID
  val IOMMU_TABLE_BASE_LO = 0xac  // RW PASID-table physical base [31:0]
  val IOMMU_TABLE_BASE_HI = 0xb0  // RW PASID-table physical base [39:32]
  val IOMMU_TABLE_SIZE = 0xb4     // RW number of table entries (0..8)
  val IOMMU_TABLE_LOAD = 0xb8     // W1P: load the 64-byte table line
  val IOMMU_FLUSH = 0xbc          // W1P: flush every cached translation
  val IOMMU_FLUSH_PASID = 0xc0    // W1P: flush the current PASID's entries
  val IOMMU_STATUS = 0xc4         // RO bit0 enable, bit1 loaded, bit2 fault,
                                  //    bit3 fault.write, [7:4] table size,
                                  //    [15:8] fault code, [18:16] fault PASID
  val IOMMU_FAULT_ADDR_LO = 0xc8  // RO faulting IOVA [31:0]
  val IOMMU_FAULT_ADDR_HI = 0xcc  // RO faulting IOVA [39:32]
  val IOMMU_FAULT_CLEAR = 0xd0    // W1P: clear the sticky fault valid bit
  val IOMMU_TEST_RESULT = 0xd4    // RW firmware self-test bitmap (G4.5 test)

  // G7.2 per-context GPU page-table state, selected by CP_CTX_SEL. The MCU
  // programs the same state the host bank exposes; AuroraTop muxes the CP
  // owner's value onto the CU MMUs.
  val CP_CTX_PT_ENABLE = 0xd8     // RW bit0: translation enable for the selection
  val CP_CTX_PT_SATP_LO = 0xdc    // RW satp[31:0] (root PPN)
  val CP_CTX_PT_SATP_HI = 0xe0    // RW satp[63:32] (MODE[31:28], ASID[27:12])
  val CP_CTX_PT_VMID = 0xe4       // RW software VMID tag (MMU does not consume)

  // G7.4 firmware power/idle policy and interrupt diagnostics. The idle
  // state itself is a functional clock-gating model: firmware declares idle,
  // the RTL counts gated cycles and wake latency, and a mailbox/doorbell/CP
  // IRQ wakes it. See docs/11-gpu-mcu.md §4.6.
  val PWR_CTL = 0xe8              // RW bit0 enable, [15:8] quiet threshold
  val PWR_STATE = 0xec            // W: bit0 1 = enter idle, 0 = leave idle
  val IRQ_STATS0 = 0xf0           // RW [7:0] max depth, [15:8] pending nested,
                                  //    [23:16] lost, [31:24] fence events
  val IRQ_STATS1 = 0xf4           // RW [15:0] handler entries, [31:16] nested
  val IRQ_ORDER = 0xf8            // RW last four IRQ sources (2 bits each)
  val BOOT_INFO = 0xfc            // RW [7:0] version, [15:8] update status,
                                  //    [31:16] staged image length

  // A2 extended MCU MMIO window (0x100..0x14f): per-context CP control that
  // the firmware queue scheduler needs (packet framing and workgroup-boundary
  // preemption evidence) plus the firmware-owned scheduler evidence mirrors
  // exposed through the host MCU_SCHED_* window.
  val CP_CTX_RING_MODE = 0x100       // RW bit0: selected CP ctx packet mode
  val CP_CTX_PREEMPT_STATUS = 0x104  // RO selected ctx preempt status (G7.7)
  val CP_CTX_PREEMPT_CYCLES = 0x108  // RO selected ctx preempt drain cycles
  val CP_CTX_RESUME = 0x10c          // W1P bit0: clear selected ctx preempt
  val CP_CTX_WG_PROGRESS = 0x110     // RO selected ctx WG progress
  val CP_CTX_SAVED_WG = 0x114        // RO selected ctx saved WG cursor
  val CP_CTX_ENGINE = 0x118          // RW selected ctx queue-engine class
  val SCHED_STATE = 0x120            // RW packed scheduler state word
  val SCHED_SUBMITS = 0x124          // RW queue doorbells accepted
  val SCHED_DISPATCHES = 0x128       // RW queue dispatches
  val SCHED_COMPLETIONS = 0x12c      // RW completed queues
  val SCHED_PREEMPTIONS = 0x130      // RW honored preemptions
  val SCHED_FAULTS = 0x134           // RW faulted queues
  val SCHED_QSTATE = 0x138           // RW per-queue state nibbles
  val SCHED_ORDER = 0x13c            // RW dispatch order log
  val SCHED_CP_IRQS = 0x140          // RW CP IRQ events observed
  val SCHED_LAST_FAULT = 0x144       // RW last fault queue/code
  val SCHED_PREEMPT_INFO = 0x148     // RW last preempt queue/saved WG/status
  val SCHED_PREEMPT_CYCLES = 0x14c   // RW last preempt drain cycles
  // A1c kernel command-interface ring evidence mirrors (firmware-owned).
  val KCMD_STATE = 0x150             // RW packed ring/fault/active state
  val KCMD_HEAD = 0x154              // RW ring consumer offset
  val KCMD_TAIL = 0x158              // RW ring producer tail
  val KCMD_DOORBELLS = 0x15c         // RW accepted doorbells
  val KCMD_CMDS = 0x160              // RW commands processed
  val KCMD_FAULTS = 0x164            // RW command faults latched
  val KCMD_LAST_FAULT = 0x168        // RW last processed/fault info
  val KCMD_FAULT_OFF = 0x16c         // RW faulted command ring offset
  val KCMD_ENGINE_ACTIVE = 0x170     // RW active queue masks per engine
  val KCMD_RING_BASE = 0x174         // RW configured ring base low
  val KCMD_RING_SIZE = 0x178         // RW configured ring size
  val KCMD_LAST_QID = 0x17c          // RW last qid/opcode
  // A2b host/user doorbell service and time-slice quantum evidence mirrors.
  val CYCLE_COUNT = 0x180                // RO free-running MCU clock cycles
  val DOORBELL_PENDING = 0x184           // RO pending bitmask (queues 0..7, bit8 malformed)
  val DOORBELL_SEL = 0x188               // RW doorbell info selector (0..8)
  val DOORBELL_INFO = 0x18c              // RO [7:0] owner, [9:8] engine, [10] malformed
  val DOORBELL_ACK = 0x190               // W1P clear pending bitmask
  val A2B_SCHED_QUANTUM = 0x194          // RW configured quantum cycles mirror
  val A2B_SCHED_SLICES = 0x198           // RW time-slice events mirror
  val A2B_SCHED_QUANTUM_EXPIRIES = 0x19c // RW quantum expiries mirror
  val A2B_SCHED_SLICE_CYCLES = 0x1a0     // RW last slice cycles mirror
  val A2B_SCHED_MAX_SLICE_CYCLES = 0x1a4 // RW max slice cycles mirror
  val A2B_SCHED_PREEMPT_DEFERRED = 0x1a8 // RW command-boundary fallback mirror
  val A2B_DOORBELL_ACCEPTED = 0x1ac      // RW accepted doorbells mirror
  val A2B_DOORBELL_INVALID = 0x1b0       // RW invalid doorbells mirror
  val A2B_DOORBELL_FAULTS = 0x1b4        // RW malformed doorbell faults mirror
  val A2B_DOORBELL_LAST = 0x1b8          // RW last doorbell result mirror
  // A2c firmware packet-producer evidence mirrors (firmware-owned). The
  // firmware builds packet headers/payloads/descriptors through its aperture
  // and publishes counters plus the last job's ring base/tail/head/bytes.
  val PKT_JOBS = 0x1c0                   // RW firmware packet jobs accepted
  val PKT_BUILT = 0x1c4                  // RW packets built by firmware
  val PKT_DWORDS = 0x1c8                 // RW header+payload dwords written
  val PKT_LAST = 0x1cc                   // RW [7:0] kind, [15:8] qid, [23:16] status
  val PKT_TAIL = 0x1d0                   // RW last job producer tail bytes
  val PKT_HEAD = 0x1d4                   // RW last job observed CP head bytes
  val PKT_BASE = 0x1d8                   // RW last job ring base low
  val PKT_BYTES = 0x1dc                  // RW last job packet-stream bytes
  val PKT_FENCE = 0x1e0                  // RW last job fence sequence
  // A2c persistent boot/update metadata (modeled as MCU-surviving RTL
  // registers). Slot blocks are 12 words: flags, version, length, payload
  // address, SHA-256 digest words 0..7. flags: bit0 valid, bit1 active,
  // bit2 pending, bit3 boot_ok, bit4 prepared, bit5 payload, bit6 verified,
  // bit7 committed (atomic live-update journal marker). The rollback floor is
  // monotonic.
  val BOOT_SLOT0 = 0x1e4
  val BOOT_SLOT1 = 0x214
  val BOOT_SLOT_FLAGS = 0x0              // offset within slot block
  val BOOT_SLOT_VERSION = 0x4
  val BOOT_SLOT_LEN = 0x8
  val BOOT_SLOT_ADDR = 0xc
  val BOOT_SLOT_HASH = 0x10
  val BOOT_ROLLBACK_CTR = 0x244          // RW monotonic anti-rollback version floor
  val BOOT_ROLLBACK_COUNT = 0x248        // RW rollback events (failed boot + explicit)
  val BOOT_UPDATE_ACCEPTED = 0x24c       // RW accepted staged updates
  val BOOT_UPDATE_REJECTED = 0x250       // RW rejected update checks
  val BOOT_DOWNGRADE_REJECTED = 0x254    // RW version <= floor rejections
  val BOOT_LAST_STATUS = 0x258           // RW [7:0] last update/boot status code
  val BOOT_LAST_VERSION = 0x25c          // RW version associated with last event
  val BOOT_LAST_FAULT = 0x260            // RW [7:0] code, [15:8] slot, [23:16] source
  val BOOT_COUNT = 0x264                 // RW firmware boot entries observed
  // A2d persistent queue-state store (0x268..0x3bf) and completion-ring
  // evidence mirrors (0x3c0..0x3f4). Persisted slots and the global scheduler
  // state are RTL registers that survive an MCU_CTL reset; PERSIST_CTL bit0
  // (W1P) wipes them from either the firmware or host A2d window.
  val PERSIST_CTL = 0x268                // W1P bit0: wipe persisted state
  val PERSIST_GSTATE = 0x26c             // RW bit0: persisted sched_enabled
  val PERSIST_QUANTUM = 0x270            // RW persisted time-slice quantum
  val PERSIST_STATUS = 0x274             // RO [7:0] valid slot mask
  val PERSIST_WIPE_COUNT = 0x278         // RO explicit wipe events
  val PERSIST_SLOT_BASE = 0x280          // eight slots, 40 bytes each
  val PERSIST_SLOT_STRIDE = 40
  val PERSIST_SLOT_WORDS = 10
  val CQ_BASE_LO = 0x3c0                 // A2d completion-ring evidence mirrors
  val CQ_BASE_HI = 0x3c4
  val CQ_SIZE = 0x3c8
  val CQ_ENTRY_SIZE = 0x3cc
  val CQ_TAIL = 0x3d0
  val CQ_COUNT = 0x3d4
  val CQ_SEQ = 0x3d8
  val CQ_FAULTS = 0x3dc
  val CQ_STATUS = 0x3e0
  val CQ_LAST_FAULT = 0x3e4
  val CQ_LAST_RECORD = 0x3e8
  val PERSIST_RESTORED = 0x3ec
  val PERSIST_RESTORE_FAULTS = 0x3f0
  val PERSIST_LAST_FAULT = 0x3f4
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
class GpuMcu(c: AuroraConfig, ramBytes: Int = 16 * 1024)
    extends Module with GpuMcuPorts {
  require(ramBytes >= 4096 && (ramBytes & (ramBytes - 1)) == 0,
    "firmware SRAM must be a power of two and at least 4 KiB")
  require(c.addrBits >= 32 && c.addrBits <= 64)

  val ramWords = ramBytes / 4
  val idxBits = log2Ceil(ramWords)
  val hiBaseBits = c.addrBits - 32
  val ramBytesU = ramBytes.U(32.W)

  // The named IO is shared with the block-elaboration blackbox (BlockIO.scala);
  // see docs/20-block-elaboration.md for the port ABI.
  val io = IO(new GpuMcuIO(c))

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

  // G4.5 device IOMMU programming. The table base is a physical address; the
  // IOMMU loader reads the 64-byte line and caches the eight entries.
  val iommuEnable = RegInit(false.B)
  val iommuSharedMode = RegInit(false.B)
  val iommuPasid = RegInit(0.U(DeviceIommu.PASID_BITS.W))
  val iommuVmid = RegInit(0.U(8.W))
  val iommuTableBase = RegInit(0.U(c.addrBits.W))
  val iommuTableSize = RegInit(0.U(4.W))
  val iommuTestResult = RegInit(0.U(32.W))
  val iommuCfgFault = RegInit(false.B)
  val iommuLoadPulse = RegInit(false.B)
  val iommuFlushPulse = RegInit(false.B)
  val iommuFlushPasidPulse = RegInit(false.B)
  val iommuSharedModeFlushPulse = RegInit(false.B)
  val iommuFaultClearPulse = RegInit(false.B)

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
  val cpRingMode = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpEngine = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(2.W))))
  val cpPtEnable = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpPtSatp = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(64.W))))
  val cpPtVmid = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(8.W))))
  val cpIrqClearPulse = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpClearFaultPulse = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpResetPulse = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val gpuLaunchPulse = RegInit(false.B)

  // G7.4 idle/clock-gating functional model and IRQ diagnostics. All counters
  // are cycle-exact but the "gated" state does not stop the clock in RTL; it
  // is the observable model a clock controller would use.
  val pwrCtl = RegInit(0.U(32.W))
  val fwIdle = RegInit(false.B)
  val idleEntries = RegInit(0.U(32.W))
  val wakeCount = RegInit(0.U(32.W))
  val idleCycles = RegInit(0.U(32.W))
  val wakeLatLast = RegInit(0.U(32.W))
  val wakeLatMax = RegInit(0.U(32.W))
  val wakePending = RegInit(false.B)
  val wakeCycleCount = RegInit(0.U(32.W))
  val irqStats0 = RegInit(0.U(32.W))
  val irqStats1 = RegInit(0.U(32.W))
  val irqOrder = RegInit(0.U(32.W))
  val bootInfo = RegInit(0.U(32.W))
  // A2 firmware scheduler evidence mirrors (firmware-owned, host read-only).
  val schedState = RegInit(0.U(32.W))
  val schedSubmits = RegInit(0.U(32.W))
  val schedDispatches = RegInit(0.U(32.W))
  val schedCompletions = RegInit(0.U(32.W))
  val schedPreemptions = RegInit(0.U(32.W))
  val schedFaults = RegInit(0.U(32.W))
  val schedQstate = RegInit(0.U(32.W))
  val schedOrder = RegInit(0.U(32.W))
  val schedCpIrqs = RegInit(0.U(32.W))
  val schedLastFault = RegInit(0.U(32.W))
  val schedPreemptInfo = RegInit(0.U(32.W))
  val schedPreemptCycles = RegInit(0.U(32.W))
  // A1c kernel command interface ring evidence mirrors.
  val kcmdState = RegInit(0.U(32.W))
  val kcmdHead = RegInit(0.U(32.W))
  val kcmdTail = RegInit(0.U(32.W))
  val kcmdDoorbells = RegInit(0.U(32.W))
  val kcmdCmds = RegInit(0.U(32.W))
  val kcmdFaults = RegInit(0.U(32.W))
  val kcmdLastFault = RegInit(0.U(32.W))
  val kcmdFaultOff = RegInit(0.U(32.W))
  val kcmdEngineActive = RegInit(0.U(32.W))
  val kcmdRingBase = RegInit(0.U(32.W))
  val kcmdRingSize = RegInit(0.U(32.W))
  val kcmdLastQid = RegInit(0.U(32.W))
  // A2b scheduler quantum/doorbell evidence mirrors and RTL doorbell latch.
  val mcuCycleCount = RegInit(0.U(32.W))
  val dbPending = RegInit(0.U(10.W))
  val dbSel = RegInit(0.U(4.W))
  val dbOwner = RegInit(VecInit(Seq.fill(16)(0.U(8.W))))
  val dbEngine = RegInit(VecInit(Seq.fill(16)(0.U(2.W))))
  val dbMalformed = RegInit(VecInit(Seq.fill(16)(false.B)))
  val a2bSchedQuantum = RegInit(0.U(32.W))
  val a2bSchedSlices = RegInit(0.U(32.W))
  val a2bSchedQuantumExpiries = RegInit(0.U(32.W))
  val a2bSchedSliceCycles = RegInit(0.U(32.W))
  val a2bSchedMaxSliceCycles = RegInit(0.U(32.W))
  val a2bSchedPreemptDeferred = RegInit(0.U(32.W))
  val a2bDoorbellAccepted = RegInit(0.U(32.W))
  val a2bDoorbellInvalid = RegInit(0.U(32.W))
  val a2bDoorbellFaults = RegInit(0.U(32.W))
  val a2bDoorbellLast = RegInit(0.U(32.W))

  // A2c firmware packet-producer evidence (host read-only mirrors).
  val pktJobs = RegInit(0.U(32.W))
  val pktBuilt = RegInit(0.U(32.W))
  val pktDwords = RegInit(0.U(32.W))
  val pktLast = RegInit(0.U(32.W))
  val pktTail = RegInit(0.U(32.W))
  val pktHead = RegInit(0.U(32.W))
  val pktBase = RegInit(0.U(32.W))
  val pktBytes = RegInit(0.U(32.W))
  val pktFence = RegInit(0.U(32.W))

  // A2c persistent boot/update metadata. These registers are deliberately not
  // cleared by MCU_CTL.reset: they model a persistent slot store and
  // anti-rollback counter that survive an MCU reboot. Only chip reset
  // initializes the factory slot 0 (version 0x74, valid/active/boot_ok).
  val bootSlotFlags = RegInit(VecInit(Seq(0x0b.U(32.W), 0.U(32.W))))
  val bootSlotVer = RegInit(VecInit(Seq(0x74.U(32.W), 0.U(32.W))))
  val bootSlotLen = RegInit(VecInit(Seq.fill(2)(0.U(32.W))))
  val bootSlotAddr = RegInit(VecInit(Seq.fill(2)(0.U(32.W))))
  val bootSlotHash = RegInit(VecInit(Seq.fill(16)(0.U(32.W))))
  val bootRollbackCtr = RegInit(0x74.U(32.W))
  val bootRollbackCount = RegInit(0.U(32.W))
  val bootUpdateAccepted = RegInit(0.U(32.W))
  val bootUpdateRejected = RegInit(0.U(32.W))
  val bootDowngradeRejected = RegInit(0.U(32.W))
  val bootLastStatus = RegInit(0.U(32.W))
  val bootLastVersion = RegInit(0x74.U(32.W))
  val bootLastFault = RegInit(0.U(32.W))
  val bootCount = RegInit(0.U(32.W))

  // A2d persistent queue-state store. Unlike the evidence mirrors below, these
  // registers are deliberately NOT cleared by MCU_CTL reset: they model a
  // small MCU-surviving register region keyed by queue id (10 words per slot,
  // eight slots) plus the global scheduler enabled/quantum state and an
  // explicit wipe counter. Only chip reset initializes them to zero; explicit
  // persist wipe clears every slot/global and increments the counter.
  val persistSlots = RegInit(VecInit(Seq.fill(8 * 10)(0.U(32.W))))
  val persistSchedEnabled = RegInit(false.B)
  val persistQuantum = RegInit(0.U(32.W))
  val persistWipeCount = RegInit(0.U(32.W))
  // A2d completion-ring configuration/evidence mirrors (firmware-owned).
  val a2dCqBaseLo = RegInit(0.U(32.W))
  val a2dCqBaseHi = RegInit(0.U(32.W))
  val a2dCqSize = RegInit(0.U(32.W))
  val a2dCqEntrySize = RegInit(0.U(32.W))
  val a2dCqTail = RegInit(0.U(32.W))
  val a2dCqCount = RegInit(0.U(32.W))
  val a2dCqSeq = RegInit(0.U(32.W))
  val a2dCqFaults = RegInit(0.U(32.W))
  val a2dCqStatus = RegInit(0.U(32.W))
  val a2dCqLastFault = RegInit(0.U(32.W))
  val a2dCqLastRecord = RegInit(0.U(32.W))
  val a2dPersistRestored = RegInit(0.U(32.W))
  val a2dPersistRestoreFaults = RegInit(0.U(32.W))
  val a2dPersistLastFault = RegInit(0.U(32.W))
  val a2dQdescSel = RegInit(0.U(4.W))
  // G7.4 service-split ownership/access control and isolated evidence. The
  // MCU mailbox front-end gates the existing power/clock (0x50..0x5f) and
  // update/security (0x60..0x6f) firmware service spaces, and services the
  // 0x80..0x84 service-control commands itself without waking the firmware.
  // All state is reset by MCU_CTL.reset (no chip-power-loss persistence).
  val svcLocked = RegInit(VecInit(Seq.fill(4)(false.B)))
  val svcOwner = RegInit(VecInit(Seq.fill(4)(0.U(8.W))))
  val svcAuthPending = RegInit(VecInit(Seq.fill(4)(false.B)))
  val svcFaultLatched = RegInit(VecInit(Seq.fill(4)(false.B)))
  val svcAccepts = RegInit(VecInit(Seq.fill(4)(0.U(8.W))))
  val svcRejects = RegInit(VecInit(Seq.fill(4)(0.U(8.W))))
  val svcFaults = RegInit(VecInit(Seq.fill(4)(0.U(8.W))))
  val svcAuths = RegInit(VecInit(Seq.fill(4)(0.U(8.W))))
  val svcLastOp = RegInit(VecInit(Seq.fill(4)(0.U(8.W))))
  val svcLastErr = RegInit(VecInit(Seq.fill(4)(0.U(8.W))))
  val svcLastAccept = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val svcLastAcceptArg = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val svcLastReject = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val svcLastRejectArg = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val svcLastFault = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val svcLastAuth = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val svcInFlight = RegInit(false.B)
  val svcInFlightId = RegInit(0.U(2.W))
  val svcInFlightOp = RegInit(0.U(8.W))
  val svcInFlightArg = RegInit(0.U(32.W))
  def svcStateWord(i: Int): UInt =
    Cat(svcLastOp(i), svcLastErr(i), svcOwner(i), 0.U(5.W),
      svcFaultLatched(i), svcAuthPending(i), svcLocked(i))
  def svcCountersWord(i: Int): UInt =
    Cat(svcAuths(i), svcFaults(i), svcRejects(i), svcAccepts(i))
  def svcRecordAccept(i: Int, op: UInt, arg: UInt): Unit = {
    svcAccepts(i) := svcAccepts(i) + 1.U
    svcLastAccept(i) := Cat(0.U(8.W), i.U(8.W), 0.U(8.W), op)
    svcLastAcceptArg(i) := arg
    svcLastOp(i) := op
    svcLastErr(i) := 0.U
  }
  def svcRecordReject(i: Int, op: UInt, arg: UInt, err: UInt,
                      source: UInt): Unit = {
    svcRejects(i) := svcRejects(i) + 1.U
    svcFaults(i) := svcFaults(i) + 1.U
    svcFaultLatched(i) := true.B
    svcLastReject(i) := Cat(i.U(8.W), source, err, op)
    svcLastRejectArg(i) := arg
    svcLastFault(i) := Cat(source, i.U(8.W), op, err)
    svcLastOp(i) := op
    svcLastErr(i) := err
  }
  // A2e hardware completion-queue writer/DMA engine. Host-configured active
  // ring plus staging config; firmware submits scheduler events through the
  // MCU-side mirror block at 0x5000. All state clears on MCU_CTL.reset.
  val hwCqCfgBaseLo = RegInit(0.U(32.W))
  val hwCqCfgBaseHi = RegInit(0.U(32.W))
  val hwCqCfgSize = RegInit(0.U(32.W))
  val hwCqCfgEntry = RegInit(0.U(32.W))
  val hwCqConfigured = RegInit(false.B)
  val hwCqBaseLo = RegInit(0.U(32.W))
  val hwCqBaseHi = RegInit(0.U(32.W))
  val hwCqSize = RegInit(0.U(32.W))
  val hwCqEntry = RegInit(0.U(32.W))
  val hwCqEnable = RegInit(false.B)
  val hwCqIrqMask = RegInit(0.U(2.W))
  val hwCqIrqStatus = RegInit(0.U(2.W))
  val hwCqFaultLatched = RegInit(false.B)
  val hwCqTail = RegInit(0.U(32.W))
  val hwCqCount = RegInit(0.U(32.W))
  val hwCqSeq = RegInit(0.U(32.W))
  val hwCqLastRecord = RegInit(0.U(32.W))
  val hwCqFaults = RegInit(0.U(32.W))
  val hwCqLastFault = RegInit(0.U(32.W))
  val hwCqFaultAddrLo = RegInit(0.U(32.W))
  val hwCqFaultAddrHi = RegInit(0.U(32.W))
  val hwCqFaultData = RegInit(0.U(32.W))
  val hwCqWrites = RegInit(0.U(32.W))
  val hwCqLastCycles = RegInit(0.U(32.W))
  val hwCqCommits = RegInit(0.U(32.W))
  val hwCqCfgCount = RegInit(0.U(32.W))
  val hwCqAborts = RegInit(0.U(32.W))
  // Firmware event staging + submit registers in the MCU mirror block.
  val hwCqEvW1 = RegInit(0.U(32.W))
  val hwCqEvHead = RegInit(0.U(32.W))
  val hwCqEvPayload = RegInit(0.U(32.W))
  val hwCqEvFenceLo = RegInit(0.U(32.W))
  val hwCqEvFenceHi = RegInit(0.U(32.W))
  val hwCqEvDone = RegInit(false.B)
  // Active hardware record snapshot and DMA FSM.
  val hwCqDmaIdle :: hwCqDmaReq :: hwCqDmaBusy :: Nil = Enum(3)
  val hwCqDmaState = RegInit(hwCqDmaIdle)
  val hwCqDmaWord = RegInit(0.U(5.W))
  val hwCqDmaTotal = RegInit(8.U(5.W))
  val hwCqDmaAbort = RegInit(false.B)
  val hwCqDmaBase = RegInit(0.U(32.W))
  val hwCqDmaEntry = RegInit(0.U(32.W))
  val hwCqDmaSize = RegInit(0.U(32.W))
  val hwCqDmaW1 = RegInit(0.U(32.W))
  val hwCqDmaSeq = RegInit(0.U(32.W))
  val hwCqDmaFenceLo = RegInit(0.U(32.W))
  val hwCqDmaFenceHi = RegInit(0.U(32.W))
  val hwCqDmaHead = RegInit(0.U(32.W))
  val hwCqDmaPayload = RegInit(0.U(32.W))
  val hwCqDmaStartCycle = RegInit(0.U(32.W))
  // A2g bounded multi-entry event queue (8 pending staged events plus the
  // active DMA record) and completion-IRQ coalescing state. The FIFO snapshots
  // the 32-bit event fields on submit so firmware/host can restage the mirror
  // immediately; the engine drains in FIFO order and commits each record's
  // tail/count/sequence/last-record atomically after its final dword.
  val EvqDepth = 8
  val hwCqFifoW1 = RegInit(VecInit(Seq.fill(EvqDepth)(0.U(32.W))))
  val hwCqFifoHead = RegInit(VecInit(Seq.fill(EvqDepth)(0.U(32.W))))
  val hwCqFifoPayload = RegInit(VecInit(Seq.fill(EvqDepth)(0.U(32.W))))
  val hwCqFifoFenceLo = RegInit(VecInit(Seq.fill(EvqDepth)(0.U(32.W))))
  val hwCqFifoFenceHi = RegInit(VecInit(Seq.fill(EvqDepth)(0.U(32.W))))
  val hwCqQHead = RegInit(0.U(3.W))
  val hwCqQTail = RegInit(0.U(3.W))
  val hwCqQCount = RegInit(0.U(4.W))
  val evqCoalesceEn = RegInit(false.B)
  val evqThreshold = RegInit(1.U(8.W))
  val evqTimer = RegInit(0.U(32.W))
  val evqPersistCtl = RegInit(false.B)
  val evqEnqueued = RegInit(0.U(32.W))
  val evqDiscarded = RegInit(0.U(32.W))
  val evqFullRejects = RegInit(0.U(32.W))
  val evqHighWater = RegInit(0.U(4.W))
  val evqPendCount = RegInit(0.U(32.W))
  val evqEvents = RegInit(0.U(32.W))
  val evqRaised = RegInit(0.U(32.W))
  val evqThreshHits = RegInit(0.U(32.W))
  val evqTimerHits = RegInit(0.U(32.W))
  val evqLastIrqCycles = RegInit(0.U(32.W))
  val evqTimerActive = RegInit(false.B)
  val evqTimerStart = RegInit(0.U(32.W))
  val evqLastSubmit = RegInit(0.U(32.W))
  val hwCqIrqAny = hwCqIrqStatus.orR
  val hwCqIrqLine = (hwCqIrqStatus(0) && hwCqIrqMask(0)) ||
    (hwCqIrqStatus(1) && hwCqIrqMask(1))
  val hwCqEnabled = hwCqConfigured && hwCqEnable && !hwCqFaultLatched
  val hwCqFull = hwCqQCount === EvqDepth.U(4.W)
  val hwCqBusy = (hwCqDmaState =/= hwCqDmaIdle) || (hwCqQCount =/= 0.U)
  def hwCqReadData(off: UInt): UInt = MuxLookup(off, 0.U(32.W))(Seq(
    0x00.U(8.W) -> Cat(0.U(31.W), hwCqEnable),
    0x04.U(8.W) -> 0.U(32.W),
    0x08.U(8.W) -> hwCqCfgBaseLo,
    0x0c.U(8.W) -> hwCqCfgBaseHi,
    0x10.U(8.W) -> hwCqCfgSize,
    0x14.U(8.W) -> hwCqCfgEntry,
    0x18.U(8.W) -> hwCqBaseLo,
    0x1c.U(8.W) -> hwCqBaseHi,
    0x20.U(8.W) -> hwCqSize,
    0x24.U(8.W) -> hwCqEntry,
    0x28.U(8.W) -> Cat(hwCqIrqLine, hwCqFull, hwCqIrqAny, hwCqEvDone,
      hwCqFaultLatched, hwCqBusy, hwCqEnabled, hwCqConfigured),
    0x2c.U(8.W) -> hwCqTail,
    0x30.U(8.W) -> hwCqCount,
    0x34.U(8.W) -> hwCqSeq,
    0x38.U(8.W) -> hwCqLastRecord,
    0x3c.U(8.W) -> hwCqFaults,
    0x40.U(8.W) -> hwCqLastFault,
    0x44.U(8.W) -> hwCqFaultAddrLo,
    0x48.U(8.W) -> hwCqFaultAddrHi,
    0x4c.U(8.W) -> hwCqFaultData,
    0x50.U(8.W) -> Cat(0.U(30.W), hwCqIrqStatus),
    0x54.U(8.W) -> Cat(0.U(30.W), hwCqIrqMask),
    0x58.U(8.W) -> 0.U(32.W),
    0x5c.U(8.W) -> hwCqWrites,
    0x60.U(8.W) -> hwCqLastCycles,
    0x64.U(8.W) -> hwCqCommits,
    0x68.U(8.W) -> hwCqCfgCount,
    0x6c.U(8.W) -> hwCqAborts,
    0x80.U(8.W) -> hwCqEvW1,
    0x84.U(8.W) -> hwCqEvHead,
    0x88.U(8.W) -> hwCqEvPayload,
    0x8c.U(8.W) -> hwCqEvFenceLo,
    0x90.U(8.W) -> hwCqEvFenceHi,
    0x94.U(8.W) -> 0.U(32.W)
  ))
  def evqReadData(off: UInt): UInt = MuxLookup(off, 0.U(32.W))(Seq(
    0x00.U(8.W) -> Cat(0.U(31.W), evqCoalesceEn),
    0x04.U(8.W) -> Cat(0.U(24.W), evqThreshold),
    0x08.U(8.W) -> evqTimer,
    0x0c.U(8.W) -> Cat(0.U(31.W), evqPersistCtl),
    0x10.U(8.W) -> Cat(0.U(22.W), hwCqFaultLatched, evqPersistCtl,
      hwCqIrqStatus(0), evqCoalesceEn, evqTimerActive, evqPendCount =/= 0.U,
      hwCqBusy, hwCqDmaState =/= hwCqDmaIdle, hwCqFull,
      hwCqQCount === 0.U),
    0x14.U(8.W) -> Cat(0.U(28.W), hwCqQCount),
    0x18.U(8.W) -> EvqDepth.U(32.W),
    0x1c.U(8.W) -> evqEnqueued,
    0x20.U(8.W) -> evqDiscarded,
    0x24.U(8.W) -> evqFullRejects,
    0x28.U(8.W) -> Cat(0.U(28.W), evqHighWater),
    0x2c.U(8.W) -> evqPendCount,
    0x30.U(8.W) -> evqEvents,
    0x34.U(8.W) -> evqRaised,
    0x38.U(8.W) -> evqThreshHits,
    0x3c.U(8.W) -> evqTimerHits,
    0x40.U(8.W) -> evqLastIrqCycles,
    0x44.U(8.W) -> 0.U(32.W),
    0x48.U(8.W) -> hwCqEvW1,
    0x4c.U(8.W) -> hwCqEvHead,
    0x50.U(8.W) -> hwCqEvPayload,
    0x54.U(8.W) -> hwCqEvFenceLo,
    0x58.U(8.W) -> hwCqEvFenceHi,
    0x5c.U(8.W) -> 0.U(32.W),
    0x60.U(8.W) -> evqLastSubmit
  ))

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

  // G7.4 IRQ sources: command mailbox (bit0), any CP fence/fault IRQ (bit1),
  // PicoRV32 trap latch (bit2, fatal/diagnostic) and host preemption (bit3).
  // Each is gated by MCU_IRQ_MASK so the historical command-only mode is bit0
  // exactly as before. The trap bit never deasserts by itself; firmware keeps
  // it masked during normal operation and the hardware latch stays readable.
  val cpIrqPending = io.cpStatus.rings.map(_.irqStatus.orR).reduce(_ || _)
  val cpBusyMask = VecInit(io.cpStatus.rings.map(_.busy)).asUInt
  core.io.irq := Cat(0.U(28.W),
    preemptReq && irqMask(5),
    trapSeen && irqMask(4),
    cpIrqPending && irqMask(3),
    mboxInValid && irqMask(0))

  trapSeen := trapSeen || core.io.trap
  for (i <- 0 until nCpCtx) {
    cpIrqClearPulse(i) := false.B
    cpClearFaultPulse(i) := false.B
    cpResetPulse(i) := false.B
  }
  gpuLaunchPulse := false.B
  iommuLoadPulse := false.B
  iommuFlushPulse := false.B
  iommuFlushPasidPulse := false.B
  iommuSharedModeFlushPulse := false.B
  iommuFaultClearPulse := false.B

  // ------------------------------------------------------------ device IOMMU
  // The aperture data path goes through this block (G4.5 first increment). The
  // two extra masters below are the walker and PASID-table loader; the top
  // level joins them into the existing arbiter, so no MCU-visible memory port
  // changes shape and the SoC path still uses `io.mem`.
  val iommu = Module(new DeviceIommu(c))
  iommu.io.enable := iommuEnable
  iommu.io.flush := iommuFlushPulse || io.iommuInvAll
  iommu.io.flushPasid := iommuFlushPasidPulse || io.iommuInvPasid
  iommu.io.flushPasidVal :=
    Mux(io.iommuInvPasid, io.iommuInvPasidVal, iommuPasid)
  iommu.io.tableBase := iommuTableBase
  iommu.io.tableSize := iommuTableSize
  iommu.io.tableLoad := iommuLoadPulse
  iommu.io.faultClear := iommuFaultClearPulse
  when(iommuFaultClearPulse) { iommuCfgFault := false.B }
  io.iommuInvAck := iommu.io.flushAck

  // Both sides are masters, so connect field by field.
  io.iommuMem.req.valid := iommu.io.mem.req.valid
  io.iommuMem.req.bits := iommu.io.mem.req.bits
  iommu.io.mem.req.ready := io.iommuMem.req.ready
  iommu.io.mem.resp.valid := io.iommuMem.resp.valid
  iommu.io.mem.resp.bits := io.iommuMem.resp.bits
  io.iommuMem.resp.ready := iommu.io.mem.resp.ready

  io.iommuPtMem.req.valid := iommu.io.ptMem.req.valid
  io.iommuPtMem.req.bits := iommu.io.ptMem.req.bits
  iommu.io.ptMem.req.ready := io.iommuPtMem.req.ready
  iommu.io.ptMem.resp.valid := io.iommuPtMem.resp.valid
  iommu.io.ptMem.resp.bits := io.iommuPtMem.resp.bits
  io.iommuPtMem.resp.ready := iommu.io.ptMem.resp.ready

  // G4.4.4b opt-in unified MCU shared-MMU wiring. The MCU aperture borrows a
  // tagged SharedMmu requester port; local table reloads and firmware flush
  // commands are forwarded into the shared shootdown controller. External
  // invalidation sources keep their existing top-level paths.
  if (c.mcuSharedMmu) {
    val sreq = io.iommuSharedReq.get
    val sresp = io.iommuSharedResp.get
    val dreq = iommu.io.sharedReq.get
    val dresp = iommu.io.sharedResp.get
    sreq.valid := dreq.valid
    sreq.bits := dreq.bits
    dreq.ready := sreq.ready
    dresp.valid := sresp.valid
    dresp.bits := sresp.bits
    sresp.ready := dresp.ready
    iommu.io.sharedMode.get := iommuSharedMode
    iommu.io.sharedVmid.get := iommuVmid
    iommu.io.sharedContext.get := contextId(7, 0)
    val tableFlush = iommu.io.sharedTableFlush.get
    io.iommuSharedFlush.get := iommuSharedMode && (iommuFlushPulse ||
      tableFlush || iommuSharedModeFlushPulse)
    io.iommuSharedFlushAsid.get := iommuSharedMode && iommuFlushPasidPulse
    io.iommuSharedFlushAsidVal.get :=
      Cat(0.U((MMU.ASID_BITS - DeviceIommu.PASID_BITS).W), iommuPasid)
  }

  // ------------------------------------------------------------- host decode
  val hostSel = io.host.addr >= HostRegs.MCU_BASE.U(16.W) &&
    io.host.addr < HostRegs.MCU_END.U(16.W)
  val hostExtSel = io.host.addr >= HostRegs.MCU_EXT_BASE.U(16.W) &&
    io.host.addr < HostRegs.MCU_EXT_END.U(16.W)
  val hostSchedSel = io.host.addr >= HostRegs.MCU_SCHED_BASE.U(16.W) &&
    io.host.addr < HostRegs.MCU_SCHED_END.U(16.W)
  val hostKcmdSel = io.host.addr >= HostRegs.KCMD_BASE.U(16.W) &&
    io.host.addr < HostRegs.KCMD_END.U(16.W)
  val hostA2bSel = io.host.addr >= HostRegs.A2B_BASE.U(16.W) &&
    io.host.addr < HostRegs.A2B_END.U(16.W)
  val hostA2cSel = io.host.addr >= HostRegs.A2C_BASE.U(16.W) &&
    io.host.addr < HostRegs.A2C_END.U(16.W)
  val hostA2dSel = io.host.addr >= HostRegs.A2D_BASE.U(16.W) &&
    io.host.addr < HostRegs.A2D_END.U(16.W)
  val hostHwcqSel = io.host.addr >= HostRegs.HWCQ_BASE.U(16.W) &&
    io.host.addr < HostRegs.HWCQ_END.U(16.W)
  val hostEvqSel = io.host.addr >= HostRegs.EVQ_BASE.U(16.W) &&
    io.host.addr < HostRegs.EVQ_END.U(16.W)
  val hostG74Sel = io.host.addr >= HostRegs.G74_BASE.U(16.W) &&
    io.host.addr < HostRegs.G74_END.U(16.W)
  val g74Off = (io.host.addr - HostRegs.G74_BASE.U(16.W))(7, 0)
  val svcSecActiveSlot = Mux(bootSlotFlags(1)(1), 1.U(8.W), 0.U(8.W))
  val svcSecActiveVer = Mux(bootSlotFlags(1)(1),
    bootSlotVer(1)(7, 0), bootSlotVer(0)(7, 0))
  val svcSecDomain = Cat(svcSecActiveSlot, bootInfo(15, 8),
    bootRollbackCtr(7, 0), svcSecActiveVer)
  def g74ReadData(off: UInt): UInt = MuxLookup(off, 0.U(32.W))(Seq(
    0x00.U(8.W) -> HostRegs.G74_CAP_VALUE.U(32.W),
    0x04.U(8.W) -> Cat(0.U(26.W), svcFaultLatched(1), svcFaultLatched(0),
      svcAuthPending(1), svcAuthPending(0), svcLocked(1), svcLocked(0)),
    0x10.U(8.W) -> svcStateWord(0),
    0x14.U(8.W) -> svcCountersWord(0),
    0x18.U(8.W) -> svcLastAccept(0),
    0x1c.U(8.W) -> svcLastAcceptArg(0),
    0x20.U(8.W) -> svcLastReject(0),
    0x24.U(8.W) -> svcLastRejectArg(0),
    0x28.U(8.W) -> svcLastFault(0),
    0x2c.U(8.W) -> pwrCtl,
    0x30.U(8.W) -> svcLastAuth(0),
    0x38.U(8.W) -> svcStateWord(1),
    0x3c.U(8.W) -> svcCountersWord(1),
    0x40.U(8.W) -> svcLastAccept(1),
    0x44.U(8.W) -> svcLastAcceptArg(1),
    0x48.U(8.W) -> svcLastReject(1),
    0x4c.U(8.W) -> svcLastRejectArg(1),
    0x50.U(8.W) -> svcLastFault(1),
    0x54.U(8.W) -> svcSecDomain,
    0x58.U(8.W) -> svcLastAuth(1)
  ))
  val evqHostWr = io.host.valid && io.host.write && hostEvqSel
  val evqWrOff = (io.host.addr - HostRegs.EVQ_BASE.U(16.W))(7, 0)
  val evqWrData = io.host.wdata
  val hostA2dWr = io.host.valid && io.host.write && hostA2dSel
  val hostPersistWipePulse = hostA2dWr &&
    io.host.addr === HostRegs.A2D_PERSIST_CTL.U(16.W) && io.host.wdata(0)
  val mcuResetPulse = io.host.valid && io.host.write && hostSel &&
    io.host.addr === HostRegs.MCU_CTL.U(16.W) && io.host.wdata(1)
  val a2dPersistValidMask = VecInit((0 until 8).map(i =>
    persistSlots(i * McuMmio.PERSIST_SLOT_WORDS + 8)(31))).asUInt
  val a2dSlotIdx = a2dQdescSel(2, 0)
  def a2dSlotField(j: Int): UInt =
    VecInit((0 until 8).map(i =>
      persistSlots(i * McuMmio.PERSIST_SLOT_WORDS + j)))(a2dSlotIdx)

  val idleState = Mux(!fwIdle, 0.U(4.W),
    Mux(wakePending, 2.U(4.W), 1.U(4.W)))
  val idleStatus = Cat(0.U(21.W), cpBusyMask, idleState, fwIdle,
    wakePending, fwIdle)

  // G7.4 service-split mailbox front-end decode. The pending command argument
  // is sampled from mboxInData (host writes MCU_MBOX_IN before
  // MCU_MBOX_IN_CTL). Open service state (reset default) passes commands to
  // the existing firmware handlers unchanged; locked state requires a fresh
  // one-shot SVC_AUTH grant or the command is answered here without waking
  // the firmware. Service-control commands 0x80..0x84 are answered here.
  val hostMboxCtlWr = io.host.valid && io.host.write && hostSel &&
    io.host.addr === HostRegs.MCU_MBOX_IN_CTL.U(16.W) && io.host.wdata(0)
  val hSvcOp = io.host.wdata(15, 8)
  val hSvcArg = mboxInData
  val hIsSvcSpace = (hSvcOp >= 0x50.U && hSvcOp <= 0x5f.U) ||
    (hSvcOp >= 0x60.U && hSvcOp <= 0x6f.U)
  val hSvcId = Mux(hSvcOp >= 0x60.U, 1.U(2.W), 0.U(2.W))
  val hIsSvcCtl = hSvcOp >= 0x80.U && hSvcOp <= 0x84.U
  val hSvcLocked = Mux(hSvcId === 1.U(2.W), svcLocked(1), svcLocked(0))
  val hSvcAuthPend = Mux(hSvcId === 1.U(2.W), svcAuthPending(1),
    svcAuthPending(0))
  val svcGateReject = hostMboxCtlWr && hIsSvcSpace && hSvcLocked &&
    !hSvcAuthPend
  val svcGateAccept = hostMboxCtlWr && hIsSvcSpace &&
    (!hSvcLocked || hSvcAuthPend)
  val svcCtlCommand = hostMboxCtlWr && hIsSvcCtl
  val ctlSvc = hSvcArg(31, 24)
  val ctlOwner = hSvcArg(23, 16)
  val ctlResv = hSvcArg(15, 0)
  val ctlSvcValid = ctlSvc < 2.U(8.W)
  val ctlArgOk = ctlSvcValid && ctlOwner =/= 0.U(8.W) &&
    ctlResv === 0.U(16.W)
  val ctlClearArgOk = ctlSvcValid && ctlResv === 0.U(16.W)
  val ctlId = Mux(ctlSvc === 1.U(8.W), 1.U(2.W), 0.U(2.W))
  val ctlLocked = Mux(ctlSvc === 1.U(8.W), svcLocked(1), svcLocked(0))
  val ctlStoredOwner = Mux(ctlSvc === 1.U(8.W), svcOwner(1), svcOwner(0))
  val claimErr = Mux(!ctlArgOk, 1.U(8.W),
    Mux(ctlLocked, 2.U(8.W), 0.U(8.W)))
  val authErr = Mux(!ctlArgOk, 1.U(8.W),
    Mux(!ctlLocked, 3.U(8.W),
      Mux(ctlOwner =/= ctlStoredOwner, 4.U(8.W), 0.U(8.W))))
  val clearErr = Mux(!ctlClearArgOk, 1.U(8.W),
    Mux(ctlLocked && ctlOwner =/= ctlStoredOwner, 4.U(8.W), 0.U(8.W)))
  val qField = ctlOwner
  val queryErr = Mux(!(ctlClearArgOk && qField <= 8.U(8.W)), 1.U(8.W),
    0.U(8.W))
  val qOff = Mux(ctlSvc === 1.U(8.W), 0x38.U(8.W), 0x10.U(8.W)) +
    Cat(qField(5, 0), 0.U(2.W))
  val qVal = g74ReadData(qOff)
  val opClaim = hSvcOp === 0x80.U
  val opAuth = hSvcOp === 0x81.U
  val opRelease = hSvcOp === 0x82.U
  val opQuery = hSvcOp === 0x83.U
  val ctlErr = Mux(opClaim, claimErr,
    Mux(opAuth, authErr,
      Mux(opRelease, authErr,
        Mux(opQuery, queryErr, clearErr))))
  val ctlOk = ctlErr === 0.U(8.W)
  val ctlReplyData = Mux(ctlOk, Mux(opQuery, qVal, 0.U(32.W)),
    Cat(0.U(24.W), ctlErr))
  val ctlReplyStatus = Mux(ctlOk, 0.U(8.W), 1.U(8.W))
  val ctlReplyError = !ctlOk

  // G7.4c extended service split for NVM (svc 2) and telemetry (svc 3),
  // controlled by new opcodes 0x85..0x8a without changing the legacy G74
  // window or 0x80..0x84 semantics. NVM erase/info and telemetry queries are
  // served at the front-end without waking the firmware.
  val hIsExtSvcCtl = hSvcOp >= 0x85.U && hSvcOp <= 0x8a.U
  val hExtSvcCtlCommand = hostMboxCtlWr && hIsExtSvcCtl
  val hIsExtSpace = (hSvcOp >= 0x90.U && hSvcOp <= 0x9f.U) ||
    (hSvcOp >= 0xa0.U && hSvcOp <= 0xaf.U)
  val hExtSvcId = Mux(hSvcOp >= 0xa0.U, 3.U(2.W), 2.U(2.W))
  val hExtLocked = Mux(hSvcOp >= 0xa0.U, svcLocked(3), svcLocked(2))
  val hExtAuth = Mux(hSvcOp >= 0xa0.U, svcAuthPending(3),
    svcAuthPending(2))
  val hExtGateReject = hostMboxCtlWr && hIsExtSpace && hExtLocked &&
    !hExtAuth
  val hExtOpCommand = hostMboxCtlWr && hIsExtSpace
  val extCtlSvcValid = ctlSvc === 2.U(8.W) || ctlSvc === 3.U(8.W)
  val extCtlIsTelem = ctlSvc === 3.U(8.W)
  val extCtlArgOk = extCtlSvcValid && ctlOwner =/= 0.U(8.W) &&
    ctlResv === 0.U(16.W)
  val extCtlLocked = Mux(extCtlIsTelem, svcLocked(3), svcLocked(2))
  val extCtlStoredOwner = Mux(extCtlIsTelem, svcOwner(3), svcOwner(2))
  val extClaimErr = Mux(!extCtlArgOk, 1.U(8.W),
    Mux(extCtlLocked, 2.U(8.W), 0.U(8.W)))
  val extAuthErr = Mux(!extCtlArgOk, 1.U(8.W),
    Mux(!extCtlLocked, 3.U(8.W),
      Mux(ctlOwner =/= extCtlStoredOwner, 4.U(8.W), 0.U(8.W))))
  val extClearErr = Mux(!(extCtlSvcValid && ctlResv === 0.U(16.W)),
    1.U(8.W), Mux(extCtlLocked && ctlOwner =/= extCtlStoredOwner,
      4.U(8.W), 0.U(8.W)))
  val extQueryOk = extCtlSvcValid && ctlResv === 0.U(16.W) &&
    qField <= 8.U(8.W)
  val extQueryErr = Mux(extQueryOk, 0.U(8.W), 1.U(8.W))
  val extOpClaim = hSvcOp === 0x85.U
  val extOpAuth = hSvcOp === 0x86.U
  val extOpRelease = hSvcOp === 0x87.U
  val extOpQuery = hSvcOp === 0x88.U
  val extOpClear = hSvcOp === 0x89.U
  val extOpCap = hSvcOp === 0x8a.U
  val extCtlErr = Mux(extOpCap, 0.U(8.W),
    Mux(extOpClaim, extClaimErr,
      Mux(extOpAuth || extOpRelease, extAuthErr,
        Mux(extOpQuery, extQueryErr, extClearErr))))
  val extCtlOk = extCtlErr === 0.U(8.W)
  val extStateSel = Mux(extCtlIsTelem, svcStateWord(3), svcStateWord(2))
  val extCountersSel = Mux(extCtlIsTelem, svcCountersWord(3),
    svcCountersWord(2))
  val extLastAcceptSel = Mux(extCtlIsTelem, svcLastAccept(3),
    svcLastAccept(2))
  val extLastAcceptArgSel = Mux(extCtlIsTelem, svcLastAcceptArg(3),
    svcLastAcceptArg(2))
  val extLastRejectSel = Mux(extCtlIsTelem, svcLastReject(3),
    svcLastReject(2))
  val extLastRejectArgSel = Mux(extCtlIsTelem, svcLastRejectArg(3),
    svcLastRejectArg(2))
  val extLastFaultSel = Mux(extCtlIsTelem, svcLastFault(3),
    svcLastFault(2))
  val extLastAuthSel = Mux(extCtlIsTelem, svcLastAuth(3),
    svcLastAuth(2))
  val extDomainSel = Mux(extCtlIsTelem, Cat(0.U(16.W), pwrCtl(15, 0)),
    svcSecDomain)
  val extQVal = MuxLookup(qField, 0.U(32.W))(Seq(
    0.U(8.W) -> extStateSel,
    1.U(8.W) -> extCountersSel,
    2.U(8.W) -> extLastAcceptSel,
    3.U(8.W) -> extLastAcceptArgSel,
    4.U(8.W) -> extLastRejectSel,
    5.U(8.W) -> extLastRejectArgSel,
    6.U(8.W) -> extLastFaultSel,
    7.U(8.W) -> extDomainSel,
    8.U(8.W) -> extLastAuthSel
  ))
  val extCtlReplyData = Mux(extOpCap, 0x00000301.U(32.W),
    Mux(extCtlOk, Mux(extOpQuery, extQVal, 0.U(32.W)),
      Cat(0.U(24.W), extCtlErr)))
  val extCtlReplyStatus = Mux(extCtlOk, 0.U(8.W), 1.U(8.W))
  val extCtlReplyError = !extCtlOk

  val extActiveSlot = Mux(bootSlotFlags(1)(1), 1.U(32.W), 0.U(32.W))
  val extNvmEraseBad = hSvcArg > 1.U || hSvcArg(0) === extActiveSlot(0)
  val extNvmInfoOk = hSvcArg <= 5.U
  val extNvmInfoData = Mux(hSvcArg === 0.U, svcSecDomain,
    Mux(hSvcArg === 1.U, bootSlotFlags(0),
      Mux(hSvcArg === 2.U, bootSlotFlags(1),
        Mux(hSvcArg === 3.U,
          Cat(bootSlotVer(1)(15, 0), bootSlotVer(0)(15, 0)),
          Mux(hSvcArg === 4.U,
            Cat(bootSlotLen(1)(15, 0), bootSlotLen(0)(15, 0)),
            Mux(hSvcArg === 5.U,
              Cat(bootSlotAddr(1)(15, 0), bootSlotAddr(0)(15, 0)),
              0.U(32.W)))))))
  val extTelemOk = hSvcArg <= 3.U
  val extTelemData = Mux(hSvcArg === 0.U,
    Cat(bootCount(15, 0), bootInfo(15, 0)),
    Mux(hSvcArg === 1.U,
      Cat(bootRollbackCtr(7, 0), bootRollbackCount(7, 0),
        bootUpdateAccepted(7, 0), bootUpdateRejected(7, 0)),
      Mux(hSvcArg === 2.U,
        Cat(bootDowngradeRejected(7, 0), bootLastVersion(7, 0),
          bootLastStatus(7, 0), bootLastFault(7, 0)),
        Cat(0.U(16.W), pwrCtl(15, 0)))))
  val extOpKnown = hSvcOp === 0x90.U || hSvcOp === 0x91.U ||
    hSvcOp === 0xa0.U
  val extOpOk = Mux(hSvcOp === 0x90.U, !extNvmEraseBad,
    Mux(hSvcOp === 0x91.U, extNvmInfoOk,
      Mux(hSvcOp === 0xa0.U, extTelemOk, false.B)))
  val extOpData = Mux(hSvcOp === 0x90.U,
    Mux(extNvmEraseBad, 13.U(32.W), hSvcArg),
    Mux(hSvcOp === 0x91.U, extNvmInfoData,
      Mux(hSvcOp === 0xa0.U, extTelemData,
        (0xdead0000L.U(32.W) | hSvcOp))))
  val extOpStatus = Mux(extOpOk, 0.U(8.W), 1.U(8.W))
  val extOpErrCode = Mux(hSvcOp === 0x90.U && extNvmEraseBad,
    13.U(8.W), 1.U(8.W))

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
        Cat(0.U(26.W), hwCqIrqAny, cpIrqPending, preemptReq, trapSeen,
            irqToHost, mboxInValid),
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
  when(hostExtSel) {
    hostRdata := MuxLookup(io.host.addr, 0.U(32.W))(Seq(
      HostRegs.MCU_EXT_IDLE_CTL.U(16.W) -> pwrCtl,
      HostRegs.MCU_EXT_IDLE_STATUS.U(16.W) -> idleStatus,
      HostRegs.MCU_EXT_IDLE_COUNT.U(16.W) -> idleEntries,
      HostRegs.MCU_EXT_WAKE_COUNT.U(16.W) -> wakeCount,
      HostRegs.MCU_EXT_IDLE_CYCLES.U(16.W) -> idleCycles,
      HostRegs.MCU_EXT_WAKE_LAT_LAST.U(16.W) -> wakeLatLast,
      HostRegs.MCU_EXT_WAKE_LAT_MAX.U(16.W) -> wakeLatMax,
      HostRegs.MCU_EXT_IRQ_NEST_MAX.U(16.W) ->
        Cat(0.U(24.W), irqStats0(7, 0)),
      HostRegs.MCU_EXT_IRQ_COUNT.U(16.W) ->
        Cat(0.U(16.W), irqStats1(15, 0)),
      HostRegs.MCU_EXT_IRQ_PENDING_NEST.U(16.W) ->
        Cat(0.U(24.W), irqStats0(15, 8)),
      HostRegs.MCU_EXT_IRQ_LOST.U(16.W) ->
        Cat(0.U(24.W), irqStats0(23, 16)),
      HostRegs.MCU_EXT_IRQ_ORDER.U(16.W) -> irqOrder,
      HostRegs.MCU_EXT_CP_BUSY_MASK.U(16.W) ->
        Cat(0.U(28.W), cpBusyMask),
      HostRegs.MCU_EXT_IRQ_NESTED_TOTAL.U(16.W) ->
        Cat(0.U(16.W), irqStats1(31, 16)),
      HostRegs.MCU_EXT_BOOT_INFO.U(16.W) -> bootInfo
    ))
  }
  when(hostSchedSel) {
    hostRdata := MuxLookup(io.host.addr, 0.U(32.W))(Seq(
      HostRegs.MCU_SCHED_STATE.U(16.W) -> schedState,
      HostRegs.MCU_SCHED_SUBMITS.U(16.W) -> schedSubmits,
      HostRegs.MCU_SCHED_DISPATCHES.U(16.W) -> schedDispatches,
      HostRegs.MCU_SCHED_COMPLETIONS.U(16.W) -> schedCompletions,
      HostRegs.MCU_SCHED_PREEMPTIONS.U(16.W) -> schedPreemptions,
      HostRegs.MCU_SCHED_FAULTS.U(16.W) -> schedFaults,
      HostRegs.MCU_SCHED_QSTATE.U(16.W) -> schedQstate,
      HostRegs.MCU_SCHED_ORDER.U(16.W) -> schedOrder,
      HostRegs.MCU_SCHED_CP_IRQS.U(16.W) -> schedCpIrqs,
      HostRegs.MCU_SCHED_LAST_FAULT.U(16.W) -> schedLastFault,
      HostRegs.MCU_SCHED_PREEMPT_INFO.U(16.W) -> schedPreemptInfo,
      HostRegs.MCU_SCHED_PREEMPT_CYCLES.U(16.W) -> schedPreemptCycles
    ))
  }
  when(hostKcmdSel) {
    hostRdata := MuxLookup(io.host.addr, 0.U(32.W))(Seq(
      HostRegs.KCMD_STATE.U(16.W) -> kcmdState,
      HostRegs.KCMD_HEAD.U(16.W) -> kcmdHead,
      HostRegs.KCMD_TAIL.U(16.W) -> kcmdTail,
      HostRegs.KCMD_DOORBELLS.U(16.W) -> kcmdDoorbells,
      HostRegs.KCMD_CMDS.U(16.W) -> kcmdCmds,
      HostRegs.KCMD_FAULTS.U(16.W) -> kcmdFaults,
      HostRegs.KCMD_LAST_FAULT.U(16.W) -> kcmdLastFault,
      HostRegs.KCMD_FAULT_OFF.U(16.W) -> kcmdFaultOff,
      HostRegs.KCMD_ENGINE_ACTIVE.U(16.W) -> kcmdEngineActive,
      HostRegs.KCMD_RING_BASE.U(16.W) -> kcmdRingBase,
      HostRegs.KCMD_RING_SIZE.U(16.W) -> kcmdRingSize,
      HostRegs.KCMD_LAST_QID.U(16.W) -> kcmdLastQid
    ))
  }
  when(hostA2bSel) {
    hostRdata := MuxLookup(io.host.addr, 0.U(32.W))(Seq(
      HostRegs.A2B_SCHED_QUANTUM.U(16.W) -> a2bSchedQuantum,
      HostRegs.A2B_SCHED_SLICES.U(16.W) -> a2bSchedSlices,
      HostRegs.A2B_SCHED_QUANTUM_EXPIRIES.U(16.W) -> a2bSchedQuantumExpiries,
      HostRegs.A2B_SCHED_SLICE_CYCLES.U(16.W) -> a2bSchedSliceCycles,
      HostRegs.A2B_SCHED_MAX_SLICE_CYCLES.U(16.W) -> a2bSchedMaxSliceCycles,
      HostRegs.A2B_SCHED_PREEMPT_DEFERRED.U(16.W) -> a2bSchedPreemptDeferred,
      HostRegs.A2B_DOORBELL_ACCEPTED.U(16.W) -> a2bDoorbellAccepted,
      HostRegs.A2B_DOORBELL_INVALID.U(16.W) -> a2bDoorbellInvalid,
      HostRegs.A2B_DOORBELL_FAULTS.U(16.W) -> a2bDoorbellFaults,
      HostRegs.A2B_DOORBELL_LAST.U(16.W) -> a2bDoorbellLast,
      HostRegs.A2B_DOORBELL_PENDING.U(16.W) -> Cat(0.U(23.W), dbPending),
      HostRegs.A2B_DOORBELL_RING.U(16.W) -> 0.U(32.W)
    ))
  }
  when(hostA2cSel) {
    val a2cPkt = Seq(
      HostRegs.A2C_PKT_JOBS.U(16.W) -> pktJobs,
      HostRegs.A2C_PKT_BUILT.U(16.W) -> pktBuilt,
      HostRegs.A2C_PKT_DWORDS.U(16.W) -> pktDwords,
      HostRegs.A2C_PKT_LAST.U(16.W) -> pktLast,
      HostRegs.A2C_PKT_TAIL.U(16.W) -> pktTail,
      HostRegs.A2C_PKT_HEAD.U(16.W) -> pktHead,
      HostRegs.A2C_PKT_BASE.U(16.W) -> pktBase,
      HostRegs.A2C_PKT_BYTES.U(16.W) -> pktBytes,
      HostRegs.A2C_PKT_FENCE.U(16.W) -> pktFence
    )
    val a2cSlot0 = Seq(
      HostRegs.A2C_BOOT_SLOT0_FLAGS.U(16.W) -> bootSlotFlags(0),
      HostRegs.A2C_BOOT_SLOT0_VERSION.U(16.W) -> bootSlotVer(0),
      HostRegs.A2C_BOOT_SLOT0_LEN.U(16.W) -> bootSlotLen(0),
      HostRegs.A2C_BOOT_SLOT0_ADDR.U(16.W) -> bootSlotAddr(0)
    ) ++ (0 until 8).map(i =>
      (HostRegs.A2C_BOOT_SLOT0_HASH + (4 * i)).U(16.W) -> bootSlotHash(i))
    val a2cSlot1 = Seq(
      HostRegs.A2C_BOOT_SLOT1_FLAGS.U(16.W) -> bootSlotFlags(1),
      HostRegs.A2C_BOOT_SLOT1_VERSION.U(16.W) -> bootSlotVer(1),
      HostRegs.A2C_BOOT_SLOT1_LEN.U(16.W) -> bootSlotLen(1),
      HostRegs.A2C_BOOT_SLOT1_ADDR.U(16.W) -> bootSlotAddr(1)
    ) ++ (0 until 8).map(i =>
      (HostRegs.A2C_BOOT_SLOT1_HASH + (4 * i)).U(16.W) -> bootSlotHash(8 + i))
    val a2cBoot = Seq(
      HostRegs.A2C_BOOT_ROLLBACK_CTR.U(16.W) -> bootRollbackCtr,
      HostRegs.A2C_BOOT_ROLLBACK_COUNT.U(16.W) -> bootRollbackCount,
      HostRegs.A2C_BOOT_UPDATE_ACCEPTED.U(16.W) -> bootUpdateAccepted,
      HostRegs.A2C_BOOT_UPDATE_REJECTED.U(16.W) -> bootUpdateRejected,
      HostRegs.A2C_BOOT_DOWNGRADE_REJECTED.U(16.W) -> bootDowngradeRejected,
      HostRegs.A2C_BOOT_LAST_STATUS.U(16.W) -> bootLastStatus,
      HostRegs.A2C_BOOT_LAST_VERSION.U(16.W) -> bootLastVersion,
      HostRegs.A2C_BOOT_LAST_FAULT.U(16.W) -> bootLastFault,
      HostRegs.A2C_BOOT_COUNT.U(16.W) -> bootCount
    )
    hostRdata := MuxLookup(io.host.addr, 0.U(32.W))(
      a2cPkt ++ a2cSlot0 ++ a2cSlot1 ++ a2cBoot)
  }
  when(hostA2dSel) {
    hostRdata := MuxLookup(io.host.addr, 0.U(32.W))(Seq(
      HostRegs.A2D_PERSIST_CTL.U(16.W) -> 0.U(32.W),
      HostRegs.A2D_PERSIST_VALID.U(16.W) ->
        Cat(0.U(24.W), a2dPersistValidMask),
      HostRegs.A2D_PERSIST_WIPE_COUNT.U(16.W) -> persistWipeCount,
      HostRegs.A2D_QDESC_SEL.U(16.W) -> Cat(0.U(28.W), a2dQdescSel),
      HostRegs.A2D_QDESC_META.U(16.W) -> a2dSlotField(8),
      HostRegs.A2D_QDESC_BASE_LO.U(16.W) -> a2dSlotField(0),
      HostRegs.A2D_QDESC_BASE_HI.U(16.W) -> a2dSlotField(1),
      HostRegs.A2D_QDESC_SIZE.U(16.W) -> a2dSlotField(2),
      HostRegs.A2D_QDESC_TAIL.U(16.W) -> a2dSlotField(3),
      HostRegs.A2D_QDESC_FENCE_LO.U(16.W) -> a2dSlotField(4),
      HostRegs.A2D_QDESC_FENCE_HI.U(16.W) -> a2dSlotField(5),
      HostRegs.A2D_QDESC_SATP_LO.U(16.W) -> a2dSlotField(6),
      HostRegs.A2D_QDESC_SATP_HI.U(16.W) -> a2dSlotField(7),
      HostRegs.A2D_QDESC_AUX.U(16.W) -> a2dSlotField(9),
      HostRegs.A2D_PERSIST_RESTORED.U(16.W) -> a2dPersistRestored,
      HostRegs.A2D_PERSIST_RESTORE_FAULTS.U(16.W) ->
        a2dPersistRestoreFaults,
      HostRegs.A2D_PERSIST_LAST_FAULT.U(16.W) -> a2dPersistLastFault,
      HostRegs.A2D_PERSIST_GSTATE.U(16.W) ->
        Cat(0.U(31.W), persistSchedEnabled),
      HostRegs.A2D_PERSIST_QUANTUM.U(16.W) -> persistQuantum,
      HostRegs.A2D_RESERVED_0.U(16.W) -> 0.U(32.W),
      HostRegs.A2D_CQ_BASE_LO.U(16.W) -> a2dCqBaseLo,
      HostRegs.A2D_CQ_BASE_HI.U(16.W) -> a2dCqBaseHi,
      HostRegs.A2D_CQ_SIZE.U(16.W) -> a2dCqSize,
      HostRegs.A2D_CQ_ENTRY_SIZE.U(16.W) -> a2dCqEntrySize,
      HostRegs.A2D_CQ_TAIL.U(16.W) -> a2dCqTail,
      HostRegs.A2D_CQ_COUNT.U(16.W) -> a2dCqCount,
      HostRegs.A2D_CQ_SEQ.U(16.W) -> a2dCqSeq,
      HostRegs.A2D_CQ_FAULTS.U(16.W) -> a2dCqFaults,
      HostRegs.A2D_CQ_STATUS.U(16.W) -> a2dCqStatus,
      HostRegs.A2D_CQ_LAST_FAULT.U(16.W) -> a2dCqLastFault,
      HostRegs.A2D_CQ_LAST_RECORD.U(16.W) -> a2dCqLastRecord,
      HostRegs.A2D_RESERVED_1.U(16.W) -> 0.U(32.W)
    ))
  }
  when(hostHwcqSel) {
    hostRdata := hwCqReadData((io.host.addr - HostRegs.HWCQ_BASE.U(16.W))(7, 0))
  }
  when(hostEvqSel) {
    hostRdata := evqReadData((io.host.addr - HostRegs.EVQ_BASE.U(16.W))(7, 0))
  }
  when(hostG74Sel) {
    hostRdata := g74ReadData(g74Off)
  }
  io.host.rdata := hostRdata
  io.host.ready := true.B

  // The idle policy control is writable from the host (threshold changes at
  // runtime); all counters and IRQ evidence are firmware-owned/read-only.
  when(io.host.valid && io.host.write && hostExtSel) {
    when(io.host.addr === HostRegs.MCU_EXT_IDLE_CTL.U(16.W)) {
      pwrCtl := io.host.wdata
    }
  }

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
          fwIdle := false.B
          wakePending := false.B
          idleEntries := 0.U
          wakeCount := 0.U
          idleCycles := 0.U
          wakeLatLast := 0.U
          wakeLatMax := 0.U
          wakeCycleCount := 0.U
          irqStats0 := 0.U
          irqStats1 := 0.U
          irqOrder := 0.U
          bootInfo := 0.U
          schedState := 0.U
          schedSubmits := 0.U
          schedDispatches := 0.U
          schedCompletions := 0.U
          schedPreemptions := 0.U
          schedFaults := 0.U
          schedQstate := 0.U
          schedOrder := 0.U
          schedCpIrqs := 0.U
          schedLastFault := 0.U
          schedPreemptInfo := 0.U
          schedPreemptCycles := 0.U
          kcmdState := 0.U
          kcmdHead := 0.U
          kcmdTail := 0.U
          kcmdDoorbells := 0.U
          kcmdCmds := 0.U
          kcmdFaults := 0.U
          kcmdLastFault := 0.U
          kcmdFaultOff := 0.U
          kcmdEngineActive := 0.U
          kcmdRingBase := 0.U
          kcmdRingSize := 0.U
          kcmdLastQid := 0.U
          a2bSchedQuantum := 0.U
          a2bSchedSlices := 0.U
          a2bSchedQuantumExpiries := 0.U
          a2bSchedSliceCycles := 0.U
          a2bSchedMaxSliceCycles := 0.U
          a2bSchedPreemptDeferred := 0.U
          a2bDoorbellAccepted := 0.U
          a2bDoorbellInvalid := 0.U
          a2bDoorbellFaults := 0.U
          a2bDoorbellLast := 0.U
          a2dCqBaseLo := 0.U
          a2dCqBaseHi := 0.U
          a2dCqSize := 0.U
          a2dCqEntrySize := 0.U
          a2dCqTail := 0.U
          a2dCqCount := 0.U
          a2dCqSeq := 0.U
          a2dCqFaults := 0.U
          a2dCqStatus := 0.U
          a2dCqLastFault := 0.U
          a2dCqLastRecord := 0.U
          a2dPersistRestored := 0.U
          a2dPersistRestoreFaults := 0.U
          a2dPersistLastFault := 0.U
        }
        when(io.host.wdata(2)) { trapSeen := false.B }
        cpOwner := io.host.wdata(3)
      }
      is(HostRegs.MCU_MBOX_IN.U(16.W)) { mboxInData := io.host.wdata }
      is(HostRegs.MCU_MBOX_IN_CTL.U(16.W)) {
        when(io.host.wdata(0)) {
          when(svcCtlCommand) {
            mboxOutData := ctlReplyData
            mboxOutError := ctlReplyError
            mboxOutStatus := ctlReplyStatus
            mboxOutValid := true.B
            irqToHost := true.B
          }.elsewhen(hExtSvcCtlCommand) {
            mboxOutData := extCtlReplyData
            mboxOutError := extCtlReplyError
            mboxOutStatus := extCtlReplyStatus
            mboxOutValid := true.B
            irqToHost := true.B
          }.elsewhen(svcGateReject) {
            mboxOutData := 5.U(32.W)
            mboxOutError := true.B
            mboxOutStatus := 1.U(8.W)
            mboxOutValid := true.B
            irqToHost := true.B
          }.elsewhen(hExtGateReject) {
            mboxOutData := 5.U(32.W)
            mboxOutError := true.B
            mboxOutStatus := 1.U(8.W)
            mboxOutValid := true.B
            irqToHost := true.B
          }.elsewhen(hExtOpCommand) {
            mboxOutData := extOpData
            mboxOutError := !extOpOk
            mboxOutStatus := extOpStatus
            mboxOutValid := true.B
            irqToHost := true.B
          }.otherwise {
            mboxInValid := true.B
            mboxInOpcode := io.host.wdata(15, 8)
          }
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
  when(hostA2dWr) {
    when(io.host.addr === HostRegs.A2D_QDESC_SEL.U(16.W)) {
      a2dQdescSel := io.host.wdata(2, 0)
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
  val isMmio = memAddr >= 0x4000.U(32.W) && memAddr < 0x4400.U(32.W)
  // A2e hardware CQ firmware mirror/event block at 0x5000..0x50ff.
  val isHwcq = memAddr >= 0x5000.U(32.W) && memAddr < 0x5100.U(32.W)
  val isExt = memAddr >= "h80000000".U(32.W)
  val isUnknown = !isLocal && !isMmio && !isHwcq && !isExt

  val ramIdx = memAddr(idxBits + 1, 2)
  val ramRdata = Cat(ram3.read(ramIdx), ram2.read(ramIdx),
                     ram1.read(ramIdx), ram0.read(ramIdx))

  // ------------------------------------------------------------ MCU MMIO
  val mmioOff = memAddr(9, 0)
  val hwcqMmioOff = memAddr(7, 0)
  val hwcqFwRdata = hwCqReadData(hwcqMmioOff)
  val fwPersistWipePulse = memValid && isMmio && (core.io.mem_wstrb =/= 0.U) &&
    !core.io.mem_instr && mmioOff === McuMmio.PERSIST_CTL.U(10.W) &&
    core.io.mem_wdata(0)
  val fwMboxReplyPulse = memValid && isMmio &&
    (core.io.mem_wstrb =/= 0.U) && !core.io.mem_instr &&
    mmioOff === McuMmio.MBOX_OUT_SET.U(10.W) && core.io.mem_wdata(0)
  val persistWipePulse = hostPersistWipePulse || fwPersistWipePulse
  val cpSelStatus = io.cpStatus.rings(cpCtxSel)
  val anyCpBusy = io.cpStatus.rings.map(_.busy).reduce(_ || _)
  val iommuFaultValid = iommu.io.fault.valid || iommuCfgFault
  val iommuFaultCode = Mux(iommuCfgFault,
    DeviceIommu.FAULT_UNSUPPORTED_MODE.U, iommu.io.fault.code)
  val iommuFaultPasid = Mux(iommuCfgFault, 0.U, iommu.io.fault.pasid)
  val iommuFaultWrite = Mux(iommuCfgFault, false.B, iommu.io.fault.write)
  val iommuFaultAddr = Mux(iommuCfgFault, 0.U, iommu.io.fault.addr)
  val iommuStatus = Cat(0.U(11.W), iommuSharedMode, c.mcuSharedMmu.B,
    iommuFaultPasid, iommuFaultCode, iommuTableSize, iommuFaultWrite,
    iommuFaultValid, iommu.io.tableLoaded, iommuEnable)
  val mmioRdata = MuxLookup(mmioOff, 0.U(32.W))(Seq(
    McuMmio.STATUS.U(10.W) ->
      Cat(0.U(26.W), cpOwner, preemptReq, trapSeen, mboxOutValid,
          mboxInValid, fwReady),
    McuMmio.HEARTBEAT.U(10.W) -> heartbeat,
    McuMmio.MBOX_IN.U(10.W) -> mboxInData,
    McuMmio.MBOX_IN_CTL.U(10.W) -> Cat(0.U(16.W), mboxInOpcode, 0.U(7.W), mboxInValid),
    McuMmio.MBOX_OUT.U(10.W) -> mboxOutData,
    McuMmio.IRQ_STATUS.U(10.W) ->
      Cat(0.U(26.W), hwCqIrqAny, cpIrqPending, preemptReq, trapSeen,
          irqToHost, mboxInValid),
    McuMmio.MEM_BASE_LO.U(10.W) -> memBase(31, 0),
    McuMmio.MEM_BASE_HI.U(10.W) ->
      Cat(0.U((32 - hiBaseBits).W), memBase(c.addrBits - 1, 32)),
    McuMmio.GPU_STATUS.U(10.W) -> io.gpuStatus,
    McuMmio.CONTEXT_ID.U(10.W) -> Cat(0.U(16.W), contextId),
    McuMmio.CONTEXT_SWITCHES.U(10.W) -> Cat(0.U(16.W), contextSwitches),
    McuMmio.PREEMPT.U(10.W) -> Cat(0.U(31.W), preemptReq),
    McuMmio.CP_ENABLE.U(10.W) -> Cat(0.U(31.W), cpEnable(cpCtxSel)),
    McuMmio.CP_RING_BASE.U(10.W) -> cpRingBase(cpCtxSel)(31, 0),
    McuMmio.CP_RING_BASE_HI.U(10.W) ->
      Cat(0.U((32 - hiBaseBits).W), cpRingBase(cpCtxSel)(c.addrBits - 1, 32)),
    McuMmio.CP_RING_SIZE.U(10.W) -> cpRingSize(cpCtxSel),
    McuMmio.CP_RING_TAIL.U(10.W) -> cpRingTail(cpCtxSel),
    McuMmio.CP_RING_HEAD.U(10.W) -> cpSelStatus.head,
    McuMmio.CP_FENCE_SEQ_LO.U(10.W) -> cpFenceSeq(cpCtxSel)(31, 0),
    McuMmio.CP_FENCE_SEQ_HI.U(10.W) -> cpFenceSeq(cpCtxSel)(63, 32),
    McuMmio.CP_FENCE_ACK_LO.U(10.W) -> cpSelStatus.fenceAck(31, 0),
    McuMmio.CP_FENCE_ACK_HI.U(10.W) -> cpSelStatus.fenceAck(63, 32),
    McuMmio.CP_IRQ_STATUS.U(10.W) -> Cat(0.U(28.W), cpSelStatus.irqStatus),
    McuMmio.CP_IRQ_MASK.U(10.W) -> Cat(0.U(28.W), cpIrqMask(cpCtxSel)),
    McuMmio.CP_STATUS.U(10.W) ->
      Cat(0.U(28.W), cpSelStatus.pending, cpSelStatus.enable,
          cpSelStatus.fault, anyCpBusy),
    McuMmio.CP_FAULT.U(10.W) -> Cat(0.U(24.W), cpSelStatus.faultCode),
    McuMmio.CP_ROP_PASSED.U(10.W) -> io.cpStatus.ropPassed,
    McuMmio.CP_OWNER.U(10.W) -> Cat(0.U(31.W), cpOwner),
    McuMmio.LEGACY_SCRATCH.U(10.W) -> 0.U(32.W),
    McuMmio.CP_CTX_SEL.U(10.W) -> Cat(0.U((32 - cpCtxBits).W), cpCtxSel),
    McuMmio.CP_CTX_PRIORITY.U(10.W) ->
      Cat(0.U(30.W), cpPriority(cpCtxSel)),
    McuMmio.CP_CTX_PREEMPT.U(10.W) ->
      Cat(0.U(31.W), cpPreempt(cpCtxSel)),
    McuMmio.CP_CTX_RESET.U(10.W) -> 0.U(32.W),
    McuMmio.CP_CTX_COUNT.U(10.W) -> nCpCtx.U(32.W),
    McuMmio.CP_CTX_PT_ENABLE.U(10.W) -> Cat(0.U(31.W), cpPtEnable(cpCtxSel)),
    McuMmio.CP_CTX_PT_SATP_LO.U(10.W) -> cpPtSatp(cpCtxSel)(31, 0),
    McuMmio.CP_CTX_PT_SATP_HI.U(10.W) -> cpPtSatp(cpCtxSel)(63, 32),
    McuMmio.CP_CTX_PT_VMID.U(10.W) -> Cat(0.U(24.W), cpPtVmid(cpCtxSel)),
    McuMmio.IOMMU_CTL.U(10.W) ->
      Cat(0.U(30.W), iommuSharedMode, iommuEnable),
    McuMmio.IOMMU_PASID.U(10.W) ->
      Cat(0.U(21.W), iommuVmid, iommuPasid),
    McuMmio.IOMMU_TABLE_BASE_LO.U(10.W) -> iommuTableBase(31, 0),
    McuMmio.IOMMU_TABLE_BASE_HI.U(10.W) ->
      Cat(0.U((32 - hiBaseBits).W), iommuTableBase(c.addrBits - 1, 32)),
    McuMmio.IOMMU_TABLE_SIZE.U(10.W) -> Cat(0.U(28.W), iommuTableSize),
    McuMmio.IOMMU_TABLE_LOAD.U(10.W) -> 0.U(32.W),
    McuMmio.IOMMU_FLUSH.U(10.W) -> 0.U(32.W),
    McuMmio.IOMMU_FLUSH_PASID.U(10.W) -> 0.U(32.W),
    McuMmio.IOMMU_STATUS.U(10.W) -> iommuStatus,
    McuMmio.IOMMU_FAULT_ADDR_LO.U(10.W) -> iommuFaultAddr(31, 0),
    McuMmio.IOMMU_FAULT_ADDR_HI.U(10.W) ->
      Cat(0.U((32 - hiBaseBits).W), iommuFaultAddr(c.addrBits - 1, 32)),
    McuMmio.IOMMU_FAULT_CLEAR.U(10.W) -> 0.U(32.W),
    McuMmio.IOMMU_TEST_RESULT.U(10.W) -> iommuTestResult,
    McuMmio.PWR_CTL.U(10.W) -> pwrCtl,
    McuMmio.PWR_STATE.U(10.W) -> Cat(0.U(31.W), fwIdle),
    McuMmio.IRQ_STATS0.U(10.W) -> irqStats0,
    McuMmio.IRQ_STATS1.U(10.W) -> irqStats1,
    McuMmio.IRQ_ORDER.U(10.W) -> irqOrder,
    McuMmio.BOOT_INFO.U(10.W) -> bootInfo,
    McuMmio.CP_CTX_RING_MODE.U(10.W) -> Cat(0.U(31.W), cpRingMode(cpCtxSel)),
    McuMmio.CP_CTX_PREEMPT_STATUS.U(10.W) ->
      Cat(0.U(24.W), io.cpStatus.preemptStatus(cpCtxSel)),
    McuMmio.CP_CTX_PREEMPT_CYCLES.U(10.W) ->
      io.cpStatus.preemptCycles(cpCtxSel),
    McuMmio.CP_CTX_RESUME.U(10.W) -> 0.U(32.W),
    McuMmio.CP_CTX_WG_PROGRESS.U(10.W) ->
      io.cpStatus.preemptProgress(cpCtxSel),
    McuMmio.CP_CTX_SAVED_WG.U(10.W) ->
      io.cpStatus.preemptSavedWg(cpCtxSel),
    McuMmio.CP_CTX_ENGINE.U(10.W) -> Cat(0.U(30.W), cpEngine(cpCtxSel)),
    McuMmio.KCMD_STATE.U(10.W) -> kcmdState,
    McuMmio.KCMD_HEAD.U(10.W) -> kcmdHead,
    McuMmio.KCMD_TAIL.U(10.W) -> kcmdTail,
    McuMmio.KCMD_DOORBELLS.U(10.W) -> kcmdDoorbells,
    McuMmio.KCMD_CMDS.U(10.W) -> kcmdCmds,
    McuMmio.KCMD_FAULTS.U(10.W) -> kcmdFaults,
    McuMmio.KCMD_LAST_FAULT.U(10.W) -> kcmdLastFault,
    McuMmio.KCMD_FAULT_OFF.U(10.W) -> kcmdFaultOff,
    McuMmio.KCMD_ENGINE_ACTIVE.U(10.W) -> kcmdEngineActive,
    McuMmio.KCMD_RING_BASE.U(10.W) -> kcmdRingBase,
    McuMmio.KCMD_RING_SIZE.U(10.W) -> kcmdRingSize,
    McuMmio.KCMD_LAST_QID.U(10.W) -> kcmdLastQid,
    McuMmio.SCHED_STATE.U(10.W) -> schedState,
    McuMmio.SCHED_SUBMITS.U(10.W) -> schedSubmits,
    McuMmio.SCHED_DISPATCHES.U(10.W) -> schedDispatches,
    McuMmio.SCHED_COMPLETIONS.U(10.W) -> schedCompletions,
    McuMmio.SCHED_PREEMPTIONS.U(10.W) -> schedPreemptions,
    McuMmio.SCHED_FAULTS.U(10.W) -> schedFaults,
    McuMmio.SCHED_QSTATE.U(10.W) -> schedQstate,
    McuMmio.SCHED_ORDER.U(10.W) -> schedOrder,
    McuMmio.SCHED_CP_IRQS.U(10.W) -> schedCpIrqs,
    McuMmio.SCHED_LAST_FAULT.U(10.W) -> schedLastFault,
    McuMmio.SCHED_PREEMPT_INFO.U(10.W) -> schedPreemptInfo,
    McuMmio.SCHED_PREEMPT_CYCLES.U(10.W) -> schedPreemptCycles,
    McuMmio.CYCLE_COUNT.U(10.W) -> mcuCycleCount,
    McuMmio.DOORBELL_PENDING.U(10.W) -> Cat(0.U(23.W), dbPending),
    McuMmio.DOORBELL_SEL.U(10.W) -> Cat(0.U(28.W), dbSel),
    McuMmio.DOORBELL_INFO.U(10.W) ->
      Cat(0.U(21.W), dbMalformed(dbSel), dbEngine(dbSel), dbOwner(dbSel)),
    McuMmio.DOORBELL_ACK.U(10.W) -> 0.U(32.W),
    McuMmio.A2B_SCHED_QUANTUM.U(10.W) -> a2bSchedQuantum,
    McuMmio.A2B_SCHED_SLICES.U(10.W) -> a2bSchedSlices,
    McuMmio.A2B_SCHED_QUANTUM_EXPIRIES.U(10.W) -> a2bSchedQuantumExpiries,
    McuMmio.A2B_SCHED_SLICE_CYCLES.U(10.W) -> a2bSchedSliceCycles,
    McuMmio.A2B_SCHED_MAX_SLICE_CYCLES.U(10.W) -> a2bSchedMaxSliceCycles,
    McuMmio.A2B_SCHED_PREEMPT_DEFERRED.U(10.W) -> a2bSchedPreemptDeferred,
    McuMmio.A2B_DOORBELL_ACCEPTED.U(10.W) -> a2bDoorbellAccepted,
    McuMmio.A2B_DOORBELL_INVALID.U(10.W) -> a2bDoorbellInvalid,
    McuMmio.A2B_DOORBELL_FAULTS.U(10.W) -> a2bDoorbellFaults,
    McuMmio.A2B_DOORBELL_LAST.U(10.W) -> a2bDoorbellLast
  ) ++ Seq(
    McuMmio.PKT_JOBS.U(10.W) -> pktJobs,
    McuMmio.PKT_BUILT.U(10.W) -> pktBuilt,
    McuMmio.PKT_DWORDS.U(10.W) -> pktDwords,
    McuMmio.PKT_LAST.U(10.W) -> pktLast,
    McuMmio.PKT_TAIL.U(10.W) -> pktTail,
    McuMmio.PKT_HEAD.U(10.W) -> pktHead,
    McuMmio.PKT_BASE.U(10.W) -> pktBase,
    McuMmio.PKT_BYTES.U(10.W) -> pktBytes,
    McuMmio.PKT_FENCE.U(10.W) -> pktFence,
    McuMmio.BOOT_ROLLBACK_CTR.U(10.W) -> bootRollbackCtr,
    McuMmio.BOOT_ROLLBACK_COUNT.U(10.W) -> bootRollbackCount,
    McuMmio.BOOT_UPDATE_ACCEPTED.U(10.W) -> bootUpdateAccepted,
    McuMmio.BOOT_UPDATE_REJECTED.U(10.W) -> bootUpdateRejected,
    McuMmio.BOOT_DOWNGRADE_REJECTED.U(10.W) -> bootDowngradeRejected,
    McuMmio.BOOT_LAST_STATUS.U(10.W) -> bootLastStatus,
    McuMmio.BOOT_LAST_VERSION.U(10.W) -> bootLastVersion,
    McuMmio.BOOT_LAST_FAULT.U(10.W) -> bootLastFault,
    McuMmio.BOOT_COUNT.U(10.W) -> bootCount
  ) ++ (Seq(
    McuMmio.BOOT_SLOT0 + McuMmio.BOOT_SLOT_FLAGS,
    McuMmio.BOOT_SLOT0 + McuMmio.BOOT_SLOT_VERSION,
    McuMmio.BOOT_SLOT0 + McuMmio.BOOT_SLOT_LEN,
    McuMmio.BOOT_SLOT0 + McuMmio.BOOT_SLOT_ADDR
  ).zipWithIndex.map { case (off, i) => off.U(10.W) -> Seq(
    bootSlotFlags(0), bootSlotVer(0), bootSlotLen(0), bootSlotAddr(0))(i) }
    ++ (0 until 8).map(i =>
      (McuMmio.BOOT_SLOT0 + McuMmio.BOOT_SLOT_HASH + 4 * i).U(10.W) ->
        bootSlotHash(i))
    ++ Seq(
      McuMmio.BOOT_SLOT1 + McuMmio.BOOT_SLOT_FLAGS,
      McuMmio.BOOT_SLOT1 + McuMmio.BOOT_SLOT_VERSION,
      McuMmio.BOOT_SLOT1 + McuMmio.BOOT_SLOT_LEN,
      McuMmio.BOOT_SLOT1 + McuMmio.BOOT_SLOT_ADDR
    ).zipWithIndex.map { case (off, i) => off.U(10.W) -> Seq(
      bootSlotFlags(1), bootSlotVer(1), bootSlotLen(1), bootSlotAddr(1))(i) }
    ++ (0 until 8).map(i =>
      (McuMmio.BOOT_SLOT1 + McuMmio.BOOT_SLOT_HASH + 4 * i).U(10.W) ->
        bootSlotHash(8 + i))
    ++ (for (i <- 0 until 8; j <- 0 until McuMmio.PERSIST_SLOT_WORDS)
      yield (McuMmio.PERSIST_SLOT_BASE +
        i * McuMmio.PERSIST_SLOT_STRIDE + j * 4).U(10.W) ->
        persistSlots(i * McuMmio.PERSIST_SLOT_WORDS + j))
    ++ Seq(
      McuMmio.PERSIST_CTL.U(10.W) -> 0.U(32.W),
      McuMmio.PERSIST_GSTATE.U(10.W) ->
        Cat(0.U(31.W), persistSchedEnabled),
      McuMmio.PERSIST_QUANTUM.U(10.W) -> persistQuantum,
      McuMmio.PERSIST_STATUS.U(10.W) ->
        Cat(0.U(24.W), a2dPersistValidMask),
      McuMmio.PERSIST_WIPE_COUNT.U(10.W) -> persistWipeCount,
      McuMmio.CQ_BASE_LO.U(10.W) -> a2dCqBaseLo,
      McuMmio.CQ_BASE_HI.U(10.W) -> a2dCqBaseHi,
      McuMmio.CQ_SIZE.U(10.W) -> a2dCqSize,
      McuMmio.CQ_ENTRY_SIZE.U(10.W) -> a2dCqEntrySize,
      McuMmio.CQ_TAIL.U(10.W) -> a2dCqTail,
      McuMmio.CQ_COUNT.U(10.W) -> a2dCqCount,
      McuMmio.CQ_SEQ.U(10.W) -> a2dCqSeq,
      McuMmio.CQ_FAULTS.U(10.W) -> a2dCqFaults,
      McuMmio.CQ_STATUS.U(10.W) -> a2dCqStatus,
      McuMmio.CQ_LAST_FAULT.U(10.W) -> a2dCqLastFault,
      McuMmio.CQ_LAST_RECORD.U(10.W) -> a2dCqLastRecord,
      McuMmio.PERSIST_RESTORED.U(10.W) -> a2dPersistRestored,
      McuMmio.PERSIST_RESTORE_FAULTS.U(10.W) ->
        a2dPersistRestoreFaults,
      McuMmio.PERSIST_LAST_FAULT.U(10.W) -> a2dPersistLastFault)))

  when(memValid && isMmio && (core.io.mem_wstrb =/= 0.U) && !core.io.mem_instr) {
    switch(mmioOff) {
      is(McuMmio.STATUS.U(10.W)) { when(core.io.mem_wdata(0)) { fwReady := true.B } }
      is(McuMmio.HEARTBEAT.U(10.W)) { heartbeat := core.io.mem_wdata }
      is(McuMmio.MBOX_IN_ACK.U(10.W)) {
        when(core.io.mem_wdata(0)) { mboxInValid := false.B }
      }
      is(McuMmio.MBOX_OUT.U(10.W)) { mboxOutData := core.io.mem_wdata }
      is(McuMmio.MBOX_OUT_SET.U(10.W)) {
        when(core.io.mem_wdata(0)) {
          mboxOutValid := true.B
          mboxOutError := core.io.mem_wdata(1)
          mboxOutStatus := core.io.mem_wdata(15, 8)
          irqToHost := true.B
        }.otherwise {
          mboxOutValid := false.B
        }
      }
      is(McuMmio.IRQ_CLEAR.U(10.W)) {
        when(core.io.mem_wdata(0)) { mboxInValid := false.B }
        when(core.io.mem_wdata(1)) { irqToHost := false.B }
      }
      is(McuMmio.MEM_BASE_LO.U(10.W)) {
        memBase := Cat(memBase(c.addrBits - 1, 32), core.io.mem_wdata)
      }
      is(McuMmio.MEM_BASE_HI.U(10.W)) {
        memBase := Cat(core.io.mem_wdata(hiBaseBits - 1, 0), memBase(31, 0))
      }
      is(McuMmio.GPU_LAUNCH.U(10.W)) {
        when(core.io.mem_wdata(0)) { gpuLaunchPulse := true.B }
      }
      is(McuMmio.CONTEXT_ID.U(10.W)) { contextId := core.io.mem_wdata(15, 0) }
      is(McuMmio.CONTEXT_SWITCHES.U(10.W)) {
        contextSwitches := core.io.mem_wdata(15, 0)
      }
      is(McuMmio.PREEMPT_ACK.U(10.W)) {
        when(core.io.mem_wdata(0)) {
          preemptReq := false.B
          preemptAck := true.B
        }
      }
      is(McuMmio.CP_ENABLE.U(10.W)) { cpEnable(cpCtxSel) := core.io.mem_wdata(0) }
      is(McuMmio.CP_RING_BASE.U(10.W)) {
        cpRingBase(cpCtxSel) :=
          Cat(cpRingBase(cpCtxSel)(c.addrBits - 1, 32), core.io.mem_wdata)
      }
      is(McuMmio.CP_RING_BASE_HI.U(10.W)) {
        cpRingBase(cpCtxSel) :=
          Cat(core.io.mem_wdata(hiBaseBits - 1, 0), cpRingBase(cpCtxSel)(31, 0))
      }
      is(McuMmio.CP_RING_SIZE.U(10.W)) { cpRingSize(cpCtxSel) := core.io.mem_wdata }
      is(McuMmio.CP_RING_TAIL.U(10.W)) { cpRingTail(cpCtxSel) := core.io.mem_wdata }
      is(McuMmio.CP_FENCE_SEQ_LO.U(10.W)) {
        cpFenceSeq(cpCtxSel) :=
          Cat(cpFenceSeq(cpCtxSel)(63, 32), core.io.mem_wdata)
      }
      is(McuMmio.CP_FENCE_SEQ_HI.U(10.W)) {
        cpFenceSeq(cpCtxSel) :=
          Cat(core.io.mem_wdata, cpFenceSeq(cpCtxSel)(31, 0))
      }
      is(McuMmio.CP_IRQ_MASK.U(10.W)) { cpIrqMask(cpCtxSel) := core.io.mem_wdata(3, 0) }
      is(McuMmio.CP_IRQ_CLEAR.U(10.W)) {
        when(core.io.mem_wdata(0)) { cpIrqClearPulse(cpCtxSel) := true.B }
      }
      is(McuMmio.CP_CLEAR_FAULT.U(10.W)) {
        when(core.io.mem_wdata(0)) { cpClearFaultPulse(cpCtxSel) := true.B }
      }
      is(McuMmio.LEGACY_SCRATCH.U(10.W)) { /* legacy software scratch; no hardware state */ }
      is(McuMmio.CP_CTX_SEL.U(10.W)) {
        when(core.io.mem_wdata(cpCtxBits - 1, 0) <= (nCpCtx - 1).U) {
          cpCtxSel := core.io.mem_wdata(cpCtxBits - 1, 0)
        }
      }
      is(McuMmio.CP_CTX_PRIORITY.U(10.W)) {
        cpPriority(cpCtxSel) := core.io.mem_wdata(1, 0)
      }
      is(McuMmio.CP_CTX_PREEMPT.U(10.W)) {
        cpPreempt(cpCtxSel) := core.io.mem_wdata(0)
      }
      is(McuMmio.CP_CTX_RESET.U(10.W)) {
        when(core.io.mem_wdata(0)) { cpResetPulse(cpCtxSel) := true.B }
      }
      is(McuMmio.CP_CTX_PT_ENABLE.U(10.W)) {
        cpPtEnable(cpCtxSel) := core.io.mem_wdata(0)
      }
      is(McuMmio.CP_CTX_PT_SATP_LO.U(10.W)) {
        cpPtSatp(cpCtxSel) := Cat(cpPtSatp(cpCtxSel)(63, 32), core.io.mem_wdata)
      }
      is(McuMmio.CP_CTX_PT_SATP_HI.U(10.W)) {
        cpPtSatp(cpCtxSel) := Cat(core.io.mem_wdata, cpPtSatp(cpCtxSel)(31, 0))
      }
      is(McuMmio.CP_CTX_PT_VMID.U(10.W)) {
        cpPtVmid(cpCtxSel) := core.io.mem_wdata(7, 0)
      }
      is(McuMmio.IOMMU_CTL.U(10.W)) {
        val reservedOrUnsupported =
          core.io.mem_wdata(31, 2).orR ||
            (core.io.mem_wdata(1) && !c.mcuSharedMmu.B)
        when(reservedOrUnsupported) {
          iommuCfgFault := true.B
        }.otherwise {
          iommuEnable := core.io.mem_wdata(0)
          if (c.mcuSharedMmu) {
            when(core.io.mem_wdata(1) && !iommuSharedMode) {
              iommuSharedModeFlushPulse := true.B
            }
            iommuSharedMode := core.io.mem_wdata(1)
          }
        }
      }
      is(McuMmio.IOMMU_PASID.U(10.W)) {
        when(core.io.mem_wdata(31, 11).orR) {
          iommuCfgFault := true.B
        }.otherwise {
          iommuPasid := core.io.mem_wdata(2, 0)
          iommuVmid := core.io.mem_wdata(10, 3)
        }
      }
      is(McuMmio.IOMMU_TABLE_BASE_LO.U(10.W)) {
        iommuTableBase :=
          Cat(iommuTableBase(c.addrBits - 1, 32), core.io.mem_wdata)
      }
      is(McuMmio.IOMMU_TABLE_BASE_HI.U(10.W)) {
        iommuTableBase :=
          Cat(core.io.mem_wdata(hiBaseBits - 1, 0), iommuTableBase(31, 0))
      }
      is(McuMmio.IOMMU_TABLE_SIZE.U(10.W)) {
        iommuTableSize := core.io.mem_wdata(3, 0)
      }
      is(McuMmio.IOMMU_TABLE_LOAD.U(10.W)) {
        when(core.io.mem_wdata(0)) { iommuLoadPulse := true.B }
      }
      is(McuMmio.IOMMU_FLUSH.U(10.W)) {
        when(core.io.mem_wdata(0)) { iommuFlushPulse := true.B }
      }
      is(McuMmio.IOMMU_FLUSH_PASID.U(10.W)) {
        when(core.io.mem_wdata(0)) { iommuFlushPasidPulse := true.B }
      }
      is(McuMmio.IOMMU_FAULT_CLEAR.U(10.W)) {
        when(core.io.mem_wdata(0)) { iommuFaultClearPulse := true.B }
      }
      is(McuMmio.IOMMU_TEST_RESULT.U(10.W)) {
        iommuTestResult := core.io.mem_wdata
      }
      is(McuMmio.PWR_CTL.U(10.W)) { pwrCtl := core.io.mem_wdata }
      is(McuMmio.PWR_STATE.U(10.W)) {
        when(core.io.mem_wdata(0)) {
          when(!fwIdle) {
            fwIdle := true.B
            wakePending := false.B
            wakeCycleCount := 0.U
            idleEntries := idleEntries + 1.U
          }
        }.otherwise {
          when(fwIdle) {
            fwIdle := false.B
            when(wakePending) {
              wakeCount := wakeCount + 1.U
              wakeLatLast := wakeCycleCount
              when(wakeCycleCount > wakeLatMax) {
                wakeLatMax := wakeCycleCount
              }
            }
            wakePending := false.B
          }
        }
      }
      is(McuMmio.IRQ_STATS0.U(10.W)) { irqStats0 := core.io.mem_wdata }
      is(McuMmio.IRQ_STATS1.U(10.W)) { irqStats1 := core.io.mem_wdata }
      is(McuMmio.IRQ_ORDER.U(10.W)) { irqOrder := core.io.mem_wdata }
      is(McuMmio.BOOT_INFO.U(10.W)) { bootInfo := core.io.mem_wdata }
      is(McuMmio.CP_CTX_RING_MODE.U(10.W)) {
        cpRingMode(cpCtxSel) := core.io.mem_wdata(0)
      }
      is(McuMmio.CP_CTX_RESUME.U(10.W)) {
        when(core.io.mem_wdata(0)) { cpPreempt(cpCtxSel) := false.B }
      }
      is(McuMmio.CP_CTX_ENGINE.U(10.W)) {
        cpEngine(cpCtxSel) := core.io.mem_wdata(1, 0)
      }
      is(McuMmio.KCMD_STATE.U(10.W)) { kcmdState := core.io.mem_wdata }
      is(McuMmio.KCMD_HEAD.U(10.W)) { kcmdHead := core.io.mem_wdata }
      is(McuMmio.KCMD_TAIL.U(10.W)) { kcmdTail := core.io.mem_wdata }
      is(McuMmio.KCMD_DOORBELLS.U(10.W)) { kcmdDoorbells := core.io.mem_wdata }
      is(McuMmio.KCMD_CMDS.U(10.W)) { kcmdCmds := core.io.mem_wdata }
      is(McuMmio.KCMD_FAULTS.U(10.W)) { kcmdFaults := core.io.mem_wdata }
      is(McuMmio.KCMD_LAST_FAULT.U(10.W)) { kcmdLastFault := core.io.mem_wdata }
      is(McuMmio.KCMD_FAULT_OFF.U(10.W)) { kcmdFaultOff := core.io.mem_wdata }
      is(McuMmio.KCMD_ENGINE_ACTIVE.U(10.W)) { kcmdEngineActive := core.io.mem_wdata }
      is(McuMmio.KCMD_RING_BASE.U(10.W)) { kcmdRingBase := core.io.mem_wdata }
      is(McuMmio.KCMD_RING_SIZE.U(10.W)) { kcmdRingSize := core.io.mem_wdata }
      is(McuMmio.KCMD_LAST_QID.U(10.W)) { kcmdLastQid := core.io.mem_wdata }
      is(McuMmio.SCHED_STATE.U(10.W)) { schedState := core.io.mem_wdata }
      is(McuMmio.SCHED_SUBMITS.U(10.W)) { schedSubmits := core.io.mem_wdata }
      is(McuMmio.SCHED_DISPATCHES.U(10.W)) { schedDispatches := core.io.mem_wdata }
      is(McuMmio.SCHED_COMPLETIONS.U(10.W)) { schedCompletions := core.io.mem_wdata }
      is(McuMmio.SCHED_PREEMPTIONS.U(10.W)) { schedPreemptions := core.io.mem_wdata }
      is(McuMmio.SCHED_FAULTS.U(10.W)) { schedFaults := core.io.mem_wdata }
      is(McuMmio.SCHED_QSTATE.U(10.W)) { schedQstate := core.io.mem_wdata }
      is(McuMmio.SCHED_ORDER.U(10.W)) { schedOrder := core.io.mem_wdata }
      is(McuMmio.SCHED_CP_IRQS.U(10.W)) { schedCpIrqs := core.io.mem_wdata }
      is(McuMmio.SCHED_LAST_FAULT.U(10.W)) { schedLastFault := core.io.mem_wdata }
      is(McuMmio.SCHED_PREEMPT_INFO.U(10.W)) { schedPreemptInfo := core.io.mem_wdata }
      is(McuMmio.SCHED_PREEMPT_CYCLES.U(10.W)) { schedPreemptCycles := core.io.mem_wdata }
      is(McuMmio.DOORBELL_SEL.U(10.W)) {
        when(core.io.mem_wdata(3, 0) <= 8.U) { dbSel := core.io.mem_wdata(3, 0) }
      }
      is(McuMmio.DOORBELL_ACK.U(10.W)) { /* W1P clear handled below */ }
      is(McuMmio.A2B_SCHED_QUANTUM.U(10.W)) { a2bSchedQuantum := core.io.mem_wdata }
      is(McuMmio.A2B_SCHED_SLICES.U(10.W)) { a2bSchedSlices := core.io.mem_wdata }
      is(McuMmio.A2B_SCHED_QUANTUM_EXPIRIES.U(10.W)) {
        a2bSchedQuantumExpiries := core.io.mem_wdata
      }
      is(McuMmio.A2B_SCHED_SLICE_CYCLES.U(10.W)) { a2bSchedSliceCycles := core.io.mem_wdata }
      is(McuMmio.A2B_SCHED_MAX_SLICE_CYCLES.U(10.W)) {
        a2bSchedMaxSliceCycles := core.io.mem_wdata
      }
      is(McuMmio.A2B_SCHED_PREEMPT_DEFERRED.U(10.W)) {
        a2bSchedPreemptDeferred := core.io.mem_wdata
      }
      is(McuMmio.A2B_DOORBELL_ACCEPTED.U(10.W)) { a2bDoorbellAccepted := core.io.mem_wdata }
      is(McuMmio.A2B_DOORBELL_INVALID.U(10.W)) { a2bDoorbellInvalid := core.io.mem_wdata }
      is(McuMmio.A2B_DOORBELL_FAULTS.U(10.W)) { a2bDoorbellFaults := core.io.mem_wdata }
      is(McuMmio.A2B_DOORBELL_LAST.U(10.W)) { a2bDoorbellLast := core.io.mem_wdata }
      is(McuMmio.PKT_JOBS.U(10.W)) { pktJobs := core.io.mem_wdata }
      is(McuMmio.PKT_BUILT.U(10.W)) { pktBuilt := core.io.mem_wdata }
      is(McuMmio.PKT_DWORDS.U(10.W)) { pktDwords := core.io.mem_wdata }
      is(McuMmio.PKT_LAST.U(10.W)) { pktLast := core.io.mem_wdata }
      is(McuMmio.PKT_TAIL.U(10.W)) { pktTail := core.io.mem_wdata }
      is(McuMmio.PKT_HEAD.U(10.W)) { pktHead := core.io.mem_wdata }
      is(McuMmio.PKT_BASE.U(10.W)) { pktBase := core.io.mem_wdata }
      is(McuMmio.PKT_BYTES.U(10.W)) { pktBytes := core.io.mem_wdata }
      is(McuMmio.PKT_FENCE.U(10.W)) { pktFence := core.io.mem_wdata }
      is(McuMmio.BOOT_ROLLBACK_CTR.U(10.W)) { bootRollbackCtr := core.io.mem_wdata }
      is(McuMmio.BOOT_ROLLBACK_COUNT.U(10.W)) { bootRollbackCount := core.io.mem_wdata }
      is(McuMmio.BOOT_UPDATE_ACCEPTED.U(10.W)) { bootUpdateAccepted := core.io.mem_wdata }
      is(McuMmio.BOOT_UPDATE_REJECTED.U(10.W)) { bootUpdateRejected := core.io.mem_wdata }
      is(McuMmio.BOOT_DOWNGRADE_REJECTED.U(10.W)) { bootDowngradeRejected := core.io.mem_wdata }
      is(McuMmio.BOOT_LAST_STATUS.U(10.W)) { bootLastStatus := core.io.mem_wdata }
      is(McuMmio.BOOT_LAST_VERSION.U(10.W)) { bootLastVersion := core.io.mem_wdata }
      is(McuMmio.BOOT_LAST_FAULT.U(10.W)) { bootLastFault := core.io.mem_wdata }
      is(McuMmio.BOOT_COUNT.U(10.W)) { bootCount := core.io.mem_wdata }
      is((McuMmio.BOOT_SLOT0 + McuMmio.BOOT_SLOT_FLAGS).U(10.W)) { bootSlotFlags(0) := core.io.mem_wdata }
      is((McuMmio.BOOT_SLOT0 + McuMmio.BOOT_SLOT_VERSION).U(10.W)) { bootSlotVer(0) := core.io.mem_wdata }
      is((McuMmio.BOOT_SLOT0 + McuMmio.BOOT_SLOT_LEN).U(10.W)) { bootSlotLen(0) := core.io.mem_wdata }
      is((McuMmio.BOOT_SLOT0 + McuMmio.BOOT_SLOT_ADDR).U(10.W)) { bootSlotAddr(0) := core.io.mem_wdata }
      is((McuMmio.BOOT_SLOT1 + McuMmio.BOOT_SLOT_FLAGS).U(10.W)) { bootSlotFlags(1) := core.io.mem_wdata }
      is((McuMmio.BOOT_SLOT1 + McuMmio.BOOT_SLOT_VERSION).U(10.W)) { bootSlotVer(1) := core.io.mem_wdata }
      is((McuMmio.BOOT_SLOT1 + McuMmio.BOOT_SLOT_LEN).U(10.W)) { bootSlotLen(1) := core.io.mem_wdata }
      is((McuMmio.BOOT_SLOT1 + McuMmio.BOOT_SLOT_ADDR).U(10.W)) { bootSlotAddr(1) := core.io.mem_wdata }
      is(McuMmio.PERSIST_GSTATE.U(10.W)) { persistSchedEnabled := core.io.mem_wdata(0) }
      is(McuMmio.PERSIST_QUANTUM.U(10.W)) { persistQuantum := core.io.mem_wdata }
      is(McuMmio.CQ_BASE_LO.U(10.W)) { a2dCqBaseLo := core.io.mem_wdata }
      is(McuMmio.CQ_BASE_HI.U(10.W)) { a2dCqBaseHi := core.io.mem_wdata }
      is(McuMmio.CQ_SIZE.U(10.W)) { a2dCqSize := core.io.mem_wdata }
      is(McuMmio.CQ_ENTRY_SIZE.U(10.W)) { a2dCqEntrySize := core.io.mem_wdata }
      is(McuMmio.CQ_TAIL.U(10.W)) { a2dCqTail := core.io.mem_wdata }
      is(McuMmio.CQ_COUNT.U(10.W)) { a2dCqCount := core.io.mem_wdata }
      is(McuMmio.CQ_SEQ.U(10.W)) { a2dCqSeq := core.io.mem_wdata }
      is(McuMmio.CQ_FAULTS.U(10.W)) { a2dCqFaults := core.io.mem_wdata }
      is(McuMmio.CQ_STATUS.U(10.W)) { a2dCqStatus := core.io.mem_wdata }
      is(McuMmio.CQ_LAST_FAULT.U(10.W)) { a2dCqLastFault := core.io.mem_wdata }
      is(McuMmio.CQ_LAST_RECORD.U(10.W)) { a2dCqLastRecord := core.io.mem_wdata }
      is(McuMmio.PERSIST_RESTORED.U(10.W)) { a2dPersistRestored := core.io.mem_wdata }
      is(McuMmio.PERSIST_RESTORE_FAULTS.U(10.W)) {
        a2dPersistRestoreFaults := core.io.mem_wdata
      }
      is(McuMmio.PERSIST_LAST_FAULT.U(10.W)) {
        a2dPersistLastFault := core.io.mem_wdata
      }
      is(McuMmio.PERSIST_CTL.U(10.W)) { /* W1P wipe handled below */ }
    }
    for (i <- 0 until 8) {
      when(mmioOff === (McuMmio.BOOT_SLOT0 + McuMmio.BOOT_SLOT_HASH + 4 * i).U(10.W)) {
        bootSlotHash(i) := core.io.mem_wdata
      }
      when(mmioOff === (McuMmio.BOOT_SLOT1 + McuMmio.BOOT_SLOT_HASH + 4 * i).U(10.W)) {
        bootSlotHash(8 + i) := core.io.mem_wdata
      }
    }
    for (i <- 0 until 8; j <- 0 until McuMmio.PERSIST_SLOT_WORDS) {
      when(mmioOff === (McuMmio.PERSIST_SLOT_BASE +
          i * McuMmio.PERSIST_SLOT_STRIDE + j * 4).U(10.W)) {
        persistSlots(i * McuMmio.PERSIST_SLOT_WORDS + j) := core.io.mem_wdata
      }
    }
  }
  // Explicit persist wipe (firmware PERSIST_CTL W1P or host A2D W1P) clears
  // every slot and the global scheduler state, and is counted. It wins over
  // same-cycle writes so a wipe can never leave a partially valid slot.
  when(persistWipePulse) {
    for (i <- 0 until 8 * McuMmio.PERSIST_SLOT_WORDS) {
      persistSlots(i) := 0.U
    }
    persistSchedEnabled := false.B
    persistQuantum := 0.U
    persistWipeCount := persistWipeCount + 1.U
  }

  // ----------------------------------- G7.4 service split ownership/evidence
  // Service-control commands are answered at the mailbox front-end without
  // waking the firmware. Admitted service-space commands are tracked until
  // the firmware writes MBOX_OUT_SET, then the outcome updates the isolated
  // per-service counters, last accept/reject/fault and state. Rejected calls
  // never reach the firmware and therefore never touch the service domain
  // registers (PWR_CTL / boot slot metadata) or the other service's evidence.
  when(mcuResetPulse) {
    for (i <- 0 until 4) {
      svcLocked(i) := false.B
      svcOwner(i) := 0.U
      svcAuthPending(i) := false.B
      svcFaultLatched(i) := false.B
      svcAccepts(i) := 0.U
      svcRejects(i) := 0.U
      svcFaults(i) := 0.U
      svcAuths(i) := 0.U
      svcLastOp(i) := 0.U
      svcLastErr(i) := 0.U
      svcLastAccept(i) := 0.U
      svcLastAcceptArg(i) := 0.U
      svcLastReject(i) := 0.U
      svcLastRejectArg(i) := 0.U
      svcLastFault(i) := 0.U
      svcLastAuth(i) := 0.U
    }
    svcInFlight := false.B
    svcInFlightId := 0.U
    svcInFlightOp := 0.U
    svcInFlightArg := 0.U
  }.otherwise {
    when(hostMboxCtlWr) {
      when(svcCtlCommand) {
        when(opClaim) {
          when(ctlOk) {
            for (i <- 0 until 2) {
              when(ctlId === i.U(2.W)) {
                svcLocked(i) := true.B
                svcOwner(i) := ctlOwner
                svcAuthPending(i) := false.B
                svcLastOp(i) := hSvcOp
                svcLastErr(i) := 0.U
              }
            }
          }.otherwise {
            when(ctlSvcValid) {
              for (i <- 0 until 2) {
                when(ctlId === i.U(2.W)) {
                  svcRecordReject(i, hSvcOp, hSvcArg, ctlErr, 0.U(8.W))
                }
              }
            }
          }
        }.elsewhen(opAuth) {
          when(ctlOk) {
            for (i <- 0 until 2) {
              when(ctlId === i.U(2.W)) {
                svcAuthPending(i) := true.B
                svcAuths(i) := svcAuths(i) + 1.U
                svcLastAuth(i) := Cat(0.U(6.W), ctlId, 0.U(8.W), ctlOwner,
                  0.U(8.W))
                svcLastOp(i) := hSvcOp
                svcLastErr(i) := 0.U
              }
            }
          }.otherwise {
            when(ctlSvcValid) {
              for (i <- 0 until 2) {
                when(ctlId === i.U(2.W)) {
                  svcLastAuth(i) := Cat(0.U(6.W), ctlId, 0.U(8.W), ctlOwner,
                    ctlErr)
                  svcRecordReject(i, hSvcOp, hSvcArg, ctlErr, 0.U(8.W))
                }
              }
            }
          }
        }.elsewhen(opRelease) {
          when(ctlOk) {
            for (i <- 0 until 2) {
              when(ctlId === i.U(2.W)) {
                svcLocked(i) := false.B
                svcOwner(i) := 0.U
                svcAuthPending(i) := false.B
                svcLastOp(i) := hSvcOp
                svcLastErr(i) := 0.U
              }
            }
          }.otherwise {
            when(ctlSvcValid) {
              for (i <- 0 until 2) {
                when(ctlId === i.U(2.W)) {
                  svcRecordReject(i, hSvcOp, hSvcArg, ctlErr, 0.U(8.W))
                }
              }
            }
          }
        }.elsewhen(opQuery) {
          when(!ctlOk) {
            when(ctlSvcValid) {
              for (i <- 0 until 2) {
                when(ctlId === i.U(2.W)) {
                  svcRecordReject(i, hSvcOp, hSvcArg, ctlErr, 0.U(8.W))
                }
              }
            }
          }
        }.otherwise {
          when(ctlOk) {
            for (i <- 0 until 2) {
              when(ctlId === i.U(2.W)) {
                svcFaultLatched(i) := false.B
                svcAccepts(i) := 0.U
                svcRejects(i) := 0.U
                svcFaults(i) := 0.U
                svcAuths(i) := 0.U
                svcLastOp(i) := 0.U
                svcLastErr(i) := 0.U
                svcLastAccept(i) := 0.U
                svcLastAcceptArg(i) := 0.U
                svcLastReject(i) := 0.U
                svcLastRejectArg(i) := 0.U
                svcLastFault(i) := 0.U
                svcLastAuth(i) := 0.U
              }
            }
          }.otherwise {
            when(ctlSvcValid) {
              for (i <- 0 until 2) {
                when(ctlId === i.U(2.W)) {
                  svcRecordReject(i, hSvcOp, hSvcArg, ctlErr, 0.U(8.W))
                }
              }
            }
          }
        }
      }.elsewhen(hExtSvcCtlCommand) {
        when(extCtlSvcValid) {
          for (i <- 2 until 4) {
            when(ctlSvc === i.U(8.W)) {
              when(extOpCap) {
                // capability query mutates no state
              }.elsewhen(extOpClaim) {
                when(extCtlOk) {
                  svcLocked(i) := true.B
                  svcOwner(i) := ctlOwner
                  svcAuthPending(i) := false.B
                  svcLastOp(i) := hSvcOp
                  svcLastErr(i) := 0.U
                }.otherwise {
                  svcRecordReject(i, hSvcOp, hSvcArg, extCtlErr, 0.U(8.W))
                }
              }.elsewhen(extOpAuth) {
                when(extCtlOk) {
                  svcAuthPending(i) := true.B
                  svcAuths(i) := svcAuths(i) + 1.U
                  svcLastAuth(i) := Cat(0.U(6.W), ctlSvc(1, 0),
                    0.U(8.W), ctlOwner, 0.U(8.W))
                  svcLastOp(i) := hSvcOp
                  svcLastErr(i) := 0.U
                }.otherwise {
                  svcLastAuth(i) := Cat(0.U(6.W), ctlSvc(1, 0),
                    0.U(8.W), ctlOwner, extCtlErr)
                  svcRecordReject(i, hSvcOp, hSvcArg, extCtlErr, 0.U(8.W))
                }
              }.elsewhen(extOpRelease) {
                when(extCtlOk) {
                  svcLocked(i) := false.B
                  svcOwner(i) := 0.U
                  svcAuthPending(i) := false.B
                  svcLastOp(i) := hSvcOp
                  svcLastErr(i) := 0.U
                }.otherwise {
                  svcRecordReject(i, hSvcOp, hSvcArg, extCtlErr, 0.U(8.W))
                }
              }.elsewhen(extOpQuery) {
                when(!extQueryOk) {
                  svcRecordReject(i, hSvcOp, hSvcArg, extCtlErr, 0.U(8.W))
                }
              }.otherwise { // clear
                when(extCtlOk) {
                  svcFaultLatched(i) := false.B
                  svcAccepts(i) := 0.U
                  svcRejects(i) := 0.U
                  svcFaults(i) := 0.U
                  svcAuths(i) := 0.U
                  svcLastOp(i) := 0.U
                  svcLastErr(i) := 0.U
                  svcLastAccept(i) := 0.U
                  svcLastAcceptArg(i) := 0.U
                  svcLastReject(i) := 0.U
                  svcLastRejectArg(i) := 0.U
                  svcLastFault(i) := 0.U
                  svcLastAuth(i) := 0.U
                }.otherwise {
                  svcRecordReject(i, hSvcOp, hSvcArg, extCtlErr, 0.U(8.W))
                }
              }
            }
          }
        }.otherwise {
          // Invalid service id for an extended control command: reject on
          // service 0 only for deterministic evidence like legacy invalid IDs
          // (no service arrays are touched when svc is not 2/3).
        }
      }.elsewhen(svcGateReject) {
        svcInFlight := false.B
        for (i <- 0 until 2) {
          when(hSvcId === i.U(2.W)) {
            svcRecordReject(i, hSvcOp, hSvcArg, 5.U(8.W), 0.U(8.W))
          }
        }
      }.elsewhen(hExtGateReject) {
        svcInFlight := false.B
        for (i <- 2 until 4) {
          when(hExtSvcId === i.U(2.W)) {
            svcRecordReject(i, hSvcOp, hSvcArg, 5.U(8.W), 0.U(8.W))
          }
        }
      }.elsewhen(hExtOpCommand) {
        for (i <- 2 until 4) {
          when(hExtSvcId === i.U(2.W)) {
            when(svcLocked(i) && svcAuthPending(i)) {
              svcAuthPending(i) := false.B
            }
            when(extOpOk) {
              svcRecordAccept(i, hSvcOp, hSvcArg)
            }.otherwise {
              svcRecordReject(i, hSvcOp, hSvcArg, extOpErrCode, 1.U(8.W))
            }
          }
        }
        when(extOpOk && hSvcOp === 0x90.U) {
          when(hSvcArg(0)) {
            bootSlotFlags(1) := 0.U
            bootSlotVer(1) := 0.U
            bootSlotLen(1) := 0.U
            bootSlotAddr(1) := 0.U
            for (i <- 0 until 8) { bootSlotHash(8 + i) := 0.U }
          }.otherwise {
            bootSlotFlags(0) := 0.U
            bootSlotVer(0) := 0.U
            bootSlotLen(0) := 0.U
            bootSlotAddr(0) := 0.U
            for (i <- 0 until 8) { bootSlotHash(i) := 0.U }
          }
        }
      }.elsewhen(svcGateAccept) {
        for (i <- 0 until 2) {
          when(hSvcId === i.U(2.W)) {
            when(hSvcLocked && hSvcAuthPend) {
              svcAuthPending(i) := false.B
            }
          }
        }
        svcInFlight := true.B
        svcInFlightId := hSvcId
        svcInFlightOp := hSvcOp
        svcInFlightArg := hSvcArg
      }
    }
    when(fwMboxReplyPulse && svcInFlight) {
      val replyStatus = core.io.mem_wdata(15, 8)
      val replyErr = core.io.mem_wdata(1)
      val replyOk = !replyErr && replyStatus === 0.U(8.W)
      val secCode = Mux(mboxOutData(15, 8) =/= 0.U(8.W), mboxOutData(15, 8),
        replyStatus)
      val failCode = Mux(svcInFlightId === 1.U(2.W) &&
        ((svcInFlightOp >= 0x60.U && svcInFlightOp <= 0x6f.U) ||
         svcInFlightOp === 0x1e.U), secCode, replyStatus)
      svcInFlight := false.B
      for (i <- 0 until 2) {
        when(svcInFlightId === i.U(2.W)) {
          when(replyOk) {
            svcRecordAccept(i, svcInFlightOp, svcInFlightArg)
          }.otherwise {
            svcRecordReject(i, svcInFlightOp, svcInFlightArg, failCode,
              1.U(8.W))
          }
        }
      }
    }
  }

  // ------------------------------------------ A2b host doorbell latch and tick
  mcuCycleCount := mcuCycleCount + 1.U
  val dbHostWr = io.host.valid && io.host.write && hostA2bSel &&
    io.host.addr === HostRegs.A2B_DOORBELL_RING.U(16.W)
  val dbHostQmask = io.host.wdata(7, 0)
  val dbHostEngine = io.host.wdata(9, 8)
  val dbHostOwner = io.host.wdata(23, 16)
  val dbHostReserved = io.host.wdata(31, 24).orR ||
    io.host.wdata(15, 10).orR
  val dbAckPulse = memValid && isMmio && (core.io.mem_wstrb =/= 0.U) &&
    !core.io.mem_instr && mmioOff === McuMmio.DOORBELL_ACK.U(10.W)
  val dbAckMask = Mux(dbAckPulse, core.io.mem_wdata(8, 0), 0.U(10.W))
  val dbSetMask = WireDefault(0.U(10.W))
  when(dbHostWr) {
    when(dbHostQmask === 0.U) {
      dbSetMask := (1.U(10.W) << 8)
      dbOwner(8) := dbHostOwner
      dbEngine(8) := dbHostEngine
      dbMalformed(8) := true.B
    }.otherwise {
      dbSetMask := Cat(0.U(1.W), dbHostQmask)
      for (i <- 0 until 8) {
        when(dbHostQmask(i)) {
          dbOwner(i) := dbHostOwner
          dbEngine(i) := dbHostEngine
          dbMalformed(i) := dbHostReserved
        }
      }
    }
  }
  when(mcuResetPulse) {
    dbPending := 0.U
    dbSel := 0.U
  }.otherwise {
    dbPending := (dbPending & ~dbAckMask) | dbSetMask
  }

  // G7.4 functional idle/clock-gating counters. Firmware declares idle through
  // PWR_STATE; a mailbox command (including DOORBELL), host preemption or a CP
  // IRQ is a wake event. `wakeCycleCount` measures from first event to the
  // firmware clearing PWR_STATE, so the host can see a real wake latency.
  val wakeEvent = mboxInValid || preemptReq || cpIrqPending ||
    dbPending.orR
  when(fwIdle) {
    idleCycles := idleCycles + 1.U
    when(wakeEvent) {
      when(!wakePending) {
        wakePending := true.B
        wakeCycleCount := 0.U
      }.otherwise {
        wakeCycleCount := wakeCycleCount + 1.U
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

  // --------------------------------------- A2e hardware completion queue
  // Host window writes and firmware mirror-block writes share one register
  // update path (host wins if both arrive on the same cycle). The firmware
  // block also carries the event staging/submit registers at +0x80..+0x94.
  val hwCqHostWr = io.host.valid && io.host.write && hostHwcqSel
  val hwCqFwWr = memValid && isHwcq && (core.io.mem_wstrb =/= 0.U) &&
    !core.io.mem_instr
  val hwCqWrEn = hwCqHostWr || hwCqFwWr
  val hwCqWrOff = Mux(hwCqHostWr,
    (io.host.addr - HostRegs.HWCQ_BASE.U(16.W))(7, 0), hwcqMmioOff)
  val hwCqWrData = Mux(hwCqHostWr, io.host.wdata, core.io.mem_wdata)
  val hwCqCmdApply = hwCqWrEn && hwCqWrOff === 0x04.U && hwCqWrData(0)
  val hwCqCmdWipe = hwCqWrEn && hwCqWrOff === 0x04.U && hwCqWrData(1)
  val hwCqCmdReset = hwCqWrEn && hwCqWrOff === 0x04.U && hwCqWrData(2)
  val hwCqCtlDisable = hwCqWrEn && hwCqWrOff === 0x00.U &&
    !hwCqWrData(0)
  val hwCqFwEvSubmit = hwCqWrEn && hwCqWrOff === 0x94.U &&
    hwCqWrData(0)
  val evqEvSubmit = evqHostWr && evqWrOff === 0x5c.U && evqWrData(0)
  val hwCqEvSubmitPulse = hwCqFwEvSubmit || evqEvSubmit
  val hwCqAbortNow = hwCqCmdApply || hwCqCmdWipe || hwCqCmdReset ||
    hwCqCtlDisable

  val hwCqRecWord = WireDefault(0.U(32.W))
  switch(hwCqDmaWord) {
    is(0.U) { hwCqRecWord := "hA2D0C001".U(32.W) }
    is(1.U) { hwCqRecWord := hwCqDmaW1 }
    is(2.U) { hwCqRecWord := hwCqDmaSeq }
    is(3.U) { hwCqRecWord := hwCqDmaFenceLo }
    is(4.U) { hwCqRecWord := hwCqDmaFenceHi }
    is(5.U) { hwCqRecWord := hwCqDmaHead }
    is(6.U) { hwCqRecWord := hwCqDmaPayload }
  }
  val hwCqDmaWordAddr = hwCqDmaBase + (hwCqDmaWord << 2)
  val hwCqDmaWant = (hwCqDmaState === hwCqDmaReq) && !hwCqDmaAbort &&
    !hwCqAbortNow

  // ------------------------------------------------------- external aperture
  // One outstanding line request.  Reads fetch a 64-byte line and return the
  // selected 32-bit word; writes emit a strobed 64-byte beat with only the
  // target word's bytes enabled.  The aperture offset is 28 bits (256 MiB)
  // added to MCU_MEM_BASE, which forms the IOVA that the G4.5 device IOMMU
  // translates (the low word bits are preserved so the fault address is the
  // exact IOVA, not the line base).  The MCU core has priority over the A2e
  // hardware completion-queue DMA writer, which shares this single aperture
  // port and device IOMMU.
  val eIdle :: eTReq :: eTWait :: eMemReq :: eMemWait :: Nil = Enum(5)
  val extState = RegInit(eIdle)
  val extAddr = Reg(UInt(32.W))
  val extWord = Reg(UInt(4.W))
  val extWrite = Reg(Bool())
  val extWstrb = Reg(UInt(4.W))
  val extWdata = Reg(UInt(32.W))
  val extRdata = Reg(UInt(32.W))
  val extPaddr = Reg(UInt(c.addrBits.W))
  val extOwnerDma = RegInit(false.B)
  val extDmaAccept = (extState === eIdle) && !(memValid && isExt) &&
    hwCqDmaWant

  // Exact IOVA handed to the IOMMU. `extWord` selects the word from the
  // returned 64-byte line; the physical line sent to the arbiter is aligned
  // down in `extPaddrLine`. Keep the 41-bit sum to detect unsupported
  // 40-bit aperture overflow in the opt-in shared path.
  val extIovaFull = memBase.pad(c.addrBits + 1) +
    Cat(0.U(4.W), extAddr(27, 0)).pad(c.addrBits + 1)
  val extIova = extIovaFull(c.addrBits - 1, 0)
  val extIovaOverflow = extIovaFull(c.addrBits)
  if (c.mcuSharedMmu) {
    iommu.io.apertureOverflow.get := extIovaOverflow
  }
  val extPaddrLine = Cat(extPaddr(c.addrBits - 1, 6), 0.U(6.W))
  val extWdata512 = VecInit((0 until 16).map(i =>
    Mux(extWord === i.U, extWdata, 0.U(32.W)))).asUInt
  val extStrb64 = VecInit((0 until 16).map(i =>
    Mux(extWord === i.U, extWstrb, 0.U(4.W)))).asUInt
  val extRespWord = VecInit((0 until 16).map(i =>
    io.mem.resp.bits.data(32 * i + 31, 32 * i)))(extWord)

  iommu.io.req.valid := extState === eTReq
  iommu.io.req.bits.addr := extIova
  iommu.io.req.bits.write := extWrite
  iommu.io.req.bits.pasid := iommuPasid
  iommu.io.resp.ready := extState === eTWait

  switch(extState) {
    is(eIdle) {
      when(memValid && isExt) {
        extOwnerDma := false.B
        extAddr := memAddr
        extWord := memAddr(5, 2)
        extWrite := core.io.mem_wstrb =/= 0.U
        extWstrb := core.io.mem_wstrb
        extWdata := core.io.mem_wdata
        extState := eTReq
      }.elsewhen(hwCqDmaWant) {
        extOwnerDma := true.B
        extAddr := hwCqDmaWordAddr
        extWord := hwCqDmaWordAddr(5, 2)
        extWrite := true.B
        extWstrb := "hF".U(4.W)
        extWdata := hwCqRecWord
        extState := eTReq
      }
    }
    is(eTReq) {
      when(iommu.io.req.ready) { extState := eTWait }
    }
    is(eTWait) {
      when(iommu.io.resp.valid) {
        when(iommu.io.resp.bits.fault) {
          // Contained fault: the core sees an all-ones read / a dropped write
          // and the sticky IOMMU fault record keeps the code/address/PASID.
          extRdata := "hffffffff".U
          extState := eIdle
        }.otherwise {
          extPaddr := iommu.io.resp.bits.paddr
          extState := eMemReq
        }
      }
    }
    is(eMemReq) {
      when(io.mem.req.ready) { extState := eMemWait }
    }
    is(eMemWait) {
      when(io.mem.resp.valid) {
        extRdata := extRespWord
        extState := eIdle
      }
    }
  }

  io.mem.req.valid := extState === eMemReq
  io.mem.req.bits.write := extWrite
  io.mem.req.bits.addr := extPaddrLine
  io.mem.req.bits.data := extWdata512
  io.mem.req.bits.strb := extStrb64
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.req.bits.sectorMask := MemSector.full(c)
  io.mem.req.bits.cachePolicy := 0.U
  io.mem.resp.ready := extState === eMemWait

  val extRespNow = (extState === eMemWait) && io.mem.resp.valid
  val extFaultNow = (extState === eTWait) && iommu.io.resp.valid &&
    iommu.io.resp.bits.fault
  val extDmaResp = extRespNow && extOwnerDma
  val extDmaFault = extFaultNow && extOwnerDma
  val extCoreResp = extRespNow && !extOwnerDma
  val extCoreFault = extFaultNow && !extOwnerDma
  core.io.mem_rdata := Mux(isLocal, ramRdata,
    Mux(isMmio, mmioRdata,
      Mux(isHwcq, hwcqFwRdata,
        Mux(extCoreResp, extRespWord,
          Mux(extCoreFault, "hffffffff".U,
            Mux(isUnknown, 0.U(32.W), extRdata))))))
  core.io.mem_ready := (memValid &&
    (isLocal || isMmio || isHwcq || isUnknown)) ||
    extCoreResp || extCoreFault

  // --------------------------------- A2e/A2g hardware completion-queue engine
  val hwCqCfgBaseBad = (hwCqCfgBaseHi =/= 0.U(32.W)) ||
    (hwCqCfgBaseLo === 0.U(32.W)) || hwCqCfgBaseLo(5, 0).orR
  val hwCqCfgSizeBad = (hwCqCfgSize < 64.U(32.W)) ||
    (hwCqCfgSize > 0x1000000.U(32.W)) ||
    ((hwCqCfgSize & (hwCqCfgSize - 1.U(32.W))) =/= 0.U(32.W))
  val hwCqCfgEnd = Cat(0.U(1.W), hwCqCfgBaseLo) +
    Cat(0.U(1.W), hwCqCfgSize)
  val hwCqCfgRangeBad = hwCqCfgEnd > 0x10000000.U(33.W)
  val hwCqCfgEntryBad =
    ((hwCqCfgEntry =/= 32.U(32.W)) && (hwCqCfgEntry =/= 64.U(32.W))) ||
    (hwCqCfgEntry > hwCqCfgSize)
  val hwCqApplyValid = hwCqCmdApply && !hwCqCfgBaseBad && !hwCqCfgSizeBad &&
    !hwCqCfgRangeBad && !hwCqCfgEntryBad
  val hwCqEvBad = (hwCqEvW1(7, 0) >= 8.U(8.W)) ||
    (hwCqEvW1(9, 8) === 3.U(2.W)) || hwCqEvW1(15, 10).orR ||
    (hwCqEvW1(23, 16) > 3.U(8.W)) || hwCqEvW1(31, 28).orR

  val hwCqFaultPulse = WireDefault(false.B)
  val hwCqCommitPulse = WireDefault(false.B)
  val hwCqSubmitAccept = WireDefault(false.B)
  val hwCqDmaFaultNow = !mcuResetPulse && !hwCqAbortNow &&
    (hwCqDmaState === hwCqDmaBusy) && extDmaFault && !hwCqDmaAbort
  val hwCqPop = !mcuResetPulse && !hwCqAbortNow && !hwCqDmaFaultNow &&
    (hwCqDmaState === hwCqDmaIdle) && (hwCqQCount =/= 0.U)
  val hwCqIrqClearHwcq = hwCqWrEn && hwCqWrOff === 0x58.U
  val hwCqIrqClearEvq = evqHostWr && evqWrOff === 0x44.U
  val hwCqIrqClearMask =
    Mux(hwCqIrqClearHwcq, hwCqWrData(1, 0), 0.U(2.W)) |
    Mux(hwCqIrqClearEvq, evqWrData(1, 0), 0.U(2.W))

  def hwCqSetFault(code: Int, source: Int, field: Int, addrLo: UInt,
                    addrHi: UInt, data: UInt): Unit = {
    hwCqFaults := hwCqFaults + 1.U
    hwCqFaultLatched := true.B
    hwCqLastFault := Cat(0.U(8.W), field.U(8.W), source.U(8.W),
      code.U(8.W))
    hwCqFaultAddrLo := addrLo
    hwCqFaultAddrHi := addrHi
    hwCqFaultData := data
    hwCqFaultPulse := true.B
  }

  when(mcuResetPulse) {
    // Configuration survives a warm MCU reset only when the host opted in
    // through the new EVQ_PERSIST_CTL bit; runtime state, event queue, DMA,
    // IRQ/coalescing pending state, fault latches and diagnostics clear.
    when(!evqPersistCtl) {
      hwCqCfgBaseLo := 0.U
      hwCqCfgBaseHi := 0.U
      hwCqCfgSize := 0.U
      hwCqCfgEntry := 0.U
      hwCqConfigured := false.B
      hwCqBaseLo := 0.U
      hwCqBaseHi := 0.U
      hwCqSize := 0.U
      hwCqEntry := 0.U
      hwCqEnable := false.B
      hwCqIrqMask := 0.U
      evqCoalesceEn := false.B
      evqThreshold := 1.U
      evqTimer := 0.U
    }
    hwCqIrqStatus := 0.U
    hwCqFaultLatched := false.B
    hwCqTail := 0.U
    hwCqCount := 0.U
    hwCqSeq := 0.U
    hwCqLastRecord := 0.U
    hwCqFaults := 0.U
    hwCqLastFault := 0.U
    hwCqFaultAddrLo := 0.U
    hwCqFaultAddrHi := 0.U
    hwCqFaultData := 0.U
    hwCqWrites := 0.U
    hwCqLastCycles := 0.U
    hwCqCommits := 0.U
    hwCqCfgCount := 0.U
    hwCqAborts := 0.U
    hwCqEvW1 := 0.U
    hwCqEvHead := 0.U
    hwCqEvPayload := 0.U
    hwCqEvFenceLo := 0.U
    hwCqEvFenceHi := 0.U
    hwCqEvDone := false.B
    hwCqDmaState := hwCqDmaIdle
    hwCqDmaWord := 0.U
    hwCqDmaTotal := 8.U
    hwCqDmaAbort := false.B
    hwCqDmaBase := 0.U
    hwCqDmaEntry := 0.U
    hwCqDmaSize := 0.U
    hwCqDmaSeq := 0.U
    hwCqDmaW1 := 0.U
    hwCqDmaFenceLo := 0.U
    hwCqDmaFenceHi := 0.U
    hwCqDmaHead := 0.U
    hwCqDmaPayload := 0.U
    hwCqDmaStartCycle := 0.U
    hwCqQHead := 0.U
    hwCqQTail := 0.U
    hwCqQCount := 0.U
    evqEnqueued := 0.U
    evqDiscarded := 0.U
    evqFullRejects := 0.U
    evqHighWater := 0.U
    evqPendCount := 0.U
    evqEvents := 0.U
    evqRaised := 0.U
    evqThreshHits := 0.U
    evqTimerHits := 0.U
    evqLastIrqCycles := 0.U
    evqTimerActive := false.B
    evqTimerStart := 0.U
    evqLastSubmit := 0.U
  }.otherwise {
    // Plain register writes (config staging, IRQ mask, event staging).
    when(hwCqWrEn) {
      switch(hwCqWrOff) {
        is(0x00.U(8.W)) { hwCqEnable := hwCqWrData(0) }
        is(0x08.U(8.W)) { hwCqCfgBaseLo := hwCqWrData }
        is(0x0c.U(8.W)) { hwCqCfgBaseHi := hwCqWrData }
        is(0x10.U(8.W)) { hwCqCfgSize := hwCqWrData }
        is(0x14.U(8.W)) { hwCqCfgEntry := hwCqWrData }
        is(0x54.U(8.W)) { hwCqIrqMask := hwCqWrData(1, 0) }
        is(0x80.U(8.W)) { hwCqEvW1 := hwCqWrData }
        is(0x84.U(8.W)) { hwCqEvHead := hwCqWrData }
        is(0x88.U(8.W)) { hwCqEvPayload := hwCqWrData }
        is(0x8c.U(8.W)) { hwCqEvFenceLo := hwCqWrData }
        is(0x90.U(8.W)) { hwCqEvFenceHi := hwCqWrData }
      }
    }
    // A2g host event-queue/coalescing window writes (host-only). Event
    // staging shares the firmware mirror registers and submit validation.
    when(evqHostWr) {
      switch(evqWrOff) {
        is(0x00.U(8.W)) { evqCoalesceEn := evqWrData(0) }
        is(0x04.U(8.W)) {
          val thr = evqWrData(7, 0)
          evqThreshold := Mux(thr === 0.U, 1.U(8.W),
            Mux(thr > 16.U, 16.U(8.W), thr))
        }
        is(0x08.U(8.W)) { evqTimer := evqWrData }
        is(0x0c.U(8.W)) { evqPersistCtl := evqWrData(0) }
        is(0x48.U(8.W)) { hwCqEvW1 := evqWrData }
        is(0x4c.U(8.W)) { hwCqEvHead := evqWrData }
        is(0x50.U(8.W)) { hwCqEvPayload := evqWrData }
        is(0x54.U(8.W)) { hwCqEvFenceLo := evqWrData }
        is(0x58.U(8.W)) { hwCqEvFenceHi := evqWrData }
      }
    }

    // Abort/reset path or normal queue enqueue/DMA state machine.
    when(hwCqAbortNow) {
      when(hwCqDmaState =/= hwCqDmaIdle && !hwCqDmaAbort) {
        hwCqAborts := hwCqAborts + 1.U
      }
      when(hwCqDmaState === hwCqDmaReq) {
        hwCqDmaState := hwCqDmaIdle
        hwCqDmaAbort := false.B
      }.elsewhen(hwCqDmaState === hwCqDmaBusy) {
        when(extDmaResp) {
          hwCqWrites := hwCqWrites + 1.U
          hwCqDmaState := hwCqDmaIdle
          hwCqDmaAbort := false.B
        }.elsewhen(extDmaFault) {
          hwCqDmaState := hwCqDmaIdle
          hwCqDmaAbort := false.B
        }.otherwise {
          hwCqDmaAbort := true.B
        }
      }.otherwise {
        hwCqDmaAbort := false.B
      }
      when(hwCqDmaState =/= hwCqDmaIdle || hwCqQCount =/= 0.U) {
        hwCqEvDone := true.B
      }
      when(hwCqQCount =/= 0.U) {
        evqDiscarded := evqDiscarded + hwCqQCount
      }
      hwCqQHead := 0.U
      hwCqQTail := 0.U
      hwCqQCount := 0.U
      evqHighWater := 0.U
    }.otherwise {
      // Event submission validation and FIFO enqueue (any DMA state). A
      // second event while one record is in flight is queued up to depth 8;
      // a submission when the FIFO is full faults loudly with code 7.
      when(hwCqEvSubmitPulse && !hwCqDmaFaultNow) {
        when(!hwCqEnabled) {
          hwCqSetFault(4, 1, 4, hwCqEvW1, 0.U, hwCqEvW1)
          evqLastSubmit := 4.U
          when(!hwCqBusy) { hwCqEvDone := true.B }
        }.elsewhen(hwCqEvBad) {
          hwCqSetFault(6, 1, 4, hwCqEvW1, 0.U, hwCqEvW1)
          evqLastSubmit := 6.U
          when(!hwCqBusy) { hwCqEvDone := true.B }
        }.elsewhen(hwCqFull) {
          hwCqSetFault(7, 1, 4, hwCqEvW1, 0.U, hwCqEvW1)
          evqFullRejects := evqFullRejects + 1.U
          evqLastSubmit := 7.U
          when(!hwCqBusy) { hwCqEvDone := true.B }
        }.otherwise {
          hwCqSubmitAccept := true.B
          hwCqEvDone := false.B
          evqLastSubmit := 0.U
        }
      }
      // DMA FSM: pop the oldest queued event only while idle, so records
      // drain strictly in FIFO order and each one commits atomically after
      // all 8 or 16 dwords complete.
      when(hwCqDmaState === hwCqDmaIdle) {
        when(hwCqPop) {
          hwCqDmaState := hwCqDmaReq
          hwCqDmaWord := 0.U
          hwCqDmaTotal :=
            Mux(hwCqEntry === 64.U(32.W), 16.U(5.W), 8.U(5.W))
          hwCqDmaAbort := false.B
          hwCqDmaBase := hwCqBaseLo + hwCqTail
          hwCqDmaEntry := hwCqEntry
          hwCqDmaSize := hwCqSize
          hwCqDmaW1 := hwCqFifoW1(hwCqQHead)
          hwCqDmaSeq := hwCqSeq
          hwCqDmaFenceLo := hwCqFifoFenceLo(hwCqQHead)
          hwCqDmaFenceHi := hwCqFifoFenceHi(hwCqQHead)
          hwCqDmaHead := hwCqFifoHead(hwCqQHead)
          hwCqDmaPayload := hwCqFifoPayload(hwCqQHead)
          hwCqDmaStartCycle := mcuCycleCount
        }
      }.elsewhen(hwCqDmaState === hwCqDmaReq) {
        when(extDmaAccept) { hwCqDmaState := hwCqDmaBusy }
      }.elsewhen(hwCqDmaState === hwCqDmaBusy) {
        when(extDmaResp) {
          hwCqWrites := hwCqWrites + 1.U
          when(hwCqDmaAbort) {
            hwCqDmaState := hwCqDmaIdle
            hwCqDmaAbort := false.B
          }.elsewhen(hwCqDmaWord === (hwCqDmaTotal - 1.U)) {
            hwCqTail := (hwCqTail + hwCqDmaEntry) & (hwCqDmaSize - 1.U)
            hwCqCount := hwCqCount + 1.U
            hwCqSeq := hwCqSeq + 1.U
            hwCqLastRecord := hwCqDmaW1
            hwCqCommits := hwCqCommits + 1.U
            hwCqLastCycles := mcuCycleCount - hwCqDmaStartCycle
            hwCqCommitPulse := true.B
            when(hwCqQCount === 0.U && !hwCqSubmitAccept) {
              hwCqEvDone := true.B
            }
            hwCqDmaState := hwCqDmaIdle
            hwCqDmaAbort := false.B
          }.otherwise {
            hwCqDmaWord := hwCqDmaWord + 1.U
            hwCqDmaState := hwCqDmaReq
          }
        }.elsewhen(extDmaFault) {
          when(hwCqDmaAbort) {
            hwCqDmaState := hwCqDmaIdle
            hwCqDmaAbort := false.B
          }.otherwise {
            hwCqSetFault(8, 2, 5, hwCqDmaWordAddr, 0.U, hwCqDmaWord)
            hwCqEvDone := true.B
            hwCqDmaState := hwCqDmaIdle
            hwCqDmaAbort := false.B
          }
        }
      }
      // FIFO pointer/count and high-water updates, or discard pending events
      // when an active DMA record faults (already-staged events stop cleanly).
      val hwCqQCountNext = Mux(hwCqSubmitAccept,
        Mux(hwCqPop, hwCqQCount, hwCqQCount + 1.U(4.W)),
        Mux(hwCqPop, hwCqQCount - 1.U(4.W), hwCqQCount))
      when(hwCqDmaFaultNow) {
        when(hwCqQCount =/= 0.U) {
          evqDiscarded := evqDiscarded + hwCqQCount
        }
        hwCqQHead := 0.U
        hwCqQTail := 0.U
        hwCqQCount := 0.U
        evqHighWater := 0.U
      }.otherwise {
        when(hwCqPop) { hwCqQHead := hwCqQHead + 1.U }
        when(hwCqSubmitAccept) {
          hwCqFifoW1(hwCqQTail) := hwCqEvW1
          hwCqFifoHead(hwCqQTail) := hwCqEvHead
          hwCqFifoPayload(hwCqQTail) := hwCqEvPayload
          hwCqFifoFenceLo(hwCqQTail) := hwCqEvFenceLo
          hwCqFifoFenceHi(hwCqQTail) := hwCqEvFenceHi
          hwCqQTail := hwCqQTail + 1.U
          evqEnqueued := evqEnqueued + 1.U
        }
        hwCqQCount := hwCqQCountNext
        when(hwCqQCountNext > evqHighWater) {
          evqHighWater := hwCqQCountNext
        }
      }

    }

    // Host commands (reset has priority over wipe/apply if combined).
    when(hwCqCmdReset) {
      hwCqConfigured := false.B
      hwCqEnable := false.B
      hwCqBaseLo := 0.U
      hwCqBaseHi := 0.U
      hwCqSize := 0.U
      hwCqEntry := 0.U
      hwCqCfgBaseLo := 0.U
      hwCqCfgBaseHi := 0.U
      hwCqCfgSize := 0.U
      hwCqCfgEntry := 0.U
      hwCqTail := 0.U
      hwCqCount := 0.U
      hwCqSeq := 0.U
      hwCqLastRecord := 0.U
      hwCqLastCycles := 0.U
      hwCqFaultLatched := false.B
      hwCqEvW1 := 0.U
      hwCqEvHead := 0.U
      hwCqEvPayload := 0.U
      hwCqEvFenceLo := 0.U
      hwCqEvFenceHi := 0.U
      hwCqEvDone := hwCqBusy
      hwCqDmaState := hwCqDmaIdle
      hwCqDmaAbort := false.B
      evqCoalesceEn := false.B
      evqThreshold := 1.U
      evqTimer := 0.U
      evqLastSubmit := 0.U
    }.elsewhen(hwCqCmdWipe) {
      hwCqTail := 0.U
      hwCqCount := 0.U
      hwCqSeq := 0.U
      hwCqLastRecord := 0.U
      hwCqLastCycles := 0.U
      hwCqEvDone := true.B
      evqLastSubmit := 0.U
    }.elsewhen(hwCqCmdApply) {
      when(hwCqCfgBaseBad) {
        hwCqSetFault(1, 0, 1, hwCqCfgBaseLo, hwCqCfgBaseHi,
          hwCqCfgBaseLo)
      }.elsewhen(hwCqCfgSizeBad) {
        hwCqSetFault(2, 0, 2, hwCqCfgBaseLo, hwCqCfgBaseHi, hwCqCfgSize)
      }.elsewhen(hwCqCfgRangeBad) {
        hwCqSetFault(1, 0, 1, hwCqCfgBaseLo, hwCqCfgBaseHi,
          hwCqCfgBaseLo)
      }.elsewhen(hwCqCfgEntryBad) {
        hwCqSetFault(3, 0, 3, hwCqCfgBaseLo, hwCqCfgBaseHi, hwCqCfgEntry)
      }.otherwise {
        hwCqConfigured := true.B
        hwCqBaseLo := hwCqCfgBaseLo
        hwCqBaseHi := hwCqCfgBaseHi
        hwCqSize := hwCqCfgSize
        hwCqEntry := hwCqCfgEntry
        hwCqTail := 0.U
        hwCqCount := 0.U
        hwCqSeq := 0.U
        hwCqLastRecord := 0.U
        hwCqLastCycles := 0.U
        hwCqFaultLatched := false.B
        hwCqCfgCount := hwCqCfgCount + 1.U
        evqLastSubmit := 0.U
        // An apply while idle/empty presents a clean event-done=0; if it
        // aborted an active/queued event, keep event-done set so the
        // firmware submitter exits after the at-most-one in-flight word
        // drains.
        when(hwCqBusy) { hwCqEvDone := true.B }
          .otherwise { hwCqEvDone := false.B }
      }
    }
        // Completion IRQ coalescing + W1C/clear semantics. Faults remain
        // immediate; completion raises immediately when coalescing is disabled
        // (preserving A2e default behavior), or on threshold/timer expiry.
        val evqStatusAfterW1C = (hwCqIrqStatus & ~hwCqIrqClearMask) |
          Mux(hwCqFaultPulse, 2.U(2.W), 0.U(2.W))
        val evqPendBase = Mux(hwCqIrqClearMask(0), 0.U(32.W),
          evqPendCount)
        val evqCommitInc = Mux(hwCqCommitPulse, 1.U(32.W), 0.U(32.W))
        val evqPendAfter = evqPendBase + evqCommitInc
        val evqStatusBit0Base = evqStatusAfterW1C(0)
        val evqThresholdHitNow = hwCqCommitPulse && evqCoalesceEn &&
          !evqStatusBit0Base && (evqPendAfter >= evqThreshold)
        val evqImmediateRaise = hwCqCommitPulse && !evqCoalesceEn &&
          !evqStatusBit0Base
        val evqTimerCfgActive = evqCoalesceEn && (evqTimer =/= 0.U)
        val evqTimerBaseActive = evqTimerActive && !hwCqIrqClearMask(0)
        val evqTimerElapsed = mcuCycleCount - evqTimerStart
        val evqTimerExpireNow = evqTimerBaseActive && evqTimerCfgActive &&
          !evqStatusBit0Base && !evqThresholdHitNow &&
          !evqImmediateRaise && (evqTimerElapsed >= evqTimer)
        val evqRaiseNow = evqImmediateRaise || evqThresholdHitNow ||
          evqTimerExpireNow
        val evqStartUsed = Mux(evqPendBase === 0.U, mcuCycleCount,
          evqTimerStart)
        val evqLatencyNow = mcuCycleCount - evqStartUsed
        val evqCmdClearAll = hwCqCmdReset || hwCqCmdWipe || hwCqApplyValid
        when(evqCmdClearAll) {
          hwCqIrqStatus := 0.U
          evqPendCount := 0.U
          evqTimerActive := false.B
          evqTimerStart := 0.U
          evqEvents := evqEvents + evqCommitInc
        }.otherwise {
          hwCqIrqStatus := Cat(evqStatusAfterW1C(1),
            evqStatusAfterW1C(0) || evqRaiseNow)
          evqPendCount := evqPendAfter
          evqEvents := evqEvents + evqCommitInc
          when(evqRaiseNow) {
            evqRaised := evqRaised + 1.U
            evqLastIrqCycles := evqLatencyNow
          }
          when(evqThresholdHitNow) {
            evqThreshHits := evqThreshHits + 1.U
          }
          when(evqTimerExpireNow) {
            evqTimerHits := evqTimerHits + 1.U
          }
          when(hwCqCommitPulse && evqPendBase === 0.U) {
            evqTimerStart := mcuCycleCount
          }
          when(hwCqIrqClearMask(0) && !hwCqCommitPulse) {
            evqTimerStart := 0.U
          }
          when(evqRaiseNow) {
            evqTimerActive := false.B
          }.elsewhen(hwCqCommitPulse) {
            evqTimerActive := evqCoalesceEn && evqTimerCfgActive &&
              (evqPendBase === 0.U || evqTimerBaseActive)
          }.otherwise {
            when(hwCqIrqClearMask(0)) {
              evqTimerActive := false.B
            }.elsewhen(!evqCoalesceEn || !evqTimerCfgActive ||
                evqTimerExpireNow) {
              evqTimerActive := false.B
            }.otherwise {
              evqTimerActive := evqTimerBaseActive
            }
          }
        }

  }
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
    io.cp.rings(i).ptEnable := cpPtEnable(i)
    io.cp.rings(i).ptSatp := cpPtSatp(i)
    io.cp.rings(i).ptVmid := cpPtVmid(i)
    // A2: the firmware programs the per-context framing mode through
    // CP_CTX_RING_MODE so scheduler-owned queue descriptors can select
    // legacy or packet-stream rings.
    io.cp.rings(i).packetMode := cpRingMode(i)
    io.cp.rings(i).engine := cpEngine(i)
    // A2f mid-WG checkpoint profile is host-owned; the MCU firmware shadow
    // leaves it disabled (the top selects the A2f host configuration anyway).
    io.cp.rings(i).ckptEnable := false.B
    io.cp.rings(i).ckptSpillBase := 0.U(c.addrBits.W)
    io.cp.rings(i).ckptSpillSize := 0.U(32.W)
    // G7.6: the MCU-owned CP does not program a hang threshold yet, so the
    // watchdog is disabled while the firmware owns the scheduler. The host
    // bank configures it whenever the host owns the CP.
    io.cp.rings(i).watchdog := 0.U(32.W)
  }
  io.cp.ctxSel := cpCtxSel
  io.cpOwner := cpOwner
  io.gpuLaunch := gpuLaunchPulse
  io.dbgTrap := core.io.trap
  io.irq := (irqToHost && irqMask(1)) || (trapSeen && irqMask(2)) ||
    hwCqIrqLine
}
