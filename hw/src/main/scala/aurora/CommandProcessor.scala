package aurora

import chisel3._
import chisel3.util._

/** Command opcodes in an Aurora command ring (`docs/cp-abi.md`). */
object CpOpcode {
  val NOP = 0
  val DISPATCH = 1
  val DRAW = 2
  val COPY = 3
  val FILL = 4
  val FENCE = 5
  val WAIT = 6
  val TIMESTAMP = 7
  val WRITE_REG = 8
  /** G6.9b occlusion query range: payload is the u64 result address. BEGIN
    * zeros the result and makes it the active range for following DRAWs (the
    * ROP adds passed fragments/samples to it); END clears the active range. */
  val QUERY_BEGIN = 9
  val QUERY_END = 10
  /** G6.9c conditional rendering: payload is the u64 device address of a
    * 32-bit predicate word. The CP reads the word through its memory master
    * (CP-VM translated when `ptEnable=1`), decides run/skip and skips DRAW/
    * DISPATCH commands until COND_END when the predicate disables them.
    * Flags bit 2 (`COND_INVERTED`) inverts the predicate test. */
  val COND_BEGIN = 11
  val COND_END = 12
  /** A1c cross-engine fence wait: wait until any context belonging to the
    * opposite queue-engine class has retired a fence >= the payload sequence.
    * The waiting context yields at the command boundary so the other engine
    * can run; a bounded timer faults 0x44 if the sequence never arrives. */
  val WAIT_OTHER = 13
}

/** Additive packet-stream ring ABI (`docs/cp-abi.md` §2.1).
  *
  * A packet starts with one little-endian 32-bit header:
  *   bits [31:30] type = 3
  *   bits [29:16] payload dword count
  *   bits [15:0]  opcode (the same numeric values as the legacy commands)
  * followed by `count` little-endian 32-bit payload dwords. The last payload
  * dword is a flags word (bit0 fence-after, bit1 irq-on-complete; other bits
  * must be zero). Opcodes and payload layouts are defined in docs/cp-abi.md.
  * This is Aurora's own packet ABI, not a compatibility format.
  */
object CpPacket {
  val Version = 1
  val HeaderType = 3
  val MaxPayloadDwords = 16
  val SupportedOpcodes: Seq[Int] = Seq(
    CpOpcode.NOP, CpOpcode.DISPATCH, CpOpcode.DRAW,
    CpOpcode.COPY, CpOpcode.FILL,
    CpOpcode.FENCE, CpOpcode.WAIT, CpOpcode.TIMESTAMP, CpOpcode.WRITE_REG,
    CpOpcode.QUERY_BEGIN, CpOpcode.QUERY_END,
    CpOpcode.COND_BEGIN, CpOpcode.COND_END, CpOpcode.WAIT_OTHER)
  val OpcodeBitmap: Int =
    SupportedOpcodes.map(o => 1 << o).foldLeft(0)(_ | _)
  def header(opcode: Int, count: Int): Int =
    (HeaderType << 30) | ((count & 0x3fff) << 16) | (opcode & 0xffff)
  def expectedPayloadDwords(opcode: Int): Int = opcode match {
    case CpOpcode.NOP => 1
    case _ => 3
  }
}

/** CP-originated fault codes.
  *
  * CU/AISA faults (1..7) are passed through unchanged by a launch completion;
  * CP faults use 0x40 and above so the two spaces do not collide.
  */
object CpFault {
  val None = 0
  val BadCommand = 0x40
  val BadDescriptor = 0x41
  val BadConfig = 0x42
  val Timeout = 0x43
  val WaitTimeout = 0x44
  val Raster = 0x45
  val Launch = 0x46
  val Rop = 0x47
  /** Per-context hang watchdog fired for an in-flight command (G7.6). */
  val Hang = 0x48
  /** A1a CP unified virtual memory translation faults: ring header fetch, descriptor read,
    * TIMESTAMP write. The detailed Sv39 walker code is latched separately in
    * [[CpFaultEvidence.mmuCode]] (and `CP_CTX_FAULT_INFO` bits [24:17]). */
  val VmRing = 0x49
  val VmDesc = 0x4a
  val VmTimestamp = 0x4b
  /** A1b packet-stream validation faults. The packet header/offset evidence
    * is latched in [[CpFaultEvidence.packetHeader]]/`packetOffset`; the head
    * does not advance past the faulted packet. */
  val PktBadType = 0x4c
  val PktBadOpcode = 0x4d
  val PktBadCount = 0x4e
  val PktTruncated = 0x4f
  val PktWrap = 0x50
  val PktBadFlags = 0x51
  /** G6.9b CP-VM translation fault on a QUERY_BEGIN result address. */
  val VmQuery = 0x52
  /** G6.9c CP-VM translation fault on a COND_BEGIN predicate read. */
  val VmCond = 0x53
  /** G6.9c bad COND_BEGIN predicate address (out of range/misaligned). */
  val CondAddr = 0x54
  /** A1c command is not legal on this dedicated queue-engine class. */
  val WrongEngine = 0x55
  /** A1c reserved/invalid queue-engine class field value (3). */
  val BadEngine = 0x56
  /** A5b bounded COPY/FILL command faults. `CopyBadDesc` covers framing and
    * reserved/mode fields, `CopyBadArg` covers alignment/length/range, and
    * `CopyVmSrc`/`CopyVmDst` are CP-VM translation faults on the source and
    * destination line addresses. */
  val CopyBadDesc = 0x57
  val CopyBadArg = 0x58
  val CopyOverlap = 0x59
  val CopyVmSrc = 0x5a
  val CopyVmDst = 0x5b
  /** Graphics (rasterizer/ROP) Sv39 translation fault; the detailed walker
    * code, faulting VA, access and engine/context attribution live in the
    * `GFX_VM_*` window. */
  val GfxVm = 0x5c
  /** A2f mid-workgroup checkpoint restore fault (bad/truncated spill header
    * or a spill window that cannot hold the restored state). */
  val CkptRestore = 0x5e
  /** A5d.2 physical overlap hazard or unsupported overlap configuration:
    * overlapping same-line writes from the compute and fixed-function
    * graphics pipelines while a graphics command is parked, or a reserved
    * A5D2 control value. The faulted queue preserves its head. */
  val Overlap = 0x5f
}

/** Dedicated queue-engine class per hardware ring context (A1c).
  *
  * 0 = shared/legacy compatibility class (the reset default for contexts
  * 0..3, accepting both graphics and compute commands so the pre-A1c four-
  * context ring ABI is unchanged); 1 = dedicated graphics queue engine
  * (DRAW and graphics control commands; DISPATCH faults 0x55); 2 = dedicated
  * compute queue engine (DISPATCH and compute control commands; DRAW/query
  * commands fault 0x55). Value 3 is reserved and faults 0x56 at schedule time.
  */
object CpEngine {
  val Shared = 0
  val Graphics = 1
  val Compute = 2
}

/** IRQ_STATUS bits. */
object CpIrq {
  val Done = 0x1
  val Fault = 0x2
  val Fence = 0x4
}

/** One hardware command-ring context (`docs/cp-abi.md` §9.4).
  *
  * The ring geometry/doorbell/fence/IRQ state is per context. `reset`,
  * `clearFault` and `irqClear` are one-cycle (or held) requests: they clear
  * only that context's runtime state, never another context's. `preempt` is a
  * boundary-first request: the CP lets the current command finish and then
  * stops scheduling this context until `preempt` is cleared. `priority` is a
  * 2-bit strict priority (3 highest); ties are resolved round-robin.
  */
class CpRingConfig(c: AuroraConfig) extends Bundle {
  val enable = Bool()
  val base = UInt(c.addrBits.W)
  val size = UInt(32.W)
  val tail = UInt(32.W)
  val fenceSeq = UInt(64.W)
  val irqMask = UInt(4.W)
  val priority = UInt(2.W)
  val preempt = Bool()
  val reset = Bool()
  val clearFault = Bool()
  val irqClear = Bool()
  /** Per-context hang threshold in CP clock cycles; 0 disables the watchdog.
    * The counter is armed only while this context owns an in-flight command.
    */
  val watchdog = UInt(32.W)
  /** Per-context GPU page-table state (G7.2 first increment).
    *
    * `ptSatp` is the Sv39 `satp` value (MODE/ASID/root PPN) the CU MMUs must
    * use while this context executes; `ptEnable` selects translation
    * (`false` = the legacy physical-address bypass) and `ptVmid` is a
    * software-visible VMID tag that the current per-CU MMU does not consume.
    * The CP programs the muxed values into the CU MMU before the context's
    * first command reaches the CUs. Context 0 resets to the legacy ABI:
    * `ptEnable=0`, `ptSatp=0`, so a single-ring driver that never touches the
    * bank keeps the pre-G7 physical path.
    */
  val ptEnable = Bool()
  val ptSatp = UInt(64.W)
  val ptVmid = UInt(8.W)
  /** Additive ring framing mode (A1b). `false` is the reset-default legacy
    * 16-byte command ring; `true` selects the type-3-style packet stream with
    * a 32-bit header plus payload dwords. The mode is per context; resetting
    * a context clears runtime state but leaves this configuration bit alone.
    */
  val packetMode = Bool()
  /** A1c queue-engine class (0 shared/legacy, 1 graphics, 2 compute; 3 is
    * rejected at schedule time). */
  val engine = UInt(2.W)
  /** A2f opt-in mid-workgroup compute checkpoint profile for this context.
    * Disabled by default so the workgroup-boundary path and all default cycle
    * contracts are unchanged. */
  val ckptEnable = Bool()
  val ckptSpillBase = UInt(c.addrBits.W)
  val ckptSpillSize = UInt(32.W)
}

/** CP-side translation unit: the shared [[MMU]] under a distinct block-flow
  * module name so `CP.sv` and `GpuMcu.sv` (whose DeviceIommu also contains an
  * MMU) do not both define `module MMU`. */
class CpVMU(c: AuroraConfig) extends MMU(c) {
  override def desiredName = "CpVMU"
}

/** Per-context status observed by the host, MCU and the scheduler. */
class CpRingStatus extends Bundle {
  val head = UInt(32.W)
  val fenceAck = UInt(64.W)
  val irqStatus = UInt(4.W)
  /** A command from this context is executing right now. */
  val busy = Bool()
  /** Sticky per-context fault; the context is removed from the runnable set. */
  val fault = Bool()
  val faultCode = UInt(8.W)
  /** Echo of the configuration enable bit. */
  val enable = Bool()
  /** Producer doorbell: `head != tail` (independent of enable/fault). */
  val pending = Bool()
  /** Scheduler owns this context in the current command. */
  val active = Bool()
  /** Sticky per-context hang watchdog fired; cleared by `clearFault`/`reset`. */
  val hang = Bool()
  /** Head of the command that hung (evidence; valid while `hang`). */
  val hangHead = UInt(32.W)
  /** Opcode at the hung head; 0 if the command header never arrived. */
  val hangOpcode = UInt(32.W)
  /** G6.9c conditional rendering state of this context. `condActive` is set
    * between COND_BEGIN and COND_END; `condSkip` means the predicate disabled
    * DRAW/DISPATCH until COND_END; `condInverted` latches the invert flag and
    * `condPredicate` is the last predicate word's nonzero bit. */
  val condActive = Bool()
  val condSkip = Bool()
  val condInverted = Bool()
  val condPredicate = Bool()
}

/** Per-context first-fault evidence (G7.6b).
  *
  * A fault latches only the faulting context's record. `pc`/`lane`/`warp`/
  * `addr`/`access` come from the CU completion for a launch fault (zero for a
  * CP-originated fault); `opcode` is always the command opcode at the saved
  * head, so a CP fault still leaves context-sensitive evidence. `ctxId` is the
  * captured context index, which makes the word self-describing. The record is
  * cleared only by `CP_CTX_CLEAR_FAULT` or `CP_CTX_RESET`, never by another
  * context's fault.
  */
class CpFaultEvidence(c: AuroraConfig) extends Bundle {
  val valid = Bool()
  val ctxId = UInt(log2Ceil(c.cpContexts).W)
  val pc = UInt(32.W)
  val lane = UInt(6.W)
  val warp = UInt(4.W)
  val addr = UInt(64.W)
  /** 0 none, 1 load, 2 store, 3 fetch. */
  val access = UInt(2.W)
  val opcode = UInt(32.W)
  /** Detailed Sv39 walker fault code for an A1a CP-VM fault (0 otherwise). */
  val mmuCode = UInt(8.W)
  /** Raw 32-bit packet header at the faulted ring offset (A1b packet
    * validation faults; 0 when the header was not fetched). */
  val packetHeader = UInt(32.W)
  /** Ring byte offset of the faulted packet header (A1b). */
  val packetOffset = UInt(32.W)
}

/** Free-running CP unified virtual memory translation evidence (A1a).
  *
  * `requests` counts logical CP memory operations accepted by the CP-side
  * Sv39 unit (only while the owning context has `ptEnable=1`; legacy physical
  * contexts bypass the unit and are not counted). `tlbHits`/`tlbMisses`/
  * `walks`/`faults` come from the shared [[MMU]] instance; `walkLines` counts
  * the page-table line reads issued on the CP walker master, `flushAsid`/
  * `flushAll` count shootdowns applied to the CP TLB, and `lastFault*` keeps
  * the most recent CP-VM fault for post-mortem inspection. Per-context fault
  * evidence remains in [[CpFaultEvidence]] and is isolated by context.
  */
class CpVmStats extends Bundle {
  val requests = UInt(32.W)
  val tlbHits = UInt(32.W)
  val tlbMisses = UInt(32.W)
  val walks = UInt(32.W)
  val walkLines = UInt(32.W)
  val faults = UInt(32.W)
  val flushAsid = UInt(32.W)
  val flushAll = UInt(32.W)
  val lastFaultValid = Bool()
  val lastFaultCode = UInt(8.W)
  val lastFaultAddr = UInt(64.W)
}

/** Immutable packet-stream ABI capability description (A1b). */
class CpPacketCap extends Bundle {
  val version = UInt(8.W)
  val headerType = UInt(4.W)
  val maxPayloadDwords = UInt(8.W)
  val opcodeBitmap = UInt(32.W)
}

/** Free-running packet-stream counters (A1b). `packets` and `payloadDwords`
  * count packets that passed header/payload validation and were handed to
  * command decode; `faults` counts packet validation faults (`0x4c..0x51`).
  * They reset with the block reset and are not part of `PERF_CTL.clear`. */
class CpPacketStats extends Bundle {
  val packets = UInt(32.W)
  val payloadDwords = UInt(32.W)
  val faults = UInt(32.W)
}

/** Free-running A1c queue-engine evidence (counters reset with the block). */
class CpEngineStats(c: AuroraConfig) extends Bundle {
  val gfxRetired = UInt(32.W)
  val cmpRetired = UInt(32.W)
  val gfxPendingCycles = UInt(32.W)
  val cmpPendingCycles = UInt(32.W)
  val bothPendingCycles = UInt(32.W)
  val switches = UInt(32.W)
  val serialBlockCycles = UInt(32.W)
  val gfxRunnable = Bool()
  val cmpRunnable = Bool()
  val activeIsCompute = Bool()
  val gfxPendingMask = UInt(c.cpContexts.W)
  val cmpPendingMask = UInt(c.cpContexts.W)
  val gfxFaults = UInt(32.W)
  val cmpFaults = UInt(32.W)
}

/** A5d.2 opt-in physical graphics/compute overlap evidence. `parked` means
  * a graphics DRAW is running on the graphics engine's fixed-function stages
  * while the CP is free to schedule a compute-class command on the second
  * engine; `overlapCycles` counts cycles where that parked fixed-function
  * work and the compute engine are both active. Reset only by block reset or
  * `overlapClear`. */
class CpOverlapStats(c: AuroraConfig) extends Bundle {
  val enabled = Bool()
  val parked = Bool()
  val gfxFixed = Bool()
  val gfxBusy = Bool()
  val cmpBusy = Bool()
  /** The CU's current outstanding launch belongs to the compute engine
    * (used by the top-level same-line write hazard monitor to distinguish
    * compute shader writes from graphics VS/FS writes). */
  val computeLaunch = Bool()
  val parks = UInt(32.W)
  val parkedCycles = UInt(32.W)
  val gfxFixedCycles = UInt(32.W)
  val overlapCycles = UInt(32.W)
  val bothBusyCycles = UInt(32.W)
  val braidRetired = UInt(32.W)
  val hazards = UInt(32.W)
  val lastParkCtx = UInt(8.W)
  val lastParkOpcode = UInt(32.W)
}

/** Free-running A5b bounded COPY/FILL engine evidence (reset only by block
  * reset; exposed in the disjoint `0x1e00..0x1e73` host window). */
class CpCopyStats extends Bundle {
  val status = UInt(32.W)
  val cmds = UInt(32.W)
  val bytesCopied = UInt(32.W)
  val bytesFilled = UInt(32.W)
  val lineReads = UInt(32.W)
  val lineWrites = UInt(32.W)
  val faults = UInt(32.W)
  val lastOpCtx = UInt(32.W)
  val lastSize = UInt(32.W)
  val lastSrcLo = UInt(32.W)
  val lastSrcHi = UInt(32.W)
  val lastDstLo = UInt(32.W)
  val lastDstHi = UInt(32.W)
  val lastPattern = UInt(32.W)
  val lastMode = UInt(32.W)
  val lastFault = UInt(32.W)
  val lastFaultAddrLo = UInt(32.W)
  val lastFaultAddrHi = UInt(32.W)
  val lastCycles = UInt(32.W)
  val lastBytes = UInt(32.W)
  val lastLinesRead = UInt(32.W)
  val lastLinesWritten = UInt(32.W)
  val listCmds = UInt(32.W)
  val listEntries = UInt(32.W)
  val listLastCount = UInt(32.W)
  val listLastHead = UInt(32.W)
  val listLastTail = UInt(32.W)
  val listLastStatus = UInt(32.W)
  val listLastBytes = UInt(32.W)
}

/** Host-visible configuration and data ports of the command processor.
  *
  * There is intentionally no AXI/MMIO bus here: an integrator maps these
  * ports onto its BAR0 register file (see `docs/cp-abi.md`), and connects
  * `launch`/`wgDone` to the workgroup scheduler, `raster` to the fixed-function
  * rasterizer, and `mem` to the L2/aperture.
  *
  * `Context 0 is the legacy ring`: mapping its configuration and status onto
  * the pre-G7 `CP_*` register window preserves the single-ring ABI. Contexts
  * 1..N-1 are selected through the per-context CSR bank.
  */
class CommandProcessorIO(c: AuroraConfig) extends Bundle {
  /** Per-context ring configuration and doorbells. */
  val rings = Input(Vec(c.cpContexts, new CpRingConfig(c)))
  /** Per-context status (head/fence/IRQ/fault/active). */
  val ringStatus = Output(Vec(c.cpContexts, new CpRingStatus))
  /** Per-context precise first-fault evidence (G7.6b). */
  val faultEvidence = Output(Vec(c.cpContexts, new CpFaultEvidence(c)))
  /** Per-context interrupt, `(irqStatus & irqMask) != 0`. */
  val irq = Output(Vec(c.cpContexts, Bool()))
  /** Any context is executing a command. */
  val busy = Output(Bool())
  /** Context that owns the in-flight command (diagnostics). */
  val activeCtx = Output(UInt(log2Ceil(c.cpContexts).W))

  // G7.7 mid-grid preemption evidence.
  /** Next workgroup index: live while a Dispatch is running, the saved cursor
    * while that context is paused, 0 when idle. */
  val preemptProgress = Output(Vec(c.cpContexts, UInt(32.W)))
  /** Saved next-WG cursor; meaningful only when `preemptStatus` bit0 is set. */
  val preemptSavedWg = Output(Vec(c.cpContexts, UInt(32.W)))
  /** bit0 paused at a WG boundary, bit1 resumed since the request, bit2
    * deferred to a command boundary, bit3 unsupported mid-command (DRAW). */
  val preemptStatus = Output(Vec(c.cpContexts, UInt(8.W)))
  /** Cycles from observing the request on an in-flight command to the pause
    * (or to the command boundary when a pause is impossible). */
  val preemptCycles = Output(Vec(c.cpContexts, UInt(32.W)))

  /** Page-table state of the context that owns the CU MMUs (G7.2).
    *
    * The top-level muxes these onto the CU `mmuCfg` ports while a hardware
    * ring is enabled and at least one context requests translation; the
    * legacy `MMU_*` CSR window remains in effect otherwise. `mmuFlushAsid`
    * is a one-cycle pulse the CP raises when the ASID→satp shadow cannot
    * prove that cached entries for the incoming ASID still match;
    * `mmuFlushAsidVal` carries the incoming ASID.
    */
  val mmuSatp = Output(UInt(64.W))
  val mmuEnable = Output(Bool())
  val mmuVmid = Output(UInt(8.W))
  val mmuFlushAsid = Output(Bool())
  val mmuFlushAsidVal = Output(UInt(MMU.ASID_BITS.W))

  /** A1a CP unified virtual memory translation evidence (CP-side TLB/walker). */
  val vmStats = Output(new CpVmStats)
  /** A1b packet-stream ABI capability and free-running counters. */
  val pktCap = Output(new CpPacketCap)
  val pktStats = Output(new CpPacketStats)
  /** A1c dedicated queue-engine evidence. */
  val engineStats = Output(new CpEngineStats(c))
  /** A5b bounded COPY/FILL engine evidence (counters/evidence window). */
  val copyStats = Output(new CpCopyStats)
  /** G4.2g.3 COPY/FILL line request cache-policy hints (0 inherit global). */
  val copyReadPolicy = Input(UInt(3.W))
  val copyWritePolicy = Input(UInt(3.W))
  /** A5d.2 physical graphics/compute overlap evidence (runtime opt-in). */
  val overlapStats = Output(new CpOverlapStats(c))
  /** Runtime A5d.2 opt-in: park a DRAW on the graphics engine's fixed-function
    * stages so an independent compute command can run on the compute engine. */
  val overlapEnable = Input(Bool())
  /** One-cycle hazard pulse from the top-level memory monitor (same-line
    * writes from both physical pipelines during an overlap window). */
  val overlapHazard = Input(Bool())
  val overlapHazardAddr = Input(UInt(c.addrBits.W))
  /** One-cycle pulse clearing the A5d.2 evidence counters. */
  val overlapClear = Input(Bool())
  /** Host/MCU shootdown requests for the CP-side translation unit. */
  val vmFlush = Input(Bool())
  val vmFlushAsid = Input(Bool())
  val vmFlushAsidVal = Input(UInt(MMU.ASID_BITS.W))
  /** Shared GPU translation-service client ports (A1d, c.sharedMmu only). */
  val sharedMmuReq = if (c.sharedMmu) Some(Decoupled(new SharedMmuReq)) else None
  val sharedMmuResp =
    if (c.sharedMmu) Some(Flipped(Decoupled(new SharedMmuResp))) else None
  val sharedMmuStats =
    if (c.sharedMmu) Some(Input(new SharedMmuPortStats)) else None

  // Timestamp source (device cycle counter or nanoseconds).
  val clockCount = Input(UInt(64.W))

  // Debug registers writable by the WRITE_REG command, per context.
  val scratch = Output(Vec(c.cpContexts, Vec(8, UInt(32.W))))

  // Memory master: command headers, descriptors, TIMESTAMP stores (physical
  // after CP-VM translation, or the legacy identity address when ptEnable=0).
  val mem = new AuroraMemPort(c)
  // CP-VM page-table walker master. It joins the shared memory/L2 path in
  // AuroraTop; the CP never reads page tables through a host shortcut.
  val mmuMem = new AuroraMemPort(c)

  // Workgroup scheduler / CU launch master.
  val launch = Decoupled(new KernelLaunch(c))
  val wgDone = Flipped(Decoupled(new WgDone))

  // A2f mid-workgroup checkpoint handshake with the active CU (routed by the
  // top). The CP requests a bounded quiesce+spill and waits for the CU result
  // while holding the DISPATCH command at its ring head.
  val ckptReq = Output(Bool())
  val ckptSpillBase = Output(UInt(c.addrBits.W))
  val ckptSpillSize = Output(UInt(32.W))
  val ckptCtx = Output(UInt(4.W))
  val ckptBusy = Input(Bool())
  val ckptDone = Input(Bool())
  val ckptAccept = Input(Bool())
  val ckptFaultCode = Input(UInt(8.W))

  // Fixed-function rasterizer control (its memory port stays separate).
  val raster = new RasterCtl(c)

  // Fixed-function ROP control (its memory port stays separate).
  val rop = new RopCtl(c)
  val ropPassed = Output(UInt(32.W))
}

/** Hardware command processor for the Aurora command rings.
  *
  * G7 turns the bring-up single-ring CP into a per-context front end. Each of
  * `c.cpContexts` (default 4) contexts owns an independent ring base/size,
  * head/tail, fence sequence/ack, IRQ status/mask, fault latch and debug
  * scratch. A command is executed to completion for one context; at every
  * command boundary the scheduler selects the next runnable ring: strict
  * 2-bit priority first, round-robin among equal priorities. Because head,
  * fence and fault live in per-context registers, switching contexts loses no
  * ring state.
  *
  * Isolation rules:
  *  - a fault latches only the active context, leaves its head at the faulting
  *    command and removes that context from the runnable set; other contexts
  *    keep draining;
  *  - `clearFault(ctx)` resumes that context at the same head;
  *  - `reset(ctx)` clears only that context's head/fence/IRQ/fault/scratch
  *    (and aborts its in-flight command if it is the active one);
  *  - `preempt(ctx)` is boundary-first: the current command finishes, then the
  *    context is skipped until the request is released.
  *
 * The CP owns a ring pointer, fetches 16-byte command headers through a
 * single-outstanding 64-byte-line memory port, validates and loads the
 * descriptors, and drives a [[DrawEngine]] for DISPATCH and DRAW work. FENCE,
 * WAIT, TIMESTAMP, WRITE_REG and NOP are handled locally.
 *
 * All waits are bounded by `timeoutCycles`; a stalled descriptor fetch, launch
 * or rasterizer raises a fault instead of hanging the command stream. On a
 * fault the head pointer is not advanced, the fault is latched for that
 * context, and only that context stops until `clearFault`.
  *
  * G7.6 first increment: each context also has an optional hang watchdog
  * (`CpRingConfig.watchdog`, 0 = disabled). The per-context cycle counter is
  * armed only while that context owns an in-flight command and is cleared at
  * completion, so an idle ring never fires. A timeout latches fault `0x48`
  * for that context only, records the command `head` and `opcode` as
  * evidence, and raises its fault IRQ; `clearFault`/`reset` clear it.
  */
class CommandProcessor(c: AuroraConfig = AuroraConfig.default,
                       timeoutCycles: Int = 1 << 24)
    extends Module with CommandProcessorPorts {
  require(timeoutCycles > 0, "timeoutCycles must be positive")
  require(c.addrBits >= 32 && c.addrBits < 64, "address width must fit a 32-bit code address")
  require(c.dataBits == 512, "CommandProcessor expects 64-byte command/descriptor lines")
  require(c.cpContexts >= 2 && (c.cpContexts & (c.cpContexts - 1)) == 0,
    "cpContexts must be a power of two >= 2")

  val nCtx = c.cpContexts
  val ctxBits = log2Ceil(nCtx)

  // Named IO: the ExtModule stub `CommandProcessorBlackBox` (module `CP`)
  // declares the same bundle, so `CP.sv` and the blackbox instance cannot
  // drift (docs/20-block-elaboration.md §2.1).
  val io = IO(new CommandProcessorIO(c))
  /** Graphics pipeline engine: DISPATCH/DRAW in the default serial path and
    * DRAW (including detached fixed-function stages) in overlap mode. */
  val engine = Module(new DrawEngine(c))
  /** A5d.2 second physical engine: compute DISPATCH in overlap mode. It is
    * held aborted/idle whenever `overlapEnable` is clear, so the default
    * serial execution path and every cycle contract are unchanged. */
  val engineC = Module(new DrawEngine(c))

  // ------------------------------------------------------------ engine wiring
  // A5d.2 runtime physical-overlap launch arbitration between the graphics
  // engine (engine) and the compute engine (engineC). Both share the top's
  // single launch/wgDone port; at most one workgroup launch is outstanding at
  // a time, but a graphics engine in its fixed-function raster/ROP stages
  // needs no launch and does not block compute launches. When overlap is
  // disabled the original direct engine connection is preserved exactly.
  val launchBusy = RegInit(false.B)
  val launchOwnerC = RegInit(false.B)
  val launchDrop = RegInit(false.B)
  val launchLastC = RegInit(false.B)
  val launchBoth = engine.io.launch.valid && engineC.io.launch.valid
  val launchPickC = Mux(launchBoth, !launchLastC, engineC.io.launch.valid)
  val launchFree = !launchBusy
  val overlapLaunchValid = launchFree &&
    (engine.io.launch.valid || engineC.io.launch.valid)
  io.launch.valid := Mux(io.overlapEnable, overlapLaunchValid,
    engine.io.launch.valid)
  io.launch.bits := Mux(io.overlapEnable && launchPickC,
    engineC.io.launch.bits, engine.io.launch.bits)
  engine.io.launch.ready := Mux(io.overlapEnable,
    launchFree && !launchPickC && io.launch.ready, io.launch.ready)
  engineC.io.launch.ready := io.overlapEnable && launchFree && launchPickC &&
    io.launch.ready

  engine.io.wgDone.valid := Mux(io.overlapEnable,
    io.wgDone.valid && launchBusy && !launchOwnerC && !launchDrop,
    io.wgDone.valid)
  engine.io.wgDone.bits := io.wgDone.bits
  engineC.io.wgDone.valid := io.overlapEnable && io.wgDone.valid &&
    launchBusy && launchOwnerC && !launchDrop
  engineC.io.wgDone.bits := io.wgDone.bits
  io.wgDone.ready := Mux(io.overlapEnable,
    launchBusy && (Mux(launchOwnerC, engineC.io.wgDone.ready,
      engine.io.wgDone.ready) || launchDrop),
    engine.io.wgDone.ready)

  io.raster.start := engine.io.raster.start
  io.raster.vertexBase := engine.io.raster.vertexBase
  io.raster.triCount := engine.io.raster.triCount
  io.raster.fragBase := engine.io.raster.fragBase
  io.raster.countAddr := engine.io.raster.countAddr
  io.raster.widthIn := engine.io.raster.widthIn
  io.raster.heightIn := engine.io.raster.heightIn
  engine.io.raster.busy := io.raster.busy
  engine.io.raster.done := io.raster.done
  engine.io.raster.fragCount := io.raster.fragCount
  engine.io.raster.fault := io.raster.fault
  // engineC only runs DISPATCH and never enters the fixed-function states;
  // mirror the inputs so no port is floating and ignore its control outputs.
  engineC.io.raster.busy := io.raster.busy
  engineC.io.raster.done := io.raster.done
  engineC.io.raster.fragCount := io.raster.fragCount
  engineC.io.raster.fault := io.raster.fault

  io.rop.start := engine.io.rop.start
  io.rop.fragBase := engine.io.rop.fragBase
  io.rop.colorBase := engine.io.rop.colorBase
  io.rop.depthBase := engine.io.rop.depthBase
  io.rop.fragCount := engine.io.rop.fragCount
  io.rop.widthIn := engine.io.rop.widthIn
  io.rop.heightIn := engine.io.rop.heightIn
  io.rop.depthEnable := engine.io.rop.depthEnable
  io.rop.depthWrite := engine.io.rop.depthWrite
  io.rop.depthFunc := engine.io.rop.depthFunc
  io.rop.blendMode := engine.io.rop.blendMode
  io.rop.writeMask := engine.io.rop.writeMask
  io.rop.earlyZ := engine.io.rop.earlyZ
  io.rop.countOut := engine.io.rop.countOut
  io.rop.queryAddr := engine.io.rop.queryAddr
  engine.io.rop.busy := io.rop.busy
  engine.io.rop.done := io.rop.done
  engine.io.rop.fault := io.rop.fault
  engine.io.rop.passed := io.rop.passed
  engineC.io.rop.busy := io.rop.busy
  engineC.io.rop.done := io.rop.done
  engineC.io.rop.fault := io.rop.fault
  engineC.io.rop.passed := io.rop.passed
  io.ropPassed := io.rop.passed

  // ------------------------------------------------------------- architecture
  val states = Enum(32)
  val sIdle = states(0)
  val sFetchHdr = states(1)
  val sWaitHdr = states(2)
  val sDecode = states(3)
  val sDescRead = states(4)
  val sDescWait = states(5)
  val sDescDecode = states(6)
  val sExecReq = states(7)
  val sExecWait = states(8)
  val sFence = states(9)
  val sWaitCmd = states(10)
  val sTimestamp = states(11)
  val sTimestampWait = states(12)
  val sRetire = states(13)
  // A1a: CP-side Sv39 translation request/response and the physical memory
  // issue states that follow a successful translation.
  val sXlateReq = states(14)
  val sXlateWait = states(15)
  val sFetchMem = states(16)
  val sDescMem = states(17)
  val sTimestampMem = states(18)
  // A1b additive packet-stream fetch/decode states.
  val sPktFetch = states(19)
  val sPktMem = states(20)
  val sPktWait = states(21)
  val sPktDecode = states(22)
  // G6.9b occlusion-query range: zero physical / translated result address.
  val sQueryZero = states(23)
  val sQueryMem = states(24)
  // G6.9c conditional rendering predicate read states.
  val sCondRead = states(25)
  val sCondMem = states(26)
  val sCondWait = states(27)
  // A5b bounded COPY/FILL execution states; A5c adds list-entry validation.
  val sCopyStart = states(28)
  val sCopyWait = states(29)
  val sListDecode = states(30)
  // A5d.2 parked graphics command completion/fault finalization.
  val sParkFinish = states(31)

  val state = RegInit(sIdle)
  val stateNextRaw = WireDefault(state)

  // A5b bounded COPY/FILL engine and the CP line adapter. The adapter shares
  // the CP memory master and CP-VM translation unit (declared below) while a
  // copy/fill command is active; it is translation-agnostic in the engine.
  val copyEng = Module(new CopyEngine(c))
  val copyReqReg = RegInit(0.U.asTypeOf(new CopyEngineReq(c)))
  val adIdle :: adXlateReq :: adXlateWait :: adMemReq :: adMemWait :: adResp :: adFaultResp :: Nil =
    Enum(7)
  val adState = RegInit(adIdle)
  val adReq = RegInit(0.U.asTypeOf(new CopyLineReq(c)))
  val adPaddr = RegInit(0.U(c.addrBits.W))
  val adRespData = RegInit(0.U(c.dataBits.W))
  val adFaultCode = RegInit(0.U(8.W))
  copyEng.io.start := state === sCopyStart
  copyEng.io.req := copyReqReg
  copyEng.io.readPolicy := io.copyReadPolicy
  copyEng.io.writePolicy := io.copyWritePolicy
  copyEng.io.lineReq.ready := state === sCopyWait && adState === adIdle
  copyEng.io.lineResp.valid :=
    adState === adResp || adState === adFaultResp
  copyEng.io.lineResp.bits.data := adRespData
  copyEng.io.lineResp.bits.fault := adState === adFaultResp
  copyEng.io.lineResp.bits.faultCode := adFaultCode

  // Scheduler state: the context that owns the in-flight command and the
  // round-robin pointer used for priority ties.
  val curCtx = RegInit(0.U(ctxBits.W))
  val lastServed = RegInit((nCtx - 1).U(ctxBits.W))

  // Per-context ring state. This is the G7 isolation boundary: a head, fence,
  // IRQ status, fault or scratch write for one context never touches another.
  val heads = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val fenceAckReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(64.W))))
  val irqStatusReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(4.W))))
  val faultReg = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val faultCodeReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(8.W))))
  // Per-context hang watchdog state (G7.6). `hangCycleReg` counts cycles the
  // context owns an in-flight command; the trip evidence latches at timeout.
  val hangCycleReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val hangReg = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val hangHeadReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val hangOpcodeReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val scratchReg = RegInit(VecInit(Seq.fill(nCtx)(VecInit(Seq.fill(8)(0.U(32.W))))))
  // Per-context precise fault evidence (G7.6b), independent of the other
  // contexts. Cleared only by clearFault/reset for the selected context.
  val evValidReg = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val evCtxIdReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(ctxBits.W))))
  val evPcReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val evLaneReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(6.W))))
  val evWarpReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(4.W))))
  val evAddrReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(64.W))))
  val evAccessReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(2.W))))
  val evOpcodeReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val evMmuCodeReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(8.W))))
  val evPktHeaderReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val evPktOffReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  // Per-context packet byte length for retirement; kept per context so a
  // preempted DISPATCH that resumes after another context's packet still
  // advances the head by its own packet length (A1b).
  val pktLenReg = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  // A1c cross-engine WAIT_OTHER: a blocked context leaves the runnable set
  // until the opposite engine class retires a fence >= its sequence, or the
  // bounded wait timer faults 0x44 for that context only.
  val waitOtherActive = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val waitOtherSeq = RegInit(VecInit(Seq.fill(nCtx)(0.U(64.W))))
  val waitOtherCycles = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  // A1c per-engine arbitration/evidence counters.
  val gfxRetiredCnt = RegInit(0.U(32.W))
  val cmpRetiredCnt = RegInit(0.U(32.W))
  val gfxPendingCnt = RegInit(0.U(32.W))
  val cmpPendingCnt = RegInit(0.U(32.W))
  val bothPendingCnt = RegInit(0.U(32.W))
  val engineSwitchCnt = RegInit(0.U(32.W))
  val serialBlockCnt = RegInit(0.U(32.W))
  val gfxFaultCnt = RegInit(0.U(32.W))
  val cmpFaultCnt = RegInit(0.U(32.W))
  val lastWasCompute = RegInit(true.B)
  val lastCmdValid = RegInit(false.B)
  val lastCmdWasCompute = RegInit(false.B)

  // A5d.2 physical graphics/compute overlap state. A graphics DRAW whose
  // graphics engine has reached the fixed-function raster/ROP stages is
  // parked here while the CP executes compute-class commands on engineC.
  // The parked command's ring head/fence are not retired until the graphics
  // engine completes and `sParkFinish` restores its metadata.
  val parkActive = RegInit(false.B)
  val parkReady = RegInit(false.B)
  val parkCtx = RegInit(0.U(ctxBits.W))
  val parkOpcode = RegInit(0.U(32.W))
  val parkFlags = RegInit(0.U(16.W))
  val parkSize = RegInit(0.U(16.W))
  val parkPayload = RegInit(0.U(64.W))
  val parkPktLen = RegInit(0.U(32.W))
  val parkFault = RegInit(false.B)
  val parkFaultCode = RegInit(0.U(8.W))
  val parkFaultPc = RegInit(0.U(32.W))
  val parkFaultLane = RegInit(0.U(6.W))
  val parkFaultWarp = RegInit(0.U(4.W))
  val parkFaultAddr = RegInit(0.U(64.W))
  val parkFaultAccess = RegInit(0.U(2.W))
  val ovParks = RegInit(0.U(32.W))
  val ovParkCycles = RegInit(0.U(32.W))
  val ovGfxFixedCycles = RegInit(0.U(32.W))
  val ovOverlapCycles = RegInit(0.U(32.W))
  val ovBothBusyCycles = RegInit(0.U(32.W))
  val ovBraidRetired = RegInit(0.U(32.W))
  val ovHazards = RegInit(0.U(32.W))
  val ovLastParkCtx = RegInit(0.U(8.W))
  val ovLastParkOpcode = RegInit(0.U(32.W))

  // G7.7 per-context mid-grid save area. Only a Dispatch is paused between
  // workgroups; the saved record is the already-validated descriptor plus the
  // engine cursor (next WG index, phase, launch count, fragment count) and the
  // command opcode/head. Ring head, fence ack, fault evidence, page table and
  // scratch were already per context and are not duplicated here.
  val svValid = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val svReq = RegInit(VecInit(Seq.fill(nCtx)(0.U.asTypeOf(new DrawRequest(c)))))
  val svIdx = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val svPhase = RegInit(VecInit(Seq.fill(nCtx)(0.U(2.W))))
  val svLaunchCount = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val svFrag = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val svOpcode = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  // A2f: saved cursor names the in-flight workgroup whose full SIMT state was
  // checkpointed to memory; resume launches it again with checkpointRestore.
  val svMid = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  // A2f checkpoint request bookkeeping for the active command.
  val ckptReqReg = RegInit(false.B)
  val ckptReqActive = RegInit(false.B)
  val ckptRejected = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val preMidWg = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  // G7.4c scoped mid-DRAW graphics stage-boundary checkpoint flag.
  val preGfxCkpt = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  // G6.9b per-context occlusion-query active range (result u64 address).
  val queryActive = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val queryAddr = RegInit(VecInit(Seq.fill(nCtx)(0.U(c.addrBits.W))))
  // G6.9c per-context conditional rendering state.
  val condActive = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val condSkip = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val condInverted = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val condPredicate = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  // A5b bounded COPY/FILL evidence (free-running; reset only by block reset).
  val copyCmds = RegInit(0.U(32.W))
  val copyBytesCopied = RegInit(0.U(32.W))
  val copyBytesFilled = RegInit(0.U(32.W))
  val copyLineReads = RegInit(0.U(32.W))
  val copyLineWrites = RegInit(0.U(32.W))
  val copyFaults = RegInit(0.U(32.W))
  val copyLastCtx = RegInit(0.U(8.W))
  val copyLastOpcode = RegInit(0.U(8.W))
  val copyLastIsFill = RegInit(false.B)
  val copyLastSize = RegInit(0.U(32.W))
  val copyLastSrc = RegInit(0.U(c.addrBits.W))
  val copyLastDst = RegInit(0.U(c.addrBits.W))
  val copyLastPattern = RegInit(0.U(32.W))
  val copyLastMode = RegInit(0.U(32.W))
  val copyLastDoneSticky = RegInit(false.B)
  val copyLastFaultSticky = RegInit(false.B)
  val copyLastFaultCode = RegInit(0.U(8.W))
  val copyLastFaultOpcode = RegInit(0.U(8.W))
  val copyLastFaultCtx = RegInit(0.U(8.W))
  val copyLastFaultAccess = RegInit(0.U(2.W))
  val copyLastFaultAddr = RegInit(0.U(64.W))
  val copyLastCycles = RegInit(0.U(32.W))
  val copyLastBytes = RegInit(0.U(32.W))
  val copyLastLinesRead = RegInit(0.U(32.W))
  val copyLastLinesWritten = RegInit(0.U(32.W))
  val copyStartCycle = RegInit(0.U(64.W))
  val copyAccBytes = RegInit(0.U(32.W))
  val copyAccLinesRead = RegInit(0.U(32.W))
  val copyAccLinesWritten = RegInit(0.U(32.W))
  val copyMainSrc = RegInit(0.U(c.addrBits.W))
  val copyMainDst = RegInit(0.U(c.addrBits.W))
  val copyMainPattern = RegInit(0.U(32.W))
  val copyMainMode = RegInit(0.U(32.W))
  // A5c scatter-gather/batch COPY/FILL list state and evidence.
  val copyListCmd = RegInit(false.B)
  val listFetching = RegInit(false.B)
  val listActive = RegInit(false.B)
  val listIsFill = RegInit(false.B)
  val listCountReg = RegInit(0.U(8.W))
  val listAddr = RegInit(0.U(c.addrBits.W))
  val listIdx = RegInit(0.U(8.W))
  val listExecIdx = RegInit(0.U(8.W))
  val listTotalLen = RegInit(0.U(32.W))
  val listSrc = RegInit(VecInit(Seq.fill(CopyEngine.MaxListEntries)(0.U(c.addrBits.W))))
  val listDst = RegInit(VecInit(Seq.fill(CopyEngine.MaxListEntries)(0.U(c.addrBits.W))))
  val listLen = RegInit(VecInit(Seq.fill(CopyEngine.MaxListEntries)(0.U(32.W))))
  val listPattern = RegInit(VecInit(Seq.fill(CopyEngine.MaxListEntries)(0.U(32.W))))
  val listByteFill = RegInit(VecInit(Seq.fill(CopyEngine.MaxListEntries)(false.B)))
  val listBackward = RegInit(VecInit(Seq.fill(CopyEngine.MaxListEntries)(false.B)))
  val copyListCmds = RegInit(0.U(32.W))
  val copyListEntries = RegInit(0.U(32.W))
  val copyListLastCount = RegInit(0.U(32.W))
  val copyListLastHead = RegInit(0.U(32.W))
  val copyListLastTail = RegInit(0.U(32.W))
  val copyListLastState = RegInit(0.U(8.W))
  val copyListLastIndex = RegInit(0.U(8.W))
  val copyListLastFaultCode = RegInit(0.U(8.W))
  val copyListLastBytes = RegInit(0.U(32.W))
  // Status / latency evidence (sticky except where noted).
  val prePaused = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val preResumed = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val preDeferred = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val preUnsupported = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val preCycles = RegInit(VecInit(Seq.fill(nCtx)(0.U(32.W))))
  val preSeen = RegInit(VecInit(Seq.fill(nCtx)(false.B)))
  val preSeenCycle = RegInit(VecInit(Seq.fill(nCtx)(0.U(64.W))))
  val preReqPrev = RegInit(VecInit(Seq.fill(nCtx)(false.B)))

  // Recent ASID -> satp shadow. The CU TLB/PWC tag entries by ASID only, so a
  // cached translation is reusable only while the ASID is still bound to the
  // satp that filled it. A small direct-mapped shadow remembers the last satp
  // programmed for recent ASIDs. A miss (including a collision) forces a
  // flush-by-ASID before the incoming context's first command can launch; a
  // hit means the cached entries for that ASID are known to belong to the same
  // satp, so the switch needs no shootdown. Collisions only add a safe extra
  // flush, never alias.
  val AsidShadowEntries = 16
  val asidShadowValid = RegInit(VecInit(Seq.fill(AsidShadowEntries)(false.B)))
  val asidShadowKey = Reg(Vec(AsidShadowEntries, UInt(MMU.ASID_BITS.W)))
  val asidShadowSatp = Reg(Vec(AsidShadowEntries, UInt(64.W)))
  val ptFlushAsidPulse = RegInit(false.B)
  val ptFlushAsidVal = RegInit(0.U(MMU.ASID_BITS.W))

  // A1a CP-side Sv39 translation unit. In the default build it is the private
  // [[CpVMU]] instance; with c.sharedMmu the CP is a client of the top-level
  // [[SharedMmu]] hierarchy (a central ASID/VMID-tagged TLB/PWC/walker) and
  // the internal instance is not elaborated. `vmReq*`/`vmResp*` abstract both.
  // 0 ring header, 1 descriptor, 2 timestamp, 3 packet line, 4 query begin.
  val xPurpose = RegInit(0.U(3.W))
  val xVaddr = RegInit(0.U(c.addrBits.W))
  val xPaddr = RegInit(0.U(c.addrBits.W))
  val vmVaddr64 = Cat(0.U((64 - c.addrBits).W), xVaddr)
  val vmRequestCnt = RegInit(0.U(32.W))
  val vmWalkLineCnt = RegInit(0.U(32.W))
  val vmFlushAsidCnt = RegInit(0.U(32.W))
  val vmFlushAllCnt = RegInit(0.U(32.W))
  val vmLastFaultValid = RegInit(false.B)
  val vmLastFaultCode = RegInit(0.U(8.W))
  val vmLastFaultAddr = RegInit(0.U(64.W))

  val vmReqValid = WireDefault(false.B)
  val vmReqWrite = WireDefault(xPurpose === 2.U || xPurpose === 4.U)
  val vmReqReady = WireDefault(false.B)
  val vmRespValid = WireDefault(false.B)
  val vmRespFault = WireDefault(false.B)
  val vmRespCode = WireDefault(0.U(8.W))
  val vmRespPaddr = WireDefault(0.U(c.addrBits.W))
  val vmStatHits = WireDefault(0.U(32.W))
  val vmStatMisses = WireDefault(0.U(32.W))
  val vmStatWalks = WireDefault(0.U(32.W))
  val vmStatWalkLines = WireDefault(0.U(32.W))
  val vmStatFaults = WireDefault(0.U(32.W))
  val vmStatRequests = WireDefault(0.U(32.W))

  // Shared translator port: the CP FSM's own metadata translations and the
  // COPY/FILL line adapter share the same per-context record and walker/TLB.
  val cpMainXlateReq = state === sXlateReq
  val cpCopyXlateReq = adState === adXlateReq
  val cpMainXlateWait = state === sXlateWait
  val cpCopyXlateWait = adState === adXlateWait
  val vmXlateValid = cpMainXlateReq || cpCopyXlateReq
  val vmXlateVaddr = Mux(cpCopyXlateReq,
    Cat(0.U((64 - c.addrBits).W), adReq.addr), vmVaddr64)
  val vmXlateWrite = Mux(cpCopyXlateReq, adReq.write, vmReqWrite)
  // Always accept a translation response. A context reset/fault can abort the
  // CP wait state while a CP-VM/shared-MMU request is already in flight; the
  // orphan response must drain so the single-response unit returns to idle.
  // The CP only observes the response in sXlateWait/adXlateWait (when its
  // request is the one being served), so an orphan cannot be misattributed.
  val vmXlateRespReady = true.B

  if (c.sharedMmu) {
    val sreq = io.sharedMmuReq.get
    val sresp = io.sharedMmuResp.get
    val st = io.sharedMmuStats.get
    sreq.valid := vmXlateValid
    sreq.bits.vaddr := vmXlateVaddr
    sreq.bits.write := vmXlateWrite
    sreq.bits.exec := false.B
    sreq.bits.user := false.B
    sreq.bits.satp := io.rings(curCtx).ptSatp
    sreq.bits.enable := io.rings(curCtx).ptEnable
    sreq.bits.sum := true.B
    sreq.bits.mxr := false.B
    sreq.bits.vmid := io.rings(curCtx).ptVmid
    sreq.bits.context := curCtx.pad(8)
    sreq.bits.engine := SharedMmuEngine.CP.U(2.W)
    sresp.ready := vmXlateRespReady
    vmReqValid := sreq.valid
    vmReqReady := sreq.ready
    vmRespValid := sresp.valid
    vmRespFault := sresp.bits.fault
    vmRespCode := sresp.bits.faultCode
    vmRespPaddr := sresp.bits.paddr(c.addrBits - 1, 0)
    vmStatHits := st.tlbHits
    vmStatMisses := st.tlbMisses
    vmStatWalks := st.walks
    vmStatWalkLines := st.walkLines
    vmStatFaults := st.faults
    vmStatRequests := st.requests
    // The shared service owns the walker memory master; tie the unused
    // per-CP walker port off in this configuration.
    io.mmuMem.req.valid := false.B
    io.mmuMem.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
    io.mmuMem.resp.ready := false.B
  } else {
    val vmMmu = Module(new CpVMU(c))
    vmMmu.io.req.valid := vmXlateValid
    vmMmu.io.req.bits.vaddr := vmXlateVaddr
    vmMmu.io.req.bits.write := vmXlateWrite
    vmMmu.io.req.bits.exec := false.B
    vmMmu.io.req.bits.user := false.B
    vmMmu.io.resp.ready := vmXlateRespReady
    vmMmu.io.satp := io.rings(curCtx).ptSatp
    vmMmu.io.enable := io.rings(curCtx).ptEnable
    vmMmu.io.flush := io.vmFlush
    vmMmu.io.flushAsid := ptFlushAsidPulse || io.vmFlushAsid
    vmMmu.io.flushAsidVal := Mux(ptFlushAsidPulse, ptFlushAsidVal, io.vmFlushAsidVal)
    vmMmu.io.sum := true.B
    vmMmu.io.mxr := false.B
    vmReqValid := vmMmu.io.req.valid
    vmReqReady := vmMmu.io.req.ready
    vmRespValid := vmMmu.io.resp.valid
    vmRespFault := vmMmu.io.resp.bits.fault
    vmRespCode := vmMmu.io.resp.bits.faultCode
    vmRespPaddr := vmMmu.io.resp.bits.paddr(c.addrBits - 1, 0)
    io.mmuMem.req.valid := vmMmu.io.mem.req.valid
    io.mmuMem.req.bits := vmMmu.io.mem.req.bits
    vmMmu.io.mem.req.ready := io.mmuMem.req.ready
    vmMmu.io.mem.resp.valid := io.mmuMem.resp.valid
    vmMmu.io.mem.resp.bits := io.mmuMem.resp.bits
    io.mmuMem.resp.ready := vmMmu.io.mem.resp.ready
    vmStatHits := vmMmu.io.statTlbHits
    vmStatMisses := vmMmu.io.statTlbMisses
    vmStatWalks := vmMmu.io.statWalks
    vmStatWalkLines := vmWalkLineCnt
    vmStatFaults := vmMmu.io.statFaults
    vmStatRequests := vmRequestCnt
  }

  // A1b packet-stream fetch/decode state. A validated packet spans at most two
  // 64-byte lines (header + up to 16 payload dwords = 68 bytes), so two line
  // registers hold the whole packet. The header is validated after line 0;
  // line 1 is fetched only if the packet extends past the line boundary.
  val pktLineIdx = RegInit(0.U(1.W))
  val pktLine0 = RegInit(0.U(c.dataBits.W))
  val pktLine1 = RegInit(0.U(c.dataBits.W))
  val pktHeaderReg = RegInit(0.U(32.W))
  val pktCountReg = RegInit(0.U(16.W))
  val pktTotalReg = RegInit(0.U(32.W))
  val pktPacketCnt = RegInit(0.U(32.W))
  val pktPayloadCnt = RegInit(0.U(32.W))
  val pktFaultCnt = RegInit(0.U(32.W))

  when(vmReqValid && vmReqReady) { vmRequestCnt := vmRequestCnt + 1.U }
  when(io.mmuMem.req.fire && (!c.sharedMmu).B) { vmWalkLineCnt := vmWalkLineCnt + 1.U }
  when(ptFlushAsidPulse || io.vmFlushAsid) { vmFlushAsidCnt := vmFlushAsidCnt + 1.U }
  when(io.vmFlush) { vmFlushAllCnt := vmFlushAllCnt + 1.U }

  io.vmStats.requests := Mux(c.sharedMmu.B, vmStatRequests, vmRequestCnt)
  io.vmStats.tlbHits := vmStatHits
  io.vmStats.tlbMisses := vmStatMisses
  io.vmStats.walks := vmStatWalks
  io.vmStats.walkLines := Mux(c.sharedMmu.B, vmStatWalkLines, vmWalkLineCnt)
  io.vmStats.faults := vmStatFaults
  io.vmStats.flushAsid := vmFlushAsidCnt
  io.vmStats.flushAll := vmFlushAllCnt
  io.vmStats.lastFaultValid := vmLastFaultValid
  io.vmStats.lastFaultCode := vmLastFaultCode
  io.vmStats.lastFaultAddr := vmLastFaultAddr
  io.pktCap.version := CpPacket.Version.U(8.W)
  io.pktCap.headerType := CpPacket.HeaderType.U(4.W)
  io.pktCap.maxPayloadDwords := CpPacket.MaxPayloadDwords.U(8.W)
  io.pktCap.opcodeBitmap := CpPacket.OpcodeBitmap.U(32.W)
  io.pktStats.packets := pktPacketCnt
  io.pktStats.payloadDwords := pktPayloadCnt
  io.pktStats.faults := pktFaultCnt

  val curOpcode = RegInit(0.U(32.W))
  val curFlags = RegInit(0.U(16.W))
  val curSize = RegInit(0.U(16.W))
  val curPayload = RegInit(0.U(64.W))

  val descWords = RegInit(VecInit(Seq.fill(32)(0.U(32.W))))
  val descAddr = RegInit(0.U(c.addrBits.W))
  val descChunks = RegInit(0.U(8.W))
  val chunkIdx = RegInit(0.U(8.W))
  val reqReg = Reg(new DrawRequest(c))

  // A5d.2 engine selection: in overlap mode DISPATCH uses the independent
  // compute engine and DRAW uses the graphics engine; with overlap disabled
  // (reset default) every command uses the original graphics engine as before.
  val useCmpEng = io.overlapEnable && curOpcode === CpOpcode.DISPATCH.U
  val engReqReady = Mux(useCmpEng, engineC.io.req.ready, engine.io.req.ready)
  val engReqResume =
    Mux(useCmpEng, engineC.io.req.bits.resume, engine.io.req.bits.resume)
  val engDone = Mux(useCmpEng, engineC.io.done, engine.io.done)
  val engFault = Mux(useCmpEng, engineC.io.fault, engine.io.fault)
  val engFaultCode = Mux(useCmpEng, engineC.io.faultCode, engine.io.faultCode)
  val engFaultPc = Mux(useCmpEng, engineC.io.faultPc, engine.io.faultPc)
  val engFaultLane = Mux(useCmpEng, engineC.io.faultLane, engine.io.faultLane)
  val engFaultWarp = Mux(useCmpEng, engineC.io.faultWarp, engine.io.faultWarp)
  val engFaultAddr = Mux(useCmpEng, engineC.io.faultAddr, engine.io.faultAddr)
  val engFaultAccess =
    Mux(useCmpEng, engineC.io.faultAccess, engine.io.faultAccess)
  val engBusy = Mux(useCmpEng, engineC.io.busy, engine.io.busy)
  val engBoundary = Mux(useCmpEng, engineC.io.boundary, engine.io.boundary)
  val engGfxBoundary =
    Mux(useCmpEng, false.B, engine.io.gfxBoundary)
  val engCursorIdx = Mux(useCmpEng, engineC.io.cursor.idx, engine.io.cursor.idx)
  val engCursorPhase =
    Mux(useCmpEng, engineC.io.cursor.phase, engine.io.cursor.phase)
  val engCursorLaunchCount = Mux(useCmpEng,
    engineC.io.cursor.launchCount, engine.io.cursor.launchCount)
  val engCursorFragCount = Mux(useCmpEng,
    engineC.io.cursor.fragCount, engine.io.cursor.fragCount)

  val watchdog = RegInit(0.U(32.W))

  val faultNow = WireDefault(false.B)
  val faultCodeReq = WireDefault(0.U(8.W))
  // True when the current fault is a CU launch completion, so the CU's precise
  // PC/lane/address/access evidence is latched with the CP fault.
  val faultFromEngine = WireDefault(false.B)
  // A1a CP-VM translation fault evidence (separate from the CU MMU latch).
  val faultFromVm = WireDefault(false.B)
  val faultVmCode = WireDefault(0.U(8.W))
  // G6.9c malformed predicate address evidence (addresses the command payload).
  val faultFromCondAddr = WireDefault(false.B)
  // A1b packet validation fault (distinct from a CP-VM fault on packet fetch).
  val faultFromPkt = WireDefault(false.B)
  // A5b COPY/FILL fault evidence (descriptor/argument/overlap/CP-VM).
  val faultFromCopy = WireDefault(false.B)
  // A5d.2 parked graphics engine fault evidence.
  val faultFromPark = WireDefault(false.B)
  // A5d.2 overlap hazard pulse from the top-level memory monitor.
  val overlapHazardNow = WireDefault(false.B)
  overlapHazardNow := io.overlapEnable && io.overlapHazard
  val copyFaultAddr = WireDefault(0.U(64.W))
  val copyFaultAccess = WireDefault(0.U(2.W))
  val copyFaultDetail = WireDefault(0.U(8.W))
  // Combinational validation view of the header being checked this cycle so a
  // same-cycle fault latches the new header/opcode rather than the old regs.
  val pktHdrNow = WireDefault(pktHeaderReg)
  val pktOpcodeNow = WireDefault(curOpcode)
  // G7.7: abort the engine after the CP has latched a mid-grid save record.
  val preemptAbort = WireDefault(false.B)
  // The context a fault belongs to. It is the executing context except in the
  // idle ring-configuration check, where it is the newly selected context.
  val faultCtx = WireDefault(curCtx)
  val irqSet = WireDefault(0.U(4.W))
  val fenceAckNext = WireDefault(fenceAckReg(curCtx))

  // ---------------------------------------------------------------- helpers
  def fail(code: Int): Unit = {
    faultNow := true.B
    faultCodeReq := code.U(8.W)
  }
  def fail(code: UInt): Unit = {
    faultNow := true.B
    faultCodeReq := code
  }
  def failCopy(code: UInt, addr: UInt, access: UInt, detail: UInt): Unit = {
    faultFromCopy := true.B
    copyFaultAddr := addr
    copyFaultAccess := access
    copyFaultDetail := detail
    fail(code)
  }
  def failCopy(code: Int, addr: UInt, access: UInt): Unit = {
    failCopy(code.U(8.W), addr, access, 0.U(8.W))
  }
  def failCopy(code: Int, addr: UInt, access: UInt, detail: UInt): Unit = {
    failCopy(code.U(8.W), addr, access, detail)
  }
  def fitsAddr(v: UInt): Bool = v(63, c.addrBits) === 0.U
  def fitsCode(v: UInt): Bool = v(63, 32) === 0.U
  def word(i: Int): UInt = descWords(i)
  def u64(i: Int): UInt = Cat(word(i + 1), word(i))
  def isPow2(v: UInt): Bool = (v =/= 0.U) && ((v & (v - 1.U)) === 0.U)

  // ------------------------------------------------------------ memory master
  val memReqValid = WireDefault(false.B)
  val memReqWrite = WireDefault(false.B)
  val memReqAddr = WireDefault(0.U(c.addrBits.W))
  val memReqData = WireDefault(0.U(c.dataBits.W))
  val memReqStrb = WireDefault(0.U((c.dataBits / 8).W))

  io.mem.req.valid := Mux(adState === adMemReq, true.B, memReqValid)
  io.mem.req.bits.write := Mux(adState === adMemReq, adReq.write, memReqWrite)
  io.mem.req.bits.addr := Mux(adState === adMemReq,
    Cat(adPaddr(c.addrBits - 1, 6), 0.U(6.W)), memReqAddr)
  io.mem.req.bits.data := Mux(adState === adMemReq, adReq.data, memReqData)
  io.mem.req.bits.strb := Mux(adState === adMemReq, adReq.strb, memReqStrb)
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.req.bits.sectorMask := MemSector.full(c)
  // G4.2g.3: only COPY/FILL data-line requests carry the configured request
  // policy hint; ring/descriptor/packet/TIMESTAMP traffic inherits global 0.
  io.mem.req.bits.cachePolicy :=
    Mux(adState === adMemReq, adReq.policy, 0.U)
  io.mem.resp.ready := true.B
  copyEng.io.abort := faultNow ||
    ((state =/= sCopyWait) && (state =/= sCopyStart)) ||
    (state =/= sIdle && io.rings(curCtx).reset)

  // Ring addressing for the executing context. The ring is a power-of-two
  // byte ring; head/tail are free-running byte indices and only the low bits
  // index into the ring.
  val ringMask = io.rings(curCtx).size - 1.U
  val ringOff = heads(curCtx) & ringMask
  val ringLineOff = Cat(ringOff(31, 6), 0.U(6.W))
  // Logical ring header address (virtual when the context has ptEnable=1,
  // physical otherwise). The line fetch always uses the aligned base; CP-VM
  // translation preserves the low 12 page-offset bits.
  val headerVA = (io.rings(curCtx).base + ringOff.pad(c.addrBits))(c.addrBits - 1, 0)
  val headerAddr = Cat(headerVA(c.addrBits - 1, 6), 0.U(6.W))
  val headerShift = Cat(ringOff(5, 0), 0.U(3.W))
  val headerVA64 = Cat(0.U((64 - c.addrBits).W), headerVA)
  // Packet line selectors: line 0 is the line containing the header, line 1
  // is the next 64-byte line. Packets never cross the ring wrap boundary.
  val pktLineVA = (headerVA + (pktLineIdx << 6).asUInt.pad(c.addrBits))(c.addrBits - 1, 0)
  val pktLineAddr = (headerAddr + (pktLineIdx << 6).asUInt.pad(c.addrBits))(c.addrBits - 1, 0)

  val descChunkAddr = (descAddr + (chunkIdx << 5).asUInt.pad(c.addrBits))(c.addrBits - 1, 0)
  val descLineAddr = Cat(descChunkAddr(c.addrBits - 1, 6), 0.U(6.W))

  // ------------------------------------------------------- context scheduler
  // A context is runnable when it is enabled, not faulted, not preempted or
  // being reset, and its producer has advanced the doorbell. The CP does not
  // inspect the ring geometry here: a runnable context with bad geometry
  // faults below so the reason is visible.
  val runnable = VecInit((0 until nCtx).map { i =>
    io.rings(i).enable && !faultReg(i) && !io.rings(i).preempt &&
      !io.rings(i).reset && !waitOtherActive(i) &&
      !(parkActive && parkCtx === i.U) &&
      !(parkActive && io.rings(i).engine =/= CpEngine.Compute.U) &&
      (heads(i) =/= io.rings(i).tail || svValid(i))
  })
  // Two logical engine schedulers: graphics class includes shared/legacy (0)
  // and dedicated graphics (1); compute class is dedicated compute (2).
  // Each selects the highest-priority runnable context of its class with
  // round-robin ties. A shared execution resource (one DrawEngine) means at
  // most one engine owns a command at a time; when both have work the
  // arbiter alternates command-by-command (fair round-robin).
  val runnableG = VecInit((0 until nCtx).map { i =>
    runnable(i) && io.rings(i).engine =/= CpEngine.Compute.U
  })
  val runnableC = VecInit((0 until nCtx).map { i =>
    runnable(i) && io.rings(i).engine === CpEngine.Compute.U
  })
  val anyRunnableG = runnableG.asUInt.orR
  val anyRunnableC = runnableC.asUInt.orR
  val anyRunnable = anyRunnableG || anyRunnableC
  val bestPrioG = (0 until nCtx).map { i =>
    Mux(runnableG(i), io.rings(i).priority, 0.U(2.W))
  }.reduce((a, b) => Mux(a > b, a, b))
  val servedOrderG = VecInit((1 to nCtx).map { k =>
    val idx = (lastServed + k.U)(ctxBits - 1, 0)
    runnableG(idx) && io.rings(idx).priority === bestPrioG
  })
  val orderPickG = PriorityEncoder(servedOrderG)
  val selG = ((lastServed +& 1.U +& orderPickG) & (nCtx - 1).U)(ctxBits - 1, 0)
  val bestPrioC = (0 until nCtx).map { i =>
    Mux(runnableC(i), io.rings(i).priority, 0.U(2.W))
  }.reduce((a, b) => Mux(a > b, a, b))
  val servedOrderC = VecInit((1 to nCtx).map { k =>
    val idx = (lastServed + k.U)(ctxBits - 1, 0)
    runnableC(idx) && io.rings(idx).priority === bestPrioC
  })
  val orderPickC = PriorityEncoder(servedOrderC)
  val selC = ((lastServed +& 1.U +& orderPickC) & (nCtx - 1).U)(ctxBits - 1, 0)
  val chooseCompute = Mux(anyRunnableG && anyRunnableC, !lastWasCompute,
    anyRunnableC)
  val schedSel = Mux(chooseCompute, selC, selG)
  // Highest fence acknowledgement from the opposite engine class (WAIT_OTHER).
  val curIsCompute = io.rings(curCtx).engine === CpEngine.Compute.U
  val otherMaxAck = Wire(Vec(nCtx, UInt(64.W)))
  for (i <- 0 until nCtx) {
    val clsC = io.rings(i).engine === CpEngine.Compute.U
    val vals = (0 until nCtx).map { j =>
      val otherCls = (io.rings(j).engine === CpEngine.Compute.U) =/= clsC
      Mux((j.U =/= i.U) && otherCls, fenceAckReg(j), 0.U(64.W))
    }
    otherMaxAck(i) := vals.reduce((a, b) => Mux(a > b, a, b))
  }

  // Initial pulse value; the sIdle scheduler below raises it for one cycle
  // when the incoming context needs an address-space shootdown.
  ptFlushAsidPulse := false.B

  // ------------------------------------------------------------------- FSM
  switch(state) {
    is(sIdle) {
      when(parkActive && parkReady) {
        // A5d.2: finalize the parked graphics command before scheduling new
        // work. The graphics engine already returned done/fault (latched in
        // park* regs); restore the command metadata so the normal fence /
        // retire / fault path retires the correct context and head.
        curCtx := parkCtx
        curOpcode := parkOpcode
        curFlags := parkFlags
        curSize := parkSize
        curPayload := parkPayload
        pktLenReg(parkCtx) := parkPktLen
        stateNextRaw := sParkFinish
      }.elsewhen(anyRunnable) {
        val r = io.rings(schedSel)
        val h = heads(schedSel)
        val resuming = svValid(schedSel)
        when(!resuming) {
          // Legacy rings keep their 16-byte pointer alignment; packet rings
          // accept 4-byte (dword) packet boundaries. All other geometry rules
          // and the 0x42 BadConfig fault are unchanged.
          val ptrBad = Mux(r.packetMode,
            h(1, 0) =/= 0.U || r.tail(1, 0) =/= 0.U,
            h(3, 0) =/= 0.U || r.tail(3, 0) =/= 0.U)
          when(r.engine === 3.U) {
            // Reserved queue-engine class value: reject the ring config.
            faultCtx := schedSel
            curOpcode := 0.U
            fail(CpFault.BadEngine)
          }.elsewhen(!isPow2(r.size) || r.size < 64.U ||
               r.base(5, 0) =/= 0.U || ptrBad ||
               (r.tail - h) > r.size) {
            // A malformed ring faults only its own context; the scheduler can
            // keep serving the other rings.
            faultCtx := schedSel
            curOpcode := 0.U
            fail(CpFault.BadConfig)
          }.otherwise {
            when(r.packetMode) {
              pktLineIdx := 0.U
              stateNextRaw := sPktFetch
            }.otherwise {
              stateNextRaw := sFetchHdr
            }
            // Evidence for a hang before the header arrives: opcode unknown.
            curOpcode := 0.U
          }
        }.otherwise {
          // G7.7 resume: re-issue the saved descriptor and engine cursor
          // without re-reading the command header or descriptor. The ring head
          // stays at the DISPATCH command until it actually retires, so a
          // second preemption sees the same command boundary/state.
          reqReg := svReq(schedSel)
          reqReg.resume := true.B
          reqReg.startIdx := svIdx(schedSel)
          reqReg.startPhase := svPhase(schedSel)
          reqReg.startLaunchCount := svLaunchCount(schedSel)
          reqReg.startFragCount := svFrag(schedSel)
          reqReg.startCkpt := svMid(schedSel)
          curOpcode := svOpcode(schedSel)
          stateNextRaw := sExecReq
        }
        // Program the incoming context's page table for the next cycle,
        // before the first command of that context can reach a CU. A cached
        // translation for this ASID is reusable only if the shadow still
        // binds that ASID to the same satp; otherwise shoot the ASID down.
        // This applies equally to a fresh command and a resumed one.
        val newSatp = r.ptSatp
        val newAsid = newSatp(52, 44)
        val slot = newAsid(3, 0)
        val shadowHit = asidShadowValid(slot) &&
          (asidShadowKey(slot) === newAsid) &&
          (asidShadowSatp(slot) === newSatp)
        when(r.ptEnable) {
          // A miss includes the first use after reset, so an ASID the host
          // may have used through the legacy global MMU is shot down before
          // the CP-owned record takes over.
          when(!shadowHit) {
            ptFlushAsidPulse := true.B
            ptFlushAsidVal := newAsid
          }
          asidShadowValid(slot) := true.B
          asidShadowKey(slot) := newAsid
          asidShadowSatp(slot) := newSatp
        }
        curCtx := schedSel
        lastServed := schedSel
        lastWasCompute := chooseCompute
        when(lastCmdValid && chooseCompute =/= lastCmdWasCompute) {
          engineSwitchCnt := engineSwitchCnt + 1.U
        }
        lastCmdWasCompute := chooseCompute
        lastCmdValid := true.B
      }
    }

    is(sParkFinish) {
      // A5d.2: finish the parked graphics command once its engine completed.
      // A DRAW uses the normal sFence retirement path (always fences); a
      // parked graphics fault latches only the parked context and keeps head.
      parkActive := false.B
      parkReady := false.B
      when(parkFault) {
        faultFromPark := true.B
        fail(parkFaultCode)
      }.elsewhen(curOpcode === CpOpcode.DRAW.U) {
        stateNextRaw := sFence
      }.otherwise {
        stateNextRaw := sRetire
      }
    }

    is(sFetchHdr) {
      // Legacy physical context: issue the header line read directly (no
      // added latency). Translated context: first translate the virtual
      // header address through the CP-VM unit, then issue the physical read.
      when(io.rings(curCtx).ptEnable) {
        xPurpose := 0.U
        xVaddr := headerVA
        stateNextRaw := sXlateReq
      }.otherwise {
        memReqValid := true.B
        memReqAddr := headerAddr
        when(io.mem.req.ready) { stateNextRaw := sWaitHdr }
      }
    }

    is(sXlateReq) {
      // The translation request is asserted for this state; ready can be low
      // during a shootdown/drain, so wait for acceptance.
      when(vmReqReady) { stateNextRaw := sXlateWait }
    }

    is(sXlateWait) {
      when(vmRespValid) {
        when(vmRespFault) {
          faultFromVm := true.B
          faultVmCode := vmRespCode
          fail(Mux(xPurpose === 1.U, CpFault.VmDesc.U(8.W),
            Mux(xPurpose === 2.U, CpFault.VmTimestamp.U(8.W),
              Mux(xPurpose === 4.U, CpFault.VmQuery.U(8.W),
                Mux(xPurpose === 5.U, CpFault.VmCond.U(8.W),
                  CpFault.VmRing.U(8.W))))))
        }.otherwise {
          xPaddr := vmRespPaddr
          stateNextRaw := Mux(xPurpose === 0.U, sFetchMem,
            Mux(xPurpose === 1.U, sDescMem,
              Mux(xPurpose === 2.U, sTimestampMem,
                Mux(xPurpose === 3.U, sPktMem,
                  Mux(xPurpose === 4.U, sQueryMem, sCondMem)))))
        }
      }
    }

    is(sFetchMem) {
      memReqValid := true.B
      memReqAddr := Cat(xPaddr(c.addrBits - 1, 6), 0.U(6.W))
      when(io.mem.req.ready) { stateNextRaw := sWaitHdr }
    }

    is(sWaitHdr) {
      when(io.mem.resp.valid) {
        val hdr = (io.mem.resp.bits.data >> headerShift)(127, 0)
        curOpcode := hdr(31, 0)
        curFlags := hdr(47, 32)
        curSize := hdr(63, 48)
        curPayload := hdr(127, 64)
        stateNextRaw := sDecode
      }
    }

    // ---------------------------------------------------- packet stream (A1b)
    is(sPktFetch) {
      when(io.rings(curCtx).ptEnable) {
        // Packet header and payload lines use the same per-context CP-VM unit
        // as legacy ring headers; a translation fault reports VmRing 0x49.
        xPurpose := 3.U
        xVaddr := pktLineVA
        stateNextRaw := sXlateReq
      }.otherwise {
        memReqValid := true.B
        memReqAddr := pktLineAddr
        when(io.mem.req.ready) { stateNextRaw := sPktWait }
      }
    }

    is(sPktMem) {
      memReqValid := true.B
      memReqAddr := Cat(xPaddr(c.addrBits - 1, 6), 0.U(6.W))
      when(io.mem.req.ready) { stateNextRaw := sPktWait }
    }

    is(sPktWait) {
      when(io.mem.resp.valid) {
        when(pktLineIdx === 0.U) {
          val respLine = io.mem.resp.bits.data
          val hdrWord = (respLine >> headerShift)(31, 0)
          val hdrType = hdrWord(31, 30)
          val hdrCount = hdrWord(29, 16)
          val hdrOp = hdrWord(15, 0)
          val hdrTotal = WireDefault(0.U(33.W))
          hdrTotal := (hdrCount.pad(33) + 1.U) << 2
          val pktEnd = ringOff.pad(33) + hdrTotal
          val avail = io.rings(curCtx).tail - heads(curCtx)
          val needLine1 = (ringOff(5, 0).pad(33) + hdrTotal) > 64.U
          val opSupported =
            hdrOp === CpOpcode.NOP.U(16.W) ||
            hdrOp === CpOpcode.DISPATCH.U(16.W) ||
            hdrOp === CpOpcode.DRAW.U(16.W) ||
            hdrOp === CpOpcode.COPY.U(16.W) ||
            hdrOp === CpOpcode.FILL.U(16.W) ||
            hdrOp === CpOpcode.FENCE.U(16.W) ||
            hdrOp === CpOpcode.WAIT.U(16.W) ||
            hdrOp === CpOpcode.TIMESTAMP.U(16.W) ||
            hdrOp === CpOpcode.WRITE_REG.U(16.W) ||
            hdrOp === CpOpcode.QUERY_BEGIN.U(16.W) ||
            hdrOp === CpOpcode.QUERY_END.U(16.W) ||
            hdrOp === CpOpcode.COND_BEGIN.U(16.W) ||
            hdrOp === CpOpcode.COND_END.U(16.W) ||
            hdrOp === CpOpcode.WAIT_OTHER.U(16.W)
          val expectedCnt = Mux(hdrOp === CpOpcode.NOP.U(16.W),
            1.U, 3.U)
          val countBad = hdrCount === 0.U ||
            hdrCount > CpPacket.MaxPayloadDwords.U ||
            hdrCount =/= expectedCnt
          pktLine0 := respLine
          pktHeaderReg := hdrWord
          pktHdrNow := hdrWord
          pktOpcodeNow := hdrOp.pad(32)
          pktCountReg := hdrCount
          pktTotalReg := hdrTotal(31, 0)
          curOpcode := hdrOp.pad(32)
          when(hdrType =/= CpPacket.HeaderType.U) {
            faultFromPkt := true.B
            fail(CpFault.PktBadType)
          }.elsewhen(hdrCount === 0.U ||
                     hdrCount > CpPacket.MaxPayloadDwords.U) {
            faultFromPkt := true.B
            fail(CpFault.PktBadCount)
          }.elsewhen(!opSupported) {
            faultFromPkt := true.B
            fail(CpFault.PktBadOpcode)
          }.elsewhen(hdrCount =/= expectedCnt) {
            faultFromPkt := true.B
            fail(CpFault.PktBadCount)
          }.elsewhen(pktEnd > io.rings(curCtx).size.pad(33)) {
            faultFromPkt := true.B
            fail(CpFault.PktWrap)
          }.elsewhen(hdrTotal > avail.pad(33)) {
            faultFromPkt := true.B
            fail(CpFault.PktTruncated)
          }.otherwise {
            pktLenReg(curCtx) := hdrTotal(31, 0)
            when(needLine1) {
              pktLineIdx := 1.U
              stateNextRaw := sPktFetch
            }.otherwise {
              stateNextRaw := sPktDecode
            }
          }
        }.otherwise {
          pktLine1 := io.mem.resp.bits.data
          stateNextRaw := sPktDecode
        }
      }
    }

    is(sPktDecode) {
      val pktShift = Cat(ringOff(5, 0), 0.U(3.W))
      val pktData = Cat(pktLine1, pktLine0) >> pktShift
      def pkw(i: Int): UInt = (pktData >> (32 * (i + 1)).U)(31, 0)
      val flagsWord = Mux(pktCountReg === 1.U, pkw(0), pkw(2))
      // Bit 2 is the COND_BEGIN inverted-predicate flag; it is only legal on
      // COND_BEGIN. Bits [31:3] stay reserved for every packet opcode.
      when(flagsWord(31, 3) =/= 0.U ||
           (flagsWord(2) && curOpcode =/= CpOpcode.COND_BEGIN.U)) {
        faultFromPkt := true.B
        fail(CpFault.PktBadFlags)
      }.otherwise {
        curFlags := flagsWord(15, 0)
        curSize := Mux(curOpcode === CpOpcode.DISPATCH.U, 64.U(16.W),
          Mux(curOpcode === CpOpcode.DRAW.U, 128.U(16.W),
            Mux(curOpcode === CpOpcode.COPY.U || curOpcode === CpOpcode.FILL.U,
              64.U(16.W), 0.U(16.W))))
        curPayload := Mux(curOpcode === CpOpcode.NOP.U, 0.U(64.W),
          Cat(pkw(1), pkw(0)))
        pktPacketCnt := pktPacketCnt + 1.U
        pktPayloadCnt := pktPayloadCnt + pktCountReg
        stateNextRaw := sDecode
      }
    }

    is(sDecode) {
      val skipping = condActive(curCtx) && condSkip(curCtx)
      val eng = io.rings(curCtx).engine
      val engineMismatch =
        (eng === CpEngine.Graphics.U && curOpcode === CpOpcode.DISPATCH.U) ||
        (eng === CpEngine.Compute.U &&
          (curOpcode === CpOpcode.DRAW.U ||
           curOpcode === CpOpcode.QUERY_BEGIN.U ||
           curOpcode === CpOpcode.QUERY_END.U))
      when(engineMismatch) {
        fail(CpFault.WrongEngine)
      }.otherwise {
      when(curOpcode === CpOpcode.COND_BEGIN.U) {
        when(curSize =/= 0.U || curFlags(15, 3) =/= 0.U) {
          fail(CpFault.BadCommand)
        }.elsewhen(condActive(curCtx)) {
          fail(CpFault.BadCommand)
        }.elsewhen(!fitsAddr(curPayload) || curPayload(1, 0) =/= 0.U) {
          faultFromCondAddr := true.B
          fail(CpFault.CondAddr)
        }.elsewhen(io.rings(curCtx).ptEnable) {
          condInverted(curCtx) := curFlags(2)
          xPurpose := 5.U
          xVaddr := curPayload(c.addrBits - 1, 0)
          stateNextRaw := sXlateReq
        }.otherwise {
          condInverted(curCtx) := curFlags(2)
          stateNextRaw := sCondRead
        }
      }.elsewhen(curOpcode === CpOpcode.COND_END.U) {
        when(curSize =/= 0.U || curFlags(15, 2) =/= 0.U) {
          fail(CpFault.BadCommand)
        }.otherwise {
          // Idempotent like QUERY_END: the simulator maps each Vulkan
          // conditional boundary to a separate CP invocation.
          condActive(curCtx) := false.B
          condSkip(curCtx) := false.B
          stateNextRaw := sRetire
        }
      }.elsewhen(curOpcode === CpOpcode.NOP.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .otherwise { stateNextRaw := sRetire }
      }.elsewhen(curOpcode === CpOpcode.DISPATCH.U) {
        when(curSize =/= 64.U || curPayload(4, 0) =/= 0.U || !fitsAddr(curPayload)) {
          fail(CpFault.BadDescriptor)
        }.elsewhen(skipping) {
          // Conditional skip: no descriptor fetch, launch or completion work;
          // the head and any fence-after/IRQ flags still retire normally.
          stateNextRaw := sRetire
        }.otherwise {
          descAddr := curPayload(c.addrBits - 1, 0)
          descChunks := 2.U
          chunkIdx := 0.U
          stateNextRaw := sDescRead
        }
      }.elsewhen(curOpcode === CpOpcode.DRAW.U) {
        when(curSize =/= 128.U || curPayload(4, 0) =/= 0.U || !fitsAddr(curPayload)) {
          fail(CpFault.BadDescriptor)
        }.elsewhen(skipping) {
          // Skipped DRAW still retires through the normal DRAW fence path.
          stateNextRaw := sFence
        }.otherwise {
          descAddr := curPayload(c.addrBits - 1, 0)
          descChunks := 4.U
          chunkIdx := 0.U
          stateNextRaw := sDescRead
        }
      }.elsewhen(curOpcode === CpOpcode.FENCE.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .otherwise { stateNextRaw := sFence }
      }.elsewhen(curOpcode === CpOpcode.WAIT.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .elsewhen(fenceAckReg(curCtx) >= curPayload) { stateNextRaw := sRetire }
        .otherwise { stateNextRaw := sWaitCmd }
      }.elsewhen(curOpcode === CpOpcode.TIMESTAMP.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .elsewhen(!fitsAddr(curPayload) || curPayload(2, 0) =/= 0.U) {
          fail(CpFault.BadDescriptor)
        }.otherwise { stateNextRaw := sTimestamp }
      }.elsewhen(curOpcode === CpOpcode.QUERY_BEGIN.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .elsewhen(!fitsAddr(curPayload) || curPayload(2, 0) =/= 0.U) {
          fail(CpFault.BadDescriptor)
        }.elsewhen(queryActive(curCtx)) {
          fail(CpFault.BadCommand)
        }.elsewhen(io.rings(curCtx).ptEnable) {
          xPurpose := 4.U
          xVaddr := curPayload(c.addrBits - 1, 0)
          stateNextRaw := sXlateReq
        }.otherwise { stateNextRaw := sQueryZero }
      }.elsewhen(curOpcode === CpOpcode.QUERY_END.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .elsewhen(!fitsAddr(curPayload) || curPayload(2, 0) =/= 0.U) {
          fail(CpFault.BadDescriptor)
        }.otherwise {
          // Idempotent end: the simulator executes each Vulkan query boundary
          // as its own CP invocation (registers reset between invocations), so
          // the meaningful active-range lifetime on the host-dispatch path is
          // carried by device memory plus the per-job query address.
          queryActive(curCtx) := false.B
          queryAddr(curCtx) := 0.U
          stateNextRaw := sRetire
        }
      }.elsewhen(curOpcode === CpOpcode.WAIT_OTHER.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .elsewhen(otherMaxAck(curCtx) >= curPayload) { stateNextRaw := sRetire }
        .otherwise {
          // Yield the shared execution resource to the opposite engine class
          // without advancing this context's head; the context re-fetches
          // WAIT_OTHER after the target fence is acknowledged.
          waitOtherActive(curCtx) := true.B
          waitOtherSeq(curCtx) := curPayload
          waitOtherCycles(curCtx) := 0.U
          stateNextRaw := sIdle
        }
      }.elsewhen(curOpcode === CpOpcode.WRITE_REG.U) {
        when(curSize =/= 0.U) { fail(CpFault.BadCommand) }
        .otherwise {
          when(curPayload(63, 32) < 8.U) {
            scratchReg(curCtx)(curPayload(34, 32)) := curPayload(31, 0)
          }
          stateNextRaw := sRetire
        }
      }.elsewhen(curOpcode === CpOpcode.COPY.U ||
                 curOpcode === CpOpcode.FILL.U) {
        when(curSize =/= CopyEngine.DescriptorBytes.U ||
             !fitsAddr(curPayload) ||
             curPayload(CopyEngine.DescriptorAlignBits - 1, 0) =/= 0.U) {
          failCopy(CpFault.CopyBadDesc, curPayload, 1.U)
        }.otherwise {
          descAddr := curPayload(c.addrBits - 1, 0)
          descChunks := CopyEngine.DescriptorChunks.U
          chunkIdx := 0.U
          stateNextRaw := sDescRead
        }
      }.otherwise {
        // Unknown opcodes are rejected loudly; COPY/FILL are handled above.
        fail(CpFault.BadCommand)
      }
      }
    }

    is(sDescRead) {
      when(io.rings(curCtx).ptEnable) {
        xPurpose := 1.U
        xVaddr := descChunkAddr
        stateNextRaw := sXlateReq
      }.otherwise {
        memReqValid := true.B
        memReqAddr := descLineAddr
        when(io.mem.req.ready) { stateNextRaw := sDescWait }
      }
    }

    is(sDescMem) {
      memReqValid := true.B
      memReqAddr := Cat(xPaddr(c.addrBits - 1, 6), 0.U(6.W))
      when(io.mem.req.ready) { stateNextRaw := sDescWait }
    }

    is(sDescWait) {
      when(io.mem.resp.valid) {
        val half = Mux(descChunkAddr(5),
                       io.mem.resp.bits.data(511, 256),
                       io.mem.resp.bits.data(255, 0))
        for (i <- 0 until 8) {
          val widx = ((chunkIdx << 3) + i.U)(4, 0)
          descWords(widx) := half(32 * i + 31, 32 * i)
        }
        when(chunkIdx + 1.U === descChunks) {
          stateNextRaw := Mux(listFetching, sListDecode, sDescDecode)
        }.otherwise {
          chunkIdx := chunkIdx + 1.U
          stateNextRaw := sDescRead
        }
      }
    }

    is(sDescDecode) {
      when(curOpcode === CpOpcode.DISPATCH.U) {
        val code64 = u64(0)
        val const64 = u64(4)
        val gx = word(8)
        val gy = word(9)
        val gz = word(10)
        val bx = word(11)
        val by = word(12)
        val bz = word(13)
        // Descriptor grid/block dimensions are 3-D: each grid axis is
        // 1..65535 and the total product fits a 32-bit workgroup index; each
        // block axis is 1..128 and the product is 1..128 threads. Non-zero
        // reserved flags are rejected loudly (descriptor version 0 only).
        val gridTotal = Wire(UInt(48.W))
        gridTotal := gx(15, 0) * gy(15, 0) * gz(15, 0)
        val blockTotal = Wire(UInt(32.W))
        blockTotal := bx(9, 0) * by(9, 0) * bz(9, 0)
        val ok = fitsCode(code64) && fitsAddr(const64) &&
                 gx >= 1.U && gx <= 65535.U &&
                 gy >= 1.U && gy <= 65535.U &&
                 gz >= 1.U && gz <= 65535.U &&
                 gridTotal <= "hFFFFFFFF".U &&
                 bx >= 1.U && bx <= 128.U &&
                 by >= 1.U && by <= 128.U &&
                 bz >= 1.U && bz <= 128.U &&
                 blockTotal > 0.U && blockTotal <= 128.U &&
                 word(15) === 0.U
        when(!ok) {
          fail(CpFault.BadDescriptor)
        }.otherwise {
          reqReg.kind := DrawKind.Dispatch
          reqReg.resume := false.B
          reqReg.startIdx := 0.U
          reqReg.startPhase := 0.U
          reqReg.startLaunchCount := 0.U
          reqReg.startFragCount := 0.U
          reqReg.startCkpt := false.B
          reqReg.codeAddr := code64(31, 0)
          reqReg.constAddr := const64(c.addrBits - 1, 0)
          reqReg.entryPc := word(3)
          reqReg.gridDim := gridTotal(15, 0)
          reqReg.blockDim := blockTotal(9, 0)
          reqReg.gridX := gx(15, 0)
          reqReg.gridY := gy(15, 0)
          reqReg.gridZ := gz(15, 0)
          reqReg.blockX := bx(9, 0)
          reqReg.blockY := by(9, 0)
          reqReg.blockZ := bz(9, 0)
          reqReg.wgCount := gridTotal(31, 0)
          reqReg.vertexBase := 0.U
          reqReg.triCount := 0.U
          reqReg.fragBase := 0.U
          reqReg.countAddr := 0.U
          reqReg.widthIn := 0.U
          reqReg.heightIn := 0.U
          reqReg.fsCodeAddr := 0.U
          reqReg.fsConstAddr := 0.U
          reqReg.fsEntryPc := 0.U
          reqReg.flags := 0.U
          reqReg.queryAddr := 0.U
          reqReg.colorBase := 0.U
          reqReg.depthBase := 0.U
          reqReg.ropDepthEnable := false.B
          reqReg.ropDepthWrite := false.B
          reqReg.ropDepthFunc := 0.U
          reqReg.ropBlendMode := 0.U
          reqReg.ropWriteMask := 0.U
          stateNextRaw := sExecReq
        }
      }.elsewhen(curOpcode === CpOpcode.DRAW.U) {
        val vsCode64 = u64(0)
        val vsConst64 = u64(2)
        val vsGx = word(4)
        val vsGy = word(5)
        val vsGz = word(6)
        val vsBx = word(7)
        val vsBy = word(8)
        val vsBz = word(9)
        val vsGridTotal = Wire(UInt(48.W))
        vsGridTotal := vsGx(15, 0) * vsGy(15, 0) * vsGz(15, 0)
        val vsBlockTotal = Wire(UInt(32.W))
        vsBlockTotal := vsBx(9, 0) * vsBy(9, 0) * vsBz(9, 0)
        val vertexBase64 = u64(12)
        val fragBase64 = u64(14)
        val fbBase64 = u64(16)
        val depthBase64 = u64(18)
        val countAddr64 = u64(20)
        val fsCode64 = u64(22)
        val fsConst64 = u64(24)
        val fsEntry = word(26)
        val drawFlags = word(27)
        val width = word(28)
        val height = word(29)
        val depthEnable = drawFlags(0)
        val depthWrite = drawFlags(1)
        val depthFunc = drawFlags(3, 2)
        val blendMode = drawFlags(5, 4)
        val writeMask = drawFlags(9, 6)
        val ok = fitsCode(vsCode64) && fitsAddr(vsConst64) &&
                 fitsCode(fsCode64) && fitsAddr(fsConst64) &&
                 fitsAddr(vertexBase64) && fitsAddr(fragBase64) &&
                 fitsAddr(fbBase64) && fitsAddr(depthBase64) &&
                 fitsAddr(countAddr64) &&
                 vertexBase64(5, 0) === 0.U && fragBase64(5, 0) === 0.U &&
                 countAddr64(3, 0) === 0.U &&
                 fbBase64(1, 0) === 0.U &&
                 (!depthEnable || depthBase64(1, 0) === 0.U) &&
                 vsGx >= 1.U && vsGx <= 65535.U &&
                 vsGy >= 1.U && vsGy <= 65535.U &&
                 vsGz >= 1.U && vsGz <= 65535.U &&
                 vsGridTotal <= "hFFFFFFFF".U &&
                 vsBx >= 1.U && vsBx <= 128.U &&
                 vsBy >= 1.U && vsBy <= 128.U &&
                 vsBz >= 1.U && vsBz <= 128.U &&
                 vsBlockTotal > 0.U && vsBlockTotal <= 128.U &&
                 width >= 1.U && width <= 4096.U &&
                 height >= 1.U && height <= 4096.U
        when(!ok) {
          fail(CpFault.BadDescriptor)
        }.otherwise {
          reqReg.kind := DrawKind.Draw
          reqReg.resume := false.B
          reqReg.startIdx := 0.U
          reqReg.startPhase := 0.U
          reqReg.startLaunchCount := 0.U
          reqReg.startFragCount := 0.U
          reqReg.startCkpt := false.B
          reqReg.codeAddr := vsCode64(31, 0)
          reqReg.constAddr := vsConst64(c.addrBits - 1, 0)
          reqReg.entryPc := 0.U // the DRAW ABI fixes the VS entry PC at zero
          reqReg.gridDim := vsGridTotal(15, 0)
          reqReg.blockDim := vsBlockTotal(9, 0)
          reqReg.gridX := vsGx(15, 0)
          reqReg.gridY := vsGy(15, 0)
          reqReg.gridZ := vsGz(15, 0)
          reqReg.blockX := vsBx(9, 0)
          reqReg.blockY := vsBy(9, 0)
          reqReg.blockZ := vsBz(9, 0)
          reqReg.wgCount := vsGridTotal(31, 0)
          reqReg.vertexBase := vertexBase64(c.addrBits - 1, 0)
          reqReg.triCount := word(11)
          reqReg.fragBase := fragBase64(c.addrBits - 1, 0)
          reqReg.countAddr := countAddr64(c.addrBits - 1, 0)
          reqReg.widthIn := width(15, 0)
          reqReg.heightIn := height(15, 0)
          reqReg.fsCodeAddr := fsCode64(31, 0)
          reqReg.fsConstAddr := fsConst64(c.addrBits - 1, 0)
          reqReg.fsEntryPc := fsEntry
          reqReg.flags := drawFlags
          reqReg.queryAddr := Mux(queryActive(curCtx), queryAddr(curCtx), 0.U)
          reqReg.colorBase := fbBase64(c.addrBits - 1, 0)
          reqReg.depthBase := depthBase64(c.addrBits - 1, 0)
          reqReg.ropDepthEnable := depthEnable
          reqReg.ropDepthWrite := depthWrite
          reqReg.ropDepthFunc := depthFunc
          reqReg.ropBlendMode := blendMode
          reqReg.ropWriteMask := writeMask
          stateNextRaw := sExecReq
        }
      }.elsewhen(curOpcode === CpOpcode.COPY.U ||
                 curOpcode === CpOpcode.FILL.U) {
        val isFill = curOpcode === CpOpcode.FILL.U
        val src64 = u64(0)
        val dst64 = u64(2)
        val len = word(4)
        val pattern = word(5)
        val mode = word(6)
        val listCount = word(7)
        val listAddr64 = u64(8)
        val modeList = mode(CopyEngine.ModeListBit)
        val modeBad = Mux(isFill,
          mode(31, 2) =/= 0.U || (modeList && mode(0)),
          mode(0) || mode(31, 3) =/= 0.U ||
            (modeList && mode(CopyEngine.ModeRejectOverlapBit)))
        val listTailZero =
          (CopyEngine.DescriptorListReservedStartWord until CopyEngine.DescriptorWords)
            .map(i => word(i) === 0.U).reduce(_ && _)
        val nonListReservedZero =
          (CopyEngine.DescriptorReservedStartWord until CopyEngine.DescriptorWords)
            .map(i => word(i) === 0.U).reduce(_ && _)
        val listFieldsOk = src64 === 0.U && dst64 === 0.U && len === 0.U &&
          pattern === 0.U && listTailZero
        val addrLimit = (BigInt(1) << c.addrBits).U((c.addrBits + 1).W)
        val listEnd = listAddr64(c.addrBits - 1, 0).pad(c.addrBits + 1) +
          (listCount << 6).pad(c.addrBits + 1)
        val listAddrOk = fitsAddr(listAddr64) &&
          listAddr64(CopyEngine.DescriptorAlignBits - 1, 0) === 0.U &&
          listCount >= 1.U && listCount <= CopyEngine.MaxListEntries.U &&
          listEnd <= addrLimit
        val fieldBad = Mux(modeList,
          modeBad || !listFieldsOk || !listAddrOk,
          modeBad || !nonListReservedZero ||
            Mux(isFill, src64 =/= 0.U, pattern =/= 0.U))
        val srcOk = fitsAddr(src64)
        val dstOk = fitsAddr(dst64)
        val lenOk = len <= CopyEngine.MaxBytes.U
        val srcEnd = src64(c.addrBits - 1, 0).pad(c.addrBits + 1) +
          len.pad(c.addrBits + 1)
        val dstEnd = dst64(c.addrBits - 1, 0).pad(c.addrBits + 1) +
          len.pad(c.addrBits + 1)
        val rangeOk = srcEnd <= addrLimit && dstEnd <= addrLimit
        val overlap = len =/= 0.U &&
          src64(c.addrBits - 1, 0).pad(c.addrBits + 1) < dstEnd &&
          dst64(c.addrBits - 1, 0).pad(c.addrBits + 1) < srcEnd
        val rejectOverlap = !isFill && mode(CopyEngine.ModeRejectOverlapBit)
        val entryOverlapFault = rejectOverlap && overlap
        val backward = !isFill && overlap &&
          dst64(c.addrBits - 1, 0) > src64(c.addrBits - 1, 0)
        copyListCmd := modeList
        when(modeList) {
          when(modeBad || !listFieldsOk || !listAddrOk) {
            copyListLastCount := listCount
            copyListLastHead := 0.U
            copyListLastTail := 0.U
            copyListLastState := 4.U
            copyListLastIndex := 0.U
            copyListLastFaultCode := CpFault.CopyBadDesc.U(8.W)
            copyListLastBytes := 0.U
            failCopy(CpFault.CopyBadDesc, descAddr.pad(64), 1.U)
          }.otherwise {
            copyMainSrc := 0.U
            copyMainDst := 0.U
            copyMainPattern := 0.U
            copyMainMode := mode
            listFetching := true.B
            listActive := false.B
            listIsFill := isFill
            listCountReg := listCount(7, 0)
            listAddr := listAddr64(c.addrBits - 1, 0)
            listIdx := 0.U
            listTotalLen := 0.U
            copyListLastCount := listCount
            copyListLastHead := 0.U
            copyListLastTail := 0.U
            copyListLastState := 1.U
            copyListLastIndex := 0.U
            copyListLastFaultCode := 0.U
            copyListLastBytes := 0.U
            descAddr := listAddr64(c.addrBits - 1, 0)
            descChunks := 2.U
            chunkIdx := 0.U
            stateNextRaw := sDescRead
          }
        }.otherwise {
          when(fieldBad) {
            failCopy(CpFault.CopyBadDesc, descAddr.pad(64), 1.U)
          }.elsewhen(!srcOk) {
            failCopy(CpFault.CopyBadArg, src64, 1.U)
          }.elsewhen(!dstOk) {
            failCopy(CpFault.CopyBadArg, dst64, 2.U)
          }.elsewhen(!lenOk || !rangeOk) {
            val badAddr = Mux(rangeOk, descAddr.pad(64),
              Mux(srcEnd > addrLimit, src64, dst64))
            val badAccess = Mux(!rangeOk && !(srcEnd > addrLimit), 2.U, 1.U)
            failCopy(CpFault.CopyBadArg, badAddr, badAccess)
          }.elsewhen(entryOverlapFault) {
            failCopy(CpFault.CopyOverlap, dst64, 2.U)
          }.otherwise {
            copyMainSrc := src64(c.addrBits - 1, 0)
            copyMainDst := dst64(c.addrBits - 1, 0)
            copyMainPattern := pattern
            copyMainMode := mode
            copyReqReg.isFill := isFill
            copyReqReg.src := src64(c.addrBits - 1, 0)
            copyReqReg.dst := dst64(c.addrBits - 1, 0)
            copyReqReg.size := len
            copyReqReg.pattern := pattern
            copyReqReg.byteFill := isFill && mode(CopyEngine.ModeByteFillBit)
            copyReqReg.backward := backward
            stateNextRaw := sCopyStart
          }
        }
      }.otherwise {
        fail(CpFault.BadCommand)
      }
    }

    // A5c scatter-gather list entry validation: all entries are fetched and
    // validated before the first entry executes (all-or-nothing validation),
    // then entries execute in order with stop-at-fault on CP-VM/engine faults.
    is(sListDecode) {
      val isFill = listIsFill
      val esrc64 = u64(0)
      val edst64 = u64(2)
      val elen = word(4)
      val epat = word(5)
      val emode = word(6)
      val entryAddr = descAddr
      val reservedZero =
        (CopyEngine.DescriptorReservedStartWord until CopyEngine.DescriptorWords)
          .map(i => word(i) === 0.U).reduce(_ && _)
      val emodeBad = Mux(isFill,
        emode(31, 1) =/= 0.U,
        emode(1, 0) =/= 0.U || emode(31, 3) =/= 0.U)
      val fieldBad = emodeBad || !reservedZero ||
        Mux(isFill, esrc64 =/= 0.U, epat =/= 0.U)
      val esrcOk = fitsAddr(esrc64)
      val edstOk = fitsAddr(edst64)
      val elenOk = elen <= CopyEngine.MaxBytes.U
      val addrLimit = (BigInt(1) << c.addrBits).U((c.addrBits + 1).W)
      val esrcEnd = esrc64(c.addrBits - 1, 0).pad(c.addrBits + 1) +
        elen.pad(c.addrBits + 1)
      val edstEnd = edst64(c.addrBits - 1, 0).pad(c.addrBits + 1) +
        elen.pad(c.addrBits + 1)
      val rangeOk = esrcEnd <= addrLimit && edstEnd <= addrLimit
      val totalSum = listTotalLen.pad(33) + elen.pad(33)
      val totalOk = totalSum <= CopyEngine.MaxBytes.U(33.W)
      val esrc = esrc64(c.addrBits - 1, 0)
      val edst = edst64(c.addrBits - 1, 0)
      val eOverlap = elen =/= 0.U &&
        esrc.pad(c.addrBits + 1) < edstEnd &&
        edst.pad(c.addrBits + 1) < esrcEnd
      val strict = !isFill && emode(CopyEngine.ModeRejectOverlapBit)
      val prevOverlap = (0 until CopyEngine.MaxListEntries).map { j =>
        val pDst = listDst(j).pad(c.addrBits + 1)
        val pEnd = pDst + listLen(j).pad(c.addrBits + 1)
        val active = j.U(8.W) < listIdx && elen =/= 0.U &&
          listLen(j) =/= 0.U
        active && edst.pad(c.addrBits + 1) < pEnd && pDst < edstEnd
      }.reduce(_ || _)
      val backward = !isFill && eOverlap && edst > esrc
      val eByteFill = isFill && emode(CopyEngine.ModeByteFillBit)
      val lastEntry = listIdx + 1.U === listCountReg
      when(fieldBad) {
        failCopy(CpFault.CopyBadDesc, entryAddr.pad(64), 1.U)
      }.elsewhen(!esrcOk) {
        failCopy(CpFault.CopyBadArg, esrc64, 1.U)
      }.elsewhen(!edstOk) {
        failCopy(CpFault.CopyBadArg, edst64, 2.U)
      }.elsewhen(!elenOk || !rangeOk || !totalOk) {
        val badAddr = Mux(!rangeOk,
          Mux(esrcEnd > addrLimit, esrc64, edst64),
          entryAddr.pad(64))
        val badAccess = Mux(!rangeOk,
          Mux(!(esrcEnd > addrLimit), 2.U, 1.U), 1.U)
        failCopy(CpFault.CopyBadArg, badAddr, badAccess)
      }.elsewhen(prevOverlap) {
        failCopy(CpFault.CopyOverlap, edst64, 2.U)
      }.elsewhen(strict && eOverlap) {
        failCopy(CpFault.CopyOverlap, edst64, 2.U)
      }.otherwise {
        listSrc(listIdx(3, 0)) := esrc
        listDst(listIdx(3, 0)) := edst
        listLen(listIdx(3, 0)) := elen
        listPattern(listIdx(3, 0)) := epat
        listByteFill(listIdx(3, 0)) := eByteFill
        listBackward(listIdx(3, 0)) := backward
        listTotalLen := listTotalLen + elen
        copyListLastTail := copyListLastTail + 1.U
        when(lastEntry) {
          listFetching := false.B
          listActive := true.B
          listExecIdx := 0.U
          copyListLastState := 2.U
          copyListLastIndex := 0.U
          copyListLastHead := 0.U
          copyListLastBytes := 0.U
          copyListLastFaultCode := 0.U
          copyReqReg.isFill := isFill
          copyReqReg.src := Mux(listIdx === 0.U, esrc, listSrc(0))
          copyReqReg.dst := Mux(listIdx === 0.U, edst, listDst(0))
          copyReqReg.size := Mux(listIdx === 0.U, elen, listLen(0))
          copyReqReg.pattern := Mux(listIdx === 0.U, epat, listPattern(0))
          copyReqReg.byteFill :=
            Mux(listIdx === 0.U, eByteFill, listByteFill(0))
          copyReqReg.backward :=
            Mux(listIdx === 0.U, backward, listBackward(0))
          stateNextRaw := sCopyStart
        }.otherwise {
          val nextIdx = listIdx + 1.U
          listIdx := nextIdx
          descAddr := (listAddr +
            ((nextIdx << 6).pad(c.addrBits)))(c.addrBits - 1, 0)
          descChunks := 2.U
          chunkIdx := 0.U
          stateNextRaw := sDescRead
        }
      }
    }

    is(sExecReq) {
      when(engReqReady) {
        // A resumed command leaves the saved cursor behind only once the
        // engine has accepted it. The head still names the DISPATCH command.
        when(engReqResume) {
          svValid(curCtx) := false.B
          svMid(curCtx) := false.B
          prePaused(curCtx) := false.B
          preResumed(curCtx) := true.B
        }
        stateNextRaw := sExecWait
      }
    }

    is(sExecWait) {
      when(io.overlapEnable && !useCmpEng &&
           curOpcode === CpOpcode.DRAW.U && engine.io.fixed &&
           engine.io.busy && !parkActive &&
           !io.rings(curCtx).preempt && !io.rings(curCtx).reset &&
           !overlapHazardNow) {
        // A5d.2: the graphics engine has left the CU launch phases and is
        // running raster/early-Z/ROP on its own. Park this DRAW context, let
        // the CP return to idle and schedule an independent compute-class
        // context on the second engine. The graphics head/fence stay intact
        // until sParkFinish retires the command after completion.
        parkActive := true.B
        parkReady := false.B
        parkCtx := curCtx
        parkOpcode := curOpcode
        parkFlags := curFlags
        parkSize := curSize
        parkPayload := curPayload
        parkPktLen := pktLenReg(curCtx)
        parkFault := false.B
        parkFaultCode := 0.U
        parkFaultPc := 0.U
        parkFaultLane := 0.U
        parkFaultWarp := 0.U
        parkFaultAddr := 0.U
        parkFaultAccess := 0.U
        ovParks := ovParks + 1.U
        ovLastParkCtx := curCtx.pad(8)
        ovLastParkOpcode := curOpcode
        ckptReqReg := false.B
        ckptReqActive := false.B
        stateNextRaw := sIdle
      }.elsewhen(engGfxBoundary && io.rings(curCtx).preempt &&
                 curOpcode === CpOpcode.DRAW.U) {
        // G7.4c scoped mid-DRAW checkpoint at the vertex/raster/early-Z to
        // fragment stage boundary. Latch the descriptor and fragment-stage
        // cursor, report status bit5, and abort only the engine; the ring head
        // remains at the DRAW so clearing preempt resumes pFs.
        ckptReqReg := false.B
        ckptReqActive := false.B
        svValid(curCtx) := true.B
        svReq(curCtx) := reqReg
        svIdx(curCtx) := engCursorIdx
        svPhase(curCtx) := engCursorPhase
        svLaunchCount(curCtx) := engCursorLaunchCount
        svFrag(curCtx) := engCursorFragCount
        svOpcode(curCtx) := curOpcode
        svMid(curCtx) := false.B
        prePaused(curCtx) := true.B
        preDeferred(curCtx) := false.B
        preUnsupported(curCtx) := false.B
        preMidWg(curCtx) := false.B
        preGfxCkpt(curCtx) := true.B
        when(preSeen(curCtx)) {
          preCycles(curCtx) := (io.clockCount - preSeenCycle(curCtx))(31, 0)
        }
        preemptAbort := true.B
        stateNextRaw := sIdle
      }.elsewhen(engDone) {
        ckptReqReg := false.B
        ckptReqActive := false.B
        when(engFault) {
          faultFromEngine := true.B
          fail(engFaultCode)
        }.elsewhen(curOpcode === CpOpcode.DRAW.U) {
          stateNextRaw := sFence
        }.otherwise {
          stateNextRaw := sRetire
        }
        // A request that could not stop the grid mid-command is reported and
        // takes effect at the command boundary (the existing `runnable`
        // behavior of a preempted context). This is the loud "deferred" path.
        when(io.rings(curCtx).preempt) {
          when(curOpcode === CpOpcode.DISPATCH.U) {
            preDeferred(curCtx) := true.B
          }.otherwise {
            preDeferred(curCtx) := true.B
            when(curOpcode === CpOpcode.DRAW.U) {
              preUnsupported(curCtx) := true.B
            }
          }
          when(preSeen(curCtx)) {
            preCycles(curCtx) :=
              (io.clockCount - preSeenCycle(curCtx))(31, 0)
          }
        }
      }.elsewhen(ckptReqActive && io.ckptDone) {
        // A2f mid-workgroup checkpoint result from the active CU. On accept
        // the CU is quiesced and halted with its full SIMT state spilled;
        // save the in-flight WG index and mark the resume as a checkpoint
        // restore. On rejection the CU kept executing unchanged, so fall back
        // to the normal WG-boundary path (the top latches precise evidence in
        // the A2F window).
        ckptReqReg := false.B
        ckptReqActive := false.B
        when(io.ckptAccept) {
          svValid(curCtx) := true.B
          svReq(curCtx) := reqReg
          svIdx(curCtx) := Mux(engCursorIdx =/= 0.U,
            engCursorIdx - 1.U, 0.U)
          svPhase(curCtx) := engCursorPhase
          svLaunchCount(curCtx) := engCursorLaunchCount
          svFrag(curCtx) := engCursorFragCount
          svOpcode(curCtx) := curOpcode
          svMid(curCtx) := true.B
          prePaused(curCtx) := true.B
          preDeferred(curCtx) := false.B
          preUnsupported(curCtx) := false.B
          preMidWg(curCtx) := true.B
          when(preSeen(curCtx)) {
            preCycles(curCtx) := (io.clockCount - preSeenCycle(curCtx))(31, 0)
          }
          preemptAbort := true.B
          stateNextRaw := sIdle
        }.otherwise {
          ckptRejected(curCtx) := true.B
        }
      }.elsewhen(engBoundary && io.rings(curCtx).preempt &&
                 curOpcode === CpOpcode.DISPATCH.U) {
        // G7.7: the current workgroup has retired and at least one more is
        // pending. Save the decoded descriptor and the next-WG cursor, then
        // abort only the engine state (nothing in the CU is partial: WgDone
        // already drained the workgroup). The ring head stays at the DISPATCH
        // command and the context leaves the runnable set while `preempt` is
        // held; clearing it resumes from `svIdx`.
        ckptReqReg := false.B
        ckptReqActive := false.B
        svValid(curCtx) := true.B
        svReq(curCtx) := reqReg
        svIdx(curCtx) := engCursorIdx
        svPhase(curCtx) := engCursorPhase
        svLaunchCount(curCtx) := engCursorLaunchCount
        svFrag(curCtx) := engCursorFragCount
        svOpcode(curCtx) := curOpcode
        svMid(curCtx) := false.B
        prePaused(curCtx) := true.B
        preDeferred(curCtx) := false.B
        preUnsupported(curCtx) := false.B
        preMidWg(curCtx) := false.B
        when(preSeen(curCtx)) {
          preCycles(curCtx) := (io.clockCount - preSeenCycle(curCtx))(31, 0)
        }
        preemptAbort := true.B
        stateNextRaw := sIdle
      }.elsewhen(io.rings(curCtx).preempt && curOpcode === CpOpcode.DISPATCH.U &&
                 io.rings(curCtx).ckptEnable && !ckptReqActive &&
                 !ckptRejected(curCtx) && !engBoundary &&
                 !engDone && engBusy &&
                 engCursorIdx =/= 0.U) {
        // A2f opt-in profile: ask the active CU to quiesce at a safe
        // instruction boundary and spill the in-flight workgroup. The CU
        // answers with ckptDone/ckptAccept; nothing is aborted until accept.
        ckptReqReg := true.B
        ckptReqActive := true.B
      }
    }

    is(sFence) {
      val seq = Mux(curOpcode === CpOpcode.FENCE.U, curPayload, io.rings(curCtx).fenceSeq)
      fenceAckNext := Mux(seq > fenceAckReg(curCtx), seq, fenceAckReg(curCtx))
      irqSet := CpIrq.Fence.U(4.W)
      stateNextRaw := sRetire
    }

    is(sWaitCmd) {
      when(fenceAckReg(curCtx) >= curPayload) { stateNextRaw := sRetire }
    }

    is(sTimestamp) {
      val addr = curPayload(c.addrBits - 1, 0)
      when(io.rings(curCtx).ptEnable) {
        xPurpose := 2.U
        xVaddr := addr
        stateNextRaw := sXlateReq
      }.otherwise {
        // The memory port carries 64-byte lines: align the address down and
        // use the in-line byte offset for the strobes/data lane. Passing the
        // unaligned address made a timestamp at +8 within a line land at +16
        // in the backing store.
        val lineAddr = Cat(addr(c.addrBits - 1, 6), 0.U(6.W))
        val byteOff = Cat(addr(5, 3), 0.U(3.W))
        val dataShift = Cat(addr(5, 3), 0.U(6.W))
        memReqValid := true.B
        memReqWrite := true.B
        memReqAddr := lineAddr
        memReqData := (io.clockCount.pad(c.dataBits) << dataShift)(c.dataBits - 1, 0)
        memReqStrb := (0xFF.U((c.dataBits / 8).W) << byteOff)((c.dataBits / 8) - 1, 0)
        when(io.mem.req.ready) { stateNextRaw := sTimestampWait }
      }
    }

    is(sTimestampMem) {
      // The translated physical address keeps the page offset (and therefore
      // the 64-byte-line byte lane) of the original virtual TIMESTAMP target.
      val addr = curPayload(c.addrBits - 1, 0)
      val lineAddr = Cat(xPaddr(c.addrBits - 1, 6), 0.U(6.W))
      val byteOff = Cat(addr(5, 3), 0.U(3.W))
      val dataShift = Cat(addr(5, 3), 0.U(6.W))
      memReqValid := true.B
      memReqWrite := true.B
      memReqAddr := lineAddr
      memReqData := (io.clockCount.pad(c.dataBits) << dataShift)(c.dataBits - 1, 0)
      memReqStrb := (0xFF.U((c.dataBits / 8).W) << byteOff)((c.dataBits / 8) - 1, 0)
      when(io.mem.req.ready) { stateNextRaw := sTimestampWait }
    }

    is(sTimestampWait) {
      when(io.mem.resp.valid) { stateNextRaw := sRetire }
    }

    // G6.9b QUERY_BEGIN: zero the little-endian u64 result (8-byte strobe in
    // its 64-byte line) and arm the active query range for following DRAWs.
    is(sQueryZero) {
      val addr = curPayload(c.addrBits - 1, 0)
      val lineAddr = Cat(addr(c.addrBits - 1, 6), 0.U(6.W))
      val byteOff = Cat(addr(5, 3), 0.U(3.W))
      memReqValid := true.B
      memReqWrite := true.B
      memReqAddr := lineAddr
      memReqData := 0.U(c.dataBits.W)
      memReqStrb :=
        (0xFF.U((c.dataBits / 8).W) << byteOff)((c.dataBits / 8) - 1, 0)
      when(io.mem.req.ready) {
        queryActive(curCtx) := true.B
        queryAddr(curCtx) := addr
        stateNextRaw := sTimestampWait
      }
    }

    is(sQueryMem) {
      val addr = curPayload(c.addrBits - 1, 0)
      val lineAddr = Cat(xPaddr(c.addrBits - 1, 6), 0.U(6.W))
      val byteOff = Cat(addr(5, 3), 0.U(3.W))
      memReqValid := true.B
      memReqWrite := true.B
      memReqAddr := lineAddr
      memReqData := 0.U(c.dataBits.W)
      memReqStrb :=
        (0xFF.U((c.dataBits / 8).W) << byteOff)((c.dataBits / 8) - 1, 0)
      when(io.mem.req.ready) {
        queryActive(curCtx) := true.B
        // Keep the logical address for the ROP: when the graphics memory path
        // is translated it translates this VA through the same page table as
        // the CP zeroing above (ptEnable=0 leaves it physical).
        queryAddr(curCtx) := xVaddr
        stateNextRaw := sTimestampWait
      }
    }

    // G6.9c COND_BEGIN predicate fetch. The predicate is one 32-bit word in a
    // 64-byte line read through the CP memory master (or CP-VM translated
    // physical line); the word lane keeps the logical address offset.
    is(sCondRead) {
      val addr = curPayload(c.addrBits - 1, 0)
      val lineAddr = Cat(addr(c.addrBits - 1, 6), 0.U(6.W))
      memReqValid := true.B
      memReqAddr := lineAddr
      when(io.mem.req.ready) { stateNextRaw := sCondWait }
    }

    is(sCondMem) {
      val addr = curPayload(c.addrBits - 1, 0)
      val lineAddr = Cat(xPaddr(c.addrBits - 1, 6), 0.U(6.W))
      memReqValid := true.B
      memReqAddr := lineAddr
      when(io.mem.req.ready) { stateNextRaw := sCondWait }
    }

    is(sCondWait) {
      when(io.mem.resp.valid) {
        val addr = curPayload(c.addrBits - 1, 0)
        val wordShift = Cat(addr(5, 2), 0.U(5.W))
        val predicate = (io.mem.resp.bits.data >> wordShift)(31, 0)
        val nonzero = predicate =/= 0.U
        val run = nonzero ^ condInverted(curCtx)
        condActive(curCtx) := true.B
        condSkip(curCtx) := !run
        condPredicate(curCtx) := nonzero
        stateNextRaw := sRetire
      }
    }

    is(sRetire) {
      when(curIsCompute) { cmpRetiredCnt := cmpRetiredCnt + 1.U }
      .otherwise { gfxRetiredCnt := gfxRetiredCnt + 1.U }
      heads(curCtx) := heads(curCtx) +
        Mux(io.rings(curCtx).packetMode, pktLenReg(curCtx), 16.U)
      // The command has fully retired (including any resumed workgroups), so
      // its mid-grid save record is no longer resumable.
      svValid(curCtx) := false.B
      prePaused(curCtx) := false.B
      when(curFlags(0)) {
        fenceAckNext := Mux(io.rings(curCtx).fenceSeq > fenceAckReg(curCtx),
                            io.rings(curCtx).fenceSeq, fenceAckReg(curCtx))
      }
      irqSet := Mux(curFlags(0), CpIrq.Fence.U(4.W), 0.U(4.W)) |
                Mux(curFlags(1), CpIrq.Done.U(4.W), 0.U(4.W))
      stateNextRaw := sIdle
    }

    // A5b/A5c bounded COPY/FILL: one start cycle hands each validated entry
    // request to the engine, then wait for its done/fault pulse. List entries
    // chain through sCopyStart without re-counting or re-latching the command
    // start evidence; the memory line adapter below serves the engine.
    is(sCopyStart) {
      val firstEntry = !listActive || listExecIdx === 0.U
      when(firstEntry) {
        copyStartCycle := io.clockCount
        copyLastCtx := curCtx.pad(8)
        copyLastOpcode := curOpcode(7, 0)
        copyLastIsFill := copyReqReg.isFill
        copyLastSize := Mux(listActive, listTotalLen, copyReqReg.size)
        copyLastSrc := copyMainSrc
        copyLastDst := copyMainDst
        copyLastPattern := copyMainPattern
        copyLastMode := copyMainMode
        copyLastDoneSticky := false.B
        copyLastFaultSticky := false.B
        copyAccBytes := 0.U
        copyAccLinesRead := 0.U
        copyAccLinesWritten := 0.U
        copyCmds := copyCmds + 1.U
        when(listActive) { copyListCmds := copyListCmds + 1.U }
      }
      stateNextRaw := sCopyWait
    }

    is(sCopyWait) {
      when(copyEng.io.fault) {
        failCopy(
          Mux(curOpcode === CpOpcode.FILL.U, CpFault.CopyVmDst.U(8.W),
            Mux(copyEng.io.faultIsDst, CpFault.CopyVmDst.U(8.W),
              CpFault.CopyVmSrc.U(8.W))),
          copyEng.io.faultAddr.pad(64),
          Mux(copyEng.io.faultIsDst, 2.U, 1.U),
          copyEng.io.faultDetail)
      }.elsewhen(copyEng.io.done) {
        when(listActive && (listExecIdx + 1.U < listCountReg)) {
          val nextIdx = listExecIdx + 1.U
          listExecIdx := nextIdx
          copyListLastHead := nextIdx.pad(32)
          copyListLastIndex := nextIdx
          copyListLastBytes := copyListLastBytes + copyEng.io.bytesDone
          copyListLastState := 2.U
          copyReqReg.isFill := listIsFill
          copyReqReg.src := listSrc(nextIdx(3, 0))
          copyReqReg.dst := listDst(nextIdx(3, 0))
          copyReqReg.size := listLen(nextIdx(3, 0))
          copyReqReg.pattern := listPattern(nextIdx(3, 0))
          copyReqReg.byteFill := listByteFill(nextIdx(3, 0))
          copyReqReg.backward := listBackward(nextIdx(3, 0))
          stateNextRaw := sCopyStart
        }.otherwise {
          when(listActive) {
            copyListLastHead := listCountReg.pad(32)
            copyListLastTail := listCountReg.pad(32)
            copyListLastIndex :=
              Mux(listCountReg =/= 0.U, listCountReg - 1.U, 0.U)
            copyListLastState := 3.U
            copyListLastBytes := copyListLastBytes + copyEng.io.bytesDone
            copyListLastFaultCode := 0.U
          }
          stateNextRaw := sRetire
        }
      }
    }
  }

  // A5b COPY/FILL line adapter: accepts one engine line request while the CP
  // is in sCopyWait, translates it through the active context's CP-VM record
  // when ptEnable=1 (or passes the physical line address when ptEnable=0),
  // issues the CP memory-master line request, and returns data/fault to the
  // engine. The adapter is reset by abort (fault/reset/leaving copy state).
  switch(adState) {
    is(adIdle) {
      when(state === sCopyWait && copyEng.io.lineReq.valid &&
           !copyEng.io.abort) {
        adReq := copyEng.io.lineReq.bits
        when(io.rings(curCtx).ptEnable) {
          adState := adXlateReq
        }.otherwise {
          adPaddr := copyEng.io.lineReq.bits.addr
          adState := adMemReq
        }
      }
    }
    is(adXlateReq) {
      when(vmReqReady) { adState := adXlateWait }
    }
    is(adXlateWait) {
      when(vmRespValid) {
        when(vmRespFault) {
          adFaultCode := vmRespCode
          adState := adFaultResp
        }.otherwise {
          adPaddr := vmRespPaddr
          adState := adMemReq
        }
      }
    }
    is(adMemReq) {
      when(io.mem.req.ready) { adState := adMemWait }
    }
    is(adMemWait) {
      when(io.mem.resp.valid) {
        adRespData := io.mem.resp.bits.data
        adState := adResp
      }
    }
    is(adResp) {
      when(copyEng.io.lineResp.ready) { adState := adIdle }
    }
    is(adFaultResp) {
      when(copyEng.io.lineResp.ready) { adState := adIdle }
    }
  }
  when(copyEng.io.abort) { adState := adIdle }

  // Watchdog: a state that does not advance for timeoutCycles is a fault.
  // timedOut depends only on the raw transition, so no combinational loop is
  // created with the engine handshake.
  val timedOut = WireDefault(false.B)
  when(state =/= sIdle && stateNextRaw === state &&
       watchdog === (timeoutCycles - 1).U(32.W)) {
    timedOut := true.B
    fail(Mux(state === sWaitCmd,
             CpFault.WaitTimeout.U(8.W),
             CpFault.Timeout.U(8.W)))
  }

  // ------------------------------------------- per-context hang watchdog (G7.6)
  // The counter belongs to the context that owns the in-flight command, so a
  // ring that is merely enabled/idle never arms it. It is zeroed at command
  // start and whenever the CP returns to idle, i.e. at completion or abort.
  val cmdActive = state =/= sIdle
  val hangNow = WireDefault(false.B)
  for (i <- 0 until nCtx) {
    when(cmdActive && curCtx === i.U && io.rings(i).watchdog =/= 0.U &&
         hangCycleReg(i) >= io.rings(i).watchdog - 1.U) {
      hangNow := true.B
    }
  }
  // A per-context hang takes priority over the global per-state timeout: the
  // fault code and evidence are specifically about the wedged command.
  when(hangNow) { fail(CpFault.Hang.U(8.W)) }

  // --------------------------------------------- G7.7 preempt latency/status
  // Observe the request only while a command is live. The drain window starts
  // at the first cycle the request is seen and ends at the workgroup-boundary
  // pause (or the command boundary when a mid-command pause is impossible).
  for (i <- 0 until nCtx) {
    val req = io.rings(i).preempt
    when(req && !preReqPrev(i)) {
      // A fresh request clears the previous result evidence.
      preResumed(i) := false.B
      preDeferred(i) := false.B
      preUnsupported(i) := false.B
      preMidWg(i) := false.B
      preGfxCkpt(i) := false.B
      preCycles(i) := 0.U
      ckptRejected(i) := false.B
    }
    when(!req) { ckptRejected(i) := false.B }
    when(cmdActive && curCtx === i.U && req && !preSeen(i)) {
      preSeen(i) := true.B
      preSeenCycle(i) := io.clockCount
    }
    when(!req && !prePaused(i)) { preSeen(i) := false.B }
    preReqPrev(i) := req
  }

  val stateNext = WireDefault(stateNextRaw)
  // A fault is contained to its context: the CP returns to idle so the other
  // rings can run, and the faulted context is excluded by `runnable`.
  when(faultNow) { stateNext := sIdle }
  // A context reset of the active command aborts at a boundary without
  // advancing the head. A reset of another context is state-only.
  when(state =/= sIdle && io.rings(curCtx).reset) { stateNext := sIdle }
  // A5d.2 overlap hazard aborts the overlapping command streams and returns
  // the CP to idle; both offending contexts receive fault 0x5f below.
  when(overlapHazardNow) { stateNext := sIdle }

  // A5d.2 parked graphics completion latch and overlap cycle evidence. The
  // graphics engine keeps running autonomously through raster/early-Z/ROP;
  // once it pulses done/fault its result is latched for sParkFinish.
  when(parkActive && !parkReady && engine.io.done) {
    parkReady := true.B
    parkFault := engine.io.fault
    parkFaultCode := engine.io.faultCode
    parkFaultPc := engine.io.faultPc
    parkFaultLane := engine.io.faultLane
    parkFaultWarp := engine.io.faultWarp
    parkFaultAddr := engine.io.faultAddr
    parkFaultAccess := engine.io.faultAccess
  }
  when(parkActive) {
    ovParkCycles := ovParkCycles + 1.U
    when(engine.io.fixed) {
      ovGfxFixedCycles := ovGfxFixedCycles + 1.U
      when(engineC.io.busy) { ovOverlapCycles := ovOverlapCycles + 1.U }
    }
    when(engine.io.busy && engineC.io.busy) {
      ovBothBusyCycles := ovBothBusyCycles + 1.U
    }
  }
  when(state === sRetire && curIsCompute && parkActive) {
    ovBraidRetired := ovBraidRetired + 1.U
  }
  when(overlapHazardNow) { ovHazards := ovHazards + 1.U }

  state := stateNext
  when(state === sIdle || stateNext =/= state) {
    watchdog := 0.U
  }.otherwise {
    watchdog := watchdog + 1.U
  }

  // ------------------------------------------------- per-context fault/IRQ
  // `irqSet` belongs to the executing context; a fault belongs to `faultCtx`.
  for (i <- 0 until nCtx) {
    when(io.rings(i).irqClear) {
      irqStatusReg(i) := 0.U
    }.otherwise {
      irqStatusReg(i) := irqStatusReg(i) |
        Mux(curCtx === i.U, irqSet, 0.U(4.W)) |
        Mux(faultCtx === i.U && faultNow, CpIrq.Fault.U(4.W), 0.U(4.W))
    }
    when(io.rings(i).clearFault) {
      faultReg(i) := false.B
      faultCodeReg(i) := 0.U
      hangReg(i) := false.B
      hangHeadReg(i) := 0.U
      hangOpcodeReg(i) := 0.U
      evValidReg(i) := false.B
      evCtxIdReg(i) := 0.U
      evPcReg(i) := 0.U
      evLaneReg(i) := 0.U
      evWarpReg(i) := 0.U
      evAddrReg(i) := 0.U
      evAccessReg(i) := 0.U
      evOpcodeReg(i) := 0.U
      evMmuCodeReg(i) := 0.U
      evPktHeaderReg(i) := 0.U
      evPktOffReg(i) := 0.U
    }
  }

  // A5c list command-scoped fetch/execute flags clear at command retirement,
  // fault or active-context reset. (The list evidence registers persist.)
  when(faultNow || state === sRetire ||
       (state =/= sIdle && io.rings(curCtx).reset)) {
    listFetching := false.B
    listActive := false.B
  }

  // A5b COPY/FILL fault evidence and terminal counters. `faultAddrValue`/
  // `faultAccessValue` unify CP, engine and copy faults; copy translation
  // faults also update the CP-VM last-fault post-mortem record.
  val copyVmFaultNow = state === sCopyWait && copyEng.io.fault
  val copyFallbackAddr = Mux(state === sCopyWait,
    Mux(copyEng.io.faultIsDst, copyReqReg.dst.pad(64),
      copyReqReg.src.pad(64)), 0.U(64.W))
  val faultAddrValue = WireDefault(0.U(64.W))
  faultAddrValue := Mux(faultFromPark, parkFaultAddr,
    Mux(faultFromEngine, engFaultAddr,
      Mux(faultFromVm, vmVaddr64,
        Mux(faultFromCondAddr, curPayload,
          Mux(faultFromPkt, headerVA64,
            Mux(faultFromCopy, copyFaultAddr, copyFallbackAddr))))))
  val faultAccessValue = WireDefault(0.U(2.W))
  faultAccessValue := Mux(faultFromPark, parkFaultAccess,
    Mux(faultFromEngine, engFaultAccess,
      Mux(faultFromVm,
        Mux(xPurpose === 2.U || xPurpose === 4.U, 2.U, 1.U),
        Mux(faultFromCondAddr, 1.U,
          Mux(faultFromCopy, copyFaultAccess,
            Mux(state === sCopyWait,
              Mux(copyEng.io.faultIsDst, 2.U, 1.U), 0.U))))))
  val faultMmuCodeValue = WireDefault(0.U(8.W))
  faultMmuCodeValue := Mux(faultFromVm, faultVmCode,
    Mux(faultFromCopy, copyFaultDetail, 0.U))

  val copyEntryLive = state === sCopyWait &&
    (copyEng.io.done || copyEng.io.fault || faultNow)
  val copyListContinues = copyEntryLive && listActive && copyEng.io.done &&
    !copyEng.io.fault && !faultNow &&
    (listExecIdx + 1.U < listCountReg)
  val copyCmdTerm = copyEntryLive && !copyListContinues
  when(copyEntryLive && !io.rings(curCtx).reset) {
    when(copyReqReg.isFill) {
      copyBytesFilled := copyBytesFilled + copyEng.io.bytesDone
    }.otherwise {
      copyBytesCopied := copyBytesCopied + copyEng.io.bytesDone
    }
    copyLineReads := copyLineReads + copyEng.io.linesRead
    copyLineWrites := copyLineWrites + copyEng.io.linesWritten
    when(listActive && copyEng.io.done && !copyEng.io.fault && !faultNow) {
      copyListEntries := copyListEntries + 1.U
    }
    when(copyCmdTerm) {
      copyLastCycles := (io.clockCount - copyStartCycle)(31, 0)
      copyLastBytes := copyAccBytes + copyEng.io.bytesDone
      copyLastLinesRead := copyAccLinesRead + copyEng.io.linesRead
      copyLastLinesWritten := copyAccLinesWritten + copyEng.io.linesWritten
      when(faultNow || copyEng.io.fault) {
        copyLastDoneSticky := false.B
        copyLastFaultSticky := true.B
      }.otherwise {
        copyLastDoneSticky := true.B
        copyLastFaultSticky := false.B
      }
    }.otherwise {
      copyAccBytes := copyAccBytes + copyEng.io.bytesDone
      copyAccLinesRead := copyAccLinesRead + copyEng.io.linesRead
      copyAccLinesWritten := copyAccLinesWritten + copyEng.io.linesWritten
    }
  }

  when(faultNow) {
    faultReg(faultCtx) := true.B
    faultCodeReg(faultCtx) := faultCodeReq
    // A faulted command cannot be resumed; drop any mid-grid save record.
    svValid(faultCtx) := false.B
    svMid(faultCtx) := false.B
    prePaused(faultCtx) := false.B
    preMidWg(faultCtx) := false.B
    preGfxCkpt(faultCtx) := false.B
    ckptReqReg := false.B
    ckptReqActive := false.B
    evValidReg(faultCtx) := true.B
    evCtxIdReg(faultCtx) := faultCtx
    evPcReg(faultCtx) := Mux(faultFromPark, parkFaultPc,
      Mux(faultFromEngine, engFaultPc, 0.U))
    evLaneReg(faultCtx) := Mux(faultFromPark, parkFaultLane,
      Mux(faultFromEngine, engFaultLane, 0.U))
    evWarpReg(faultCtx) := Mux(faultFromPark, parkFaultWarp,
      Mux(faultFromEngine, engFaultWarp, 0.U))
    evAddrReg(faultCtx) := faultAddrValue
    evAccessReg(faultCtx) := faultAccessValue
    evOpcodeReg(faultCtx) := Mux(faultFromPkt, pktOpcodeNow, curOpcode)
    evMmuCodeReg(faultCtx) := faultMmuCodeValue
    evPktHeaderReg(faultCtx) := Mux(faultFromPkt, pktHdrNow, 0.U)
    evPktOffReg(faultCtx) := Mux(faultFromPkt, ringOff, 0.U)
    when(faultFromPkt) { pktFaultCnt := pktFaultCnt + 1.U }
    when(faultFromVm || copyVmFaultNow) {
      vmLastFaultValid := true.B
      vmLastFaultCode := faultMmuCodeValue
      vmLastFaultAddr := faultAddrValue
    }
    when(curOpcode === CpOpcode.COPY.U || curOpcode === CpOpcode.FILL.U) {
      copyFaults := copyFaults + 1.U
      copyLastFaultCode := faultCodeReq
      copyLastFaultOpcode := curOpcode(7, 0)
      copyLastFaultCtx := faultCtx.pad(8)
      copyLastFaultAccess := faultAccessValue
      copyLastFaultAddr := faultAddrValue
      copyLastFaultSticky := true.B
      copyLastDoneSticky := false.B
      when(copyListCmd) {
        when(listFetching) {
          copyListLastState := 4.U
          copyListLastIndex := listIdx
          copyListLastFaultCode := faultCodeReq
        }.elsewhen(listActive && state === sCopyWait) {
          copyListLastState := 5.U
          copyListLastIndex := listExecIdx
          copyListLastFaultCode := faultCodeReq
          copyListLastBytes := copyListLastBytes + copyEng.io.bytesDone
        }.otherwise {
          copyListLastState := 4.U
          copyListLastIndex := 0.U
          copyListLastFaultCode := faultCodeReq
        }
      }
    }
    when(io.rings(faultCtx).engine === CpEngine.Compute.U) {
      cmpFaultCnt := cmpFaultCnt + 1.U
    }.otherwise { gfxFaultCnt := gfxFaultCnt + 1.U }
  }
  // A1c cross-engine WAIT_OTHER: unblock when the opposite engine class has
  // retired the requested fence; a bounded timer faults only that context.
  for (i <- 0 until nCtx) {
    when(waitOtherActive(i)) {
      when(otherMaxAck(i) >= waitOtherSeq(i)) {
        waitOtherActive(i) := false.B
        waitOtherCycles(i) := 0.U
      }.otherwise {
        when(waitOtherCycles(i) >= (timeoutCycles - 1).U(32.W)) {
          waitOtherActive(i) := false.B
          waitOtherCycles(i) := 0.U
          faultReg(i) := true.B
          faultCodeReg(i) := CpFault.WaitTimeout.U(8.W)
          irqStatusReg(i) := irqStatusReg(i) | CpIrq.Fault.U(4.W)
          evValidReg(i) := true.B
          evCtxIdReg(i) := i.U
          evPcReg(i) := 0.U
          evLaneReg(i) := 0.U
          evWarpReg(i) := 0.U
          evAddrReg(i) := 0.U
          evAccessReg(i) := 0.U
          evOpcodeReg(i) := CpOpcode.WAIT_OTHER.U
          evMmuCodeReg(i) := 0.U
          evPktHeaderReg(i) := 0.U
          evPktOffReg(i) := 0.U
          when(io.rings(i).engine === CpEngine.Compute.U) {
            cmpFaultCnt := cmpFaultCnt + 1.U
          }.otherwise { gfxFaultCnt := gfxFaultCnt + 1.U }
        }.otherwise {
          waitOtherCycles(i) := waitOtherCycles(i) + 1.U
        }
      }
    }
  }
  // A5d.2 overlap hazard: a same-line write collision between the parked
  // fixed-function graphics pipeline and the active compute pipeline is
  // unsupported, so fault both offending queue contexts loudly with 0x5f,
  // preserve both ring heads, abort both physical engines and drop the park.
  when(overlapHazardNow) {
    val hzAddr64 = io.overlapHazardAddr.pad(64)
    when(parkActive) {
      faultReg(parkCtx) := true.B
      faultCodeReg(parkCtx) := CpFault.Overlap.U(8.W)
      irqStatusReg(parkCtx) := irqStatusReg(parkCtx) | CpIrq.Fault.U(4.W)
      svValid(parkCtx) := false.B
      svMid(parkCtx) := false.B
      prePaused(parkCtx) := false.B
      preMidWg(parkCtx) := false.B
      preGfxCkpt(parkCtx) := false.B
      evValidReg(parkCtx) := true.B
      evCtxIdReg(parkCtx) := parkCtx
      evPcReg(parkCtx) := 0.U
      evLaneReg(parkCtx) := 0.U
      evWarpReg(parkCtx) := 0.U
      evAddrReg(parkCtx) := hzAddr64
      evAccessReg(parkCtx) := 2.U
      evOpcodeReg(parkCtx) := parkOpcode
      evMmuCodeReg(parkCtx) := 0.U
      evPktHeaderReg(parkCtx) := 0.U
      evPktOffReg(parkCtx) := 0.U
      when(io.rings(parkCtx).engine === CpEngine.Compute.U) {
        cmpFaultCnt := cmpFaultCnt + 1.U
      }.otherwise { gfxFaultCnt := gfxFaultCnt + 1.U }
    }
    when(state =/= sIdle && !(parkActive && curCtx === parkCtx)) {
      faultReg(curCtx) := true.B
      faultCodeReg(curCtx) := CpFault.Overlap.U(8.W)
      irqStatusReg(curCtx) := irqStatusReg(curCtx) | CpIrq.Fault.U(4.W)
      svValid(curCtx) := false.B
      svMid(curCtx) := false.B
      prePaused(curCtx) := false.B
      preMidWg(curCtx) := false.B
      preGfxCkpt(curCtx) := false.B
      evValidReg(curCtx) := true.B
      evCtxIdReg(curCtx) := curCtx
      evPcReg(curCtx) := 0.U
      evLaneReg(curCtx) := 0.U
      evWarpReg(curCtx) := 0.U
      evAddrReg(curCtx) := hzAddr64
      evAccessReg(curCtx) := 2.U
      evOpcodeReg(curCtx) := curOpcode
      evMmuCodeReg(curCtx) := 0.U
      evPktHeaderReg(curCtx) := 0.U
      evPktOffReg(curCtx) := 0.U
      when(io.rings(curCtx).engine === CpEngine.Compute.U) {
        cmpFaultCnt := cmpFaultCnt + 1.U
      }.otherwise { gfxFaultCnt := gfxFaultCnt + 1.U }
    }
    parkActive := false.B
    parkReady := false.B
  }
  // Latch the hang evidence at trip time. `heads` does not advance until
  // retirement, so it is the head of the hung command; `curOpcode` is the
  // header decoded for it (0 if the header never arrived).
  when(hangNow) {
    hangReg(curCtx) := true.B
    hangHeadReg(curCtx) := heads(curCtx)
    hangOpcodeReg(curCtx) := curOpcode
  }
  fenceAckReg(curCtx) := fenceAckNext

  for (i <- 0 until nCtx) {
    when(cmdActive && curCtx === i.U && !faultNow && !io.rings(curCtx).reset) {
      hangCycleReg(i) := hangCycleReg(i) + 1.U
    }.otherwise {
      hangCycleReg(i) := 0.U
    }
  }

  // ------------------------------------------------ per-context reset (last)
  // Reset wins over the normal update above: it is an explicit recovery
  // action. It clears runtime state only, not the programmed base/size/tail.
  for (i <- 0 until nCtx) {
    when(io.rings(i).reset) {
      heads(i) := 0.U
      fenceAckReg(i) := 0.U
      irqStatusReg(i) := 0.U
      faultReg(i) := false.B
      faultCodeReg(i) := 0.U
      hangReg(i) := false.B
      hangHeadReg(i) := 0.U
      hangOpcodeReg(i) := 0.U
      hangCycleReg(i) := 0.U
      scratchReg(i) := VecInit(Seq.fill(8)(0.U(32.W)))
      // G7.7: a reset abandons any paused grid and its saved record.
      svValid(i) := false.B
      svMid(i) := false.B
      prePaused(i) := false.B
      preResumed(i) := false.B
      preDeferred(i) := false.B
      preUnsupported(i) := false.B
      preMidWg(i) := false.B
      preCycles(i) := 0.U
      preSeen(i) := false.B
      ckptRejected(i) := false.B
      evValidReg(i) := false.B
      evCtxIdReg(i) := 0.U
      evPcReg(i) := 0.U
      evLaneReg(i) := 0.U
      evWarpReg(i) := 0.U
      evAddrReg(i) := 0.U
      evAccessReg(i) := 0.U
      evOpcodeReg(i) := 0.U
      evMmuCodeReg(i) := 0.U
      evPktHeaderReg(i) := 0.U
      evPktOffReg(i) := 0.U
      pktLenReg(i) := 0.U
      queryActive(i) := false.B
      queryAddr(i) := 0.U
      condActive(i) := false.B
      condSkip(i) := false.B
      condInverted(i) := false.B
      condPredicate(i) := false.B
      waitOtherActive(i) := false.B
      waitOtherSeq(i) := 0.U
      waitOtherCycles(i) := 0.U
    }
    // A5d.2: resetting the parked graphics context abandons the park and
    // aborts its autonomous graphics engine; no other context is affected.
    when(parkActive && parkCtx === i.U && io.rings(i).reset) {
      parkActive := false.B
      parkReady := false.B
      parkFault := false.B
    }
  }
  when(io.rings(curCtx).reset) {
    listFetching := false.B
    listActive := false.B
  }

  // A1c queue-engine evidence counters and physical-style pending masks.
  val pendingMaskG = VecInit((0 until nCtx).map { i =>
    heads(i) =/= io.rings(i).tail && io.rings(i).engine =/= CpEngine.Compute.U
  }).asUInt
  val pendingMaskC = VecInit((0 until nCtx).map { i =>
    heads(i) =/= io.rings(i).tail && io.rings(i).engine === CpEngine.Compute.U
  }).asUInt
  when(anyRunnableG) { gfxPendingCnt := gfxPendingCnt + 1.U }
  when(anyRunnableC) { cmpPendingCnt := cmpPendingCnt + 1.U }
  when(anyRunnableG && anyRunnableC) { bothPendingCnt := bothPendingCnt + 1.U }
  when(state =/= sIdle && curIsCompute && anyRunnableG) {
    serialBlockCnt := serialBlockCnt + 1.U
  }.elsewhen(state =/= sIdle && !curIsCompute && anyRunnableC) {
    serialBlockCnt := serialBlockCnt + 1.U
  }
  io.engineStats.gfxRetired := gfxRetiredCnt
  io.engineStats.cmpRetired := cmpRetiredCnt
  io.engineStats.gfxPendingCycles := gfxPendingCnt
  io.engineStats.cmpPendingCycles := cmpPendingCnt
  io.engineStats.bothPendingCycles := bothPendingCnt
  io.engineStats.switches := engineSwitchCnt
  io.engineStats.serialBlockCycles := serialBlockCnt
  io.engineStats.gfxRunnable := anyRunnableG
  io.engineStats.cmpRunnable := anyRunnableC
  io.engineStats.activeIsCompute := state =/= sIdle && curIsCompute
  io.engineStats.gfxPendingMask := pendingMaskG
  io.engineStats.cmpPendingMask := pendingMaskC
  io.engineStats.gfxFaults := gfxFaultCnt
  io.engineStats.cmpFaults := cmpFaultCnt

  // A5b/A5c COPY/FILL evidence registers (layout in docs/cp-abi.md §9.11).
  val copyBusy = state === sCopyStart || state === sCopyWait ||
    state === sListDecode || listFetching
  val copySrc64 = copyLastSrc.pad(64)
  val copyDst64 = copyLastDst.pad(64)
  io.copyStats.status := Cat(
    0.U(6.W), copyLastFaultAccess, copyLastFaultCode,
    copyLastOpcode, copyLastCtx(3, 0), 0.U(1.W),
    copyLastFaultSticky, copyLastDoneSticky, copyBusy)
  io.copyStats.cmds := copyCmds
  io.copyStats.bytesCopied := copyBytesCopied
  io.copyStats.bytesFilled := copyBytesFilled
  io.copyStats.lineReads := copyLineReads
  io.copyStats.lineWrites := copyLineWrites
  io.copyStats.faults := copyFaults
  io.copyStats.lastOpCtx := Cat(0.U(19.W), copyLastIsFill,
    copyLastCtx(3, 0), copyLastOpcode)
  io.copyStats.lastSize := copyLastSize
  io.copyStats.lastSrcLo := copySrc64(31, 0)
  io.copyStats.lastSrcHi := copySrc64(63, 32)
  io.copyStats.lastDstLo := copyDst64(31, 0)
  io.copyStats.lastDstHi := copyDst64(63, 32)
  io.copyStats.lastPattern := copyLastPattern
  io.copyStats.lastMode := copyLastMode
  io.copyStats.lastFault := Cat(0.U(10.W), copyLastFaultAccess,
    copyLastFaultCtx(3, 0), copyLastFaultOpcode, copyLastFaultCode)
  io.copyStats.lastFaultAddrLo := copyLastFaultAddr(31, 0)
  io.copyStats.lastFaultAddrHi := copyLastFaultAddr(63, 32)
  io.copyStats.lastCycles := copyLastCycles
  io.copyStats.lastBytes := copyLastBytes
  io.copyStats.lastLinesRead := copyLastLinesRead
  io.copyStats.lastLinesWritten := copyLastLinesWritten
  io.copyStats.listCmds := copyListCmds
  io.copyStats.listEntries := copyListEntries
  io.copyStats.listLastCount := copyListLastCount
  io.copyStats.listLastHead := copyListLastHead
  io.copyStats.listLastTail := copyListLastTail
  io.copyStats.listLastStatus := Cat(0.U(8.W), copyListLastFaultCode,
    copyListLastIndex, copyListLastState)
  io.copyStats.listLastBytes := copyListLastBytes

  // A5d.2 physical-overlap evidence and optional counter clear.
  when(io.overlapClear) {
    ovParks := 0.U
    ovParkCycles := 0.U
    ovGfxFixedCycles := 0.U
    ovOverlapCycles := 0.U
    ovBothBusyCycles := 0.U
    ovBraidRetired := 0.U
    ovHazards := 0.U
    ovLastParkCtx := 0.U
    ovLastParkOpcode := 0.U
  }
  io.overlapStats.enabled := io.overlapEnable
  io.overlapStats.parked := parkActive
  io.overlapStats.gfxFixed := engine.io.fixed
  io.overlapStats.gfxBusy := engine.io.busy
  io.overlapStats.cmpBusy := engineC.io.busy
  io.overlapStats.computeLaunch := launchBusy && launchOwnerC
  io.overlapStats.parks := ovParks
  io.overlapStats.parkedCycles := ovParkCycles
  io.overlapStats.gfxFixedCycles := ovGfxFixedCycles
  io.overlapStats.overlapCycles := ovOverlapCycles
  io.overlapStats.bothBusyCycles := ovBothBusyCycles
  io.overlapStats.braidRetired := ovBraidRetired
  io.overlapStats.hazards := ovHazards
  io.overlapStats.lastParkCtx := ovLastParkCtx
  io.overlapStats.lastParkOpcode := ovLastParkOpcode

  // ------------------------------------------------------------------ outputs
  io.busy := state =/= sIdle || parkActive
  io.activeCtx := curCtx
  // The CU MMU follows the context that owns the in-flight command (or the
  // last context served while the CP is idle). This is stable before the
  // first launch of the incoming context and remains stable for its whole
  // command stream.
  io.mmuSatp := io.rings(curCtx).ptSatp
  io.mmuEnable := io.rings(curCtx).ptEnable
  io.mmuVmid := io.rings(curCtx).ptVmid
  io.mmuFlushAsid := ptFlushAsidPulse
  io.mmuFlushAsidVal := ptFlushAsidVal
  for (i <- 0 until nCtx) {
    io.ringStatus(i).head := heads(i)
    io.ringStatus(i).fenceAck := fenceAckReg(i)
    io.ringStatus(i).irqStatus := irqStatusReg(i)
    io.ringStatus(i).busy :=
      (state =/= sIdle && curCtx === i.U) || (parkActive && parkCtx === i.U)
    io.ringStatus(i).fault := faultReg(i)
    io.ringStatus(i).faultCode := faultCodeReg(i)
    io.ringStatus(i).hang := hangReg(i)
    io.ringStatus(i).hangHead := hangHeadReg(i)
    io.ringStatus(i).hangOpcode := hangOpcodeReg(i)
    io.ringStatus(i).enable := io.rings(i).enable
    io.ringStatus(i).condActive := condActive(i)
    io.ringStatus(i).condSkip := condSkip(i)
    io.ringStatus(i).condInverted := condInverted(i)
    io.ringStatus(i).condPredicate := condPredicate(i)
    io.ringStatus(i).pending := heads(i) =/= io.rings(i).tail
    io.ringStatus(i).active :=
      (state =/= sIdle && curCtx === i.U) || (parkActive && parkCtx === i.U)
    io.irq(i) := (irqStatusReg(i) & io.rings(i).irqMask).orR
    io.scratch(i) := scratchReg(i)
    io.faultEvidence(i).valid := evValidReg(i)
    io.faultEvidence(i).ctxId := evCtxIdReg(i)
    io.faultEvidence(i).pc := evPcReg(i)
    io.faultEvidence(i).lane := evLaneReg(i)
    io.faultEvidence(i).warp := evWarpReg(i)
    io.faultEvidence(i).addr := evAddrReg(i)
    io.faultEvidence(i).access := evAccessReg(i)
    io.faultEvidence(i).opcode := evOpcodeReg(i)
    io.faultEvidence(i).mmuCode := evMmuCodeReg(i)
    io.faultEvidence(i).packetHeader := evPktHeaderReg(i)
    io.faultEvidence(i).packetOffset := evPktOffReg(i)
    // G7.7: live cursor while this context owns the engine, the saved cursor
    // while it is paused, zero otherwise. `preemptStatus` bit0 distinguishes a
    // saved cursor from an idle zero.
    // Only sExecWait has a valid engine cursor for this command. In the
    // request/decode states the engine may still hold the previous command's
    // cursor (including across contexts), so do not expose it as progress.
    val live = state === sExecWait && curCtx === i.U
    io.preemptProgress(i) := Mux(live, engCursorIdx,
      Mux(svValid(i), svIdx(i), 0.U))
    io.preemptSavedWg(i) := svIdx(i)
    io.preemptStatus(i) := Cat(0.U(2.W), preGfxCkpt(i), preMidWg(i),
      preUnsupported(i), preDeferred(i), preResumed(i), prePaused(i))
    io.preemptCycles(i) := preCycles(i)
  }

  // A2f checkpoint handshake/config for the active context.
  io.ckptReq := ckptReqReg && state === sExecWait && !faultNow
  io.ckptSpillBase := io.rings(curCtx).ckptSpillBase
  io.ckptSpillSize := io.rings(curCtx).ckptSpillSize
  io.ckptCtx := curCtx.pad(4)
  when(state =/= sExecWait) {
    ckptReqReg := false.B
    ckptReqActive := false.B
  }

  // ------------------------------------------------------------------ engine
  engine.io.preemptReq := state === sExecWait && !useCmpEng &&
    io.rings(curCtx).preempt && !io.rings(curCtx).reset
  engineC.io.preemptReq := false.B
  engine.io.req.valid := state === sExecReq && !useCmpEng
  engine.io.req.bits := reqReg
  engineC.io.req.valid := state === sExecReq && useCmpEng
  engineC.io.req.bits := reqReg
  // Abort only the context that faulted (or was reset), never a healthy
  // context that happens to share the device. Registered state avoids the
  // combinational loop through the engine's ready/done handshake. A G7.7
  // mid-grid pause uses the same one-cycle abort after latching the cursor.
  // In A5d.2 overlap mode the two physical engines are aborted independently:
  // resetting/aborting the compute context never aborts the parked graphics
  // pipeline and vice versa, while a hazard aborts both.
  val abortCur = faultReg(curCtx) ||
    (state =/= sIdle && io.rings(curCtx).reset) || preemptAbort ||
    overlapHazardNow
  engine.io.abort := Mux(io.overlapEnable,
    (state =/= sIdle && !useCmpEng && abortCur) || overlapHazardNow ||
      (parkActive && (io.rings(parkCtx).reset || overlapHazardNow)),
    abortCur)
  engineC.io.abort := !io.overlapEnable ||
    (state =/= sIdle && useCmpEng && abortCur) || overlapHazardNow

  // A5d.2 launch-tracking and default-mode compatibility: when overlap is
  // clear both engines are structurally bypassed/idle and the original launch
  // handshake above is used directly.
  when(io.overlapEnable) {
    when(!launchBusy && io.launch.valid && io.launch.ready) {
      launchBusy := true.B
      launchOwnerC := launchPickC
      launchLastC := launchPickC
      // If the owner is aborted on the same edge the launch fires (fault,
      // reset or hazard), consume the eventual completion without routing it
      // to the now-idle engine; otherwise the one-outstanding launch tracker
      // would stall the surviving physical pipeline.
      launchDrop := Mux(launchPickC, engineC.io.abort, engine.io.abort)
    }
    when(launchBusy) {
      val ownerAbort = Mux(launchOwnerC, engineC.io.abort, engine.io.abort)
      when(ownerAbort) { launchDrop := true.B }
      when(io.wgDone.valid && io.wgDone.ready) {
        launchBusy := false.B
        launchDrop := false.B
      }
    }
  }.otherwise {
    launchBusy := false.B
    launchDrop := false.B
    launchOwnerC := false.B
    launchLastC := false.B
  }
}
