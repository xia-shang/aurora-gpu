package aurora

import chisel3._
import chisel3.util._

/** Aurora GPU top level: host register file, command processor, workgroup
  * scheduler, CUs, rasterizer, ROP and L2.
  *
  * Two launch paths share one workgroup scheduler and one set of graphics
  * blocks:
  *
  *  - the legacy host path, where firmware programs the launch/raster/ROP
  *    registers and starts a grid with `CONTROL.start`;
  *  - the command-ring path, where [[CommandProcessor]] fetches DISPATCH and
  *    DRAW commands and drives launches, rasterizer and ROP itself.
  *
  * `CP_ENABLE` selects exactly one path. When it is clear the legacy register
  * semantics are unchanged (old firmware and tests keep working); when it is
  * set the CP owns launch, raster and ROP control, and the host-visible CP
  * registers report ring/fence/IRQ/fault state.
  */
/** `monolithic = false` (the default) instantiates the [[L2BlackBox]],
  * [[GpuMcuBlackBox]], [[ComputeUnitBlackBox]], [[CommandProcessorBlackBox]]
  * and [[ROPBlackBox]] stubs, which the top elaborates against without
  * elaborating those blocks; the real modules are generated separately by
  * [[GenBlocks]] and linked into simulation/synthesis by the build scripts
  * (docs/20-block-elaboration.md). `monolithic = true` restores the original
  * fully-elaborated top for an A/B build or a fallback.
  */
class AuroraTop(c: AuroraConfig = AuroraConfig.default,
                monolithic: Boolean = false) extends Module {
  val io = IO(new Bundle {
    val host = Flipped(new HostBus)
    /** Coherent host-write aperture (G4.3). See [[HostCohPort]]. */
    val coh = Flipped(new HostCohPort(c))
    /** G4.3 host-coherence FSM state (0 = idle), for integration debug. */
    val dbgCohState = Output(UInt(3.W))
    val mem = new AuroraMemPort(c)
    val mem2 = new AuroraMemPort(c)
    val irq = Output(Bool())
    /** A3.4a opt-in multi-scheduler shell evidence (only with schedulers>1).
      * `schedShellCfg` = [7:0] schedulers, [15:8] warps per scheduler,
      * [23:16] CUs, [31:24] version (1); `schedShellStats` is 4 x 4 words:
      * [0..3] eligible, [4..7] grants, [8..11] issues, [12..15] stalls,
      * summed over CUs per scheduler slot. The default top omits these ports
      * and adds no MMIO window. */
    val schedShellCfg =
      if (c.schedulers > 1) Some(Output(UInt(32.W))) else None
    val schedShellStats =
      if (c.schedulers > 1) Some(Output(Vec(16, UInt(32.W)))) else None
    /** A3.4b opt-in extended 64-GPR/wave64 RF evidence (only with
      * `c.rfExtended`; no new MMIO window and default top ABI unchanged).
      * `rfWaveCfg` = [7:0] gprs, [15:8] lanes, [19:16] banks,
      * [23:20] collector entries, bit24 wave64; `rfWaveStats` = eight
      * aggregate per-CU counters: long_insts, long_alu, long_vec,
      * high_reads, high_writes, vec_groups, vec_wb_cycles, rejects. */
    val rfWaveCfg =
      if (c.rfExtended) Some(Output(UInt(32.W))) else None
    val rfWaveStats =
      if (c.rfExtended) Some(Output(Vec(8, UInt(32.W)))) else None
  })

  // Block-elaboration (docs/20-block-elaboration.md): the CU, the CP and the
  // ROP are blackbox stubs by default; `GenBlocks` emits their real bodies
  // into `CU.sv`, `CP.sv` and `ROP.sv`. `--monolithic` swaps the real modules
  // back in — the top is generic over the port traits, so the wiring below is
  // identical in both flows. The stubs declare `clock`/`reset` explicitly (an
  // ExtModule has no implicit clock), hence the two connections.
  // A3 shader-cluster grouping: contiguous groups of `c.clusterCUs` CUs form
  // a shader cluster (`c.numCU` must be a multiple of `c.clusterCUs`; the
  // fast simulation model uses 1 CU per cluster, the wide model 2 CUs per
  // cluster). A cluster is an architectural grouping over complete CUs; each
  // CU keeps its own shader core, wave32 streams, L1s, LDS and MMU. Workgroup
  // dispatch below selects the lowest idle CU globally, so both CUs of a
  // 2-CU cluster can execute different workgroups concurrently.
  val numClusters = c.numClusters
  require(c.numCU == numClusters * c.clusterCUs, "CU count must divide into shader clusters")
  val cuClusterIds: Seq[Int] = Seq.tabulate(c.numCU)(c.clusterOf)
  require(cuClusterIds.distinct.size == numClusters,
    "every shader cluster must contain clusterCUs CUs")
  val cus: Seq[ComputeUnitPorts] = Seq.tabulate(c.numCU) { _ =>
    if (monolithic) {
      Module(new ComputeUnit(c))
    } else {
      val cu = Module(new ComputeUnitBlackBox(c))
      cu.clock := clock
      cu.reset := reset.asBool
      cu
    }
  }
  // A3.4a opt-in multi-scheduler warp shell evidence: aggregate the optional
  // per-CU counters into the opt-in top-level debug port (no MMIO window).
  if (c.schedulers > 1) {
    val cfg = io.schedShellCfg.get
    cfg := Cat(1.U(8.W), c.numCU.U(8.W),
      (c.warpsPerCU / c.schedulers).U(8.W), c.schedulers.U(8.W))
    val stats = io.schedShellStats.get
    for (slot <- 0 until 4) {
      stats(slot) := (0 until c.numCU).map(i =>
        cus(i).io.schedShellPerf.get.eligible(slot).pad(32))
        .reduce((a, b) => (a +& b)(31, 0))
      stats(4 + slot) := (0 until c.numCU).map(i =>
        cus(i).io.schedShellPerf.get.grants(slot).pad(32))
        .reduce((a, b) => (a +& b)(31, 0))
      stats(8 + slot) := (0 until c.numCU).map(i =>
        cus(i).io.schedShellPerf.get.issues(slot).pad(32))
        .reduce((a, b) => (a +& b)(31, 0))
      stats(12 + slot) := (0 until c.numCU).map(i =>
        cus(i).io.schedShellPerf.get.stalls(slot).pad(32))
        .reduce((a, b) => (a +& b)(31, 0))
    }
  }
  // A3.4b opt-in extended 64-GPR/wave64 RF evidence aggregation (optional
  // top debug ports only; no MMIO window). Default top ABI is unchanged.
  if (c.rfExtended) {
    io.rfWaveCfg.get := Cat(0.U(7.W), c.rfWave64.B,
      c.operandCollectorEntries.U(4.W), c.rfBanks.U(4.W),
      c.lanes.U(8.W), c.gprs.U(8.W))
    val ws = io.rfWaveStats.get
    def waveSum(f: RfWaveCuCounters => UInt): UInt =
      (0 until c.numCU).map(i => f(cus(i).io.rfWavePerf.get).pad(32))
        .reduce((a, b) => (a +& b)(31, 0))
    ws(0) := waveSum(_.longInsts)
    ws(1) := waveSum(_.longAlu)
    ws(2) := waveSum(_.longVec)
    ws(3) := waveSum(_.highReads)
    ws(4) := waveSum(_.highWrites)
    ws(5) := waveSum(_.vecGroups)
    ws(6) := waveSum(_.vecWbCycles)
    ws(7) := waveSum(_.rejects)
  }
  // A3.2 opt-in scalar/uniform export bus and host control registers. None of
  // the bus/ports are elaborated in the default profile.
  val scalarExportBusOpt: Option[ScalarExportBus] =
    if (c.scalarOn) Some(Module(new ScalarExportBus(c))) else None
  val scalarEnableReg = RegInit(true.B)
  val scalarSelReg = RegInit(0.U(4.W))
  val scalarClearPulse = RegInit(false.B)
  scalarClearPulse := false.B
  val scalarPopPulse = RegInit(false.B)
  scalarPopPulse := false.B
  val scalarHostFault = RegInit(false.B)
  val scalarHostFaults = RegInit(0.U(32.W))
  val scalarHostLastFaultCode = RegInit(0.U(8.W))
  val scalarHostLastReject = RegInit(0.U(32.W))
  if (c.scalarOn) {
    val eb = scalarExportBusOpt.get
    eb.io.enable := scalarEnableReg
    eb.io.mode := 0.U
    eb.io.clear := scalarClearPulse
    eb.io.pop := scalarPopPulse
    eb.io.sel := scalarSelReg
    for (i <- 0 until c.numCU) {
      cus(i).io.scalarExportEnable.get := scalarEnableReg
      cus(i).io.scalarClear.get := scalarClearPulse
      val creq = cus(i).io.scalarExportReq.get
      eb.io.req(i).valid := creq.valid
      eb.io.req(i).bits := creq.bits
      creq.ready := eb.io.req(i).ready
    }
  }
  val raster = Module(new Rasterizer(c))
  val asm = Module(new PrimitiveAssembler(c))
  val rop: ROPPorts =
    if (monolithic) {
      Module(new ROP(c))
    } else {
      val ropStub = Module(new ROPBlackBox(c))
      ropStub.clock := clock
      ropStub.reset := reset.asBool
      ropStub
    }
  val cp: CommandProcessorPorts =
    if (monolithic) {
      Module(new CommandProcessor(c))
    } else {
      val cpStub = Module(new CommandProcessorBlackBox(c))
      cpStub.clock := clock
      cpStub.reset := reset.asBool
      cpStub
    }
  // GPU firmware/front-end processor. It executes its own firmware from a
  // private SRAM and drives the CP ring through a 16-register host window and
  // an internal CP shadow (see docs/11-gpu-mcu.md).
  // Block-elaboration pilot: by default the MCU is a blackbox stub whose
  // separately generated `GpuMcu.sv` provides the real module. `--monolithic`
  // (AURORA_MONOLITHIC=1) swaps the real module back in.
  val mcu: GpuMcuPorts =
    if (monolithic) {
      Module(new GpuMcu(c))
    } else {
      // An ExtModule has no implicit clock/reset, so the stub declares and we
      // connect them explicitly; the real Module above is clocked implicitly.
      val mcuStub = Module(new GpuMcuBlackBox(c))
      mcuStub.clock := clock
      mcuStub.reset := reset.asBool
      mcuStub
    }
  // Every device master joins one round-robin arbiter and then the shared L2:
  // each CU contributes its L1 data/instruction port and, when `useMmu`, its
  // page-table walk port; the CP and the MCU add one each; the rasterizer and
  // the ROP add the graphics masters. A single stream is enough because all
  // of them hold at most one request in flight, and it makes the L2 the one
  // GPU point of coherence (docs/03-memory-model.md §3). The previous
  // `io.mem2` graphics port is retained for the top-level interface but is
  // tied off: the rasterizer/ROP traffic now leaves through `io.mem` behind
  // the L2 (this is also the "L2 off" A/B path, so both configurations route
  // identically and differ only by the cache).
  val cuMasters = if (c.useMmu) 2 * c.numCU else c.numCU
  // A1d: optional shared GPU MMU/TLB hierarchy (docs/mmu-integration.md §8).
  // It owns the central TLB/PWC/walker for the CP and all CUs; its walker
  // uses the same CP-VM arbiter slot as the A1a CpVMU.
  val sharedMmuOpt =
    if (c.sharedMmu) {
      val nPorts = 1 + c.numCU + 1 + (if (c.mcuSharedMmu) 1 else 0) +
        (if (c.vaiommu) 1 else 0)
      Some(Module(new SharedMmu(c, nPorts)))
    } else None
  // A4a/A1e: one graphics memory translator sits between the rasterizer, ROP
  // and primitive assembler slave ports and the arbiter's three graphics
  // master slots. With translation disabled (the reset default) it is a
  // combinational pass-through, so physical timing is unchanged. Its internal
  // walker uses one additional arbiter slot in the non-shared build.
  val gfx = Module(new GfxMemTranslator(c))
  gfx.io.in(0) <> raster.io.mem
  gfx.io.in(1) <> rop.io.mem
  gfx.io.in(2) <> asm.io.mem
  // G6.6q.3 opt-in shared read-only L0 texture cache layered in front of the
  // shared L1T service. When enabled, L1T exposes one downstream port to L0
  // and L0 exposes one tagged requester port per CU (up to 16); the physical
  // 4-TMU profile exposes four tagged ports per CU into the shared hierarchy.
  val sharedTexPortsPerCu = if (c.physicalTmus > 1) c.physicalTmus else 1
  val sharedTexPorts = c.numCU * sharedTexPortsPerCu
  val sharedTexOpt =
    if (c.sharedL1t) Some(Module(new SharedTextureCache(c,
      if (c.sharedL0t) 1 else sharedTexPorts)))
    else None
  val sharedL0Opt =
    if (c.sharedL0t) Some(Module(new SharedL0TextureCache(c, sharedTexPorts)))
    else None
  // G6.6q.4a opt-in shared read-only L0 instruction-line cache.  Each CU's
  // instruction fetch is routed to this one top-level tagged service and its
  // single downstream line-lookup port is bridged to one read-only memory
  // master appended after every pre-existing arbiter master.
  val sharedL0iOpt =
    if (c.sharedL0i) Some(Module(new SharedL0InstructionCache(c, c.numCU)))
    else None
  val sharedL0iBridgeOpt =
    if (c.sharedL0i) Some(Module(new SharedL0ILineBridge(c))) else None
  sharedL0iOpt.foreach { l0i =>
    val b = sharedL0iBridgeOpt.get
    b.io.req.valid := l0i.io.downReq.valid
    b.io.req.bits := l0i.io.downReq.bits
    l0i.io.downReq.ready := b.io.req.ready
    l0i.io.downResp.valid := b.io.resp.valid
    l0i.io.downResp.bits := b.io.resp.bits
    b.io.resp.ready := l0i.io.downResp.ready
  }
  val sharedTexArbSlot = cuMasters + 9 + c.numCU
  val gfxS2ArbSlot =
    sharedTexArbSlot + (if (c.sharedL1t) 1 else 0)
  // A5d asynchronous COPY/FILL DMA engine: its own physical-line master,
  // appended after every pre-existing master so the default round-robin
  // order (and every legacy cycle contract) is preserved while disabled.
  val dma = Module(new DmaEngine(c))
  val dmaArbSlot = gfxS2ArbSlot + 1
  // A2h protected doorbell / message-interrupt engine: a dedicated line
  // master appended after the DMA slot so the default round-robin order and
  // every checked-in cycle contract stay unchanged while the engine is
  // disabled at reset.
  val pdm = Module(new ProtectedDoorbell(c))
  val pdmArbSlot = dmaArbSlot + 1
  val sharedL0iArbSlot = pdmArbSlot + 1
  // G4.4.4d opt-in Vaiommu service master (only when c.vaiommu, so the default
  // arbiter port count and round-robin cycle contracts are unchanged).
  val vaiommuArbSlot = sharedL0iArbSlot + 1
  val vaiOpt: Option[Vaiommu] =
    if (c.vaiommu) Some(Module(new Vaiommu(c))) else None
  // Core pipeline-statistics hardware counter engine. Its memory master is
  // appended after every pre-existing arbiter slot; while idle it issues no
  // requests, preserving default arbitration order and cycle contracts.
  val pstats = Module(new PipelineStats(c))
  val psArbSlot = vaiommuArbSlot + (if (c.vaiommu) 1 else 0)
  val arbPorts = psArbSlot + 1
  val arb = Module(new MemArbiter(c, arbPorts))
  // Top-only hardware protected-device-memory filter (window 0x2f00..0x2f3f).
  // Disabled at reset: combinational pass-through keeps every default cycle
  // contract unchanged.  When enabled it checks each arbiter request against
  // the configured protected ranges and blocks illegal accesses with a
  // zeroed response plus fault evidence.
  val memPath = Module(new ProtectedMemory(c))
  arb.io.out <> memPath.io.up
  memPath.io.reqOwner :=
    (if (log2Ceil(arbPorts) <= 8) arb.io.reqOwner.pad(8)
     else arb.io.reqOwner(7, 0))
  memPath.io.ctxId := cp.io.activeCtx.pad(8)
  val pmemWindowSel = io.host.addr >= HostRegs.PMEM_BASE.U(16.W) &&
    io.host.addr < HostRegs.PMEM_END.U(16.W)
  memPath.io.hostWr := io.host.valid && io.host.write && pmemWindowSel
  memPath.io.hostAddr := io.host.addr
  memPath.io.hostWdata := io.host.wdata
  for (i <- 0 until c.numCU) {
    arb.io.in(i) <> cus(i).io.mem
    if (c.useMmu) { arb.io.in(c.numCU + i) <> cus(i).io.mmuMem.get }
  }
  arb.io.in(cuMasters) <> cp.io.mem
  arb.io.in(cuMasters + 1) <> mcu.io.mem
  arb.io.in(cuMasters + 2) <> gfx.io.out(0)
  arb.io.in(cuMasters + 3) <> gfx.io.out(1)
  arb.io.in(cuMasters + 4) <> mcu.io.iommuMem
  arb.io.in(cuMasters + 5) <> mcu.io.iommuPtMem
  arb.io.in(cuMasters + 6) <> gfx.io.out(2)
  // A1a/A1d: the CP-VM (or shared-hierarchy) page-table walker shares the
  // same merged L2 path. The graphics translator walker uses the next slot.
  if (c.sharedMmu) {
    arb.io.in(cuMasters + 7) <> sharedMmuOpt.get.io.mem
    cp.io.mmuMem.req.ready := false.B
    cp.io.mmuMem.resp.valid := false.B
    cp.io.mmuMem.resp.bits := 0.U.asTypeOf(new AuroraMemResp(c))
  } else {
    arb.io.in(cuMasters + 7) <> cp.io.mmuMem
  }
  arb.io.in(cuMasters + 8) <> gfx.io.mmuMem
  // A2f checkpoint spill/restore masters are appended after every pre-existing
  // master so the round-robin arbitration order (and default cycle contracts)
  // of the original masters is unchanged.
  for (i <- 0 until c.numCU) {
    arb.io.in(cuMasters + 9 + i) <> cus(i).io.spill
  }
  sharedTexOpt.foreach { st => arb.io.in(sharedTexArbSlot) <> st.io.mem }

  // G4.4 bounded two-stage stage-2 walker master. Appended after every
  // pre-existing master so existing arbitration order/cycles are unchanged;
  // it only issues when the opt-in stage-2 translation is active.
  arb.io.in(gfxS2ArbSlot) <> gfx.io.mmuMemS2
  arb.io.in(dmaArbSlot) <> dma.io.mem
  arb.io.in(pdmArbSlot) <> pdm.io.mem
  sharedL0iBridgeOpt match {
    case Some(b) => arb.io.in(sharedL0iArbSlot) <> b.io.mem
    case None =>
      arb.io.in(sharedL0iArbSlot).req.valid := false.B
      arb.io.in(sharedL0iArbSlot).req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
      arb.io.in(sharedL0iArbSlot).resp.ready := false.B
  }
  if (c.vaiommu) {
    arb.io.in(vaiommuArbSlot) <> vaiOpt.get.io.mem
  }
  arb.io.in(psArbSlot) <> pstats.io.mem

  // The L2 sits between the arbiter and the external port. `AuroraConfig.useL2`
  // is the build switch; `l2En` is the runtime switch behind `L2_CTL.bit0` so
  // one build can run the on/off differential. Toggling is a quiescent-time
  // operation: the L2 is flushed before it is bypassed and invalidated before
  // it is re-enabled (see the host write path below).
  val l2En = RegInit(c.useL2.B)
  // A3b external-port scheduler reset default (host `L2_QOS_CTL` bit0).
  val l2QosEnable = RegInit(c.l2Qos.B)
  // G4.2g opt-in bounded external memory controller controls (`MEMCTL_*`
  // window). Reset defaults follow `AuroraConfig.memCtl`: the profile is
  // completely bypassed when the build switch is off. Host writes are
  // validated below (64 B line mode only, reserved bits rejected loudly).
  val memCtlEnable = RegInit(c.memCtl.B)
  val memCtlRefreshEnable = RegInit(c.memCtl.B)
  val memCtlAgingEnable = RegInit(c.memCtl.B)
  val memCtlForceRefresh = WireDefault(false.B)
  val memCtlClearCounters = WireDefault(false.B)
  val memCtlFault = RegInit(false.B)
  val memCtlFaults = RegInit(0.U(32.W))
  val memCtlLastReject = RegInit(0.U(32.W))
  val memCtlOpt: Option[MemControllerBase] =
    if (!c.memCtl) None
    else if (c.memCtlMulti) Some(Module(new MemControllerMulti(c)))
    else Some(Module(new MemController(c)))
  // S5.2 fabric snoop request from the opt-in CohIoCoordinator. Declared
  // before the L2 wiring below and driven later after the coordinator exists.
  val fabricSnoopReqW = WireDefault(false.B)
  val fabricSnoopAddrW = WireDefault(0.U(c.addrBits.W))
  val fabricSnoopOwnsW = WireDefault(false.B)
  // S5.x combined memfabric profile controls/evidence registers (0x2ac0..).
  val fabricBuilt = c.memFabric.B
  val fabricModeReg = RegInit(false.B)
  val fabricCompGeneralEn = RegInit(c.l2CompGeneral.B)
  val fabricSnoopAddrLo = RegInit(0.U(32.W))
  val fabricSnoopAddrHi = RegInit(0.U(8.W))
  val fabricCompAddrLo = RegInit(0.U(32.W))
  val fabricFault = RegInit(false.B)
  val fabricFaults = RegInit(0.U(32.W))
  val fabricLastReject = RegInit(0.U(32.W))
  val fabricMetaInjectPulse = WireDefault(false.B)
  val fabricMetaFaultClear = WireDefault(false.B)
  val fabricInWindow = fabricBuilt &&
    io.host.addr >= HostRegs.FABRIC_BASE.U &&
    io.host.addr < HostRegs.FABRIC_END.U
  val fabricSnoopAddr64 = Cat(fabricSnoopAddrHi, fabricSnoopAddrLo)
  // G4.2b ECC injection controls (`L2_ECC_CTL`/`L2_ECC_ADDR`). The target bit
  // is a 9-bit index into the 64-byte line, addressed by the low 32 bits of a
  // line address. `l2EccClearFault` is a one-cycle host pulse.
  val l2EccInjectValid = RegInit(false.B)
  val l2EccInjectDouble = RegInit(false.B)
  val l2EccInjectBit = RegInit(0.U(10.W))
  val l2EccInjectAddr = RegInit(0.U(c.addrBits.W))
  val l2EccClearFault = WireDefault(false.B)
  // G4.2f cache-policy hint register (validated host write) and ECC scrub
  // controls. Scrub-on-read and the default policy are reset defaults; the
  // invalid-policy path is a sticky fault + counter + last raw value.
  val l2Policy = RegInit(0.U(2.W))
  val l2PolicyFault = RegInit(false.B)
  val l2PolicyFaults = RegInit(0.U(32.W))
  val l2PolicyLast = RegInit(0.U(32.W))
  val l2ScrubEnable = RegInit(true.B)
  val l2ScrubFaultInject = RegInit(false.B)
  val l2ScrubCtlFault = RegInit(false.B)
  val l2ScrubCtlFaults = RegInit(0.U(32.W))
  val l2ScrubClearFault = WireDefault(false.B)
  // Same block-elaboration contract for the L2 (see mcu above and
  // docs/20-block-elaboration.md). The separately generated `L2.sv` supplies
  // the real cache in the default flow.
  val l2: Option[L2Ports] =
    if (!c.useL2) None
    else if (monolithic) {
      Some(if (c.l2Slices > 1) Module(new L2Sliced(c))
        else Module(new L2(c)))
    }
    else Some {
      val l2Stub = Module(new L2BlackBox(c))
      l2Stub.clock := clock
      l2Stub.reset := reset.asBool
      l2Stub
    }
  // G4.2g.2 opt-in L2 extension controls and compressed backing sidecar.
  // Default build (64 B line, no sidecar, no per-request sideband) leaves the
  // window zero and adds no module or timing path.
  val l2xBuilt = (c.l2LineBytes != 64) || c.l2CompBacking || c.l2PolicySideband
  val l2xCompEnable = RegInit(c.l2CompBacking.B)
  val l2xFault = RegInit(false.B)
  val l2xFaults = RegInit(0.U(32.W))
  val l2xLastReject = RegInit(0.U(32.W))
  val l2xSidebandClear = WireDefault(false.B)
  val l2xSidebandClearCounters = WireDefault(false.B)
  val l2xClearCounters = WireDefault(false.B)
  val cbDrainStartPulse = WireDefault(false.B)
  // G4.2g.3 opt-in bounded request cache-policy hint emission (CP COPY/FILL
  // line adapter and asynchronous DMA COPY/FILL data lines). The window is
  // populated only when l2PolicySideband is built; default builds read zero
  // and ignore writes, and all masters continue to emit 0.
  val memHintBuilt = c.l2PolicySideband
  val memHintCpEn = RegInit(false.B)
  val memHintDmaEn = RegInit(false.B)
  val memHintCpReadPolicy = RegInit(0.U(3.W))
  val memHintCpWritePolicy = RegInit(0.U(3.W))
  val memHintDmaReadPolicy = RegInit(0.U(3.W))
  val memHintDmaWritePolicy = RegInit(0.U(3.W))
  val memHintFault = RegInit(false.B)
  val memHintFaults = RegInit(0.U(32.W))
  val memHintLast = RegInit(0.U(32.W))
  val memHintCpReadReqs = RegInit(0.U(32.W))
  val memHintCpWriteReqs = RegInit(0.U(32.W))
  val memHintDmaReadReqs = RegInit(0.U(32.W))
  val memHintDmaWriteReqs = RegInit(0.U(32.W))
  val memHintClearCounters = WireDefault(false.B)
  cp.io.copyReadPolicy :=
    Mux(memHintBuilt.B && memHintCpEn, memHintCpReadPolicy, 0.U)
  cp.io.copyWritePolicy :=
    Mux(memHintBuilt.B && memHintCpEn, memHintCpWritePolicy, 0.U)
  dma.io.copyReadPolicy :=
    Mux(memHintBuilt.B && memHintDmaEn, memHintDmaReadPolicy, 0.U)
  dma.io.copyWritePolicy :=
    Mux(memHintBuilt.B && memHintDmaEn, memHintDmaWritePolicy, 0.U)
  when(memHintBuilt.B) {
    val cpReadFire = cp.io.mem.req.valid && cp.io.mem.req.ready &&
      cp.io.mem.req.bits.cachePolicy =/= 0.U
    val dmaReadFire = dma.io.mem.req.valid && dma.io.mem.req.ready &&
      dma.io.mem.req.bits.cachePolicy =/= 0.U
    when(memHintClearCounters) {
      memHintCpReadReqs := 0.U
      memHintCpWriteReqs := 0.U
      memHintDmaReadReqs := 0.U
      memHintDmaWriteReqs := 0.U
    }.otherwise {
      when(cpReadFire) {
        when(cp.io.mem.req.bits.write) {
          memHintCpWriteReqs := memHintCpWriteReqs + 1.U
        }.otherwise {
          memHintCpReadReqs := memHintCpReadReqs + 1.U
        }
      }
      when(dmaReadFire) {
        when(dma.io.mem.req.bits.write) {
          memHintDmaWriteReqs := memHintDmaWriteReqs + 1.U
        }.otherwise {
          memHintDmaReadReqs := memHintDmaReadReqs + 1.U
        }
      }
    }
  }
  val compBackingOpt: Option[CompressedBacking] =
    if (c.l2CompBacking) Some(Module(new CompressedBacking(c))) else None
  // Producer-side external memory stream from the L2 (or the pre-L2 arbiter
  // when the L2 is bypassed). It feeds the opt-in memory controller when
  // `AuroraConfig.memCtl` is true and connects directly to `io.mem` otherwise.
  val extMem = Wire(new AuroraMemPort(c))
  l2.foreach { m =>
    m.io.in.req.valid := memPath.io.down.req.valid && l2En
    m.io.in.req.bits := memPath.io.down.req.bits
    m.io.in.resp.ready := memPath.io.down.resp.ready
    if (c.l2CompBacking) {
      val cb = compBackingOpt.get
      cb.io.in.req.valid := m.io.mem.req.valid
      cb.io.in.req.bits := m.io.mem.req.bits
      m.io.mem.req.ready := cb.io.in.req.ready
      cb.io.in.resp.ready := m.io.mem.resp.ready
      m.io.mem.resp.valid := cb.io.in.resp.valid
      m.io.mem.resp.bits := cb.io.in.resp.bits
      extMem.req.valid := Mux(l2En, cb.io.out.req.valid, memPath.io.down.req.valid)
      extMem.req.bits := Mux(l2En, cb.io.out.req.bits, memPath.io.down.req.bits)
      cb.io.out.req.ready := l2En && extMem.req.ready
      memPath.io.down.req.ready := Mux(l2En, m.io.in.req.ready, extMem.req.ready)
      extMem.resp.ready := Mux(l2En, cb.io.out.resp.ready, memPath.io.down.resp.ready)
      cb.io.out.resp.valid := extMem.resp.valid && l2En
      cb.io.out.resp.bits := extMem.resp.bits
      memPath.io.down.resp.valid := Mux(l2En, m.io.in.resp.valid, extMem.resp.valid)
      memPath.io.down.resp.bits := Mux(l2En, m.io.in.resp.bits, extMem.resp.bits)
    } else {
      m.io.mem.resp.valid := extMem.resp.valid
      m.io.mem.resp.bits := extMem.resp.bits
      extMem.req.valid := Mux(l2En, m.io.mem.req.valid, memPath.io.down.req.valid)
      extMem.req.bits := Mux(l2En, m.io.mem.req.bits, memPath.io.down.req.bits)
      m.io.mem.req.ready := extMem.req.ready
      memPath.io.down.req.ready := Mux(l2En, m.io.in.req.ready, extMem.req.ready)
      extMem.resp.ready := Mux(l2En, m.io.mem.resp.ready, memPath.io.down.resp.ready)
      memPath.io.down.resp.valid := Mux(l2En, m.io.in.resp.valid, extMem.resp.valid)
      memPath.io.down.resp.bits := Mux(l2En, m.io.in.resp.bits, extMem.resp.bits)
    }
    m.io.coh.valid := Mux(fabricSnoopOwnsW, l2En, io.coh.valid && l2En)
    m.io.coh.addr := Mux(fabricSnoopOwnsW, fabricSnoopAddrW, io.coh.addr)
    m.io.eccInject.valid := l2EccInjectValid && l2En
    m.io.eccInject.double := l2EccInjectDouble
    m.io.eccInject.addr := l2EccInjectAddr
    m.io.eccInject.bit := l2EccInjectBit
    m.io.eccClearFault := l2EccClearFault
    m.io.qosEnable := l2QosEnable
    m.io.policy := l2Policy
    m.io.sidebandClear := l2xSidebandClear && l2En
    m.io.sidebandClearCounters := l2xSidebandClearCounters && l2En
    m.io.scrubEnable := l2ScrubEnable
    m.io.scrubFaultInject := l2ScrubFaultInject
    m.io.scrubClearFault := l2ScrubClearFault
  }
  compBackingOpt.foreach { cb =>
    cb.io.enable := l2xCompEnable && l2En
    cb.io.drainStart := cbDrainStartPulse
    cb.io.cohValid := Mux(fabricSnoopOwnsW, l2En, io.coh.valid && l2En)
    cb.io.cohAddr := Mux(fabricSnoopOwnsW, fabricSnoopAddrW, io.coh.addr)
    cb.io.l2CohDone := l2.map(_.io.coh.done).getOrElse(false.B)
    cb.io.clearCounters := l2xClearCounters
    cb.io.generalEnable := fabricCompGeneralEn && c.l2CompGeneral.B
    cb.io.policy := l2Policy
    cb.io.metaInject := fabricMetaInjectPulse
    cb.io.metaInjectAddr := Cat(0.U((c.addrBits - 32).W), fabricCompAddrLo)
    cb.io.metaFaultClear := fabricMetaFaultClear
  }
  if (!c.useL2) {
    extMem <> memPath.io.down
  }
  memCtlOpt match {
    case Some(mc) =>
      extMem <> mc.io.in
      io.mem <> mc.io.out
      mc.io.enable := memCtlEnable
      mc.io.refreshEnable := memCtlRefreshEnable
      mc.io.agingEnable := memCtlAgingEnable
      mc.io.forceRefresh := memCtlForceRefresh
      mc.io.clearCounters := memCtlClearCounters
    case None =>
      io.mem <> extMem
  }
  // With the L2 bypassed the backing store is already authoritative, so a host
  // write has no cached copy to clean and the aperture completes immediately.
  if (c.useL2) {
    val l2CohDone = l2.get.io.coh.done
    val cbCohDone = compBackingOpt.map(_.io.cohDone).getOrElse(true.B)
    io.coh.done := Mux(l2En, l2CohDone && cbCohDone && !fabricSnoopOwnsW, true.B)
    io.dbgCohState := Mux(l2En, l2.get.io.dbgCohState, 0.U)
  } else {
    io.coh.done := true.B
    io.dbgCohState := 0.U
  }

  // The retained graphics port is unused. Drive a quiescent slave interface so
  // the Verilator/SoC harnesses still see a valid top-level port.
  io.mem2.req.valid := false.B
  io.mem2.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
  io.mem2.resp.ready := true.B

  val cycle = RegInit(0.U(64.W))
  cycle := cycle + 1.U
  for (i <- 0 until c.numCU) { cus(i).io.clockCount := cycle }
  dma.io.clockCount := cycle

  // ------------------------------------------------------------ perf window
  // Cycle-accurate performance counters and the on-chip workgroup trace
  // (docs/perf.md). The host samples the whole window after a kernel or after
  // a complete script; `PERF_CTL.clear` resets every counter, the trace ring
  // and the PC hotspot tables. None of this state feeds the functional path.
  val perfClear = RegInit(false.B)
  perfClear := false.B
  val tmuInvalidate = RegInit(false.B)
  tmuInvalidate := false.B
  // G3.2/G3.1b opt-in RF evidence control: collector enable (reset on when
  // configured) and one-cycle clear pulse for the RF_* counters.
  val rfCollectorEn = RegInit((c.operandCollectorEntries > 0).B)
  val rfClearPulse = RegInit(false.B)
  rfClearPulse := false.B
  val sharedL1tCtlInvalidate = RegInit(false.B)
  sharedL1tCtlInvalidate := false.B
  val sharedL0tCtlInvalidate = RegInit(false.B)
  sharedL0tCtlInvalidate := false.B
  val sharedL0iCtlLocal = RegInit(false.B)
  sharedL0iCtlLocal := false.B
  val sharedL0iCtlGlobal = RegInit(false.B)
  sharedL0iCtlGlobal := false.B
  val sharedL0iCtlL1 = RegInit(false.B)
  sharedL0iCtlL1 := false.B
  val kernelSeq = RegInit(0.U(8.W))
  val perfGridStart = RegInit(0.U(64.W))
  val perfGridCycles = RegInit(0.U(32.W))
  val perfKernelCount = RegInit(0.U(32.W))
  val perfLastKernelCycles = RegInit(0.U(32.W))
  val perfFenceCycles = RegInit(0.U(32.W))
  val perfLastGrid = RegInit(0.U(32.W))
  val perfLastBlock = RegInit(0.U(32.W))
  val cuTraceIdx = RegInit(VecInit(Seq.fill(c.numCU)(0.U(9.W))))
  val cuPcIdx = RegInit(VecInit(Seq.fill(c.numCU)(0.U(6.W))))
  for (i <- 0 until c.numCU) {
    cus(i).io.perfClear := perfClear
    cus(i).io.rfCollectorEn := rfCollectorEn
    cus(i).io.rfClear := rfClearPulse
    cus(i).io.tmuInvalidate := tmuInvalidate
    cus(i).io.kernelId := kernelSeq
    cus(i).io.perfTraceIndex := cuTraceIdx(i)
    cus(i).io.perfPcIndex := cuPcIdx(i)
  }

  // Memory-port counters: every request that leaves Aurora, split by read/write
  // and by the bytes it moves. Reads are full 64-byte lines; atomics return one
  // 32-bit word; writes move the strobed byte count.
  val perfMemReqs = RegInit(0.U(32.W))
  val perfMemReads = RegInit(0.U(32.W))
  val perfMemWrites = RegInit(0.U(32.W))
  val perfMemReadBytes = RegInit(0.U(32.W))
  val perfMemWriteBytes = RegInit(0.U(32.W))
  when(perfClear) {
    perfMemReqs := 0.U
    perfMemReads := 0.U
    perfMemWrites := 0.U
    perfMemReadBytes := 0.U
    perfMemWriteBytes := 0.U
  }.otherwise {
    for (port <- Seq(io.mem, io.mem2)) {
      when(port.req.fire) {
        perfMemReqs := perfMemReqs + 1.U
        when(port.req.bits.write) {
          perfMemWrites := perfMemWrites + 1.U
          perfMemWriteBytes := perfMemWriteBytes + PopCount(port.req.bits.strb).pad(32)
        }.otherwise {
          perfMemReads := perfMemReads + 1.U
          perfMemReadBytes := perfMemReadBytes +
            Mux(port.req.bits.atomic,
              Mux(port.req.bits.atomicSize === 3.U, 8.U(32.W), 4.U(32.W)),
              (c.dataBits / 8).U(32.W))
        }
      }
    }
  }

  // Host-visible registers.
  val codeAddr = RegInit(0.U(32.W))
  val constAddr = RegInit(0.U(32.W))
  val gridReg = RegInit(0.U(32.W))
  val blockReg = RegInit(32.U(32.W))
  val gridXReg = RegInit(0.U(32.W))
  val gridYReg = RegInit(1.U(32.W))
  val gridZReg = RegInit(1.U(32.W))
  val blockXReg = RegInit(32.U(32.W))
  val blockYReg = RegInit(1.U(32.W))
  val blockZReg = RegInit(1.U(32.W))
  val entryReg = RegInit(0.U(32.W))
  val fenceSeq = RegInit(0.U(32.W))
  val fenceAck = RegInit(0.U(32.W))
  val fbBase = RegInit(0.U(32.W))
  val fbWidth = RegInit(256.U(32.W))
  val fbHeight = RegInit(256.U(32.W))
  val scratch = RegInit(VecInit(Seq.fill(8)(0.U(32.W))))
  val rVBase = RegInit(0.U(32.W))
  val rTris = RegInit(0.U(32.W))
  val rFBase = RegInit(0.U(32.W))
  val rCountAddr = RegInit(0.U(32.W))
  val rWidth = RegInit(128.U(32.W))
  val rHeight = RegInit(128.U(32.W))
  val rScissorX = RegInit(0.S(32.W))
  val rScissorY = RegInit(0.S(32.W))
  val rScissorW = RegInit(0xFFFF.U(32.W))
  val rScissorH = RegInit(0xFFFF.U(32.W))
  val rInterp = RegInit(false.B)
  val rInterp2 = RegInit(false.B)
  val rBiasSlope = RegInit(false.B)
  val rNoPersp0 = RegInit(false.B)
  val rNoPersp1 = RegInit(false.B)
  val rCentroid0 = RegInit(false.B)
  val rCentroid1 = RegInit(false.B)
  val rInterp3 = RegInit(false.B)
  val rInterp4 = RegInit(false.B)
  val rNoPersp2 = RegInit(false.B)
  val rNoPersp3 = RegInit(false.B)
  val rCentroid2 = RegInit(false.B)
  val rCentroid3 = RegInit(false.B)
  val rSamples = RegInit(1.U(4.W))
  val rDeriv = RegInit(false.B)
  val rPrimKind = RegInit(0.U(2.W))
  val rPolygonMode = RegInit(0.U(2.W))
  val rPointSizeVertex = RegInit(false.B)
  val rPerTriangleScissor = RegInit(false.B)
  val rPointSize = RegInit(65536.U(32.W))
  val rLineWidth = RegInit(65536.U(32.W))
  val rSampleShading = RegInit(false.B)
  val rShadedSamples = RegInit(0.U(4.W))
  val rasterStart = RegInit(false.B)
  rasterStart := false.B
  val rasterDone = RegInit(false.B)
  val rasterFault = RegInit(0.U(8.W))

  // G6.1 primitive assembler configuration/status (0x2000 window).
  val asmInBase = RegInit(0.U(32.W))
  val asmVCount = RegInit(0.U(32.W))
  val asmInStride = RegInit(0.U(32.W))
  val asmTriBase = RegInit(0.U(32.W))
  val asmPrimCountAddr = RegInit(0.U(32.W))
  val asmTvBase = RegInit(0.U(32.W))
  val asmVpX = RegInit(0.S(32.W))
  val asmVpY = RegInit(0.S(32.W))
  val asmVpW = RegInit(128.S(32.W))
  val asmVpH = RegInit(128.S(32.W))
  val asmDepthMin = RegInit(0.S(32.W))
  val asmDepthMax = RegInit(1.S(32.W))
  val asmCull = RegInit(0.U(2.W))
  val asmFrontCcw = RegInit(false.B)
  val asmProvoking = RegInit(1.U(1.W))
  val asmGuard = RegInit(2.U(4.W))
  val asmPayloadOff = RegInit(0.U(16.W))
  val asmAttrOff = RegInit(0.U(16.W))
  val asmAttr2Off = RegInit(0.U(16.W))
  val asmAttr3Off = RegInit(0.U(16.W))
  val asmAttr4Off = RegInit(0.U(16.W))
  val asmAttr16 = RegInit(0.U(4.W))
  val asmClipCount = RegInit(0.U(4.W))
  val asmCullCount = RegInit(0.U(4.W))
  val asmClipOff = RegInit(0.U(10.W))
  val asmCullOff = RegInit(0.U(10.W))
  val asmPointSizeOff = RegInit(0.U(16.W))
  val asmVpIndexOff = RegInit(0.U(16.W))
  val asmVpCount = RegInit(0.U(5.W))
  val asmVpTable = RegInit(0.U(32.W))
  val asmTopology = RegInit(0.U(4.W))
  val asmPrimCount = RegInit(0.U(32.W))
  val asmInputCount = RegInit(0.U(32.W))
  val asmIndexed = RegInit(false.B)
  val asmIndexBase = RegInit(0.U(32.W))
  val asmIndexFormat = RegInit(0.U(2.W))
  val asmIndexFirst = RegInit(0.U(32.W))
  val asmVertexOffset = RegInit(0.S(32.W))
  val asmVertexBaseIndex = RegInit(0.U(32.W))
  val asmRestart = RegInit(false.B)
  val asmDepthClamp = RegInit(false.B)
  val asmNegativeOneToOne = RegInit(false.B)
  val asmInstanceCount = RegInit(1.U(32.W))
  val asmInstanceStride = RegInit(0.U(32.W))
  val asmStart = RegInit(false.B)
  asmStart := false.B
  val asmDone = RegInit(false.B)
  val asmFault = RegInit(0.U(8.W))

  // ROP configuration, start pulse and completion.
  val ropFragBase = RegInit(0.U(32.W))
  val ropColorBase = RegInit(0.U(32.W))
  val ropDepthBase = RegInit(0.U(32.W))
  val ropFragCount = RegInit(0.U(32.W))
  val ropWidth = RegInit(128.U(32.W))
  val ropHeight = RegInit(128.U(32.W))
  val ropDepthEnable = RegInit(false.B)
  val ropDepthWrite = RegInit(false.B)
  val ropDepthFunc = RegInit(0.U(3.W))
  val ropBlendMode = RegInit(0.U(4.W))
  val ropWriteMask = RegInit(0xF.U(4.W))
  // G6.4 ROP v2 configuration (host MMIO only).
  val ropColorFormat = RegInit(0.U(6.W))
  val ropDepthFormat = RegInit(0.U(3.W))
  val ropStencilEnable = RegInit(false.B)
  val ropStencilFunc = RegInit(0.U(3.W))
  val ropStencilRef = RegInit(0.U(8.W))
  val ropStencilReadMask = RegInit(0xFF.U(8.W))
  val ropStencilWriteMask = RegInit(0xFF.U(8.W))
  val ropStencilSfail = RegInit(0.U(3.W))
  val ropStencilZfail = RegInit(0.U(3.W))
  val ropStencilZpass = RegInit(0.U(3.W))
  val ropStencilBase = RegInit(0.U(32.W))
  val ropClearMask = RegInit(0.U(3.W))
  val ropClearColor0 = RegInit(0.U(32.W))
  val ropClearColor1 = RegInit(0.U(32.W))
  val ropClearColor0Hi = RegInit(0.U(32.W))
  val ropClearColor1Hi = RegInit(0.U(32.W))
  val ropClearDepth = RegInit(0.U(32.W))
  val ropClearStencil = RegInit(0.U(8.W))
  val ropSamples = RegInit(1.U(4.W))
  val ropSampleMask = RegInit(0xFF.U(8.W))
  val ropAlphaToCoverage = RegInit(false.B)
  val ropAlphaToOne = RegInit(false.B)
  val ropResolveBase = RegInit(0.U(32.W))
  val ropResolveBase1 = RegInit(0.U(32.W))
  val ropResolveBase2 = RegInit(0.U(32.W))
  val ropResolveBase3 = RegInit(0.U(32.W))
  val ropResolveEnable = RegInit(false.B)
  // G6.3 early-Z pass control (host MMIO path).
  val ropEarlyZ = RegInit(false.B)
  val ropCountOut = RegInit(0.U(32.W))
  val ropEzTested = RegInit(0.U(32.W))
  val ropEzRejected = RegInit(0.U(32.W))
  val ropEzShaded = RegInit(0.U(32.W))
  val ropEzCycles = RegInit(0.U(32.W))
  // G6.3b depth state and Hi-Z counters.
  val ropDepthBoundsEnable = RegInit(false.B)
  val ropDepthBoundsMin = RegInit(0.U(32.W))
  val ropDepthBoundsMax = RegInit("hFFFFFFFF".U(32.W))
  val ropDepthBias = RegInit(0.S(32.W))
  val ropHizEnable = RegInit(false.B)
  val ropHizTiles = RegInit(0.U(32.W))
  val ropHizTilesRejected = RegInit(0.U(32.W))
  val ropHizFragsSkipped = RegInit(0.U(32.W))
  val ropHizCycles = RegInit(0.U(32.W))
  val ropHizL1Tiles = RegInit(0.U(32.W))
  val ropHizL1TilesRejected = RegInit(0.U(32.W))
  val ropHizL2Tiles = RegInit(0.U(32.W))
  val ropHizL2TilesRejected = RegInit(0.U(32.W))
  val ropHizLevels = RegInit(0.U(32.W))
  // G6.9 MRT state (target 0 uses the legacy registers above).
  val ropColorCount = RegInit(1.U(3.W))
  val ropColorBase1 = RegInit(0.U(32.W))
  val ropColorBase2 = RegInit(0.U(32.W))
  val ropColorBase3 = RegInit(0.U(32.W))
  val ropColorFormat1 = RegInit(0.U(6.W))
  val ropColorFormat2 = RegInit(0.U(6.W))
  val ropColorFormat3 = RegInit(0.U(6.W))
  val ropBlendMode1 = RegInit(0.U(4.W))
  val ropBlendMode2 = RegInit(0.U(4.W))
  val ropBlendMode3 = RegInit(0.U(4.W))
  // Default-profile extended blend/logic/dual-source window (0x2900..0x291c).
  val ropBlendCtlRaw = RegInit(0.U(32.W))
  val ropBlendConst0 = RegInit(0.U(32.W))
  val ropBlendConst1 = RegInit(0.U(32.W))
  val ropBlendCfg0 = RegInit(0.U(32.W))
  val ropBlendCfg1 = RegInit(0.U(32.W))
  val ropBlendCfg2 = RegInit(0.U(32.W))
  val ropBlendCfg3 = RegInit(0.U(32.W))
  val ropWriteMask1 = RegInit(0xF.U(4.W))
  val ropWriteMask2 = RegInit(0xF.U(4.W))
  val ropWriteMask3 = RegInit(0xF.U(4.W))
  val ropClearColor0_1 = RegInit(0.U(32.W))
  val ropClearColor0_2 = RegInit(0.U(32.W))
  val ropClearColor0_3 = RegInit(0.U(32.W))
  // G6.9b occlusion-query counter address and last added count.
  val ropQueryAddr = RegInit(0.U(32.W))
  val ropQueryLast = RegInit(0.U(32.W))
  // Core pipeline-statistics query/hardware counter control (0x2c00 window).
  val psAddr = RegInit(0.U(32.W))
  val psMask = RegInit(0.U(11.W))
  val psKind = RegInit(0.U(2.W))
  val psZeroWords = RegInit(0.U(4.W))
  val psDone = RegInit(false.B)
  val psFault = RegInit(0.U(8.W))
  val psStartAdd = RegInit(false.B)
  val psStartZero = RegInit(false.B)
  val psClearPending = RegInit(false.B)
  psStartAdd := false.B
  psStartZero := false.B
  psClearPending := false.B
  // G6.5 depth/stencil resolve extension registers (0x049c..0x04a8).
  val ropResolveDepthMode = RegInit(0.U(3.W))
  val ropResolveStencilMode = RegInit(0.U(3.W))
  val ropResolveDepthBase = RegInit(0.U(32.W))
  val ropResolveStencilBase = RegInit(0.U(32.W))
  // G6.5j opt-in wide ROP profile selector (ROP_WIDE_CTL bits[1:0]) and
  // continuation group selector (ROP_WIDE2_CTL bits[1:0]).
  val ropWideMode = RegInit(0.U(2.W))
  val ropWideGroup = RegInit(0.U(2.W))
  val ropWide3Mode = RegInit(0.U(2.W))
  // G6.5j.4a/4c: raw ROP_WIDE4_CTL register. bits[1:0] are the 4x MSAA
  // early-Z selector, bits[3:2] the 8x MSAA normal-fragment selector and
  // bits[31:4] reserved (fault 3 under wide mode 1).
  val ropWide4CtlRaw = RegInit(0.U(32.W))
  val ropWide4Mode = ropWide4CtlRaw(1, 0)
  val ropWide4NormalMode = ropWide4CtlRaw(3, 2)
  val ropWide4Reserved = ropWide4CtlRaw(31, 4).orR
  // G6.5j.4b opt-in atomic colour RMW raw control/op registers (host window
  // always readable; only wired into the opt-in AURORA_ROP_ATOM ROP profile).
  val ropAtomCtlRaw = RegInit(0.U(32.W))
  val ropAtomOpRaw = RegInit(0.U(32.W))
  // Batch 13 G6 full-width ROP breadth raw window registers (host always
  // readable; wired only into the opt-in AURORA_ROP_WIDE ROP profile).
  val ropFullCtlRaw = RegInit(0.U(32.W))
  val ropFullBlend0Raw = RegInit(0.U(32.W))
  val ropFullBlend1Raw = RegInit(0.U(32.W))
  val ropFullBlend2Raw = RegInit(0.U(32.W))
  val ropFullBlend3Raw = RegInit(0.U(32.W))
  val ropFullConstRaw = RegInit(0.U(32.W))
  val ropFullPartialRaw = RegInit(0.U(32.W))
  val ropFullResolveRaw = RegInit(0.U(32.W))
  val ropStart = RegInit(false.B)
  ropStart := false.B
  val ropDone = RegInit(false.B)
  val ropFault = RegInit(0.U(8.W))
  val ropPassed = RegInit(0.U(32.W))

  // Command-processor configuration and status (CP MMIO window 0x0180..).
  // G7: the legacy registers address context 0; the per-context CSR bank at
  // 0x1350.. selects any hardware context and leaves context 0 untouched.
  val nCpCtx = c.cpContexts
  val cpCtxBits = log2Ceil(nCpCtx)
  val cpEnable = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpRingBase = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(c.addrBits.W))))
  val cpRingSize = RegInit(VecInit(Seq.fill(nCpCtx)(256.U(32.W))))
  val cpRingTail = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(32.W))))
  // G4.3: number of doorbells rung for each context. A doorbell write is the
  // producer's publication point: the coherent host-write aperture (see
  // `io.coh`) has already committed every ring word below the new tail to the
  // backing store by the time the MMIO store retires, so the CP's next ring
  // fetch observes them. This counter exposes the semantic for tests.
  val cpPublished = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(32.W))))
  val cpFenceSeq = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(64.W))))
  val cpIrqMask = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(4.W))))
  val cpPriority = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(2.W))))
  // G7.6 per-context hang threshold in CP cycles; 0 disables the watchdog.
  val cpWatchdog = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(32.W))))
  val cpPreempt = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpIrqClear = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpClearFault = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpCtxReset = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpCtxSel = RegInit(0.U(cpCtxBits.W))
  // A2f mid-workgroup compute checkpoint profile (0x1f80..0x1fff). Global
  // mode enable + per-context spill window; default all disabled so existing
  // WG-boundary preemption and every default cycle contract are unchanged.
  val a2fGlobalEn = RegInit(false.B)
  val a2fCtxSel = RegInit(0.U(cpCtxBits.W))
  val a2fCtxEnable = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val a2fSpillBase = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(c.addrBits.W))))
  val a2fSpillSize = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(32.W))))
  val a2fEvClear = WireDefault(false.B)
  val a2fLastCkptValid = RegInit(false.B)
  val a2fLastRestoreValid = RegInit(false.B)
  val a2fFaultLatched = RegInit(false.B)
  val a2fLastFaultCode = RegInit(0.U(8.W))
  val a2fLastFaultCtx = RegInit(0.U(8.W))
  val a2fLastCtx = RegInit(0.U(8.W))
  val a2fLastWg = RegInit(0.U(32.W))
  val a2fLastPc = RegInit(0.U(32.W))
  val a2fLastActive = RegInit(0.U(32.W))
  val a2fLastWarps = RegInit(0.U(4.W))
  val a2fCkptCount = RegInit(0.U(32.W))
  val a2fRestoreCount = RegInit(0.U(32.W))
  val a2fRejectCount = RegInit(0.U(32.W))
  val a2fFaultCount = RegInit(0.U(32.W))
  val a2fBytesSpilled = RegInit(0.U(32.W))
  val a2fBytesRestored = RegInit(0.U(32.W))
  val a2fLastCycles = RegInit(0.U(32.W))
  val a2fLastSmemWords = RegInit(0.U(32.W))
  val a2fLastStateWords = RegInit(0.U(32.W))
  val a2fLastSeq = RegInit(0.U(32.W))
  val a2fLastRestoreWg = RegInit(0.U(32.W))
  val a2fLastRestorePc = RegInit(0.U(32.W))
  val a2fLastFaultPc = RegInit(0.U(32.W))
  val a2fLastBase = RegInit(0.U(32.W))
  val a2fLastBaseHi = RegInit(0.U(32.W))
  val a2fLastBytes = RegInit(0.U(32.W))
  val a2fCtxCkptValid = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  // A1a CP-VM explicit shootdown pulses (host/MCU control; internal context
  // switch shootdowns are generated inside the CP).
  val cpVmFlushPulse = RegInit(false.B)
  val cpVmFlushAsidPulse = RegInit(false.B)
  val cpVmFlushAsidVal = RegInit(0.U(MMU.ASID_BITS.W))
  cpVmFlushPulse := false.B
  cpVmFlushAsidPulse := false.B
  // G7.2: per-context GPU page-table state, selected by CP_CTX_SEL and
  // programmed by the host or MCU. The CP muxes the active context's state
  // onto the CU MMUs when a ring is enabled and a context requests it.
  val cpPtEnable = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  val cpPtSatp = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(64.W))))
  val cpPtVmid = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(8.W))))
  // A1b additive packet-stream framing mode per context (reset default legacy).
  val cpRingMode = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  // A1c dedicated queue-engine class per context (reset default shared/legacy).
  val cpEngine = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(2.W))))
  for (i <- 0 until nCpCtx) {
    cpIrqClear(i) := false.B
    cpClearFault(i) := false.B
    cpCtxReset(i) := false.B
  }

  // The MCU can own the CP configuration (context/scheduler handover). The
  // host keeps the shadow registers and can take ownership back at any time;
  // CP status/head/fence-ack/IRQ/fault always come from the live CP.
  val mcuOwnsCp = mcu.io.cpOwner
  for (i <- 0 until nCpCtx) {
    cp.io.rings(i).enable := Mux(mcuOwnsCp, mcu.io.cp.rings(i).enable, cpEnable(i))
    cp.io.rings(i).base := Mux(mcuOwnsCp, mcu.io.cp.rings(i).base, cpRingBase(i))
    cp.io.rings(i).size := Mux(mcuOwnsCp, mcu.io.cp.rings(i).size, cpRingSize(i))
    cp.io.rings(i).tail := Mux(mcuOwnsCp, mcu.io.cp.rings(i).tail, cpRingTail(i))
    cp.io.rings(i).fenceSeq := Mux(mcuOwnsCp, mcu.io.cp.rings(i).fenceSeq, cpFenceSeq(i))
    cp.io.rings(i).irqMask := Mux(mcuOwnsCp, mcu.io.cp.rings(i).irqMask, cpIrqMask(i))
    cp.io.rings(i).priority := Mux(mcuOwnsCp, mcu.io.cp.rings(i).priority, cpPriority(i))
    cp.io.rings(i).watchdog :=
      Mux(mcuOwnsCp, mcu.io.cp.rings(i).watchdog, cpWatchdog(i))
    cp.io.rings(i).preempt := Mux(mcuOwnsCp, mcu.io.cp.rings(i).preempt, cpPreempt(i))
    cp.io.rings(i).irqClear :=
      Mux(mcuOwnsCp, mcu.io.cp.rings(i).irqClear, cpIrqClear(i))
    cp.io.rings(i).clearFault :=
      Mux(mcuOwnsCp, mcu.io.cp.rings(i).clearFault, cpClearFault(i))
    cp.io.rings(i).reset := Mux(mcuOwnsCp, mcu.io.cp.rings(i).reset, cpCtxReset(i))
    cp.io.rings(i).ptEnable :=
      Mux(mcuOwnsCp, mcu.io.cp.rings(i).ptEnable, cpPtEnable(i))
    cp.io.rings(i).ptSatp := Mux(mcuOwnsCp, mcu.io.cp.rings(i).ptSatp, cpPtSatp(i))
    cp.io.rings(i).ptVmid := Mux(mcuOwnsCp, mcu.io.cp.rings(i).ptVmid, cpPtVmid(i))
    cp.io.rings(i).packetMode :=
      Mux(mcuOwnsCp, mcu.io.cp.rings(i).packetMode, cpRingMode(i))
    cp.io.rings(i).engine :=
      Mux(mcuOwnsCp, mcu.io.cp.rings(i).engine, cpEngine(i))
    cp.io.rings(i).ckptEnable := a2fGlobalEn && a2fCtxEnable(i)
    cp.io.rings(i).ckptSpillBase := a2fSpillBase(i)
    cp.io.rings(i).ckptSpillSize := a2fSpillSize(i)
  }
  // The ring path owns launch/raster/ROP when any hardware context is
  // enabled; with all contexts disabled the legacy host path is selected,
  // exactly as CP_ENABLE=0 did in the single-ring build.
  val cpEnableSrc = cp.io.rings.map(_.enable).reduce(_ || _)
  cp.io.clockCount := cycle

  // The CP retires a fence immediately, but the fence must not become visible
  // to the host/MCU before the L2 has written its dirty lines back: the CP
  // TIMESTAMP write and the kernel's output live in the L2. `cpFenceVisible`
  // is the released per-context view; the release happens on `l2FlushDone`.
  val cpFenceVisible = RegInit(VecInit(Seq.fill(nCpCtx)(0.U(64.W))))

  for (i <- 0 until nCpCtx) {
    mcu.io.cpStatus.rings(i) := cp.io.ringStatus(i)
    mcu.io.cpStatus.rings(i).fenceAck := cpFenceVisible(i)
    mcu.io.cpStatus.preemptProgress(i) := cp.io.preemptProgress(i)
    mcu.io.cpStatus.preemptSavedWg(i) := cp.io.preemptSavedWg(i)
    mcu.io.cpStatus.preemptStatus(i) := cp.io.preemptStatus(i)
    mcu.io.cpStatus.preemptCycles(i) := cp.io.preemptCycles(i)
  }
  mcu.io.cpStatus.ropPassed := cp.io.ropPassed
  mcu.io.cpStatus.activeCtx := cp.io.activeCtx

  // MMU configuration (MMIO window 0x01e0..0x01f8), broadcast to every CU's
  // MMU and fault record. The host must only write these while the GPU is
  // quiescent; MMU_FLUSH is a one-cycle pulse and does not abort an in-flight
  // page walk (docs/mmu-integration.md §2.6).
  val mmuEnable = RegInit(false.B)
  val mmuSatpLo = RegInit(0.U(32.W))
  val mmuSatpHi = RegInit(0.U(32.W))
  val mmuFlush = RegInit(false.B)
  mmuFlush := false.B
  val mmuSatp = Cat(mmuSatpHi, mmuSatpLo)
  // MMU v2 privilege/SUM/MXR mode and address-space shootdown (docs §3.5).
  val mmuPriv = RegInit(0.U(3.W))
  val mmuFlushAsid = RegInit(false.B)
  mmuFlushAsid := false.B
  val mmuFlushAsidVal = RegInit(0.U(MMU.ASID_BITS.W))
  // A1d shared-hierarchy control pulses and global host-path VMID.
  val shFlushAllPulse = RegInit(false.B)
  shFlushAllPulse := false.B
  val shFlushAsidPulse = RegInit(false.B)
  shFlushAsidPulse := false.B
  val shFlushAsidVal = RegInit(0.U(MMU.ASID_BITS.W))
  val shFlushVmidPulse = RegInit(false.B)
  shFlushVmidPulse := false.B
  val shFlushVmidVal = RegInit(0.U(8.W))
  val mmuVmid = RegInit(0.U(8.W))
  // G6.6q.4b opt-in texture-address MMU control (window 0x268c..0x26bf).
  val texMmuEnable = RegInit(c.textureMmu.B)
  val texMmuFaultClear = RegInit(false.B)
  texMmuFaultClear := false.B
  if (c.textureMmu) {
    for (i <- 0 until c.numCU) {
      cus(i).io.texMmuCtl.get.enable := texMmuEnable
      cus(i).io.texMmuCtl.get.faultClear := texMmuFaultClear
    }
  }
  // G4.4 bounded two-stage translation controls (window 0x1d80..0x1def).
  val tsMmuEnable = RegInit(false.B)
  val tsMmuNested = RegInit(false.B)
  val tsMmuSatpLo = RegInit(0.U(32.W))
  val tsMmuSatpHi = RegInit(0.U(32.W))
  val tsFlushPulse = RegInit(false.B)
  tsFlushPulse := false.B
  val tsFlushAsidPulse = RegInit(false.B)
  tsFlushAsidPulse := false.B
  val tsFlushAsidVal = RegInit(0.U(MMU.ASID_BITS.W))
  val tsMmuSatp = Cat(tsMmuSatpHi, tsMmuSatpLo)
  val tsConfigOk = (tsMmuSatp(63, 60) === 8.U) && !tsMmuSatp(43, 28).orR
  val tsNestedActive =
    tsMmuEnable && tsMmuNested && tsConfigOk && !c.sharedMmu.B
  val anyMmuFlush = mmuFlush || shFlushAllPulse
  val anyMmuFlushAsid = mmuFlushAsid || shFlushAsidPulse
  val anyMmuFlushAsidVal =
    Mux(shFlushAsidPulse, shFlushAsidVal, mmuFlushAsidVal)
  val cpAutoFlushAsid = cp.io.mmuFlushAsid
  val cpAutoFlushAsidVal = cp.io.mmuFlushAsidVal
  val shAppliedFlush = WireDefault(false.B)
  val shAppliedFlushAsid = WireDefault(false.B)
  val shAppliedFlushAsidVal = WireDefault(0.U(MMU.ASID_BITS.W))
  val shAppliedFlushVmid = WireDefault(false.B)
  val shAppliedFlushVa = WireDefault(false.B)
  val shStats = WireDefault(0.U.asTypeOf(new SharedMmuStats))
  val shFlushBusy = WireDefault(false.B)
  // Register the shared-hierarchy drain-busy for the invalidation services:
  // their broadcast pulse feeds SharedMmu.io.flush, whose combinational
  // flushBusy includes that pulse. A direct connection would form a
  // combinational loop when the shared MMU and invalidation modules are
  // combined (the ATS/PRI profile); one-cycle deferral is equivalent because
  // the broadcast itself moves the service into its wait-ack state.
  val shFlushBusyInv =
    if (c.tlbInvalidation || c.atsPri) RegNext(shFlushBusy, false.B)
    else false.B

  // G4.4 continuation: opt-in bounded remote/device-TLB invalidation
  // protocol (window 0x2100..0x215f). Absent in the default build so its host
  // window reads zero and no path changes. When present, its broadcasts are
  // ORed into the existing CP/CU/graphics/shared-MMU and device-IOMMU flush
  // paths and completion waits for the device-IOMMU ack and any shared-MMU
  // applied shootdown while the module itself drains local busy state.
  val dtiWindowSel = io.host.addr >= HostRegs.DTLB_BASE.U(16.W) &&
    io.host.addr < HostRegs.DTLB_END.U(16.W)
  val dtiHostWr = io.host.valid && io.host.write && dtiWindowSel
  val dtiOff = io.host.addr - HostRegs.DTLB_BASE.U(16.W)
  val dtiHostAddr = dtiOff(6, 2)
  val dtiClientAck = WireDefault(false.B)
  val priClientAck = WireDefault(false.B)
  val tlbInvOpt: Option[TlbInvalidation] =
    if (c.tlbInvalidation) Some(Module(new TlbInvalidation(c))) else None
  val tlbInvBusy = tlbInvOpt.map(_.io.busy).getOrElse(false.B)
  // G4.4.4c opt-in bounded ATS/PRI-style page-request and invalidation
  // service (window 0x28c4..0x28ff). Absent in the default build: the window
  // reads zero, writes are ignored and no path changes. In the opt-in build
  // PRG descriptors produce ordered responses and PRGI descriptors broadcast
  // into the same CP/CU/graphics/shared-MMU/device-IOMMU flush paths, with
  // TlbInvalidation given start priority and the AtsPri invalidation owner
  // held as drain-busy while a PRGI flush is active.
  val atsPriWindowSel = io.host.addr >= HostRegs.ATSPRI_BASE.U(16.W) &&
    io.host.addr < HostRegs.ATSPRI_END.U(16.W)
  val atsPriHostWr = io.host.valid && io.host.write && atsPriWindowSel
  val atsPriOff = io.host.addr - HostRegs.ATSPRI_BASE.U(16.W)
  val atsPriHostAddr = atsPriOff(6, 2)
  val atsPriOpt: Option[AtsPriIoProvider] =
    if (c.vaiommu) Some(Module(new AtsPriVai(c)))
    else if (c.atsPri) Some(Module(new AtsPri(c))) else None
  // G4.4.4d opt-in Vaiommu host window (free disjoint 0x2a80..0x2abf).
  val vaiWindowSel = io.host.addr >= HostRegs.VAIOMMU_BASE.U(16.W) &&
    io.host.addr < HostRegs.VAIOMMU_END.U(16.W)
  val vaiHostWr = io.host.valid && io.host.write && vaiWindowSel
  val vaiOff = io.host.addr - HostRegs.VAIOMMU_BASE.U(16.W)
  val vaiHostAddr = vaiOff(5, 2)
  vaiOpt.foreach { v =>
    v.io.hostWr := vaiHostWr
    v.io.hostAddr := vaiHostAddr
    v.io.hostWdata := io.host.wdata
    v.io.scanBeat.ready := true.B
  }
  val priInvAll = atsPriOpt.map(_.io.invAll).getOrElse(false.B)
  val priInvAsid = atsPriOpt.map(_.io.invAsid).getOrElse(false.B)
  val priInvAsidVal = atsPriOpt.map(_.io.invAsidVal)
    .getOrElse(0.U(MMU.ASID_BITS.W))
  val priInvVmid = atsPriOpt.map(_.io.invVmid).getOrElse(false.B)
  val priInvVmidVal = atsPriOpt.map(_.io.invVmidVal).getOrElse(0.U(8.W))
  val priInvVa = atsPriOpt.map(_.io.invVa).getOrElse(false.B)
  val priInvVaVal = atsPriOpt.map(_.io.invVaVal).getOrElse(0.U(64.W))
  val priInvVaPages = atsPriOpt.map(_.io.invVaPages).getOrElse(0.U(8.W))
  val priInvVaAsid = atsPriOpt.map(_.io.invVaAsid)
    .getOrElse(0.U(MMU.ASID_BITS.W))
  val priInvVaVmid = atsPriOpt.map(_.io.invVaVmid).getOrElse(0.U(8.W))
  val priInvActive = atsPriOpt.map(_.io.invActive).getOrElse(false.B)
  val dtiInvAll = tlbInvOpt.map(_.io.invAll).getOrElse(false.B)
  val dtiInvAsid = tlbInvOpt.map(_.io.invAsid).getOrElse(false.B)
  val dtiInvAsidVal = tlbInvOpt.map(_.io.invAsidVal)
    .getOrElse(0.U(MMU.ASID_BITS.W))
  val dtiInvVmid = tlbInvOpt.map(_.io.invVmid).getOrElse(false.B)
  val dtiInvVmidVal = tlbInvOpt.map(_.io.invVmidVal).getOrElse(0.U(8.W))
  val dtiInvVa = tlbInvOpt.map(_.io.invVa).getOrElse(false.B)
  val dtiInvVaVal = tlbInvOpt.map(_.io.invVaVal).getOrElse(0.U(64.W))
  val dtiInvVaPages = tlbInvOpt.map(_.io.invVaPages).getOrElse(0.U(8.W))
  val dtiInvVaAsid = tlbInvOpt.map(_.io.invVaAsid)
    .getOrElse(0.U(MMU.ASID_BITS.W))
  val dtiInvVaVmid = tlbInvOpt.map(_.io.invVaVmid).getOrElse(0.U(8.W))
  tlbInvOpt.foreach { d =>
    d.io.hostWr := dtiHostWr
    d.io.hostAddr := dtiHostAddr
    d.io.hostWdata := io.host.wdata
    d.io.localBusy := shFlushBusyInv || priInvActive
    d.io.localAck := dtiClientAck
  }
  atsPriOpt.foreach { a =>
    a.io.hostWr := atsPriHostWr
    a.io.hostAddr := atsPriHostAddr
    a.io.hostWdata := io.host.wdata
    a.io.prgReady := true.B
    a.io.invBusy := shFlushBusyInv
    a.io.invAck := priClientAck
    a.io.startBlock := tlbInvBusy
    // Defaults: translation and response sideband disabled unless the opt-in
    // vaiommu profile wires them to SharedMmu/Vaiommu below.
    a.io.xlateReqReady := false.B
    a.io.xlateRespValid := false.B
    a.io.xlateRespBits := 0.U.asTypeOf(new AtsPriXlateResp)
    a.io.vaiSatp1 := 0.U(64.W)
    a.io.vaiCtl := 0.U(10.W)
    if (c.vaiommu) {
      a.io.vaiSatp1 := vaiOpt.get.io.hostSatp1
      a.io.vaiCtl := vaiOpt.get.io.hostCtl
    }
  }
  // Engines without an exact VMID/VA-range filter (CP/CU/graphics per-engine
  // MMUs) conservatively widen VMID to flush-all and VA-range to flush-by-
  // ASID; the shared hierarchy receives the exact scope below. The MCU device
  // IOMMU has a 3-bit PASID: ASID/VA-range with an ASID below eight flushes
  // the matching PASID, otherwise it conservatively flushes all.
  val invAllAny = dtiInvAll || priInvAll
  val invAsidAny = dtiInvAsid || priInvAsid
  val invAsidValAny = Mux(dtiInvAsid, dtiInvAsidVal, priInvAsidVal)
  val invVmidAny = dtiInvVmid || priInvVmid
  val invVmidValAny = Mux(dtiInvVmid, dtiInvVmidVal, priInvVmidVal)
  val invVaAny = dtiInvVa || priInvVa
  val invVaValAny = Mux(dtiInvVa, dtiInvVaVal, priInvVaVal)
  val invVaPagesAny = Mux(dtiInvVa, dtiInvVaPages, priInvVaPages)
  val invVaAsidAny = Mux(dtiInvVa, dtiInvVaAsid, priInvVaAsid)
  val invVaVmidAny = Mux(dtiInvVa, dtiInvVaVmid, priInvVaVmid)
  val extAsidFor = Mux(invVaAny, invVaAsidAny, invAsidValAny)
  val extNonSharedAll = invAllAny || invVmidAny
  val extNonSharedAsid = invAsidAny || invVaAny
  val extIommuAll = invAllAny || invVmidAny ||
    (extNonSharedAsid && extAsidFor(8, 3) =/= 0.U)
  val extIommuPasid = extNonSharedAsid && extAsidFor(8, 3) === 0.U
  // G4.4.4a opt-in coherent I/O participant pulses (driven in the coordinator
  // block below; constant false when the profile is not built).
  val cohCpPulse = WireDefault(false.B)
  val cohMcuPulse = WireDefault(false.B)
  mcu.io.iommuInvAll := extIommuAll || cohMcuPulse
  mcu.io.iommuInvPasid := extIommuPasid
  mcu.io.iommuInvPasidVal := extAsidFor(2, 0)

  // A1a CP-VM unit shootdowns: host CP_VM_FLUSH/CP_VM_FLUSH_ASID, plus the
  // legacy global MMU_FLUSH/MMU_FLUSH_ASID pulses so a driver that keeps
  // using the old address-space shootdown window also invalidates CP TLB
  // entries for that ASID. A1d shared-window controls are aliases too.
  cp.io.vmFlush := cpVmFlushPulse || anyMmuFlush || extNonSharedAll ||
    cohCpPulse
  cp.io.vmFlushAsid := cpVmFlushAsidPulse || anyMmuFlushAsid ||
    extNonSharedAsid
  cp.io.vmFlushAsidVal := Mux(extNonSharedAsid, extAsidFor,
    Mux(cpVmFlushAsidPulse, cpVmFlushAsidVal, anyMmuFlushAsidVal))

  // A1d shared translation-service wiring: port 0 is the CP, ports 1..N are
  // the CUs. The service drains, invalidates and reports applied shootdowns;
  // its applied pulses broadcast back to the engines for I-cache/fault state.
  sharedMmuOpt.foreach { sh =>
    val mcuShFlush =
      if (c.mcuSharedMmu) mcu.io.iommuSharedFlush.get else false.B
    if (c.vaiommu) {
      sh.io.hwAd.get := vaiOpt.get.io.hwAd
      sh.io.hwAdAtomic.get := vaiOpt.get.io.hwAdAtomic
    }
    val mcuShFlushAsid =
      if (c.mcuSharedMmu) mcu.io.iommuSharedFlushAsid.get else false.B
    val mcuShFlushAsidVal =
      if (c.mcuSharedMmu) mcu.io.iommuSharedFlushAsidVal.get
      else 0.U(MMU.ASID_BITS.W)
    sh.io.flush := cpVmFlushPulse || anyMmuFlush || invAllAny || mcuShFlush
    sh.io.flushAsid := cpAutoFlushAsid || cpVmFlushAsidPulse ||
      anyMmuFlushAsid || invAsidAny || (mcuShFlushAsid && !mcuShFlush)
    sh.io.flushAsidVal := Mux(mcuShFlushAsid && !mcuShFlush,
      mcuShFlushAsidVal,
      Mux(invAsidAny, invAsidValAny,
        Mux(cpAutoFlushAsid, cpAutoFlushAsidVal,
          Mux(cpVmFlushAsidPulse, cpVmFlushAsidVal, anyMmuFlushAsidVal))))
    sh.io.flushVmid := shFlushVmidPulse || invVmidAny
    sh.io.flushVmidVal := Mux(invVmidAny, invVmidValAny, shFlushVmidVal)
    sh.io.flushVa := invVaAny
    sh.io.flushVaVal := invVaValAny
    sh.io.flushVaPages := invVaPagesAny
    sh.io.flushVaAsid := invVaAsidAny
    sh.io.flushVaVmid := invVaVmidAny
    val cpsreq = cp.io.sharedMmuReq.get
    val cpsresp = cp.io.sharedMmuResp.get
    sh.io.req(0).valid := cpsreq.valid
    sh.io.req(0).bits := cpsreq.bits
    cpsreq.ready := sh.io.req(0).ready
    cpsresp.valid := sh.io.resp(0).valid
    cpsresp.bits := sh.io.resp(0).bits
    sh.io.resp(0).ready := cpsresp.ready
    cp.io.sharedMmuStats.get := sh.io.portStats(0)
    for (i <- 0 until c.numCU) {
      val creq = cus(i).io.sharedMmuReq.get
      val cresp = cus(i).io.sharedMmuResp.get
      sh.io.req(1 + i).valid := creq.valid
      sh.io.req(1 + i).bits := creq.bits
      creq.ready := sh.io.req(1 + i).ready
      cresp.valid := sh.io.resp(1 + i).valid
      cresp.bits := sh.io.resp(1 + i).bits
      sh.io.resp(1 + i).ready := cresp.ready
      if (c.textureMmu) {
        cus(i).io.sharedMmuStats.get := sh.io.stats
      }
    }
    val gsreq = gfx.io.sharedMmuReq.get
    val gsresp = gfx.io.sharedMmuResp.get
    val gport = 1 + c.numCU
    sh.io.req(gport).valid := gsreq.valid
    sh.io.req(gport).bits := gsreq.bits
    gsreq.ready := sh.io.req(gport).ready
    gsresp.valid := sh.io.resp(gport).valid
    gsresp.bits := sh.io.resp(gport).bits
    sh.io.resp(gport).ready := gsresp.ready
    gfx.io.sharedMmuStats.get := sh.io.portStats(gport)
    if (c.mcuSharedMmu) {
      val mport = gport + 1
      val msreq = mcu.io.iommuSharedReq.get
      val msresp = mcu.io.iommuSharedResp.get
      sh.io.req(mport).valid := msreq.valid
      sh.io.req(mport).bits := msreq.bits
      msreq.ready := sh.io.req(mport).ready
      msresp.valid := sh.io.resp(mport).valid
      msresp.bits := sh.io.resp(mport).bits
      sh.io.resp(mport).ready := msresp.ready
    }
    if (c.vaiommu) {
      val pport = 1 + c.numCU + 1 + (if (c.mcuSharedMmu) 1 else 0)
      val a = atsPriOpt.get
      val xreq = sh.io.req(pport)
      val xresp = sh.io.resp(pport)
      xreq.valid := a.io.xlateReqValid
      xreq.bits.vaddr := a.io.xlateReqBits.va
      xreq.bits.write := a.io.xlateReqBits.write
      xreq.bits.exec := a.io.xlateReqBits.exec
      xreq.bits.user := a.io.xlateReqBits.user
      xreq.bits.satp := a.io.xlateReqBits.satp
      xreq.bits.enable := true.B
      xreq.bits.sum := a.io.xlateReqBits.sum
      xreq.bits.mxr := a.io.xlateReqBits.mxr
      xreq.bits.vmid := a.io.xlateReqBits.vmid
      xreq.bits.context := a.io.xlateReqBits.context
      xreq.bits.engine := a.io.xlateReqBits.engine
      a.io.xlateReqReady := xreq.ready
      a.io.xlateRespValid := xresp.valid
      a.io.xlateRespBits.paddr := xresp.bits.paddr
      a.io.xlateRespBits.fault := xresp.bits.fault
      a.io.xlateRespBits.faultCode := xresp.bits.faultCode
      xresp.ready := a.io.xlateRespReady
    }
    shAppliedFlush := sh.io.appliedFlush
    shAppliedFlushAsid := sh.io.appliedFlushAsid
    shAppliedFlushAsidVal := sh.io.appliedFlushAsidVal
    shAppliedFlushVmid := sh.io.appliedFlushVmid
    shAppliedFlushVa := sh.io.appliedFlushVa
    shStats := sh.io.stats
    shFlushBusy := sh.io.flushBusy
  }

  // Device-MMU/shared-hierarchy acknowledgement tracker for the opt-in
  // invalidation protocol. The direct per-engine flushes apply at the issue
  // clock edge; the MCU device IOMMU returns its flushAck one cycle later and
  // the shared hierarchy returns appliedFlush* after draining. A new issue
  // (including a retry) restarts the acknowledgement capture.
  val dtiIssue = dtiInvAll || dtiInvAsid || dtiInvVmid || dtiInvVa
  val dtiAckPend = RegInit(false.B)
  val dtiAckIommuSeen = RegInit(false.B)
  val dtiAckSharedSeen = RegInit(false.B)
  val dtiSharedApplied = shAppliedFlush || shAppliedFlushAsid ||
    shAppliedFlushVmid || shAppliedFlushVa
  when(dtiAckPend && !dtiIssue) {
    when(mcu.io.iommuInvAck) { dtiAckIommuSeen := true.B }
    when(!c.sharedMmu.B) { dtiAckSharedSeen := true.B }
    when(c.sharedMmu.B && dtiSharedApplied) { dtiAckSharedSeen := true.B }
    when(dtiAckIommuSeen && dtiAckSharedSeen) { dtiAckPend := false.B }
  }
  when(dtiIssue) {
    dtiAckPend := true.B
    dtiAckIommuSeen := false.B
    dtiAckSharedSeen := !c.sharedMmu.B
  }
  dtiClientAck := dtiAckPend && dtiAckIommuSeen && dtiAckSharedSeen

  // Parallel acknowledgement tracker for the opt-in ATS/PRI PRGI invalidation
  // owner. The top-level serializes it against TlbInvalidation (startBlock /
  // priInvActive) so the two queues never interleave broadcasts, and the
  // shared hierarchy returns appliedFlush* after draining.
  val priIssue = priInvAll || priInvAsid || priInvVmid || priInvVa
  val priAckPend = RegInit(false.B)
  val priAckIommuSeen = RegInit(false.B)
  val priAckSharedSeen = RegInit(false.B)
  when(priAckPend && !priIssue) {
    when(mcu.io.iommuInvAck) { priAckIommuSeen := true.B }
    when(!c.sharedMmu.B) { priAckSharedSeen := true.B }
    when(c.sharedMmu.B && dtiSharedApplied) { priAckSharedSeen := true.B }
    when(priAckIommuSeen && priAckSharedSeen) { priAckPend := false.B }
  }
  when(priIssue) {
    priAckPend := true.B
    priAckIommuSeen := false.B
    priAckSharedSeen := !c.sharedMmu.B
  }
  priClientAck := priAckPend && priAckIommuSeen && priAckSharedSeen

  // Sticky first page fault (cleared by MMU_FLUSH).
  val mmuFaultValid = RegInit(false.B)
  val mmuFaultCode = RegInit(0.U(8.W))
  val mmuFaultAddr = RegInit(0.U(64.W))
  val mmuFaultWrite = RegInit(false.B)
  val mmuFaultExec = RegInit(false.B)

  val cuMmuFaultValid = VecInit(
    if (c.useMmu) cus.map(_.io.mmuFault.get.valid) else Seq.fill(c.numCU)(false.B))
  val cuMmuFaultCode = VecInit(
    if (c.useMmu) cus.map(_.io.mmuFault.get.code) else Seq.fill(c.numCU)(0.U(8.W)))
  val cuMmuFaultAddr = VecInit(
    if (c.useMmu) cus.map(_.io.mmuFault.get.addr) else Seq.fill(c.numCU)(0.U(64.W)))
  val cuMmuFaultWrite = VecInit(
    if (c.useMmu) cus.map(_.io.mmuFault.get.write) else Seq.fill(c.numCU)(false.B))
  val cuMmuFaultExec = VecInit(
    if (c.useMmu) cus.map(_.io.mmuFault.get.exec) else Seq.fill(c.numCU)(false.B))
  val anyCuMmuFault = cuMmuFaultValid.asUInt.orR
  val cuMmuFaultSel = PriorityEncoder(cuMmuFaultValid.asUInt)
  when(!mmuFaultValid && anyCuMmuFault) {
    mmuFaultValid := true.B
    mmuFaultCode := cuMmuFaultCode(cuMmuFaultSel)
    mmuFaultAddr := cuMmuFaultAddr(cuMmuFaultSel)
    mmuFaultWrite := cuMmuFaultWrite(cuMmuFaultSel)
    mmuFaultExec := cuMmuFaultExec(cuMmuFaultSel)
  }
  when(anyMmuFlush || shAppliedFlush) { mmuFaultValid := false.B }

  // G7.2: when a hardware ring is enabled *and* at least one context has
  // translation enabled, the CP owns the MMU address space and drives the
  // active context's satp/enable plus switch shootdowns. Otherwise the legacy
  // global MMU_* window stays in effect, so a single-ring driver that used
  // MMU_ENABLE with the CP keeps its old behaviour and context 0's default
  // `ptEnable=0` preserves the legacy physical-address CP ABI.
  val cpPtAnyEnable = cp.io.rings.map(_.ptEnable).reduce(_ || _)
  val cpOwnsMmu = cpEnableSrc && cpPtAnyEnable
  // A4a/A1e: graphics-memory translation uses the same per-context PT record
  // as the CP/CU path while the ring path owns graphics; the legacy host
  // graphics path uses the global MMU_* window (MMU_ENABLE=0 at reset).
  gfx.io.enable := Mux(cpEnableSrc, cpOwnsMmu && cp.io.mmuEnable, mmuEnable)
  gfx.io.satp := Mux(cpEnableSrc, cp.io.mmuSatp, mmuSatp)
  gfx.io.vmid := Mux(cpEnableSrc, cp.io.mmuVmid, mmuVmid)
  gfx.io.context := Mux(cpEnableSrc, cp.io.activeCtx.pad(8), 0.U(8.W))
  gfx.io.flush := cpVmFlushPulse || anyMmuFlush || extNonSharedAll
  gfx.io.flushAsid := cpAutoFlushAsid || cpVmFlushAsidPulse ||
    anyMmuFlushAsid || extNonSharedAsid
  gfx.io.flushAsidVal := Mux(extNonSharedAsid, extAsidFor,
    Mux(cpAutoFlushAsid, cpAutoFlushAsidVal,
      Mux(cpVmFlushAsidPulse, cpVmFlushAsidVal, anyMmuFlushAsidVal)))
  gfx.io.s2Enable := tsMmuEnable
  gfx.io.s2Satp := tsMmuSatp
  gfx.io.nestedEnable := tsMmuNested
  gfx.io.tsFlush := tsFlushPulse
  gfx.io.tsFlushAsid := tsFlushAsidPulse
  gfx.io.tsFlushAsidVal := tsFlushAsidVal
  val gfxFaultClearPulse = RegInit(false.B)
  gfxFaultClearPulse := false.B
  gfx.io.faultClear := gfxFaultClearPulse || anyMmuFlush || shAppliedFlush
  raster.io.memFault := gfx.io.portFault(0)
  rop.io.memFault := gfx.io.portFault(1)
  asm.io.memFault := gfx.io.portFault(2)
  val cuFlushAsidPulse = WireDefault(false.B)
  cuFlushAsidPulse := Mux(cpOwnsMmu,
    cpAutoFlushAsid || anyMmuFlushAsid, anyMmuFlushAsid) ||
    shAppliedFlushAsid || extNonSharedAsid
  val cuFlushAsidVal = Mux(extNonSharedAsid, extAsidFor,
    Mux(shAppliedFlushAsid, shAppliedFlushAsidVal,
      Mux(cpOwnsMmu && cpAutoFlushAsid,
        cpAutoFlushAsidVal, anyMmuFlushAsidVal)))
  for (i <- 0 until c.numCU) {
    if (c.useMmu) {
      val cfg = cus(i).io.mmuCfg.get
      cfg.enable := Mux(cpOwnsMmu, cp.io.mmuEnable, mmuEnable)
      cfg.satp := Mux(cpOwnsMmu, cp.io.mmuSatp, mmuSatp)
      cfg.flush := anyMmuFlush || shAppliedFlush || extNonSharedAll
      cfg.user := mmuPriv(0)
      cfg.sum := mmuPriv(1)
      cfg.mxr := mmuPriv(2)
      cfg.flushAsid := cuFlushAsidPulse
      cfg.flushAsidVal := cuFlushAsidVal
      cfg.vmid := Mux(cpOwnsMmu, cp.io.mmuVmid, mmuVmid)
      cfg.context := i.U(8.W)
    }
  }

  // Lane coalescer control and diagnostics (docs/03-memory-model.md §3.2),
  // broadcast to every CU. The counters are free-running since reset; the host
  // samples them around a kernel to compare the serialised and coalesced
  // transaction counts.
  val coalesceEn = RegInit(c.coalesce.B)
  for (i <- 0 until c.numCU) { cus(i).io.coalesceEn := coalesceEn }
  val coalesceL1Req = (cus.map(_.io.l1Req).reduce(_ + _))(31, 0)
  val coalesceL1Line = (cus.map(_.io.l1Line).reduce(_ + _))(31, 0)
  val coalesceL1Mem = (cus.map(_.io.l1Mem).reduce(_ + _))(31, 0)

  val running = RegInit(false.B)
  val doneReg = RegInit(false.B)
  val faultReg = RegInit(false.B)
  val faultCode = RegInit(0.U(8.W))
  val irqEnable = RegInit(false.B)
  val nextWg = RegInit(0.U(32.W))
  val doneCnt = RegInit(0.U(32.W))
  val cuBusy = RegInit(VecInit(Seq.fill(c.numCU)(false.B)))
  dma.io.gpuBusyCompute :=
    running || cuBusy.asUInt.orR || cp.io.busy
  dma.io.gpuBusyGraphics :=
    raster.io.busy || rop.io.busy || asm.io.busy

  val launchCode = RegInit(0.U(32.W))
  val launchConst = RegInit(0.U(32.W))
  val launchGrid = RegInit(0.U(32.W))
  val launchBlock = RegInit(32.U(32.W))
  val launchGridX = RegInit(0.U(16.W))
  val launchGridY = RegInit(1.U(16.W))
  val launchGridZ = RegInit(1.U(16.W))
  val launchBlockX = RegInit(32.U(10.W))
  val launchBlockY = RegInit(1.U(10.W))
  val launchBlockZ = RegInit(1.U(10.W))
  val launchEntry = RegInit(0.U(32.W))

  // ----------------------------------------------------- L2 boundary release
  // Kernel/grid, raster, ROP and CP-fence completions are architectural
  // boundaries: the host may read device memory right after them, but a
  // write-back L2 may still hold dirty lines. The event is latched, a flush is
  // issued when the L2 is free, and the visible completion is released only
  // after `l2FlushDone`. With the L2 disabled the event is released
  // immediately. `l2FlushMask` snapshots which events the running flush
  // covers, so an event that arrives during the flush stays pending and
  // triggers a second flush.
  val l2PendKernel = RegInit(false.B)
  val l2PendRaster = RegInit(false.B)
  val l2PendRop = RegInit(false.B)
  val l2PendFence = RegInit(VecInit(Seq.fill(nCpCtx)(false.B)))
  // G4.3 GPU-scope fence requests. Each CU has at most one warp in `sFence`
  // (a fence blocks all warp issue in that CU), so a per-CU pending bit is
  // sufficient. A request that arrives while a flush is in flight stays
  // pending and is covered by a second flush.
  val gpuFenceReq = VecInit((0 until c.numCU).map(i => cus(i).io.gpuFenceReq)).asUInt
  val gpuFenceReqPrev = RegNext(gpuFenceReq, 0.U(c.numCU.W))
  val gpuFenceReqEdge = gpuFenceReq & ~gpuFenceReqPrev
  val gpuFencePend = RegInit(0.U(c.numCU.W))
  val gpuFenceAck = WireInit(0.U(c.numCU.W))
  val gpuFenceMask = RegInit(0.U(c.numCU.W))
  // G4.6 submission-boundary invalidation. The L1D is deliberately
  // non-coherent, so a new kernel launch drops the selected CU's L1D before
  // its first fetch. Host stores into shared memory have already been cleaned
  // and invalidated in the L2 by the host-write aperture, so this closes the
  // last stale-copy window without claiming a coherent L1.
  val submissionInvalidate = WireDefault(0.U(c.numCU.W))
  for (i <- 0 until c.numCU) {
    cus(i).io.gpuFenceAck := gpuFenceAck(i)
    cus(i).io.l1Invalidate := gpuFenceAck.asUInt.orR || submissionInvalidate(i)
  }
  // G4.4.4a opt-in bounded cross-engine coherent I/O invalidation and fence
  // broadcast coordinator (window 0x25a0..0x25ff). Absent in the default
  // build: the window reads zero, writes are ignored, no block ports are
  // added and every existing cycle contract is bit-identical. In the opt-in
  // build the coordinator dispatches one participant at a time in fixed
  // order CP -> CU group -> MCU -> DMA with ordered acknowledgements, and
  // FLUSH/FENCE first join the existing single-outstanding L2 flush sequencer
  // so dirty L2 lines reach the backing store before local caches drop them.
  val cohIoWindowSel = io.host.addr >= HostRegs.COH_IO_BASE.U(16.W) &&
    io.host.addr < HostRegs.COH_IO_END.U(16.W)
  val cohIoHostWr = io.host.valid && io.host.write && cohIoWindowSel
  val cohIoOff = io.host.addr - HostRegs.COH_IO_BASE.U(16.W)
  val cohIoHostAddr = cohIoOff(6, 2)
  val cohIoOpt: Option[CohIoCoordinator] =
    if (c.cohIo) Some(Module(new CohIoCoordinator(c))) else None
  val cohSnoopReq = cohIoOpt.map(_.io.snoopReq).getOrElse(false.B)
  val cohSnoopAddrOut = cohIoOpt.map(_.io.snoopAddrOut).getOrElse(0.U(c.addrBits.W))
  val fabricSnoopReqLive = c.cohFabric.B && cohSnoopReq
  val fabricSnoopOwns = fabricSnoopReqLive && !io.coh.valid
  fabricSnoopReqW := fabricSnoopReqLive
  fabricSnoopAddrW := cohSnoopAddrOut
  fabricSnoopOwnsW := fabricSnoopOwns
  val fabricSnoopDone = if (c.useL2) {
    val l2CohDone = l2.map(_.io.coh.done).getOrElse(true.B)
    val cbCohDone = compBackingOpt.map(_.io.cohDone).getOrElse(true.B)
    Mux(l2En, l2CohDone && cbCohDone, true.B)
  } else true.B
  val cohSnoopAck = c.cohFabric.B && fabricSnoopOwns && fabricSnoopDone
  val cohMstStart = cohIoOpt.map(_.io.mstStart).getOrElse(false.B)
  val cohMstBusy = cohIoOpt.map(_.io.mstBusy).getOrElse(false.B)
  val cohMstSel = cohIoOpt.map(_.io.mstSel).getOrElse(0.U(2.W))
  val cohMstCmd = cohIoOpt.map(_.io.mstCmd).getOrElse(0.U(2.W))
  val cohL2Req = cohIoOpt.map(_.io.l2FlushReq).getOrElse(false.B)
  val cohL2FlushDonePulse = RegInit(false.B)
  cohL2FlushDonePulse := false.B
  val l2Active = c.useL2.B && l2En

  // Ordered per-participant broadcast/acknowledgement adapters. Each master
  // receives the one-cycle start pulse while `cohMstBusy`/`cohMstSel` select
  // it, and returns a one-cycle acknowledgement only after its own operation
  // has applied (CP/CU idle-gated, CU caches flushed, MCU device IOMMU
  // flushed, DMA copy queues quiescent). A non-selected or aborted master's
  // pending state is cleared when the coordinator is no longer holding it.
  val cohCpStart = cohMstStart && cohMstSel === 0.U
  val cohCpPend = RegInit(false.B)
  val cohCpSeen = RegInit(false.B)
  val cohCpActive = cohMstBusy && cohMstSel === 0.U
  val cohCpAckFire = cohCpActive && cohCpPend && cohCpSeen
  when(cohCpStart) {
    cohCpPend := true.B
    cohCpSeen := false.B
    cohCpPulse := true.B
  }.elsewhen(!cohCpActive) {
    cohCpPend := false.B
    cohCpSeen := false.B
  }.elsewhen(cohCpPend && !cp.io.busy) {
    cohCpSeen := true.B
  }

  val cohCuStart = cohMstStart && cohMstSel === 1.U
  val cohCuActive = cohMstBusy && cohMstSel === 1.U
  val cohCuAckFire: Bool = if (c.cohIo) {
    val pend = RegInit(VecInit(Seq.fill(c.numCU)(false.B)))
    val done = RegInit(VecInit(Seq.fill(c.numCU)(false.B)))
    for (i <- 0 until c.numCU) {
      cus(i).io.cohInvalidate.get := cohCuStart
      when(cohCuStart) {
        pend(i) := true.B
        done(i) := false.B
      }.elsewhen(!cohCuActive) {
        pend(i) := false.B
        done(i) := false.B
      }.elsewhen(cus(i).io.cohAck.get) {
        done(i) := true.B
      }
    }
    val allAcked = (0 until c.numCU).map(i =>
      pend(i) && done(i) && !cuBusy(i)).reduce(_ && _)
    cohCuActive && allAcked
  } else false.B

  val cohMcuStart = cohMstStart && cohMstSel === 2.U
  val cohMcuActive = cohMstBusy && cohMstSel === 2.U
  val cohMcuAckFire: Bool = if (c.cohIo) {
    val pend = RegInit(false.B)
    val seen = RegInit(false.B)
    when(cohMcuStart) {
      pend := true.B
      seen := false.B
      cohMcuPulse := true.B
    }.elsewhen(!cohMcuActive) {
      pend := false.B
      seen := false.B
    }.elsewhen(pend && mcu.io.iommuInvAck) {
      seen := true.B
    }
    cohMcuActive && pend && seen
  } else false.B

  val cohDmaStart = cohMstStart && cohMstSel === 3.U
  val cohDmaActive = cohMstBusy && cohMstSel === 3.U
  val cohDmaAckFire: Bool = if (c.cohIo) {
    val pend = RegInit(false.B)
    val seen = RegInit(false.B)
    dma.io.cohInvalidate.get := cohDmaStart
    when(cohDmaStart) {
      pend := true.B
      seen := false.B
    }.elsewhen(!cohDmaActive) {
      pend := false.B
      seen := false.B
    }.elsewhen(pend && dma.io.cohAck.get) {
      seen := true.B
    }
    cohDmaActive && pend && seen
  } else false.B

  val cohMstAck = Mux(cohMstSel === 0.U, cohCpAckFire,
    Mux(cohMstSel === 1.U, cohCuAckFire,
      Mux(cohMstSel === 2.U, cohMcuAckFire, cohDmaAckFire)))
  cohIoOpt.foreach { coh =>
    coh.io.hostWr := cohIoHostWr
    coh.io.hostAddr := cohIoHostAddr
    coh.io.hostWdata := io.host.wdata
    coh.io.mstAck := cohMstAck
    coh.io.l2Active := l2Active
    coh.io.l2FlushAck := cohL2FlushDonePulse
    coh.io.fabricMode := fabricModeReg && c.cohFabric.B
    coh.io.snoopAddr := (if (c.addrBits > 40)
      Cat(0.U((c.addrBits - 40).W), fabricSnoopAddr64)
    else fabricSnoopAddr64)
    coh.io.snoopAck := cohSnoopAck
  }
  val cohIoIrq = cohIoOpt.map(_.io.irq).getOrElse(false.B)
  val atsPriIrq = atsPriOpt.map(_.io.irq).getOrElse(false.B)
  val vaiIrq = vaiOpt.map(_.io.irq).getOrElse(false.B)

  val l2InFlight = RegInit(false.B)
  val l2FlushMask = RegInit(0.U(6.W))
  val l2FenceMask = RegInit(0.U(nCpCtx.W))
  val l2FlushDoneSticky = RegInit(false.B)
  val cohL2Pending = cohL2Req && !cohL2FlushDonePulse
  val l2AnyPend = l2PendKernel || l2PendRaster || l2PendRop ||
    l2PendFence.asUInt.orR || gpuFencePend.orR || cohL2Pending
  val l2FlushStart = WireDefault(false.B)
  val l2HostFlush = WireDefault(false.B)
  val l2HostInvalidate = WireDefault(false.B)

  // G6.6q shared L1T control: global invalidation on TMU_CTL / L2 invalidate /
  // the dedicated shared control pulse, plus coherent line invalidation on
  // host coherent-write apertures and snooped device writes (CP COPY/FILL,
  // STG/ROP image writes) leaving the merged memory arbiter.  The shared cache
  // is deliberately retained across workgroup launches, so those write paths
  // are the coherence points.
  val sharedL1tCohPrev = RegInit(false.B)
  sharedL1tCohPrev := io.coh.valid
  val sharedL1tHostLineInv = io.coh.valid && !sharedL1tCohPrev
  val sharedL1tWriteSnoop = memPath.io.down.req.valid &&
    memPath.io.down.req.ready && memPath.io.down.req.bits.write
  val texMmuShootdown = if (c.textureMmu)
    anyMmuFlush || shAppliedFlush || extNonSharedAll || cuFlushAsidPulse
  else false.B
  val sharedL1tGlobalInv = tmuInvalidate || l2HostInvalidate ||
    sharedL1tCtlInvalidate || texMmuShootdown
  sharedTexOpt.foreach { st =>
    st.io.invalidate := sharedL1tGlobalInv
    st.io.invalidateAddr :=
      Mux(sharedL1tHostLineInv, io.coh.addr, memPath.io.down.req.bits.addr)
    st.io.invalidateAddrValid := sharedL1tHostLineInv || sharedL1tWriteSnoop
    st.io.invalidateAddrKind :=
      Mux(sharedL1tHostLineInv, 1.U(2.W), 2.U(2.W))
    st.io.perfClear := perfClear
  }
  sharedL0Opt.foreach { l0 =>
    l0.io.invalidate := sharedL1tGlobalInv
    l0.io.invalidateLocal := sharedL0tCtlInvalidate && !sharedL1tGlobalInv
    l0.io.invalidateAddr :=
      Mux(sharedL1tHostLineInv, io.coh.addr, memPath.io.down.req.bits.addr)
    l0.io.invalidateAddrValid := sharedL1tHostLineInv || sharedL1tWriteSnoop
    l0.io.invalidateAddrKind :=
      Mux(sharedL1tHostLineInv, 1.U(2.W), 2.U(2.W))
    l0.io.perfClear := perfClear
    val st = sharedTexOpt.get
    st.io.req(0).valid := l0.io.l1Req.valid
    st.io.req(0).bits := l0.io.l1Req.bits
    l0.io.l1Req.ready := st.io.req(0).ready
    l0.io.l1Resp.valid := st.io.resp(0).valid
    l0.io.l1Resp.bits := st.io.resp(0).bits
    st.io.resp(0).ready := l0.io.l1Resp.ready
    for (i <- 0 until c.numCU) {
      if (c.physicalTmus > 1) {
        for (j <- 0 until c.physicalTmus) {
          val pidx = i * c.physicalTmus + j
          val creq = cus(i).io.physSharedTexReq.get(j)
          val cresp = cus(i).io.physSharedTexResp.get(j)
          l0.io.req(pidx).valid := creq.valid
          l0.io.req(pidx).bits := creq.bits
          creq.ready := l0.io.req(pidx).ready
          cresp.valid := l0.io.resp(pidx).valid
          cresp.bits := l0.io.resp(pidx).bits
          l0.io.resp(pidx).ready := cresp.ready
          cus(i).io.physSharedTexStats.get(j) := l0.io.portStats(pidx)
        }
      } else {
        val creq = cus(i).io.sharedTexReq.get
        val cresp = cus(i).io.sharedTexResp.get
        l0.io.req(i).valid := creq.valid
        l0.io.req(i).bits := creq.bits
        creq.ready := l0.io.req(i).ready
        cresp.valid := l0.io.resp(i).valid
        cresp.bits := l0.io.resp(i).bits
        l0.io.resp(i).ready := cresp.ready
        cus(i).io.sharedTexStats.get := l0.io.portStats(i)
      }
    }
  }
  if (sharedL0Opt.isEmpty) {
    sharedTexOpt.foreach { st =>
      for (i <- 0 until c.numCU) {
        if (c.physicalTmus > 1) {
          for (j <- 0 until c.physicalTmus) {
            val pidx = i * c.physicalTmus + j
            val creq = cus(i).io.physSharedTexReq.get(j)
            val cresp = cus(i).io.physSharedTexResp.get(j)
            st.io.req(pidx).valid := creq.valid
            st.io.req(pidx).bits := creq.bits
            creq.ready := st.io.req(pidx).ready
            cresp.valid := st.io.resp(pidx).valid
            cresp.bits := st.io.resp(pidx).bits
            st.io.resp(pidx).ready := cresp.ready
            cus(i).io.physSharedTexStats.get(j) := st.io.portStats(pidx)
          }
        } else {
          val creq = cus(i).io.sharedTexReq.get
          val cresp = cus(i).io.sharedTexResp.get
          st.io.req(i).valid := creq.valid
          st.io.req(i).bits := creq.bits
          creq.ready := st.io.req(i).ready
          cresp.valid := st.io.resp(i).valid
          cresp.bits := st.io.resp(i).bits
          st.io.resp(i).ready := cresp.ready
          cus(i).io.sharedTexStats.get := st.io.portStats(i)
        }
      }
    }
  }
  // G6.6q.4a shared L0 instruction-line cache control and coherence.
  val sharedL0iCohPrev = RegInit(false.B)
  sharedL0iCohPrev := io.coh.valid
  val sharedL0iHostLineInv = io.coh.valid && !sharedL0iCohPrev
  val sharedL0iWriteSnoop = memPath.io.down.req.valid &&
    memPath.io.down.req.ready && memPath.io.down.req.bits.write
  val sharedL0iGlobalInv = l2HostInvalidate || sharedL0iCtlGlobal
  val sharedL0iLocalInv = sharedL0iCtlLocal && !sharedL0iGlobalInv
  val sharedL0iLineInvAddr =
    Mux(sharedL0iHostLineInv, io.coh.addr, memPath.io.down.req.bits.addr)
  val sharedL0iLineInvValid = sharedL0iHostLineInv || sharedL0iWriteSnoop
  val sharedL0iLineInvKind =
    Mux(sharedL0iHostLineInv, 1.U(2.W), 2.U(2.W))
  val sharedL0iHierGlobalInv = sharedL0iGlobalInv || sharedL0iCtlL1
  val sharedL0iReplayInv = sharedL0iGlobalInv || sharedL0iLocalInv
  sharedL0iOpt.foreach { l0i =>
    l0i.io.invalidate := sharedL0iGlobalInv
    l0i.io.invalidateLocal := sharedL0iLocalInv
    l0i.io.invalidateAddr := sharedL0iLineInvAddr
    l0i.io.invalidateAddrValid := sharedL0iLineInvValid
    l0i.io.invalidateAddrKind := sharedL0iLineInvKind
    l0i.io.perfClear := perfClear
    for (i <- 0 until c.numCU) {
      val creq = cus(i).io.sharedL0iReq.get
      val cresp = cus(i).io.sharedL0iResp.get
      l0i.io.req(i).valid := creq.valid
      l0i.io.req(i).bits := creq.bits
      creq.ready := l0i.io.req(i).ready
      cresp.valid := l0i.io.resp(i).valid
      cresp.bits := l0i.io.resp(i).bits
      l0i.io.resp(i).ready := cresp.ready
      cus(i).io.sharedL0iStats.get := l0i.io.portStats(i)
      if (c.sharedL0iHier) {
        cus(i).io.sharedL0iL1InvalidateGlobal.get := sharedL0iHierGlobalInv
        cus(i).io.sharedL0iL1InvalidateAddr.get := sharedL0iLineInvAddr
        cus(i).io.sharedL0iL1InvalidateAddrValid.get := sharedL0iLineInvValid
        cus(i).io.sharedL0iInvalidateDrop.get := sharedL0iReplayInv
      }
    }
  }
  val l2RawFlushDone = l2.map(_.io.flushDone).getOrElse(false.B)
  val l2RawFlushBusy = l2.map(_.io.flushBusy).getOrElse(false.B)
  val cbFlushWait = RegInit(false.B)
  val l2FlushDone = if (c.l2CompBacking) {
    val cb = compBackingOpt.get
    when(l2RawFlushDone && !cbFlushWait) {
      cbDrainStartPulse := true.B
      cbFlushWait := true.B
    }
    when(cbFlushWait && cb.io.drainDone) { cbFlushWait := false.B }
    cbFlushWait && cb.io.drainDone
  } else l2RawFlushDone
  val l2FlushBusy = l2RawFlushBusy ||
    (if (c.l2CompBacking) {
      compBackingOpt.get.io.drainBusy || cbFlushWait
    } else false.B)

  // MCU host windows: the original 16-register aperture at 0x02c0..0x02ff
  // plus the A2/A1c/A2b/A2c/A2d evidence windows. Host traffic is
  // gated into the MCU here; the top's CSR switch never sees these addresses.
  val dmaInGlobal =
    (io.host.addr >= HostRegs.DMA_BASE.U(16.W) &&
      io.host.addr < HostRegs.DMA_END.U(16.W)) ||
    (io.host.addr >= HostRegs.DMAQ_BASE.U(16.W) &&
      io.host.addr < HostRegs.DMAQ_END.U(16.W))
  dma.io.host.valid := io.host.valid && dmaInGlobal
  dma.io.host.write := io.host.write
  dma.io.host.addr := io.host.addr
  dma.io.host.wdata := io.host.wdata
  val pdmInGlobal =
    (io.host.addr >= HostRegs.A2H_BASE.U(16.W) &&
      io.host.addr < HostRegs.A2H_END.U(16.W)) ||
    (io.host.addr >= HostRegs.A2H_MV_BASE.U(16.W) &&
      io.host.addr < HostRegs.A2H_MV_END.U(16.W)) ||
    (io.host.addr >= HostRegs.CQ_BASE.U(16.W) &&
      io.host.addr < HostRegs.CQ_END.U(16.W))
  pdm.io.host.valid := io.host.valid && pdmInGlobal
  pdm.io.host.write := io.host.write
  pdm.io.host.addr := io.host.addr
  pdm.io.host.wdata := io.host.wdata
  val mcuSel = (io.host.addr >= HostRegs.MCU_BASE.U(16.W) &&
    io.host.addr < HostRegs.MCU_END.U(16.W)) ||
    (io.host.addr >= HostRegs.MCU_EXT_BASE.U(16.W) &&
      io.host.addr < HostRegs.MCU_EXT_END.U(16.W)) ||
    (io.host.addr >= HostRegs.MCU_SCHED_BASE.U(16.W) &&
      io.host.addr < HostRegs.MCU_SCHED_END.U(16.W)) ||
    (io.host.addr >= HostRegs.KCMD_BASE.U(16.W) &&
      io.host.addr < HostRegs.KCMD_END.U(16.W)) ||
    (io.host.addr >= HostRegs.A2B_BASE.U(16.W) &&
      io.host.addr < HostRegs.A2B_END.U(16.W)) ||
    (io.host.addr >= HostRegs.A2C_BASE.U(16.W) &&
      io.host.addr < HostRegs.A2C_END.U(16.W)) ||
    (io.host.addr >= HostRegs.A2D_BASE.U(16.W) &&
      io.host.addr < HostRegs.A2D_END.U(16.W)) ||
    (io.host.addr >= HostRegs.HWCQ_BASE.U(16.W) &&
      io.host.addr < HostRegs.HWCQ_END.U(16.W)) ||
    (io.host.addr >= HostRegs.EVQ_BASE.U(16.W) &&
      io.host.addr < HostRegs.EVQ_END.U(16.W)) ||
    (io.host.addr >= HostRegs.G74_BASE.U(16.W) &&
      io.host.addr < HostRegs.G74_END.U(16.W))
  mcu.io.host.valid := io.host.valid && mcuSel
  mcu.io.host.write := io.host.write
  mcu.io.host.addr := io.host.addr
  mcu.io.host.wdata := io.host.wdata

  // A2f mid-workgroup checkpoint handshake: broadcast the CP request/config to
  // every CU (only the CU with the live workgroup responds) and return the
  // accepting/rejecting CU's result to the CP. Spill data travels through each
  // CU's real spill memory master and the top arbiter/L2 path.
  val cpCkptActive = cpEnableSrc && cp.io.ckptReq
  for (i <- 0 until c.numCU) {
    cus(i).io.ckptReq := cpCkptActive
    cus(i).io.ckptSpillBase := cp.io.ckptSpillBase
    cus(i).io.ckptSpillSize := cp.io.ckptSpillSize
    cus(i).io.ckptCtx := cp.io.ckptCtx
  }
  val cuCkptDoneVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptDone))
  val cuCkptAcceptVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptAccept))
  val cuCkptFaultVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptFaultCode))
  val cuCkptBusyVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptBusy))
  val cuCkptMetaWgVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptMetaWg))
  val cuCkptMetaPcVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptMetaPc))
  val cuCkptMetaActiveVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptMetaActive))
  val cuCkptMetaWarpsVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptMetaWarps))
  val cuCkptMetaStateWordsVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptMetaStateWords))
  val cuCkptMetaSmemWordsVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptMetaSmemWords))
  val cuCkptMetaBytesVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptMetaBytes))
  val cuCkptMetaCyclesVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptMetaCycles))
  val cuCkptDoneAny = cuCkptDoneVec.asUInt.orR
  val cuCkptSel = PriorityEncoder(cuCkptDoneVec)
  cp.io.ckptDone := cuCkptDoneAny
  cp.io.ckptAccept := cuCkptAcceptVec(cuCkptSel)
  cp.io.ckptFaultCode := cuCkptFaultVec(cuCkptSel)
  cp.io.ckptBusy := cuCkptBusyVec.asUInt.orR
  val a2fBusyAny = cuCkptBusyVec.asUInt.orR
  val cuRestoreDoneVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptRestoreDone))
  val cuRestoreFaultVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptRestoreFault))
  val cuRestoreFaultCodeVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptRestoreFaultCode))
  val cuRestoreBytesVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptRestoreBytes))
  val cuRestoreWgVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptRestoreWg))
  val cuRestorePcVec = VecInit((0 until c.numCU).map(i => cus(i).io.ckptRestorePc))
  val cuRestoreDoneAny = cuRestoreDoneVec.asUInt.orR
  val cuRestoreFaultAny = cuRestoreFaultVec.asUInt.orR
  val cuRestoreDoneSel = PriorityEncoder(cuRestoreDoneVec)
  val cuRestoreFaultSel = PriorityEncoder(cuRestoreFaultVec)

  // A2f host-visible checkpoint metadata/fault evidence, latched from the CU
  // result pulses (stays sticky until A2F_CTL.bit1 or reset).
  when(a2fEvClear) {
    a2fLastCkptValid := false.B
    a2fLastRestoreValid := false.B
    a2fFaultLatched := false.B
    a2fLastFaultCode := 0.U
    a2fLastFaultCtx := 0.U
    a2fLastCtx := 0.U
    a2fLastWg := 0.U
    a2fLastPc := 0.U
    a2fLastActive := 0.U
    a2fLastWarps := 0.U
    a2fCkptCount := 0.U
    a2fRestoreCount := 0.U
    a2fRejectCount := 0.U
    a2fFaultCount := 0.U
    a2fBytesSpilled := 0.U
    a2fBytesRestored := 0.U
    a2fLastCycles := 0.U
    a2fLastSmemWords := 0.U
    a2fLastStateWords := 0.U
    a2fLastSeq := 0.U
    a2fLastRestoreWg := 0.U
    a2fLastRestorePc := 0.U
    a2fLastFaultPc := 0.U
    a2fLastBase := 0.U
    a2fLastBaseHi := 0.U
    a2fLastBytes := 0.U
    for (i <- 0 until nCpCtx) { a2fCtxCkptValid(i) := false.B }
  }.otherwise {
    for (i <- 0 until nCpCtx) {
      when(cp.io.rings(i).reset) { a2fCtxCkptValid(i) := false.B }
    }
    when(cuCkptDoneAny) {
      a2fLastCtx := cp.io.ckptCtx.pad(8)
      a2fLastWg := cuCkptMetaWgVec(cuCkptSel)
      a2fLastPc := cuCkptMetaPcVec(cuCkptSel)
      a2fLastActive := cuCkptMetaActiveVec(cuCkptSel)
      a2fLastWarps := cuCkptMetaWarpsVec(cuCkptSel)
      a2fLastSmemWords := cuCkptMetaSmemWordsVec(cuCkptSel)
      a2fLastStateWords := cuCkptMetaStateWordsVec(cuCkptSel)
      a2fLastCycles := cuCkptMetaCyclesVec(cuCkptSel)
      a2fLastBytes := cuCkptMetaBytesVec(cuCkptSel)
      when(cuCkptAcceptVec(cuCkptSel)) {
        a2fLastCkptValid := true.B
        a2fCkptCount := a2fCkptCount + 1.U
        a2fBytesSpilled := a2fBytesSpilled + cuCkptMetaBytesVec(cuCkptSel)
        a2fLastSeq := a2fLastSeq + 1.U
        a2fLastBase := cp.io.ckptSpillBase(31, 0)
        a2fLastBaseHi := (cp.io.ckptSpillBase >> 32).pad(32)
        for (i <- 0 until nCpCtx) {
          when(cp.io.ckptCtx === i.U) { a2fCtxCkptValid(i) := true.B }
        }
      }.otherwise {
        a2fRejectCount := a2fRejectCount + 1.U
        a2fFaultLatched := true.B
        a2fLastFaultCode := cuCkptFaultVec(cuCkptSel)
        a2fLastFaultCtx := cp.io.ckptCtx.pad(8)
        a2fLastFaultPc := cuCkptMetaPcVec(cuCkptSel)
      }
    }
    when(cuRestoreDoneAny) {
      a2fLastRestoreValid := true.B
      a2fRestoreCount := a2fRestoreCount + 1.U
      a2fBytesRestored := a2fBytesRestored + cuRestoreBytesVec(cuRestoreDoneSel)
      a2fLastRestoreWg := cuRestoreWgVec(cuRestoreDoneSel)
      a2fLastRestorePc := cuRestorePcVec(cuRestoreDoneSel)
      for (i <- 0 until nCpCtx) {
        when(cp.io.ckptCtx === i.U) { a2fCtxCkptValid(i) := false.B }
      }
    }
    when(cuRestoreFaultAny) {
      a2fLastRestoreValid := false.B
      a2fFaultCount := a2fFaultCount + 1.U
      a2fFaultLatched := true.B
      a2fLastFaultCode := 0x5e.U
      a2fLastFaultCtx := cp.io.ckptCtx.pad(8)
      a2fLastFaultPc := cuRestorePcVec(cuRestoreFaultSel)
      for (i <- 0 until nCpCtx) {
        when(cp.io.ckptCtx === i.U) { a2fCtxCkptValid(i) := false.B }
      }
    }
  }

  // An accepted mid-WG checkpoint halts the CU without a WgDone, so release
  // that CU's workgroup-busy slot for the next workgroup/context launch (the
  // halted state lives in the spill window until restore or a fresh launch).
  for (i <- 0 until c.numCU) {
    when(cus(i).io.ckptDone && cus(i).io.ckptAccept) { cuBusy(i) := false.B }
  }

  val a2fSelEn = a2fCtxEnable(a2fCtxSel)
  val a2fSelValid = a2fCtxCkptValid(a2fCtxSel)
  val a2fSelBase = a2fSpillBase(a2fCtxSel)
  val a2fSelSize = a2fSpillSize(a2fCtxSel)

  // A5d.2 runtime physical graphics/compute overlap control, evidence and
  // bounded same-line write hazard monitor (window 0x2360..0x23bf).
  val a5d2Enable = RegInit(false.B)
  val a5d2Rejects = RegInit(0.U(32.W))
  val a5d2Fault = RegInit(0.U(8.W))
  val a5d2LastReject = RegInit(0.U(4.W))
  val a5d2HazardSticky = RegInit(false.B)
  val a5d2HazardCount = RegInit(0.U(32.W))
  val a5d2HazardLine = RegInit(0.U(c.addrBits.W))
  val a5d2ClearPulse = WireDefault(false.B)
  val A5d2Track = 4
  val a5d2GfxValid = RegInit(VecInit(Seq.fill(A5d2Track)(false.B)))
  val a5d2GfxLine = RegInit(VecInit(Seq.fill(A5d2Track)(0.U(c.addrBits.W))))
  val a5d2CmpValid = RegInit(VecInit(Seq.fill(A5d2Track)(false.B)))
  val a5d2CmpLine = RegInit(VecInit(Seq.fill(A5d2Track)(0.U(c.addrBits.W))))
  val a5d2ParkedPrev = RegInit(false.B)
  val a5d2Parked = cp.io.overlapStats.parked
  val a5d2Active = a5d2Enable && a5d2Parked
  def lineOf(v: UInt): UInt = Cat(v(c.addrBits - 1, 6), 0.U(6.W))
  val a5d2CuWr = WireDefault(false.B)
  val a5d2CuWrLine = WireDefault(0.U(c.addrBits.W))
  for (i <- 0 until c.numCU) {
    when(arb.io.in(i).req.fire && arb.io.in(i).req.bits.write) {
      a5d2CuWr := true.B
      a5d2CuWrLine := lineOf(arb.io.in(i).req.bits.addr)
    }
  }
  // CU writes belong to the compute pipeline only while the compute engine
  // owns the current workgroup launch; otherwise they are graphics VS/FS
  // shader writes (e.g. fragment-buffer shading during a parked DRAW) and
  // must not be confused with compute-pipeline writes.
  val a5d2CuIsCompute = cp.io.overlapStats.computeLaunch
  val a5d2CmpWr = a5d2CuWr && a5d2CuIsCompute
  val a5d2CmpWrLine = a5d2CuWrLine
  val a5d2GfxSlotWr = WireDefault(false.B)
  val a5d2GfxSlotWrLine = WireDefault(0.U(c.addrBits.W))
  for (slot <- Seq(cuMasters + 2, cuMasters + 3, cuMasters + 6)) {
    when(arb.io.in(slot).req.fire && arb.io.in(slot).req.bits.write) {
      a5d2GfxSlotWr := true.B
      a5d2GfxSlotWrLine := lineOf(arb.io.in(slot).req.bits.addr)
    }
  }
  val a5d2GfxWr = a5d2GfxSlotWr || (a5d2CuWr && !a5d2CuIsCompute)
  val a5d2GfxWrLine =
    Mux(a5d2GfxSlotWr, a5d2GfxSlotWrLine, a5d2CuWrLine)
  val a5d2CmpHitGfx = a5d2Active && a5d2CmpWr &&
    VecInit((0 until A5d2Track).map(k =>
      a5d2GfxValid(k) && a5d2GfxLine(k) === a5d2CmpWrLine)).asUInt.orR
  val a5d2GfxHitCmp = a5d2Active && a5d2GfxWr &&
    VecInit((0 until A5d2Track).map(k =>
      a5d2CmpValid(k) && a5d2CmpLine(k) === a5d2GfxWrLine)).asUInt.orR
  val a5d2HazardNow = a5d2CmpHitGfx || a5d2GfxHitCmp
  val a5d2HazardLineNow =
    Mux(a5d2CmpHitGfx, a5d2CmpWrLine, a5d2GfxWrLine)
  val a5d2HazardPulse = a5d2HazardNow

  cp.io.overlapEnable := a5d2Enable
  cp.io.overlapHazard := a5d2HazardPulse
  cp.io.overlapHazardAddr := a5d2HazardLineNow
  cp.io.overlapClear := a5d2ClearPulse

  when(a5d2Active) {
    when(!a5d2ParkedPrev) {
      for (k <- 0 until A5d2Track) {
        a5d2GfxValid(k) := false.B
        a5d2CmpValid(k) := false.B
      }
      when(a5d2CmpWr) {
        a5d2CmpValid(0) := true.B
        a5d2CmpLine(0) := a5d2CmpWrLine
      }
      when(a5d2GfxWr) {
        a5d2GfxValid(0) := true.B
        a5d2GfxLine(0) := a5d2GfxWrLine
      }
    }.otherwise {
      when(a5d2CmpWr) {
        for (k <- (A5d2Track - 1) to 1 by -1) {
          a5d2CmpValid(k) := a5d2CmpValid(k - 1)
          a5d2CmpLine(k) := a5d2CmpLine(k - 1)
        }
        a5d2CmpValid(0) := true.B
        a5d2CmpLine(0) := a5d2CmpWrLine
      }
      when(a5d2GfxWr) {
        for (k <- (A5d2Track - 1) to 1 by -1) {
          a5d2GfxValid(k) := a5d2GfxValid(k - 1)
          a5d2GfxLine(k) := a5d2GfxLine(k - 1)
        }
        a5d2GfxValid(0) := true.B
        a5d2GfxLine(0) := a5d2GfxWrLine
      }
    }
  }.elsewhen(!a5d2Active) {
    for (k <- 0 until A5d2Track) {
      a5d2GfxValid(k) := false.B
      a5d2CmpValid(k) := false.B
    }
  }
  a5d2ParkedPrev := a5d2Parked
  when(a5d2HazardNow) {
    a5d2HazardCount := a5d2HazardCount + 1.U
    a5d2HazardLine := a5d2HazardLineNow
    a5d2HazardSticky := true.B
    a5d2Fault := 0x5f.U
  }
  when(a5d2ClearPulse) {
    a5d2Rejects := 0.U
    a5d2Fault := 0.U
    a5d2LastReject := 0.U
    a5d2HazardSticky := false.B
    a5d2HazardCount := 0.U
    a5d2HazardLine := 0.U
    for (k <- 0 until A5d2Track) {
      a5d2GfxValid(k) := false.B
      a5d2CmpValid(k) := false.B
    }
  }

  val a5d2Window = io.host.addr >= HostRegs.A5D2_BASE.U(16.W) &&
    io.host.addr < HostRegs.A5D2_END.U(16.W)
  val a5d2CtlWrite = io.host.valid && io.host.write &&
    io.host.addr === HostRegs.A5D2_CTL.U(16.W)
  val a5d2OtherWr = io.host.valid && io.host.write && a5d2Window &&
    io.host.addr =/= HostRegs.A5D2_CTL.U(16.W)
  val a5d2CtlReserved = a5d2CtlWrite && io.host.wdata(31, 2) =/= 0.U
  val a5d2CpBusy = cp.io.busy || cp.io.overlapStats.parked
  val a5d2CtlBusy = a5d2CtlWrite && !a5d2CtlReserved && a5d2CpBusy
  val a5d2RejectNow = a5d2CtlReserved || a5d2CtlBusy || a5d2OtherWr
  val a5d2RejectDetail = Mux(a5d2CtlReserved, 1.U(4.W),
    Mux(a5d2CtlBusy, 2.U(4.W), 3.U(4.W)))
  val a5d2HazardLine64 =
    Cat(0.U((64 - c.addrBits).W), a5d2HazardLine)
  val a5d2StatusWord = Cat(0.U(24.W),
    a5d2Rejects =/= 0.U,
    cp.io.overlapStats.overlapCycles =/= 0.U,
    a5d2HazardSticky,
    cp.io.overlapStats.cmpBusy,
    cp.io.overlapStats.gfxBusy,
    cp.io.overlapStats.gfxFixed,
    cp.io.overlapStats.parked,
    a5d2Enable)

  // Legacy CP reads address context 0; the G7 bank reads the selected context.
  val cp0Status = cp.io.ringStatus(0)
  val cpSelRing = cp.io.rings(cpCtxSel)
  val cpSelStatus = cp.io.ringStatus(cpCtxSel)
  val cpSelFaultEv = cp.io.faultEvidence(cpCtxSel)
  val cpPendingMask = VecInit((0 until nCpCtx).map(i =>
    cp.io.ringStatus(i).pending)).asUInt
  // Host register read mux.
  private def hostRdataLookup(): UInt = {
    val rdata = MuxLookup(io.host.addr, 0.U(32.W))(
    Seq(
      HostRegs.MAGIC.U(16.W) -> HostRegs.MAGIC_VALUE.U(32.W),
      HostRegs.VERSION.U(16.W) -> HostRegs.VERSION_VALUE.U(32.W),
      HostRegs.STATUS.U(16.W) -> Cat(0.U(29.W), faultReg, doneReg, running),
      HostRegs.CODE_ADDR.U(16.W) -> codeAddr,
      HostRegs.CONST_ADDR.U(16.W) -> constAddr,
      HostRegs.GRID.U(16.W) -> gridReg,
      HostRegs.BLOCK.U(16.W) -> blockReg,
      HostRegs.GRID_X.U(16.W) -> gridXReg,
      HostRegs.GRID_Y.U(16.W) -> gridYReg,
      HostRegs.GRID_Z.U(16.W) -> gridZReg,
      HostRegs.BLOCK_X.U(16.W) -> blockXReg,
      HostRegs.BLOCK_Y.U(16.W) -> blockYReg,
      HostRegs.BLOCK_Z.U(16.W) -> blockZReg,
      HostRegs.ENTRY.U(16.W) -> entryReg,
      HostRegs.FENCE_SEQ.U(16.W) -> fenceSeq,
      HostRegs.FENCE_ACK.U(16.W) -> fenceAck,
      HostRegs.IRQ_STATUS.U(16.W) -> Cat(0.U(30.W), faultReg, doneReg),
      HostRegs.FB_BASE.U(16.W) -> fbBase,
      HostRegs.FB_WIDTH.U(16.W) -> fbWidth,
      HostRegs.FB_HEIGHT.U(16.W) -> fbHeight,
      HostRegs.RASTER_VBASE.U(16.W) -> rVBase,
      HostRegs.RASTER_TRIS.U(16.W) -> rTris,
      HostRegs.RASTER_FBASE.U(16.W) -> rFBase,
      HostRegs.RASTER_COUNTADDR.U(16.W) -> rCountAddr,
      HostRegs.RASTER_WIDTH.U(16.W) -> rWidth,
      HostRegs.RASTER_HEIGHT.U(16.W) -> rHeight,
      HostRegs.RASTER_SCISSOR_X.U(16.W) -> rScissorX.asUInt,
      HostRegs.RASTER_SCISSOR_Y.U(16.W) -> rScissorY.asUInt,
      HostRegs.RASTER_SCISSOR_W.U(16.W) -> rScissorW,
      HostRegs.RASTER_SCISSOR_H.U(16.W) -> rScissorH,
      HostRegs.RASTER_INTERP.U(16.W) -> Cat(0.U(19.W), rBiasSlope,
        rCentroid3, rCentroid2,
        rNoPersp3, rNoPersp2, rInterp4, rInterp3,
        rCentroid1, rCentroid0, rNoPersp1, rNoPersp0, rInterp2, rInterp),
      HostRegs.RASTER_STATUS.U(16.W) -> Cat(0.U(29.W), rasterFault =/= 0.U, rasterDone, raster.io.busy),
      HostRegs.RASTER_COUNT.U(16.W) -> raster.io.fragCount,
      HostRegs.RASTER_DBG0.U(16.W) -> Cat(0.U(9.W), raster.io.dbgPending, raster.io.dbgState, 0.U(1.W)),
      HostRegs.RASTER_DBG1.U(16.W) -> Cat(raster.io.dbgCurY, raster.io.dbgCurX),
      HostRegs.RASTER_DBG2.U(16.W) -> Cat(raster.io.dbgMaxY, raster.io.dbgMaxX),
      HostRegs.RASTER_DBG3.U(16.W) -> raster.io.fragCount,
      HostRegs.RASTER_SAMPLES.U(16.W) -> Cat(0.U(28.W), rSamples),
      HostRegs.RASTER_DERIV.U(16.W) -> Cat(0.U(31.W), rDeriv),
      HostRegs.RASTER_PRIMKIND.U(16.W) -> Cat(0.U(30.W), rPrimKind),
      HostRegs.RASTER_POLYGON_MODE.U(16.W) -> Cat(0.U(30.W), rPolygonMode),
      HostRegs.RASTER_POINT_SIZE_VERTEX.U(16.W) -> Cat(0.U(31.W), rPointSizeVertex),
      HostRegs.RASTER_PER_TRIANGLE_SCISSOR.U(16.W) -> Cat(0.U(31.W), rPerTriangleScissor),
      HostRegs.ASM_VP_INDEX_OFF.U(16.W) -> Cat(0.U(16.W), asmVpIndexOff),
      HostRegs.ASM_VP_COUNT.U(16.W) -> Cat(0.U(27.W), asmVpCount),
      HostRegs.ASM_VP_TABLE.U(16.W) -> asmVpTable,
      HostRegs.RASTER_POINTSIZE.U(16.W) -> rPointSize,
      HostRegs.RASTER_LINEWIDTH.U(16.W) -> rLineWidth,
      HostRegs.RASTER_SAMPLE_SHADING.U(16.W) -> Cat(0.U(31.W), rSampleShading),
      HostRegs.RASTER_SHADED_SAMPLES.U(16.W) -> Cat(0.U(28.W), rShadedSamples),
      HostRegs.ASM_STATUS.U(16.W) -> Cat(0.U(29.W), asmFault =/= 0.U, asmDone, asm.io.busy),
      HostRegs.ASM_TRI_COUNT.U(16.W) -> asm.io.triCount,
      HostRegs.ASM_DBG.U(16.W) -> Cat(0.U(26.W), asm.io.dbgState),
      HostRegs.ARB_DBG.U(16.W) ->
        Cat(0.U(8.W), arb.io.dbgRespValid, arb.io.dbgOwner, arb.io.dbgBusy).pad(32),
      HostRegs.ROP_STATUS.U(16.W) -> Cat(0.U(29.W), ropFault =/= 0.U, ropDone, rop.io.busy),
      HostRegs.ROP_PASSED.U(16.W) -> ropPassed,
      HostRegs.ROP_FAULT.U(16.W) -> Cat(0.U(24.W), ropFault),
      HostRegs.ROP_COLOR_FORMAT.U(16.W) -> Cat(0.U(26.W), ropColorFormat),
      HostRegs.ROP_DEPTH_FORMAT.U(16.W) -> Cat(0.U(29.W), ropDepthFormat),
      HostRegs.ROP_STENCIL_ENABLE.U(16.W) -> Cat(0.U(31.W), ropStencilEnable),
      HostRegs.ROP_STENCIL_FUNC.U(16.W) ->
        Cat(0.U(5.W), ropStencilWriteMask, ropStencilReadMask,
            ropStencilRef, ropStencilFunc),
      HostRegs.ROP_STENCIL_OPS.U(16.W) ->
        Cat(0.U(23.W), ropStencilZpass, ropStencilZfail, ropStencilSfail),
      HostRegs.ROP_STENCIL_BASE.U(16.W) -> ropStencilBase,
      HostRegs.ROP_CLEAR.U(16.W) -> Cat(0.U(29.W), ropClearMask),
      HostRegs.ROP_CLEAR_COLOR0.U(16.W) -> ropClearColor0,
      HostRegs.ROP_CLEAR_COLOR1.U(16.W) -> ropClearColor1,
      HostRegs.ROP_CLEAR_COLOR0_HI.U(16.W) -> ropClearColor0Hi,
      HostRegs.ROP_CLEAR_COLOR1_HI.U(16.W) -> ropClearColor1Hi,
      HostRegs.ROP_CLEAR_DEPTH.U(16.W) -> ropClearDepth,
      HostRegs.ROP_CLEAR_STENCIL.U(16.W) -> Cat(0.U(24.W), ropClearStencil),
      HostRegs.ROP_CLEARED.U(16.W) -> rop.io.cleared,
      HostRegs.ROP_CLEAR_LINES.U(16.W) -> rop.io.clearLines,
      HostRegs.ROP_CYCLES.U(16.W) -> rop.io.cycles,
      HostRegs.ROP_EARLY_Z.U(16.W) -> Cat(0.U(31.W), ropEarlyZ),
      HostRegs.ROP_EZ_COUNT_OUT.U(16.W) -> ropCountOut,
      HostRegs.ROP_EZ_TESTED.U(16.W) -> ropEzTested,
      HostRegs.ROP_EZ_REJECTED.U(16.W) -> ropEzRejected,
      HostRegs.ROP_EZ_SHADED.U(16.W) -> ropEzShaded,
      HostRegs.ROP_EZ_CYCLES.U(16.W) -> ropEzCycles,
      HostRegs.ROP_DEPTH_BOUNDS.U(16.W) -> Cat(0.U(31.W), ropDepthBoundsEnable),
      HostRegs.ROP_DEPTH_BOUNDS_MIN.U(16.W) -> ropDepthBoundsMin,
      HostRegs.ROP_DEPTH_BOUNDS_MAX.U(16.W) -> ropDepthBoundsMax,
      HostRegs.ROP_DEPTH_BIAS.U(16.W) -> ropDepthBias.asUInt,
      HostRegs.ROP_HIZ.U(16.W) -> Cat(0.U(31.W), ropHizEnable),
      HostRegs.ROP_HIZ_TILES.U(16.W) -> ropHizTiles,
      HostRegs.ROP_HIZ_TILES_REJECTED.U(16.W) -> ropHizTilesRejected,
      HostRegs.ROP_HIZ_FRAGS_SKIPPED.U(16.W) -> ropHizFragsSkipped,
      HostRegs.ROP_HIZ_CYCLES.U(16.W) -> ropHizCycles,
      HostRegs.ROP_HIZ_L1_TILES.U(16.W) -> ropHizL1Tiles,
      HostRegs.ROP_HIZ_L1_TILES_REJECTED.U(16.W) -> ropHizL1TilesRejected,
      HostRegs.ROP_HIZ_L2_TILES.U(16.W) -> ropHizL2Tiles,
      HostRegs.ROP_HIZ_L2_TILES_REJECTED.U(16.W) -> ropHizL2TilesRejected,
      HostRegs.ROP_HIZ_LEVELS.U(16.W) -> ropHizLevels,
      HostRegs.ROP_SAMPLES.U(16.W) -> Cat(0.U(28.W), ropSamples),
      HostRegs.ROP_SAMPLE_MASK.U(16.W) -> Cat(0.U(24.W), ropSampleMask),
      HostRegs.ROP_COLOR_COUNT.U(16.W) -> Cat(0.U(29.W), ropColorCount),
      HostRegs.ROP_COLOR_BASE1.U(16.W) -> ropColorBase1,
      HostRegs.ROP_COLOR_BASE2.U(16.W) -> ropColorBase2,
      HostRegs.ROP_COLOR_BASE3.U(16.W) -> ropColorBase3,
      HostRegs.ROP_COLOR_FORMAT1.U(16.W) -> Cat(0.U(26.W), ropColorFormat1),
      HostRegs.ROP_COLOR_FORMAT2.U(16.W) -> Cat(0.U(26.W), ropColorFormat2),
      HostRegs.ROP_COLOR_FORMAT3.U(16.W) -> Cat(0.U(26.W), ropColorFormat3),
      HostRegs.ROP_BLEND_MODE1.U(16.W) -> Cat(0.U(28.W), ropBlendMode1),
      HostRegs.ROP_BLEND_MODE2.U(16.W) -> Cat(0.U(28.W), ropBlendMode2),
      HostRegs.ROP_BLEND_MODE3.U(16.W) -> Cat(0.U(28.W), ropBlendMode3),
      HostRegs.ROP_WRITE_MASK1.U(16.W) -> Cat(0.U(28.W), ropWriteMask1),
      HostRegs.ROP_WRITE_MASK2.U(16.W) -> Cat(0.U(28.W), ropWriteMask2),
      HostRegs.ROP_WRITE_MASK3.U(16.W) -> Cat(0.U(28.W), ropWriteMask3),
      HostRegs.ROP_CLEAR_COLOR0_1.U(16.W) -> ropClearColor0_1,
      HostRegs.ROP_CLEAR_COLOR0_2.U(16.W) -> ropClearColor0_2,
      HostRegs.ROP_CLEAR_COLOR0_3.U(16.W) -> ropClearColor0_3,
      HostRegs.ROP_RESOLVE_BASE1.U(16.W) -> ropResolveBase1,
      HostRegs.ROP_RESOLVE_BASE2.U(16.W) -> ropResolveBase2,
      HostRegs.ROP_RESOLVE_BASE3.U(16.W) -> ropResolveBase3,
      HostRegs.ROP_QUERY_ADDR.U(16.W) -> ropQueryAddr,
      HostRegs.ROP_QUERY_LAST.U(16.W) -> ropQueryLast,
      HostRegs.PS_ADDR.U(16.W) -> psAddr,
      HostRegs.PS_MASK.U(16.W) -> Cat(0.U(21.W), psMask),
      HostRegs.PS_KIND.U(16.W) -> Cat(0.U(30.W), psKind),
      HostRegs.PS_ZERO_WORDS.U(16.W) -> Cat(0.U(28.W), psZeroWords),
      HostRegs.PS_STATUS.U(16.W) ->
        Cat(0.U(16.W), psFault, 0.U(5.W), psFault =/= 0.U, psDone,
            pstats.io.busy),
      HostRegs.ROP_RESOLVE_DEPTH_MODE.U(16.W) ->
        Cat(0.U(29.W), ropResolveDepthMode),
      HostRegs.ROP_RESOLVE_STENCIL_MODE.U(16.W) ->
        Cat(0.U(29.W), ropResolveStencilMode),
      HostRegs.ROP_RESOLVE_DEPTH_BASE.U(16.W) -> ropResolveDepthBase,
      HostRegs.ROP_RESOLVE_STENCIL_BASE.U(16.W) -> ropResolveStencilBase,
      HostRegs.ROP_ALPHA_TO_COVERAGE.U(16.W) -> Cat(0.U(31.W), ropAlphaToCoverage),
      HostRegs.ROP_ALPHA_TO_ONE.U(16.W) -> Cat(0.U(31.W), ropAlphaToOne),
      // G6.5j wide ROP evidence window (0x1d80..0x1da4).
      HostRegs.ROP_WIDE_CFG.U(16.W) ->
        Cat(0.U(16.W), 2.U(8.W), 1.U(4.W),
            Mux(c.ropWide.B, 2.U(3.W), 1.U(3.W)), c.ropWide.B.asUInt),
      HostRegs.ROP_WIDE_CTL.U(16.W) -> Cat(0.U(30.W), ropWideMode),
      HostRegs.ROP_WIDE_JOBS.U(16.W) -> rop.io.wideJobs,
      HostRegs.ROP_WIDE_FAST_JOBS.U(16.W) -> rop.io.wideFastJobs,
      HostRegs.ROP_WIDE_PAIRS.U(16.W) -> rop.io.widePairs,
      HostRegs.ROP_WIDE_FAST_FRAGS.U(16.W) -> rop.io.wideFastFrags,
      HostRegs.ROP_WIDE_FALLBACK_FRAGS.U(16.W) -> rop.io.wideFallbackFrags,
      HostRegs.ROP_WIDE_HAZARD_PAIRS.U(16.W) -> rop.io.wideHazardPairs,
      HostRegs.ROP_WIDE_COLLISIONS.U(16.W) -> rop.io.wideCollisions,
      HostRegs.ROP_WIDE_COLOR_SKIPS.U(16.W) -> rop.io.wideColorSkips,
      // G6.5j continuation quad ROP window (0x20e0..0x20fc).
      HostRegs.ROP_WIDE2_CFG.U(16.W) ->
        Cat(0.U(16.W), 4.U(8.W), 1.U(4.W),
            Mux(c.ropWide.B, 4.U(3.W), 1.U(3.W)), c.ropWide.B.asUInt),
      HostRegs.ROP_WIDE2_CTL.U(16.W) -> Cat(0.U(30.W), ropWideGroup),
      HostRegs.ROP_WIDE2_FAST_JOBS.U(16.W) -> rop.io.wide2FastJobs,
      HostRegs.ROP_WIDE2_QUADS.U(16.W) -> rop.io.wide2Quads,
      HostRegs.ROP_WIDE2_FAST_FRAGS.U(16.W) -> rop.io.wide2FastFrags,
      HostRegs.ROP_WIDE2_FALLBACK_FRAGS.U(16.W) -> rop.io.wide2FallbackFrags,
      HostRegs.ROP_WIDE2_HAZARD_QUADS.U(16.W) -> rop.io.wide2HazardQuads,
      HostRegs.ROP_WIDE2_COLLISIONS.U(16.W) -> rop.io.wide2Collisions,
      // G6.5j.3 wide early-Z pairing window (0x2660..0x2684).
      HostRegs.ROP_WIDE3_CFG.U(16.W) ->
        Cat(0.U(16.W), 4.U(8.W), 1.U(4.W),
            Mux(c.ropWide.B, 4.U(3.W), 1.U(3.W)), c.ropWide.B.asUInt),
      HostRegs.ROP_WIDE3_CTL.U(16.W) -> Cat(0.U(30.W), ropWide3Mode),
      HostRegs.ROP_WIDE3_JOBS.U(16.W) -> rop.io.wide3Jobs,
      HostRegs.ROP_WIDE3_FAST_JOBS.U(16.W) -> rop.io.wide3FastJobs,
      HostRegs.ROP_WIDE3_GROUPS.U(16.W) -> rop.io.wide3Groups,
      HostRegs.ROP_WIDE3_FAST_FRAGS.U(16.W) -> rop.io.wide3FastFrags,
      HostRegs.ROP_WIDE3_PASSED_FRAGS.U(16.W) -> rop.io.wide3PassedFrags,
      HostRegs.ROP_WIDE3_FALLBACK_FRAGS.U(16.W) -> rop.io.wide3FallbackFrags,
      HostRegs.ROP_WIDE3_HAZARD_GROUPS.U(16.W) -> rop.io.wide3HazardGroups,
      HostRegs.ROP_WIDE3_COLLISIONS.U(16.W) -> rop.io.wide3Collisions,
      // G6.5j.4a wide 4x MSAA early-Z/Hi-Z grouping window (0x2720..0x274c).
      HostRegs.ROP_WIDE4_CFG.U(16.W) ->
        Cat(0.U(16.W), 4.U(8.W), 1.U(4.W),
            Mux(c.ropWide.B, 4.U(3.W), 1.U(3.W)), c.ropWide.B.asUInt),
      HostRegs.ROP_WIDE4_CTL.U(16.W) -> ropWide4CtlRaw,
      // G6.5j.4b opt-in atomic colour RMW window (0x2540..0x258c).
      HostRegs.ROP_ATOM_CFG.U(16.W) ->
        Mux(c.ropAtom.B, "h3fff041f".U(32.W), 0.U(32.W)),
      HostRegs.ROP_ATOM_CTL.U(16.W) ->
        Mux(c.ropAtom.B, ropAtomCtlRaw, 0.U(32.W)),
      HostRegs.ROP_ATOM_OP.U(16.W) ->
        Mux(c.ropAtom.B, ropAtomOpRaw, 0.U(32.W)),
      HostRegs.ROP_FULL_CFG.U(16.W) ->
        Mux(c.ropWide.B, "h00ff0181".U(32.W), 0.U(32.W)),
      HostRegs.ROP_FULL_CTL.U(16.W) ->
        Mux(c.ropWide.B, ropFullCtlRaw, 0.U(32.W)),
      HostRegs.ROP_FULL_BLEND0.U(16.W) ->
        Mux(c.ropWide.B, ropFullBlend0Raw, 0.U(32.W)),
      HostRegs.ROP_FULL_BLEND1.U(16.W) ->
        Mux(c.ropWide.B, ropFullBlend1Raw, 0.U(32.W)),
      HostRegs.ROP_FULL_BLEND2.U(16.W) ->
        Mux(c.ropWide.B, ropFullBlend2Raw, 0.U(32.W)),
      HostRegs.ROP_FULL_BLEND3.U(16.W) ->
        Mux(c.ropWide.B, ropFullBlend3Raw, 0.U(32.W)),
      HostRegs.ROP_FULL_CONST.U(16.W) ->
        Mux(c.ropWide.B, ropFullConstRaw, 0.U(32.W)),
      HostRegs.ROP_FULL_PARTIAL.U(16.W) ->
        Mux(c.ropWide.B, ropFullPartialRaw, 0.U(32.W)),
      HostRegs.ROP_FULL_RESOLVE.U(16.W) ->
        Mux(c.ropWide.B, ropFullResolveRaw, 0.U(32.W)),
      HostRegs.ROP_BLEND_CFG.U(16.W) -> "h00ff0141".U(32.W),
      HostRegs.ROP_BLEND_CTL.U(16.W) -> ropBlendCtlRaw,
      HostRegs.ROP_BLEND_CONST0.U(16.W) -> ropBlendConst0,
      HostRegs.ROP_BLEND_CONST1.U(16.W) -> ropBlendConst1,
      HostRegs.ROP_BLEND0.U(16.W) -> ropBlendCfg0,
      HostRegs.ROP_BLEND1.U(16.W) -> ropBlendCfg1,
      HostRegs.ROP_BLEND2.U(16.W) -> ropBlendCfg2,
      HostRegs.ROP_BLEND3.U(16.W) -> ropBlendCfg3,
      HostRegs.CP_ENABLE.U(16.W) -> Cat(0.U(31.W), cp.io.rings(0).enable),
      HostRegs.CP_RING_BASE.U(16.W) -> cp.io.rings(0).base(31, 0),
      HostRegs.CP_RING_SIZE.U(16.W) -> cp.io.rings(0).size,
      HostRegs.CP_RING_TAIL.U(16.W) -> cp.io.rings(0).tail,
      HostRegs.CP_RING_HEAD.U(16.W) -> cp0Status.head,
      HostRegs.CP_FENCE_SEQ_LO.U(16.W) -> cp.io.rings(0).fenceSeq(31, 0),
      HostRegs.CP_FENCE_SEQ_HI.U(16.W) -> cp.io.rings(0).fenceSeq(63, 32),
      HostRegs.CP_FENCE_ACK_LO.U(16.W) -> cpFenceVisible(0)(31, 0),
      HostRegs.CP_FENCE_ACK_HI.U(16.W) -> cpFenceVisible(0)(63, 32),
      HostRegs.CP_IRQ_STATUS.U(16.W) -> Cat(0.U(28.W), cp0Status.irqStatus),
      HostRegs.CP_IRQ_MASK.U(16.W) -> Cat(0.U(28.W), cp.io.rings(0).irqMask),
      HostRegs.CP_STATUS.U(16.W) ->
        Cat(0.U(28.W), cp0Status.hang, cp0Status.enable, cp0Status.fault,
            cp0Status.busy),
      HostRegs.CP_FAULT.U(16.W) -> Cat(0.U(24.W), cp0Status.faultCode),
      HostRegs.CP_ROP_PASSED.U(16.W) -> cp.io.ropPassed,
      HostRegs.CP_CTX_SEL.U(16.W) -> Cat(0.U((32 - cpCtxBits).W), cpCtxSel),
      HostRegs.CP_CTX_ENABLE.U(16.W) -> Cat(0.U(31.W), cpSelRing.enable),
      HostRegs.CP_CTX_BASE_LO.U(16.W) -> cpSelRing.base(31, 0),
      HostRegs.CP_CTX_BASE_HI.U(16.W) ->
        Cat(0.U((32 - (c.addrBits - 32)).W), cpSelRing.base(c.addrBits - 1, 32)),
      HostRegs.CP_CTX_SIZE.U(16.W) -> cpSelRing.size,
      HostRegs.CP_CTX_TAIL.U(16.W) -> cpSelRing.tail,
      HostRegs.CP_CTX_HEAD.U(16.W) -> cpSelStatus.head,
      HostRegs.CP_CTX_FENCE_SEQ_LO.U(16.W) -> cpSelRing.fenceSeq(31, 0),
      HostRegs.CP_CTX_FENCE_SEQ_HI.U(16.W) -> cpSelRing.fenceSeq(63, 32),
      HostRegs.CP_CTX_FENCE_ACK_LO.U(16.W) -> cpFenceVisible(cpCtxSel)(31, 0),
      HostRegs.CP_CTX_FENCE_ACK_HI.U(16.W) -> cpFenceVisible(cpCtxSel)(63, 32),
      HostRegs.CP_CTX_IRQ_STATUS.U(16.W) -> Cat(0.U(28.W), cpSelStatus.irqStatus),
      HostRegs.CP_CTX_IRQ_MASK.U(16.W) -> Cat(0.U(28.W), cpSelRing.irqMask),
      HostRegs.CP_CTX_FAULT.U(16.W) -> Cat(0.U(24.W), cpSelStatus.faultCode),
      HostRegs.CP_CTX_STATUS.U(16.W) ->
        Cat(0.U(27.W), cpSelStatus.hang, cpSelStatus.pending,
            cpSelStatus.enable, cpSelStatus.fault, cpSelStatus.busy),
      HostRegs.CP_CTX_PENDING.U(16.W) -> cpPendingMask,
      HostRegs.CP_CTX_ACTIVE.U(16.W) -> Cat(0.U((32 - cpCtxBits).W), cp.io.activeCtx),
      HostRegs.CP_CTX_COUNT.U(16.W) -> nCpCtx.U(32.W),
      HostRegs.CP_CTX_PUBLISHED.U(16.W) -> cpPublished(cpCtxSel),
      // G7.2 per-context page-table state (selected bank).
      HostRegs.CP_CTX_PT_ENABLE.U(16.W) -> Cat(0.U(31.W), cpPtEnable(cpCtxSel)),
      HostRegs.CP_CTX_PT_SATP_LO.U(16.W) -> cpPtSatp(cpCtxSel)(31, 0),
      HostRegs.CP_CTX_PT_SATP_HI.U(16.W) -> cpPtSatp(cpCtxSel)(63, 32),
      HostRegs.CP_CTX_PT_VMID.U(16.W) -> Cat(0.U(24.W), cpPtVmid(cpCtxSel)),
      HostRegs.CP_CTX_WATCHDOG.U(16.W) -> cpWatchdog(cpCtxSel),
      HostRegs.CP_CTX_HANG_HEAD.U(16.W) -> cpSelStatus.hangHead,
      HostRegs.CP_CTX_HANG_OPCODE.U(16.W) -> cpSelStatus.hangOpcode,
      // G7.7 mid-grid preemption evidence (selected context).
      HostRegs.CP_CTX_WG_PROGRESS.U(16.W) -> cp.io.preemptProgress(cpCtxSel),
      HostRegs.CP_CTX_SAVED_WG.U(16.W) -> cp.io.preemptSavedWg(cpCtxSel),
      HostRegs.CP_CTX_PREEMPT_STATUS.U(16.W) ->
        Cat(0.U(24.W), cp.io.preemptStatus(cpCtxSel)),
      HostRegs.CP_CTX_PREEMPT_CYCLES.U(16.W) -> cp.io.preemptCycles(cpCtxSel),
      // A1a CP unified virtual memory translation evidence and shootdown window.
      HostRegs.CP_VM_REQUESTS.U(16.W) -> cp.io.vmStats.requests,
      HostRegs.CP_VM_TLB_HITS.U(16.W) -> cp.io.vmStats.tlbHits,
      HostRegs.CP_VM_TLB_MISSES.U(16.W) -> cp.io.vmStats.tlbMisses,
      HostRegs.CP_VM_WALKS.U(16.W) -> cp.io.vmStats.walks,
      HostRegs.CP_VM_WALK_LINES.U(16.W) -> cp.io.vmStats.walkLines,
      HostRegs.CP_VM_FAULTS.U(16.W) -> cp.io.vmStats.faults,
      HostRegs.CP_VM_FLUSH_ASID_COUNT.U(16.W) -> cp.io.vmStats.flushAsid,
      HostRegs.CP_VM_FLUSH_ALL_COUNT.U(16.W) -> cp.io.vmStats.flushAll,
      HostRegs.CP_VM_LAST_FAULT_CODE.U(16.W) ->
        Cat(0.U(23.W), cp.io.vmStats.lastFaultValid,
            cp.io.vmStats.lastFaultCode),
      HostRegs.CP_VM_LAST_FAULT_ADDR_LO.U(16.W) ->
        cp.io.vmStats.lastFaultAddr(31, 0),
      HostRegs.CP_VM_LAST_FAULT_ADDR_HI.U(16.W) ->
        cp.io.vmStats.lastFaultAddr(63, 32),
      HostRegs.CP_VM_FLUSH.U(16.W) -> 0.U(32.W),
      HostRegs.CP_VM_FLUSH_ASID.U(16.W) -> 0.U(32.W),
      // A1d shared GPU MMU/TLB hierarchy evidence and shootdown control.
      HostRegs.SH_MMU_REQUESTS.U(16.W) -> shStats.requests,
      HostRegs.SH_MMU_TLB_HITS.U(16.W) -> shStats.tlbHits,
      HostRegs.SH_MMU_TLB_MISSES.U(16.W) -> shStats.tlbMisses,
      HostRegs.SH_MMU_WALKS.U(16.W) -> shStats.walks,
      HostRegs.SH_MMU_PWC_HITS.U(16.W) -> shStats.pwcHits,
      HostRegs.SH_MMU_WALK_LINES.U(16.W) -> shStats.walkLines,
      HostRegs.SH_MMU_FAULTS.U(16.W) -> shStats.faults,
      HostRegs.SH_MMU_SHOOTDOWNS.U(16.W) -> shStats.shootdowns,
      HostRegs.SH_MMU_FLUSH_ALL_COUNT.U(16.W) -> shStats.flushAll,
      HostRegs.SH_MMU_FLUSH_ASID_COUNT.U(16.W) -> shStats.flushAsid,
      HostRegs.SH_MMU_FLUSH_VMID_COUNT.U(16.W) -> shStats.flushVmid,
      HostRegs.SH_MMU_INVALIDATED.U(16.W) -> shStats.invalidated,
      HostRegs.SH_MMU_DRAIN_CYCLES.U(16.W) -> shStats.drainCycles,
      HostRegs.SH_MMU_MAX_DRAIN.U(16.W) -> shStats.maxDrainCycles,
      HostRegs.SH_MMU_LAST_FAULT_INFO.U(16.W) ->
        Cat(0.U(21.W), shStats.lastFaultExec, shStats.lastFaultWrite,
            shStats.lastFaultValid, shStats.lastFaultCode),
      HostRegs.SH_MMU_LAST_FAULT_TAGS.U(16.W) ->
        Cat(0.U(8.W), shStats.lastFaultEngine, shStats.lastFaultContext(4, 0),
            shStats.lastFaultVmid, shStats.lastFaultAsid),
      HostRegs.SH_MMU_LAST_FAULT_ADDR_LO.U(16.W) ->
        shStats.lastFaultAddr(31, 0),
      HostRegs.SH_MMU_LAST_FAULT_ADDR_HI.U(16.W) ->
        shStats.lastFaultAddr(63, 32),
      HostRegs.SH_MMU_FAULT_CP.U(16.W) -> shStats.faultCP,
      HostRegs.SH_MMU_FAULT_CU_DATA.U(16.W) -> shStats.faultCUData,
      HostRegs.SH_MMU_FAULT_CU_FETCH.U(16.W) -> shStats.faultCUFetch,
      HostRegs.SH_MMU_FAULT_MCU.U(16.W) -> shStats.faultMCU,
      HostRegs.SH_MMU_STATUS.U(16.W) ->
        Cat(0.U(30.W), c.sharedMmu.B, shFlushBusy),
      HostRegs.SH_MMU_FLUSH_ALL.U(16.W) -> 0.U(32.W),
      HostRegs.SH_MMU_FLUSH_ASID.U(16.W) -> 0.U(32.W),
      HostRegs.SH_MMU_FLUSH_VMID.U(16.W) -> 0.U(32.W),
      HostRegs.SH_MMU_VMID.U(16.W) -> Cat(0.U(24.W), mmuVmid),
      // A1b packet-stream capability/mode/counters and fault evidence.
      HostRegs.CP_PKT_CAP.U(16.W) ->
        Cat(0.U(12.W), cp.io.pktCap.maxPayloadDwords,
            cp.io.pktCap.headerType, cp.io.pktCap.version),
      HostRegs.CP_PKT_OPCODES.U(16.W) -> cp.io.pktCap.opcodeBitmap,
      HostRegs.CP_CTX_RING_MODE.U(16.W) -> Cat(0.U(31.W), cpRingMode(cpCtxSel)),
      HostRegs.CP_PKT_PACKETS.U(16.W) -> cp.io.pktStats.packets,
      HostRegs.CP_PKT_PAYLOAD_DWORDS.U(16.W) -> cp.io.pktStats.payloadDwords,
      HostRegs.CP_PKT_FAULTS.U(16.W) -> cp.io.pktStats.faults,
      HostRegs.CP_CTX_FAULT_PKT_HDR.U(16.W) -> cpSelFaultEv.packetHeader,
      HostRegs.CP_CTX_FAULT_PKT_OFF.U(16.W) -> cpSelFaultEv.packetOffset,
      HostRegs.CP_CTX_COND.U(16.W) ->
        Cat(0.U(28.W), cpSelStatus.condPredicate, cpSelStatus.condInverted,
            cpSelStatus.condSkip, cpSelStatus.condActive),
      HostRegs.CP_CTX_ENGINE.U(16.W) -> Cat(0.U(30.W), cpEngine(cpCtxSel)),
      HostRegs.CP_ENG_STATE.U(16.W) ->
        Cat(0.U(8.W), cp.io.engineStats.cmpPendingMask.pad(8),
            cp.io.engineStats.gfxPendingMask.pad(8), 5.U(5.W),
            cp.io.engineStats.activeIsCompute, cp.io.engineStats.cmpRunnable,
            cp.io.engineStats.gfxRunnable),
      HostRegs.CP_ENG_GFX_RETIRED.U(16.W) -> cp.io.engineStats.gfxRetired,
      HostRegs.CP_ENG_CMP_RETIRED.U(16.W) -> cp.io.engineStats.cmpRetired,
      HostRegs.CP_ENG_GFX_PENDING_CYCLES.U(16.W) -> cp.io.engineStats.gfxPendingCycles,
      HostRegs.CP_ENG_CMP_PENDING_CYCLES.U(16.W) -> cp.io.engineStats.cmpPendingCycles,
      HostRegs.CP_ENG_BOTH_PENDING_CYCLES.U(16.W) -> cp.io.engineStats.bothPendingCycles,
      HostRegs.CP_ENG_SWITCHES.U(16.W) -> cp.io.engineStats.switches,
      HostRegs.CP_ENG_SERIAL_CYCLES.U(16.W) -> cp.io.engineStats.serialBlockCycles,
      HostRegs.CP_ENG_GFX_FAULTS.U(16.W) -> cp.io.engineStats.gfxFaults,
      HostRegs.CP_ENG_CMP_FAULTS.U(16.W) -> cp.io.engineStats.cmpFaults,
      // A5d.2 physical graphics/compute overlap window (0x2360..0x23bf).
      HostRegs.A5D2_CAP.U(16.W) -> Cat(1.U(8.W), 2.U(8.W), 2.U(8.W), 1.U(8.W)),
      HostRegs.A5D2_CTL.U(16.W) -> Cat(0.U(31.W), a5d2Enable),
      HostRegs.A5D2_STATUS.U(16.W) -> a5d2StatusWord,
      HostRegs.A5D2_REJECTS.U(16.W) -> a5d2Rejects,
      HostRegs.A5D2_FAULT.U(16.W) -> Cat(0.U(24.W), a5d2Fault),
      HostRegs.A5D2_LAST_REJECT.U(16.W) ->
        Cat(0.U(28.W), a5d2LastReject),
      HostRegs.A5D2_PARKS.U(16.W) -> cp.io.overlapStats.parks,
      HostRegs.A5D2_PARKED_CYCLES.U(16.W) ->
        cp.io.overlapStats.parkedCycles,
      HostRegs.A5D2_GFX_FIXED_CYCLES.U(16.W) ->
        cp.io.overlapStats.gfxFixedCycles,
      HostRegs.A5D2_OVERLAP_CYCLES.U(16.W) ->
        cp.io.overlapStats.overlapCycles,
      HostRegs.A5D2_BOTH_BUSY_CYCLES.U(16.W) ->
        cp.io.overlapStats.bothBusyCycles,
      HostRegs.A5D2_BRAID_RETIRED.U(16.W) ->
        cp.io.overlapStats.braidRetired,
      HostRegs.A5D2_HAZARD_COUNT.U(16.W) -> a5d2HazardCount,
      HostRegs.A5D2_HAZARD_LINE_LO.U(16.W) -> a5d2HazardLine64(31, 0),
      HostRegs.A5D2_HAZARD_LINE_HI.U(16.W) -> a5d2HazardLine64(63, 32),
      HostRegs.A5D2_LAST_PARK_CTX.U(16.W) ->
        Cat(0.U(24.W), cp.io.overlapStats.lastParkCtx),
      HostRegs.A5D2_LAST_PARK_OPCODE.U(16.W) ->
        cp.io.overlapStats.lastParkOpcode,
      // A5b/A5c bounded COPY/FILL engine evidence window (0x1e00..0x1e73).
      HostRegs.COPY_STATUS.U(16.W) -> cp.io.copyStats.status,
      HostRegs.COPY_CMDS.U(16.W) -> cp.io.copyStats.cmds,
      HostRegs.COPY_BYTES_COPIED.U(16.W) -> cp.io.copyStats.bytesCopied,
      HostRegs.COPY_BYTES_FILLED.U(16.W) -> cp.io.copyStats.bytesFilled,
      HostRegs.COPY_LINE_READS.U(16.W) -> cp.io.copyStats.lineReads,
      HostRegs.COPY_LINE_WRITES.U(16.W) -> cp.io.copyStats.lineWrites,
      HostRegs.COPY_FAULTS.U(16.W) -> cp.io.copyStats.faults,
      HostRegs.COPY_LAST_OP_CTX.U(16.W) -> cp.io.copyStats.lastOpCtx,
      HostRegs.COPY_LAST_SIZE.U(16.W) -> cp.io.copyStats.lastSize,
      HostRegs.COPY_LAST_SRC_LO.U(16.W) -> cp.io.copyStats.lastSrcLo,
      HostRegs.COPY_LAST_SRC_HI.U(16.W) -> cp.io.copyStats.lastSrcHi,
      HostRegs.COPY_LAST_DST_LO.U(16.W) -> cp.io.copyStats.lastDstLo,
      HostRegs.COPY_LAST_DST_HI.U(16.W) -> cp.io.copyStats.lastDstHi,
      HostRegs.COPY_LAST_PATTERN.U(16.W) -> cp.io.copyStats.lastPattern,
      HostRegs.COPY_LAST_MODE.U(16.W) -> cp.io.copyStats.lastMode,
      HostRegs.COPY_LAST_FAULT.U(16.W) -> cp.io.copyStats.lastFault,
      HostRegs.COPY_LAST_FAULT_ADDR_LO.U(16.W) ->
        cp.io.copyStats.lastFaultAddrLo,
      HostRegs.COPY_LAST_FAULT_ADDR_HI.U(16.W) ->
        cp.io.copyStats.lastFaultAddrHi,
      HostRegs.COPY_LAST_CYCLES.U(16.W) -> cp.io.copyStats.lastCycles,
      HostRegs.COPY_LAST_BYTES.U(16.W) -> cp.io.copyStats.lastBytes,
      HostRegs.COPY_LAST_LINES_READ.U(16.W) -> cp.io.copyStats.lastLinesRead,
      HostRegs.COPY_LAST_LINES_WRITTEN.U(16.W) ->
        cp.io.copyStats.lastLinesWritten,

      HostRegs.COPY_LIST_CMDS.U(16.W) -> cp.io.copyStats.listCmds,
      HostRegs.COPY_LIST_ENTRIES.U(16.W) -> cp.io.copyStats.listEntries,
      HostRegs.COPY_LIST_LAST_COUNT.U(16.W) -> cp.io.copyStats.listLastCount,
      HostRegs.COPY_LIST_LAST_HEAD.U(16.W) -> cp.io.copyStats.listLastHead,
      HostRegs.COPY_LIST_LAST_TAIL.U(16.W) -> cp.io.copyStats.listLastTail,
      HostRegs.COPY_LIST_LAST_STATUS.U(16.W) -> cp.io.copyStats.listLastStatus,
      HostRegs.COPY_LIST_LAST_BYTES.U(16.W) -> cp.io.copyStats.listLastBytes,
      // A4a/A1e graphics virtual-memory evidence window (0x1f00..0x1f37).
      HostRegs.GFX_VM_REQUESTS.U(16.W) -> gfx.io.stats.requests,
      HostRegs.GFX_VM_TLB_HITS.U(16.W) -> gfx.io.stats.tlbHits,
      HostRegs.GFX_VM_TLB_MISSES.U(16.W) -> gfx.io.stats.tlbMisses,
      HostRegs.GFX_VM_WALKS.U(16.W) -> gfx.io.stats.walks,
      HostRegs.GFX_VM_WALK_LINES.U(16.W) -> gfx.io.stats.walkLines,
      HostRegs.GFX_VM_FAULTS.U(16.W) -> gfx.io.stats.faults,
      HostRegs.GFX_VM_FLUSH_ASID_COUNT.U(16.W) -> gfx.io.stats.flushAsid,
      HostRegs.GFX_VM_FLUSH_ALL_COUNT.U(16.W) -> gfx.io.stats.flushAll,
      HostRegs.GFX_VM_LAST_FAULT_CODE.U(16.W) ->
        Cat(0.U(12.W), gfx.io.fault.context, gfx.io.fault.engine,
            gfx.io.fault.write, gfx.io.fault.valid, gfx.io.fault.code),
      HostRegs.GFX_VM_LAST_FAULT_ADDR_LO.U(16.W) ->
        gfx.io.fault.addr(31, 0),
      HostRegs.GFX_VM_LAST_FAULT_ADDR_HI.U(16.W) ->
        gfx.io.fault.addr(63, 32),
      HostRegs.GFX_VM_LAST_FAULT_TAGS.U(16.W) ->
        Cat(0.U(8.W), gfx.io.fault.engine, gfx.io.fault.context(4, 0),
            gfx.io.fault.vmid, gfx.io.fault.asid),
      HostRegs.GFX_VM_FAULT_CLEAR.U(16.W) -> 0.U(32.W),
      HostRegs.GFX_VM_SHARED_FAULT_COUNT.U(16.W) -> shStats.faultGraphics,
      // G4.4 bounded two-stage translation window (0x1d80..0x1def).
      HostRegs.TS_MMU_CAP.U(16.W) ->
        Mux(!c.sharedMmu.B, HostRegs.TS_MMU_CAP_VALUE.U(32.W), 0.U(32.W)),
      HostRegs.TS_MMU_CTL.U(16.W) -> Cat(0.U(30.W), tsMmuNested, tsMmuEnable),
      HostRegs.TS_MMU_S2_SATP_LO.U(16.W) -> tsMmuSatpLo,
      HostRegs.TS_MMU_S2_SATP_HI.U(16.W) -> tsMmuSatpHi,
      HostRegs.TS_MMU_FLUSH.U(16.W) -> 0.U(32.W),
      HostRegs.TS_MMU_FLUSH_ASID.U(16.W) -> 0.U(32.W),
      HostRegs.TS_MMU_STATUS.U(16.W) ->
        Cat(0.U(27.W), tsNestedActive,
            (if (!c.sharedMmu) 1.U(1.W) else 0.U(1.W)),
            gfx.io.tsStats.busy, tsConfigOk, tsMmuEnable),
      HostRegs.TS_MMU_REQUESTS.U(16.W) -> gfx.io.tsStats.requests,
      HostRegs.TS_MMU_STAGE1_TLB_HITS.U(16.W) -> gfx.io.tsStats.stage1TlbHits,
      HostRegs.TS_MMU_STAGE1_TLB_MISSES.U(16.W) -> gfx.io.tsStats.stage1TlbMisses,
      HostRegs.TS_MMU_STAGE2_TLB_HITS.U(16.W) -> gfx.io.tsStats.stage2TlbHits,
      HostRegs.TS_MMU_STAGE2_TLB_MISSES.U(16.W) -> gfx.io.tsStats.stage2TlbMisses,
      HostRegs.TS_MMU_STAGE1_WALKS.U(16.W) -> gfx.io.tsStats.stage1Walks,
      HostRegs.TS_MMU_STAGE2_WALKS.U(16.W) -> gfx.io.tsStats.stage2Walks,
      HostRegs.TS_MMU_WALK_LINES.U(16.W) -> gfx.io.tsStats.walkLines,
      HostRegs.TS_MMU_TRANSLATIONS.U(16.W) -> gfx.io.tsStats.translations,
      HostRegs.TS_MMU_STAGE1_FAULTS.U(16.W) -> gfx.io.tsStats.stage1Faults,
      HostRegs.TS_MMU_STAGE2_FAULTS.U(16.W) -> gfx.io.tsStats.stage2Faults,
      HostRegs.TS_MMU_REJECTS.U(16.W) -> gfx.io.tsStats.rejects,
      HostRegs.TS_MMU_LAST_FAULT_INFO.U(16.W) ->
        Cat(0.U(19.W), gfx.io.fault.stage, 0.U(1.W),
            gfx.io.fault.write, gfx.io.fault.valid, gfx.io.fault.code),
      HostRegs.TS_MMU_LAST_FAULT_VA_LO.U(16.W) -> gfx.io.fault.addr(31, 0),
      HostRegs.TS_MMU_LAST_FAULT_VA_HI.U(16.W) -> gfx.io.fault.addr(63, 32),
      HostRegs.TS_MMU_LAST_FAULT_GPA_LO.U(16.W) -> gfx.io.fault.gpa(31, 0),
      HostRegs.TS_MMU_LAST_FAULT_GPA_HI.U(16.W) ->
        Cat(0.U(24.W), gfx.io.fault.gpa(39, 32)),
      HostRegs.TS_MMU_LAST_FAULT_TAGS.U(16.W) ->
        Cat(0.U(6.W), gfx.io.fault.stage, gfx.io.fault.engine,
            gfx.io.fault.context(4, 0), gfx.io.fault.vmid,
            gfx.io.fault.asid),
      HostRegs.TS_MMU_FAULT_CLEAR.U(16.W) -> 0.U(32.W),
      HostRegs.TS_MMU_FLUSH_COUNT.U(16.W) -> gfx.io.tsStats.flushCount,
      HostRegs.TS_MMU_FLUSH_ASID_COUNT.U(16.W) -> gfx.io.tsStats.flushAsidCount,
      // G7.6b precise fault evidence (CP per context, CU0 sticky).
      HostRegs.CP_CTX_FAULT_PC.U(16.W) -> cpSelFaultEv.pc,
      HostRegs.CP_CTX_FAULT_ADDR_LO.U(16.W) -> cpSelFaultEv.addr(31, 0),
      HostRegs.CP_CTX_FAULT_ADDR_HI.U(16.W) -> cpSelFaultEv.addr(63, 32),
      HostRegs.CP_CTX_FAULT_OPCODE.U(16.W) -> cpSelFaultEv.opcode,
      HostRegs.CP_CTX_FAULT_INFO.U(16.W) ->
        Cat(0.U(7.W), cpSelFaultEv.mmuCode, cpSelFaultEv.access,
            cpSelFaultEv.warp, cpSelFaultEv.lane,
            cpSelFaultEv.ctxId.pad(4), cpSelFaultEv.valid),
      HostRegs.CU_FAULT.U(16.W) ->
        Cat(0.U(8.W), cus(0).io.faultRecord.code, 0.U(3.W),
            cus(0).io.faultRecord.lane, cus(0).io.faultRecord.warp,
            cus(0).io.faultRecord.access, cus(0).io.faultRecord.valid),
      HostRegs.CU_FAULT_PC.U(16.W) -> cus(0).io.faultRecord.pc,
      HostRegs.CU_FAULT_ADDR_LO.U(16.W) -> cus(0).io.faultRecord.addr(31, 0),
      HostRegs.CU_FAULT_ADDR_HI.U(16.W) -> cus(0).io.faultRecord.addr(63, 32),
      HostRegs.MMU_PRIV.U(16.W) -> Cat(0.U(29.W), mmuPriv),
      HostRegs.MMU_ENABLE.U(16.W) -> Cat(0.U(31.W), mmuEnable),
      HostRegs.MMU_SATP_LO.U(16.W) -> mmuSatpLo,
      HostRegs.MMU_SATP_HI.U(16.W) -> mmuSatpHi,
      HostRegs.MMU_FLUSH.U(16.W) -> 0.U(32.W),
      HostRegs.MMU_FAULT.U(16.W) ->
        Cat(faultCode, 0.U(6.W), mmuFaultExec, mmuFaultWrite, mmuFaultCode,
            0.U(7.W), mmuFaultValid),
      HostRegs.MMU_FAULT_ADDR_LO.U(16.W) -> mmuFaultAddr(31, 0),
      HostRegs.MMU_FAULT_ADDR_HI.U(16.W) -> mmuFaultAddr(63, 32),
      HostRegs.MMU_FLUSH_ASID.U(16.W) -> 0.U(32.W),
      HostRegs.SCRATCH0.U(16.W) -> scratch(0),
      (HostRegs.SCRATCH0 + 4).U(16.W) -> scratch(1),
      (HostRegs.SCRATCH0 + 8).U(16.W) -> scratch(2),
      (HostRegs.SCRATCH0 + 12).U(16.W) -> scratch(3),
      (HostRegs.SCRATCH0 + 16).U(16.W) -> scratch(4),
      (HostRegs.SCRATCH0 + 20).U(16.W) -> scratch(5),
      (HostRegs.SCRATCH0 + 24).U(16.W) -> scratch(6),
      (HostRegs.SCRATCH0 + 28).U(16.W) -> scratch(7),
      HostRegs.DBG_PC.U(16.W) -> cus(0).io.dbg.pc,
      HostRegs.DBG_STATE.U(16.W) -> cus(0).io.dbg.state,
      HostRegs.DBG_INST_LO.U(16.W) -> cus(0).io.dbg.inst(31, 0),
      HostRegs.DBG_INST_HI.U(16.W) -> cus(0).io.dbg.inst(63, 32),
      HostRegs.DBG_ACTIVE.U(16.W) -> cus(0).io.dbg.active,
      HostRegs.DBG_FLAGS.U(16.W) -> cus(0).io.dbg.flags,
      HostRegs.DBG_SCHED0.U(16.W) -> Cat(nextWg(15, 0), doneCnt(15, 0)),
      HostRegs.DBG_SCHED1.U(16.W) -> Cat(launchGrid(15, 0), cuBusy(0), cus(0).io.done.valid, cus(0).io.done.fire, running, doneReg, faultReg, 0.U(1.W)),
      HostRegs.DBG_GPR1.U(16.W) -> cus(0).io.dbg.gpr1,
      HostRegs.DBG_GPR2.U(16.W) -> cus(0).io.dbg.gpr2,
      HostRegs.DBG_RETIRED.U(16.W) -> cus(0).io.dbg.retired,
      HostRegs.DBG_GPR8.U(16.W) -> cus(0).io.dbg.gpr8,
      HostRegs.DBG_GPR10.U(16.W) -> cus(0).io.dbg.gpr10,
      HostRegs.DBG_STORE_ADDR.U(16.W) -> cus(0).io.dbg.storeAddr(31, 0),
      HostRegs.DBG_STORE_DATA.U(16.W) -> cus(0).io.dbg.storeData,
      HostRegs.DBG_STORE_INST_LO.U(16.W) -> cus(0).io.dbg.storeInst(31, 0),
      HostRegs.DBG_STORE_INST_HI.U(16.W) -> cus(0).io.dbg.storeInst(63, 32),
      HostRegs.COALESCE_CTL.U(16.W) -> Cat(0.U(31.W), coalesceEn),
      HostRegs.COALESCE_L1_REQ.U(16.W) -> coalesceL1Req,
      HostRegs.COALESCE_L1_LINE.U(16.W) -> coalesceL1Line,
      HostRegs.COALESCE_L1_MEM.U(16.W) -> coalesceL1Mem,
      (HostRegs.DBG_PC_HIST + 0).U(16.W) -> cus(0).io.dbg.pcHist(0),
      (HostRegs.DBG_PC_HIST + 4).U(16.W) -> cus(0).io.dbg.pcHist(1),
      (HostRegs.DBG_PC_HIST + 8).U(16.W) -> cus(0).io.dbg.pcHist(2),
      (HostRegs.DBG_PC_HIST + 12).U(16.W) -> cus(0).io.dbg.pcHist(3),
      (HostRegs.DBG_PC_HIST + 16).U(16.W) -> cus(0).io.dbg.pcHist(4),
      (HostRegs.DBG_PC_HIST + 20).U(16.W) -> cus(0).io.dbg.pcHist(5),
      (HostRegs.DBG_PC_HIST + 24).U(16.W) -> cus(0).io.dbg.pcHist(6),
      (HostRegs.DBG_PC_HIST + 28).U(16.W) -> cus(0).io.dbg.pcHist(7),
      (HostRegs.DBG_INST_HIST + 0).U(16.W) -> cus(0).io.dbg.instHist(0)(31, 0),
      (HostRegs.DBG_INST_HIST + 4).U(16.W) -> cus(0).io.dbg.instHist(0)(63, 32),
      (HostRegs.DBG_INST_HIST + 8).U(16.W) -> cus(0).io.dbg.instHist(1)(31, 0),
      (HostRegs.DBG_INST_HIST + 12).U(16.W) -> cus(0).io.dbg.instHist(1)(63, 32),
      (HostRegs.DBG_INST_HIST + 16).U(16.W) -> cus(0).io.dbg.instHist(2)(31, 0),
      (HostRegs.DBG_INST_HIST + 20).U(16.W) -> cus(0).io.dbg.instHist(2)(63, 32),
      (HostRegs.DBG_INST_HIST + 24).U(16.W) -> cus(0).io.dbg.instHist(3)(31, 0),
      (HostRegs.DBG_INST_HIST + 28).U(16.W) -> cus(0).io.dbg.instHist(3)(63, 32),
      (HostRegs.DBG_INST_HIST + 32).U(16.W) -> cus(0).io.dbg.instHist(4)(31, 0),
      (HostRegs.DBG_INST_HIST + 36).U(16.W) -> cus(0).io.dbg.instHist(4)(63, 32),
      (HostRegs.DBG_INST_HIST + 40).U(16.W) -> cus(0).io.dbg.instHist(5)(31, 0),
      (HostRegs.DBG_INST_HIST + 44).U(16.W) -> cus(0).io.dbg.instHist(5)(63, 32),
      (HostRegs.DBG_INST_HIST + 48).U(16.W) -> cus(0).io.dbg.instHist(6)(31, 0),
      (HostRegs.DBG_INST_HIST + 52).U(16.W) -> cus(0).io.dbg.instHist(6)(63, 32),
      (HostRegs.DBG_INST_HIST + 56).U(16.W) -> cus(0).io.dbg.instHist(7)(31, 0),
      (HostRegs.DBG_INST_HIST + 60).U(16.W) -> cus(0).io.dbg.instHist(7)(63, 32),
      // A2f mid-workgroup checkpoint window (0x1f80..0x1fff).
      HostRegs.A2F_CTL.U(16.W) -> Cat(0.U(31.W), a2fGlobalEn),
      HostRegs.A2F_CTX_SEL.U(16.W) -> a2fCtxSel.pad(32),
      HostRegs.A2F_SPILL_BASE_LO.U(16.W) -> a2fSelBase(31, 0),
      HostRegs.A2F_SPILL_BASE_HI.U(16.W) -> (a2fSelBase >> 32).pad(32),
      HostRegs.A2F_SPILL_SIZE.U(16.W) -> a2fSelSize,
      HostRegs.A2F_CTX_CTL.U(16.W) -> Cat(0.U(31.W), a2fSelEn),
      HostRegs.A2F_STATUS.U(16.W) -> Cat(0.U(26.W), a2fFaultLatched,
        a2fLastRestoreValid, a2fLastCkptValid, a2fBusyAny,
        a2fCtxEnable.asUInt.orR, a2fGlobalEn),
      HostRegs.A2F_FAULT.U(16.W) -> Cat(0.U(16.W), a2fLastFaultCtx,
        a2fLastFaultCode),
      HostRegs.A2F_LAST_CTX.U(16.W) -> a2fLastCtx.pad(32),
      HostRegs.A2F_LAST_WG.U(16.W) -> a2fLastWg,
      HostRegs.A2F_LAST_PC.U(16.W) -> a2fLastPc,
      HostRegs.A2F_LAST_ACTIVE.U(16.W) -> a2fLastActive,
      HostRegs.A2F_LAST_WARPS.U(16.W) -> a2fLastWarps.pad(32),
      HostRegs.A2F_CHECKPOINTS.U(16.W) -> a2fCkptCount,
      HostRegs.A2F_RESTORES.U(16.W) -> a2fRestoreCount,
      HostRegs.A2F_REJECTS.U(16.W) -> a2fRejectCount,
      HostRegs.A2F_FAULTS.U(16.W) -> a2fFaultCount,
      HostRegs.A2F_BYTES_SPILLED.U(16.W) -> a2fBytesSpilled,
      HostRegs.A2F_BYTES_RESTORED.U(16.W) -> a2fBytesRestored,
      HostRegs.A2F_LAST_CYCLES.U(16.W) -> a2fLastCycles,
      HostRegs.A2F_LAST_SMEM_WORDS.U(16.W) -> a2fLastSmemWords,
      HostRegs.A2F_LAST_STATE_WORDS.U(16.W) -> a2fLastStateWords,
      HostRegs.A2F_LAST_SEQ.U(16.W) -> a2fLastSeq,
      HostRegs.A2F_LAST_RESTORE_WG.U(16.W) -> a2fLastRestoreWg,
      HostRegs.A2F_LAST_RESTORE_PC.U(16.W) -> a2fLastRestorePc,
      HostRegs.A2F_LAST_FAULT_PC.U(16.W) -> a2fLastFaultPc,
      HostRegs.A2F_LAST_SPILL_BASE_LO.U(16.W) -> a2fLastBase,
      HostRegs.A2F_LAST_SPILL_BASE_HI.U(16.W) -> a2fLastBaseHi,
      HostRegs.A2F_LAST_SPILL_BYTES.U(16.W) -> a2fLastBytes,
      HostRegs.A2F_CTX_STATE.U(16.W) -> Cat(0.U(27.W),
        a2fSelSize =/= 0.U, a2fSelBase(5, 0) === 0.U, a2fSelValid,
        a2fGlobalEn, a2fSelEn),
      HostRegs.A2F_VERSION.U(16.W) -> HostRegs.A2F_VERSION_VALUE.U(32.W),
      HostRegs.A2F_RESERVED.U(16.W) -> 0.U(32.W)
    ) ++ (if (c.ropWide) Seq(
      HostRegs.ROP_WIDE4_JOBS.U(16.W) -> rop.io.wide4Jobs.get,
      HostRegs.ROP_WIDE4_FAST_JOBS.U(16.W) -> rop.io.wide4FastJobs.get,
      HostRegs.ROP_WIDE4_GROUPS.U(16.W) -> rop.io.wide4Groups.get,
      HostRegs.ROP_WIDE4_FAST_FRAGS.U(16.W) -> rop.io.wide4FastFrags.get,
      HostRegs.ROP_WIDE4_PASSED_FRAGS.U(16.W) -> rop.io.wide4PassedFrags.get,
      HostRegs.ROP_WIDE4_REJECTED_FRAGS.U(16.W) ->
        rop.io.wide4RejectedFrags.get,
      HostRegs.ROP_WIDE4_FALLBACK_FRAGS.U(16.W) ->
        rop.io.wide4FallbackFrags.get,
      HostRegs.ROP_WIDE4_HAZARD_GROUPS.U(16.W) ->
        rop.io.wide4HazardGroups.get,
      HostRegs.ROP_WIDE4_COLLISIONS.U(16.W) -> rop.io.wide4Collisions.get,
      HostRegs.ROP_WIDE4_HIZ_SKIPS.U(16.W) -> rop.io.wide4HzSkips.get
    ) else Seq(
      HostRegs.ROP_WIDE4_JOBS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_WIDE4_FAST_JOBS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_WIDE4_GROUPS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_WIDE4_FAST_FRAGS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_WIDE4_PASSED_FRAGS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_WIDE4_REJECTED_FRAGS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_WIDE4_FALLBACK_FRAGS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_WIDE4_HAZARD_GROUPS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_WIDE4_COLLISIONS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_WIDE4_HIZ_SKIPS.U(16.W) -> 0.U(32.W)
    )) ++ (if (c.ropAtom) Seq(
      HostRegs.ROP_ATOM_JOBS.U(16.W) -> rop.io.atomJobs.get,
      HostRegs.ROP_ATOM_FAST_JOBS.U(16.W) -> rop.io.atomFastJobs.get,
      HostRegs.ROP_ATOM_GROUPS.U(16.W) -> rop.io.atomGroups.get,
      HostRegs.ROP_ATOM_FAST_FRAGS.U(16.W) -> rop.io.atomFastFrags.get,
      HostRegs.ROP_ATOM_SERIAL_FRAGS.U(16.W) -> rop.io.atomSerialFrags.get,
      HostRegs.ROP_ATOM_FALLBACK_JOBS.U(16.W) ->
        rop.io.atomFallbackJobs.get,
      HostRegs.ROP_ATOM_FALLBACK_FRAGS.U(16.W) ->
        rop.io.atomFallbackFrags.get,
      HostRegs.ROP_ATOM_LINE_LOADS.U(16.W) -> rop.io.atomLineLoads.get,
      HostRegs.ROP_ATOM_LINE_HITS.U(16.W) -> rop.io.atomLineHits.get,
      HostRegs.ROP_ATOM_LINE_WRITES.U(16.W) -> rop.io.atomLineWrites.get,
      HostRegs.ROP_ATOM_HAZARD_GROUPS.U(16.W) ->
        rop.io.atomHazardGroups.get,
      HostRegs.ROP_ATOM_COLLISIONS.U(16.W) -> rop.io.atomCollisions.get,
      HostRegs.ROP_ATOM_UPDATES.U(16.W) -> rop.io.atomUpdates.get,
      HostRegs.ROP_ATOM_MASK_SKIPS.U(16.W) -> rop.io.atomMaskSkips.get,
      HostRegs.ROP_ATOM_CAS_OK.U(16.W) -> rop.io.atomCasOk.get,
      HostRegs.ROP_ATOM_CAS_FAIL.U(16.W) -> rop.io.atomCasFail.get,
      HostRegs.ROP_ATOM_REJECTS.U(16.W) -> rop.io.atomRejects.get
    ) else Seq(
      HostRegs.ROP_ATOM_JOBS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_FAST_JOBS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_GROUPS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_FAST_FRAGS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_SERIAL_FRAGS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_FALLBACK_JOBS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_FALLBACK_FRAGS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_LINE_LOADS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_LINE_HITS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_LINE_WRITES.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_HAZARD_GROUPS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_COLLISIONS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_UPDATES.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_MASK_SKIPS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_CAS_OK.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_CAS_FAIL.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_ATOM_REJECTS.U(16.W) -> 0.U(32.W)
    )) ++ (if (c.ropWide) Seq(
      HostRegs.ROP_FULL_JOBS.U(16.W) -> rop.io.fullJobs.get,
      HostRegs.ROP_FULL_GROUPS.U(16.W) -> rop.io.fullGroups.get,
      HostRegs.ROP_FULL_FAST_FRAGS.U(16.W) -> rop.io.fullFastFrags.get,
      HostRegs.ROP_FULL_FALLBACK_FRAGS.U(16.W) ->
        rop.io.fullFallbackFrags.get,
      HostRegs.ROP_FULL_HAZARDS.U(16.W) -> rop.io.fullHazards.get,
      HostRegs.ROP_FULL_COLLISIONS.U(16.W) -> rop.io.fullCollisions.get,
      HostRegs.ROP_FULL_REJECTS.U(16.W) -> rop.io.fullRejects.get
    ) else Seq(
      HostRegs.ROP_FULL_JOBS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_FULL_GROUPS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_FULL_FAST_FRAGS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_FULL_FALLBACK_FRAGS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_FULL_HAZARDS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_FULL_COLLISIONS.U(16.W) -> 0.U(32.W),
      HostRegs.ROP_FULL_REJECTS.U(16.W) -> 0.U(32.W)
    ))
  )
    rdata
  }
  val hostRdata = hostRdataLookup()
  io.host.ready := true.B

  when(io.host.valid && io.host.write) {
    switch(io.host.addr) {
      is(HostRegs.CONTROL.U(16.W)) {
        irqEnable := io.host.wdata(1)
        when(io.host.wdata(2)) {
          doneReg := false.B
          faultReg := false.B
        }
      }
      is(HostRegs.CODE_ADDR.U(16.W)) { codeAddr := io.host.wdata }
      is(HostRegs.CONST_ADDR.U(16.W)) { constAddr := io.host.wdata }
      is(HostRegs.GRID.U(16.W)) {
        gridReg := io.host.wdata
        gridXReg := io.host.wdata
        gridYReg := 1.U
        gridZReg := 1.U
      }
      is(HostRegs.BLOCK.U(16.W)) {
        blockReg := io.host.wdata
        blockXReg := io.host.wdata
        blockYReg := 1.U
        blockZReg := 1.U
      }
      is(HostRegs.GRID_X.U(16.W)) { gridXReg := io.host.wdata }
      is(HostRegs.GRID_Y.U(16.W)) { gridYReg := io.host.wdata }
      is(HostRegs.GRID_Z.U(16.W)) { gridZReg := io.host.wdata }
      is(HostRegs.BLOCK_X.U(16.W)) { blockXReg := io.host.wdata }
      is(HostRegs.BLOCK_Y.U(16.W)) { blockYReg := io.host.wdata }
      is(HostRegs.BLOCK_Z.U(16.W)) { blockZReg := io.host.wdata }
      is(HostRegs.ENTRY.U(16.W)) { entryReg := io.host.wdata }
      is(HostRegs.FENCE_SEQ.U(16.W)) { fenceSeq := io.host.wdata }
      is(HostRegs.COALESCE_CTL.U(16.W)) { coalesceEn := io.host.wdata(0) }
      is(HostRegs.RF_CTL.U(16.W)) {
        when((c.operandCollectorEntries > 0).B) {
          rfCollectorEn := io.host.wdata(0)
        }.otherwise {
          rfCollectorEn := false.B
        }
        when(io.host.wdata(1)) { rfClearPulse := true.B }
      }
      is(HostRegs.SCALAR_CTL.U(16.W)) {
        if (c.scalarOn) {
          val bad = io.host.wdata(31, 4) =/= 0.U ||
            io.host.wdata(2, 1) =/= 0.U
          when(bad) {
            scalarHostFault := true.B
            scalarHostFaults := scalarHostFaults + 1.U
            scalarHostLastFaultCode := 1.U
            scalarHostLastReject := io.host.wdata
          }.otherwise {
            scalarEnableReg := io.host.wdata(0)
            when(io.host.wdata(3)) {
              scalarClearPulse := true.B
              scalarHostFault := false.B
              scalarHostFaults := 0.U
              scalarHostLastFaultCode := 0.U
              scalarHostLastReject := 0.U
            }
          }
        }
      }
      is(HostRegs.SCALAR_REC_SEL.U(16.W)) {
        if (c.scalarOn) {
          when(io.host.wdata(31, 4) =/= 0.U) {
            scalarHostFault := true.B
            scalarHostFaults := scalarHostFaults + 1.U
            scalarHostLastFaultCode := 2.U
            scalarHostLastReject := io.host.wdata
          }.otherwise {
            scalarSelReg := io.host.wdata(3, 0)
          }
        }
      }
      is(HostRegs.SCALAR_POP.U(16.W)) {
        if (c.scalarOn) {
          when(io.host.wdata(31, 1) =/= 0.U) {
            scalarHostFault := true.B
            scalarHostFaults := scalarHostFaults + 1.U
            scalarHostLastFaultCode := 3.U
            scalarHostLastReject := io.host.wdata
          }.elsewhen(io.host.wdata(0)) {
            scalarPopPulse := true.B
          }
        }
      }
      is(HostRegs.TMU_CTL.U(16.W)) { when(io.host.wdata(0)) { tmuInvalidate := true.B } }
      is(HostRegs.L1T_SHARED_CTL.U(16.W)) {
        when(c.sharedL1t.B && io.host.wdata(0)) {
          sharedL1tCtlInvalidate := true.B
        }
      }
      is(HostRegs.L0T_SHARED_CTL.U(16.W)) {
        when(c.sharedL0t.B && io.host.wdata(0)) {
          sharedL0tCtlInvalidate := true.B
        }
      }
      is(HostRegs.L0I_SHARED_CTL.U(16.W)) {
        when(c.sharedL0i.B) {
          when(io.host.wdata(0)) { sharedL0iCtlLocal := true.B }
          when(io.host.wdata(1)) { sharedL0iCtlGlobal := true.B }
          when(c.sharedL0iHier.B && io.host.wdata(2)) {
            sharedL0iCtlL1 := true.B
          }
        }
      }
      is(HostRegs.FB_BASE.U(16.W)) { fbBase := io.host.wdata }
      is(HostRegs.FB_WIDTH.U(16.W)) { fbWidth := io.host.wdata }
      is(HostRegs.FB_HEIGHT.U(16.W)) { fbHeight := io.host.wdata }
      is(HostRegs.RASTER_VBASE.U(16.W)) { rVBase := io.host.wdata }
      is(HostRegs.RASTER_TRIS.U(16.W)) { rTris := io.host.wdata }
      is(HostRegs.RASTER_FBASE.U(16.W)) { rFBase := io.host.wdata }
      is(HostRegs.RASTER_COUNTADDR.U(16.W)) { rCountAddr := io.host.wdata }
      is(HostRegs.RASTER_WIDTH.U(16.W)) { rWidth := io.host.wdata }
      is(HostRegs.RASTER_HEIGHT.U(16.W)) { rHeight := io.host.wdata }
      is(HostRegs.RASTER_SCISSOR_X.U(16.W)) { rScissorX := io.host.wdata.asSInt }
      is(HostRegs.RASTER_SCISSOR_Y.U(16.W)) { rScissorY := io.host.wdata.asSInt }
      is(HostRegs.RASTER_SCISSOR_W.U(16.W)) { rScissorW := io.host.wdata }
      is(HostRegs.RASTER_SCISSOR_H.U(16.W)) { rScissorH := io.host.wdata }
      is(HostRegs.RASTER_INTERP.U(16.W)) {
        rInterp := io.host.wdata(0)
        rInterp2 := io.host.wdata(1)
        rNoPersp0 := io.host.wdata(2)
        rNoPersp1 := io.host.wdata(3)
        rCentroid0 := io.host.wdata(4)
        rCentroid1 := io.host.wdata(5)
        rInterp3 := io.host.wdata(6)
        rInterp4 := io.host.wdata(7)
        rNoPersp2 := io.host.wdata(8)
        rNoPersp3 := io.host.wdata(9)
        rCentroid2 := io.host.wdata(10)
        rCentroid3 := io.host.wdata(11)
        rBiasSlope := io.host.wdata(12)
      }
      is(HostRegs.RASTER_SAMPLES.U(16.W)) { rSamples := io.host.wdata(3, 0) }
      is(HostRegs.RASTER_DERIV.U(16.W)) { rDeriv := io.host.wdata(0) }
      is(HostRegs.RASTER_PRIMKIND.U(16.W)) { rPrimKind := io.host.wdata(1, 0) }
      is(HostRegs.RASTER_POLYGON_MODE.U(16.W)) { rPolygonMode := io.host.wdata(1, 0) }
      is(HostRegs.RASTER_POINT_SIZE_VERTEX.U(16.W)) { rPointSizeVertex := io.host.wdata(0) }
      is(HostRegs.RASTER_PER_TRIANGLE_SCISSOR.U(16.W)) { rPerTriangleScissor := io.host.wdata(0) }
      is(HostRegs.RASTER_POINTSIZE.U(16.W)) { rPointSize := io.host.wdata }
      is(HostRegs.RASTER_LINEWIDTH.U(16.W)) { rLineWidth := io.host.wdata }
      is(HostRegs.RASTER_SAMPLE_SHADING.U(16.W)) {
        rSampleShading := io.host.wdata(0)
      }
      is(HostRegs.RASTER_SHADED_SAMPLES.U(16.W)) {
        rShadedSamples := io.host.wdata(3, 0)
      }
      is(HostRegs.RASTER_START.U(16.W)) {
        when(io.host.wdata(0)) {
          rasterStart := true.B
          rasterDone := false.B
          rasterFault := 0.U
        }
      }
      is(HostRegs.ASM_IN_BASE.U(16.W)) { asmInBase := io.host.wdata }
      is(HostRegs.ASM_VCOUNT.U(16.W)) { asmVCount := io.host.wdata }
      is(HostRegs.ASM_IN_STRIDE.U(16.W)) { asmInStride := io.host.wdata }
      is(HostRegs.ASM_TRI_BASE.U(16.W)) { asmTriBase := io.host.wdata }
      is(HostRegs.ASM_PRIM_COUNT_ADDR.U(16.W)) { asmPrimCountAddr := io.host.wdata }
      is(HostRegs.ASM_TV_BASE.U(16.W)) { asmTvBase := io.host.wdata }
      is(HostRegs.ASM_VP_X.U(16.W)) { asmVpX := io.host.wdata.asSInt }
      is(HostRegs.ASM_VP_Y.U(16.W)) { asmVpY := io.host.wdata.asSInt }
      is(HostRegs.ASM_VP_W.U(16.W)) { asmVpW := io.host.wdata.asSInt }
      is(HostRegs.ASM_VP_H.U(16.W)) { asmVpH := io.host.wdata.asSInt }
      is(HostRegs.ASM_DEPTH_MIN.U(16.W)) { asmDepthMin := io.host.wdata.asSInt }
      is(HostRegs.ASM_DEPTH_MAX.U(16.W)) { asmDepthMax := io.host.wdata.asSInt }
      is(HostRegs.ASM_CULL.U(16.W)) { asmCull := io.host.wdata(1, 0) }
      is(HostRegs.ASM_FRONT_CCW.U(16.W)) { asmFrontCcw := io.host.wdata(0) }
      is(HostRegs.ASM_PROVOKING.U(16.W)) { asmProvoking := io.host.wdata(0) }
      is(HostRegs.ASM_GUARD.U(16.W)) { asmGuard := io.host.wdata(3, 0) }
      is(HostRegs.ASM_PAYLOAD_OFF.U(16.W)) { asmPayloadOff := io.host.wdata(15, 0) }
      is(HostRegs.ASM_ATTR_OFF.U(16.W)) { asmAttrOff := io.host.wdata(15, 0) }
      is(HostRegs.ASM_ATTR2_OFF.U(16.W)) { asmAttr2Off := io.host.wdata(15, 0) }
      is(HostRegs.ASM_ATTR3_OFF.U(16.W)) { asmAttr3Off := io.host.wdata(15, 0) }
      is(HostRegs.ASM_ATTR4_OFF.U(16.W)) { asmAttr4Off := io.host.wdata(15, 0) }
      is(HostRegs.ASM_ATTR16.U(16.W)) {
        asmAttr16 := io.host.wdata(3, 0)
        asmClipCount := io.host.wdata(7, 4)
        asmCullCount := io.host.wdata(11, 8)
        asmClipOff := io.host.wdata(21, 12)
        asmCullOff := io.host.wdata(31, 22)
      }
      is(HostRegs.ASM_POINTSIZE_OFF.U(16.W)) { asmPointSizeOff := io.host.wdata(15, 0) }
      is(HostRegs.ASM_VP_INDEX_OFF.U(16.W)) { asmVpIndexOff := io.host.wdata(15, 0) }
      is(HostRegs.ASM_VP_COUNT.U(16.W)) { asmVpCount := io.host.wdata(4, 0) }
      is(HostRegs.ASM_VP_TABLE.U(16.W)) { asmVpTable := io.host.wdata }
      is(HostRegs.ASM_TOPOLOGY.U(16.W)) { asmTopology := io.host.wdata(3, 0) }
      is(HostRegs.ASM_PRIM_COUNT.U(16.W)) { asmPrimCount := io.host.wdata }
      is(HostRegs.ASM_INDEXED.U(16.W)) { asmIndexed := io.host.wdata(0) }
      is(HostRegs.ASM_INDEX_BASE.U(16.W)) { asmIndexBase := io.host.wdata }
      is(HostRegs.ASM_INDEX_FORMAT.U(16.W)) { asmIndexFormat := io.host.wdata(1, 0) }
      is(HostRegs.ASM_INDEX_FIRST.U(16.W)) { asmIndexFirst := io.host.wdata }
      is(HostRegs.ASM_VERTEX_OFFSET.U(16.W)) { asmVertexOffset := io.host.wdata.asSInt }
      is(HostRegs.ASM_VERTEX_BASE_INDEX.U(16.W)) { asmVertexBaseIndex := io.host.wdata }
      is(HostRegs.ASM_RESTART.U(16.W)) { asmRestart := io.host.wdata(0) }
      is(HostRegs.ASM_DEPTH_CLAMP.U(16.W)) {
        asmDepthClamp := io.host.wdata(0)
        asmNegativeOneToOne := io.host.wdata(1)
      }
      is(HostRegs.ASM_INSTANCE_COUNT.U(16.W)) { asmInstanceCount := io.host.wdata }
      is(HostRegs.ASM_INSTANCE_STRIDE.U(16.W)) { asmInstanceStride := io.host.wdata }
      is(HostRegs.ASM_INPUT_COUNT.U(16.W)) { asmInputCount := io.host.wdata }
      is(HostRegs.ASM_START.U(16.W)) {
        when(io.host.wdata(0)) {
          asmStart := true.B
          asmDone := false.B
          asmFault := 0.U
        }
      }
      is(HostRegs.ROP_FRAG_BASE.U(16.W)) { ropFragBase := io.host.wdata }
      is(HostRegs.ROP_COLOR_BASE.U(16.W)) { ropColorBase := io.host.wdata }
      is(HostRegs.ROP_DEPTH_BASE.U(16.W)) { ropDepthBase := io.host.wdata }
      is(HostRegs.ROP_FRAG_COUNT.U(16.W)) { ropFragCount := io.host.wdata }
      is(HostRegs.ROP_WIDTH.U(16.W)) { ropWidth := io.host.wdata }
      is(HostRegs.ROP_HEIGHT.U(16.W)) { ropHeight := io.host.wdata }
      is(HostRegs.ROP_DEPTH_ENABLE.U(16.W)) { ropDepthEnable := io.host.wdata(0) }
      is(HostRegs.ROP_DEPTH_WRITE.U(16.W)) { ropDepthWrite := io.host.wdata(0) }
      is(HostRegs.ROP_DEPTH_FUNC.U(16.W)) { ropDepthFunc := io.host.wdata(2, 0) }
      is(HostRegs.ROP_BLEND_MODE.U(16.W)) { ropBlendMode := io.host.wdata(3, 0) }
      is(HostRegs.ROP_WRITE_MASK.U(16.W)) { ropWriteMask := io.host.wdata(3, 0) }
      is(HostRegs.ROP_COLOR_FORMAT.U(16.W)) { ropColorFormat := io.host.wdata(5, 0) }
      is(HostRegs.ROP_DEPTH_FORMAT.U(16.W)) { ropDepthFormat := io.host.wdata(2, 0) }
      is(HostRegs.ROP_STENCIL_ENABLE.U(16.W)) { ropStencilEnable := io.host.wdata(0) }
      is(HostRegs.ROP_STENCIL_FUNC.U(16.W)) {
        ropStencilFunc := io.host.wdata(2, 0)
        ropStencilRef := io.host.wdata(10, 3)
        ropStencilReadMask := io.host.wdata(18, 11)
        ropStencilWriteMask := io.host.wdata(26, 19)
      }
      is(HostRegs.ROP_STENCIL_OPS.U(16.W)) {
        ropStencilSfail := io.host.wdata(2, 0)
        ropStencilZfail := io.host.wdata(5, 3)
        ropStencilZpass := io.host.wdata(8, 6)
      }
      is(HostRegs.ROP_STENCIL_BASE.U(16.W)) { ropStencilBase := io.host.wdata }
      is(HostRegs.ROP_CLEAR.U(16.W)) { ropClearMask := io.host.wdata(2, 0) }
      is(HostRegs.ROP_CLEAR_COLOR0.U(16.W)) { ropClearColor0 := io.host.wdata }
      is(HostRegs.ROP_CLEAR_COLOR1.U(16.W)) { ropClearColor1 := io.host.wdata }
      is(HostRegs.ROP_CLEAR_COLOR0_HI.U(16.W)) { ropClearColor0Hi := io.host.wdata }
      is(HostRegs.ROP_CLEAR_COLOR1_HI.U(16.W)) { ropClearColor1Hi := io.host.wdata }
      is(HostRegs.ROP_CLEAR_DEPTH.U(16.W)) { ropClearDepth := io.host.wdata }
      is(HostRegs.ROP_CLEAR_STENCIL.U(16.W)) { ropClearStencil := io.host.wdata(7, 0) }
      is(HostRegs.ROP_SAMPLES.U(16.W)) { ropSamples := io.host.wdata(3, 0) }
      is(HostRegs.ROP_SAMPLE_MASK.U(16.W)) { ropSampleMask := io.host.wdata(7, 0) }
      is(HostRegs.ROP_ALPHA_TO_COVERAGE.U(16.W)) {
        ropAlphaToCoverage := io.host.wdata(0)
      }
      is(HostRegs.ROP_ALPHA_TO_ONE.U(16.W)) {
        ropAlphaToOne := io.host.wdata(0)
      }
      is(HostRegs.ROP_WIDE_CTL.U(16.W)) {
        ropWideMode := io.host.wdata(1, 0)
      }
      is(HostRegs.ROP_WIDE2_CTL.U(16.W)) {
        ropWideGroup := io.host.wdata(1, 0)
      }
      is(HostRegs.ROP_WIDE3_CTL.U(16.W)) {
        ropWide3Mode := io.host.wdata(1, 0)
      }
      is(HostRegs.ROP_WIDE4_CTL.U(16.W)) {
        ropWide4CtlRaw := io.host.wdata
      }
      is(HostRegs.ROP_ATOM_CTL.U(16.W)) {
        when(c.ropAtom.B) { ropAtomCtlRaw := io.host.wdata }
      }
      is(HostRegs.ROP_ATOM_OP.U(16.W)) {
        when(c.ropAtom.B) { ropAtomOpRaw := io.host.wdata }
      }
      is(HostRegs.ROP_FULL_CTL.U(16.W)) {
        when(c.ropWide.B) { ropFullCtlRaw := io.host.wdata }
      }
      is(HostRegs.ROP_FULL_BLEND0.U(16.W)) {
        when(c.ropWide.B) { ropFullBlend0Raw := io.host.wdata }
      }
      is(HostRegs.ROP_FULL_BLEND1.U(16.W)) {
        when(c.ropWide.B) { ropFullBlend1Raw := io.host.wdata }
      }
      is(HostRegs.ROP_FULL_BLEND2.U(16.W)) {
        when(c.ropWide.B) { ropFullBlend2Raw := io.host.wdata }
      }
      is(HostRegs.ROP_FULL_BLEND3.U(16.W)) {
        when(c.ropWide.B) { ropFullBlend3Raw := io.host.wdata }
      }
      is(HostRegs.ROP_FULL_CONST.U(16.W)) {
        when(c.ropWide.B) { ropFullConstRaw := io.host.wdata }
      }
      is(HostRegs.ROP_FULL_PARTIAL.U(16.W)) {
        when(c.ropWide.B) { ropFullPartialRaw := io.host.wdata }
      }
      is(HostRegs.ROP_FULL_RESOLVE.U(16.W)) {
        when(c.ropWide.B) { ropFullResolveRaw := io.host.wdata }
      }
      is(HostRegs.ROP_BLEND_CTL.U(16.W)) { ropBlendCtlRaw := io.host.wdata }
      is(HostRegs.ROP_BLEND_CONST0.U(16.W)) {
        ropBlendConst0 := io.host.wdata
      }
      is(HostRegs.ROP_BLEND_CONST1.U(16.W)) {
        ropBlendConst1 := io.host.wdata
      }
      is(HostRegs.ROP_BLEND0.U(16.W)) { ropBlendCfg0 := io.host.wdata }
      is(HostRegs.ROP_BLEND1.U(16.W)) { ropBlendCfg1 := io.host.wdata }
      is(HostRegs.ROP_BLEND2.U(16.W)) { ropBlendCfg2 := io.host.wdata }
      is(HostRegs.ROP_BLEND3.U(16.W)) { ropBlendCfg3 := io.host.wdata }
      is(HostRegs.ROP_RESOLVE_BASE.U(16.W)) { ropResolveBase := io.host.wdata }
      is(HostRegs.ROP_RESOLVE_BASE1.U(16.W)) { ropResolveBase1 := io.host.wdata }
      is(HostRegs.ROP_RESOLVE_BASE2.U(16.W)) { ropResolveBase2 := io.host.wdata }
      is(HostRegs.ROP_RESOLVE_BASE3.U(16.W)) { ropResolveBase3 := io.host.wdata }
      is(HostRegs.ROP_RESOLVE_ENABLE.U(16.W)) { ropResolveEnable := io.host.wdata(0) }
      is(HostRegs.ROP_EARLY_Z.U(16.W)) { ropEarlyZ := io.host.wdata(0) }
      is(HostRegs.ROP_EZ_COUNT_OUT.U(16.W)) { ropCountOut := io.host.wdata }
      is(HostRegs.ROP_DEPTH_BOUNDS.U(16.W)) { ropDepthBoundsEnable := io.host.wdata(0) }
      is(HostRegs.ROP_DEPTH_BOUNDS_MIN.U(16.W)) { ropDepthBoundsMin := io.host.wdata }
      is(HostRegs.ROP_DEPTH_BOUNDS_MAX.U(16.W)) { ropDepthBoundsMax := io.host.wdata }
      is(HostRegs.ROP_DEPTH_BIAS.U(16.W)) { ropDepthBias := io.host.wdata.asSInt }
      is(HostRegs.ROP_HIZ.U(16.W)) { ropHizEnable := io.host.wdata(0) }
      is(HostRegs.ROP_COLOR_COUNT.U(16.W)) { ropColorCount := io.host.wdata(2, 0) }
      is(HostRegs.ROP_COLOR_BASE1.U(16.W)) { ropColorBase1 := io.host.wdata }
      is(HostRegs.ROP_COLOR_BASE2.U(16.W)) { ropColorBase2 := io.host.wdata }
      is(HostRegs.ROP_COLOR_BASE3.U(16.W)) { ropColorBase3 := io.host.wdata }
      is(HostRegs.ROP_COLOR_FORMAT1.U(16.W)) { ropColorFormat1 := io.host.wdata(5, 0) }
      is(HostRegs.ROP_COLOR_FORMAT2.U(16.W)) { ropColorFormat2 := io.host.wdata(5, 0) }
      is(HostRegs.ROP_COLOR_FORMAT3.U(16.W)) { ropColorFormat3 := io.host.wdata(5, 0) }
      is(HostRegs.ROP_BLEND_MODE1.U(16.W)) { ropBlendMode1 := io.host.wdata(3, 0) }
      is(HostRegs.ROP_BLEND_MODE2.U(16.W)) { ropBlendMode2 := io.host.wdata(3, 0) }
      is(HostRegs.ROP_BLEND_MODE3.U(16.W)) { ropBlendMode3 := io.host.wdata(3, 0) }
      is(HostRegs.ROP_WRITE_MASK1.U(16.W)) { ropWriteMask1 := io.host.wdata(3, 0) }
      is(HostRegs.ROP_WRITE_MASK2.U(16.W)) { ropWriteMask2 := io.host.wdata(3, 0) }
      is(HostRegs.ROP_WRITE_MASK3.U(16.W)) { ropWriteMask3 := io.host.wdata(3, 0) }
      is(HostRegs.ROP_CLEAR_COLOR0_1.U(16.W)) { ropClearColor0_1 := io.host.wdata }
      is(HostRegs.ROP_CLEAR_COLOR0_2.U(16.W)) { ropClearColor0_2 := io.host.wdata }
      is(HostRegs.ROP_CLEAR_COLOR0_3.U(16.W)) { ropClearColor0_3 := io.host.wdata }
      is(HostRegs.ROP_QUERY_ADDR.U(16.W)) { ropQueryAddr := io.host.wdata }
      is(HostRegs.PS_ADDR.U(16.W)) { psAddr := io.host.wdata }
      is(HostRegs.PS_MASK.U(16.W)) { psMask := io.host.wdata(10, 0) }
      is(HostRegs.PS_KIND.U(16.W)) { psKind := io.host.wdata(1, 0) }
      is(HostRegs.PS_ZERO_WORDS.U(16.W)) {
        psZeroWords := io.host.wdata(3, 0)
      }
      is(HostRegs.PS_CMD.U(16.W)) {
        when(io.host.wdata(0)) {
          psStartAdd := true.B
          psDone := false.B
          psFault := 0.U
        }
        when(io.host.wdata(1)) {
          psStartZero := true.B
          psDone := false.B
          psFault := 0.U
        }
        when(io.host.wdata(2)) {
          psClearPending := true.B
          psDone := false.B
          psFault := 0.U
        }
      }
      is(HostRegs.ROP_RESOLVE_DEPTH_MODE.U(16.W)) {
        ropResolveDepthMode := io.host.wdata(2, 0)
      }
      is(HostRegs.ROP_RESOLVE_STENCIL_MODE.U(16.W)) {
        ropResolveStencilMode := io.host.wdata(2, 0)
      }
      is(HostRegs.ROP_RESOLVE_DEPTH_BASE.U(16.W)) {
        ropResolveDepthBase := io.host.wdata
      }
      is(HostRegs.ROP_RESOLVE_STENCIL_BASE.U(16.W)) {
        ropResolveStencilBase := io.host.wdata
      }
      is(HostRegs.ROP_START.U(16.W)) {
        when(io.host.wdata(0)) {
          ropStart := true.B
          ropDone := false.B
          ropFault := 0.U
        }
      }
      is(HostRegs.CP_ENABLE.U(16.W)) {
        // Legacy register: always context 0, independent of CP_CTX_SEL.
        cpEnable(0) := io.host.wdata(0)
      }
      is(HostRegs.CP_RING_BASE.U(16.W)) {
        cpRingBase(0) := Cat(0.U((c.addrBits - 32).W), io.host.wdata)
      }
      is(HostRegs.CP_RING_SIZE.U(16.W)) { cpRingSize(0) := io.host.wdata }
      is(HostRegs.CP_RING_TAIL.U(16.W)) {
        cpRingTail(0) := io.host.wdata
        cpPublished(0) := cpPublished(0) + 1.U
      }
      is(HostRegs.CP_FENCE_SEQ_LO.U(16.W)) {
        cpFenceSeq(0) := Cat(cpFenceSeq(0)(63, 32), io.host.wdata)
      }
      is(HostRegs.CP_FENCE_SEQ_HI.U(16.W)) {
        cpFenceSeq(0) := Cat(io.host.wdata, cpFenceSeq(0)(31, 0))
      }
      is(HostRegs.CP_IRQ_MASK.U(16.W)) { cpIrqMask(0) := io.host.wdata(3, 0) }
      is(HostRegs.CP_IRQ_CLEAR.U(16.W)) {
        when(io.host.wdata(0)) { cpIrqClear(0) := true.B }
      }
      is(HostRegs.CP_CLEAR_FAULT.U(16.W)) {
        when(io.host.wdata(0)) { cpClearFault(0) := true.B }
      }
      // G7 per-context CSR bank (0x1350..). The selector is shared by the
      // whole bank and defaults to context 0.
      is(HostRegs.CP_CTX_SEL.U(16.W)) {
        when(io.host.wdata(cpCtxBits - 1, 0) <= (nCpCtx - 1).U) {
          cpCtxSel := io.host.wdata(cpCtxBits - 1, 0)
        }
      }
      is(HostRegs.CP_CTX_ENABLE.U(16.W)) { cpEnable(cpCtxSel) := io.host.wdata(0) }
      is(HostRegs.CP_CTX_BASE_LO.U(16.W)) {
        cpRingBase(cpCtxSel) := Cat(0.U((c.addrBits - 32).W), io.host.wdata)
      }
      is(HostRegs.CP_CTX_BASE_HI.U(16.W)) {
        cpRingBase(cpCtxSel) :=
          Cat(io.host.wdata(c.addrBits - 33, 0), cpRingBase(cpCtxSel)(31, 0))
      }
      is(HostRegs.CP_CTX_SIZE.U(16.W)) { cpRingSize(cpCtxSel) := io.host.wdata }
      is(HostRegs.CP_CTX_TAIL.U(16.W)) {
        cpRingTail(cpCtxSel) := io.host.wdata
        cpPublished(cpCtxSel) := cpPublished(cpCtxSel) + 1.U
      }
      is(HostRegs.CP_CTX_FENCE_SEQ_LO.U(16.W)) {
        cpFenceSeq(cpCtxSel) :=
          Cat(cpFenceSeq(cpCtxSel)(63, 32), io.host.wdata)
      }
      is(HostRegs.CP_CTX_FENCE_SEQ_HI.U(16.W)) {
        cpFenceSeq(cpCtxSel) :=
          Cat(io.host.wdata, cpFenceSeq(cpCtxSel)(31, 0))
      }
      is(HostRegs.CP_CTX_IRQ_MASK.U(16.W)) {
        cpIrqMask(cpCtxSel) := io.host.wdata(3, 0)
      }
      is(HostRegs.CP_CTX_CLEAR_FAULT.U(16.W)) {
        when(io.host.wdata(0)) { cpClearFault(cpCtxSel) := true.B }
      }
      is(HostRegs.CP_CTX_IRQ_CLEAR.U(16.W)) {
        when(io.host.wdata(0)) { cpIrqClear(cpCtxSel) := true.B }
      }
      is(HostRegs.CP_CTX_RESET.U(16.W)) {
        when(io.host.wdata(0)) { cpCtxReset(cpCtxSel) := true.B }
      }
      is(HostRegs.CP_CTX_PRIORITY.U(16.W)) {
        cpPriority(cpCtxSel) := io.host.wdata(1, 0)
      }
      is(HostRegs.CP_CTX_WATCHDOG.U(16.W)) {
        cpWatchdog(cpCtxSel) := io.host.wdata
      }
      is(HostRegs.CP_CTX_PREEMPT.U(16.W)) {
        cpPreempt(cpCtxSel) := io.host.wdata(0)
      }
      is(HostRegs.CP_CTX_RESUME.U(16.W)) {
        // Explicit resume: release the request. The CP resumes a saved
        // mid-grid cursor on its next scheduling pass.
        when(io.host.wdata(0)) { cpPreempt(cpCtxSel) := false.B }
      }
      // A2f mid-workgroup checkpoint profile configuration/evidence control.
      is(HostRegs.A2F_CTL.U(16.W)) {
        a2fGlobalEn := io.host.wdata(0)
        when(io.host.wdata(1)) { a2fEvClear := true.B }
      }
      is(HostRegs.A2F_CTX_SEL.U(16.W)) {
        when(io.host.wdata(cpCtxBits - 1, 0) <= (nCpCtx - 1).U) {
          a2fCtxSel := io.host.wdata(cpCtxBits - 1, 0)
        }
      }
      is(HostRegs.A2F_SPILL_BASE_LO.U(16.W)) {
        a2fSpillBase(a2fCtxSel) :=
          Cat(a2fSpillBase(a2fCtxSel)(c.addrBits - 1, 32), io.host.wdata)
      }
      is(HostRegs.A2F_SPILL_BASE_HI.U(16.W)) {
        a2fSpillBase(a2fCtxSel) :=
          Cat(io.host.wdata(c.addrBits - 33, 0),
            a2fSpillBase(a2fCtxSel)(31, 0))
      }
      is(HostRegs.A2F_SPILL_SIZE.U(16.W)) {
        a2fSpillSize(a2fCtxSel) := io.host.wdata
      }
      is(HostRegs.A2F_CTX_CTL.U(16.W)) {
        a2fCtxEnable(a2fCtxSel) := io.host.wdata(0)
        when(io.host.wdata(1)) {
          for (i <- 0 until nCpCtx) {
            when(a2fCtxSel === i.U) { a2fCtxCkptValid(i) := false.B }
          }
        }
      }
      // G7.2 per-context page-table state. Programming these while the
      // context is idle takes effect on its next schedule; the CP pulses
      // flush-by-ASID if the same ASID is repointed at a different root.
      is(HostRegs.CP_CTX_PT_ENABLE.U(16.W)) {
        cpPtEnable(cpCtxSel) := io.host.wdata(0)
      }
      is(HostRegs.CP_CTX_PT_SATP_LO.U(16.W)) {
        cpPtSatp(cpCtxSel) :=
          Cat(cpPtSatp(cpCtxSel)(63, 32), io.host.wdata)
      }
      is(HostRegs.CP_CTX_PT_SATP_HI.U(16.W)) {
        cpPtSatp(cpCtxSel) :=
          Cat(io.host.wdata, cpPtSatp(cpCtxSel)(31, 0))
      }
      is(HostRegs.CP_CTX_PT_VMID.U(16.W)) {
        cpPtVmid(cpCtxSel) := io.host.wdata(7, 0)
      }
      is(HostRegs.GFX_VM_FAULT_CLEAR.U(16.W)) {
        when(io.host.wdata(0)) { gfxFaultClearPulse := true.B }
      }
      is(HostRegs.CP_VM_FLUSH.U(16.W)) {
        when(io.host.wdata(0)) { cpVmFlushPulse := true.B }
      }
      is(HostRegs.CP_VM_FLUSH_ASID.U(16.W)) {
        cpVmFlushAsidVal := io.host.wdata(MMU.ASID_BITS - 1, 0)
        cpVmFlushAsidPulse := true.B
      }
      is(HostRegs.CP_CTX_RING_MODE.U(16.W)) {
        cpRingMode(cpCtxSel) := io.host.wdata(0)
      }
      is(HostRegs.CP_CTX_ENGINE.U(16.W)) {
        cpEngine(cpCtxSel) := io.host.wdata(1, 0)
      }
      is(HostRegs.A5D2_CTL.U(16.W)) {
        when(io.host.wdata(31, 2) === 0.U &&
             !(cp.io.busy || cp.io.overlapStats.parked)) {
          a5d2Enable := io.host.wdata(0)
          when(io.host.wdata(1)) { a5d2ClearPulse := true.B }
        }
      }
      is(HostRegs.MMU_ENABLE.U(16.W)) { mmuEnable := io.host.wdata(0) }
      is(HostRegs.MMU_SATP_LO.U(16.W)) { mmuSatpLo := io.host.wdata }
      is(HostRegs.MMU_SATP_HI.U(16.W)) { mmuSatpHi := io.host.wdata }
      is(HostRegs.MMU_FLUSH.U(16.W)) {
        // One-cycle flush pulse, delivered to every CU's TLB/page-walk cache.
        when(io.host.wdata(0)) { mmuFlush := true.B }
      }
      is(HostRegs.MMU_PRIV.U(16.W)) { mmuPriv := io.host.wdata(2, 0) }
      is(HostRegs.MMU_FLUSH_ASID.U(16.W)) {
        // Flush only the non-global TLB/PWC entries of this ASID (SFENCE.VMA
        // with an ASID). The ASID itself lives in SATP_HI bits [27:12].
        mmuFlushAsidVal := io.host.wdata(MMU.ASID_BITS - 1, 0)
        mmuFlushAsid := true.B
      }
      is(HostRegs.SH_MMU_FLUSH_ALL.U(16.W)) {
        when(io.host.wdata(0)) { shFlushAllPulse := true.B }
      }
      is(HostRegs.SH_MMU_FLUSH_ASID.U(16.W)) {
        shFlushAsidVal := io.host.wdata(MMU.ASID_BITS - 1, 0)
        shFlushAsidPulse := true.B
      }
      is(HostRegs.SH_MMU_FLUSH_VMID.U(16.W)) {
        shFlushVmidVal := io.host.wdata(7, 0)
        shFlushVmidPulse := true.B
      }
      is(HostRegs.SH_MMU_VMID.U(16.W)) { mmuVmid := io.host.wdata(7, 0) }
      is(HostRegs.TS_MMU_CTL.U(16.W)) {
        tsMmuEnable := io.host.wdata(0)
        tsMmuNested := io.host.wdata(1)
      }
      is(HostRegs.TS_MMU_S2_SATP_LO.U(16.W)) {
        tsMmuSatpLo := io.host.wdata
      }
      is(HostRegs.TS_MMU_S2_SATP_HI.U(16.W)) {
        tsMmuSatpHi := io.host.wdata
      }
      is(HostRegs.TS_MMU_FLUSH.U(16.W)) {
        when(io.host.wdata(0)) { tsFlushPulse := true.B }
      }
      is(HostRegs.TS_MMU_FLUSH_ASID.U(16.W)) {
        tsFlushAsidVal := io.host.wdata(MMU.ASID_BITS - 1, 0)
        tsFlushAsidPulse := true.B
      }
      is(HostRegs.TS_MMU_FAULT_CLEAR.U(16.W)) {
        when(io.host.wdata(0)) { gfxFaultClearPulse := true.B }
      }
      is(HostRegs.L2_CTL.U(16.W)) {
        // Runtime L2 enable for the on/off differential. Flush/invalidate are
        // one-cycle requests latched by the L2; the host polls L2_STATUS. The
        // harness only changes `enable` while the device is quiescent
        // (sim/main.cpp writes it once after reset).
        when(c.useL2.B) {
          l2En := io.host.wdata(0)
          when(io.host.wdata(1)) { l2HostFlush := true.B }
          when(io.host.wdata(2)) { l2HostInvalidate := true.B }
        }
      }
      is(HostRegs.L2_ECC_CTL.U(16.W)) {
        when(c.useL2.B) {
          l2EccInjectValid := io.host.wdata(0)
          l2EccInjectDouble := io.host.wdata(1)
          l2EccInjectBit := io.host.wdata(12, 3)
          when(io.host.wdata(2)) { l2EccClearFault := true.B }
        }
      }
      is(HostRegs.L2_ECC_ADDR.U(16.W)) {
        when(c.useL2.B) {
          l2EccInjectAddr :=
            Cat(0.U((c.addrBits - 32).W), io.host.wdata)
        }
      }
      is(HostRegs.L2_QOS_CTL.U(16.W)) {
        when(c.useL2.B) { l2QosEnable := io.host.wdata(0) }
      }
      is(HostRegs.L2_POLICY_CTL.U(16.W)) {
        when(c.useL2.B) {
          val reqPolicy = io.host.wdata(1, 0)
          val reserved = io.host.wdata(31, 3).orR
          when(!reserved && reqPolicy =/= 3.U) {
            l2Policy := reqPolicy
            when(io.host.wdata(2)) { l2PolicyFault := false.B }
          }.otherwise {
            // Unsupported encoding/reserved bits: reject loudly (keep the
            // previous policy) with sticky fault, count and raw-value evidence.
            l2PolicyFault := true.B
            l2PolicyFaults := l2PolicyFaults + 1.U
            l2PolicyLast := io.host.wdata
          }
        }
      }
      is(HostRegs.L2X_CTL.U(16.W)) {
        if (c.l2LineBytes != 64 || c.l2CompBacking || c.l2PolicySideband) {
          val w = io.host.wdata
          val expLine = if (c.l2LineBytes == 128) 1.U(2.W) else 0.U(2.W)
          val valid = !w(31, 8).orR && !w(3, 1).orR &&
            w(5, 4) === expLine && (!w(0) || c.l2CompBacking.B)
          when(valid) {
            l2xCompEnable := w(0)
            when(w(6)) {
              l2xFault := false.B
              l2xSidebandClear := true.B
            }
            when(w(7)) {
              l2xClearCounters := true.B
              l2xSidebandClearCounters := true.B
            }
          }.otherwise {
            l2xFault := true.B
            l2xFaults := l2xFaults + 1.U
            l2xLastReject := w
          }
        }
      }
      is(HostRegs.MEMHINT_CTL.U(16.W)) {
        if (c.l2PolicySideband) {
          val w = io.host.wdata
          when(!w(31, 16).orR) {
            memHintCpEn := w(0)
            memHintDmaEn := w(1)
            memHintCpReadPolicy := w(4, 2)
            memHintCpWritePolicy := w(7, 5)
            memHintDmaReadPolicy := w(10, 8)
            memHintDmaWritePolicy := w(13, 11)
            when(w(14)) { memHintFault := false.B }
            when(w(15)) { memHintClearCounters := true.B }
          }.otherwise {
            // Reserved control bits reject loudly while previous controls
            // stay latched; sticky fault, count and raw value are kept.
            memHintFault := true.B
            memHintFaults := memHintFaults + 1.U
            memHintLast := w
          }
        }
      }
      is(HostRegs.L2_SCRUB_CTL.U(16.W)) {
        when(c.useL2.B) {
          when(!io.host.wdata(31, 3).orR) {
            l2ScrubEnable := io.host.wdata(0)
            l2ScrubFaultInject := io.host.wdata(2)
            when(io.host.wdata(1)) {
              l2ScrubClearFault := true.B
              l2ScrubCtlFault := false.B
            }
          }.otherwise {
            l2ScrubCtlFault := true.B
            l2ScrubCtlFaults := l2ScrubCtlFaults + 1.U
          }
        }
      }
      is(HostRegs.FABRIC_CTL.U(16.W)) {
        if (c.memFabric) {
          val w = io.host.wdata
          val valid = !w(31, 4).orR
          when(valid) {
            fabricModeReg := w(0)
            fabricCompGeneralEn := w(1)
            when(w(2)) {
              fabricFault := false.B
              fabricMetaFaultClear := true.B
            }
            when(w(3)) { fabricMetaInjectPulse := true.B }
          }.otherwise {
            fabricFault := true.B
            fabricFaults := fabricFaults + 1.U
            fabricLastReject := w
          }
        }
      }
      is(HostRegs.FABRIC_COMP_ADDR.U(16.W)) {
        if (c.memFabric) { fabricCompAddrLo := io.host.wdata }
      }
      is(HostRegs.FABRIC_SNOOP_ADDR_LO.U(16.W)) {
        if (c.memFabric) { fabricSnoopAddrLo := io.host.wdata }
      }
      is(HostRegs.FABRIC_SNOOP_ADDR_HI.U(16.W)) {
        if (c.memFabric) {
          when(io.host.wdata(31, 8) =/= 0.U) {
            fabricFault := true.B
            fabricFaults := fabricFaults + 1.U
            fabricLastReject := io.host.wdata
          }.otherwise {
            fabricSnoopAddrHi := io.host.wdata(7, 0)
          }
        }
      }
      is(HostRegs.MEMCTL_CTL.U(16.W)) {
        if (c.memCtl) {
          val w = io.host.wdata
          val lineMode = w(5, 4)
          val valid = !w(31, 8).orR && lineMode === 0.U
          when(valid) {
            memCtlEnable := w(0)
            memCtlRefreshEnable := w(1)
            memCtlAgingEnable := w(2)
            when(w(3)) { memCtlForceRefresh := true.B }
            when(w(6)) { memCtlFault := false.B }
            when(w(7)) { memCtlClearCounters := true.B }
          }.otherwise {
            // Reserved bits, line mode 1 (unsupported 128 B) and modes 2/3
            // are rejected loudly: previous controls stay, sticky fault +
            // count + raw-value evidence latch.
            memCtlFault := true.B
            memCtlFaults := memCtlFaults + 1.U
            memCtlLastReject := w
          }
        }
      }
      is(HostRegs.SCRATCH0.U(16.W)) { scratch(0) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 4).U(16.W)) { scratch(1) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 8).U(16.W)) { scratch(2) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 12).U(16.W)) { scratch(3) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 16).U(16.W)) { scratch(4) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 20).U(16.W)) { scratch(5) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 24).U(16.W)) { scratch(6) := io.host.wdata }
      is((HostRegs.SCRATCH0 + 28).U(16.W)) { scratch(7) := io.host.wdata }
      is(HostRegs.PERF_CTL.U(16.W)) {
        when(io.host.wdata(0)) {
          perfClear := true.B
          kernelSeq := 0.U
          perfGridCycles := 0.U
          perfKernelCount := 0.U
          perfLastKernelCycles := 0.U
          perfFenceCycles := 0.U
          perfLastGrid := 0.U
          perfLastBlock := 0.U
          perfGridStart := cycle
          for (i <- 0 until c.numCU) {
            cuTraceIdx(i) := 0.U
            cuPcIdx(i) := 0.U
          }
        }
      }
    }
    // Per-CU perf window: only the two read-index registers are writable.
    when(io.host.addr >= HostRegs.PERF_CU_BASE.U &&
         io.host.addr < HostRegs.PERF_CU_END.U) {
      val perfCuOff = io.host.addr - HostRegs.PERF_CU_BASE.U
      val perfCuSel = perfCuOff(11, 8)
      val perfCuReg = perfCuOff(7, 0)
      when(perfCuSel < c.numCU.U) {
        for (i <- 0 until c.numCU) {
          when(perfCuSel === i.U) {
            when(perfCuReg === HostRegs.PERF_CU_TRACE_INDEX.U) {
              cuTraceIdx(i) := io.host.wdata(8, 0)
            }
            when(perfCuReg === HostRegs.PERF_CU_PC_INDEX.U) {
              cuPcIdx(i) := io.host.wdata(5, 0)
            }
          }
        }
      }
    }
  }
  when(a5d2RejectNow) {
    a5d2Rejects := a5d2Rejects + 1.U
    a5d2Fault := 0x5f.U
    a5d2LastReject := a5d2RejectDetail
  }

  // One launch source: a host CONTROL.start write, or the MCU's direct-launch
  // doorbell (bring-up path; the production path is the MCU programming the CP
  // and ringing CP_RING_TAIL). The MCU doorbell is ignored in CP mode so it
  // cannot bypass the ring.
  val hostStart = io.host.valid && io.host.write &&
    (io.host.addr === HostRegs.CONTROL.U(16.W)) && io.host.wdata(0)
  val mcuStart = mcu.io.gpuLaunch && !cpEnableSrc
  // Host launch-geometry validation. The legacy 1-D GRID/BLOCK writes mirror
  // into these axes, so old programs hit the same valid path; malformed 2-D or
  // 3-D shapes latch the host fault bit instead of truncating.
  val hostGridTotal = Wire(UInt(48.W))
  hostGridTotal := gridXReg(15, 0) * gridYReg(15, 0) * gridZReg(15, 0)
  val hostBlockTotal = Wire(UInt(32.W))
  hostBlockTotal := blockXReg(9, 0) * blockYReg(9, 0) * blockZReg(9, 0)
  val hostGridOk = gridXReg >= 1.U && gridXReg <= 65535.U &&
    gridYReg >= 1.U && gridYReg <= 65535.U &&
    gridZReg >= 1.U && gridZReg <= 65535.U &&
    hostGridTotal <= "hFFFFFFFF".U
  val hostBlockOk = blockXReg >= 1.U && blockXReg <= 128.U &&
    blockYReg >= 1.U && blockYReg <= 128.U &&
    blockZReg >= 1.U && blockZReg <= 128.U &&
    hostBlockTotal >= 1.U && hostBlockTotal <= 128.U
  when(hostStart || mcuStart) {
    doneReg := false.B
    faultReg := !(hostGridOk && hostBlockOk)
    faultCode := 0.U
    nextWg := 0.U
    doneCnt := 0.U
    for (i <- 0 until c.numCU) { cuBusy(i) := false.B }
    when(hostGridOk && hostBlockOk) {
      running := true.B
      launchCode := codeAddr
      launchConst := constAddr
      launchGrid := hostGridTotal(31, 0)
      launchBlock := hostBlockTotal(31, 0)
      launchGridX := gridXReg(15, 0)
      launchGridY := gridYReg(15, 0)
      launchGridZ := gridZReg(15, 0)
      launchBlockX := blockXReg(9, 0)
      launchBlockY := blockYReg(9, 0)
      launchBlockZ := blockZReg(9, 0)
      launchEntry := entryReg
      kernelSeq := kernelSeq + 1.U
      perfGridStart := cycle
      perfLastGrid := hostGridTotal(31, 0)
      perfLastBlock := hostBlockTotal(9, 0)
    }.otherwise {
      running := false.B
    }
  }

  // ---------------------------------------------------------- launch source
  // Exactly one source feeds the scheduler. With CP_ENABLE clear the legacy
  // host path generates `launchGrid` workgroups from the launch registers.
  val hostLaunch = Wire(Decoupled(new KernelLaunch(c)))
  hostLaunch.valid := !cpEnableSrc && running && (nextWg < launchGrid)
  hostLaunch.bits.codeAddr := launchCode
  hostLaunch.bits.constAddr := launchConst
  hostLaunch.bits.wgId := nextWg
  hostLaunch.bits.gridDim := launchGrid(15, 0)
  hostLaunch.bits.blockDim := launchBlock(9, 0)
  hostLaunch.bits.gridX := launchGridX
  hostLaunch.bits.gridY := launchGridY
  hostLaunch.bits.gridZ := launchGridZ
  hostLaunch.bits.blockX := launchBlockX
  hostLaunch.bits.blockY := launchBlockY
  hostLaunch.bits.blockZ := launchBlockZ
  hostLaunch.bits.entryPc := launchEntry
  hostLaunch.bits.checkpointRestore := Cat(psKind, false.B)

  val launchSrc = Wire(Decoupled(new KernelLaunch(c)))
  launchSrc.valid := Mux(cpEnableSrc, cp.io.launch.valid, hostLaunch.valid)
  launchSrc.bits.codeAddr := Mux(cpEnableSrc, cp.io.launch.bits.codeAddr, hostLaunch.bits.codeAddr)
  launchSrc.bits.constAddr := Mux(cpEnableSrc, cp.io.launch.bits.constAddr, hostLaunch.bits.constAddr)
  launchSrc.bits.wgId := Mux(cpEnableSrc, cp.io.launch.bits.wgId, hostLaunch.bits.wgId)
  launchSrc.bits.gridDim := Mux(cpEnableSrc, cp.io.launch.bits.gridDim, hostLaunch.bits.gridDim)
  launchSrc.bits.blockDim := Mux(cpEnableSrc, cp.io.launch.bits.blockDim, hostLaunch.bits.blockDim)
  launchSrc.bits.gridX := Mux(cpEnableSrc, cp.io.launch.bits.gridX, hostLaunch.bits.gridX)
  launchSrc.bits.gridY := Mux(cpEnableSrc, cp.io.launch.bits.gridY, hostLaunch.bits.gridY)
  launchSrc.bits.gridZ := Mux(cpEnableSrc, cp.io.launch.bits.gridZ, hostLaunch.bits.gridZ)
  launchSrc.bits.blockX := Mux(cpEnableSrc, cp.io.launch.bits.blockX, hostLaunch.bits.blockX)
  launchSrc.bits.blockY := Mux(cpEnableSrc, cp.io.launch.bits.blockY, hostLaunch.bits.blockY)
  launchSrc.bits.blockZ := Mux(cpEnableSrc, cp.io.launch.bits.blockZ, hostLaunch.bits.blockZ)
  launchSrc.bits.entryPc := Mux(cpEnableSrc, cp.io.launch.bits.entryPc, hostLaunch.bits.entryPc)
  launchSrc.bits.checkpointRestore := Mux(cpEnableSrc,
    cp.io.launch.bits.checkpointRestore, hostLaunch.bits.checkpointRestore)

  // Workgroup dispatch: at most one new workgroup per cycle, lowest idle CU.
  val idle = VecInit((0 until c.numCU).map(i => !cuBusy(i)))
  val sel = PriorityEncoder(idle)
  val canLaunch = launchSrc.valid && idle.asUInt.orR
  for (i <- 0 until c.numCU) {
    cus(i).io.launch.valid := canLaunch && (sel === i.U)
    cus(i).io.launch.bits := launchSrc.bits
  }
  val launchReady = VecInit((0 until c.numCU).map(i => cus(i).io.launch.ready))(sel)
  val launchFire = canLaunch && launchReady
  // Drop the selected CU's non-coherent L1D at the submission boundary (G4.6).
  when(launchFire) {
    submissionInvalidate :=
      VecInit((0 until c.numCU).map(i => sel === i.U)).asUInt
  }
  launchSrc.ready := launchFire
  cp.io.launch.ready := cpEnableSrc && launchFire
  hostLaunch.ready := !cpEnableSrc && launchFire
  when(launchFire) {
    cuBusy(sel) := true.B
    when(!cpEnableSrc) { nextWg := nextWg + 1.U }
  }

  // ------------------------------------------------------------ completions
  // Every WgDone feeds the completion counter. When the ring is enabled it is
  // also handed to the CP (which is single-outstanding, so at most one CU can
  // complete per CP launch); when the ring is disabled the counter alone
  // drives the host STATUS register. No event is counted twice and the host
  // completion path is gated off in CP mode.
  // Select on `valid`, not `fire`: `fire` depends on `ready`, which in CP mode
  // depends on the selected completion, so deriving the select from `fire`
  // would close a combinational loop.
  val doneValids = VecInit((0 until c.numCU).map(i => cus(i).io.done.valid))
  val doneSel = PriorityEncoder(doneValids)
  val doneAny = doneValids.asUInt.orR
  val doneFires = VecInit((0 until c.numCU).map(i => cus(i).io.done.fire))
  for (i <- 0 until c.numCU) {
    cus(i).io.done.ready := Mux(cpEnableSrc,
      cp.io.wgDone.ready && (doneSel === i.U),
      true.B)
    when(cus(i).io.done.fire) {
      cuBusy(i) := false.B
      when(cus(i).io.done.bits.fault) {
        faultReg := true.B
        faultCode := cus(i).io.done.bits.faultCode
      }
    }
  }
  cp.io.wgDone.valid := cpEnableSrc && doneAny
  val doneBits = VecInit((0 until c.numCU).map(i => cus(i).io.done.bits))
  cp.io.wgDone.bits := doneBits(doneSel)

  val doneNow = PopCount(doneFires)
  when(doneNow =/= 0.U) { doneCnt := doneCnt + doneNow }

  val gridFinished = !cpEnableSrc && running && (nextWg >= launchGrid) &&
    (doneCnt + doneNow === launchGrid)
  when(gridFinished && !l2PendKernel && !doneReg) {
    when(l2Active) {
      // Hold the grid resident until the L2 has drained its dirty lines.
      l2PendKernel := true.B
    }.otherwise {
      running := false.B
      doneReg := true.B
      fenceAck := fenceSeq
      perfLastKernelCycles := (cycle - perfGridStart)(31, 0)
      perfFenceCycles := (cycle - perfGridStart)(31, 0)
      perfKernelCount := perfKernelCount + 1.U
    }
  }

  // Wall-clock cycles with a grid resident (sum over kernels). This is the
  // denominator for the GPU-timeline rows; per-CU active/idle comes from the
  // CU counters.
  when(running && !perfClear) { perfGridCycles := perfGridCycles + 1.U }

  // ------------------------------------------------------ graphics control
  // The CP drives the rasterizer and ROP while the ring is enabled; the host
  // MMIO path is unchanged otherwise.
  raster.io.start := Mux(cpEnableSrc, cp.io.raster.start, rasterStart)
  raster.io.vertexBase :=
    Mux(cpEnableSrc, cp.io.raster.vertexBase, Cat(0.U((c.addrBits - 32).W), rVBase))
  raster.io.triCount := Mux(cpEnableSrc, cp.io.raster.triCount, rTris)
  raster.io.fragBase :=
    Mux(cpEnableSrc, cp.io.raster.fragBase, Cat(0.U((c.addrBits - 32).W), rFBase))
  raster.io.countAddr :=
    Mux(cpEnableSrc, cp.io.raster.countAddr, Cat(0.U((c.addrBits - 32).W), rCountAddr))
  raster.io.widthIn := Mux(cpEnableSrc, cp.io.raster.widthIn, rWidth(15, 0))
  raster.io.heightIn := Mux(cpEnableSrc, cp.io.raster.heightIn, rHeight(15, 0))
  raster.io.scissorX := rScissorX
  raster.io.scissorY := rScissorY
  raster.io.scissorW := rScissorW
  raster.io.scissorH := rScissorH
  raster.io.interp := rInterp
  raster.io.interp2 := rInterp2
  raster.io.interp3 := rInterp3
  raster.io.interp4 := rInterp4
  raster.io.noPersp0 := rNoPersp0
  raster.io.noPersp1 := rNoPersp1
  raster.io.noPersp2 := rNoPersp2
  raster.io.noPersp3 := rNoPersp3
  raster.io.centroid0 := Mux(cpEnableSrc, false.B, rCentroid0)
  raster.io.centroid1 := Mux(cpEnableSrc, false.B, rCentroid1)
  raster.io.centroid2 := Mux(cpEnableSrc, false.B, rCentroid2)
  raster.io.centroid3 := Mux(cpEnableSrc, false.B, rCentroid3)
  // The CP DRAW descriptor is still the 1x layout; host MMIO selects MSAA.
  raster.io.samples := Mux(cpEnableSrc, 1.U, rSamples)
  // The CP DRAW descriptor has no derivative or depth-bias-slope bit; host
  // MMIO owns them.
  raster.io.derivatives := Mux(cpEnableSrc, false.B, rDeriv)
  raster.io.biasSlope := Mux(cpEnableSrc, false.B, rBiasSlope)
  // The ring path is still triangle-only; the host MMIO path selects points
  // and lines, matching the assembler topology.
  raster.io.primKind := Mux(cpEnableSrc, 0.U, rPrimKind)
  raster.io.polygonMode := Mux(cpEnableSrc, 0.U, rPolygonMode)
  raster.io.perVertexPointSize := Mux(cpEnableSrc, false.B, rPointSizeVertex)
  raster.io.perTriangleScissor := Mux(cpEnableSrc, false.B, rPerTriangleScissor)
  raster.io.pointSize := Mux(cpEnableSrc, 65536.U, rPointSize)
  raster.io.lineWidth := Mux(cpEnableSrc, 65536.U, rLineWidth)
  // The CP DRAW descriptor remains the legacy 1x path; host MMIO selects
  // per-sample shading for raw 4x/8x raster jobs.
  raster.io.sampleShading := Mux(cpEnableSrc, false.B, rSampleShading)
  raster.io.shadedSamples := Mux(cpEnableSrc, 0.U, rShadedSamples)
  cp.io.raster.busy := raster.io.busy
  cp.io.raster.done := raster.io.done
  cp.io.raster.fragCount := raster.io.fragCount
  cp.io.raster.fault := raster.io.fault
  when(raster.io.done) {
    when(raster.io.fault =/= 0.U) { rasterFault := raster.io.fault }
    when(l2Active) { l2PendRaster := true.B }.otherwise { rasterDone := true.B }
  }

  // G6.1 primitive assembler (host MMIO path only; the ring path keeps the
  // pre-transformed-rasterizer command sequence).
  asm.io.start := asmStart && !asm.io.busy
  asm.io.inBase := Cat(0.U((c.addrBits - 32).W), asmInBase)
  asm.io.vertexCount := asmVCount
  asm.io.inputCount := asmInputCount
  asm.io.primCount := asmPrimCount
  asm.io.topology := asmTopology
  asm.io.indexed := asmIndexed
  asm.io.indexBase := Cat(0.U((c.addrBits - 32).W), asmIndexBase)
  asm.io.indexFormat := asmIndexFormat
  asm.io.indexFirst := asmIndexFirst
  asm.io.vertexOffset := asmVertexOffset
  asm.io.vertexBaseIndex := asmVertexBaseIndex
  asm.io.restartEnable := asmRestart
  asm.io.instanceCount := asmInstanceCount
  asm.io.instanceStride := asmInstanceStride
  asm.io.inStride := asmInStride(15, 0)
  asm.io.triBase := Cat(0.U((c.addrBits - 32).W), asmTriBase)
  asm.io.primCountAddr := Cat(0.U((c.addrBits - 32).W), asmPrimCountAddr)
  asm.io.tvBase := Cat(0.U((c.addrBits - 32).W), asmTvBase)
  asm.io.vpX := asmVpX
  asm.io.vpY := asmVpY
  asm.io.vpW := asmVpW
  asm.io.vpH := asmVpH
  asm.io.depthMin := asmDepthMin
  asm.io.depthMax := asmDepthMax
  asm.io.depthClamp := asmDepthClamp
  asm.io.negativeOneToOne := asmNegativeOneToOne
  asm.io.cullFront := asmCull(0)
  asm.io.cullBack := asmCull(1)
  asm.io.frontCcw := asmFrontCcw
  asm.io.provokingLast := asmProvoking(0)
  asm.io.guard := asmGuard
  asm.io.payloadOffset := asmPayloadOff
  asm.io.attrOffset := asmAttrOff
  asm.io.attr2Offset := asmAttr2Off
  asm.io.attr3Offset := asmAttr3Off
  asm.io.attr4Offset := asmAttr4Off
  asm.io.attr16 := asmAttr16
  asm.io.pointSizeOffset := asmPointSizeOff
  asm.io.viewportIndexOffset := asmVpIndexOff
  asm.io.viewportCount := asmVpCount
  asm.io.viewportTableBase := Cat(0.U((c.addrBits - 32).W), asmVpTable)
  asm.io.clipOffset := asmClipOff.pad(16)
  asm.io.clipCount := asmClipCount
  asm.io.cullOffset := asmCullOff.pad(16)
  asm.io.cullCount := asmCullCount
  when(asm.io.done) {
    asmDone := true.B
    when(asm.io.fault =/= 0.U) { asmFault := asm.io.fault }
  }

  rop.io.start := Mux(cpEnableSrc, cp.io.rop.start, ropStart)
  rop.io.cfg.fragBase :=
    Mux(cpEnableSrc, cp.io.rop.fragBase, Cat(0.U((c.addrBits - 32).W), ropFragBase))
  rop.io.cfg.colorBase :=
    Mux(cpEnableSrc, cp.io.rop.colorBase, Cat(0.U((c.addrBits - 32).W), ropColorBase))
  rop.io.cfg.depthBase :=
    Mux(cpEnableSrc, cp.io.rop.depthBase, Cat(0.U((c.addrBits - 32).W), ropDepthBase))
  rop.io.cfg.fragCount := Mux(cpEnableSrc, cp.io.rop.fragCount, ropFragCount)
  rop.io.cfg.widthIn := Mux(cpEnableSrc, cp.io.rop.widthIn, ropWidth(15, 0))
  rop.io.cfg.heightIn := Mux(cpEnableSrc, cp.io.rop.heightIn, ropHeight(15, 0))
  rop.io.cfg.depthEnable := Mux(cpEnableSrc, cp.io.rop.depthEnable, ropDepthEnable)
  rop.io.cfg.depthWrite := Mux(cpEnableSrc, cp.io.rop.depthWrite, ropDepthWrite)
  rop.io.cfg.depthFunc := Mux(cpEnableSrc, cp.io.rop.depthFunc, ropDepthFunc)
  // Default-profile extended blend configuration rides in the widened
  // blendMode ports without adding ROP ports: low 32 bits carry the word,
  // high 32 bits of target 0/1 carry the RGBA16 constant halves. When CTL
  // bit0 is clear the top drives the legacy 4-bit mode zero-extended so
  // legacy/CP jobs are byte-for-byte unchanged; reserved CTL bits inject an
  // invalid src factor word so the ROP faults 3 loudly.
  val ropBlendExtOn = ropBlendCtlRaw(0)
  val ropBlendCtlBad = ropBlendCtlRaw(31, 1).orR
  val ropBlendBadWord = "h8000001F".U(32.W)
  // Mixed per-target configs: a target with an extended word uses it; a
  // target whose extended word is zero keeps its legacy 4-bit mode even when
  // another target enables the extended window.
  val ropBlendWord0 = Mux(cpEnableSrc, Cat(0.U(28.W), cp.io.rop.blendMode),
    Mux(ropBlendCtlBad, ropBlendBadWord,
      Mux(ropBlendExtOn && (ropBlendCfg0 =/= 0.U), ropBlendCfg0,
        Cat(0.U(28.W), ropBlendMode))))
  val ropBlendWord1 = Mux(cpEnableSrc, 0.U(32.W),
    Mux(ropBlendCtlBad, ropBlendBadWord,
      Mux(ropBlendExtOn && (ropBlendCfg1 =/= 0.U), ropBlendCfg1,
        Cat(0.U(28.W), ropBlendMode1))))
  val ropBlendWord2 = Mux(cpEnableSrc, 0.U(32.W),
    Mux(ropBlendCtlBad, ropBlendBadWord,
      Mux(ropBlendExtOn && (ropBlendCfg2 =/= 0.U), ropBlendCfg2,
        Cat(0.U(28.W), ropBlendMode2))))
  val ropBlendWord3 = Mux(cpEnableSrc, 0.U(32.W),
    Mux(ropBlendCtlBad, ropBlendBadWord,
      Mux(ropBlendExtOn && (ropBlendCfg3 =/= 0.U), ropBlendCfg3,
        Cat(0.U(28.W), ropBlendMode3))))
  rop.io.cfg.blendMode := Cat(Mux(cpEnableSrc, 0.U(32.W), ropBlendConst0),
                              ropBlendWord0)
  rop.io.cfg.blendMode1 := Cat(Mux(cpEnableSrc, 0.U(32.W), ropBlendConst1),
                               ropBlendWord1)
  rop.io.cfg.blendMode2 := Cat(0.U(32.W), ropBlendWord2)
  rop.io.cfg.blendMode3 := Cat(0.U(32.W), ropBlendWord3)
  rop.io.cfg.writeMask := Mux(cpEnableSrc, cp.io.rop.writeMask, ropWriteMask)
  // G6.4 formats/stencil/clear are host-MMIO only; the CP DRAW descriptor
  // still carries the legacy RGBA8/D24/blend subset.
  rop.io.cfg.colorFormat := Mux(cpEnableSrc, 0.U(6.W), ropColorFormat)
  rop.io.cfg.depthFormat := Mux(cpEnableSrc, 0.U, ropDepthFormat)
  rop.io.cfg.stencilEnable := Mux(cpEnableSrc, false.B, ropStencilEnable)
  rop.io.cfg.stencilFunc := Mux(cpEnableSrc, 0.U, ropStencilFunc)
  rop.io.cfg.stencilRef := Mux(cpEnableSrc, 0.U, ropStencilRef)
  rop.io.cfg.stencilReadMask := Mux(cpEnableSrc, 0.U, ropStencilReadMask)
  rop.io.cfg.stencilWriteMask := Mux(cpEnableSrc, 0.U, ropStencilWriteMask)
  rop.io.cfg.stencilSfail := Mux(cpEnableSrc, 0.U, ropStencilSfail)
  rop.io.cfg.stencilZfail := Mux(cpEnableSrc, 0.U, ropStencilZfail)
  rop.io.cfg.stencilZpass := Mux(cpEnableSrc, 0.U, ropStencilZpass)
  rop.io.cfg.stencilBase := Mux(cpEnableSrc, 0.U,
                                Cat(0.U((c.addrBits - 32).W), ropStencilBase))
  rop.io.cfg.clearMask := Mux(cpEnableSrc, 0.U, ropClearMask)
  rop.io.cfg.clearColor0 := Mux(cpEnableSrc, 0.U(64.W),
    Cat(ropClearColor0Hi, ropClearColor0))
  rop.io.cfg.clearColor1 := Mux(cpEnableSrc, 0.U(64.W),
    Cat(ropClearColor1Hi, ropClearColor1))
  rop.io.cfg.clearDepth := Mux(cpEnableSrc, 0.U, ropClearDepth)
  rop.io.cfg.clearStencil := Mux(cpEnableSrc, 0.U, ropClearStencil)
  rop.io.cfg.samples := Mux(cpEnableSrc, 1.U, ropSamples)
  rop.io.cfg.sampleMask := Mux(cpEnableSrc, 0xF.U, ropSampleMask)
  rop.io.cfg.alphaToCoverage := Mux(cpEnableSrc, false.B, ropAlphaToCoverage)
  rop.io.cfg.alphaToOne := Mux(cpEnableSrc, false.B, ropAlphaToOne)
  rop.io.cfg.wideMode := Mux(cpEnableSrc, 0.U, ropWideMode)
  rop.io.cfg.wideGroup := Mux(cpEnableSrc, 0.U, ropWideGroup)
  rop.io.cfg.wide3Mode := Mux(cpEnableSrc, 0.U, ropWide3Mode)
  if (c.ropWide) {
    rop.io.cfg.wide4Mode := Mux(cpEnableSrc, 0.U, ropWide4Mode)
    rop.io.cfg.wide4NormalMode :=
      Mux(cpEnableSrc, 0.U, ropWide4NormalMode)
    rop.io.cfg.wide4Reserved :=
      Mux(cpEnableSrc, false.B, ropWide4Reserved)
    rop.io.cfg.fullCtl := Mux(cpEnableSrc, 0.U, ropFullCtlRaw)
    rop.io.cfg.fullBlend0 := Mux(cpEnableSrc, 0.U, ropFullBlend0Raw)
    rop.io.cfg.fullBlend1 := Mux(cpEnableSrc, 0.U, ropFullBlend1Raw)
    rop.io.cfg.fullBlend2 := Mux(cpEnableSrc, 0.U, ropFullBlend2Raw)
    rop.io.cfg.fullBlend3 := Mux(cpEnableSrc, 0.U, ropFullBlend3Raw)
    rop.io.cfg.fullConst := Mux(cpEnableSrc, 0.U, ropFullConstRaw)
    rop.io.cfg.fullPartial := Mux(cpEnableSrc, 0.U, ropFullPartialRaw)
    rop.io.cfg.fullResolve := Mux(cpEnableSrc, 0.U, ropFullResolveRaw)
  }
  if (c.ropAtom) {
    val atomReservedBits = ropAtomCtlRaw(31, 2).orR ||
      ropAtomOpRaw(3) || ropAtomOpRaw(31, 8).orR
    rop.io.cfg.atomMode := Mux(cpEnableSrc, 0.U, ropAtomCtlRaw(1, 0))
    rop.io.cfg.atomFormat := Mux(cpEnableSrc, 0.U, ropAtomOpRaw(2, 0))
    rop.io.cfg.atomOp := Mux(cpEnableSrc, 0.U, ropAtomOpRaw(7, 4))
    rop.io.cfg.atomReserved := Mux(cpEnableSrc, false.B, atomReservedBits)
  }
  rop.io.cfg.resolveBase :=
    Mux(cpEnableSrc, 0.U, Cat(0.U((c.addrBits - 32).W), ropResolveBase))
  rop.io.cfg.resolveBase1 :=
    Mux(cpEnableSrc, 0.U, Cat(0.U((c.addrBits - 32).W), ropResolveBase1))
  rop.io.cfg.resolveBase2 :=
    Mux(cpEnableSrc, 0.U, Cat(0.U((c.addrBits - 32).W), ropResolveBase2))
  rop.io.cfg.resolveBase3 :=
    Mux(cpEnableSrc, 0.U, Cat(0.U((c.addrBits - 32).W), ropResolveBase3))
  rop.io.cfg.resolveEnable := Mux(cpEnableSrc, false.B, ropResolveEnable)
  rop.io.cfg.earlyZ := Mux(cpEnableSrc, cp.io.rop.earlyZ, ropEarlyZ)
  rop.io.cfg.countOut :=
    Mux(cpEnableSrc, cp.io.rop.countOut,
        Cat(0.U((c.addrBits - 32).W), ropCountOut))
  // Depth bounds/bias and Hi-Z are host/ICD-path features; the CP DRAW
  // descriptor still carries only the legacy 2-bit depth subset.
  rop.io.cfg.depthBoundsEnable := Mux(cpEnableSrc, false.B, ropDepthBoundsEnable)
  rop.io.cfg.depthBoundsMin := Mux(cpEnableSrc, 0.U, ropDepthBoundsMin)
  rop.io.cfg.depthBoundsMax := Mux(cpEnableSrc, "hFFFFFFFF".U(32.W), ropDepthBoundsMax)
  rop.io.cfg.depthBias := Mux(cpEnableSrc, 0.S, ropDepthBias)
  rop.io.cfg.hizEnable := Mux(cpEnableSrc, false.B, ropHizEnable)
  // G6.9b occlusion query: CP DRAW uses the per-context active query address;
  // host-dispatched ROP jobs use the ROP_QUERY_ADDR window.
  rop.io.cfg.queryAddr :=
    Mux(cpEnableSrc, cp.io.rop.queryAddr,
        Cat(0.U((c.addrBits - 32).W), ropQueryAddr))
  // G6.9 MRT is host-MMIO only (the CP DRAW descriptor is single-target).
  rop.io.cfg.colorCount := Mux(cpEnableSrc, 1.U, ropColorCount)
  rop.io.cfg.colorBase1 :=
    Mux(cpEnableSrc, 0.U, Cat(0.U((c.addrBits - 32).W), ropColorBase1))
  rop.io.cfg.colorBase2 :=
    Mux(cpEnableSrc, 0.U, Cat(0.U((c.addrBits - 32).W), ropColorBase2))
  rop.io.cfg.colorBase3 :=
    Mux(cpEnableSrc, 0.U, Cat(0.U((c.addrBits - 32).W), ropColorBase3))
  rop.io.cfg.colorFormat1 := Mux(cpEnableSrc, 0.U(6.W), ropColorFormat1)
  rop.io.cfg.colorFormat2 := Mux(cpEnableSrc, 0.U(6.W), ropColorFormat2)
  rop.io.cfg.colorFormat3 := Mux(cpEnableSrc, 0.U(6.W), ropColorFormat3)
  rop.io.cfg.writeMask1 := Mux(cpEnableSrc, 0xF.U, ropWriteMask1)
  rop.io.cfg.writeMask2 := Mux(cpEnableSrc, 0xF.U, ropWriteMask2)
  rop.io.cfg.writeMask3 := Mux(cpEnableSrc, 0xF.U, ropWriteMask3)
  rop.io.cfg.clearColor0_1 := Mux(cpEnableSrc, 0.U, ropClearColor0_1)
  rop.io.cfg.clearColor0_2 := Mux(cpEnableSrc, 0.U, ropClearColor0_2)
  rop.io.cfg.clearColor0_3 := Mux(cpEnableSrc, 0.U, ropClearColor0_3)
  // G6.5 depth/stencil resolve is host-MMIO only (the CP DRAW descriptor
  // stays legacy RGBA8/D24).
  rop.io.cfg.resolveDepthMode := Mux(cpEnableSrc, 0.U, ropResolveDepthMode)
  rop.io.cfg.resolveStencilMode := Mux(cpEnableSrc, 0.U, ropResolveStencilMode)
  rop.io.cfg.resolveDepthBase :=
    Mux(cpEnableSrc, 0.U,
        Cat(0.U((c.addrBits - 32).W), ropResolveDepthBase))
  rop.io.cfg.resolveStencilBase :=
    Mux(cpEnableSrc, 0.U,
        Cat(0.U((c.addrBits - 32).W), ropResolveStencilBase))
  cp.io.rop.busy := rop.io.busy
  cp.io.rop.done := rop.io.done
  cp.io.rop.fault := rop.io.fault
  cp.io.rop.passed := rop.io.passed
  when(rop.io.done) {
    ropFault := rop.io.fault
    ropPassed := rop.io.passed
    ropEzTested := rop.io.zTested
    ropEzRejected := rop.io.zRejected
    ropEzShaded := rop.io.zShaded
    ropEzCycles := rop.io.zCycles
    ropHizTiles := rop.io.zHzTiles
    ropHizTilesRejected := rop.io.zHzTilesRejected
    ropHizFragsSkipped := rop.io.zHzFragsSkipped
    ropHizCycles := rop.io.zHzCycles
    ropHizL1Tiles := rop.io.zHzL1Tiles
    ropHizL1TilesRejected := rop.io.zHzL1TilesRejected
    ropHizL2Tiles := rop.io.zHzL2Tiles
    ropHizL2TilesRejected := rop.io.zHzL2TilesRejected
    ropHizLevels := rop.io.zHzLevels
    ropQueryLast := rop.io.queryLast
    when(l2Active) { l2PendRop := true.B }.otherwise { ropDone := true.B }
  }

  // ------------------------------------- core pipeline-statistics hardware
  // Hardware event streams feed the PipelineStats counter engine:
  //  - CU launch scheduler: launched block lanes counted as compute (1),
  //    vertex (2) or fragment (3) invocations from the KernelLaunch kind;
  //  - PrimitiveAssembler completion: input-assembly vertices/primitives and
  //    clipping invocations/primitives for the host-stage RTL path;
  //  - CP DRAW raster start: input primitives/clipping counters for the CP
  //    DRAW path (the CP descriptor carries a pre-transformed triangle list).
  // Pending counters only accumulate while PS_MASK arms a query.
  val psLaunchLanes = Wire(UInt(64.W))
  psLaunchLanes :=
    launchSrc.bits.blockX.pad(64) * launchSrc.bits.blockY.pad(64) *
      launchSrc.bits.blockZ.pad(64)
  val psLaunchKind = launchSrc.bits.checkpointRestore(2, 1)
  val psAsmDone = asm.io.done && asm.io.fault === 0.U
  val psCpRasterStart = cpEnableSrc && raster.io.start && !raster.io.busy
  val psCpTriCount = cp.io.raster.triCount.pad(64)
  val psAddVec = Wire(Vec(11, UInt(64.W)))
  for (i <- 0 until 11) psAddVec(i) := 0.U(64.W)
  psAddVec(0) :=
    Mux(psAsmDone, asm.io.statVertices, 0.U(64.W)) +
      Mux(psCpRasterStart, psCpTriCount * 3.U, 0.U(64.W))
  psAddVec(1) :=
    Mux(psAsmDone, asm.io.statPrimitives, 0.U(64.W)) +
      Mux(psCpRasterStart, psCpTriCount, 0.U(64.W))
  psAddVec(2) :=
    Mux(!cpEnableSrc && psAsmDone, asm.io.statVertices, 0.U(64.W)) +
      Mux(cpEnableSrc && launchFire && psLaunchKind === 2.U, psLaunchLanes,
          0.U(64.W))
  psAddVec(5) :=
    Mux(psAsmDone, asm.io.statClippingInvocations, 0.U(64.W)) +
      Mux(psCpRasterStart, psCpTriCount, 0.U(64.W))
  psAddVec(6) :=
    Mux(psAsmDone, asm.io.statClippingPrimitives, 0.U(64.W)) +
      Mux(psCpRasterStart, psCpTriCount, 0.U(64.W))
  psAddVec(7) :=
    Mux(launchFire && psLaunchKind === 3.U, psLaunchLanes, 0.U(64.W))
  psAddVec(10) :=
    Mux(launchFire && psLaunchKind === 1.U, psLaunchLanes, 0.U(64.W))
  val psArmed = psMask =/= 0.U
  val psAddGated = Wire(Vec(11, UInt(64.W)))
  for (i <- 0 until 11)
    psAddGated(i) := Mux(psArmed, psAddVec(i), 0.U(64.W))
  pstats.io.addr := Cat(0.U((c.addrBits - 32).W), psAddr)
  pstats.io.mask := psMask
  pstats.io.zeroWords := psZeroWords
  pstats.io.startAdd := psStartAdd
  pstats.io.startZero := psStartZero
  pstats.io.clearPending := psClearPending
  pstats.io.add := psAddGated
  when(pstats.io.done) {
    psDone := true.B
    psFault := pstats.io.fault
  }

  // ------------------------------------------------------ L2 release logic
  for (i <- 0 until nCpCtx) {
    when(cp.io.ringStatus(i).fenceAck =/= cpFenceVisible(i) && !l2PendFence(i)) {
      when(l2Active) { l2PendFence(i) := true.B }
        .otherwise { cpFenceVisible(i) := cp.io.ringStatus(i).fenceAck }
    }
  }
  // GPU-scope fence pending/ack. A rising request edge is latched so a CU that
  // holds `gpuFenceReq` until ack cannot start a second operation. With the L2
  // bypassed the backing store is already the GPU point of coherence, so the
  // request only needs the L1D invalidate and an ack; with the L2 enabled it
  // joins the single-outstanding L2 flush sequencer.
  val gpuFenceClear = WireDefault(0.U(c.numCU.W))
  when(!l2Active && gpuFencePend.orR) {
    gpuFenceAck := gpuFencePend
    gpuFenceClear := gpuFencePend
  }
  // Issue one flush for the events currently pending. `l2InFlight` keeps it
  // single-outstanding; an event arriving during the flush stays pending and
  // is covered by a second flush.
  when(l2Active && l2AnyPend && !l2InFlight) {
    l2FlushStart := true.B
    l2InFlight := true.B
    l2FlushMask := Cat(cohL2Pending, gpuFencePend.orR,
      l2PendFence.asUInt.orR, l2PendRop, l2PendRaster, l2PendKernel)
    l2FenceMask := l2PendFence.asUInt
    gpuFenceMask := gpuFencePend
  }
  when(l2FlushDone) {
    l2FlushDoneSticky := true.B
    when(l2FlushMask(0)) {
      running := false.B
      doneReg := true.B
      fenceAck := fenceSeq
      perfLastKernelCycles := (cycle - perfGridStart)(31, 0)
      perfFenceCycles := (cycle - perfGridStart)(31, 0)
      perfKernelCount := perfKernelCount + 1.U
      l2PendKernel := false.B
    }
    when(l2FlushMask(1)) { rasterDone := true.B; l2PendRaster := false.B }
    when(l2FlushMask(2)) { ropDone := true.B; l2PendRop := false.B }
    for (i <- 0 until nCpCtx) {
      when(l2FlushMask(3) && l2FenceMask(i)) {
        cpFenceVisible(i) := cp.io.ringStatus(i).fenceAck
        l2PendFence(i) := false.B
      }
    }
    when(l2FlushMask(4)) {
      gpuFenceAck := gpuFenceMask
      gpuFenceClear := gpuFenceMask
    }
    when(l2FlushMask(5)) { cohL2FlushDonePulse := true.B }
    l2InFlight := false.B
  }
  // Keep a request that arrived during the flush pending for the next pass.
  gpuFencePend := (gpuFencePend | gpuFenceReqEdge) & ~gpuFenceClear

  // G4.3 fence evidence: count completed GPU/SYS fences and the cycles a
  // request waited for the L2 flush + L1D invalidate. CTA-only fences never
  // reach this handshake, so these counters distinguish the two scopes.
  val perfGpuFenceOps = RegInit(0.U(32.W))
  val perfGpuFenceWaitCycles = RegInit(0.U(32.W))
  when(perfClear) {
    perfGpuFenceOps := 0.U
    perfGpuFenceWaitCycles := 0.U
  }.otherwise {
    when(gpuFenceAck.orR) {
      perfGpuFenceOps := perfGpuFenceOps + 1.U
    }
    when(gpuFencePend.orR) {
      perfGpuFenceWaitCycles := perfGpuFenceWaitCycles + 1.U
    }
  }
  l2.foreach { m =>
    m.io.perfClear := perfClear
    m.io.flushStart := l2FlushStart || l2HostFlush
    m.io.invalidate := l2HostInvalidate
  }
  when(l2HostFlush) { l2FlushDoneSticky := false.B }

  // ---------------------------------------------------------- perf read mux
  // The whole 0x0200..0x12ff window is served here, outside the dense
  // HostRegs MuxLookup, so adding counters does not grow that lookup.
  def perfSum(f: ComputeUnitPorts => UInt): UInt = {
    // Truncate each add to 32 bits so narrow inputs (e.g. a 16-bit trace
    // count) are widened first and the final result is always a DW.
    cus.map(f).map(_.pad(32)).reduce((a, b) => (a +& b)(31, 0))
  }
  val anyTraceOverflow = cus.map(_.io.perf.traceOverflow).reduce(_ || _)
  val perfInGlobal = io.host.addr >= HostRegs.PERF_BASE.U &&
    io.host.addr < HostRegs.PERF_CU_BASE.U
  val perfInCu = io.host.addr >= HostRegs.PERF_CU_BASE.U &&
    io.host.addr < HostRegs.PERF_CU_END.U
  val perfRdata = WireDefault(0.U(32.W))

  when(perfInGlobal) {
    // Offsets relative to PERF_BASE (see Host.scala for the register names).
    switch(io.host.addr(7, 0)) {
      is(0x04.U) { perfRdata := perfGridCycles }
      is(0x08.U) { perfRdata := perfSum(_.io.perf.issued) }
      is(0x0c.U) { perfRdata := perfSum(_.io.perf.issueSlots) }
      is(0x10.U) { perfRdata := perfSum(_.io.perf.schedBubble) }
      is(0x14.U) { perfRdata := perfSum(_.io.perf.memStall) }
      is(0x18.U) { perfRdata := perfSum(_.io.perf.barStall) }
      is(0x1c.U) { perfRdata := perfSum(_.io.perf.fetchStall) }
      is(0x20.U) { perfRdata := perfSum(_.io.perf.execCycles) }
      is(0x24.U) { perfRdata := perfSum(_.io.perf.ctrlInsts) }
      is(0x28.U) { perfRdata := perfSum(_.io.perf.fpInsts) }
      is(0x2c.U) { perfRdata := perfSum(_.io.perf.memInsts) }
      is(0x30.U) { perfRdata := perfSum(_.io.perf.aluInsts) }
      is(0x34.U) { perfRdata := perfSum(_.io.perf.miscInsts) }
      is(0x38.U) { perfRdata := perfSum(_.io.perf.mmaInsts) }
      is(0x3c.U) { perfRdata := perfKernelCount }
      is(0x40.U) { perfRdata := perfLastKernelCycles }
      is(0x44.U) { perfRdata := perfFenceCycles }
      is(0x48.U) { perfRdata := perfLastGrid }
      is(0x4c.U) { perfRdata := perfLastBlock }
      is(0x50.U) { perfRdata := c.numCU.U }
      is(0x54.U) { perfRdata := c.warpsPerCU.U }
      is(0x58.U) { perfRdata := c.lanes.U }
      is(0x5c.U) { perfRdata := perfSum(_.io.perf.warpsActiveCycles) }
      is(0x60.U) { perfRdata := perfSum(_.io.perf.traceCount) }
      is(0x64.U) { perfRdata := perfMemReqs }
      is(0x68.U) { perfRdata := perfMemReads }
      is(0x6c.U) { perfRdata := perfMemWrites }
      is(0x70.U) { perfRdata := perfMemReadBytes }
      is(0x74.U) { perfRdata := perfMemWriteBytes }
      is(0x78.U) { perfRdata := perfSum(_.io.perf.l1ReadReqs) }
      is(0x7c.U) { perfRdata := perfSum(_.io.perf.l1ReadHits) }
      is(0x80.U) { perfRdata := perfSum(_.io.perf.l1WriteReqs) }
      is(0x84.U) { perfRdata := perfSum(_.io.perf.l1AtomicReqs) }
      is(0x88.U) { perfRdata := perfSum(_.io.perf.l1MemReqs) }
      is(0x8c.U) { perfRdata := perfSum(_.io.perf.l1MemBytes) }
      is(0x90.U) { perfRdata := perfSum(_.io.perf.iReqs) }
      is(0x94.U) { perfRdata := perfSum(_.io.perf.iHits) }
      is(0x98.U) { perfRdata := perfSum(_.io.perf.iMemReqs) }
      is(0x9c.U) { perfRdata := perfSum(_.io.perf.iMemBytes) }
      is(0xa0.U) { perfRdata := cus(0).io.perf.traceCap.pad(32) }
      is(0xa4.U) { perfRdata := Mux(anyTraceOverflow, 1.U(32.W), 0.U(32.W)) }
      is(0xa8.U) { perfRdata := perfSum(_.io.perf.texInsts) }
      is(0xac.U) { perfRdata := perfSum(_.io.perf.sysInsts) }
      is(0xb0.U) { perfRdata := kernelSeq.pad(32) }
      is(0xb4.U) { perfRdata := perfSum(_.io.perf.sbPendingCycles) }
      is(0xb8.U) { perfRdata := perfSum(_.io.perf.schedEligible) }
      is(0xbc.U) { perfRdata := perfSum(_.io.perf.smemBankConflicts) }
    }
  }.elsewhen(perfInCu) {
    val perfCuOff = io.host.addr - HostRegs.PERF_CU_BASE.U
    val perfCuSel = perfCuOff(11, 8)
    val perfCuReg = perfCuOff(7, 0)
    when(perfCuSel < c.numCU.U) {
      val cu = Mux1H((0 until c.numCU).map(i =>
        (perfCuSel === i.U, cus(i).io.perf)))
      val traceIdxRead = MuxLookup(perfCuSel, 0.U(32.W))(
        (0 until c.numCU).map(i => i.U -> cuTraceIdx(i).pad(32)))
      val pcIdxRead = MuxLookup(perfCuSel, 0.U(32.W))(
        (0 until c.numCU).map(i => i.U -> cuPcIdx(i).pad(32)))
      switch(perfCuReg) {
        is(HostRegs.PERF_CU_CYCLES.U(8.W)) { perfRdata := cu.cyclesActive }
        is(HostRegs.PERF_CU_WARPS_ACTIVE.U(8.W)) { perfRdata := cu.warpsActiveCycles }
        is(HostRegs.PERF_CU_ISSUED.U(8.W)) { perfRdata := cu.issued }
        is(HostRegs.PERF_CU_ISSUE_SLOTS.U(8.W)) { perfRdata := cu.issueSlots }
        is(HostRegs.PERF_CU_SCHED_BUBBLE.U(8.W)) { perfRdata := cu.schedBubble }
        is(HostRegs.PERF_CU_MEM_STALL.U(8.W)) { perfRdata := cu.memStall }
        is(HostRegs.PERF_CU_BAR_STALL.U(8.W)) { perfRdata := cu.barStall }
        is(HostRegs.PERF_CU_FETCH_STALL.U(8.W)) { perfRdata := cu.fetchStall }
        is(HostRegs.PERF_CU_EXEC_CYCLES.U(8.W)) { perfRdata := cu.execCycles }
        is(HostRegs.PERF_CU_BRANCHES.U(8.W)) { perfRdata := cu.ctrlInsts }
        is(HostRegs.PERF_CU_FP_INSTS.U(8.W)) { perfRdata := cu.fpInsts }
        is(HostRegs.PERF_CU_MEM_INSTS.U(8.W)) { perfRdata := cu.memInsts }
        is(HostRegs.PERF_CU_ALU_INSTS.U(8.W)) { perfRdata := cu.aluInsts }
        is(HostRegs.PERF_CU_MISC_INSTS.U(8.W)) { perfRdata := cu.miscInsts }
        is(HostRegs.PERF_CU_MMA_INSTS.U(8.W)) { perfRdata := cu.mmaInsts }
        is(HostRegs.PERF_CU_TEX_INSTS.U(8.W)) { perfRdata := cu.texInsts }
        is(HostRegs.PERF_CU_SYS_INSTS.U(8.W)) { perfRdata := cu.sysInsts }
        is(HostRegs.PERF_CU_WG_DONE.U(8.W)) { perfRdata := cu.wgDone }
        is(HostRegs.PERF_CU_TRACE_COUNT.U(8.W)) { perfRdata := cu.traceCount.pad(32) }
        is(HostRegs.PERF_CU_TRACE_CAP.U(8.W)) { perfRdata := cu.traceCap.pad(32) }
        is(HostRegs.PERF_CU_TRACE_OVERFLOW.U(8.W)) {
          perfRdata := Mux(cu.traceOverflow, 1.U(32.W), 0.U(32.W))
        }
        is(HostRegs.PERF_CU_TRACE_INDEX.U(8.W)) { perfRdata := traceIdxRead }
        is(HostRegs.PERF_CU_TRACE_WG.U(8.W)) { perfRdata := cu.traceWg }
        is(HostRegs.PERF_CU_TRACE_KERNEL.U(8.W)) {
          perfRdata := Cat(cu.traceFlags, cu.traceKernel).pad(32)
        }
        is(HostRegs.PERF_CU_TRACE_START_LO.U(8.W)) { perfRdata := cu.traceStart(31, 0) }
        is(HostRegs.PERF_CU_TRACE_START_HI.U(8.W)) { perfRdata := cu.traceStart(47, 32) }
        is(HostRegs.PERF_CU_TRACE_END_LO.U(8.W)) { perfRdata := cu.traceEnd(31, 0) }
        is(HostRegs.PERF_CU_TRACE_END_HI.U(8.W)) { perfRdata := cu.traceEnd(47, 32) }
        is(HostRegs.PERF_CU_PC_INDEX.U(8.W)) { perfRdata := pcIdxRead }
        is(HostRegs.PERF_CU_PC_TAG.U(8.W)) { perfRdata := cu.pcTag }
        is(HostRegs.PERF_CU_PC_COUNT.U(8.W)) { perfRdata := cu.pcCount }
        is(HostRegs.PERF_CU_PC_ENTRIES.U(8.W)) { perfRdata := cu.pcEntries.pad(32) }
        is(HostRegs.PERF_CU_L1_READ_REQS.U(8.W)) { perfRdata := cu.l1ReadReqs }
        is(HostRegs.PERF_CU_L1_READ_HITS.U(8.W)) { perfRdata := cu.l1ReadHits }
        is(HostRegs.PERF_CU_L1_WRITE_REQS.U(8.W)) { perfRdata := cu.l1WriteReqs }
        is(HostRegs.PERF_CU_L1_ATOMIC_REQS.U(8.W)) { perfRdata := cu.l1AtomicReqs }
        is(HostRegs.PERF_CU_L1_MEM_REQS.U(8.W)) { perfRdata := cu.l1MemReqs }
        is(HostRegs.PERF_CU_L1_MEM_BYTES.U(8.W)) { perfRdata := cu.l1MemBytes }
        is(HostRegs.PERF_CU_I_REQS.U(8.W)) { perfRdata := cu.iReqs }
        is(HostRegs.PERF_CU_I_HITS.U(8.W)) { perfRdata := cu.iHits }
        is(HostRegs.PERF_CU_I_MEM_REQS.U(8.W)) { perfRdata := cu.iMemReqs }
        is(HostRegs.PERF_CU_I_MEM_BYTES.U(8.W)) { perfRdata := cu.iMemBytes }
        is(HostRegs.PERF_CU_SB_DISPATCHES.U(8.W)) { perfRdata := cu.sbDispatches }
        is(HostRegs.PERF_CU_SB_COMPLETES.U(8.W)) { perfRdata := cu.sbCompletes }
        is(HostRegs.PERF_CU_SB_PENDING.U(8.W)) { perfRdata := cu.sbPendingCycles }
        is(HostRegs.PERF_CU_SB_MAX_PENDING.U(8.W)) { perfRdata := cu.sbMaxPending.pad(32) }
        is(HostRegs.PERF_CU_SCHED_ELIGIBLE.U(8.W)) { perfRdata := cu.schedEligible }
        is(HostRegs.PERF_CU_SCHED_GRANTS.U(8.W)) { perfRdata := cu.schedGrants }
        is(HostRegs.PERF_CU_SMEM_BANK_CONFLICTS.U(8.W)) { perfRdata := cu.smemBankConflicts }
        is(HostRegs.PERF_CU_SMEM_BANK_ACCESSES.U(8.W)) { perfRdata := cu.smemBankAccesses }
        is(HostRegs.PERF_CU_SMEM_BANK_CYCLES.U(8.W)) { perfRdata := cu.smemBankCycles }
        is(HostRegs.PERF_CU_SMEM_WARP_ACCESSES.U(8.W)) { perfRdata := cu.smemWarpAccesses }
        is(HostRegs.PERF_CU_TMU_REQS.U(8.W)) { perfRdata := cu.tmuReqs }
        is(HostRegs.PERF_CU_TMU_HITS.U(8.W)) { perfRdata := cu.tmuHits }
        is(HostRegs.PERF_CU_TMU_MISSES.U(8.W)) { perfRdata := cu.tmuMisses }
        is(HostRegs.PERF_CU_TMU_TEXELS.U(8.W)) { perfRdata := cu.tmuTexels }
      }
      // The per-warp issue counters are a small array after WG_DONE.
      when(perfCuReg >= HostRegs.PERF_CU_WARP_ISSUED.U(8.W) &&
           perfCuReg < (HostRegs.PERF_CU_WARP_ISSUED + 8 * 4).U(8.W)) {
        val warpSel = (perfCuReg - HostRegs.PERF_CU_WARP_ISSUED.U) >> 2
        when(warpSel < c.warpsPerCU.U) {
          perfRdata := MuxLookup(warpSel, 0.U(32.W))(
            (0 until c.warpsPerCU).map(i => i.U -> cu.warpIssued(i)))
        }
      }
    }
  }
  // Shared-L2 control/status and counter window (0x1300..0x1348). Served
  // outside the dense HostRegs MuxLookup, like the performance window.
  val l2InGlobal = c.useL2.B && io.host.addr >= HostRegs.L2_BASE.U &&
    io.host.addr < (HostRegs.L2_BASE + 0x50).U
  // G4.2 associativity/MSHR counters. They live in a second window directly
  // after the G7 CP-context block so the original 0x1300..0x1348 ABI is
  // untouched.
  val l2ExtInGlobal = c.useL2.B && io.host.addr >= HostRegs.L2_EXT_BASE.U &&
    io.host.addr < (HostRegs.L2_EXT_BASE + 0x40).U
  // G4.2b sector/ECC control + counters (`0x13f8..0x140c`).
  val l2EccInGlobal = c.useL2.B && io.host.addr >= HostRegs.L2_ECC_CTL.U &&
    io.host.addr < (HostRegs.L2_ECC_FAULT + 4).U
  // G4.2b zero/constant compression counters (`0x1440..0x1450`).
  val l2CompInGlobal = c.useL2.B &&
    io.host.addr >= HostRegs.L2_COMP_BASE.U &&
    io.host.addr < HostRegs.L2_COMP_END.U
  // G4.2c hashed-slice geometry and per-slice counters (`0x1458..0x14df`).
  val l2SlicesInGlobal = c.useL2.B &&
    io.host.addr >= HostRegs.L2_SLICES.U &&
    io.host.addr < HostRegs.L2_SLICE_END.U
  // Extended 16-slot per-slice counter window (`0x1b00..0x1cff`).
  val l2SliceExInGlobal = c.useL2.B &&
    io.host.addr >= HostRegs.L2_SLICE_EX_BASE.U &&
    io.host.addr < HostRegs.L2_SLICE_EX_END.U
  // A3b scheduler / banked-slice evidence window (`0x1d00..0x1d27`).
  val l2QosInGlobal = c.useL2.B &&
    io.host.addr >= HostRegs.L2_QOS_BASE.U &&
    io.host.addr < HostRegs.L2_QOS_END.U
  // A3b pipelined L2/fabric counters (`0x16c0..0x16df`).
  val l2PipeInGlobal = c.useL2.B &&
    io.host.addr >= HostRegs.L2_PIPE_BASE.U &&
    io.host.addr < HostRegs.L2_PIPE_END.U
  val l2PolicyInGlobal = c.useL2.B &&
    io.host.addr >= HostRegs.L2_POLICY_BASE.U &&
    io.host.addr < HostRegs.L2_POLICY_END.U
  val l2ScrubInGlobal = c.useL2.B &&
    io.host.addr >= HostRegs.L2_SCRUB_BASE.U &&
    io.host.addr < HostRegs.L2_SCRUB_END.U
  // G3.5d sector-fill evidence window (0x1d40..0x1d7c).
  val sectorsU = (if (c.l1LineBytes > (c.dataBits / 8)) c.l1LineBytes / 32
    else (c.dataBits / 8) / 32).U(32.W)
  val sectorInGlobal = io.host.addr >= HostRegs.SECTOR_BASE.U &&
    io.host.addr < HostRegs.SECTOR_END.U
  val sectorRdata = WireDefault(0.U(32.W))
  when(sectorInGlobal) {
    switch(io.host.addr(7, 0)) {
      is(0x40.U) { sectorRdata := Cat(0.U(23.W), sectorsU(7, 0),
        c.sectorFill.B) }
      is(0x44.U) { sectorRdata := perfSum(_.io.perf.l1SectorFillReqs) }
      is(0x48.U) { sectorRdata := perfSum(_.io.perf.l1SectorFillRequested) }
      is(0x4c.U) { sectorRdata := perfSum(_.io.perf.l1SectorInstalls) }
      is(0x50.U) { sectorRdata := perfSum(_.io.perf.l1SectorReplays) }
      is(0x54.U) { sectorRdata := perfSum(_.io.perf.l1SectorPartialFills) }
    }
  }
  l2.foreach { m =>
    val s = m.io.stats
    when(sectorInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x58.U) { sectorRdata := s.sectorReads }
        is(0x5c.U) { sectorRdata := s.sectorHits }
        is(0x60.U) { sectorRdata := s.sectorMisses }
        is(0x64.U) { sectorRdata := s.sectorFillReqs }
        is(0x68.U) { sectorRdata := s.sectorFillRequested }
        is(0x6c.U) { sectorRdata := s.sectorInstalls }
        is(0x70.U) { sectorRdata := s.sectorPartialFills }
        is(0x74.U) { sectorRdata := s.sectorPartialInstalls }
        is(0x78.U) { sectorRdata := s.sectorUpgrades }
        is(0x7c.U) { sectorRdata := s.sectorMaskMerges }
      }
    }
  }
  // G4.3 GPU-scope fence counters. The 0x02c0..0x02ff range is the MCU
  // aperture, so these live after the precise-fault evidence window.
  val gpuFenceInGlobal = io.host.addr >= HostRegs.GPU_FENCE_OPS.U &&
    io.host.addr < (HostRegs.CLUSTER_INFO + 4).U
  val gpuFenceRdata = WireDefault(0.U(32.W))
  when(gpuFenceInGlobal) {
    switch(io.host.addr(7, 0)) {
      is(0x34.U) { gpuFenceRdata := perfGpuFenceOps }
      is(0x38.U) { gpuFenceRdata := perfGpuFenceWaitCycles }
      is(0x3c.U) { gpuFenceRdata := Cat(0.U(16.W), numClusters.U(8.W),
        c.clusterCUs.U(8.W)) }
    }
  }
  // G3.5 v2 aggregate L1D geometry/counters (0x1560..0x1598). The per-CU
  // perf block is full, so these are cache-wide sums.
  val l1InGlobal = io.host.addr >= HostRegs.L1_V2_BASE.U &&
    io.host.addr < HostRegs.L1_V2_END.U
  val l1Rdata = WireDefault(0.U(32.W))
  val l1HostOff = io.host.addr - HostRegs.L1_V2_BASE.U
  when(l1InGlobal) {
    // L1_V2_BASE (0x1560) is not 256-byte aligned: decode the window-relative
    // word offset, not the absolute low address byte.
    switch(l1HostOff(7, 0)) {
      is(0x00.U) { l1Rdata := perfSum(_.io.perf.l1ReadMisses) }
      is(0x04.U) { l1Rdata := perfSum(_.io.perf.l1WriteHits) }
      is(0x08.U) { l1Rdata := perfSum(_.io.perf.l1SectorReads) }
      is(0x0c.U) { l1Rdata := perfSum(_.io.perf.l1SectorHits) }
      is(0x10.U) { l1Rdata := perfSum(_.io.perf.l1SectorMisses) }
      is(0x14.U) { l1Rdata := perfSum(_.io.perf.l1Evictions) }
      is(0x18.U) { l1Rdata := perfSum(_.io.perf.l1MshrAllocs) }
      is(0x1c.U) { l1Rdata := perfSum(_.io.perf.l1MshrMerges) }
      is(0x20.U) { l1Rdata := perfSum(_.io.perf.l1MshrFull) }
      is(0x24.U) { l1Rdata := perfSum(_.io.perf.l1HitUnderMiss) }
      is(0x28.U) { l1Rdata := cus(0).io.perf.l1Sets.pad(32) }
      is(0x2c.U) { l1Rdata := cus(0).io.perf.l1Ways.pad(32) }
      is(0x30.U) { l1Rdata := cus(0).io.perf.l1MshrEntries.pad(32) }
      is(0x34.U) { l1Rdata := cus(0).io.perf.l1SectorBytes.pad(32) }
      is(0x38.U) { l1Rdata := cus(0).io.perf.l1LineBytes.pad(32) }
    }
  }
  // G3.5 v2 aggregate L1I geometry/counters (0x15b0..0x15e8). Same rationale
  // as the L1D v2 block: the per-CU perf aperture is full.
  val l1iInGlobal = io.host.addr >= HostRegs.L1I_V2_BASE.U &&
    io.host.addr < HostRegs.L1I_V2_END.U
  val l1iRdata = WireDefault(0.U(32.W))
  when(l1iInGlobal) {
    switch(io.host.addr(7, 0)) {
      is(0xb0.U) { l1iRdata := perfSum(_.io.perf.iReqs) }
      is(0xb4.U) { l1iRdata := perfSum(_.io.perf.iHits) }
      is(0xb8.U) { l1iRdata := perfSum(_.io.perf.iMisses) }
      is(0xbc.U) { l1iRdata := perfSum(_.io.perf.iMemReqs) }
      is(0xc0.U) { l1iRdata := perfSum(_.io.perf.iMemBytes) }
      is(0xc4.U) { l1iRdata := perfSum(_.io.perf.iMshrAllocs) }
      is(0xc8.U) { l1iRdata := perfSum(_.io.perf.iMshrMerges) }
      is(0xcc.U) { l1iRdata := perfSum(_.io.perf.iMshrFull) }
      is(0xd0.U) { l1iRdata := perfSum(_.io.perf.iHitUnderMiss) }
      is(0xd4.U) { l1iRdata := perfSum(_.io.perf.iLineFills) }
      is(0xd8.U) { l1iRdata := perfSum(_.io.perf.iEvictions) }
      is(0xdc.U) { l1iRdata := cus(0).io.perf.iSets.pad(32) }
      is(0xe0.U) { l1iRdata := cus(0).io.perf.iWays.pad(32) }
      is(0xe4.U) { l1iRdata := cus(0).io.perf.iMshrEntries.pad(32) }
      is(0xe8.U) { l1iRdata := cus(0).io.perf.iLineBytes.pad(32) }
    }
  }
  // G6.6q shared L1T evidence window (0x1e80..0x1ed7 aggregate, 0x1f40..0x1f7f
  // per-requester counters). Disjoint from the COPY/FILL and graphics-VM
  // windows; reads return zero when the opt-in shared cache is not built.
  val sharedL1tInGlobal = c.sharedL1t.B &&
    io.host.addr >= HostRegs.L1T_SHARED_BASE.U &&
    io.host.addr < HostRegs.L1T_SHARED_END.U
  val sharedL1tPortInGlobal = c.sharedL1t.B &&
    io.host.addr >= HostRegs.L1T_SHARED_PORT_BASE.U &&
    io.host.addr < HostRegs.L1T_SHARED_PORT_END.U
  val sharedL1tRdata = WireDefault(0.U(32.W))
  sharedTexOpt.foreach { st =>
    val s = st.io.stats
    when(sharedL1tInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x80.U) {
          val l1tReqPorts = if (c.sharedL0t) 1 else sharedTexPorts
          sharedL1tRdata := Cat(0.U(24.W), l1tReqPorts.U(4.W), 0.U(3.W),
            c.sharedL1t.B)
        }
        is(0x84.U) { sharedL1tRdata := c.sharedL1tBytes.U(32.W) }
        is(0x88.U) { sharedL1tRdata :=
          (c.sharedL1tBytes / (64 * c.sharedL1tWays)).U(32.W) }
        is(0x8c.U) { sharedL1tRdata := c.sharedL1tWays.U(32.W) }
        is(0x90.U) { sharedL1tRdata := c.sharedL1tMshrEntries.U(32.W) }
        is(0x94.U) { sharedL1tRdata := s.reqs }
        is(0x98.U) { sharedL1tRdata := s.hits }
        is(0x9c.U) { sharedL1tRdata := s.misses }
        is(0xa0.U) { sharedL1tRdata := s.merges }
        is(0xa4.U) { sharedL1tRdata := s.mshrFullCycles }
        is(0xa8.U) { sharedL1tRdata := s.fills }
        is(0xac.U) { sharedL1tRdata := s.evictions }
        is(0xb0.U) { sharedL1tRdata := s.memReqs }
        is(0xb4.U) { sharedL1tRdata := s.memBytes }
        is(0xb8.U) { sharedL1tRdata := s.invalidations }
        is(0xbc.U) { sharedL1tRdata := s.lineInvalidations }
        is(0xc0.U) { sharedL1tRdata := s.hostInvalidations }
        is(0xc4.U) { sharedL1tRdata := s.writeInvalidations }
        is(0xc8.U) { sharedL1tRdata := s.invalidatedLines }
        is(0xcc.U) { sharedL1tRdata := s.hitUnderMiss }
        is(0xd0.U) { sharedL1tRdata := s.arbStallCycles }
        is(0xd4.U) { sharedL1tRdata := s.respStallCycles }
      }
    }
    when(sharedL1tPortInGlobal) {
      val l1tPorts = if (c.sharedL0t) 1 else sharedTexPorts
      val shown = math.min(4, l1tPorts)
      val portIdx = ((io.host.addr - HostRegs.L1T_SHARED_PORT_BASE.U) >> 4)
      val field = (io.host.addr >> 2)(1, 0)
      val portWord = (0 until shown).map { i =>
        val ps = st.io.portStats(i)
        val fields = VecInit(Seq(ps.reqs, ps.hits, ps.misses, ps.merges))
        Mux(portIdx === i.U, fields(field), 0.U(32.W))
      }.reduce(_ | _)
      sharedL1tRdata := portWord
    }
  }
  // G6.6q.3 shared read-only L0 texture cache evidence window (0x2600..0x265f).
  // Reads return zero unless the opt-in L0-over-L1T hierarchy is elaborated.
  val l0tInGlobal = c.sharedL0t.B &&
    io.host.addr >= HostRegs.L0T_SHARED_BASE.U &&
    io.host.addr < HostRegs.L0T_SHARED_END.U
  val l0tRdata = WireDefault(0.U(32.W))
  sharedL0Opt.foreach { l0 =>
    val s = l0.io.stats
    when(l0tInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x00.U) {
          l0tRdata := Cat(0.U(24.W), sharedTexPorts.U(4.W), 0.U(3.W),
            c.sharedL0t.B)
        }
        is(0x04.U) { l0tRdata := c.sharedL0tBytes.U(32.W) }
        is(0x08.U) { l0tRdata :=
          (c.sharedL0tBytes / (64 * c.sharedL0tWays)).U(32.W) }
        is(0x0c.U) { l0tRdata := c.sharedL0tWays.U(32.W) }
        is(0x10.U) { l0tRdata := c.sharedL0tMshrEntries.U(32.W) }
        is(0x14.U) { l0tRdata := s.reqs }
        is(0x18.U) { l0tRdata := s.hits }
        is(0x1c.U) { l0tRdata := s.misses }
        is(0x20.U) { l0tRdata := s.merges }
        is(0x24.U) { l0tRdata := s.mshrFullCycles }
        is(0x28.U) { l0tRdata := s.fills }
        is(0x2c.U) { l0tRdata := s.evictions }
        is(0x30.U) { l0tRdata := s.l1Reqs }
        is(0x34.U) { l0tRdata := s.l1Bytes }
        is(0x38.U) { l0tRdata := s.invalidations }
        is(0x3c.U) { l0tRdata := s.lineInvalidations }
        is(0x40.U) { l0tRdata := s.hostInvalidations }
        is(0x44.U) { l0tRdata := s.writeInvalidations }
        is(0x48.U) { l0tRdata := s.invalidatedLines }
        is(0x4c.U) { l0tRdata := s.fillPoisoned }
        is(0x50.U) { l0tRdata := s.hitUnderMiss }
        is(0x54.U) { l0tRdata := s.respStallCycles }
        is(0x58.U) { l0tRdata := s.l1StallCycles }
        is(0x5c.U) { l0tRdata := s.arbStallCycles }
      }
    }
  }
  // G6.6q.4a shared read-only L0 instruction-line cache evidence window
  // (0x2840..0x289f). Reads return zero unless the opt-in L0I service is
  // elaborated.
  val l0iInGlobal = c.sharedL0i.B &&
    io.host.addr >= HostRegs.L0I_SHARED_BASE.U &&
    io.host.addr < HostRegs.L0I_SHARED_END.U
  val l0iRdata = WireDefault(0.U(32.W))
  sharedL0iOpt.foreach { l0i =>
    val s = l0i.io.stats
    when(l0iInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x40.U) {
          l0iRdata := Cat(0.U(23.W), c.sharedL0iHier.B, c.numCU.U(4.W),
            0.U(3.W), c.sharedL0i.B)
        }
        is(0x44.U) { l0iRdata := c.sharedL0iBytes.U(32.W) }
        is(0x48.U) { l0iRdata :=
          (c.sharedL0iBytes / (64 * c.sharedL0iWays)).U(32.W) }
        is(0x4c.U) { l0iRdata := c.sharedL0iWays.U(32.W) }
        is(0x50.U) { l0iRdata := c.sharedL0iMshrEntries.U(32.W) }
        is(0x54.U) { l0iRdata := s.reqs }
        is(0x58.U) { l0iRdata := s.hits }
        is(0x5c.U) { l0iRdata := s.misses }
        is(0x60.U) { l0iRdata := s.merges }
        is(0x64.U) { l0iRdata := s.mshrFullCycles }
        is(0x68.U) { l0iRdata := s.fills }
        is(0x6c.U) { l0iRdata := s.evictions }
        is(0x70.U) { l0iRdata := s.downReqs }
        is(0x74.U) { l0iRdata := s.downBytes }
        is(0x78.U) { l0iRdata := s.invalidations }
        is(0x7c.U) { l0iRdata := s.lineInvalidations }
        is(0x80.U) { l0iRdata := s.hostInvalidations }
        is(0x84.U) { l0iRdata := s.writeInvalidations }
        is(0x88.U) { l0iRdata := s.invalidatedLines }
        is(0x8c.U) { l0iRdata := s.fillPoisoned }
        is(0x90.U) { l0iRdata := s.hitUnderMiss }
        is(0x94.U) { l0iRdata := s.respStallCycles }
        is(0x98.U) { l0iRdata := s.downStallCycles }
        is(0x9c.U) { l0iRdata := s.arbStallCycles }
      }
    }
  }
  // G6.6s opt-in multi-slice texture requester evidence window
  // (0x2160..0x21bf). Reads return zero when the profile is not elaborated.
  // Header: CTL/SLICES/CUS/REQS/RESPS/TEXELS/FAULTS/STALLS. Per-slice slots
  // 0..3 at 0x2180 + slice*0x10 hold reqs/resps/texels/faults aggregated
  // across the CUs (unused slice ids read zero).
  val tmuSliceInGlobal = (c.tmuSlices > 1).B &&
    io.host.addr >= HostRegs.TMU_SLICE_BASE.U &&
    io.host.addr < HostRegs.TMU_SLICE_END.U
  val tmuSliceRdata = WireDefault(0.U(32.W))
  if (c.tmuSlices > 1) {
    def sumVec32(v: Vec[UInt]): UInt =
      v.map(_.pad(32)).reduce((a, b) => (a +& b)(31, 0))
    val aggReqs = perfSum(u => sumVec32(u.io.tmuSliceStats.get.reqs))
    val aggResps = perfSum(u => sumVec32(u.io.tmuSliceStats.get.resps))
    val aggTexels = perfSum(u => sumVec32(u.io.tmuSliceStats.get.texels))
    val aggFaults = perfSum(u => sumVec32(u.io.tmuSliceStats.get.faults))
    val aggStalls = perfSum { u =>
      val ss = u.io.tmuSliceStats.get
      (ss.reqStallCycles +& ss.respStallCycles +& ss.issueWaitCycles)(31, 0)
    }
    val sliceReqs = (0 until 4).map(s =>
      if (s < c.tmuSlices) perfSum(u => u.io.tmuSliceStats.get.reqs(s))
      else 0.U(32.W))
    val sliceResps = (0 until 4).map(s =>
      if (s < c.tmuSlices) perfSum(u => u.io.tmuSliceStats.get.resps(s))
      else 0.U(32.W))
    val sliceTexels = (0 until 4).map(s =>
      if (s < c.tmuSlices) perfSum(u => u.io.tmuSliceStats.get.texels(s))
      else 0.U(32.W))
    val sliceFaults = (0 until 4).map(s =>
      if (s < c.tmuSlices) perfSum(u => u.io.tmuSliceStats.get.faults(s))
      else 0.U(32.W))
    val sliceWords = VecInit((0 until 4).flatMap(s =>
      Seq(sliceReqs(s), sliceResps(s), sliceTexels(s), sliceFaults(s))))
    when(tmuSliceInGlobal) {
      when(io.host.addr(7, 0) >= 0x80.U) {
        val idx = ((io.host.addr(7, 0) - 0x80.U) >> 4)(1, 0)
        val field = io.host.addr(3, 2)
        tmuSliceRdata := sliceWords(Cat(idx, field))
      }.otherwise {
        switch(io.host.addr(7, 0)) {
          is(0x60.U) {
            tmuSliceRdata := Cat(0.U(16.W), c.numCU.U(4.W), 0.U(4.W),
              c.tmuSlices.U(4.W), 0.U(3.W), 1.U(1.W))
          }
          is(0x64.U) { tmuSliceRdata := c.tmuSlices.U(32.W) }
          is(0x68.U) { tmuSliceRdata := c.numCU.U(32.W) }
          is(0x6c.U) { tmuSliceRdata := aggReqs }
          is(0x70.U) { tmuSliceRdata := aggResps }
          is(0x74.U) { tmuSliceRdata := aggTexels }
          is(0x78.U) { tmuSliceRdata := aggFaults }
          is(0x7c.U) { tmuSliceRdata := aggStalls }
        }
      }
    }
  }
  // G6.9g/rptmux physical 4-TMU/SM arbitration evidence window
  // (0x2a40..0x2a7f, 16 words). Reads return zero unless physicalTmus > 1.
  val physTmuInGlobal = (c.physicalTmus > 1).B &&
    io.host.addr >= HostRegs.TMU_ARB_BASE.U &&
    io.host.addr < HostRegs.TMU_ARB_END.U
  val physTmuRdata = WireDefault(0.U(32.W))
  if (c.physicalTmus > 1) {
    val aggGrantCycles = perfSum(u => u.io.physTmuStats.get.grantCycles)
    val aggContention = perfSum(u => u.io.physTmuStats.get.contentionCycles)
    val aggStarvation = perfSum(u => u.io.physTmuStats.get.starvationCycles)
    val aggMaxWaitAge =
      cus.map(u => u.io.physTmuStats.get.maxWaitAge.pad(32))
        .reduce((a, b) => Mux(a >= b, a, b))
    val perGrants = (0 until 4).map(s =>
      if (s < c.physicalTmus) perfSum(u => u.io.physTmuStats.get.grants(s))
      else 0.U(32.W))
    val perWaits = (0 until 4).map(s =>
      if (s < c.physicalTmus) perfSum(u => u.io.physTmuStats.get.waitCycles(s))
      else 0.U(32.W))
    when(physTmuInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x40.U) {
          physTmuRdata := Cat(0.U(16.W), c.numCU.U(4.W), 0.U(4.W),
            c.physicalTmus.U(4.W), 0.U(3.W), 1.U(1.W))
        }
        is(0x44.U) { physTmuRdata := aggGrantCycles }
        is(0x48.U) { physTmuRdata := aggContention }
        is(0x4c.U) { physTmuRdata := aggStarvation }
        is(0x50.U) { physTmuRdata := aggMaxWaitAge }
        is(0x54.U) { physTmuRdata := perGrants(0) }
        is(0x58.U) { physTmuRdata := perGrants(1) }
        is(0x5c.U) { physTmuRdata := perGrants(2) }
        is(0x60.U) { physTmuRdata := perGrants(3) }
        is(0x64.U) { physTmuRdata := perWaits(0) }
        is(0x68.U) { physTmuRdata := perWaits(1) }
        is(0x6c.U) { physTmuRdata := perWaits(2) }
        is(0x70.U) { physTmuRdata := perWaits(3) }
      }
    }
  }
  val l2Rdata = WireDefault(0.U(32.W))
  val memCtlInGlobal = c.memCtl.B &&
    io.host.addr >= HostRegs.MEMCTL_BASE.U &&
    io.host.addr < HostRegs.MEMCTL_END.U
  val memCtlRdata = WireDefault(0.U(32.W))
  memCtlOpt.foreach { mc =>
    val st = mc.io.stats
    when(memCtlInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0xb0.U) {
          memCtlRdata := Mux(c.memCtlMulti.B,
            MemCtlMultiConfig.Capability.U(32.W),
            MemCtlConfig.Capability.U(32.W))
        }
        is(0xb4.U) {
          memCtlRdata := Cat(0.U(29.W), memCtlAgingEnable,
            memCtlRefreshEnable, memCtlEnable)
        }
        is(0xb8.U) {
          memCtlRdata := Cat(0.U(14.W), 0.U(2.W), st.openRowMask,
            st.queueCount.pad(4), 0.U(3.W), memCtlFault, st.refreshDue,
            st.refreshActive, st.busy, memCtlEnable)
        }
        is(0xbc.U) { memCtlRdata := memCtlFaults }
        is(0xc0.U) { memCtlRdata := memCtlLastReject }
        is(0xc4.U) { memCtlRdata := st.requests }
        is(0xc8.U) { memCtlRdata := st.rowHits }
        is(0xcc.U) { memCtlRdata := st.rowMisses }
        is(0xd0.U) { memCtlRdata := st.bankConflicts }
        is(0xd4.U) { memCtlRdata := st.refreshes }
        is(0xd8.U) { memCtlRdata := st.refreshDeferred }
        is(0xdc.U) { memCtlRdata := st.agingPicks }
        is(0xe0.U) { memCtlRdata := st.readGrants }
        is(0xe4.U) { memCtlRdata := st.writeGrants }
        is(0xe8.U) { memCtlRdata := st.atomicGrants }
        is(0xec.U) { memCtlRdata := st.queueCycles }
        is(0xf0.U) { memCtlRdata := st.maxQueue }
        is(0xf4.U) { memCtlRdata := st.activeCycles }
        is(0xf8.U) { memCtlRdata := st.refreshActiveCycles }
        is(0xfc.U) { memCtlRdata := st.lastAddrLo }
      }
    }
  }
  l2.foreach { m =>
    val s = m.io.stats
    when(l2InGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x00.U) {
          l2Rdata := Cat(0.U(26.W), s.eccFault(0), m.io.coh.done,
            m.io.coh.valid, l2FlushDoneSticky, l2FlushBusy, l2En)
        }
        is(0x04.U) {
          l2Rdata := Cat(0.U(26.W), s.eccFault(0), m.io.coh.done,
            m.io.coh.valid, l2FlushDoneSticky, l2FlushBusy, l2En)
        }
        is(0x08.U) { l2Rdata := s.requests }
        is(0x0c.U) { l2Rdata := s.reads }
        is(0x10.U) { l2Rdata := s.readHits }
        is(0x14.U) { l2Rdata := s.readMisses }
        is(0x18.U) { l2Rdata := s.writes }
        is(0x1c.U) { l2Rdata := s.writeHits }
        is(0x20.U) { l2Rdata := s.writeMisses }
        is(0x24.U) { l2Rdata := s.atomics }
        is(0x28.U) { l2Rdata := s.writebacks }
        is(0x2c.U) { l2Rdata := s.memReqs }
        is(0x30.U) { l2Rdata := s.memReads }
        is(0x34.U) { l2Rdata := s.memWrites }
        is(0x38.U) { l2Rdata := s.memReadBytes }
        is(0x3c.U) { l2Rdata := s.memWriteBytes }
        is(0x40.U) { l2Rdata := s.flushCycles }
        is(0x44.U) { l2Rdata := (c.l2Bytes / c.l2LineBytes).U(32.W) }
        is(0x48.U) { l2Rdata := c.l2LineBytes.U(32.W) }
        is(0x4c.U) { l2Rdata := s.sets }
      }
    }
    when(l2ExtInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0xb0.U) { l2Rdata := s.ways }
        is(0xb4.U) { l2Rdata := s.mshrEntries }
        is(0xb8.U) { l2Rdata := s.mshrAllocs }
        is(0xbc.U) { l2Rdata := s.mshrMerges }
        is(0xc0.U) { l2Rdata := s.mshrFull }
        is(0xc4.U) { l2Rdata := s.hitUnderMiss }
        is(0xc8.U) { l2Rdata := s.evictions }
        is(0xcc.U) { l2Rdata := s.eccCorrected }
        is(0xd0.U) { l2Rdata := s.eccUncorrected }
        is(0xd4.U) { l2Rdata := s.banks }
        is(0xd8.U) { l2Rdata := s.cohWrites }
        is(0xdc.U) { l2Rdata := s.cohHits }
        is(0xe0.U) { l2Rdata := s.cohWritebacks }
        is(0xe4.U) { l2Rdata := s.cohInvalidations }
        is(0xe8.U) { l2Rdata := s.cohWaitCycles }
      }
    }
    when(l2EccInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0xf8.U) {
          l2Rdata := (l2EccInjectBit << 3.U).pad(32) |
            Cat(0.U(29.W), l2EccInjectDouble, l2EccInjectValid)
        }
        is(0xfc.U) { l2Rdata := l2EccInjectAddr(31, 0) }
        is(0x00.U) { l2Rdata := s.sectorWritebacks }
        is(0x04.U) { l2Rdata := s.sectorPartialWrites }
        is(0x08.U) { l2Rdata := s.sectorBytes }
        is(0x0c.U) { l2Rdata := s.eccFault }
      }
    }
    when(l2CompInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x40.U) { l2Rdata := s.compSectors }
        is(0x44.U) { l2Rdata := s.compLines }
        is(0x48.U) { l2Rdata := s.compDecompressions }
        is(0x4c.U) { l2Rdata := s.compAvoidedWrites }
        is(0x50.U) { l2Rdata := s.compAvoidedReads }
      }
    }
    val perSlice = VecInit(Seq.tabulate(16) { i =>
      VecInit(Seq(s.sliceRequests(i), s.sliceHits(i),
        s.sliceMisses(i), s.sliceFills(i), s.sliceEvictions(i),
        s.sliceBusyCycles(i), s.sliceMaxOutstanding(i),
        s.sliceRespCycles(i)))
    })
    when(l2SlicesInGlobal) {
      when(io.host.addr === HostRegs.L2_SLICES.U) {
        l2Rdata := s.slices
      }.elsewhen(io.host.addr >= HostRegs.L2_SLICE_BASE.U) {
        // 0x1460 + slice * 0x20 (slices 0..3 legacy alias).
        val sliceIdx = (io.host.addr - HostRegs.L2_SLICE_BASE.U) >>
          log2Ceil(HostRegs.L2_SLICE_STRIDE)
        val field = (io.host.addr >> 2)(2, 0)
        when(sliceIdx < 4.U) {
          l2Rdata := perSlice(sliceIdx.pad(4)(3, 0))(field)
        }
      }
    }
    when(l2SliceExInGlobal) {
      // 0x1d00 + slice * 0x20: all 16 per-slice slots.
      val sliceIdx = (io.host.addr - HostRegs.L2_SLICE_EX_BASE.U) >>
        log2Ceil(HostRegs.L2_SLICE_EX_STRIDE)
      val field = (io.host.addr >> 2)(2, 0)
      when(sliceIdx < 16.U) {
        l2Rdata := perSlice(sliceIdx.pad(4)(3, 0))(field)
      }
    }
    when(l2QosInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x00.U) { l2Rdata := Cat(0.U(31.W), l2QosEnable) }
        is(0x04.U) { l2Rdata := s.qosGrants }
        is(0x08.U) { l2Rdata := s.qosRowHits }
        is(0x0c.U) { l2Rdata := s.qosRowMisses }
        is(0x10.U) { l2Rdata := s.qosAgePicks }
        is(0x14.U) { l2Rdata := s.qosReadPicks }
        is(0x18.U) { l2Rdata := s.qosWritePicks }
        is(0x1c.U) { l2Rdata := s.qosAtomicPicks }
        is(0x20.U) { l2Rdata := s.bankParallelCycles }
        is(0x24.U) { l2Rdata := s.bankConflictCycles }
      }
    }
    when(l2PipeInGlobal) {
      switch(io.host.addr(7, 0)) {
        // 0x16c0..0x16dc: bit0 enabled, [7:4] depth, [12:8] configured slices.
        is(0xc0.U) { l2Rdata := Cat(0.U(19.W), s.slices(4, 0),
          s.pipeDepth(3, 0), 0.U(3.W), s.pipeEnabled(0)) }
        is(0xc4.U) { l2Rdata := s.maxOutstanding }
        is(0xc8.U) { l2Rdata := s.busyCycles }
        is(0xcc.U) { l2Rdata := s.respCycles }
        is(0xd0.U) { l2Rdata := s.respCount }
        is(0xd4.U) { l2Rdata := s.inflightCycles }
        is(0xd8.U) { l2Rdata := s.conflictStalls }
        is(0xdc.U) { l2Rdata := s.depthStalls }
      }
    }
    when(l2PolicyInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x80.U) { l2Rdata := Cat(0.U(30.W), l2Policy) }
        is(0x84.U) { l2Rdata := Cat(0.U(29.W), l2PolicyFault, l2Policy) }
        is(0x88.U) { l2Rdata := l2PolicyFaults }
        is(0x8c.U) { l2Rdata := l2PolicyLast }
        is(0x90.U) { l2Rdata := s.policyBypass }
        is(0x94.U) { l2Rdata := s.policyEvictFirst }
      }
    }
    when(l2ScrubInGlobal) {
      val scrubFaultAny = s.eccScrubFault(0) || l2ScrubCtlFault
      switch(io.host.addr(7, 0)) {
        is(0x98.U) { l2Rdata := Cat(0.U(29.W), l2ScrubFaultInject,
          0.U(1.W), l2ScrubEnable) }
        is(0x9c.U) { l2Rdata := Cat(0.U(29.W), scrubFaultAny,
          s.eccScrubPending =/= 0.U, l2ScrubEnable) }
        is(0xa0.U) { l2Rdata := s.eccScrubsScheduled }
        is(0xa4.U) { l2Rdata := s.eccScrubsCompleted }
        is(0xa8.U) { l2Rdata := s.eccScrubArrayRepairs }
        is(0xac.U) { l2Rdata := s.eccScrubFaults + l2ScrubCtlFaults }
      }
    }
  }

  // G4.2g.3 opt-in request cache-policy hint emission window
  // (0x28a0..0x28c3). Default builds read zero and ignore writes.
  val memHintInGlobal = memHintBuilt.B &&
    io.host.addr >= HostRegs.MEMHINT_BASE.U &&
    io.host.addr < HostRegs.MEMHINT_END.U
  val memHintRdata = WireDefault(0.U(32.W))
  when(memHintInGlobal) {
    switch(io.host.addr(7, 0)) {
      is(0xa0.U) { memHintRdata := Cat(1.U(8.W), 4.U(8.W), 3.U(8.W),
        7.U(8.W)) }
      is(0xa4.U) { memHintRdata := Cat(0.U(2.W), memHintDmaWritePolicy,
        memHintDmaReadPolicy, memHintCpWritePolicy, memHintCpReadPolicy,
        memHintDmaEn, memHintCpEn) }
      is(0xa8.U) { memHintRdata := Cat(0.U(24.W),
        memHintDmaWritePolicy =/= 0.U, memHintDmaReadPolicy =/= 0.U,
        memHintCpWritePolicy =/= 0.U, memHintCpReadPolicy =/= 0.U,
        memHintFault, memHintDmaEn, memHintCpEn, memHintBuilt.B) }
      is(0xac.U) { memHintRdata := memHintFaults }
      is(0xb0.U) { memHintRdata := memHintLast }
      is(0xb4.U) { memHintRdata := memHintCpReadReqs }
      is(0xb8.U) { memHintRdata := memHintCpWriteReqs }
      is(0xbc.U) { memHintRdata := memHintDmaReadReqs }
      is(0xc0.U) { memHintRdata := memHintDmaWriteReqs }
    }
  }
  // G4.2g.2 opt-in L2 line/compressed-backing/sideband window
  // (0x2420..0x247f). Default builds read zero and ignore writes.
  val l2xInGlobal = l2xBuilt.B &&
    io.host.addr >= HostRegs.L2X_BASE.U &&
    io.host.addr < HostRegs.L2X_END.U
  val l2xRdata = WireDefault(0.U(32.W))
  l2.foreach { m =>
    val s = m.io.stats
    val cbOpt = compBackingOpt.map(_.io.stats)
    val lineModeNow = if (c.l2LineBytes == 128) 1.U(2.W) else 0.U(2.W)
    val capWord = Cat(1.U(8.W), 0.U(8.W),
      (c.l2LineBytes / 32).U(4.W),
      (if (c.l2CompBacking) 8 else 0).U(4.W),
      (c.l2LineBytes / 16).U(4.W),
      c.l2PolicySideband.B.asUInt, c.l2CompBacking.B.asUInt,
      (c.l2LineBytes == 128).B.asUInt, l2xBuilt.B.asUInt)
    when(l2xInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x20.U) { l2xRdata := capWord }
        is(0x24.U) {
          l2xRdata := Cat(0.U(26.W), lineModeNow, 0.U(3.W), l2xCompEnable)
        }
        is(0x28.U) {
          val cbBusy = cbOpt.map(_.busy).getOrElse(false.B)
          val cbDrain = cbOpt.map(_.draining).getOrElse(false.B)
          l2xRdata := Cat(0.U(26.W), cbDrain.asUInt, cbBusy.asUInt,
            (l2xFault || s.policySidebandFault(0)).asUInt,
            c.l2PolicySideband.B.asUInt, l2xCompEnable.asUInt,
            (c.l2LineBytes == 128).B.asUInt)
        }
        is(0x2c.U) { l2xRdata := l2xFaults }
        is(0x30.U) { l2xRdata := l2xLastReject }
        is(0x34.U) { l2xRdata := s.lineBytes }
        is(0x38.U) { l2xRdata := (c.l2LineBytes / 32).U(32.W) }
        is(0x3c.U) { l2xRdata := s.lineBeats }
        is(0x40.U) { l2xRdata := s.sets }
        is(0x44.U) { l2xRdata := s.sliceBusyCycles(0) }
        is(0x48.U) { l2xRdata := s.policySidebandReqs }
        is(0x4c.U) { l2xRdata := s.policySidebandRejects }
        is(0x50.U) { l2xRdata :=
          cbOpt.map(_.entries).getOrElse(0.U(32.W)) }
        is(0x54.U) { l2xRdata :=
          cbOpt.map(_.occupancy).getOrElse(0.U(32.W)) }
        is(0x58.U) { l2xRdata :=
          cbOpt.map(_.peak).getOrElse(0.U(32.W)) }
        is(0x5c.U) { l2xRdata :=
          cbOpt.map(_.compressedWrites).getOrElse(0.U(32.W)) }
        is(0x60.U) { l2xRdata :=
          cbOpt.map(_.avoidedWrites).getOrElse(0.U(32.W)) }
        is(0x64.U) { l2xRdata :=
          cbOpt.map(_.avoidedWriteBytes).getOrElse(0.U(32.W)) }
        is(0x68.U) { l2xRdata :=
          cbOpt.map(_.readHits).getOrElse(0.U(32.W)) }
        is(0x6c.U) { l2xRdata :=
          cbOpt.map(_.avoidedReads).getOrElse(0.U(32.W)) }
        is(0x70.U) { l2xRdata :=
          cbOpt.map(_.avoidedReadBytes).getOrElse(0.U(32.W)) }
        is(0x74.U) { l2xRdata :=
          cbOpt.map(_.expansions).getOrElse(0.U(32.W)) }
        is(0x78.U) { l2xRdata :=
          cbOpt.map(_.drainEntries).getOrElse(0.U(32.W)) }
        is(0x7c.U) { l2xRdata :=
          cbOpt.map(_.backingReqs).getOrElse(0.U(32.W)) }
      }
    }
  }
  // G3.2/G3.1b banked RF / operand-collector evidence window (0x20a0..0x20d4).
  val rfInGlobal = io.host.addr >= HostRegs.RF_BASE.U &&
    io.host.addr < HostRegs.RF_END.U
  val rfRdata = WireDefault(0.U(32.W))
  when(rfInGlobal) {
    switch(io.host.addr(7, 0)) {
      is(0xa0.U) { rfRdata := Cat(0.U(21.W), c.rfWave64.B,
        (c.gprs > 32).B, rfCollectorEn,
        c.operandCollectorEntries.U(4.W), c.rfBanks.U(4.W)) }
      is(0xa4.U) { rfRdata := Cat(0.U(31.W), rfCollectorEn) }
      is(0xa8.U) { rfRdata := perfSum(_.io.perf.rfReads) }
      is(0xac.U) { rfRdata := perfSum(_.io.perf.rfUniformReads) }
      is(0xb0.U) { rfRdata := perfSum(_.io.perf.rfBankConflicts) }
      is(0xb4.U) { rfRdata := perfSum(_.io.perf.rfConflictCycles) }
      is(0xb8.U) { rfRdata := perfSum(_.io.perf.rfCollectCycles) }
      is(0xbc.U) { rfRdata := perfSum(_.io.perf.rfCollectorEntered) }
      is(0xc0.U) { rfRdata := perfSum(_.io.perf.rfCollectorIssued) }
      is(0xc4.U) { rfRdata := perfSum(_.io.perf.rfCollectorBypass) }
      is(0xc8.U) { rfRdata := perfSum(_.io.perf.rfCollectorStalls) }
      is(0xcc.U) { rfRdata := perfSum(_.io.perf.rfCollectorDiscards) }
      is(0xd0.U) { rfRdata := perfSum(_.io.perf.rfBankedWrites) }
      is(0xd4.U) { rfRdata := cus(0).io.perf.rfLastInfo }
    }
  }
  // A3.2 scalar/uniform datapath and export-bus window (0x2480..0x24dc).
  val scalarWindowSel = io.host.addr >= HostRegs.SCALAR_BASE.U &&
    io.host.addr < HostRegs.SCALAR_END.U
  val scalarRdata = WireDefault(0.U(32.W))
  if (c.scalarOn) {
    val bs = scalarExportBusOpt.get.io.stats
    when(scalarWindowSel) {
      switch(io.host.addr(7, 0)) {
        is(0x80.U) { scalarRdata := Cat(c.numCU.U(8.W), 2.U(8.W),
          c.uregs.U(8.W), 1.U(8.W)) }
        is(0x84.U) { scalarRdata := Cat(c.numCU.U(8.W), 8.U(8.W),
          c.uregs.U(8.W), 0.U(6.W), c.uniformScheduler.B, 1.U(1.W)) }
        is(0x88.U) { scalarRdata := Cat(0.U(29.W), 0.U(2.W),
          scalarEnableReg) }
        is(0x8c.U) { scalarRdata := Cat(0.U(16.W), bs.occupancy,
          0.U(2.W), bs.full, bs.empty, scalarHostFault, 0.U(2.W),
          scalarEnableReg) }
        is(0x90.U) { scalarRdata := bs.accepted }
        is(0x94.U) { scalarRdata := bs.popped }
        is(0x98.U) { scalarRdata := bs.occupancy.pad(32) }
        is(0x9c.U) { scalarRdata := bs.stalls }
        is(0xa0.U) { scalarRdata := bs.rejects }
        is(0xa4.U) { scalarRdata := scalarHostFaults }
        is(0xa8.U) { scalarRdata := Cat(0.U(23.W), scalarHostFault,
          scalarHostLastFaultCode) }
        is(0xac.U) { scalarRdata := scalarHostLastReject }
        is(0xb0.U) { scalarRdata := perfSum(_.io.scalarPerf.get.insts) }
        is(0xb4.U) { scalarRdata := perfSum(_.io.scalarPerf.get.reads) }
        is(0xb8.U) { scalarRdata := perfSum(_.io.scalarPerf.get.exports) }
        is(0xbc.U) { scalarRdata :=
          perfSum(_.io.scalarPerf.get.exportStalls) }
        is(0xc0.U) { scalarRdata := perfSum(_.io.scalarPerf.get.rejects) }
        is(0xc4.U) { scalarRdata := cus(0).io.scalarPerf.get.lastInfo }
        is(0xc8.U) { scalarRdata := bs.head.pad(32) }
        is(0xcc.U) { scalarRdata := bs.tail.pad(32) }
        is(0xd0.U) { scalarRdata := scalarSelReg.pad(32) }
        is(0xd4.U) { scalarRdata := bs.selMeta }
        is(0xd8.U) { scalarRdata := bs.selValue }
        is(0xdc.U) { scalarRdata := 0.U }
      }
    }
  }
  // G6.6q.4b opt-in MMU-translated texture-address evidence/control window
  // (0x268c..0x26bf). Reads return zero unless `textureMmu` is elaborated.
  val texMmuInGlobal = c.textureMmu.B &&
    io.host.addr >= HostRegs.TEX_MMU_BASE.U &&
    io.host.addr < HostRegs.TEX_MMU_END.U
  val texMmuRdata = WireDefault(0.U(32.W))
  if (c.textureMmu) {
    val stVec = VecInit((0 until c.numCU).map(i => cus(i).io.texMmuStats.get))
    def texSum(f: TexMmuStats => UInt): UInt =
      stVec.map(f(_).pad(32)).reduce((a, b) => (a +& b)(31, 0))
    val lastValidVec = VecInit(stVec.map(_.lastFaultValid))
    val lastIdx: UInt =
      if (c.numCU == 1) 0.U(4.W) else PriorityEncoder(lastValidVec.asUInt)
    val last = if (c.numCU == 1) stVec(0) else stVec(lastIdx)
    val lastCtlValid = lastValidVec.asUInt.orR
    when(texMmuInGlobal) {
      switch(io.host.addr(7, 0)) {
        is(0x8c.U) { texMmuRdata := HostRegs.TEX_MMU_CAP_VALUE.U(32.W) }
        is(0x90.U) { texMmuRdata := Cat(0.U(31.W), texMmuEnable) }
        is(0x94.U) { texMmuRdata := texSum(_.requests) }
        is(0x98.U) { texMmuRdata := texSum(_.mapped) }
        is(0x9c.U) { texMmuRdata := texSum(_.tlbHits) }
        is(0xa0.U) { texMmuRdata := texSum(_.walks) }
        is(0xa4.U) { texMmuRdata := texSum(_.faults) }
        is(0xa8.U) { texMmuRdata := texSum(_.rejects) }
        is(0xac.U) { texMmuRdata := texSum(_.flushes) }
        is(0xb0.U) { texMmuRdata := Cat(0.U(15.W), last.lastFaultLane,
          last.lastFaultKind, lastCtlValid, last.lastFaultCode) }
        is(0xb4.U) { texMmuRdata := last.lastFaultAddr(31, 0) }
        is(0xb8.U) { texMmuRdata := last.lastFaultAddr(63, 32) }
        is(0xbc.U) { texMmuRdata := Cat(0.U(7.W), lastIdx.pad(8),
          last.lastFaultVmid, last.lastFaultAsid) }
      }
    }
  }
  // G6.6q.4b opt-in texture-address MMU control writes (CTL bit0 enable,
  // bit1 W1P clear sticky last-fault valid).
  when(io.host.valid && io.host.write && texMmuInGlobal) {
    switch(io.host.addr(7, 0)) {
      is(0x90.U) {
        when(io.host.wdata(31, 2) === 0.U) {
          texMmuEnable := io.host.wdata(0)
          when(io.host.wdata(1)) { texMmuFaultClear := true.B }
        }
      }
    }
  }
  val fabricRdata = WireDefault(0.U(32.W))
  if (c.memFabric) {
    val mcSt = memCtlOpt.map(_.io.stats)
    val snoopCntW = cohIoOpt.map(_.io.snoopCnt).getOrElse(0.U(32.W))
    val cbSt = compBackingOpt.map(_.io.stats)
    when(fabricInWindow) {
      switch(io.host.addr(7, 0)) {
        is(0xc0.U) { fabricRdata := HostRegs.FABRIC_CAP_VALUE.U(32.W) }
        is(0xc4.U) { fabricRdata := Cat(0.U(29.W), fabricFault,
          fabricCompGeneralEn, fabricModeReg) }
        is(0xc8.U) {
          val mcBusy = mcSt.map(_.busy).getOrElse(false.B)
          val mcRef = mcSt.map(_.refreshActive).getOrElse(false.B)
          val mcRows = mcSt.map(_.openRowMask).getOrElse(0.U(4.W))
          fabricRdata := Cat(0.U(15.W), fabricFault, 0.U(5.W), fabricModeReg,
            c.l1WriteBack.B, cohSnoopReq, mcRows, 0.U(2.W), mcRef, mcBusy)
        }
        is(0xcc.U) {
          val cbF = cbSt.map(_.metaFaults).getOrElse(0.U(32.W))
          fabricRdata := fabricFaults + cbF
        }
        is(0xd0.U) { fabricRdata := fabricLastReject }
        is(0xd4.U) { fabricRdata := fabricSnoopAddrLo }
        is(0xd8.U) { fabricRdata := Cat(0.U(24.W), fabricSnoopAddrHi) }
        is(0xdc.U) {
          fabricRdata := Cat(mcSt.map(_.fairnessPicks(7, 0)).getOrElse(0.U(8.W)),
            mcSt.map(_.reorderedGrants(7, 0)).getOrElse(0.U(8.W)),
            mcSt.map(_.maxQueue(7, 0)).getOrElse(0.U(8.W)),
            mcSt.map(_.peakOutstanding(7, 0)).getOrElse(0.U(8.W)))
        }
        is(0xe0.U) { fabricRdata :=
          mcSt.map(_.bankReadyWait).getOrElse(0.U(32.W)) }
        is(0xe4.U) { fabricRdata := snoopCntW }
        is(0xe8.U) { fabricRdata :=
          l2.map(_.io.stats.policySidebandReqs).getOrElse(0.U(32.W)) }
        is(0xec.U) { fabricRdata :=
          (0 until c.numCU).map(i => cus(i).io.l1WbStats.get.writebackReqs)
            .reduce((a, b) => (a +& b)(31, 0)) }
        is(0xf0.U) { fabricRdata :=
          (0 until c.numCU).map(i => cus(i).io.l1WbStats.get.evictionWritebacks)
            .reduce((a, b) => (a +& b)(31, 0)) }
        is(0xf4.U) { fabricRdata :=
          cbSt.map(_.generalWrites).getOrElse(0.U(32.W)) }
        is(0xf8.U) { fabricRdata :=
          cbSt.map(_.metaFaults).getOrElse(0.U(32.W)) }
        is(0xfc.U) { fabricRdata := fabricCompAddrLo }
      }
    }
  }
  // Kept in helper method so the giant host CSR toplevel mux does not
  // exceed the JVM 64 KiB constructor bytecode limit.
  private def hostRdataMux(): UInt = {
    val r = Mux(pdmInGlobal, pdm.io.host.rdata,
      Mux(dmaInGlobal, dma.io.host.rdata,
        Mux(mcuSel, mcu.io.host.rdata,
          Mux(rfInGlobal, rfRdata,
            Mux(l0iInGlobal, l0iRdata,
              Mux(l0tInGlobal, l0tRdata,
                Mux(physTmuInGlobal, physTmuRdata,
                Mux(tmuSliceInGlobal, tmuSliceRdata,
                Mux(scalarWindowSel, scalarRdata,
                Mux(perfInGlobal || perfInCu, perfRdata,
                  Mux(gpuFenceInGlobal, gpuFenceRdata,
                    Mux(sharedL1tInGlobal || sharedL1tPortInGlobal, sharedL1tRdata,
                      Mux(l1InGlobal, l1Rdata,
                        Mux(sectorInGlobal, sectorRdata,
                          Mux(l1iInGlobal, l1iRdata,
                            Mux(memCtlInGlobal, memCtlRdata,
                              Mux(memHintInGlobal, memHintRdata,
                                Mux(l2xInGlobal, l2xRdata,
                                  Mux(l2InGlobal || l2ExtInGlobal || l2EccInGlobal ||
                                    l2CompInGlobal || l2SlicesInGlobal || l2SliceExInGlobal ||
                                    l2QosInGlobal || l2PipeInGlobal || l2PolicyInGlobal ||
                                    l2ScrubInGlobal,
                                    l2Rdata, hostRdata)))))))))))))))))))
    r
  }
  val dtiRdata = tlbInvOpt.map(_.io.hostRdata).getOrElse(0.U(32.W))
  val cohIoRdata = cohIoOpt.map(_.io.hostRdata).getOrElse(0.U(32.W))
  val atsPriRdata = atsPriOpt.map(_.io.hostRdata).getOrElse(0.U(32.W))
  val vaiRdata = vaiOpt.map(_.io.hostRdata).getOrElse(0.U(32.W))
  io.host.rdata := Mux(pmemWindowSel, memPath.io.hostRdata,
    Mux(texMmuInGlobal, texMmuRdata,
      Mux(vaiWindowSel, vaiRdata,
        Mux(atsPriWindowSel, atsPriRdata,
          Mux(cohIoWindowSel, cohIoRdata,
            Mux(fabricInWindow, fabricRdata,
            Mux(dtiWindowSel, dtiRdata, hostRdataMux())))))))
  // MCU-visible GPU status: the legacy STATUS word (running/done/fault). The
  // MCU firmware uses this for the optional direct-launch path and for
  // diagnostics; the ring path uses the CP status ports below.
  mcu.io.gpuStatus := Cat(0.U(29.W), faultReg, doneReg, running)

  val deviceIrqLine = (irqEnable &&
    (doneReg || faultReg || rasterDone || ropDone)) ||
    cp.io.irq.asUInt.orR || mcu.io.irq || dma.io.irq
  pdm.io.extIrq := deviceIrqLine
  io.irq := deviceIrqLine || pdm.io.irq || pdm.io.mvIrq ||
    pdm.io.cqIrq || cohIoIrq || atsPriIrq || vaiIrq
}
