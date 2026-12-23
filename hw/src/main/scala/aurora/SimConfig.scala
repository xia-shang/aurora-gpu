package aurora

/** The Verilator system-model configuration, shared by [[Generator]],
  * [[GenBlocks]] and any other simulation generator.
  *
  * Both the top-level generator and the block-level generator must elaborate
  * every block with the *same* [[AuroraConfig]], because the block IO widths
  * (address/data bits, CP context count, ...) are part of the blackbox ABI.
  * Keeping the environment parsing here is what makes that guarantee
  * mechanical instead of a comment.
  *
  * The default is the checked-in one-CU/two-warp MMA-free model that every
  * system test uses; the `AURORA_*` switches are build shaping for opt-in
  * experiments (MMA system model, 4-warp scheduler experiments, L2 A/B).
  */
object SimConfig {
  /** Default system model: 1 CU x 2 warps, MMA-free. `AURORA_MMA_SIM=1`
    * selects the opt-in MMA-enabled model (1 CU x 2 warps; the G3 scheduler
    * needs >= 2). `AURORA_WIDE_SIM=1` selects the A3 wide shader-cluster
    * model: 2 CUs in one cluster x 4 wave32 streams (warpsPerCU=4) with four
    * LSU slots. Both are opt-in and build into their own output directories;
    * the default stays byte-for-byte the 1 CU x 2 warps model every test
    * expects (build/obj_dir/aurora_sim). */
  def apply(): AuroraConfig = {
    // `AURORA_WARPS`, `AURORA_NUM_CU`, `AURORA_CLUSTER_CUS`, `AURORA_LSU_SLOTS`
    // and `AURORA_GTO` exist for directed experiments; the default stays the
    // checked-in one-CU/two-warp configuration used by every test.
    val simMma = sys.env.get("AURORA_MMA_SIM")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simWide = sys.env.get("AURORA_WIDE_SIM")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G5.xd opt-in bounded weak-ordering/visibility slice. Separate profile
    // and build directories preserve every default contract; it needs four
    // resident warps so all four litmus roles (MP/SB/IRWR) can run together.
    val simWeakMem = sys.env.get("AURORA_WEAK_MEM")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // S5.x coarse memory/coherence/DRAM fabric combined opt-in profile.
    // Separate RTL/block/object directories; enables the five bounded slices
    // together with 128 B L1D lines over the 64 B L2/fabric ABI.
    val simMemFabric = sys.env.get("AURORA_MEMFABRIC")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G6.6s opt-in bounded four-slice texture requester contexts per CU.
    // `AURORA_TMU_SLICES=2|4` (or `AURORA_TMU4=1` as the four-slice alias)
    // enables the bounded requester slot pool; the default is 1 slice and
    // keeps the checked-in one-TMU-per-CU model and 2-warp fast CU unchanged.
    val simTmu4 = sys.env.get("AURORA_TMU4")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G6.9g/rptmux opt-in physical 4-TMU/SM sampler replication
    // (`AURORA_PHYS_TMU=4`). Default 1 preserves the single shared sampler.
    val simPhysTmu = sys.env.get("AURORA_PHYS_TMU").map(_.toInt).getOrElse(1)
    val simTmuSlices = sys.env.get("AURORA_TMU_SLICES").map(_.toInt)
      .getOrElse(if (simTmu4 || simPhysTmu == 4) 4 else 1)
    val simWarps = sys.env.get("AURORA_WARPS").map(_.toInt)
      .getOrElse(if (simWide || simWeakMem) 4 else 2)
    val simCus = sys.env.get("AURORA_NUM_CU").map(_.toInt)
      .getOrElse(if (simWide) 2 else 1)
    val simClusterCus = sys.env.get("AURORA_CLUSTER_CUS").map(_.toInt)
      .getOrElse(if (simWide) 2 else 1)
    val simGto = sys.env.get("AURORA_GTO").exists(v => v == "1" || v == "true")
    // A3.4a opt-in bounded multi-scheduler warp shell. Default 1 preserves
    // the legacy single scheduler and every checked-in cycle contract.
    val simSchedulers = sys.env.get("AURORA_SCHEDULERS").map(_.toInt).getOrElse(1)
    // G4: build with the shared L2 instantiated (default) or with the pre-G4
    // bypass path, for area/behaviour comparison. The Verilator model also has
    // a runtime bypass (`--l2 0`), so this is only needed for an RTL A/B build.
    val simL2 = sys.env.get("AURORA_L2").forall(v => v == "1" || v == "true")
    // G4.2 associativity A/B: `AURORA_L2_WAYS=1` elaborates the direct-mapped
    // geometry, 2/4 select the set-associative build (default 4).
    val simL2Ways = sys.env.get("AURORA_L2_WAYS").map(_.toInt).getOrElse(4)
    // G4.2c hashed-slice A/B: `AURORA_L2_SLICES=2|4|8|16` elaborates that many
    // independent hashed slices; the default 1 keeps the monolithic cache.
    // Each value must be a power of two dividing the total set count (see
    // AuroraConfig.l2Slices).
    val simL2Slices = sys.env.get("AURORA_L2_SLICES").map(_.toInt).getOrElse(1)
    // G3.5d opt-in sector-granular fill MSHRs. Default 0 keeps the checked-in
    // full-line fill cycle contracts unchanged.
    val simSectorFill = sys.env.get("AURORA_SECTOR_FILL")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G4.2g.4 opt-in 128 B L1D line geometry. Default 64 keeps the checked-in
    // line/cycle/ABI contract; 128 layers two 64 B beats over the same ABI.
    val simL1Line = sys.env.get("AURORA_L1_LINE").map(_.toInt).getOrElse(64)
    // A3b opt-in pipelined multi-outstanding L2/fabric path. Default 0 keeps
    // the single-outstanding stream and every existing cycle contract.
    val simL2Pipe = sys.env.get("AURORA_L2_PIPE")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simL2PipeDepth = sys.env.get("AURORA_L2_PIPE_DEPTH").map(_.toInt)
      .getOrElse(4)
    // A3b opt-in banked slice storage: even/odd set banks with independent
    // state/data ports, only meaningful with l2Pipe.
    val simL2Banked = sys.env.get("AURORA_L2_BANKED")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // A3b opt-in external-port FR-FCFS-like scheduler reset default. The host
    // L2_QOS_CTL bit can also switch it at run time on a pipe build.
    val simL2Qos = sys.env.get("AURORA_L2_QOS")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G4.2g opt-in bounded external memory controller profile. Default 0
    // keeps direct L2/arbiter external-port wiring and all cycle contracts.
    val simMemCtl = sys.env.get("AURORA_MEMCTL")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G4.2g.2 opt-in 128 B L2 line geometry, compressed backing sidecar and
    // per-request policy sideband. Defaults keep the checked-in 64 B line,
    // uncompressed backing and global-only policy path unchanged.
    val simL2Line = sys.env.get("AURORA_L2_LINE").map(_.toInt).getOrElse(64)
    val simL2CompBacking = sys.env.get("AURORA_L2_COMP_BACKING")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simL2Sideband = sys.env.get("AURORA_L2_SIDEBAND")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simL2CompGeneral = simMemFabric || sys.env.get("AURORA_L2_COMP_GENERAL")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G3.4 A/B: `AURORA_LSU_SLOTS=1` builds the single-outstanding LSU for a
    // direct cycle/stall comparison; the checked-in default is two slots.
    val simLsuSlots = sys.env.get("AURORA_LSU_SLOTS").map(_.toInt)
      .getOrElse(if (simWide) 4 else 2)
    // G3.2/G3.1b opt-in banked RF / operand collector. Defaults (1 bank,
    // 0 collector entries) keep the legacy monolithic read path and every
    // checked-in cycle contract.
    val simRfBanks = sys.env.get("AURORA_RF_BANKS").map(_.toInt).getOrElse(1)
    val simRfCollectorEntries =
      sys.env.get("AURORA_OP_COLLECTOR_ENTRIES").map(_.toInt).getOrElse(0)
    // A3.4b opt-in 64-GPR/lane physical RF and 64-lane wave64 execution
    // profile. `AURORA_RF_GPRS=64` enables the physical 64-register file
    // (requires a banked RF); `AURORA_RF_WAVE64=1` additionally selects
    // 64-lane wave64 semantics and implies gprs=64 unless explicitly set.
    val simRfWave64 = sys.env.get("AURORA_RF_WAVE64")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simRfGprs = sys.env.get("AURORA_RF_GPRS").map(_.toInt)
      .getOrElse(if (simRfWave64) 64 else 32)
    val simLanes = if (simRfWave64) 64 else 32
    // A3.4c opt-in dedicated scalar/uniform scheduler + 64+ uniform file.
    val simUniformScheduler = sys.env.get("AURORA_UNIFORM_SCHED")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simUregs = sys.env.get("AURORA_UNIFORM_REGS").map(_.toInt)
      .getOrElse(if (simUniformScheduler) 64 else 16)
    // A3.4c opt-in physical 4-scheduler SIMD issue profile.
    val simSchedulerSimd = sys.env.get("AURORA_SCHED_SIMD")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // A3.2 opt-in scalar/uniform datapath and export bus profile
    // (`AURORA_SCALAR_EXPORT=1`, separate rtl/blocks/obj directories).
    val simScalarExport = sys.env.get("AURORA_SCALAR_EXPORT")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // Opt-in shared GPU MMU/TLB hierarchy (docs/mmu-integration.md §8). It
    // needs CU translation, so enabling it also turns `useMmu` on; the default
    // fast build stays byte-for-byte the per-engine physical path.
    val simSharedMmu = sys.env.get("AURORA_SHARED_MMU")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simMcuSharedMmu = sys.env.get("AURORA_MCU_SHARED_MMU")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simTexMmu = sys.env.get("AURORA_TEX_MMU")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simVaiommu = sys.env.get("AURORA_VAIOMMU")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simUseMmu = simSharedMmu || simMcuSharedMmu || simTexMmu || simVaiommu ||
      sys.env.get("AURORA_ATS_PRI")
      .exists(v => v == "1" || v == "true" || v == "TRUE") ||
      sys.env.get("AURORA_USE_MMU")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G4.4 continuation: opt-in bounded remote/device-TLB invalidation
    // protocol (`AURORA_TLB_INV=1`). Default false keeps the module, its host
    // window and every existing cycle contract out of the default build.
    val simTlbInv = sys.env.get("AURORA_TLB_INV")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G4.4.4c opt-in bounded ATS/PRI page-request/invalidation service
    // (`AURORA_ATS_PRI=1`). Separate profile: it implies the shared MMU and
    // device-TLB invalidation hierarchy it coordinates with, and leaves the
    // default build with no module, no host window state and no extra ports.
    val simAtsPri = sys.env.get("AURORA_ATS_PRI")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G4.4.4a opt-in bounded cross-engine coherent I/O invalidation/fence
    // broadcast coordinator (`AURORA_COH_IO=1`). Default false keeps the
    // coordinator, block ports and host window out of the default build.
    val simCohIo = sys.env.get("AURORA_COH_IO")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G6.5j opt-in bounded wide ROP profile (config + env/build knob). The
    // default false keeps the serial ROP path and every checked-in cycle
    // contract; `AURORA_ROP_WIDE=1` builds and enables the dual-lane profile.
    val simRopWide = sys.env.get("AURORA_ROP_WIDE")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G6.5j.4b opt-in bounded per-fragment ROP colour-atomic RMW slice
    // (`AURORA_ROP_ATOM=1`). Default false keeps the atom config/evidence
    // ports out of the default ROP block ABI and every cycle contract.
    val simRopAtom = sys.env.get("AURORA_ROP_ATOM")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    // G6.6q opt-in shared read-only L1T texture cache across CU TMUs. Its
    // geometry is bounded and overridable for directed A/B builds; the default
    // fast build keeps each CU's private 4 KiB cache and cycle contracts.
    val simSharedL1t = sys.env.get("AURORA_SHARED_L1T")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simSharedL1tBytes = sys.env.get("AURORA_SHARED_L1T_BYTES")
      .map(_.toInt).getOrElse(16 * 1024)
    val simSharedL1tWays = sys.env.get("AURORA_SHARED_L1T_WAYS")
      .map(_.toInt).getOrElse(2)
    val simSharedL1tMshrs = sys.env.get("AURORA_SHARED_L1T_MSHRS")
      .map(_.toInt).getOrElse(4)
    // G6.6q.3 opt-in shared read-only L0 texture line cache in front of the
    // shared L1T hierarchy. Enabling L0T implies shared L1T so the profile is
    // always a coherent two-level hierarchy; geometry overrides are bounded
    // by AuroraConfig.
    val simSharedHier = sys.env.get("AURORA_SHARED_HIER")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simSharedL0t = simSharedHier || sys.env.get("AURORA_SHARED_L0T")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simSharedL0tBytes = sys.env.get("AURORA_SHARED_L0T_BYTES")
      .map(_.toInt).getOrElse(2 * 1024)
    val simSharedL0tWays = sys.env.get("AURORA_SHARED_L0T_WAYS")
      .map(_.toInt).getOrElse(2)
    val simSharedL0tMshrs = sys.env.get("AURORA_SHARED_L0T_MSHRS")
      .map(_.toInt).getOrElse(2)
    // G6.6q.4a opt-in shared read-only L0 instruction-line cache over CU
    // instruction fetch.  Separate profile and bounded geometry overrides.
    // G6.6q.4c adds an opt-in private-L1I-over-shared-L0I hierarchy profile
    // (`AURORA_SHARED_L0I_HIER=1`, which implies sharedL0i=true).
    val simSharedL0iHier = sys.env.get("AURORA_SHARED_L0I_HIER")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simSharedL0i = simSharedL0iHier || simSharedHier || sys.env.get("AURORA_SHARED_L0I")
      .exists(v => v == "1" || v == "true" || v == "TRUE")
    val simSharedL0iBytes = sys.env.get("AURORA_SHARED_L0I_BYTES")
      .map(_.toInt).getOrElse(2 * 1024)
    val simSharedL0iWays = sys.env.get("AURORA_SHARED_L0I_WAYS")
      .map(_.toInt).getOrElse(2)
    val simSharedL0iMshrs = sys.env.get("AURORA_SHARED_L0I_MSHRS")
      .map(_.toInt).getOrElse(2)
    // L0T is always layered over the shared L1T service.
    val simSharedL1tEff = simSharedL1t || simSharedL0t || simSharedHier
    // The synthesis default is 2 CUs x 4 warps in one 2-CU shader cluster;
    // the fast simulation model is pinned to one CU so the Verilator C++
    // stays inside the host budget. The wide simulation profile changes all
    // four knobs together (2 CUs, clusterCUs=2, 4 warps/CU, 4 LSU slots).
    AuroraConfig.default.copy(
      numCU = simCus, clusterCUs = simClusterCus, warpsPerCU = simWarps,
      useMMA = simMma, gto = simGto, schedulers = simSchedulers,
      useL2 = simL2, l2Ways = simL2Ways, l2Slices = simL2Slices,
      l2LineBytes = if (simMemFabric) 64 else simL2Line,
      l2CompBacking = simL2CompBacking || simMemFabric,
      l2CompGeneral = simL2CompGeneral,
      l2PolicySideband = simL2Sideband || simMemFabric,
      l1LineBytes = if (simMemFabric) 128 else simL1Line,
      l1WriteBack = simMemFabric,
      shaderCachePolicy = simMemFabric,
      sectorFill = simSectorFill,
      l2Pipe = simL2Pipe, l2PipeDepth = simL2PipeDepth,
      l2Banked = simL2Banked, l2Qos = simL2Qos,
      memCtl = simMemCtl || simMemFabric,
      memCtlMulti = simMemFabric,
      lsuSlots = simLsuSlots,
      lanes = simLanes, gprs = simRfGprs, rfWave64 = simRfWave64,
      rfBanks = simRfBanks, operandCollectorEntries = simRfCollectorEntries,
      scalarExport = simScalarExport,
      uniformScheduler = simUniformScheduler,
      uregs = simUregs,
      schedulerSimd = simSchedulerSimd,
      useMmu = simUseMmu,
      sharedMmu = simSharedMmu || simMcuSharedMmu || simAtsPri || simVaiommu,
      mcuSharedMmu = simMcuSharedMmu,
      textureMmu = simTexMmu,
      tlbInvalidation = simTlbInv || simAtsPri || simVaiommu,
      atsPri = simAtsPri || simVaiommu,
      vaiommu = simVaiommu,
      cohIo = simCohIo || simMemFabric,
      cohFabric = simMemFabric,
      memFabric = simMemFabric,
      weakMemory = simWeakMem,
      ropWide = simRopWide,
      ropAtom = simRopAtom,
      sharedL1t = simSharedL1tEff, sharedL1tBytes = simSharedL1tBytes,
      sharedL1tWays = simSharedL1tWays,
      sharedL1tMshrEntries = simSharedL1tMshrs,
      sharedL0t = simSharedL0t, sharedL0tBytes = simSharedL0tBytes,
      sharedHier = simSharedHier,
      sharedL0tWays = simSharedL0tWays,
      sharedL0tMshrEntries = simSharedL0tMshrs,
      sharedL0i = simSharedL0i, sharedL0iBytes = simSharedL0iBytes,
      sharedL0iWays = simSharedL0iWays,
      sharedL0iMshrEntries = simSharedL0iMshrs,
      sharedL0iHier = simSharedL0iHier,
      tmuSlices = simTmuSlices,
      physicalTmus = simPhysTmu)
  }
}
