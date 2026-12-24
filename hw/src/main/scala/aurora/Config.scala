package aurora

import chisel3._

/** Central configuration for the Aurora GPU. */
case class AuroraConfig(
    numCU: Int = 2,
    /** A3 shader-cluster grouping: `clusterCUs` contiguous CUs form one
      * shader cluster (`numCU` must be a multiple of `clusterCUs`). The A3
      * target is a cluster of 2 shader cores with 4 resident wave32 streams
      * each; the fast simulation build keeps 1 CU per cluster. Each CU in a
      * cluster remains a complete shader core with its own L1s and LDS. */
    clusterCUs: Int = 2,
    warpsPerCU: Int = 4,
    lanes: Int = 32,
    sublanes: Int = 8,
    gprs: Int = 32,
    uregs: Int = 16,
    preds: Int = 8,
    smemBytes: Int = 32 * 1024,
    /** G3.6: shared-memory bank count. The array is physically split into
      * `smemBanks` interleaved 4-byte banks, and the LSU-side bank probe uses
      * the same mapping to count warp-level conflicts. 32 banks x 4 B is the
      * G3 target; the value must be a power of two that divides
      * `smemBytes / 4`. */
    smemBanks: Int = 32,
    /** G3.5 v2: per-CU L1D capacity and geometry. The first increment is a
      * 32 KiB, 2-way set-associative cache with 64-byte lines (kept at 64 B
      * because the L1/L2 transfer ABI is one 512-bit line read/write) and
      * 32-byte sectors. */
    l1Bytes: Int = 32 * 1024,
    l1Ways: Int = 2,
    /** G3.5 v2: MSHR fill entries (merge + hit-under-miss). */
    l1MshrEntries: Int = 4,
    /** G4.2g.4 opt-in L1D line geometry (`AURORA_L1_LINE=128`, default 64).
      * 64 keeps the checked-in line/cycle/ABI contract. 128 doubles the
      * internal L1D line to four 32-byte sectors and fetches/stores it as two
      * ordered 64-byte beats over the existing L1/L2 512-bit transaction ABI;
      * the line stays write-through/no-write-allocate with per-sector valid
      * state. Unsupported combinations (non-serial/banked/sliced/QoS/pipe L2,
      * memory controller, or L2 128 B lines with sector fill) reject loudly at
      * elaboration. */
    l1LineBytes: Int = 64,
    /** G3.5 v2: per-CU L1I capacity and geometry. The instruction line stays
      * 64 B for the same reason as the L1D: the L1/L2 fill ABI is one 512-bit
      * line, so a 128 B I-line would need two external transactions and a new
      * L2 contract. The v2 cache is 32 KiB / 2-way (256 sets) with exact LRU
      * and MSHRs. */
    l1iBytes: Int = 32 * 1024,
    l1iWays: Int = 2,
    /** G3.5 v2: L1I MSHR fill entries (same-line merge + hit-under-miss).
      * The external fill stream stays single-outstanding. */
    l1iMshrEntries: Int = 4,
    /** G3.5d: opt-in bounded sector-granular fill MSHRs through the L1D/L2
      * path. A miss that needs only one 32-byte sector installs only that
      * sector; concurrent same-line requests coalesce and preserve untouched
      * sector valid/dirty/compression state. The external line ABI stays a
      * full 64-byte transaction (the response sector mask bounds what may be
      * installed). Default false preserves every checked-in serial cycle and
      * full-line fill contract. */
    sectorFill: Boolean = false,
    l2Bytes: Int = 256 * 1024,
    addrBits: Int = 40,
    dataBits: Int = 512,
    fbWidth: Int = 256,
    fbHeight: Int = 256,
    /** G4: instantiate the shared [[L2]] between the merged device master
      * stream (CU L1s, MMU walkers, CP, MCU, rasterizer, ROP) and external
      * memory. `false` keeps the pre-G4 bypass path for a direct A/B build;
      * the host can also toggle it at run time through `L2_CTL` for
      * differential runs (see docs/perf.md §3.3). */
    useL2: Boolean = true,
    /** G4.2: ways per L2 set. 4 (the default) is the first set-associative
      * target; 1 reproduces the old direct-mapped geometry for an A/B build
      * (`AURORA_L2_WAYS=1 scripts/build_sim.sh`). 2 is the middle point.
      * The line stays 64 B by default and the capacity stays `l2Bytes`. */
    l2Ways: Int = 4,
    /** G4.2g.2 opt-in L2 line geometry (`AURORA_L2_LINE=128`, default 64).
      * 64 keeps the checked-in line/cycle contract. 128 doubles the internal
      * line to four 32-byte sectors/two 64-byte external beats while keeping
      * the 512-bit device/backing ABI; unsupported combinations (slices,
      * pipeline, banked/QoS, sector fill, memory controller) are rejected at
      * elaboration rather than silently degrading. */
    l2LineBytes: Int = 64,
    /** G4.2g.2 opt-in bounded compressed backing sidecar
      * (`AURORA_L2_COMP_BACKING=1`, default false). Stores all-zero and
      * all-same-word 64-byte lines in a small full-associative backing table,
      * eliding backing writes/reads, and expands entries on flush, host
      * coherence, eviction, atomic and disable. Unsupported with slices,
      * pipeline, banked/QoS, sector fill or the memory controller. */
    l2CompBacking: Boolean = false,
    /** G4.2g.2 opt-in per-request cache-policy sideband
      * (`AURORA_L2_SIDEBAND=1`, default false). Requests carry
      * `AuroraMemReq.cachePolicy` (0 inherit global, 1 default, 2 evict-first,
      * 3 no-allocate; 4..7 rejected loudly with sticky fault/counter/last).
      * Default false keeps the global-policy path and every cycle contract. */
    l2PolicySideband: Boolean = false,
    /** G4.2: MSHR (miss-status holding register) fill entries. Missing
      * requests to a line already being filled merge into the existing entry;
      * requests that hit while a fill is outstanding are hit-under-miss. */
    l2MshrEntries: Int = 4,
    /** G4.2c: independent, hashed L2 slices. 1 (the default) is the monolithic
      * cache and preserves the pre-slice behaviour exactly. 2, 4, 8 or 16
      * elaborate one tag/data/MSHR/compression/ECC core per slice; a line
      * address selects its slice with the low line-index bits above the byte
      * offset, and the per-slice set index uses the next bits, so `l2Bytes` is
      * split evenly and the total line count is unchanged. The integrated
      * device stream and the external memory port stay single-outstanding in
      * the serial default; slicing adds hardware parallelism for the
      * standalone bench and, with `l2Pipe`, for the pipelined fabric. */
    l2Slices: Int = 1,
    /** A3b: bounded pipelined multi-outstanding L2/fabric path. `false` (the
      * default) keeps the single-outstanding request/response contract and
      * every pre-A3b cycle contract byte-identical. `true` enables a tagged
      * request queue at the top-level arbiter, multiple outstanding external
      * memory transactions per slice and across hashed slices, and pipelined
      * external responses (AURORA_L2_PIPE=1). */
    l2Pipe: Boolean = false,
    /** A3b pipelined external transaction depth per L2 slice (2 or 4). Only
      * consumed when l2Pipe is enabled; the default serial path uses depth 1. */
    l2PipeDepth: Int = 4,
    /** A3b opt-in banked slice storage (`AURORA_L2_BANKED=1`, requires
      * `l2Pipe`). Splits each slice's per-set state and line-data arrays into
      * even/odd set banks with independent read/write ports so an external
      * fill install on one bank can overlap a slot tag/data action on the
      * other. Default false keeps the single-port slice and every serial/pipe
      * cycle contract. */
    l2Banked: Boolean = false,
    /** A3b opt-in external-port FR-FCFS-like row/priority/age scheduler
      * (`AURORA_L2_QOS=1`, requires `l2Pipe`). The host `L2_QOS_CTL` bit can
      * also toggle the scheduler at run time; reset default follows this
      * switch. Default false keeps round-robin arbitration. */
    l2Qos: Boolean = false,
    /** G4.2g opt-in bounded external memory controller profile
      * (`AURORA_MEMCTL=1`). Default false keeps the direct L2/arbiter to
      * external-port wiring and every checked-in cycle contract. When true a
      * 4-entry/open-row/bank/refresh/aging [[MemController]] sits between the
      * L2 external port (or the pre-L2 bypass stream) and `io.mem`, exposing
      * evidence in the `MEMCTL_*` window at `0x19b0`. Runtime host control can
      * bypass it quiescently. The external ABI stays one 64-byte line; 128 B
      * line requests are rejected loudly by the validated host control. */
    memCtl: Boolean = false,
    /** S5.1 opt-in multi-outstanding mode of the bounded memory controller
      * (requires `memCtl = true`).  Same `MEMCTL_*` window and 64 B line ABI,
      * but an 8-entry request table, four outbound slots across four banks
      * with one open row per bank, row-hit/miss bank timing, refresh
      * drain/deferral, aging/priority/round-robin fairness and deterministic
      * out-of-order response return.  Default false keeps the existing
      * single-outstanding controller and every checked-in cycle contract. */
    memCtlMulti: Boolean = false,
    /** S5.2 extension of the opt-in [[CohIoCoordinator]] (`cohFabric = true`,
      * requires `cohIo = true`): adds line-address snoop/writeback commands
      * (`COH_IO_DESC.cmd = 3` when `FABRIC_CTL` fabric mode is enabled),
      * per-device shootdown through the existing master mask, and ordered
      * L2 line writeback-before-invalidate through the host-coherence
      * aperture.  Default false preserves the original coordinator encoding
      * and exact model/bench contract. */
    cohFabric: Boolean = false,
    /** S5.3 opt-in shader/compiler in-instruction cache-policy sideband
      * (`shaderCachePolicy = true`, requires `l2PolicySideband = true`):
      * class-2 non-atomic global LDG/STG/LD/ST carry the 3-bit policy in
      * `rc[2:0]` and class-5 TEX/TLD/TXL/TEX.GRAD/TEX.CUBE carry it in
      * `{sat, absA, negA}`; SIMT validates reserved values loudly (fault 1)
      * and forwards the policy through the LSU/L1D and TMU/texture-cache
      * request paths into `AuroraMemReq.cachePolicy`.  Default false keeps
      * those fields ignored/reserved exactly as before. */
    shaderCachePolicy: Boolean = false,
    /** S5.4 opt-in write-back L1D (`l1WriteBack = true`).  Dirty sector
      * tracking, write-hit byte merges without a memory write, dirty-victim
      * writeback, writeback-before-invalidate on flush/coherence, and
      * per-64-byte-beat writeback for the 128 B L1D line mode.  Serialises
      * atomics and flushes against dirty data and exposes exact counters.
      * Default false keeps the write-through L1D and every checked-in cycle
      * contract. */
    l1WriteBack: Boolean = false,
    /** S5.5 opt-in general compressed backing format beyond zero/constant:
      * adds paired-word (alternating word pair) compression, metadata
      * checksum/corruption fault, policy eligibility and ECC interaction
      * fault matrix to [[CompressedBacking]].  Requires `l2CompBacking`. */
    l2CompGeneral: Boolean = false,
    /** S5.x unified coarse `memFabric` opt-in profile build switch.  Enables
      * the five bounded memory/coherence/DRAM slices together in one separate
      * profile without changing the default build: memCtlMulti + cohFabric +
      * shaderCachePolicy + l1WriteBack + l2CompGeneral (with their base
      * flags), using the existing L2X/MEMCTL/MEMHINT/COH_IO windows plus the
      * reserved disjoint FABRIC_* window at 0x2ac0..0x2aff for combined
      * evidence/control. */
    memFabric: Boolean = false,
    useMMA: Boolean = true,
    /** Instantiate the Sv39 MMU/TLB in every CU and translate global LSU
      * accesses. When false the RTL keeps the original physical-address path
      * (no MMU state, no extra memory master, no added latency). */
    useMmu: Boolean = false,
    /** Opt-in shared GPU MMU/TLB hierarchy (`AURORA_SHARED_MMU=1`,
      * requires `useMmu = true`). The command processor and every compute
      * unit route their translation requests through one top-level
      * [[SharedMmu]] service with a central ASID/VMID-tagged TLB/PWC and one
      * walker, so a fill by one engine is reusable by another and a shootdown
      * invalidates all engines together. The default `false` keeps the
      * per-CU/per-CP MMU instances and every checked-in cycle contract. */
    sharedMmu: Boolean = false,
    /** G4.4.4b: opt-in bounded unification of the MCU aperture/device-IOMMU
      * path with the shared GPU MMU/TLB/PWC service (`AURORA_MCU_SHARED_MMU=1`,
      * requires `sharedMmu = true`). With this build switch the MCU can select
      * shared translation at run time through `IOMMU_CTL` bit1; requests are
      * tagged with PASID/ASID, an explicit 8-bit VMID and MCU context, reuse
      * the central TLB/PWC, and coordinate table-reload/IOMMU flushes with the
      * CP/CU/graphics hierarchy. The default `false` keeps the legacy private
      * DeviceIommu path and the bypass reset default unchanged. */
    mcuSharedMmu: Boolean = false,
    /** G6.6q.4b: opt-in bounded MMU-translated texture-address path
      * (`AURORA_TEX_MMU=1`, requires `useMmu = true`). Texture descriptors may
      * carry a 16-byte paging extension selecting Sv39 guest-VA translation of
      * TEX/TLD/TXL texel line addresses through the existing per-CU/shared-MMU
      * TLB/PWC/walker with descriptor-provided root/ASID/VMID tags. The default
      * false keeps physical descriptor-computed texture fetching and every
      * checked-in cycle contract unchanged. Unsupported combinations reject
      * loudly at descriptor/config/build time. */
    textureMmu: Boolean = false,
    /** G4.4 continuation: opt-in bounded remote/device-TLB invalidation
      * protocol (`AURORA_TLB_INV=1`). When true [[TlbInvalidation]] and its
      * host window (`DTLB_*`, `0x2100..0x215f`) are elaborated and broadcast
      * invalidations into the existing CP/CU/graphics/shared-MMU and device
      * IOMMU flush paths. `DTLB_CTL.bit0` still resets clear, so the default
      * runtime behaviour is pass-through/unchanged. When false (the default)
      * no module is instantiated, the window reads zero and every existing
      * translation and cycle contract is bit-identical. */
    tlbInvalidation: Boolean = false,
    /** G4.4.4c: opt-in bounded ATS/PRI-style page-request and invalidation
      * service (`AURORA_ATS_PRI=1`, separate profile). When true [[AtsPri]]
      * and its host window (`ATSPRI_*`, `0x28c4..0x28ff`) are elaborated and
      * coordinate PRGI invalidations with the shared MMU and device-TLB
      * invalidation hierarchy. Requires `sharedMmu`, `tlbInvalidation` and
      * `useMmu`; default false instantiates nothing, reads zero in the window
      * and leaves every checked-in cycle/ABI contract unchanged. */
    atsPri: Boolean = false,
    /** G4.4.4d coarse batch: opt-in 48-bit/four-level virtual-address/IOMMU
      * service (`VAIOMMU_*`, `0x2a80..0x2abf`) with hardware A/D updates,
      * nested two-stage translation and scanout fetch translation. It is a
      * separate opt-in profile (requires the existing shared-MMU, TLB
      * invalidation and ATS/PRI scaffolding); the default false elaborates no
      * service, leaves all default ABIs/cycle contracts and the new window
      * reading zero. */
    vaiommu: Boolean = false,
    /** G4.4.4a: opt-in bounded cross-engine coherent I/O invalidation and
      * fence broadcast coordinator (`AURORA_COH_IO=1`). When true
      * [[CohIoCoordinator]] and its host window (`COH_IO_*`,
      * `0x25a0..0x25ff`) are elaborated and broadcast invalidate/flush
      * commands with explicit coherence-domain epochs to the CP/CU/MCU/DMA
      * participants with ordered acknowledgements, completion/fence and
      * timeout/fault evidence. The default false elaborates no coordinator,
      * no extra block ports, reads zero in the window and leaves every
      * checked-in cycle and ABI contract bit-identical. `COH_IO_CTL.bit0`
      * also resets clear in the opt-in build, so its runtime path stays
      * traffic-free until software enables it. */
    cohIo: Boolean = false,
    /** G6.5j: opt-in bounded wide ROP throughput profile (`AURORA_ROP_WIDE=1`).
      * When false (the default) the ROP elaborates only the checked-in serial
      * fragment path and every existing cycle contract is unchanged. When true
      * the build can accept `ROP_WIDE_CTL` mode 1 and process independent 1x
      * single-target fragment pairs through a deterministic dual-lane path
      * with in-pair ordering for same-pixel/same-line collisions; other jobs
      * stay on the exact serial path with mask-write skip evidence. */
    ropWide: Boolean = false,
    /** G6.5j.4b: opt-in bounded per-fragment ROP colour-atomic RMW slice
      * (`AURORA_ROP_ATOM=1`). When false (the default) the ROP elaborates the
      * existing serial/opt-in-wide paths only, omits the atom config fields
      * and evidence outputs from the ROP block ABI, and every checked-in
      * cycle/ABI/pixel contract is unchanged. When true the build accepts
      * `ROP_ATOM_CTL` mode 1 with RGBA8_UINT/R32_UINT ADD/MIN/MAX/AND/OR/XOR/
      * EXCH/CAS operations on eligible 1x single-target integer colour jobs,
      * line-buffered in exact 4-fragment group order with strict serial atomic
      * fallback for tails/out-of-range groups and strict existing serial
      * fallback for unsupported modes/formats/MSAA/resolve/clear/MRT/alpha. */
    ropAtom: Boolean = false,
    /** G6.6q: opt-in shared read-only L1T texture cache (`AURORA_SHARED_L1T=1`).
      * When true, each CU's texture unit sends tagged line requests to one
      * top-level [[SharedTextureCache]] shared by all CU TMUs instead of a
      * private per-CU 4 KiB cache. The shared cache has bounded geometry
      * (`sharedL1tBytes`, `sharedL1tWays`, `sharedL1tMshrEntries`), shared MSHR
      * fills and coherent line invalidation on host/device writes as well as
      * global `TMU_CTL` invalidate. The default `false` preserves the per-CU
      * 4 KiB cache and every checked-in cycle contract. */
    sharedL1t: Boolean = false,
    /** Shared L1T capacity in bytes (default 16 KiB across the CUs). */
    sharedL1tBytes: Int = 16 * 1024,
    /** Shared L1T associativity per set (1, 2 or 4). */
    sharedL1tWays: Int = 2,
    /** Shared L1T MSHR fill entries (2..8). */
    sharedL1tMshrEntries: Int = 4,
    /** G6.6q.3: opt-in shared read-only L0 texture line cache layered in
      * front of the shared L1T service (`AURORA_SHARED_L0T=1`, requires
      * `sharedL1t = true`). One top-level tagged service is shared by every CU
      * texture requester port (and therefore by the CU's four-slice requester
      * contexts); it is smaller/faster than L1T, has bounded geometry
      * (`sharedL0tBytes`, `sharedL0tWays`, `sharedL0tMshrEntries`), exact LRU,
      * merged MSHRs and per-port response FIFOs with backpressure. Coherent
      * line invalidation on host/device writes and global invalidation from
      * `TMU_CTL`/`L2_CTL`/`L1T_SHARED_CTL`/`L0T_SHARED_CTL` keep it coherent
      * with the downstream L1T. The default false keeps the single shared L1T
      * hierarchy and every checked-in cycle contract unchanged. */
    sharedL0t: Boolean = false,
    /** G6.9g/rptmux opt-in combined shared L0T/L1T + shared L0I hierarchy
      * (`AURORA_SHARED_HIER=1`). When true the shared instruction hierarchy
      * and the shared texture hierarchy coexist in one build (the default
      * separate opt-in profiles keep them mutually exclusive). */
    sharedHier: Boolean = false,
    /** Shared L0T capacity per top-level instance in bytes (default 2 KiB). */
    sharedL0tBytes: Int = 2 * 1024,
    /** Shared L0T associativity per set (1, 2 or 4). */
    sharedL0tWays: Int = 2,
    /** Shared L0T MSHR fill entries (2..8). */
    sharedL0tMshrEntries: Int = 2,
    /** G6.6q.4a: opt-in shared read-only L0 instruction-line cache
      * (`AURORA_SHARED_L0I=1`, separate profile).  One bounded tagged service
      * serves every CU's instruction fetch (default 2 KiB, 2-way, 16 sets of
      * 64 B lines, exact LRU, 2 MSHRs) with cross-CU hits, same-line MSHR
      * merges, hit-under-miss, per-port response FIFOs/backpressure, single
      * downstream line lookup, fill poisoning, host/device line invalidation
      * and global/L0-only invalidation.  Default false keeps the per-CU L1I
      * path, CU/block/top ABI and every checked-in cycle contract unchanged. */
    sharedL0i: Boolean = false,
    /** Shared L0I capacity in bytes (default 2 KiB). */
    sharedL0iBytes: Int = 2 * 1024,
    /** Shared L0I associativity per set (1, 2 or 4). */
    sharedL0iWays: Int = 2,
    /** Shared L0I MSHR fill entries (2..8). */
    sharedL0iMshrEntries: Int = 2,
    /** G6.6q.4c: opt-in bounded private-L1I-plus-shared-L0I hierarchy
      * (`AURORA_SHARED_L0I_HIER=1`, requires `sharedL0i = true`).  Each CU
      * keeps its coherent private L1I (32 KiB, 2-way, 64 B lines, exact LRU,
      * 4 MSHRs, same fetch contract as the default path) and routes L1I line
      * fills through a tagged per-CU port into the shared read-only L0I
      * service.  Host/device line snoops and global/L1I-only invalidations
      * reach both levels; L0-only invalidation preserves private L1I lines.
      * Default false keeps the flat shared-L0I profile and the default
      * per-CU L1I path unchanged. */
    sharedL0iHier: Boolean = false,
    /** G6.6s: opt-in bounded four-slice texture requester context pool per CU
      * (`AURORA_TMU_SLICES=2|4` / `AURORA_TMU4=1`).  The default 1 keeps the
      * checked-in single-TMU-per-CU path and every cycle contract unchanged.
      * With 2 or 4, up to `tmuSlices` texture instructions may be outstanding
      * across warps; each dispatch is assigned round-robin to the next free
      * requester slot.  A bounded [[TmuSliceScheduler]] buffers one request
      * per slot, round-robins slot requests into the existing [[TextureUnit]]
      * sampler/cache (private per-CU cache or opt-in shared L1T), and routes
      * the tagged response back to the owner slot.  Works with the default
      * 2-warp fast CU as well as 4-warp configurations (a 2-warp CU can have
      * two concurrently outstanding requests and rotates through all slots). */
    tmuSlices: Int = 1,
    /** G6.9g/rptmux opt-in physical 4-TMU/SM sampler replication
      * (`AURORA_PHYS_TMU=4`). `1` (the default) keeps the single shared
      * sampler path and every checked-in cycle/ABI contract. `4` requires
      * `tmuSlices = 4` requester slots and instantiates four independent
      * [[TextureUnit]] samplers. By default they own private caches behind a
      * deterministic single-outstanding memory arbiter; with `sharedL1t` (and
      * optionally `sharedL0t`/`sharedHier`) they bypass the private caches and
      * drive four tagged ports into the shared L0/L1T hierarchy. Unsupported
      * with the texture-MMU or private-L1I-over-shared-L0I profiles. */
    physicalTmus: Int = 1,
    /** Instantiate the conservative lane coalescer in the SIMT global LSU
      * (docs/03-memory-model.md §3.2). When false the LSU keeps the original
      * serialised one-lane-per-L1-request path and none of the line-mode
      * logic is elaborated. */
    coalesce: Boolean = true,
    /** G3.1: GTO (greedy-then-oldest) warp scheduling. When false the
      * scheduler is the original round-robin picker, which reproduces the
      * pre-G3 issue order exactly. GTO keeps a per-warp age counter and grants
      * the ready warp with the oldest last-issue stamp (ties: lowest index). */
    gto: Boolean = false,
    /** A3.4a opt-in bounded multi-scheduler warp shell. `1` is the default
      * legacy single ready-mask scheduler and preserves every checked-in
      * cycle contract. `2` or `4` partition the resident warps of a CU across
      * 2 or 4 scheduler contexts (warp `w` owned by `w % schedulers`), each
      * with a local ready mask (scoreboard/barrier/LSU/TEX/active-lane
      * eligibility), local round-robin/GTO picker and deterministic fair
      * round-robin/oldest-priority arbitration into the existing single
      * shared issue slot. It adds no issue bandwidth and no second SIMD32
      * datapath. `warpsPerCU` must be a multiple of `schedulers` and >= it.
      * The profile is a separate opt-in build; unsupported combinations
      * (non-1/2/4 values, warps not divisible, scalarExport) reject loudly. */
    schedulers: Int = 1,
    /** G3.2/G3.1b opt-in banked vector register file and operand collector.
      * `rfBanks=1` and `operandCollectorEntries=0` are the reset default and
      * preserve the original monolithic operand-read path and every checked-in
      * cycle contract. With `rfBanks` in {2,4,8}, vector GPR address `addr`
      * maps to bank `addr % rfBanks`; each bank supplies one register role per
      * cycle. The optional collector buffer prefetches a ready warp's next
      * instruction during another warp's execute cycle and serialises its
      * operand roles one-per-bank into captured operands, so same-bank roles
      * are buffered/replayed instead of stalling execute. 64-bit pair
      * writeback uses the even/odd bank write ports to commit both words in
      * one cycle. `operandCollectorEntries` is 0 (off), 1, 2 or 4; enabling it
      * requires `rfBanks > 1` and is unsupported with `useMmu` (MMU fetch
      * translation keeps the legacy single-issue fetch state machine). */
    rfBanks: Int = 1,
    operandCollectorEntries: Int = 0,
    /** A3.4b opt-in 64-lane wave64 execution profile. Default false keeps the
      32-lane wave32 ABI, fetch width and every checked-in cycle contract.
      When true `lanes` must be 64 and `gprs` must be 64 with a banked vector
      RF (`rfBanks > 1`): the core stores 64 GPRs/lane, fetches the 16-byte
      aligned AISA v2-L 128-bit instruction form for R32..R63 and executes the
      bounded v2-L scalar/vector register subset (R0 hardwired zero, 4-lane
      vector register groups V0..V15) with a 64-lane warp active/prefix mask,
      lane IDs 0..63, per-warp barrier/predicate state and the existing
      deterministic banked read/write/collector policy. Unsupported
      combinations (useMmu, scalarExport, MMA fragment unit, 32-lane-only
      paths) are rejected loudly at configuration/elaboration time. */
    rfWave64: Boolean = false,
    /** A3.4c opt-in dedicated scalar/uniform scheduler and 64+ uniform
      * register profile (`AURORA_UNIFORM_SCHED=1`, separate build profile).
      * When true the per-warp uniform file may have `uregs=64` or 128 entries
      * (addressed by the v2-L UNIFORM class and UR0..UR63/UR127 scope), and
      * class-4/v2-L uniform/export instructions are routed to one dedicated
      * scalar/uniform scheduler per CU with its own round-robin/GTO issue
      * port, conflict tracking and export-bus handshake. It may be combined
      * with banked RF/operand collector, wave64 and the physical multi-
      * scheduler profile; it is a separate profile from legacy scalarExport
      * and is unsupported with useMmu. Default false preserves every
      * checked-in cycle/ABI contract and the 16-entry uniform file. */
    uniformScheduler: Boolean = false,
    /** A3.4c opt-in physical 4-scheduler SIMD issue profile
      * (`AURORA_SCHED_SIMD=1`, separate build profile). When true the CU
      * elaborates one physical [[SIMTCore]] execution slice per scheduler
      * context (`schedulers` in {2,4}; `warpsPerCU` is a multiple of
      * `schedulers`, giving one or more resident warps per slice). Each slice
      * has its own fetch/decode/issue state, local warp scheduler, scoreboard,
      * banked-RF/operand collector and SIMD datapath; warps are interleaved
      * across slices (`slice = warp % schedulers`, matching the A3.4a shell).
      * A wrapper arbitrates the shared instruction/data/shared/tex ports and
      * coordinates cross-scheduler barriers and faults. Unsupported
      * combinations reject loudly; default false keeps the legacy single
      * shared issue slot and every cycle contract unchanged. */
    schedulerSimd: Boolean = false,
    /** A3.2 opt-in scalar/uniform datapath and scalar export bus
      * (`AURORA_SCALAR_EXPORT=1`, separate profile/build directories). Default
      * false leaves the legacy core, host map and every checked-in cycle
      * contract unchanged and faults the class-4 U-op/UEXP extension opcodes as
      * illegal instructions. When true the core executes the bounded 32-bit
      * uniform ALU opcodes once per warp on a dedicated scalar lane, exports
      * one uniform word per UEXP through a per-CU request port into a bounded
      * top-level ordered record ring (16 records, selected/pop through the
      * disjoint `0x2480..0x24dc` host window), and exposes exact scalar/export
      * counters. The mode word is validated loudly: only mode 0 (scalar
      * records) is accepted; unsupported modes reject with fault evidence. The
      * profile is unsupported with `useMmu` and with banked RF/operand
      * collector state (`rfBanks>1`/`operandCollectorEntries>0`) and rejects
      * those combinations at elaboration. */
    scalarExport: Boolean = false,
    /** G3.4: independent memory-instruction slots in the LSU. Each slot owns
      * one warp memory instruction (owner warp, lane walk and captured
      * operands) and the LSU keeps a small in-order request queue per port, so
      * up to `lsuSlots` warps can have a memory instruction outstanding at
      * once. 1 reproduces the pre-G3.4 single-outstanding behaviour. Atomics
      * and MMU translation stay single-outstanding (see docs/13 G3.4). */
    lsuSlots: Int = 2,
    /** G3.1: decouple the (now multi-slot) LSU from instruction issue. While
      * one warp's memory instruction is in flight, other ready warps may still
      * issue ALU/FP/control instructions; the per-warp scoreboard marks only
      * the owning warp not-ready. `false` restores the original blocking
      * memory state machine (no other warp issues until the access retires). */
    backgroundMemory: Boolean = true,
    /** G5.xd opt-in bounded weak-ordering/visibility slice
      * (`AURORA_WEAK_MEM=1`, separate profile/build directories). When false
      * (default) class-7 scoped memory opcodes still fault and every existing
      * fence/atomic/cycle/ABI contract is unchanged. When true the CU decodes
      * the class-7 scoped `LDG`/`STG`/`ATOM`/`RED`/`ATOMS` forms, buffers
      * relaxed 32-bit global stores in a bounded two-entry per-warp store
      * buffer, drains on release/fence/atomic/buffer-full/kernel-end, applies a
      * local L1D visibility invalidation on acquire operations/fences and uses
      * a local CTA fence ordering point versus the top-level GPU/SYS L2
      * drain/flush handshake. Atomics stay sequentially consistent at device
      * scope through the existing serialized L2/LSU RMW path. The slice is
      * bounded to a single CU, physical global addresses (`!useMmu`) and the
      * default serial 64 B L2 path; unsupported profiles/widths/orders/scopes
      * reject loudly. This is not a full production weak/TSO memory model. */
    weakMemory: Boolean = false,
    /** G7: number of hardware command-ring contexts in the command
      * processor. Each context owns its own base/size/head/tail, fence
      * sequence/ack, IRQ status/mask, fault and debug scratch; the scheduler
      * picks a runnable context at command boundaries. Must be a power of two
      * (the host/MCU context selectors are bit fields). Context 0 keeps the
      * pre-G7 single-ring register meaning. */
    cpContexts: Int = 4
) {
  require(numCU >= 1 && numCU <= 16, "numCU must be between 1 and 16")
  require(clusterCUs >= 1 && clusterCUs <= numCU, "clusterCUs must be between 1 and numCU")
  require(numCU % clusterCUs == 0, "numCU must be a multiple of clusterCUs")
  require(warpsPerCU > 0 && (warpsPerCU & (warpsPerCU - 1)) == 0, "warpsPerCU must be a power of two")
  require(lanes == 32 || lanes == 64, "lanes must be 32 or 64 (wave32 default or opt-in wave64)")
  require(gprs == 32 || gprs == 64 || gprs == 128,
    "gprs must be 32, 64 or 128 (32 default or opt-in 64/128-GPR physical RF)")
  require(uregs == 16 || uregs == 64 || uregs == 128,
    "uregs must be 16, 64 or 128 (16 default or opt-in 64+ uniform file)")
  require(lanes % sublanes == 0)
  require(smemBanks > 1 && (smemBanks & (smemBanks - 1)) == 0, "smemBanks must be a power of two >= 2")
  require((smemBytes / 4) % smemBanks == 0, "smemBanks must divide smemBytes/4")
  require(cpContexts > 0 && (cpContexts & (cpContexts - 1)) == 0,
    "cpContexts must be a power of two")
  require(lsuSlots >= 1 && lsuSlots <= 4 && (lsuSlots & (lsuSlots - 1)) == 0,
    "lsuSlots must be 1, 2 or 4")
  require(l1Ways == 1 || l1Ways == 2 || l1Ways == 4, "l1Ways must be 1, 2 or 4")
  require(l1MshrEntries >= 2 && l1MshrEntries <= 8,
    "l1MshrEntries must be between 2 and 8")
  require(l1LineBytes == 64 || l1LineBytes == 128,
    "l1LineBytes must be 64 or 128")
  require(l1Bytes % (l1LineBytes * l1Ways) == 0,
    "l1Bytes must divide into l1LineBytes x l1Ways")
  require(l1iWays == 1 || l1iWays == 2 || l1iWays == 4,
    "l1iWays must be 1, 2 or 4")
  require(l1iMshrEntries >= 2 && l1iMshrEntries <= 8,
    "l1iMshrEntries must be between 2 and 8")
  require(l1iBytes % (64 * l1iWays) == 0,
    "l1iBytes must divide into 64 B x l1iWays")
  require(l2Ways == 1 || l2Ways == 2 || l2Ways == 4, "l2Ways must be 1, 2 or 4")
  require(l2LineBytes == 64 || l2LineBytes == 128,
    "l2LineBytes must be 64 or 128")
  require(l2Bytes % (l2LineBytes * l2Ways) == 0,
    "l2Bytes must divide into l2LineBytes x l2Ways")
  require(l2MshrEntries >= 1 && l2MshrEntries <= 8,
    "l2MshrEntries must be between 1 and 8")
  require(!sharedMmu || useMmu, "sharedMmu requires useMmu=true")
  require(!mcuSharedMmu || sharedMmu,
    "mcuSharedMmu requires sharedMmu=true")
  require(!textureMmu || useMmu, "textureMmu requires useMmu=true")
  require(!textureMmu || !sharedL0i,
    "textureMmu does not support sharedL0i (separate opt-in fetch profile)")
  require(!atsPri || useMmu, "atsPri requires useMmu=true")
  require(!atsPri || sharedMmu,
    "atsPri requires sharedMmu=true (shared translation hierarchy)")
  require(!atsPri || tlbInvalidation,
    "atsPri requires tlbInvalidation=true (device-TLB invalidation queue)")
  require(!atsPri || !textureMmu,
    "atsPri is a separate opt-in profile; unsupported with textureMmu")
  require(!atsPri || !cohIo,
    "atsPri is a separate opt-in profile; unsupported with cohIo")
  require(!atsPri || !mcuSharedMmu,
    "atsPri is a separate opt-in profile; unsupported with mcuSharedMmu")
  require(!atsPri || !scalarExport,
    "atsPri is a separate opt-in profile; unsupported with scalarExport")
  require(!atsPri ||
    (l1LineBytes == 64 && l2LineBytes == 64 && !l2CompBacking &&
      !l2PolicySideband && rfBanks == 1 && operandCollectorEntries == 0 &&
      schedulers == 1 && tmuSlices == 1 && !schedulerSimd &&
      !uniformScheduler && !ropWide && !ropAtom),
    "atsPri is a separate opt-in profile; unsupported with 128 B L1D/L2, L2 extension, banked RF/collector, schedulers, TMU slices or wide/atomic ROP")
  require(!vaiommu || useMmu, "vaiommu requires useMmu=true")
  require(!vaiommu || sharedMmu,
    "vaiommu requires sharedMmu=true (shared translation hierarchy)")
  require(!vaiommu || tlbInvalidation,
    "vaiommu requires tlbInvalidation=true (device-TLB invalidation)")
  require(!vaiommu || atsPri,
    "vaiommu requires atsPri=true (ATS/PRI page-request/transport)")
  require(!vaiommu || !textureMmu,
    "vaiommu is a separate opt-in profile; unsupported with textureMmu")
  require(!vaiommu || !cohIo,
    "vaiommu is a separate opt-in profile; unsupported with cohIo")
  require(!vaiommu || !mcuSharedMmu,
    "vaiommu is a separate opt-in profile; unsupported with mcuSharedMmu")
  require(!vaiommu || !scalarExport,
    "vaiommu is a separate opt-in profile; unsupported with scalarExport")
  require(!vaiommu || (!ropWide && !ropAtom),
    "vaiommu is a separate opt-in profile; unsupported with wide/atomic ROP")
  require(sharedL1tWays == 1 || sharedL1tWays == 2 || sharedL1tWays == 4,
    "sharedL1tWays must be 1, 2 or 4")
  require(sharedL1tMshrEntries >= 2 && sharedL1tMshrEntries <= 8,
    "sharedL1tMshrEntries must be between 2 and 8")
  require(sharedL1tBytes % (64 * sharedL1tWays) == 0,
    "sharedL1tBytes must divide into 64 B x sharedL1tWays")
  require({
    val sets = sharedL1tBytes / (64 * sharedL1tWays)
    sets >= 1 && (sets & (sets - 1)) == 0
  }, "shared L1T set count must be a power of two")
  require(sharedL1tWays == 1 || sharedL1tWays == 2 || sharedL1tWays == 4,
    "sharedL1tWays must be 1, 2 or 4")
  require(!sharedL1t || numCU <= 16, "sharedL1t supports up to 16 CU requesters")
  require(sharedL0tWays == 1 || sharedL0tWays == 2 || sharedL0tWays == 4,
    "sharedL0tWays must be 1, 2 or 4")
  require(sharedL0tMshrEntries >= 2 && sharedL0tMshrEntries <= 8,
    "sharedL0tMshrEntries must be between 2 and 8")
  require(sharedL0tBytes > 0 && sharedL0tBytes % (64 * sharedL0tWays) == 0,
    "sharedL0tBytes must divide into 64 B x sharedL0tWays")
  require({
    val sets = sharedL0tBytes / (64 * sharedL0tWays)
    sets >= 1 && (sets & (sets - 1)) == 0
  }, "shared L0T set count must be a power of two")
  require(!sharedL0t || sharedL1t,
    "sharedL0t requires sharedL1t=true (bounded L0 over shared L1T hierarchy)")
  require(!sharedL0t || numCU <= 16, "sharedL0t supports up to 16 CU requester ports")
  require(sharedL0iWays == 1 || sharedL0iWays == 2 || sharedL0iWays == 4,
    "sharedL0iWays must be 1, 2 or 4")
  require(sharedL0iMshrEntries >= 2 && sharedL0iMshrEntries <= 8,
    "sharedL0iMshrEntries must be between 2 and 8")
  require(sharedL0iBytes > 0 && sharedL0iBytes % (64 * sharedL0iWays) == 0,
    "sharedL0iBytes must divide into 64 B x sharedL0iWays")
  require({
    val sets = sharedL0iBytes / (64 * sharedL0iWays)
    sets >= 1 && (sets & (sets - 1)) == 0
  }, "shared L0I set count must be a power of two")
  require(!sharedL0i || numCU <= 16, "sharedL0i supports up to 16 CU requester ports")
  require(!sharedL0i || !useMmu,
    "sharedL0i does not support useMmu=true (instruction-fetch translation is a separate path)")
  require(!sharedL0i || !sharedMmu,
    "sharedL0i does not support sharedMmu")
  require(!sharedHier || (sharedL1t && sharedL0t && sharedL0i),
    "sharedHier requires sharedL1t, sharedL0t and sharedL0i together")
  require(sharedHier || !sharedL0i || !sharedL1t,
    "sharedL0i is a separate opt-in profile; unsupported with sharedL1t/sharedL0t (use sharedHier)")
  require(!sharedHier || !sharedL0iHier,
    "sharedHier (combined shared texture/instruction hierarchy) and sharedL0iHier (private L1I over shared L0I) are separate opt-in profiles")
  require(!sharedL0i || (rfBanks == 1 && operandCollectorEntries == 0),
    "sharedL0i does not support banked RF or operand collector state")
  require(!sharedL0i || !scalarExport,
    "sharedL0i is a separate opt-in profile; unsupported with scalarExport")
  require(!sharedL0i || sharedHier ||
    (tmuSlices == 1 && !ropWide && !tlbInvalidation),
    "sharedL0i is a separate opt-in profile; unsupported with tmuSlices/ropWide/tlbInvalidation (use sharedHier)")
  require(!sharedL0i ||
    (l2LineBytes == 64 && !l2CompBacking && !l2PolicySideband &&
      l2Slices == 1 && !l2Pipe && !l2Banked && !l2Qos && !sectorFill && !memCtl),
    "sharedL0i requires the default 64 B serial L2 path (unsupported with L2 extension, pipe, slice, sectorFill or memCtl)")
  require(!sharedL0iHier || sharedL0i,
    "sharedL0iHier requires sharedL0i=true (private L1I over shared L0I hierarchy)")
  require(!sharedL0iHier || l1iWays == 2,
    "sharedL0iHier requires the 2-way private L1I implementation (l1iWays=2)")
  require(!sharedL0iHier || {
    val l1iSets = l1iBytes / (64 * l1iWays)
    l1iSets >= 2 && (l1iSets & (l1iSets - 1)) == 0
  }, "sharedL0iHier requires a power-of-two private L1I set count >= 2")
  require(!sharedL0iHier || (l1iMshrEntries >= 2 && l1iMshrEntries <= 8),
    "sharedL0iHier requires private L1I MSHR entries between 2 and 8")
  require(tmuSlices == 1 || tmuSlices == 2 || tmuSlices == 4,
    "tmuSlices must be 1, 2 or 4 (bounded four texture request contexts per CU)")
  require(physicalTmus == 1 || physicalTmus == 4,
    "physicalTmus must be 1 or 4 (bounded physical 4-TMU/SM replication)")
  require(physicalTmus == 1 ||
    (tmuSlices == 4 && (!sharedL0i || sharedHier) && !sharedL0iHier &&
      !textureMmu && !atsPri && !vaiommu && !memFabric && !weakMemory &&
      !scalarExport && !tlbInvalidation && !cohIo && !ropWide && !ropAtom &&
      schedulers == 1 && rfBanks == 1 && operandCollectorEntries == 0 &&
      !schedulerSimd && !uniformScheduler),
    "physicalTmus=4 requires tmuSlices=4 and is unsupported with " +
      "sharedL0i/sharedL0iHier/textureMmu/ATS/Vaiommu/memFabric/" +
      "weak/scalar/TLB/coherence/ROP/RF/scheduler profiles")
  require(physicalTmus == 1 || !sharedL1t || numCU * physicalTmus <= 16,
    "shared physical 4-TMU hierarchy supports up to 16 texture requester ports")
  require(l2Slices >= 1 && l2Slices <= 16 &&
    (l2Slices & (l2Slices - 1)) == 0,
    "l2Slices must be a power of two in 1..16")
  require(l2Bytes % l2Slices == 0, "l2Bytes must divide evenly across l2Slices")
  require((l2Bytes / l2Slices) % (l2LineBytes * l2Ways) == 0,
    "l2Bytes / l2Slices must divide into l2LineBytes x l2Ways sets")
  require(l2Slices == 1 || l2LineBytes == 64,
    "128 B L2 lines require l2Slices=1 (unsupported sliced 128 B mode)")
  require(!sectorFill || l2LineBytes == 64,
    "sectorFill requires l2LineBytes=64 (unsupported 128 B sector-fill mode)")
  require(l2LineBytes == 64 ||
    (useL2 && l2Slices == 1 && !l2Pipe && !l2Banked && !l2Qos &&
      !sectorFill && (!memCtl || memFabric)),
    "128 B L2 line mode is unsupported with slices/pipe/banked/QoS/sectorFill/memCtl")
  require(l1LineBytes == 64 ||
    (useL2 && l2Slices == 1 && !l2Pipe && !l2Banked && !l2Qos &&
      (!memCtl || memFabric)),
    "128 B L1D line mode requires the serial single-slice L2 path (unsupported with useL2=false/slices/pipe/banked/QoS/memCtl)")
  require(!(l1LineBytes == 128 && l2LineBytes == 128 && sectorFill),
    "128 B L1D line mode with 128 B L2 lines is unsupported with sectorFill")
  require(l2PolicySideband == false || useL2,
    "l2PolicySideband requires useL2=true")
  require(!l2CompBacking || useL2,
    "l2CompBacking requires useL2=true")
  require(!l2CompBacking ||
    (l2Slices == 1 && !l2Pipe && !l2Banked && !l2Qos && !sectorFill &&
      (!memCtl || memFabric)),
    "l2CompBacking is unsupported with slices/pipe/banked/QoS/sectorFill/memCtl")
  require(!memCtlMulti || memCtl,
    "memCtlMulti requires memCtl=true")
  require(!cohFabric || cohIo,
    "cohFabric requires cohIo=true (bounded coherent IO coordinator)")
  require(!shaderCachePolicy || l2PolicySideband,
    "shaderCachePolicy requires l2PolicySideband=true (policy sideband path)")
  require(!l1WriteBack || useL2,
    "l1WriteBack requires useL2=true (writeback traffic targets the shared L2)")
  require(!l2CompGeneral || l2CompBacking,
    "l2CompGeneral requires l2CompBacking=true")
  require(!shaderCachePolicy || (!sharedL1t && !sharedL0t && !sharedL0i),
    "shaderCachePolicy does not support shared L1T/L0T/L0I cache profiles")
  require(!memFabric ||
    (memCtl && memCtlMulti && cohIo && cohFabric && shaderCachePolicy &&
      l1WriteBack && l2PolicySideband && l2CompBacking && l2CompGeneral &&
      l1LineBytes == 128 && useL2),
    "memFabric requires memCtl+memCtlMulti+cohIo+cohFabric+shaderCachePolicy+l1WriteBack+l2PolicySideband+l2CompBacking+l2CompGeneral+l1LineBytes=128+useL2")
  require(!memFabric ||
    (!atsPri && !sharedL0i && !weakMemory && !scalarExport && !rfWave64 &&
      schedulers == 1 && tmuSlices == 1 && rfBanks == 1 &&
      operandCollectorEntries == 0 && l2Slices == 1 && !l2Pipe &&
      !l2Banked && !l2Qos && !sectorFill && !sharedL1t && !sharedL0t &&
      !textureMmu && !useMmu && !sharedMmu && numCU == 1 && clusterCUs == 1 &&
      warpsPerCU == 2 && lsuSlots == 2 && l2LineBytes == 64 &&
      !uniformScheduler && !schedulerSimd),
    "memFabric is a separate coarse opt-in profile; unsupported with ATS-PRI/sharedL0i/weakMemory/scalar/RF-wave64/schedulers/TMU-slices/L2-slices/pipe/banked/QoS/sectorFill/shared-TMU/MMU-or-other-CU-geometry/128B-L2")
  require(l2PipeDepth == 2 || l2PipeDepth == 4,
    "l2PipeDepth must be 2 or 4")
  require(!l2Banked || l2Pipe, "l2Banked requires l2Pipe=true")
  require(!l2Qos || l2Pipe, "l2Qos requires l2Pipe=true")
  require(rfBanks == 1 || rfBanks == 2 || rfBanks == 4 || rfBanks == 8,
    "rfBanks must be 1, 2, 4 or 8")
  require(operandCollectorEntries == 0 || operandCollectorEntries == 1 ||
    operandCollectorEntries == 2 || operandCollectorEntries == 4,
    "operandCollectorEntries must be 0, 1, 2 or 4")
  require(schedulers == 1 || schedulers == 2 || schedulers == 4,
    "schedulers must be 1, 2 or 4 (bounded multi-scheduler warp shell)")
  require(warpsPerCU >= schedulers && warpsPerCU % schedulers == 0,
    "warpsPerCU must be a multiple of schedulers (each scheduler owns resident warps)")
  require(schedulers == 1 || !scalarExport,
    "schedulers>1 does not support scalarExport (separate opt-in profiles)")
  require(rfWave64 == (lanes == 64),
    "rfWave64 selects 64-lane wave64 execution and requires lanes=64 (and vice versa)")
  require(gprs == 32 || rfBanks > 1,
    "64/128-GPR physical RF requires banked RF (rfBanks > 1)")
  require(!rfWave64 || ((gprs == 64 || gprs == 128) && rfBanks > 1),
    "rfWave64 requires gprs=64/128 and banked RF (rfBanks > 1)")
  require(gprs == 32 || !useMmu,
    "64/128-GPR/wave64 RF profile does not support useMmu (classic MMU fetch path is incompatible)")
  require(!rfWave64 || !useMMA,
    "rfWave64 does not support useMMA (32-lane MMA fragment unit is incompatible)")
  require(gprs < 128 || !useMMA,
    "128-GPR physical RF does not support useMMA (32-lane fragment unit is incompatible)")
  require(!schedulerSimd || (schedulers == 2 || schedulers == 4),
    "schedulerSimd requires schedulers=2 or 4 (physical SIMD issue slices)")
  require(!schedulerSimd || (warpsPerCU >= schedulers &&
    warpsPerCU % schedulers == 0),
    "schedulerSimd requires warpsPerCU to be a multiple of schedulers (>= one resident warp per physical slice)")
  require(!schedulerSimd || !useMmu,
    "schedulerSimd does not support useMmu (bounded physical-address profile)")
  require(!schedulerSimd || tmuSlices == 1,
    "schedulerSimd requires tmuSlices=1 (single shared texture requester port)")
  require(!uniformScheduler || !useMmu,
    "uniformScheduler does not support useMmu")
  require(!uniformScheduler || tmuSlices == 1,
    "uniformScheduler requires tmuSlices=1 (single shared texture requester port)")
  require(!uniformScheduler || !scalarExport,
    "uniformScheduler and legacy scalarExport are separate opt-in profiles")
  require(uregs == 16 || uniformScheduler,
    "64/128-entry uniform file requires uniformScheduler=true")
  require(!uniformScheduler || uregs >= 64,
    "uniformScheduler requires a 64/128-entry uniform file (uregs=64 or 128)")
  require(!uniformScheduler || schedulers == 1 || schedulerSimd,
    "uniformScheduler requires schedulers=1 or schedulerSimd for multiple scheduler contexts")
  require(!schedulerSimd || !weakMemory,
    "schedulerSimd is a separate profile; unsupported with weakMemory")
  require(!uniformScheduler || !weakMemory,
    "uniformScheduler is a separate profile; unsupported with weakMemory")
  require(operandCollectorEntries == 0 || rfBanks > 1,
    "operandCollectorEntries requires rfBanks > 1")
  require(operandCollectorEntries == 0 || !useMmu,
    "operandCollectorEntries does not support useMmu")
  require(!scalarExport || !useMmu,
    "scalarExport does not support useMmu")
  require(!scalarExport || (rfBanks == 1 && operandCollectorEntries == 0),
    "scalarExport does not support banked RF/operand-collector state")
  require(!weakMemory || (numCU == 1 && !useMmu && warpsPerCU == 4),
    "weakMemory requires the bounded single-CU four-warp physical-address slice (numCU=1, warpsPerCU=4, useMmu=false)")
  require(!weakMemory ||
    (useL2 && l2LineBytes == 64 && l2Slices == 1 && !l2Pipe && !l2Banked &&
      !l2Qos && !sectorFill && !memCtl && !l2CompBacking && !l2PolicySideband),
    "weakMemory requires the default serial 64 B L2 path")
  require(!weakMemory ||
    (!scalarExport && rfBanks == 1 && operandCollectorEntries == 0 &&
      schedulers == 1 && tmuSlices == 1 && !sharedL1t && !sharedL0t &&
      !sharedL0i && !textureMmu && !tlbInvalidation && !cohIo &&
      !ropWide && !ropAtom && !useMMA),
    "weakMemory is a separate opt-in profile; unsupported with scalar/RF/scheduler/TMU/MMA/MMU/coherence/ROP profiles")
  /** True for the opt-in A3.4b extended physical RF profile (64 GPRs/lane
    * and/or 64-lane wave64). Default builds return false and elaborate no
    * optional RF-wave evidence ports or 128-bit fetch state. */
  def rfExtended: Boolean = gprs > 32 || rfWave64
  /** A3.4c: combined scalar/uniform datapath is enabled by either profile. */
  def scalarOn: Boolean = scalarExport || uniformScheduler
  /** A3.4c: physical multi-scheduler SIMD or dedicated uniform wrapper. */
  def scaleOutWrapper: Boolean = schedulerSimd || uniformScheduler
  /** Number of shader clusters (`numCU / clusterCUs`). */
  def numClusters: Int = numCU / clusterCUs
  /** Shader-cluster id of a CU index. */
  def clusterOf(cu: Int): Int = cu / clusterCUs
  def lanesPerCycle: Int = sublanes
}

object AuroraConfig {
  val default: AuroraConfig = AuroraConfig()
}
