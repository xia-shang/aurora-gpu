# Aurora GPU — Memory Model
Status: this document separates **current RTL** (what the Chisel in
`hw/src/main/scala/aurora/` actually does) from the **target** v1 memory
model. Most of the target now exists: Sv39 translation, the coalescer and
32-bit atomics are implemented; the rows below mark what is still target.
Memory-model changes are architecture changes, so they must pass the gem5 gate
before RTL (`docs/07-roadmap.md` §7, `docs/10-gem5.md`).

**Verification status:** this is a description of the bring-up model, not a
proof of it. RTL `MEMBAR`/`FENCE` has a bounded CTA/GPU/SYS ordering path (G4.3
second increment, §3.4) and passes the RTL MP/SB fence gate. RTL atomics are
32-bit and the SoC bridge's RMW is best-effort.  **G5.xd** adds an opt-in
bounded scoped-ordering/visibility slice (`AuroraConfig.weakMemory`,
`AURORA_WEAK_MEM=1`, §3.4b): class-7 `LDG`/`STG`/`ATOM`/`RED`/`ATOMS` decode,
a bounded per-warp FIFO store buffer/visibility window for relaxed 32-bit
global stores, release drain, acquire local-L1D visibility invalidation, and a
local CTA fence ordering point distinct from the GPU/SYS top-level L2 flush +
L1D invalidate handshake.  Atomics stay sequentially consistent at device
scope.  The default build keeps its exact conservative behavior: class-7
scoped forms fault and every legal `MEMBAR` scope takes the GPU handshake.  The
AISA v2 scoped-memory *operations* are also implemented in the reference
assembler/emulator and the gem5 interpreter, and the G1.4 litmus corpus
(`tests/litmus/`) runs there, but both reference models are sequentially
consistent: they do not model weak visibility or TSO, so fences have no
observable ordering there.  The production memory model (full weak scoped
acquire/release, all-width atomics, I/O-coherent L2, MMU/IOMMU) is G4 in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan);
the litmus and full-system evidence required for it is in
[`14-verification-plan.md`](14-verification-plan.md) §3.2 and §5.

The AISA v2 ordering contract (`.cta`/`.gpu`/`.sys` scope inclusion,
acquire/release, scoped and all-width atomics, cache operators) is specified
in [`16-aisa-v2.md`](16-aisa-v2.md#5-addressing-and-memory-model).  The
scoped memory *instructions* are implemented in the reference emulator and
the gem5 interpreter (G1.4, [`16-aisa-v2.md`](16-aisa-v2.md) §9.6), but both
models are sequentially consistent; the weak visibility model and cache
operators remain G4.  The default RTL decodes the v1-class-3
`MEMBAR`/`FENCE` word and implements its CTA/GPU/SYS ordering; class-7 scoped
`LDG`/`STG`/`ATOM`/`RED`/`ATOMS` remain illegal in the default CU and are
decoded only by the bounded opt-in weak-memory profile (§3.4b).

> **Production note.** This is the **bring-up v1** memory model. It is not the
> final production choice: I/O-coherent L2 with a non-coherent L1, ECC, and a
> shared GPU MMU + RISC-V IOMMU are G4 requirements in
> [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) §3 D5/D6. The
> "no host cache coherence / no ECC" target below describes v1, not a permanent
> restriction.

> Note: an Sv39-compatible MMU/TLB/page walker lives in
> `hw/src/main/scala/aurora/MMU.scala`, is verified by `tests/mmu/` (Verilator
> + a Python reference model), and is now integrated on the SIMT global data
> path whenever `AuroraConfig.useMmu=true` (the RV32I SoC build). Global
> `LDG`/`STG` are translated before the L1D request; instruction fetch is
> translated before the L1I request when translation is enabled (G4.4b,
> 32-bit code VA); shared (`LDS`/`STS`) and constant (`LDC`) accesses stay
> physical. The G4.4 first increment adds 9-bit ASIDs, global entries,
> flush-by-ASID shootdown, U/S + SUM/MXR enforcement and the
> fault-and-software-manage A/D policy; the fetch slice shares the per-CU MMU
> through a single-outstanding arbiter, keeps `pc` virtual and indexes/tags
> the L1I by translated PA. See `docs/mmu-integration.md` for the page-table
> ABI, the CSR window and the remaining phase-2 items.
>
> The **G4.5 first increment** adds a per-PASID device IOMMU
> (`DeviceIommu.scala`) on the GPU MCU aperture. It reuses the MMU walker/TLB
> with a synthetic Sv39 `satp` per PASID, an 8-entry PASID table, an IOTLB
> flush-by-PASID, and a sticky fault record.
>
> **A1a CP-side unified virtual memory** (`docs/22-modern-gpu-architecture.md`)
> adds per-context Sv39 translation to the command processor itself:
> `CommandProcessor` instantiates the shared walker/TLB/PWC as `CpVMU` and
> translates ring header fetches, descriptor reads and `TIMESTAMP` writes
> when the active context has `ptEnable=1`; its PTE line reads use a dedicated
> `mmuMem` master that joins the same merged arbiter and shared L2. Context 0
> keeps the legacy `ptEnable=0` physical path. **A5b/A5c** bounded COPY/FILL
> commands use the same CP memory master and translate descriptor/list-entry
> reads (`0x4a`) and each source/destination line through the active context's
> CP-VM when `ptEnable=1` (`0x5a`/`0x5b` faults), including every entry of a
> scatter-gather list, while `ptEnable=0` stays physical. The rasterizer/
> ROP, scanout and the A5d/A5d.3 independent async DMA master remain physical (A5d
> rejects translation requests loudly with `0x5d`); there is still no shared
> GPU MMU/TLB hierarchy, ATS/PRI or two-stage translation
> (`docs/mmu-integration.md` §3.7, `docs/cp-abi.md` §1.2.1/§9.7/§9.11).
> **A1d** adds an opt-in shared GPU MMU/TLB
> hierarchy (`AuroraConfig.sharedMmu`/`AURORA_SHARED_MMU=1`) with one
> ASID/VMID-tagged TLB/PWC/walker for CP and CU engines and cross-engine
> flush-all/by-ASID/by-VMID draining shootdown; the default build stays
> per-engine and cycle-identical (`docs/mmu-integration.md` §8).
>
> **G4.4 bounded two-stage slice** adds an opt-in `TwoStageMmu` on the
> graphics memory translator path (`GfxMemTranslator`, per-engine builds):
> stage 1 maps VA->GPA and stage 2 maps GPA->HPA through separate Sv39
> walkers/TLB/PWC, with stage-attributed faults and host capability/control/
> fault/counter evidence in `TS_MMU_*` (`0x1d80..0x1def`). Stage 2 is off at
> reset; the default single-stage path remains a combinational pass-through
> with unchanged cycle contracts (`docs/mmu-integration.md` §9). The
> **G4.4.3 nested continuation** (`TS_MMU_CTL` bit1) translates every
> stage-1 PTE fetch GPA through stage 2 before reading the PTE line, reusing
> stage-2 TLB/PWC/permission/epoch rules and attributing PTE-fetch faults to
> stage 2; nested without stage 2 is rejected loudly with code 12. ATS/PRI
> and two-stage on CP/CU/MCU remain open.
>
> **G4.4 bounded invalidation protocol continuation** adds opt-in
> `TlbInvalidation` (`AuroraConfig.tlbInvalidation`/`AURORA_TLB_INV=1`) with a
> four-entry FIFO and host window `DTLB_*` (`0x2100..0x215f`): global, VMID,
> ASID(PASID) and bounded VA-range scopes, doorbell/descriptor validation,
> deterministic completion/epoch/stale-epoch suppression, drain deferral,
> timeout/retry and terminal fault evidence, completion/fault IRQ mask/W1C,
> and acknowledgement from the existing CP/CU/graphics/shared-MMU and device
> IOMMU flush paths (`SharedMmu` gained exact VA-range TLB span matching and
> conservative PWC drop). The default build and reset state remain
> pass-through/cycle-identical; details and limits are in
> `docs/mmu-integration.md` §10.

> **G4.4.4a bounded coherent I/O invalidation and fence broadcast** adds
> opt-in `CohIoCoordinator` (`AuroraConfig.cohIo`/`AURORA_COH_IO=1`) with host
> window `COH_IO_*` (`0x25a0..0x25ff`): an explicit coherence-domain
> command/epoch descriptor, four-entry FIFO, per-domain stale-epoch
> suppression, fixed-order CP -> CU group -> MCU -> DMA broadcast with
> ordered acknowledgements, optional L2 writeback flush before participant
> invalidations for FLUSH/FENCE, fence sequence publication, timeout/retry and
> precise fault/master/domain/attempt evidence, completion/fault IRQ mask/W1C
> and per-master ack counters. The default build and opt-in reset state emit
> no traffic and preserve every cycle and block ABI contract; details and
> limits are in `docs/mmu-integration.md` §11.

> **G4.4.4b bounded MCU aperture/device-IOMMU shared-MMU unification** adds
> opt-in `AuroraConfig.mcuSharedMmu`/`AURORA_MCU_SHARED_MMU=1` (requires
> `sharedMmu=true`, no new MMIO window): the MCU aperture can select the
> shared GPU MMU/TLB/PWC service at runtime with `IOMMU_CTL` bit1, carrying
> ASID=PASID, an explicit 8-bit VMID (`IOMMU_PASID[10:3]`), MCU context and
> engine=3; device permission policy (SUM=1/MXR=1), table-reload/IOMMU
> flush coordination with CP/CU/graphics, context/root changes and precise
> shared fault attribution (`SH_MMU_FAULT_MCU` at `0x18e8`) are included.
> Unsupported control modes (code 10), 40-bit aperture overflow (code 11) and
> non-canonical bit-39 IOVAs (code 1) fault loudly; the legacy private device
> IOMMU path, disabled bypass and all default contracts remain unchanged.
> Details and limits (no ATS/PRI/scanout/48-bit VA) are in
> `docs/mmu-integration.md` §12.

> **G4.4.4c bounded ATS/PRI page-request and invalidation service** adds
> opt-in `AuroraConfig.atsPri`/`AURORA_ATS_PRI=1` (separate profile requiring
> `sharedMmu` and `tlbInvalidation`) with host window `ATSPRI_*`
> (`0x28c4..0x28ff`, 15 words): a four-entry FIFO of PRG page-request and
> PRGI page-request-group invalidation descriptors with ASID/VMID/VA/
> permission/access/form/scope validation, ordered PRG responses, explicit
> backpressure/capacity and peak occupancy, timeout/retry/terminal-fault and
> stale-epoch evidence, completion/fault IRQ mask/W1C, and PRGI invalidation
> broadcasts coordinated with the SharedMmu, TlbInvalidation, CP/CU/graphics
> and device-IOMMU flush paths (serialized with TlbInvalidation start
> priority). Default builds instantiate nothing, read the window zero and
> preserve every cycle/ABI contract; details and honest limits (no PCIe TLPs,
> real host IOMMU, 48-bit VA or scanout translation) are in
> `docs/mmu-integration.md` §14.

## 1. Status
| Area | Current RTL (this revision) | Target |
|---|---|---|
| Translation | Sv39 on global LSU accesses and instruction fetch when `useMmu=true` and `MMU_ENABLE=1`; **A1a** per-context Sv39 on CP ring/descriptor/TIMESTAMP when `CP_CTX_PT_ENABLE=1` with `ptEnable=0` physical bypass; **A5b/A5c** CP COPY/FILL descriptor/list-entry and line translation through the same CP-VM record with `0x4a`/`0x5a`/`0x5b` faults; shared/constant physical; code VA is 32-bit | 48-bit VA container, 40-bit PA |
| MMU / TLB | Per-CU 32-entry fully associative TLB + 8-entry page-walk cache + walker on a separate CU master, one MMU port shared by LSU/fetch through a round-robin arbiter; 9-bit ASID and global (`G`) tags, flush-by-ASID shootdown, U/S + SUM/MXR enforcement (G4.4 first increment + G4.4b fetch). **A1a** adds a private CP-VM 32-entry TLB + 8-entry PWC/walker with PTE reads on the shared L2 (`CP_VM_*` window `0x1600..0x1633`). **A1d** opt-in (`sharedMmu=true`) replaces the per-engine units with one shared 64-entry TLB / 16-entry PWC / walker service shared by CP and all CUs, tagged by ASID(PASID)+VMID and provenance context/engine, with drain-and-broadcast flush-all/by-ASID/by-VMID (`SH_MMU_*` window `0x1880..0x18eb`, including `SH_MMU_FAULT_MCU` for the opt-in MCU shared path); **G4.4.4b** opt-in `mcuSharedMmu` adds an MCU engine port (ASID=PASID, VMID/context tags, engine=3). **G4.4 two-stage slice** adds opt-in `TwoStageMmu` on the per-engine graphics translator: stage-1 VA->GPA and stage-2 GPA->HPA with separate walkers/TLB/PWC, stage-attributed faults (codes 0..8 + 10 config/11 range), flush-all/by-ASID/stage-2-only, and `TS_MMU_*` host window `0x1d80..0x1def`. **G4.4.3 nested continuation** adds opt-in (`TS_MMU_CTL` bit1) stage-1 PTE GPA->HPA fetches through the stage-2 walker/TLB/PWC with stage-attributed PTE-fetch faults and code 12 nested-without-stage-2 rejection. **G4.4 continuation** adds opt-in `TlbInvalidation` (`DTLB_*` `0x2100..0x215f`): four-entry global/VMID/ASID/VA-range queue, timeout/retry/stale-epoch/IRQ/completion evidence, exact shared VA-range TLB span matching, conservative PWC drop and device-IOMMU flush ack. **G4.4.4c** opt-in `AtsPri` (`ATSPRI_*` `0x28c4..0x28ff`) adds a four-entry PRG/PRGI page-request/invalidation queue with ASID/VMID/VA/permission/access/form validation, ordered responses, backpressure/timeout/retry/stale/IRQ evidence and serialized flush coordination with `SharedMmu`/`TlbInvalidation`/CP/CU/graphics/device-IOMMU (bounded local service; no PCIe TLPs). Remaining: PCIe-class page-request transport/real host IOMMU, two-stage on every engine, hardware A/D; default fast build stays per-engine/cycle-identical |
| Device IOMMU | `DeviceIommu` on the MCU 256 MiB aperture: 8 PASIDs, 64-byte memory PASID table, Sv39 through the same walker/TLB, exact-IOVA faults (code 9 for a missing context), flush-all and flush-by-PASID. The MCU aperture is translated once firmware enables it; **G4.4.4b** opt-in (`AURORA_MCU_SHARED_MMU=1`) allows `IOMMU_CTL` bit1 shared-MMU mode using the top-level hierarchy with explicit ASID/VMID tags, coordinated flush/root-reload invalidation and engine=3 fault attribution (`SH_MMU_FAULT_MCU`), while the default legacy private path and bypass stay unchanged; unsupported modes/widths fault codes 10/11/1. **A1a** gives the CP its own per-context translation unit (§3.7 of `docs/mmu-integration.md`) and **A5b/A5c** COPY/FILL uses it for descriptor/list-entry reads and source/destination lines, while rasterizer/ROP and a future independent DMA/copy master remain physical. G4.5 first increment + G4.4.4b opt-in | Shared system MMU for every GPU engine, ATS/PRI, remote device-TLB shootdown, nested two-stage across engines (bounded graphics-path two-stage slice landed) |
| MMU bypass | `MMU_ENABLE=0` gives `PA = VA[39:0]`; `useMmu=false` builds no MMU | `MMU_ENABLE=0` plus per-dispatch bypass |
| L1D | **G3.5 v2 first increment + G3.5d opt-in sector fills + G4.2g.4 opt-in 128 B lines:** 32 KiB **2-way set-associative**, 64 B lines with two 32 B sector-valid bits by default, exact LRU, four MSHR fill entries (same-line merge + hit-under-miss), 512-bit port, write-through/no-write-allocate, request queue that accepts work during a fill (`AuroraConfig.l1Ways/l1MshrEntries`). `AuroraConfig.sectorFill` (`AURORA_SECTOR_FILL=1`, default false) adds bounded sector-granular fill MSHRs, request/response sector masks, in-place sector upgrades, per-sector poisoning and late-sector replay. `AuroraConfig.l1LineBytes=128` (`AURORA_L1_LINE=128`, default 64) layers 128 B lines / four 32 B sectors over the same 64 B beat ABI: two ordered low-then-high beats per fill, per-sector clean-valid/MSHR merge/upgrade, hit-under-miss, request-queue backpressure, flush poisoning, and coherent coexistence with sector-fill (64 B L2) or L2 128 B lines; unsupported L2 slices/pipe/banked/QoS/memCtl (and 128 B L2 + sectorFill) reject loudly | 32–64 KiB, write-back L1D option, tag/data banking, prefetch |
| L1I | **G3.5 v2 first increment:** per-CU 32 KiB **2-way set-associative**, 64 B lines (256 sets), exact LRU, four MSHR fill entries with same-line merge and hit-under-miss, a request queue that accepts a fetch during a fill, and PA indexing/tagging (`AuroraConfig.l1iBytes/l1iWays/l1iMshrEntries`). Replies return in request order (`ICacheResp` has no id); the external fill stream stays single-outstanding. A flush drops resident lines and poisons in-flight fills: pre-flush fetches still complete but their lines are not installed. The 64 B line keeps the one-512-bit-transaction L1/L2 ABI | 64+ KiB, 128 B lines, L1I prefetch, a shared L1T for instructions and textures |

| L2 | `L2` in `L2.scala`, **instantiated in `AuroraTop`** between the merged CU/MMU/CP/MCU/rasterizer/ROP master stream and the external memory port. G4.2: shared 256 KiB, 64 B lines, **4-way set-associative** (`AuroraConfig.l2Ways`, 1/2/4; 1024 sets at 4-way), exact age-LRU, **4 MSHR fill entries** with merging and hit-under-miss, write-back, allocate-on-read, write-through on a store miss, flush/invalidate, and cycle/MSHR/eviction counters. G4.2b adds two 32-byte sectors per line with per-sector valid/dirty and **SECDED ECC per 32-bit word** (39,32) with corrected/uncorrected counters and host fault injection, plus **zero/constant sector compression** (a 2-bit tag per sector and one 32-bit value; a compressed sector has no data codewords). G4.2c adds opt-in **1/2/4/8/16 hashed slices** (`AuroraConfig.l2Slices`, default 1; `AURORA_L2_SLICES=2|4|8|16`) with independent per-slice tag/data/MSHR/compression/ECC state and per-slice counters, behind the same external ABI; the pipelined wrapper uses a 16-entry 4-bit external-id table so up to 16 slice transactions overlap. A3b adds opt-in **banked slice storage** (`AURORA_L2_BANKED=1`, requires `l2Pipe`: even/odd set banks with independent `L2StateArray`/data/compression ports and fill-vs-slot overlap) and an opt-in **external-port FR-FCFS-like scheduler** (`AURORA_L2_QOS=1` or `L2_QOS_CTL.bit0`: 1 KiB row, priority atomic > read > write, wait-age, round-robin tie-break). **G4.2f** adds **ECC scrub-on-read** (corrected read repairs raw codewords and queues one bounded full-line scrub writeback, with sticky fault/counters and host enable/inject/clear in `0x1980..0x19af`) and **bounded global cache-policy hints** (`L2_POLICY_CTL`, reset default 0 = existing write-back/allocate-on-read; 1 = streaming/evict-first; 2 = no-allocate/write-through; value 3 and reserved bits rejected loudly with sticky fault/count/last-value evidence). **G4.2g** adds an opt-in **bounded external memory controller** (`AuroraConfig.memCtl` / `AURORA_MEMCTL=1`, default false) between the L2 external port (or the pre-L2 bypass stream) and `io.mem`, with deterministic open-row bank timing, refresh and aging/priority arbitration and a disjoint host window (`MEMCTL_*` at `0x19b0..0x19ff`). On the default controller the 64 B line ABI is unchanged and controller 128 B line mode/reserved control encodings are rejected loudly; **G4.2g.2** adds an opt-in L2-internal 128 B line mode over two 64 B external beats (four 32 B sectors, coherent ECC/compression/atomic/coherence; slices/pipe/banked/QoS/sector-fill/memCtl combinations rejected loudly), an 8-entry compressed backing sidecar (`CompressedBacking`, zero/constant write absorption/read elision/expand/drain) and per-request `AuroraMemReq.cachePolicy` sideband (inherit/default/evict-first/no-allocate; reserved values loud fault), with `L2X_*` `0x2420..0x247f` evidence; **G4.2g.3** adds opt-in bounded request cache-policy hint emission from the CP COPY/FILL line adapter and the asynchronous DMA COPY/FILL data-line engine through that sideband, selected per-direction in the disjoint `MEMHINT_*` `0x28a0..0x28c3` window (default builds read zero/ignore writes, all control/ring/descriptor/page-walk/CQ traffic stays 0, shader/compiler instruction emission remains open). `AuroraConfig.useL2=false` builds the pre-G4 bypass; `L2_CTL` toggles it at run time (`--l2 0/1`); `AURORA_L2_WAYS=1` builds the direct-mapped A/B model. The per-set `{tag,sector-valid,sector-dirty,sector-comp-tag,age}` replacement state is the external `L2StateArray` macro (`L2Array.scala`; simulation model `hw/rtl/l2_state_array.sv`, docs/20 §4.3) | G4.2 remainder: 128 B lines/write-back sectors, framebuffer/DCC and lossy compression, a full multi-bank/refresh DRAM protocol with per-request outstanding reordering, shader/compiler in-instruction policy sideband |
| Register file / operand read path | Default: 32 GPRs/lane × 2 warps with the legacy monolithic operand-read path (`rfBanks=1`, `operandCollectorEntries=0`, `scalarExport=false`, `uniformScheduler=false`, `schedulerSimd=false`); every checked-in cycle contract is unchanged. Opt-in G3.2/G3.1b (`rfBanks=2|4|8`, `operandCollectorEntries=0|1|2|4`; collector requires banks>1 and is rejected with `useMmu`) adds index-banked vector GPR reads (one role per bank per cycle), separate uniform/R0 role reads, a bounded collector that prefetches a ready non-executing warp during another warp's execute cycle and replays same-bank roles over later cycles, and banked even/odd write ports that commit 64-bit pair results in one cycle instead of `sAluHi`. Opt-in A3.4b/A3.4c (`gprs=64|128`, `rfWave64=false|true`, `lanes=32|64`, banked RF; `AURORA_RF_GPRS=64|128`, `AURORA_RF_WAVE64=1`, rejected with `useMmu`/`useMMA` (wave64/128)/`scalarExport`) adds 64 or 128 physical GPRs per lane, 128-bit v2-L fetch/decode for `R0..R127` (8-bit fields; `V0..V15` for 64 GPRs, `V0..V31` for 128), v2-L scalar/vector **and memory (`VLD.128`/`VST.128`)** execution plus an opt-in v2-L UNIFORM class (`UMOV/UADD/USUB/UAND/UOR/UXOR/USHL/USHR/USAR/UCOPY`), 64-lane wave64 masks/metadata/barriers, 6/7-bit banked collector roles and deterministic per-bank four-word vector write-port commits. Opt-in A3.4c `schedulerSimd=true` (`AURORA_SCHED_SIMD=1`, `schedulers=2|4`, `warpsPerCU` a positive multiple of `schedulers`; warps interleaved `slice = warp % schedulers`) elaborates one physical `SIMTCore` execution slice per scheduler (per-slice fetch/decode/issue/local warp scheduler/scoreboard/RF/collector/SIMD), with a top-level wrapper arbitrating shared I-cache/D-cache/LDS/TEX ports (round-robin owner queues), broadcasting launches, coordinating cross-slice barriers and propagating global fault abort; no new MMIO window. Opt-in A3.4c `uniformScheduler=true` (`AURORA_UNIFORM_SCHED=1`, `uregs=64|128`, separate from legacy `scalarExport`) adds a shared per-CU `UniformScheduler` (one dedicated scalar/uniform port, RR/GTO across requesting slices, per-request conflict tracking, 64/128-entry per-warp uniform file addressed by UR0..UR127, export-bus handshake with hold/disabled fault-8/malformed fault-1 rules) and may combine with banked RF/collector, wave64 and `schedulerSimd`. Legacy A3.2 `scalarExport=true` (`AURORA_SCALAR_EXPORT=1`, rejected with `useMmu` or banked RF/collector) retains its bounded local scalar ALU executing eight class-4 uniform ops once per warp and 16-record ordered export bus. Evidence stays inside existing `RF_*` `0x20a0..0x20d4` (`RF_CFG` bits 9/10) and `SCALAR_*` `0x2480..0x24dc`, plus opt-in top debug ports / `register_file`, `scheduler_shell` and `scale_out` perf JSON objects; no new MMIO window. Independent models live in `tests/rf/rfwave_model.py` and `tests/scaleout_model.py`. | full production 256 KiB/SM banked RF timing/area, v2-L texture/MMA/compiler lowering, full independent scalar scheduler across cells, 64-bit ballot/lanemask destinations, full-system 128-GPR wave64 build, multi-slice/wave64 checkpoint layout, four physical SIMD32 datapaths claim beyond the bounded `schedulerSimd` slice wrapper |
| Coalescing | Conservative 32-lane coalescer in the SIMT global LSU: 4-byte, naturally aligned 8-byte and naturally 16-byte-aligned 128-bit lanes grouped by 64-byte line, line-mode L1D reads/stores, per-lane fallback (`AuroraConfig.coalesce`, `COALESCE_CTL`) | Full coalescer with same-word store ordering and sub-word lanes |
| Atomics / fences | 32-bit `ATOM`/`RED` (global) and `ATOMS` (shared) with all selectors, plus all-selector 64-bit global `ATOM`/`RED` and shared `ATOMS` (`ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS`; `.S64` signed MIN/MAX via the memory `S` bit, `.U64` unsigned; atomic little-endian word-pair RMW) in the standalone Verilator system; 16-bit/16-byte atomics and malformed 64-bit pairs/modifiers fault code 1, misalignment code 2; SoC/AXI is best-effort RMW (64-bit bridge path included); `MEMBAR`/`FENCE` is a bounded CTA/GPU/SYS ordering operation (G4.3, §3.4): default profile CTA drains the per-CU LSU/TEX + scoreboard and conservatively takes the GPU handshake, GPU/SYS drain/write back the L2 to the GPU point of coherence and invalidate every L1D; SYS == GPU in this single-device domain; scope 3 and reserved fields fault. **G5.xd** opt-in `AURORA_WEAK_MEM=1` (§3.4b) decodes class-7 scoped `LDG`/`STG` (32-bit) and `ATOM`/`RED`/`ATOMS` (32/64-bit), adds a bounded two-entry per-warp FIFO store buffer + visibility window with release drain/acquire L1D invalidate and real per-order fence bits/local CTA vs top-level GPU/SYS fence points; atomics remain device-scope SC; default profile unchanged | Full production weak/TSO visibility, non-multi-copy-atomic IRIW behavior, scoped 64-bit load/store and sub-word/128-bit atomics, cache operators and per-line coherence protocol |
| Host coherence | G4.3 coherent host-write aperture: an out-of-band host store to device memory writes back a dirty L2 copy, invalidates the matching line, and holds off device requests until the store commits; the explicit `L2_CTL` flush/invalidate path remains as a fallback. **G4.4.4a** adds the opt-in `CohIoCoordinator` (`AURORA_COH_IO=1`, `COH_IO_*` `0x25a0..0x25ff`) for explicit domain/epoch INVALIDATE/FLUSH/FENCE broadcasts with ordered CP/CU/MCU/DMA acks and L2 writeback before local invalidation; default builds read zero and add no traffic | I/O-coherent L2 over a coherent SoC fabric (ACE-Lite/CHI-class or native); CPU-cache coherence |

## 2. Address spaces
AISA addresses in register pairs are 64-bit containers. Aurora defines a
**48-bit VA container** and a **40-bit PA**; `AuroraMemPort` is
`addrBits = 40` (`Config.scala`). MMIO is a separate BAR space.

The page table is Sv39-style: 512-entry tables, 8-byte PTEs, 9+9+9+12 = 39
translated bits. That is narrower than the 48-bit container, so:

- `VA[47:39]` must replicate `VA[38]` (canonical), and bits `63:48` must do the
  same when a full 64-bit pointer is used; otherwise page fault;
- a future 4-level (`9+9+9+9+12`) format is the route to full 48-bit
  translation and is **not** in v1.

This resolves the shorthand "48-bit VA, three levels": the pointer container
is 48 bits; v1 translates 39.

### 2.1 Page tables and TLB
| Property | v1 value |
|---|---|
| Pages | 4 KiB leaf at level 0; 2 MiB leaf at level 1 |
| 1 GiB leaf | Supported at level 2; `pte[27:10]` must be zero (misaligned superpage otherwise) |
| PTE | 64-bit with `V R W X U G A D RSW PPN[39:12]`, page-aligned root |
| `satp`-equivalent | Sv39 `satp`: MODE, 9-bit ASID (`satp[59:44]`) and root PPN (`MMU_SATP_LO/HI`) |
| TLB | Per-CU 32 entries, **fully associative**, 4 KiB/2 MiB/1 GiB, tagged by ASID and global; caches `U`, `R/W/X`, `A/D` |
| Page-walk cache | Target: shared 64 entries keyed by `(root, VPN[2:1])`; current RTL: per-CU 8-entry fully associative cache keyed by `(ASID, PTE PA)`, global PTEs match every ASID |
| Shootdown | `MMU_FLUSH` clears every entry; `MMU_FLUSH_ASID` clears the non-global entries of one ASID (global entries stay). A1a adds `CP_VM_FLUSH`/`CP_VM_FLUSH_ASID` for the CP-VM unit and routes the legacy `MMU_FLUSH*` pulses to it too; the CP scheduler's ASID→satp shadow automatically pulses flush-by-ASID on a same-ASID root change. Flush epoch stops an in-flight walk refilling. **A4a/A1e** routes the same flush controls to the graphics translator (and its own TLB/PWC) and adds `GFX_VM_FAULT_CLEAR`. **A1d** shared mode funnels all shootdowns (including `SH_MMU_FLUSH_ALL/ASID/VMID`) into the central service: new requests pause, the accepted request is drained, matching TLB/PWC entries are invalidated across CP, all CUs and graphics, and applied pulses flush CU L1I/fault state; counters expose shootdowns/invalidated/drain cycles. **G4.4** adds `TS_MMU_FLUSH`/`TS_MMU_FLUSH_ASID` for the graphics two-stage unit's both-stage flush and stage-2-only flush internally; **G4.4.3** keeps both-stage flush/epoch protection for nested stage-1 PTE fetches (an in-flight pre-flush nested walk cannot refill stale stage-1/stage-2 entries). **G4.4 continuation** adds opt-in `TlbInvalidation` (`DTLB_*` window `0x2100..0x215f`): bounded four-entry invalidation queue, global/VMID/ASID/VA-range scopes, completion/timeout/retry/stale-epoch/IRQ evidence, wired into CP/CU/graphics/shared-MMU/device-IOMMU flushes; `SharedMmu` adds exact VA-range TLB overlap matching with conservative matching-ASID/VMID PWC drop. Per-engine CP/CU/graphics MMUs map VMID/VA-range conservatively (flush-all/flush-by-ASID); no PCIe/page-request transport. **G4.4.4b** opt-in MCU shared mode (requires `sharedMmu`) routes MCU table-reload/IOMMU flushes through the same central drain/invalidate controller and lets CP/CU/graphics flush pulses drop MCU cached entries. |

The walker checks `V`, `R/W/X`, privilege (`U`), `SUM`/`MXR`, and `A/D`;
`W=1,R=0` is reserved. U-mode may only use U pages; S-mode may only execute S
pages and may load/store U pages only with `sstatus.SUM=1`; `MXR=1` lets a
load read an X-only page. Privilege mismatches are detailed MMU fault 8
(`FAULT_PRIVILEGE`); R/W/X mismatches are 3 and A/D is 7. `A`/`D` follow the
implemented **fault-and-software-manage** policy: hardware checks but never
writes a PTE; software sets the bit, shoots the ASID down and retries. Faults
set `STATUS.fault` with ISA fault code 3. On a TLB miss the warp stalls while
other warps continue. `MMU_ENABLE=0` is the current bypass mode.

## 3. Caches and coherence
v1 is a **single-GPU, single-device** coherence domain. There is no host cache
coherence: the driver uses uncached/write-combined mappings plus explicit
fences/cache maintenance.

The L1 stays **write-through, no write-allocate**; the integrated L2 is
**write-back** and is the GPU point of coherence for the devices behind it.
The Verilator host and the RV32I SoC CPU write device memory out of band, so
both drive the G4.3 coherent host-write aperture: around each host store the
L2 drains, writes back a dirty copy of the line, invalidates it, and keeps
device requests out until the store commits (§3.3 below; `sim/main.cpp`
`--host-coh 0` keeps the old flush/invalidate sequence as a diagnostic
fallback). Ring publishers can therefore append to an already-fetched line
without maintenance; see [`cp-abi.md` §9.2](cp-abi.md#92-caveats). SECDED ECC
per 32-bit word and 32-byte sectors are in this slice (§3); the fabric-level
coherent protocol (CPU caches, peer devices, ACE-Lite/CHI-class) is still
G4.3 work. Ordering
rules: a lane observes its own accesses in program order;
`MEMBAR.CTA` orders within a workgroup by draining the issuing warp's prior
memory operations through the default single-outstanding LSU/TEX path and the
shared memory port, or, in the opt-in A3b fabric build
(`AuroraConfig.l2Pipe`, `AURORA_L2_PIPE=1`), a bounded multi-outstanding path
through the per-CU LSU/L1D, the memory arbiter and the pipelined L2 external
port (§3.2a); `MEMBAR.GPU` is release/acquire at device scope and additionally
drains/writes back the L2 to the GPU point of coherence and invalidates the
non-coherent L1Ds (the flush waits for every in-flight pipelined transaction);
`ATOM`/`ATOMS` are sequentially consistent at device scope and `RED` matches
them; a CP `FENCE` is an implicit `MEMBAR.GPU` before `FENCE_ACK`; a command
boundary and doorbell are CP ordering boundaries. The exact fence guarantee and
its remaining weak-model gap are in §3.4.

Current RTL: L1D is a 32 KiB, 2-way set-associative cache with 64-byte lines
and two 32-byte sector-valid bits per way (§3.5). It keeps the 512-bit
(64-byte) transfer ABI, is write-through/no-write-allocate, and has four MSHR
fill entries with same-line merging and hit-under-miss. A store hit invalidates
and sends the strobed write to the memory port; a store miss goes straight to
the port. All device masters (CU L1 data/instruction, MMU page-walk ports, CP data,
CP-VM page-walk `mmuMem`, MCU, the graphics translator's walker `mmuMem`, and
the rasterizer/ROP/assembler masters through `GfxMemTranslator`) are merged
into one round-robin arbiter and then the
shared `L2`; `io.mem2` is retained for interface compatibility but is tied off.
The L2 is one shared **256 KiB, 4-way set-associative** array of 64-byte lines
by default (opt-in serial 128 B lines over two 64 B beats, §3 below)
(1024 sets; `l2Ways=1/2/4` is a build-time choice). `AuroraConfig.l2Slices`
(default 1) optionally splits it into **1, 2, 4, 8 or 16 hashed slices**: slice `s`
owns the lines whose low line-index bits equal `s`, the per-slice set index uses
the next bits, and the tag keeps all higher bits. Capacity, line count and
4-way associativity are unchanged; each slice owns its tag/data/MSHR/
compression/ECC state and reconstructs full addresses from its own tag and
slice id. Replacement is exact age-based LRU; invalid ways are preferred, and a
way reserved by an in-flight fill is never chosen as a second victim. A read
miss chooses a victim (writing back a dirty one first), allocates an MSHR entry
and issues one line fill; a write hit merges the request's byte strobes and
leaves the line dirty; a store miss is write-through without allocation. An
atomic is an uncached RMW: a matching dirty line is written back and
invalidated before the RMW reaches the backing store. The host-visible
boundaries (grid completion, rasterizer done, ROP done, CP fence) release only
after the L2 has flushed its dirty lines, so a host read of the backing store
observes the architectural result.

Host *stores* into device memory are coherent as of G4.3 (§3.3): an
out-of-band host writer (the RV32I SoC CPU or the Verilator backing-store
owner) announces the store on a coherent host-write aperture. The L2 stops
accepting device requests, drains, writes a dirty copy of the matching line
back to the backing store, invalidates the line, and only then lets the host
store commit. The next device fetch therefore misses and observes the host
data. The old discipline in `sim/main.cpp` (flush the L2, apply the host
store, invalidate everything) is kept only as the `--host-coh 0` diagnostic
fallback.

**A2e hardware completion writer.** The A2e host window `HWCQ_*`
(`0x1a00..0x1a7f`) configures one bounded hardware completion-record writer
inside `GpuMcu`. Its DMA writes use the normal MCU aperture master and device
IOMMU, so they are device memory traffic subject to the same L2/write-back and
fence/flush rules as firmware aperture stores; the host sees committed records
through the coherent host memory path and the separate IRQ/status evidence.
There is no new cache-coherence protocol or separate DMA master: the MCU core
has aperture priority over the hardware writer, 64-byte entries are written as
32-bit strobed dwords with zero padding, and an aborted in-flight event or
discarded queued event can leave partial bytes in device memory while its
tail/count/sequence and IRQ evidence stay uncommitted. A2g extends the same
engine with a bounded 8-entry pending-event FIFO (strict in-order drain, each
record committing atomically after its final dword), precise full-rejection
fault/status and firmware backpressure, opt-in completion-IRQ coalescing by
threshold or deterministic cycle timer (fault IRQ stays immediate), and opt-in
warm-MCU-reset persistence of HWCQ/EVQ configuration; the disjoint `EVQ_*`
window at `0x1a80..0x1aff` exposes the queue/coalescing evidence. Legacy A2d
firmware-written records remain the default when the HWCQ window is not
enabled; see [`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1g/§3.1h/§4.15/§4.16.

**A2f checkpoint spill/restore path.** The opt-in A2f mid-workgroup
checkpoint profile writes/reads its spill image through a dedicated 64-byte-line
`spill` master on each `ComputeUnit`, joined to the top-level round-robin
arbiter and shared L2 path like the CU/CP/MCU masters (appended after the
pre-existing masters so default arbitration and cycle contracts are unchanged).
Spill traffic is ordinary GPU/system-memory traffic: it obeys the same L2
write-back/coherence and fence/flush release rules, and the host observes
checkpoint contents in the backing store only through the normal flush/release
boundaries. On checkpoint the CU reaches a safe instruction boundary with all
LSU/TEX/fence/response state drained, so completed stores have already
committed and no partially executed instruction or partial store is captured;
on rejection the CU resumes unchanged. The spill format, bounded touched-LDS
high-water rule and loud rejection/fault codes are specified in
[`cp-abi.md`](cp-abi.md) §9.6.1. Default profile-off runs issue no spill
transactions and keep all existing memory-timing contracts.

The MSHR table has `AuroraConfig.l2MshrEntries` entries (default 4, max 8). A
request that misses a line already covered by an entry attaches to it instead
of issuing a second fill (merging), and a request that hits while a fill is
outstanding is serviced without waiting for that fill (hit-under-miss). Up to
`l2MshrEntries + 2` requests are accepted before their responses are returned;
responses echo the 4-bit request `id` and may be out of order. In the default
serial build every integrated device master holds at most one request in flight
and the top-level arbiter presents one at a time, so the integrated stream
observes single-outstanding behaviour; the wider window is exercised by the L2
unit testbench (`tests/l2/`). In the opt-in A3b build (§3.2a) the L1D/L1I
engines, the per-CU `CuMemArbiter`, the top `MemArbiter` and the L2 external
port accept multiple in-flight transactions, so MSHR merging and
hit-under-miss are also observable in the integrated model.

**Pipelined multi-slice fabric (A3b).** `AuroraConfig.l2Pipe` (default
`false`; `AURORA_L2_PIPE=1`, `AURORA_L2_PIPE_DEPTH=2|4`, default 4) keeps the
serial path's cycle contracts untouched and turns on bounded concurrency end
to end:

* **Request path.** Each CU's L1D and L1I memory engines accept up to four
  in-flight operations (pending slot index in the low request-id bits); the
  SIMT LSU keeps up to `lsuSlots` global line requests outstanding with in-order
  response-owner FIFO routing; `CuMemArbiter` and the top `MemArbiter` each
  have an 8-entry pending table that assigns the downstream 4-bit id while
  preserving and restoring the upstream id. Every arbiter is still
  round-robin and backpressures only when its table is full.
* **L2 external port and response queue.** Each `L2` slice keeps a
  `l2PipeDepth`-entry transaction table (kind, address, data/strobe, mshr/slot,
  issue cycle). A request is issued when a table slot is free and it does not
  conflict with an in-flight transaction to the same line; an atomic is
  serialised against every other in-flight transaction. Responses arrive with
  the table slot id and can return out of order; the table routes each to its
  original fill/write-through/atomic and frees the slot. The `L2Sliced` wrapper
  round-robins slice requests onto the external port and tags each with
  `{slice[1:0], core_tag[1:0]}`, routing responses back by id so 2/4 slices
  overlap their external latency.
* **Ordering.** A request is accepted into an L2 slot only when it cannot
  reorder against an older slot: the same-line acceptance rule permits
  concurrent non-atomic reads (which merge into one MSHR fill), blocks any
  other same-line pair until the older slot retires, and serialises atomics
  against the whole request stream. This plus the external-port same-line
  check preserves read/write/atomic order and dirty-line writeback-before-
  atomic semantics. Flush, invalidate, host-coherence and fence drains wait for
  the pending table and memory queue to empty, so a fence observes every
  accepted request and every removed line.
* **Counters.** Cache-wide `pipe_cfg`/`pipe_max_out`/`pipe_busy`/
  `pipe_resp_cyc`/`pipe_resp_n`/`pipe_inflight`/`pipe_conflict`/`pipe_depth_stall`
  live at `0x16c0..0x16dc`; per-slice busy cycles, peak outstanding and
  response-cycle sums occupy words 5..7 of each `0x1460+i*0x20` legacy slot
  (slices 0..3) and of each `0x1b00+i*0x20` extended slot (all 16 slices), and
  scheduler/bank evidence is at `0x1d00..0x1d27`. All are cleared by
  `PERF_CTL.clear` (see docs/perf.md §3.3).

**Sectors and SECDED ECC (G4.2b).** Each 64-byte line has two 32-byte sectors.
The external state macro holds a valid and a dirty bit per sector, so a
half-line can be dirty on its own. By default a fill installs a full line from
the backing store; G3.5d (`AuroraConfig.sectorFill`, `AURORA_SECTOR_FILL=1`,
default false) adds bounded sector-fill MSHRs: the request mask selects the
sectors to fetch/install and the response mask bounds what a requester may
install. The 64-byte external line ABI is unchanged (one full-line backing
read per fill); the bounded contract is that only requested sectors are
validated/installed, unrequested sectors preserve their valid/dirty/
compression state, and stale response sectors are never installed. A
same-line MSHR merge widens the sector mask even if the fill is already in
flight (the full-line payload supplies both sectors); a miss to another
sector of a partially valid line upgrades that way in place without eviction
(`sectorUpgrades`), preserving dirty/compressed sectors; two concurrent
same-line reads to different sectors issue one external fill. A write hit
marks the sectors its byte strobes touch, and a dirty eviction/flush/coherence
writeback sends a byte strobe that selects only the dirty sectors. A
partially dirty line therefore writes 32 bytes, not 64. Under sector fill a
write/atomic miss touching a dirty cached sector cleans that dirty line first
and a write-through miss invalidates only the touched cached sector(s); ECC
decode and scrub-on-read mask invalid/unrequested sectors so stale array
words cannot raise phantom errors and scrubs write back only valid sectors.
The opt-in counters/evidence are in `0x1d40..0x1d7c` (`SECTOR_*`). The data array stores
a SECDED (39,32) codeword with each 32-bit word: six Hamming bits plus one
overall parity bit. Decode corrects a single-bit error, returns corrected data
and increments `L2_ECC_CORRECTED`; an uncorrectable double-bit error
increments `L2_ECC_UNCORRECTED`, drops the line (so corrupt data is never
written back), sets the sticky `L2_ECC_FAULT`/`L2_STATUS` bit 5, and fails the
request closed with zero data. A later access refills the line. Host registers
`L2_ECC_CTL` (`0x13f8`, bit0 arm / bit1 double / bit2 clear fault / [12:3]
line bit index; 10 bits so the opt-in 128 B line high half is addressable) and `L2_ECC_ADDR` (`0x13fc`) inject a bit flip into the next
read of a chosen line, which is how the unit bench exercises both paths.

**ECC scrub-on-read and bounded cache-policy hints (G4.2f).** A read hit
that decodes a correctable SECDED error still returns the corrected line and
increments `L2_ECC_CORRECTED`, and now also repairs the stored raw-sector
codewords in place and queues one bounded full-line corrective writeback
(`kScrub` in the same in-order external transaction queue as fills/writebacks,
using the normal external port). The scrub write clears the line's dirty
bits because the full corrected line, including any dirty merged data, is
committed; it is ordered before any later writeback/atomic/coherence clean, so
a concurrent later store is not clobbered and flush/fence/coherence drains
wait for it. A correctable atomic hit queues the scrub before its uncached
RMW; a write hit with a correction re-encodes the merged corrected line and
queues a scrub of that merged line. Double-bit/uncorrectable errors are
unchanged: the line is dropped, the request fails closed with zero data, the
sticky `L2_ECC_FAULT`/`L2_STATUS.bit5` rises, and no scrub is scheduled.
Scrub control/evidence lives in the disjoint `L2_SCRUB_*` window
(`0x1998..0x19ac`): `L2_SCRUB_CTL` bit0 enable (host reset default 1), bit1
clear sticky fault (W1P), bit2 arm a fault on the next scrub (test/integration
injection), other bits rejected loudly; `L2_SCRUB_STATUS` reports enable/busy/
sticky fault; `L2_SCRUB_SCHEDULED`/`COMPLETED`/`ARRAY_REPAIRS`/`FAULTS` count
bounded queued, successful, repaired and injected-failure scrubs. A failed
scrub leaves the repaired array copy valid, latches the sticky scrub fault and
does not claim backing-store consistency (software flushes/invalidates or
retries). The backing-memory ABI has no separate write-error channel, so a
missing completion holds the normal bounded drain/busy status and blocks
boundary completion just like any other external write. In the standalone
unit bench the legacy 1,064-cycle default run leaves scrub disabled to keep
the exact historical cycle evidence; `--scrub` enables and exhaustively tests
it, while the integrated host/SoC reset default enables it (normal non-error
traffic is byte/cycle-identical because scrub only fires on corrected reads).

By default policy hints are a **global bounded policy register**, not
per-request or per-instruction sideband; the opt-in G4.2g.2
`AuroraMemReq.cachePolicy` sideband adds a per-request override at the L2
boundary (existing masters not opted into G4.2g.3 drive 0, and no shader
instruction emits it). G4.2g.3 emits non-zero hints on CP COPY/FILL and async
DMA COPY/FILL data-line requests through the `MEMHINT_*` window below. `L2_POLICY_CTL` (`0x1980`, bits `[1:0]`, bit2 clear fault W1P) selects: **0 default** (existing write-back allocate-on-read,
write-through on store miss, LRU promotion); **1 streaming/evict-first**
(fills and hits install/park the way at the oldest age without aging other
ways, so the touched way becomes the next victim — measurable extra miss
compared with default LRU); or **2 no-allocate/write-through** (read misses
fetch a bypass line directly from backing memory and return it without
installing an MSHR, tag, data or eviction; resident lines still hit; store
misses remain write-through). Encoding `3`, reserved bits or any bits above
bit2 are rejected loudly: the applied policy is unchanged and sticky
`L2_POLICY_STATUS.bit2`, `L2_POLICY_FAULTS`, and the raw rejected value in
`L2_POLICY_LAST` are recorded; `L2_POLICY_BYPASS_FILLS` and
`L2_POLICY_EVICT_FIRST` count policy evidence and are summed across slices.
Changing policy is intended at a quiescent boundary; default reset policy is
0, and normal default traffic/timing is unchanged.

**G4.2g.2 opt-in 128 B lines, compressed backing and per-request policy
sideband.** Three orthogonal, explicitly bounded opt-ins sit behind
`AuroraConfig.l2LineBytes` (default 64; `AURORA_L2_LINE=128`),
`l2CompBacking` (default false; `AURORA_L2_COMP_BACKING=1`) and
`l2PolicySideband` (default false; `AURORA_L2_SIDEBAND=1`), with the combined
profile built by `build_sim.sh` into
`build/rtl-l2x`/`build/rtl-blocks-l2x`/`build/obj_dir_l2x/aurora_sim_l2x`:

* **128 B line geometry.** The L2 line becomes 128 B / four 32-byte sectors /
  two 64-byte external beats while the device and backing port ABI stays one
  512-bit/64-byte beat. A fill issues two backing reads and assembles one
  128 B line; low/high 64-byte device requests hit the same tag (half-select
  on response and merge on write); dirty-sector writebacks emit one beat when
  only one half is dirty or two ordered beats when both are; flush,
  write-through, ECC scrub, compression (four sector tags/values), ECC
  injection (10-bit line bit index `[12:3]`, covering the high half) and
  uncached atomic clean-before-RMW retain their semantics. The line count and
  capacity stay `l2Bytes` (sets halve). It is supported only with
  `l2Slices=1`, `l2Pipe=false`, `l2Banked=false`, `l2Qos=false`,
  `sectorFill=false` and `memCtl=false`; every unsupported combination is a
  build-time `require` failure as well as a loud host-control rejection, never
  a silent fallback.
* **Compressed backing sidecar.** `CompressedBacking` sits between the L2
  external port and `io.mem` (or the pre-L2 bypass when the L2 is off) and
  holds an 8-entry fully-associative table of all-zero/all-same-word 64 B
  lines. Full-line store writebacks matching zero/constant are absorbed into
  metadata (no backing write); reads of those lines are reconstructed without
  a backing read; partial writes merge with the reconstructed line and either
  stay compressed or expand the full merged line to the backing store and
  drop the entry; atomics expand before the RMW; a ninth distinct entry
  evicts the oldest with a full-line expansion; every L2 kernel/fence/flush
  boundary drains all entries before completion is released; host coherence
  gates its `done` on expanding the matching line; disabling drains entries
  then becomes a transparent bypass. It is unsupported with slices, pipeline,
  banked/QoS, sector fill or the memory controller (loud `require`).
* **Per-request policy sideband.** `AuroraMemReq.cachePolicy[2:0]` is
  captured per request: `0` inherits the validated global `L2_POLICY_CTL`
  policy, `1` forces default LRU/write-back, `2` evict-first, `3`
  no-allocate/write-through; `4..7` are reserved and rejected loudly (sticky
  sideband fault, request/reject counters, safe fallback to the global policy
  so the request completes). The effective policy travels with the slot and
  its MSHR fill; all existing masters drive 0 so default traffic and every
  checked-in cycle contract are unchanged. Sideband is an L2-boundary
  contract; no shader instruction currently emits a non-zero value.
* **Host evidence (`L2X_*`, `0x2420..0x247f`, 24 registers).** Default builds
  read zero and ignore writes. The opt-in window exposes capability
  (`[0] built`, `[1] 128 B`, `[2] compressed backing`, `[3] sideband`,
  `[7:4]` line bytes/16, `[11:8]` table entries, `[15:12]` sectors,
  `[31:24]` version 1), validated `L2X_CTL` (bit0 backing enable, `[5:4]`
  line mode must match the compiled geometry, bit6 clear sticky fault W1P,
  bit7 clear extension counters W1P; mismatch/mode 2/3/reserved rejected with
  sticky status bit 3 + `L2X_FAULTS`/`L2X_LAST`), status, line geometry,
  L2 busy cycles, sideband request/reject counters, and compressed-backing
  occupancy/peak/absorbed writes/avoided writes and bytes/read hits/avoided
  reads and bytes/expansions/drains/backing operations. Prior L2 windows and
  the external ABI widths are unchanged.

**G4.2g.3 opt-in request cache-policy hint emission (master requests).**
On top of `l2PolicySideband`, the CP COPY/FILL line adapter and the
asynchronous DMA COPY/FILL data-line engine can attach the configured
`AuroraMemReq.cachePolicy` hint to their line requests. The source/destination
requests carry `CopyLineReq.policy`; CP ring/descriptor/packet/TIMESTAMP and
CP-VM page-walk traffic, and DMA descriptor/list/completion-ring control
traffic, remain 0 (inherit global). The control/evidence window is the
disjoint 9-register `MEMHINT_*` block (`0x28a0..0x28c3`, in the assigned
`0x28a0..0x28ff` free reservation): `MEMHINT_CTL` has CP/DMA enable bits and
four 3-bit policy fields (CP read/write, DMA read/write; encoding
0 inherit, 1 default, 2 evict-first, 3 no-allocate, 4..7 reserved), plus W1P
clear-fault/counter bits; reserved control bits reject loudly with sticky
status/fault-count/last, previous controls kept. `MEMHINT_CAP/STATUS/FAULTS/
LAST` and exact per-master/per-direction emitted-request counters are exposed;
reserved policy values emitted to the L2 raise `L2X_STATUS` sticky fault,
`L2X_SIDEBAND_REQS`/`REJECTS` and complete with the global-policy fallback.
Default builds (`l2PolicySideband=false`) read zero and ignore writes; the
sideband is master-request emission only (no ISA/shader/compiler instruction
encodes a hint yet, and no per-command descriptor field is added).

**Hashed slices (G4.2c) and pipelined A3b fabric.** `AURORA_L2_SLICES=2|4|8|16`
(or `AuroraConfig.l2Slices`, power of two) elaborates the `L2Sliced` wrapper
around independent `L2Slice` cores. A request is dispatched by the low
line-index bits, the slices reconstruct full addresses from their fixed slice
id, and the wrapper arbitrates their memory transactions onto the same external
port. With `l2Pipe` off it is the original single-outstanding port; with
`l2Pipe` on it accepts pipelined slice requests and allocates a unique 4-bit
external id from a 16-entry wrapper table (so total in-flight external
transactions are bounded by `min(16, slices x pipeDepth)`); each entry records
the slice and the slice's own core tag and routes out-of-order responses back
to the issuing slice/core slot. The integrator still sees one `L2IO`: responses
are muxed back, flush/invalidate are broadcast (the flush acknowledges after
all slices drain), and host-write coherence plus ECC injection go only to the
owning slice. Per-slice counters are exposed at `L2_SLICES`/`L2_SLICE_*`
(`0x1460`, slices 0..3 legacy alias) and the extended 16-slot window
`0x1b00..0x1cff`, including the A3b busy/peak/resp words (docs/perf.md §3.3).

**Banked slice storage (A3b, opt-in `AURORA_L2_BANKED=1`).** Requires
`l2Pipe`. Each slice splits its per-set state, 64-byte line data and
compression-value arrays into even/odd set banks (`bank = set[0]`), each bank
owning its own `L2StateArray` macro and data/compression SRAM ports. A fill
completion targeting one bank can therefore install its tag/data on that bank
in the same cycle as a slot tag lookup/read/write action on the other bank
(same-bank collisions keep the original serialisation); a fast-prefetch hit
under miss and per-bank ECC/sector/compression metadata stay per slice. The
ordinary serial build still elaborates one bank per slice and keeps its exact
cycle contracts. `L2_BANKS` reports 0 for single-port builds and 2 for banked
builds; `L2_BANK_PARALLEL_CYCLES`/`L2_BANK_CONFLICT_CYCLES` (`0x1d20/0x1d24`)
expose overlap and blocked-slot cycles, and `bankParallelCycles` is summed
across slices.

**External-port scheduler (A3b, opt-in `AURORA_L2_QOS=1` / `L2_QOS_CTL`).**
The multi-slice `L2Sliced` wrapper arbitrates per-slice external request heads
with a bounded FR-FCFS-like policy when enabled: (1) prefer a candidate whose
1 KiB address row matches the last granted external row, (2) priority class
atomic > read (fill) > write (writeback/write-through), (3) oldest wait age,
(4) round-robin tie-break. Same-line/atomic ordering is preserved because all
lines of an address hash to one slice and the slice core keeps its own
same-line/atomic interlock and FIFO-ish transaction queue; the wrapper only
reorders disjoint lines across slices, atomics still drain in age order, and
flush/fence/coherence waits drain every slice. Counters
`L2_QOS_CTL..L2_QOS_ATOMIC_PICKS` at `0x1d00..0x1d1c` record grants, row
hits/misses, age decisions and class picks. Single-slice builds have one core
stream and remain FIFO at the external port (no wrapper scheduler); the
wrapper scheduler is not a full DRAM controller (no refresh/bank timing; the
opt-in G4.2g `MemController` below adds bounded open-row/refresh/aging timing
on the external port). Still open: MESI/fabric coherence, a full
multi-outstanding DRAM protocol and a general lossy/framebuffer compressed
backing store; G4.2g.2 lands bounded opt-in 128 B lines, an 8-entry compressed
backing sidecar and per-request cache-policy sideband with explicit rejection
of unsupported combinations, G4.2g.3 adds bounded CP-COPY/FILL and DMA
request hint emission through the `MEMHINT_*` window, while G4.2f adds ECC
scrub-on-read/global policy hints and G3.5d bounds sector-fill MSHRs.

**Bounded external memory controller (G4.2g, opt-in `AURORA_MEMCTL=1`).**
`MemController` (`MemController.scala`) sits on the external 64-byte-line
port behind the L2 or its pre-L2 bypass. With `memCtl=false` (default) it is
not instantiated and every checked-in cycle contract is untouched. When built,
its host-visible profile is:

* **Queue and geometry.** Bounded 4-entry request table (`MEMCTL_MAX_QUEUE`
  reports its peak, `MEMCTL_QUEUE_CYCLES` occupancy cycles), 4 banks, 1 KiB
  row encoded by address bits above the byte-offset+column bits (4 x 64 B
  lines per bank row, bank bits `[9:8]`, row bits `[addrBits-1:10]`).
  Same-line requests are granted in arrival order; atomics never overtake an
  older queued request to the same line.
* **Timing.** Fixed deterministic service time: 2-cycle row hit, 6-cycle row
  miss (4-cycle precharge+activate penalty), one external transaction in
  flight with response-id/sector-mask/atomic-sideband preservation. Writes,
  atomics and flush writebacks use the same line transaction path. The
  standalone bench measures the 2/6 scheduled service cycles plus a fixed
  2-cycle queue/port overhead (4/8 acceptance-to-response cycles).
* **Refresh.** Periodic 64-cycle interval with 4-cycle busy; any due refresh
  is checked before a new grant and waits behind at most the active access
  (bounded deferral counted in `MEMCTL_REFRESH_DEFERRED`, busy cycles in
  `MEMCTL_REFRESH_ACTIVE_CYCLES`). Refresh invalidates every open row.
* **Scheduling.** Aged requests (wait age >= 8 cycles, when aging is enabled)
  are ordered oldest-first ahead of younger work; among the same age group a
  row hit wins, then class atomic > read > write, then wait age and stable
  index. Priority arbitration never crosses a same-line ordering dependency.
* **Counters.** `MEMCTL_REQUESTS`, `ROW_HITS`, `ROW_MISSES`, `BANK_CONFLICTS`
  (same-bank competitors at grant), `REFRESHES`, `REFRESH_DEFERRED`,
  `AGING_PICKS`, `READ_GRANTS`, `WRITE_GRANTS`, `ATOMIC_GRANTS`,
  `QUEUE_CYCLES`, `MAX_QUEUE`, `ACTIVE_CYCLES`,
  `REFRESH_ACTIVE_CYCLES` and `LAST_ADDR_LO`, plus capability/status/control
  at `0x19b0..0x19fc` (see docs/perf.md §3.21). Clearing controls/counters is
  a host W1P pulse; disabling the controller while quiescent is a transparent
  combinational bypass with no counter updates.
* **Negative configuration rejection.** `MEMCTL_CTL` accepts only line mode
  `0` (64 B) with reserved bits `[31:8]` zero. Line mode `1` (a 128 B line
  request), modes `2/3` and any reserved bit are rejected loudly: previous
  controls stay, sticky status bit4, `MEMCTL_FAULTS` increments and
  `MEMCTL_LAST` latches the raw write. The default build exposes capability
  bit0=0 and reads zero for the window. The controller's own external ABI stays
  one 512-bit line and never silently selects 128 B mode; the separate
  G4.2g.2 L2 128 B geometry splits internally into these 64 B beats and is
  rejected in combination with the controller.

Because the controller sits outside the cache, L2 sector masks, SECDED/scrub,
zero/constant compression, ECC fault injection, host-coherence apertures,
MSHR merging/hit-under-miss, flush/invalidate and atomics keep their existing
semantics. Evidence: standalone 70-check directed + 48-round seeded random
`MemController` bench (`tests/memctl/run.sh`) and the opt-in full-RTL
`tests/run_memctl_sim.py` host/window + `l2_wbstore`/`atomic_sum`/`l2_zero`
differential; exact cycles/counters are in docs/06 §9.

**Zero/constant sector compression (G4.2b).** Each 32-byte sector carries a
2-bit compression tag inside the set-state macro: `0` raw (the data array
holds the SECDED codewords), `1` all-zero, `2` all-one-repeated-word. For a
constant sector one 32-bit value is kept in a small value memory (`compVal`,
one word per sector) that is read in parallel with the line. The
representation is deliberately bounded and memory-side only:

* **Fill.** The two sectors of an incoming line are classified. A compressed
  sector stores no codewords: the masked data-array write elides its eight
  words and its tag/value is the canonical copy. A fully compressed line is
  counted in `L2_COMP_LINES`.
* **Read.** A hit reconstructs a compressed sector from the tag/value and
  skips ECC decode for it (the stale array words must not raise phantom
  single/double-bit errors). When every sector of a line is compressed the
  data-array read itself is suppressed and the line is served from metadata
  (`L2_COMP_AVOIDED_READS`).
* **Write.** A store to a compressed sector decompresses it first
  (`L2_COMP_DECOMPRESSIONS`), merges the strobes, and re-classifies the
  merged sector; a store that writes the same zero/constant back keeps the
  sector compressed and elides the array write. Untouched sectors are never
  rewritten (`L2_COMP_AVOIDED_WRITES`).
* **Writeback/atomics/coherence.** Flush, dirty eviction, the pre-atomic
  clean writeback and the host-coherence writeback all use the reconstructed
  line, so a dirty compressed sector expands to its full 32 bytes in the
  backing store. Atomics therefore keep the uncached RMW fallback: a dirty
  compressed line is expanded and written back before the RMW, a clean one is
  invalidated (its backing-store copy is already identical).
* **Interaction with ECC.** Compressed sectors have no stored codewords, so
  an injected fault aimed at one is not observed; the injection registers
  exercise the raw path. A corrupted raw sector still drops the line, and a
  compressed sector can never be "double stored" (metadata plus corrupt
  codewords), because decode skips it.

By default the backing store stays uncompressed, so compression saves
data-array writes/reads (SRAM traffic and energy), not external bytes. The
opt-in G4.2g.2 `CompressedBacking` sidecar adds a bounded 8-entry compressed
backing table that can elide full zero/constant backing writes and reads; a
general compressed backing store, framebuffer/DCC metadata and lossy formats
remain **deferred**.

**Store-strobe convention.** Two forms reach the L2. Line-mode writes
(coalescer 512-bit stores, rasterizer fragment lines) and the ROP/MCU/CP paths
send a line-aligned address with a 64-bit strobe positioned in the line. The
L1D per-lane word path (including Batch-14 8/16-bit global stores) and the
rasterizer count word send the byte address and a 4-bit strobe/data word
relative to that address; SharedMem uses the shifted word form locally because
its word array ignores byte strobes. The L2 shifts the word form by
`addr[5:0]` bytes before merging into a cached line; write-through misses keep
the original address/strobe because the backing store applies them at the
unaligned address. The triangle test caught an unshifted merge: the fragment
shader's shaded-color word landed at line bytes 0..3 instead of word 6,
corrupting the fragment x/y that the ROP reads.

The LSU coalescer (§3.2) also sends *full-line* requests over this path: one
line read fills L1D once for a group of lanes, and one strobed 512-bit line
write replaces a group of word stores. L1D remains write-through/no
write-allocate; a line store that hits a dirty L2 line merges in place, and a
miss reaches the backing store. Line fills still transfer one 64-byte line.

### 3.1 Atomics (current RTL)

The RTL implements 32-bit and 64-bit atomics on two paths:

| Path | Instruction | Where the RMW happens |
|---|---|---|
| Global | `ATOM`, `RED` | backing memory behind the L1D and the shared `L2` (the L2 forwards the RMW; Verilator `sim/main.cpp`) |
| Shared | `ATOMS` | `SharedMem`'s single-outstanding port (64-bit atomics sequence the two interleaved bank words inside that transaction) |

**Sideband encoding.** `AuroraMemReq` and `L1Req` carry
`atomic`, `atomicOp[2:0]`, `atomicSize[1:0]` (0=1B, 1=2B, 2=4B, 3=8B),
`atomicData[63:0]` (`rb` pair), `atomicCmp[63:0]` (CAS `rc` pair) and
`atomicSigned` (64-bit `.S64` signed MIN/MAX flag, or S32 for 32-bit).
`SmemReq` carries the same fields plus `SmemResp.dataHi` for the old 64-bit
pair. On an atomic request the memory port's `write` is 0 and the backing
store returns the *old* 32/64-bit value in `resp.data` (and `L1Resp.dataHi` /
`SmemResp.dataHi` for the high word). When `useMmu=true` the LSU sends
`write=1` to the MMU for `ATOM`/`RED` because an RMW needs write permission,
even when a CAS ultimately fails.

**Cache behaviour.** L1D and the L2 treat atomics as uncached
read-modify-writes: the request bypasses the arrays, the matching line (if
present) is invalidated, and the response is forwarded to the LSU. If the
matching L2 line is dirty it is written back *before* the RMW reaches the
backing store, so the old value the atomic returns is current. This prevents a
later load from observing a stale line. The request path remains
single-outstanding, so atomics naturally serialise with all other traffic in
this design.

**Ordering.** The standalone Verilator memory model executes each lane's RMW
in order at the memory port, so 32 lanes issuing `ATOM.ADD.U64`/`ATOMS.ADD.U64`
to one address see old values 0..31 in lane order. `ATOMS` is serialised by
the shared-memory port, including its two-word 64-bit RMW. `MEMBAR` remains a
no-op (the model is sequentially consistent).

**Limitations.** The SoC `Axi4Master` has no AXI5 atomic channel; it emulates
the RMW with an AXI read burst followed by a one- or two-word-strobed write
burst for 32/64-bit atomics. That is correct for a single master but is
**not** atomic across the two GPU bridges or the CPU, so 64-bit `ATOMS`/`ATOM`
remain officially standalone-system scope until a memory-side atomic unit (or
AXI5 atomics) lands (phase 2).

### 3.2 Lane coalescer (implemented)

The SIMT LSU has a conservative coalescer for **global 32-bit, naturally
aligned 64-bit and naturally 16-byte-aligned 128-bit loads and stores**
(`AuroraConfig.coalesce`, default `true`).
It is inline in the `sMem` state machine (`SIMTCore.scala`) rather than a
separate module: the machine still walks the lanes in order, but for each lane
not yet covered by a line request it forms the set of remaining active lanes
whose addresses fall in the same 64-byte line and issues one line request for
that whole set.

**Grouping.** `memServed[l]` records the lanes a line request already covered
and is cleared when a memory instruction enters `sMem`. The member mask for
the current lane `c` is
`memExec(l) && !memServed(l) && addr(l)[39:6] == addr(c)[39:6]`, so the scan
visits only group leaders (the lowest remaining lane of each line) and no
group straddles two lines. A group uses line mode only when *all* of the
following hold:

- the instruction is a global load/store (not shared, constant or atomic), and
  `AuroraConfig.coalesce` is set and `COALESCE_CTL[0]` is 1;
- the access size is 4 bytes (`typ` = `U32`/`S32`, which also covers `F32`
  loads/stores), 8 bytes (`typ` = `U64`) or 16 bytes (`typ` = `TYP_128`,
  restricted to global `LDG`/`STG`/`LD`/`ST`);
- the group has at least two lanes (one lane keeps the original per-lane
  request: one-line requests would not reduce the count);
- every member address is naturally aligned: 4-byte aligned for the 32-bit
  path, 8-byte aligned for the 64-bit path, 16-byte aligned for the 128-bit
  path (a single unaligned lane sends the whole group back to the serialised
  path; the RTL has no byte-masked word loads);
- for stores, no two members write the same aligned word/pair/quad start: a
  masked line write cannot express "later lane wins", so same-word store
  groups are serialised lane by lane (v1 limitation, see §6). For aligned
  64-bit accesses an 8-byte lane covers two adjacent little-endian words and
  for aligned 128-bit accesses a lane covers four contiguous words; lanes
  overlap only when they have the same aligned start, so the same start check
  covers all three widths. A naturally 16-byte-aligned 128-bit access cannot
  cross a 64-byte line (offset 48 is the last aligned position and ends
  exactly at the line boundary).

Everything else (atomics, shared/constant accesses, 1/2-byte accesses,
unaligned lanes, single-lane groups, same-word store groups) falls back to
exactly the pre-coalescer one-lane-per-request path. Shared/constant 128-bit
accesses are unsupported and fault rather than reaching the fallback.

**L1D line mode.** `L1Req` gains `line`, `lineData[511:0]` and `lineStrb[63:0]`;
`L1Resp` gains `line` and `lineData[511:0]`. A line read uses the 64-byte base
as its address, fills L1D once on a miss and returns the whole line (in the
opt-in 128 B L1D line mode it addresses the low/high 64-byte beat of the
containing 128-byte line selected by `addr[6]` and returns that beat); the LSU
hands every 32-bit member lane the word at `addr[5:2]` and then applies the
existing zero/sign extension; for a 64-bit member lane it hands the two
little-endian words at `addr[5:2]` and `addr[5:2]+1` into the lane's aligned
destination pair, and for a 128-bit member lane the four little-endian words
at `addr[5:2]..addr[5:2]+3` into its even four-register window. A line store sends the full 512-bit data word plus 64-bit
byte strobes (one 4-byte strobe per covered word: one per 32-bit member, two
adjacent strobes per 64-bit member, four contiguous strobes per 128-bit
member) in a single request; L1D invalidates a matching line and forwards it
to the memory port, which writes the strobed line through to backing memory. A naturally aligned 8-byte access never straddles a
32-byte sector or 64-byte line, but a coalesced group may span both sectors and
several lines; each line request uses the full-line fill/sector mask. Word mode
is unchanged: 32-bit data with a 4-bit strobe at the lane address.

**MMU.** A 64-byte line always lies inside one 4 KiB page, so a translated
group translates only its leader and reuses the leader's physical line base
for the whole group. Coalescing is therefore compatible with `useMmu` (the
`AuroraSoC` build), and no extra TLB lookups are needed per member.

**Diagnostics.** `COALESCE_CTL` (0x00d4) bit 0 enables the coalescer at
runtime; its reset value is `AuroraConfig.coalesce`, and `aurora_sim
--coalesce 0` drives it low to measure the serialised path on the same build.
`COALESCE_L1_REQ` (0x00d8) counts L1D data requests, `COALESCE_L1_LINE`
(0x00dc) counts the line-mode subset, and `COALESCE_L1_MEM` (0x01d4) counts the
L1D → memory requests they produced. All are free-running since reset and summed
over the CUs. The testbench additionally counts external memory-port requests
(`mem_req`/`mem_write` on its `coalesce:` summary line).

**Measured effect** (`python3 tests/run_coalesce_sim.py`, Verilator): for the
32-lane contiguous kernel (one 4-byte load and one 4-byte store per lane), L1D
data requests drop from 64 to 4 (2 line loads + 2 line stores) and data-path
memory transactions from 34 to 4; including instruction fetch the external
count drops 36 → 6. `vecadd` (two 32-lane loads plus one 32-lane store) drops
from 96 to 6 L1D requests and 38 → 8 external requests. The strided and
1/2-byte kernels report *identical* counts in both modes, so the fallback is
transaction-identical to the serialised path. The 64-bit contiguous kernel
(`coalesce_64_contig`, eight lanes per 64-byte line) drops from 128 to 8 L1
requests (4 line loads + 4 line stores; external memory requests 70 → 10,
writes 64 → 4), and `coalesce_64_sameword` drops from 192 to 69 L1 requests
(one broadcast line load, same-address 64-bit store fallback 64 word stores,
plus four coalesced line stores for a contiguous 64-bit store; memory requests
132 → 72, writes 128 → 68). The G2.10 128-bit contiguous kernel
(`coalesce_128_contig`, four lanes per 64-byte line) drops from 256 to 16 L1
requests (8 line loads + 8 line stores). All kernels produce byte-identical
data in coalesced and serialised modes and against the emulator where
supported.

**Limitations (v1).** Same-word store groups are serialised; only naturally
aligned 4-byte, 8-byte and 16-byte global accesses coalesce, while 1/2-byte
and unaligned accesses are word-split on the serialised lane path; shared and
constant 128-bit accesses are unsupported and fault. The LSU has two
independent memory-instruction slots (G3.4), but each L1D/shared request port
is still single-outstanding, so a group costs a full L1 round trip and the
second slot overlaps the queue/lane-walk gap rather than the cache access;
group masks are evaluated combinationally per lane; and requests are never
merged across instructions or warps.

### 3.3 Coherent host-write aperture (G4.3, first increment)

The SoC CPU and the Verilator host both write device memory out of band, i.e.
they do not drive the GPU's `AuroraMemPort`/AXI masters. Without help, a host
store to a line already resident in the write-back L2 is invisible to the GPU
until that line is evicted, and the bring-up workaround was "write only into a
fresh 64-byte line, or flush + invalidate the L2 first". The command ring paid
that cost on every rewrite of an already-fetched ring line.

G4.3 replaces the workaround with a coherent host-write aperture. The module
is `HostCohPort` (`Host.scala`), instantiated on `AuroraTop` and wired to
`L2.io.coh`:

| Signal | Direction (host view) | Meaning |
|---|---|---|
| `valid` | out | a host store to `addr` is about to commit; held until `done` |
| `addr` | out | 40-bit device byte address of the store |
| `done` | in | the L2 has cleaned and invalidated the matching line |

Protocol and ordering:

1. The host asserts `valid`/`addr` and holds them.
2. From the cycle `valid` rises the L2 stops accepting device requests. Any
   request already in flight drains; the L2 reaches a fully idle state (no
   slots, MSHRs, queue entries or outstanding memory transaction).
3. The L2 looks up the line. On a clean hit it invalidates it; on a dirty hit
   it reads the line, writes it back through the normal write-back path, and
   only then invalidates it; on a miss there is nothing to drop. A line whose
   fill is in flight is included in the drain, so no stale fill can be
   installed after the invalidate.
4. The L2 asserts `done` and the host commits the store to the backing store.
   `valid` stays high while the store commits, so no device request can refill
   the line between the invalidate and the store.
5. The host drops `valid`; the L2 resumes accepting device requests. The next
   fetch of that line misses and returns the host data.

This is a simple "invalidate on host write, with clean" protocol, not a MESI
fabric. It is enough for the command-ring and doorbell publication model
because the ring consumer (the CP) has no private cache: the L2 is the only
GPU-side copy, so invalidating it makes the SRAM copy authoritative. Device
traffic keeps the normal write-back L2 policy; the host path only pays the
drain/clean cost on host stores.

**SoC wiring.** `AuroraSoC` announces every CPU store into SRAM on the
aperture and holds the store (the RV32I core stays in `sMemReq`) until
`done`; the SRAM write is issued while the L2 is still quiesced and the
aperture is released only after the SRAM transaction completes. MMIO stores
(`CP_CTX_TAIL`, `L2_CTL`, ...) are not device memory and go straight to the
BAR0 path. Because the RV32I core is in-order and single-outstanding, a
doorbell MMIO store is only issued after all preceding ring stores have
completed their coherent commit; that is the **per-context doorbell
publication** rule. `CP_CTX_PUBLISHED` counts doorbells rung for the selected
context, and `L2_COH_*` counts the host-write operations.

**Diagnostics.** `L2_STATUS` bit3 is the aperture `valid` (busy) level and
bit4 is `done`; the counters below are free-running since reset. The explicit
`L2_CTL` bit1 flush / bit2 invalidate path is unchanged and remains the
fallback for debug and for hosts that do not implement the aperture
(`sim/main.cpp --host-coh 0`). The L2 also exposes `dbgCohState` (0 = idle,
then lookup/read/clean/write-back-wait/invalidate/done) and `AuroraSoC`
surfaces it with the four SoC-side aperture flags as top-level debug outputs
for the testbench.

| Register | Offset | Meaning |
|---|---|---|
| `L2_COH_WRITES` | `0x13d8` | host coherent writes accepted |
| `L2_COH_HITS` | `0x13dc` | of those, stores that hit a cached line |
| `L2_COH_WRITEBACKS` | `0x13e0` | dirty lines cleaned before the host store |
| `L2_COH_INVALIDATIONS` | `0x13e4` | cached lines invalidated for the host |
| `L2_COH_WAIT_CYCLES` | `0x13e8` | cycles host stores waited for the drain |
| `CP_CTX_PUBLISHED` | `0x13ac` | doorbells rung for the selected context |

**Verification.** `tests/l2/` drives the aperture directly: a cached clean
line is invalidated and the next device read refetches the host data; a dirty
line is written back before the host store and no stale dirty copy survives.
`tests/soc/run_soc.sh --ring-multi` appends commands to the 64-byte ring line
the CP already fetched (the fault repair at `0x40` and the final
`0x60`/`0x70` NOP+FENCE pair), rings the doorbell, and requires the CP to
observe them with **no** flush/invalidate; it also reads the `L2_COH_*` and
`CP_CTX_PUBLISHED` evidence words. `sim/main.cpp` uses the aperture for all
out-of-band host stores in the standalone GPU/MCU tests.

**Remaining coherence gaps (not claimed by this increment).** Device-to-device
traffic behind the L2 is coherent only because one L2 is the single GPU point
of coherence and every GPU master is single-outstanding; hashed slices own
disjoint lines and share that one point of coherence, so there is no
fabric-level protocol for peer devices or an I/O-coherent CPU. The CPU has no data cache in this SoC,
so "host coherent" means "host store invalidates the GPU L2", not a CPU/GPU
coherent fabric (ACE-Lite/CHI-class or the SoC's native coherent interconnect
is still G4.3 proper). The GPU L1D/L1I stay non-coherent and write-through;
the G4.5 device IOMMU translates the MCU aperture, and A1a adds a per-context
CP-VM translation unit for CP ring/descriptor/TIMESTAMP traffic while A5b/A5c
COPY/FILL descriptor/list-entry and line traffic uses the same unit with

byte-granular memmove and bounded scatter-gather lists; rasterizer/ROP and a
future independent async DMA/copy master remain physical, there is no shared TLB
hierarchy, remote page-request transport or full nested two-stage translation across every engine (the bounded graphics-path two-stage and opt-in nested stage-1 PTE GPA->HPA slice is in `docs/mmu-integration.md` §9 and the bounded invalidation protocol in §10), there is no UMA/system-memory boot, and no
acquire/release or litmus-observable weak model. A5d.3 gives the physical async
DMA engine two independent ring/CQ/fence/IRQ/fault contexts but still leaves
it physical-only and serialized at one active descriptor. Host reads are not
announced; host-visible boundaries still flush dirty L2 lines, so a host read
after a kernel/raster/ROP/CP fence is correct, while a host read of a dirty
device line *without* such a boundary is not part of the model.

### 3.4 Scoped RTL fences (G4.3, second increment)

`MEMBAR`/`FENCE` is no longer a no-op in RTL. The class-3 op-6 word is decoded
with the v2 order/scope fields (`imm18[2:0]` scope, `imm18[4:3]` order,
`imm18[17:5]` reserved; [`16-aisa-v2.md`](16-aisa-v2.md) §7.3). Scope 3, a
non-zero reserved `imm18` field, or a non-zero `typ`/`sat`/`abs`/`neg` bit
faults with `ILLEGAL_INSTRUCTION` (code 1); a predicate-false fence retires as
a no-op. Every legal order (`RELAXED`, `ACQ`, `REL`, `ACQ_REL`) is
conservatively implemented as an `ACQ_REL` fence at its scope; a stronger fence
is always a permitted implementation.

The issuing warp enters `sFence` and holds the instruction live until its
scope's ordering point is reached:

1. **CTA.** Wait until every LSU slot and the texture unit are idle and the
   issuing warp's scoreboard entry is clear. Every global and shared access
   retires through that path, so a prior `STS`/`LDS` is ordered at the
   shared-memory port and a prior `STG`/`ATOM` has reached the write-through
   L1D and the L2. The wait is bounded by two in-flight slots plus the
   single-outstanding arbiter.
2. **GPU and SYS.** After the CTA drain, assert `gpuFenceReq` to the top. The
   top joins the existing single-outstanding L2 flush sequencer: the L2 stops
   accepting device requests, drains its slots, MSHRs and external writes,
   writes back every dirty line, then pulses `gpuFenceAck`. The ack also
   broadcasts an L1D invalidate to every CU; a per-fill epoch stops a
   pre-fence fill from revalidating a stale line. Only then does the warp
   advance. `SYS` is identical to `GPU` in this single-device domain: the
   backing store is the system point of coherence and there is no host cache
   to invalidate.

**The guarantee (intended).** After a `MEMBAR.ACQ_REL.GPU` retires, every prior write by
the issuing warp is in the L2 and, for a dirty line, in the backing store.
A later access by any GPU warp to the same address misses any stale L1D copy
(one-cycle broadcast invalidate) and observes that write, or a later write in
the coherence order. `MEMBAR.ACQ_REL.CTA` orders the issuing warp within its
workgroup through the shared LSU/L1D/shared-memory path without an L2 flush.
The fence is bounded by the L2 geometry (4096 lines, four MSHRs, one external
writeback per dirty line) and by the single-outstanding arbiter; there is no
unbounded queue or spin loop. The first increment conservatively routes every
legal scope through the GPU handshake (a stronger fence), so a CTA fence also
pays the L2 flush. A GPU/SYS fence request that arrives while another L2 flush
is in flight stays pending and is covered by a second flush.

**Status.** This increment passes the RTL fence gate. The earlier integration
bug was the PC handoff happening at the *end* of the wait: the fetch pipeline
saw the old PC, re-fetched the MEMBAR, and skipped or mis-executed the first
post-fence instructions (SB observed `(256,256)`). The fix routes the fence
through the existing memory FSM (`fenceActive`, which owns every LSU slot) and
advances the PC when the fence starts, so the memory retire path releases the
next instruction at the correct address with no re-fetch race. `MEMBAR` now
waits for every slot (and the queue/in-flight request) to drain, so a
concurrent warp access parks the warp until the LSU is free. A second bug
surfaced with the two-slot LSU: the park path fell through to the generic
control PC advance, silently skipping the fence. `MEMBAR` is now excluded from
that epilogue, so a parked fence keeps its PC and retries until every slot has
drained. MP/SB both observe permitted outcomes; the fence
request, L2 flush and counters are visible. The 16-bit timeout remains as a
bounded fail-safe.

**What this is not.** The L2 is still a single write-back cache, not a MESI
protocol; L1Ds are invalidated on a GPU fence rather than kept coherent, and
there is no per-line sharing state. The CU can have two warp memory
instructions live (G3.4) but each global/shared request port and the top-level
arbiter still presents one request at a time.
The weak model proper (a full production weak/TSO memory model, all-width
scope-aware visibility and a coherent multi-CU cache protocol) remains G4.3
work; the G4.3 increment makes the fence real and litmus-checkable on the
bring-up single-L2 design. In the default build class-7 scoped
`LDG`/`STG`/`ATOM`/`RED`/`ATOMS` words are still not decoded by the RTL (they
fault, code 1) and every legal fence scope takes the conservative GPU
handshake; the opt-in `weakMemory` profile adds a bounded scoped slice (§3.4b).

**Evidence.** `python3 tests/run_fence_sim.py` runs two-warp MP and SB programs
with v1 stores/loads/atomics and GPU-scope fences, plus a directed
producer/consumer program (store, `ATOM.ADD`, fence, flag, acquire-side fence)
and its CTA-scope twin. It checks the permitted/forbidden outcome sets from
`tests/litmus/corpus.py`, exact values (writer data and atomic visible), the
top-level `smsp__membar_gpu_ops`/`smsp__membar_gpu_wait_cycles` counters, and
illegal scope/reserved-field faults against the reference model, and verifies
that the default profile still rejects class-7 scoped loads with code 1.
Measured numbers are in [`06-verification.md`](06-verification.md) §9. The
full 54 variant emulator corpus remains in `tests/litmus/`; the default RTL
runner covers the subset the default CU can execute.

### 3.4b Bounded opt-in scoped ordering/visibility slice (G5.xd)

**Profile and scope.** `AuroraConfig.weakMemory` (`AURORA_WEAK_MEM=1`,
separate `build/rtl-weakmem` / `rtl-blocks-weakmem` /
`obj_dir_weakmem/aurora_sim` profile) adds a deterministic, opt-in bounded
weak-ordering/visibility slice. It is restricted to **one CU × four resident
warps**, physical global addresses (`useMmu=false`) and the default serial
64 B L2 path; other profile combinations reject at elaboration and in
`scripts/build_sim.sh`. The default profile is bit-for-bit behaviorally
unchanged (1 CU × 2 warps, class-7 scoped forms fault code 1, every legal
fence takes the conservative GPU handshake). No new MMIO window is added.

**Decode and validation.** Class-7 opcodes 16..20
(`LDG`/`STG`/`ATOM`/`RED`/`ATOMS` with explicit scope/order in
`abs_a/neg_a/abs_b/neg_b`) map onto the existing memory execution/LSU/L1/L2
path. The slice supports 32-bit (`U32`/`S32`) scoped `LDG`/`STG` and the
existing 32/64-bit scoped atomics (`U32`/`S32`/`U64`, unsigned/signed MIN/MAX
via type bits only; `.S64`/`sat=1` is reserved for scoped forms per §9.6).
Unsupported scope 3, non-zero reserved `sat`, invalid load/store orders
(loads accept `RELAXED`/`ACQ`; stores accept `RELAXED`/`REL`), non-zero
reserved `rd`/`rc`/`rd_uni` fields, 8/16/64/128-bit scoped load/store
widths, 8/16/128-bit atomics, non-zero atomic byte offsets, and all legacy
illegal `MEMBAR` fields fault with `ILLEGAL_INSTRUCTION` (code 1) loudly. A
raw class-7 scoped word remains illegal in the default profile.

**Store buffer and visibility window.** Each warp owns a bounded two-entry
FIFO of whole store instructions (`WeakStoreEntry`: per-lane address, 32-bit
data, lane mask, type, scope). `STG.RELAXED.<scope>` enqueues into the FIFO
and retires immediately (no LSU slot); when the FIFO is full the warp parks
while the drain engine flushes the oldest entry through a normal LSU slot. A
load from the same warp whose word address overlaps any buffered store drains
the FIFO until no overlapping entry remains, preserving per-lane same-address
coherence. Buffered stores drain at FIFO overflow, release operations,
release-capable fences, or kernel end (the done latch waits for all FIFOs and
the drain engine to empty). `STG.REL.<scope>` is not buffered: it first
drains the issuing warp's FIFO and then commits through the normal store
path. Emitting `ATOM`/`RED`/`ATOMS` (any order) flushes the warp FIFO before
the RMW for release-bearing orders, and the existing single-outstanding
serialized LSU/L1/L2 RMW path keeps all atomics sequentially consistent at
device scope. An acquire-bearing atomic (`ACQ`/`ACQ_REL`) additionally
performs the acquire visibility step before issuing the RMW.

**Acquire visibility and CTA-vs-GPU ordering points.** For `LDG.ACQ.<scope>`
and acquire-bearing atomics the core pulses a CU-local L1D invalidate
(`weakLocalFlush`, wired to the existing non-coherent L1D flush input) and
waits a small fixed window before issuing the operation; the L2 remains the
point of coherence, and release stores have already drained write-through to
it. Fences in the opt-in profile implement real order bits from
`MEMBAR.imm18[4:3]` (0=`ACQ_REL`, 1=`RELAXED`, 2=`ACQ`, 3=`REL`):
`RELAXED` retires as a no-op; `REL`/`ACQ_REL` drain the issuing warp's store
buffer; `ACQ`/`ACQ_REL` acquire the visibility point. `CTA` fences complete
at the local CU ordering point (drain + local L1D invalidate, no top-level
handshake) while `GPU`/`SYS` fences continue through the top-level single
outstanding L2 drain/writeback and all-CU L1D invalidation handshake. The
public counters `smsp__membar_gpu_ops`/`wait_cycles` therefore distinguish
CTA from GPU/SYS fences in this profile. Default-profile fence behavior and
all v1 atomics are unchanged.

**Model and bounded gaps.** The independent operational store-buffer model
`tests/litmus/weak_model.py` exhaustively enumerates permitted outcomes for
MP/SB/IRIW, the added LB/WRC cases, canonical seq_cst MP/SB, and seeded
random programs, and `tests/litmus/weak_cases.py` emits matching AISA
programs. The model exposes three semantics: `sc` (one global memory),
`tso` (bounded FIFO per-thread store buffer with same-address forwarding,
release flush and acquire/fence ordering), and `weak` (the conservative
bounded store-buffer slice). In this bounded single-CU slice `tso` and `weak`
coincide (the model treats the weak store buffer conservatively as FIFO
store-store ordered), and a relaxed SB weak outcome `(0,0)` is permitted while
seq_cst MP/SB forbid the same outcomes as `sc`. `seq_cst` is explicitly
lowered to release-on-store/acquire-on-load/full-fence semantics in the
operational model and through the AISA `ACQ_REL`/`ACQ`/`REL` tokens in
`weak_cases.py`; the class-7 ISA has no separate `seq_cst` token, so this is
the documented bounded stand-in. Scope/order/field validation rejects
non-relaxed unscoped v1 loads/stores, invalid field combinations and unknown
models/scopes. This slice is **not** a production weak/TSO
model: it is single-CU with a single shared write-through L1 and one L2 point
of coherence, so the classical IRIW disagreement (`r1=1,r2=0,r3=1,r4=0`) is
forbidden even in relaxed mode (the narrower multi-copy-atomic behavior is an
honest gap relative to the v2 spec's general weak model). Stores are FIFO
ordered per warp (TSO-like store-store order), so MP's relaxed weak outcome
`flag=1,data=0` is not produced; the demonstrated weak-only witness is SB
`(0,0)` with relaxed stores. Scoped 64-bit load/store, sub-word/128-bit
widths, `.S64` scoped atomics, and multi-CU/multi-slice visibility are
rejected/out of scope. `SYS` equals `GPU` in this single-device domain.
Evidence is in [`06-verification.md`](06-verification.md) §9; the bounded
weak RTL differential re-run in batch 13 passed 95 checks with 3 weak-only
canonical outcomes on the existing opt-in weak simulator (no RTL change).

### 3.4a Bounded coherent I/O invalidation and fence broadcast (G4.4.4a)

The GPU's L1D/L1I/TMU caches are not continuously coherent; the L2 is the GPU
point of coherence and the G4.3 host aperture only cleans/invalidates L2
lines. **G4.4.4a** adds an opt-in bounded coordinator (`CohIoCoordinator`,
`AuroraConfig.cohIo`, `AURORA_COH_IO=1`) for explicit host-ordered
cross-engine coherence maintenance across the CP, CU (all L1D/L1I/TMU caches),
MCU (device IOMMU) and DMA (copy) masters. It has its own disjoint host window
`COH_IO_*` (`0x25a0..0x25ff`) documented in `docs/mmu-integration.md` §11.

A command descriptor carries an explicit domain (`0..3`), request epoch
(`8` bits) and master mask, plus one of three commands: `INVALIDATE` (drop
selected local caches without touching L2), `FLUSH` (write back dirty L2
lines to the backing store, then drop selected local caches) or `FENCE`
(same L2 writeback/invalidate ordering plus publication of the captured
32-bit `FENCE_ACK` sequence). The coordinator dispatches one participant at a
time in fixed order **CP -> CU group -> MCU -> DMA** and waits for each
ordered acknowledgement: CP flushes its CP-VM TLB/PWC and acknowledges when
idle; each CU pulses L1D/L1I/texture invalidates and acknowledges after the
flush and idle; the MCU flushes its device-IOMMU TLB/PWC; the DMA has no data
cache but waits until both copy queues are quiescent. A command only completes
after every selected master acknowledged (and the L2 flush, when requested,
completed); the CU ack is held while a CU is busy so a host command can be
observed parked on active master CU without advancing later participants.
`COH_IO_LAST_FAULT`/`LAST_COMPLETION`/`EPOCH` and per-master `ACK_*` counters
give exact evidence, including timeout/retry/terminal faults and L2-flush
timeout (master id 5). Per-domain stale epochs retire commands with
`epoch <= domainEpoch` with zero traffic. Unsupported commands (3), empty or
out-of-range master masks, unsupported domains (`4..15`) and reserved
descriptor bits reject loudly with distinct fault codes and no queue
movement. Reset leaves `CTL.bit0=0`; flag-off builds instantiate no
coordinator, add no CU/DMA ports, read all window words zero and ignore
writes, so every existing cycle and ABI contract is unchanged.

**Evidence.** Independent model `tests/test_coh_io_model.py`; directed
Verilator bench `tests/cohio/run_coh_io.py`; full-RTL differential
`tests/run_coh_io_sim.py` (L2 writeback visibility pre/post backing dumps, CU
stale-line invalidation with an async spinning kernel, no-CU-invalidation
negative, ordered-ack stall behind a running CU, FENCE sequence, stale epoch,
timeout/retry/terminal fault and default-zero host window). See
`docs/06-verification.md` for exact commands/results.

**G4.4.4b** makes the MCU shared path participate in the central drain-and-
invalidate shoots: table reload/`IOMMU_FLUSH`/`IOMMU_FLUSH_PASID` pulse the
shared flush-all/by-ASID controller and host/CP/CU/graphics flush controls
invalidate MCU entries in the same TLB/PWC.

**Honest gaps.** This is a bounded maintenance coordinator over the existing
single-L2 path, not a coherent fabric: no per-line ownership/sharing protocol,
no CPU-cache/peer-device coherence, no PCIe-class ATS/PRI page-request
transport (the opt-in bounded local `AtsPri` service in §3.4b is a local
validation/response/invalidation slice, not a TLP/host-IOMMU transport), no
full scanout translation, no 48-bit
VA/four-level container, no two-stage translation on CP/CU/MCU, no DMA/copy
or scanout translation, and no weak/TSO visibility model. FLUSH and FENCE
share the same L2 writeback+invalidate path (FENCE additionally publishes its
sequence and has its own counter); the CU-group handshake supports multiple
CUs but only the default 1-CU build is exercised by the full-RTL differential.

### 3.4b Bounded ATS/PRI page-request and invalidation service (G4.4.4c)

**G4.4.4c** adds an opt-in bounded local ATS/PRI-style service (`AtsPri`,
`AuroraConfig.atsPri`, `AURORA_ATS_PRI=1`, separate profile requiring
`sharedMmu` and `tlbInvalidation`) with host window `ATSPRI_*`
(`0x28c4..0x28ff`) documented in `docs/mmu-integration.md` §14. A
four-entry FIFO accepts PRG page-request descriptors and PRGI
page-request-group invalidation descriptors. The descriptor carries opcode,
access (read/write/exec), permission bits (R/W/X/U), request/response form,
PRGI scope (global/VMID/ASID/VA-range), 9-bit ASID, 8-bit VMID, user
privilege, a low 39-bit canonical 4 KiB-aligned VA range of 1..64 pages, a
wait timeout and a retry budget. Validation rejects disabled doorbells,
unsupported form/opcode/access, malformed descriptor/range, bad permissions,
privilege mismatch, denied access and queue-full loudly with exact
`LAST_FAULT` evidence and no queue/sequence movement.

PRG descriptors produce head-only FIFO-ordered responses through the modeled
response handshake; hold/backpressure cycles are counted and expire into
timeout/retry or a terminal response-failure fault. PRGI descriptors emit
global/VMID/ASID/VA-range invalidation pulses into the same CP/CU/graphics/
SharedMmu/device-IOMMU flush paths as `TlbInvalidation`, wait for the
consolidated device-IOMMU/shared applied-flush acknowledgement while counting
drain backpressure, and suppress stale non-global descriptors queued behind a
completed global invalidation. `TlbInvalidation` owns start priority
(`startBlock`/`invActive` serialize the two queues) and `AtsPri` waits for its
own response/flush completion in order. Reset leaves `CTL.enable=0`; flag-off
builds instantiate no module, add no ports, read the window zero and ignore
writes, preserving every default cycle/ABI contract. PRG is a bounded local
validation/response service (no page-table walk or translated address); there
is no PCIe TLP transport, real host IOMMU, 48-bit VA or scanout translation.

**Evidence.** Independent cycle-level model `tests/atspr/model.py` + unit
tests `tests/test_atspr.py`; directed Verilator bench
`tests/atspr/run_atspr.py`; full-RTL model differential and wired flush/DTLB
coordination in `tests/run_atspr_sim.py`; details in
`docs/06-verification.md`.

### 3.5 L1D v2 (G3.5 first increment)

`L1D` in `Memory.scala` is **32 KiB, 2-way set-associative** (256 sets at
64 B x 2), with exact LRU replacement, **two 32-byte sectors** per line and a
per-sector valid mask. The default line stays **64 B**: the L1/L2 ABI moves
exactly one 512-bit line per fill or strobed line write. The bounded **G3.5d
sector-fill MSHR** option (`AuroraConfig.sectorFill`, `AURORA_SECTOR_FILL=1`,
default false) is layered over that path, and the bounded **G4.2g.4 opt-in
128 B line mode** (`AuroraConfig.l1LineBytes=128`, `AURORA_L1_LINE=128`) layers
128 B / four-sector lines over the same 512-bit beat transactions:

* **Misses and MSHRs.** `AuroraConfig.l1MshrEntries` (default 4, minimum 2)
  tracks line fills. A miss to a line already covered by an MSHR merges
  into that entry; a request that hits while any fill is outstanding is
  serviced as hit-under-miss. A queued miss that cannot allocate an MSHR, or
  whose set has both ways reserved by in-flight fills, waits and counts
  `L1_MSHR_FULL` cycles. The external stream stays single-outstanding with one
  in-order fill/store/atomic at a time.
* **Request concurrency and reply order.** A small request queue lets the L1
  accept a new request while a fill is outstanding. `L1Resp` has no request
  id, so a small reply queue buffers out-of-order completions and returns them
  in request order; this preserves the existing LSU contract.
* **Sectors.** With the default `sectorFill=false`, a fill installs both
  sectors (the backing store always returns a full line); a read requires the
  sector(s) it touches to be valid, and the sector read/hit/miss counters
  expose the granularity even though fills are full-line. With
  `sectorFill=true`, a miss that needs one 32-byte sector installs and returns
  only that sector: `AuroraMemReq.sectorMask` selects requested/touched
  sectors, the external line ABI still moves one 64-byte line, and
  `AuroraMemResp.sectorMask` bounds which sectors a requester may install.
  Same-line MSHR merges take the union of requested sectors; a partially
  valid line is upgraded in place by filling only its missing sector(s)
  without evicting the existing sector; a merged same-line request that
  arrives after the fill was issued triggers one bounded follow-up replay for
  the still-missing sector(s) (`sectorReplays`). Concurrent same-line misses
  to different sectors coalesce to one external fill when they merge before
  fill issue (and in the L2, which widens the MSHR mask even after issue and
  installs the union from the full-line response). A read of an already-valid
  sector hits while the other sector's fill is outstanding (hit-under-miss).
* **Write-through and hazards.** Stores stay write-through and
  no-write-allocate. By default a write/atomic hit invalidates its line. Under
  sector fill it invalidates only the touched sector(s) and preserves the
  other valid sector; write/atomic/flush poisoning is tracked per sector, so
  an in-flight fill still returns its data to the requests that precede the
  write but installs only the unpoisoned requested sectors. A subsequent
  access to a poisoned sector misses and refetches, so stale data cannot
  survive. Flush drops all sector-valid bits and poisons every in-flight fill.
* **Counters.** Read misses, write hits, sector reads/hits/misses, evictions,
  MSHR allocations/merges/full cycles and hit-under-miss are in the aggregate
  `0x1560` host window and in `aurora-prof`; the per-CU traffic counters stay
  in `0x0278..0x028c`. G3.5d fill/install/replay/partial-fill evidence lives in
  the disjoint `0x1d40..0x1d7c` window (`SECTOR_*`, see [perf](perf.md)) and is
  zero when the feature is disabled.

The directed `tests/l1/` bench covers hit/miss, both sectors, 2-way LRU
eviction, same-line merge, hit-under-miss, MSHR-full, write-through/write-hit
invalidation, the 512-bit line ABI, an atomic RMW and flush. The opt-in
`tests/sector/l1_sector_tb.cpp` bench covers partial one-sector fill/upgrade,
same-sector merge, different-sector coalescing behind a queued fill, valid-
sector hit-under-miss, late-merge replay, partial write/atomic invalidation,
per-sector write poisoning, flush poisoning and the line ABI.

**Bounded sector-fill contract and remaining limits (G3.5d).** The default
build keeps full-line fills and all checked-in cycle contracts (L1D 410, L1I
306, L2 1,064 cycles; smoke/G3 unchanged). With `AURORA_SECTOR_FILL=1`,
`AuroraMemReq.sectorMask` selects requested/touched sectors and
`AuroraMemResp.sectorMask` authorizes only the sectors a requester may
install; the external memory ABI still transfers one 64-byte line per fill
and one strobed line write per writeback (no sector-granular external DRAM
bandwidth). L1D coalesces different-sector same-line misses into one fill
when they merge before the op issues; a late sector merge after fill issue
uses one bounded replay fill for the missing mask. L2 widens a same-line MSHR
mask before fill response and installs the union from the full-line payload,
so concurrent same-line different-sector reads issue one external fill. One
line-tagged MSHR carries a sector mask (not a separate MSHR per sector),
write-back L1D/tag-data banking remain open (the opt-in 128 B L1D line mode is
described below), and ECC scrub writebacks are masked to
valid sectors so unrequested sectors are never overwritten. Integrated
vecadd/SAXPY/shared-reduce/coalescer/L2/random-memory runs are unchanged in
data; the larger L1 is why `l2_bench` now uses a 48 KiB working set (§6.1 of
docs/perf).

**G4.2g.4 opt-in 128 B L1D line mode (default unchanged).** With
`AuroraConfig.l1LineBytes=128` (`AURORA_L1_LINE=128`, separate `-l1line128*`
RTL/block/object build directories), the L1D geometry becomes 128 sets x 2
ways x 128 B lines with four 32-byte sectors; the external L1/L2 ABI is still
one 512-bit / 64-byte transaction. A read miss issues two ordered fill beats
to low `line+0` then high `line+64` (contiguous in the bounded op queue,
`SECTOR_L1_*` still reports `SECTOR_CFG.sectors_per_line=4` through the
existing window), installs each received beat's sectors, and wakes waiters
whose requested sectors are covered; a 64-byte `L1Req.line` request addresses
the low/high beat selected by `addr[6]`, and `L1Resp.lineData` returns that
beat from the cached 128-byte line. `l1MshrEntries` (still 4) track the full
128-byte line: same-line misses merge their required-sector masks, a partial
line with the same tag upgrades in place preserving valid sectors, late
merges trigger bounded low-to-high follow-up beats (or single-beat re-issues
under sector fill), and hit-under-miss continues to be served while fills are
outstanding. L1D stays **write-through / no-write-allocate** and therefore
clean (`dirty` is structurally zero; there are no L1 writebacks): writes and
atomics enter the external stream in order, invalidate and poison only the
touched 32-byte sector(s) of an existing 128-byte line or in-flight fill, and
leave the remaining sectors valid and clean. Flush/invalidate epochs drop all
sector-valid bits and poison all four sectors of in-flight fills, so a
pre-flush fill replies to its original waiters but never re-validates a line;
the bounded 4-entry request queue and reply queue provide backpressure and
in-order replies. The opt-in profile coexists coherently with `sectorFill`
when the L2 remains 64 B (beat-local sector masks/touched sectors map to the
two 32 B sectors of each 64 B L2 line) and with G4.2g.2 128 B L2 lines when
sector fill is off (the two L1 beats hit the low/high 64 B half of one L2
line); unsupported combinations — L2 slices/pipe/banked/QoS, `memCtl`,
`useL2=false`, or 128 B L2 + sector fill — reject loudly at elaboration/build
validation. This is a bounded 128 B L1D line/fill contract over 64 B beats,
not a full write-back L1D or sector-granular DRAM protocol.


### 3.6 Texture unit memory and filtering contract (G6.6b–q)

The texture unit (`TextureUnit.scala`) is a read-only client of the memory
hierarchy through a per-CU 4 KiB 2-way 64-byte-line texture cache
(`TextureCache` in `TextureUnit.scala`, 32 sets, 2 MSHRs): every texel/block
fetch is a 64-byte line fill or hit, and `TMU_CTL` invalidates the cache. The
default build keeps this private per-CU cache and its exact cycle contracts.
Sampling uses
the exact Q16.16 fixed-point contract shared by the RTL, Python emulator,
RefBackend and TMU testbench (`docs/05-vulkan.md` §"cube/cube-array
contract"): point/bilinear/trilinear, 2×2 compare PCF, bounded rotated
elliptical anisotropy (1/2/4/8-tap budget, covariance eigenvector rotation
and minor-axis LOD; at most 8 bilinear sub-samples = 32 raw fetches per mip),
integer nearest-only fetch and bounded BC/ASTC decode all load only
addresses inside the descriptor's validated layer/mip geometry. Bounded 2D
arrays (1..64 layers) filter inside one layer; cube/cube-array descriptors
(6..60 face layers) map a direction to `face + cubeIndex*6` and, since
G6.6n, use seamless cross-face filtering: an out-of-face filter tap is
mapped to the adjacent face at the cube edge/corner with reoriented integer
coordinates, keeping `cubeBase = cubeIndex*6` fixed so taps never cross
cube-array layers. Bounded cube TLD gather (tap selector 0..3 in `ra+2`,
signed cube index in `ra+7`) uses the same face/seam mapping and reads one
gather tap per instruction, including raw-depth `D32_SFLOAT` compare
descriptors for `OpImageDrefGather`. G6.6o also uses the same seamless mapping for
implicit-LOD cube/cube-array shadow compare (`TEX.CUBE` opcode 9 with the
reference in `rc`); cube faces must be square and non-square cube descriptors
fault code 1 loudly. Single-tap nearest keeps face-edge clamping. The tap
mapping table, elliptical covariance/eigenvector/tap contract and cube
direction mapping are shared by the RTL (`TextureUnit.scala`), emulator,
RefBackend (`texture_cube_seamless_tap`, `texture_aniso_ellipse`) and TMU
testbench. G6.6p extends the same exact contract to 3D volumes and
shadow-compare sampling: `TEX.GRAD` on a volume reads the optional `rc`
register pair as `(ddx_w, ddy_w)`, scales them by the descriptor depth,
combines the UV ellipse taps with W taps selected from the W/minor footprint
ratio under a capped total of 4 sub-samples for linear filtering (at most 32
raw taps) or 8 for nearest filtering, and uses centred Q16.16 W offsets;
compare+anisotropy is enabled for depth formats (2D, array, cube/cube-array
and volume) with per-tap compare/PCF averaged by the same equal-tap weights.
Unsupported integer/BC/ASTC/TLD anisotropy, compare on colour, depth without
compare, compare with TLD/TXL, legacy cube-compare `TEX.GRAD` without `rc`,
non-cube `TEX.CUBE` and non-square cube faces fault code 1 loudly. Volume
descriptors still reject compression and bound depth to 1..256.

**G6.6q opt-in shared L1T cache (`sharedL1t`, `AURORA_SHARED_L1T=1`).**
`SharedTextureCache.scala` adds one bounded read-only set-associative cache
and MSHR pool shared by all CU TMUs instead of one private cache per CU. The
default geometry is 16 KiB, 2-way, 128 sets (64-byte lines), exact per-set
LRU, and 4 MSHR entries (`AuroraConfig.sharedL1tBytes/sharedL1tWays/
sharedL1tMshrEntries`; environment overrides `AURORA_SHARED_L1T_BYTES`,
`AURORA_SHARED_L1T_WAYS` in {1,2,4}, `AURORA_SHARED_L1T_MSHRS` in 2..8). Each
requester port sends a tagged request (`addr`, 8-bit transaction `tag`); the
service arbitrates round-robin with backpressure, serves cross-port hits and
hit-under-miss, merges same-line misses into shared MSHRs, and returns one
response per accepted lookup on the originating port with the echoed `tag`
and `src` port index. Per-port 8-entry response FIFOs and outstanding caps
backpressure requests instead of dropping them; a fill drains its tagged
responses one per cycle. The cache tag is the physical 64-byte line address
(`addr[39:13]`) plus set index (`addr[12:6]`); mip-level, layer and format
geometry is encoded in the sampler-computed base/offset address, so no extra
mip/format tag is required and distinct high-address tags never alias. The
service is retained across workgroup launches (so the wide 2-CU model shares
lines between CUs), and coherence is explicit: a global invalidate from
`TMU_CTL`, the host `L2_CTL` invalidate, or `L1T_SHARED_CTL` (host window
`0x1e80`, W1P bit 0) drops all lines/MSHRs; a host coherent-write aperture
drops the matching line; and a snoop of device writes leaving the merged
memory arbiter (COPY/FILL, STG, ROP image writes) drops the matching line.
An in-flight fill matching an invalidated line is poisoned so stale data is
never installed, while already-accepted pre-invalidate responses complete as
with the per-CU cache contract. Aggregate and up to four per-requester
counters live in the disjoint `L1T_SHARED_*` windows (`0x1e80..0x1ed7`,
`0x1f40..0x1f7f`; see `docs/perf.md`). The service supports up to 16
requester ports and is integrated for every CU's single TMU (fast 1-CU and
wide 2-CU models), and the opt-in physical 4-TMU profile can compose four
tagged physical-TMU requester ports per CU into the shared L0/L1T hierarchy
(G6.6s adds an opt-in bounded four-slice requester front-end over one
sampler/cache; G6.6q.3 adds a bounded shared read-only L0 texture line cache
over shared L1T; G6.6q.4b adds an opt-in translated texture tap path), while
the shared read-only L0 instruction-line cache landed opt-in in G6.6q.4a and
the coherent private-L1I-plus-shared-L0I hierarchy landed opt-in in G6.6q.4c;
the TMU's physical reads remain bounded by the descriptor fields like the rest
of the bring-up memory paths.

**G6.6s opt-in four-slice texture requester profile (`tmuSlices`,
`AURORA_TMU_SLICES=2|4` / `AURORA_TMU4=1`).**  The default remains one TMU
slice per CU (`tmuSlices=1`) with the unchanged single-TMU code path and all
checked-in cycle contracts.  The opt-in bounded front-end maintains 2 or 4
requester context slots per CU and assigns each texture instruction round-robin
to the next free slot (works with the default 2-warp fast CU as well as
4-warp configurations; up to `min(warps, slots)` instructions are concurrent).
Each slot has one request buffer and one response port in
`TmuSliceScheduler`; requests are accepted without drops, issued round-robin
into the existing shared `TextureUnit` sampler/cache (private per-CU 4 KiB
cache or the opt-in shared L1T service), tagged with the owner slot, and
responses are routed only to that owner with backpressure to the sampler.
Every texture request carries the complete decoded operands, so the sampler
produces the exact same texel, LOD, format/decode and fault result as the
single-TMU path; a single-slot fault response aborts the kernel cleanly while
drained in-flight responses are discarded.  This is a bounded requester breadth
slice: four requester context slots share one sampler datapath, not four
physical TMU pipelines.  Per-slot `reqs`, `resps`, `texels` and `faults` plus
aggregate request-stall, issue-wait and response-stall cycles are exposed in
the disjoint `TMU_SLICE_*` window (`0x2160..0x21bf`; see `docs/perf.md`).
Physical four-TMU/SM replication remains open; the opt-in bounded shared
read-only L0 texture line cache above landed in G6.6q.3, the shared read-only
L0 instruction-line cache landed in G6.6q.4a, and the coherent private-L1I plus
shared-L0I hierarchy landed in G6.6q.4c.

**G6.6q.3 opt-in shared read-only L0 texture line cache (`sharedL0t`,
`AURORA_SHARED_L0T=1`, requires `sharedL1t`).** `SharedL0TextureCache.scala`
adds one bounded top-level read-only L0 line cache layered in front of the
cross-CU shared L1T service. The default geometry is 2 KiB, 2-way, 16 sets
(64-byte lines), exact per-set LRU and 2 MSHRs
(`AuroraConfig.sharedL0tBytes/sharedL0tWays/sharedL0tMshrEntries`; environment
overrides `AURORA_SHARED_L0T_BYTES`, `AURORA_SHARED_L0T_WAYS` in {1,2,4},
`AURORA_SHARED_L0T_MSHRS` in 2..8). Each CU texture requester port (and thus
the four-slice requester contexts of that CU in the `tmuSlices` profile) sends
a tagged 64-byte line lookup (`addr`, 8-bit `tag`) to L0; hits and same-line
MSHR merges are shared across requester ports, hit-under-miss is supported,
and misses issue a single tagged downstream lookup to the shared L1T requester
port. Per-port 8-entry response FIFOs and outstanding caps backpressure
requests instead of dropping them, fills drain one tagged response per cycle,
and fill delivery/arbitration/downstream-request stalls are counted separately.
The tag is the physical 64-byte line address plus set index; format/mip/layer
geometry is encoded in the sampler-computed address, so no extra tag is
needed.

Coherence is hierarchical and explicit: host coherent-write apertures and
snooped device writes (STG/COPY/FILL/ROP leaving the merged arbiter) drop the
matching resident line in both L0 and L1T and poison a matching in-flight fill
so stale data is never installed while already-accepted pre-invalidate
responses complete as before; `TMU_CTL`, `L2_CTL` and `L1T_SHARED_CTL` global
invalidates drop both levels; `L0T_SHARED_CTL` (W1P bit0) drops only L0 so a
subsequent miss refills L0 from resident L1T lines without a new memory read
(if L0 has a downstream L1T lookup in flight, that response is still consumed
and discarded without install and counted in `fillPoisoned`, so the L1T
requester port never leaks an unconsumed response).
L0 is retained across workgroup launches, matching shared L1T, and its
downstream L1T sees one requester port while per-CU `PERF_CU_TMU_*` totals
reflect the top-of-hierarchy L0 port. The disjoint host window
`L0T_SHARED_*` (`0x2600..0x265f`, 24 words; see `docs/perf.md` §3.18b) exposes
geometry, aggregate requests/hits/misses/merges/MSHR-full/fills/evictions,
downstream L1T requests/bytes, global and host/device line invalidations,
invalidated lines, fill poisoning, hit-under-miss and response/L1T/arbitration
stall cycles. This is a bounded shared cache/line-buffer increment over the
existing single shared sampler datapath per CU (and its four requester
contexts); it is not cross-CU instruction caching, not physical four-TMU/SM
replication, not a fourth cache level with independent coherence transactions,
and the per-request tag/line ABI remains the existing 64-byte line path.
`sharedL0t=false` (the default) elaborates none of this, reads the window as
zero, and preserves the private per-CU 4 KiB cache, shared L1T-only profile and
every checked-in cycle contract.

**G6.6q.4a opt-in shared read-only L0 instruction-line cache (`sharedL0i`,
`AURORA_SHARED_L0I=1`).** `SharedL0InstructionCache.scala` adds one bounded
top-level read-only instruction-line cache shared by all CU instruction fetch
requesters. The default geometry is 2 KiB, 2-way, 16 sets of 64-byte lines,
exact per-set LRU and 2 MSHRs
(`AuroraConfig.sharedL0iBytes/sharedL0iWays/sharedL0iMshrEntries`; environment
overrides `AURORA_SHARED_L0I_BYTES`, `AURORA_SHARED_L0I_WAYS` in {1,2,4},
`AURORA_SHARED_L0I_MSHRS` in 2..8). Each requester port sends a tagged line
lookup (`addr`, 8-bit `tag`); the service arbitrates round-robin with
backpressure, serves cross-port hits and hit-under-miss, merges same-line
misses into shared MSHRs, and returns one tagged response (`line`, echoed
`tag`, `src` port index) per accepted lookup. Per-port 8-entry response FIFOs
and outstanding caps backpressure requests instead of dropping them, fills
drain one tagged response per cycle, and the cache is retained across
workgroup launches. The tag is the physical 64-byte line address plus set
index; the opt-in CU adapter turns each core `ICacheReq` (`paddr`/`pc`) into a
line lookup and extracts the requested 64-bit instruction pair from the
returned line, preserving exact fetch and in-order reply semantics.

In the flat G6.6q.4a profile the top-level service is the CU instruction-fetch
path: the per-CU private L1I is not elaborated and misses issue one tagged
downstream line lookup through `SharedL0ILineBridge` on a read-only memory
master appended to the merged arbiter/L2 stream. Coherence is explicit: host
coherent-write apertures and snooped device writes (STG/COPY/FILL/ROP leaving
the merged arbiter) line-invalidate matching resident lines and poison
matching in-flight fills so stale instructions are never installed while
already-accepted pre-invalidate responses complete; `L2_CTL` invalidate and
`L0I_SHARED_CTL` bit1 globally invalidate all resident lines/MSHRs/queues;
`L0I_SHARED_CTL` bit0 performs an L0-only invalidate. Both global and L0-only
invalidates drain/discard an in-flight downstream lookup without leak/install,
so the single-outstanding bridge never strands. The disjoint host window
`L0I_SHARED_*` (`0x2840..0x289f`, 24 words; see `docs/perf.md` §3.18c)
exposes geometry, aggregate requests/hits/misses/merges/MSHR-full/fills/
evictions, downstream line requests/bytes, global and host/device line
invalidations, invalidated lines, fill poisoning, hit-under-miss and
response/downstream/arbitration stall cycles. Default `sharedL0i=false`
elaborates none of it, keeps the per-CU L1I path, CU/block/top ABI and all
checked-in cycle contracts, and reads the window as zero. Unsupported
combinations (MMU/shared-MMU fetch translation, shared L1T/L0T, banked
RF/operand collector, scalar export, multi-slice TMU, wide ROP, TLB
invalidation, L2 extension/pipe/slices/sector-fill/memory-controller profiles)
are rejected loudly at elaboration and by the build profile guard. This is a
bounded shared L0 instruction-line service with one downstream line port, not
physical four-TMU/sampler replication, not MMU-translated texture addresses,
and fixed 64-byte lines remain. The separate `sharedL0iHier` profile below
adds the coherent private-L1I plus shared-L0I hierarchy without changing this
flat shared-L0I path or the default build.

**G6.6q.4c opt-in private-L1I plus shared-L0I coherence hierarchy
(`sharedL0iHier`, `AURORA_SHARED_L0I_HIER=1`, requires `sharedL0i`).**
`AuroraConfig.sharedL0iHier` (default `false`) turns the flat shared-L0I
profile into a bounded two-level fetch hierarchy: every CU keeps its coherent
private L1I (32 KiB, 2-way, 64 B lines, 256 sets, exact per-set LRU, four
MSHRs, same-line merges, hit-under-miss, ordered replies, and the existing
per-CU `ICacheReq`/`ICacheResp` contract), while L1I line misses cross a
per-CU `L1ISharedL0IAdapter` into one tagged requester port of the top-level
`SharedL0InstructionCache` (default 2 KiB/2-way/16-set/2-MSHR service above a
single read-only `SharedL0ILineBridge` line master). The adapter is
single-outstanding (matching the L1I serial external fill port), aligns the
64-byte line address, assigns/echoes an 8-bit tag, carries the returned line
back into the private L1I fill path, and replays any accepted L1I fill whose
L0 response is dropped by an L0-only/global invalidate so the L1I MSHR never
strands. Requester ports share the service round-robin; cross-port hits,
same-line MSHR merges, per-port 8-entry response FIFOs/outstanding
backpressure, hit-under-miss, single downstream fill drain/discard and
per-port tag/src echo are the same bounded service contract as G6.6q.4a.

Coherence and invalidation semantics are exact:
  * host coherent-write aperture events (`io.coh`, kind 1) and snooped device
    writes leaving the merged arbiter (STG/COPY/FILL/ROP, kind 2) line-
    invalidate the matching line in shared L0I and in every private L1I; a
    matching resident line is dropped and a matching in-flight fill/MSHR is
    poisoned at both levels, so pre-invalidate accepted requests still
    complete with their original line but stale data is never installed;
  * global invalidation from `L2_CTL` bit2 or `L0I_SHARED_CTL` bit1 drops all
    resident lines, MSHRs and L0I response queues in shared L0I and flushes
    every private L1I (clears resident lines and poisons in-flight fills);
    the bridge drains/discards any in-flight downstream line, and any accepted
    private L1I fill is replayed into L0I without installing in the poisoned
    L1I MSHR, leaving both levels empty for a fresh coherent refetch;
  * L0-only invalidation via `L0I_SHARED_CTL` bit0 drops shared L0I state and
    drains/discards its in-flight downstream line while preserving every
    private L1I; private L1I hits therefore continue without touching L0I, and
    an accepted private L1I fill dropped at L0I is replayed and installs from
    a fresh L0 fill;
  * L1I-only invalidation via `L0I_SHARED_CTL` bit2 (hierarchy builds only;
    ignored in the flat profile) flushes every private L1I (poisoning its
    in-flight fills) while preserving shared L0I resident lines, so private
    refills hit warm L0 lines without new downstream reads;
  * private L1I lines are retained across workgroup launches like shared L0I,
    with coherent invalidation (not launch) the mechanism that drops them;
  * both L0I and L1I invalidations use the existing `L0I_SHARED_*` window:
    `L0I_SHARED_CTL` reads back bit0 enabled, bits `[7:4]` requester ports and
    bit8 hierarchy-enabled. In the hierarchy profile the `L1I_V2_*` window
    reports the private L1I geometry/counters, while `L0I_SHARED_*` reports the
    shared L0I aggregate counters. No new MMIO window or register is added.

Unsupported hierarchy configurations reject loudly at elaboration/build:
`sharedL0iHier` requires `sharedL0i=true`, the 2-way private L1I
implementation, a power-of-two private set count >= 2 and 2..8 private MSHRs,
and inherits every shared-L0I profile exclusion (MMU/shared-MMU fetch
translation, shared L1T/L0T, banked RF/operand collector, scalar export,
multi-slice TMU, wide ROP, TLB invalidation, L2 extension/pipe/slices/
sector-fill/memory-controller profiles). The hierarchy is built in separate
`build/rtl-shared-l0i-hier`, `build/rtl-blocks-shared-l0i-hier` and
`build/obj_dir_shared_l0i_hier` directories; default `sharedL0i=false`,
flat `sharedL0i=true/sharedL0iHier=false` and every checked-in default cycle/
ABI contract remain unchanged. Honest limits: the full-RTL fast build
exercises one CU (the model/standalone service bench covers cross-CU
fairness/tags/merges over up to 16 requesters but no 2-CU wide hierarchy
Verilator build is claimed); it is a bounded read-only fill hierarchy with
fixed 64 B lines, one downstream line port, explicit snoop/maintenance
coherence, no physical four-TMU/sampler replication, no wave64 or wide 2-CU
claim, and no hardware directory/writeback coherence protocol.

**G6.6q.4b opt-in MMU-translated texture addresses (`textureMmu`,
`AURORA_TEX_MMU=1`, requires `useMmu`).** A 16-byte descriptor extension
(`descAddr+48..63`: root PPN, ASID, VMID, mode and magic `TEXM`) lets mode 1
translate each TEX/TLD/TXL (and shared tap-path) computed texture byte address
from a 64-bit Sv39 guest VA to a 40-bit physical address through the existing
per-CU MMU or A1d `SharedMmu` TLB/PWC/walker before the texture cache lookup;
mode 0 with an all-zero extension preserves physical descriptor-computed
fetches. Root, ASID and VMID all tag non-global TLB/PWC entries (global leaves
still match every tag), and MMU flush/ASID shootdown pulses also drop texture
and shared L1T/L0T cache lines so a leaf-PTE remap + flush refetches through
the new mapping; host/device coherent line invalidation continues through the
existing L1T/L0T hooks. Descriptor/format rejects (mode 2/3, reserved
extension bits, bad magic, non-zero mode-0 extension, compressed formats under
translation, or `TEX_MMU_CTL` disable) fault code 1 with no translation
request; translation faults map to the existing page-fault response code 3
with detailed walker code/VA/lane/ASID/VMID/CU evidence in the disjoint
`TEX_MMU_*` window (`0x268c..0x26bf`, 13 words; `TEX_MMU_CTL` bit0 enable
reset 1 in the opt-in build, bit1 W1P fault-valid clear). Default builds read
the window as zero, keep the per-CU cache, shared L1T/L0T profiles, physical
descriptor fetching, CU/block/top ABI and all checked-in cycle contracts
unchanged. Unsupported descriptor/format combinations are rejected loudly at
descriptor decode and configuration/build time; compressed formats are
physical-only in this bounded slice, descriptor fetch/LDC remains physical,
and physical four-TMU/SM replication and full nested CP/CU/DMA two-stage
translation remain open. The contract is in `docs/mmu-integration.md` §12;
evidence is recorded in `docs/06-verification.md`.

The flat device memory model is unchanged: no new address space, cache or ISA
instruction is introduced.  `robustBufferAccess` and
`VK_EXT_robustness2::nullDescriptor` are conservative compiler-side guards
over storage-buffer accesses.  Each load/store/atomic checks its
descriptor-relative byte range `[offset, offset+size)` against the 16-byte
constant-bank descriptor pair (`base`, `range`); in range it accesses the
bound allocation normally, otherwise the compiler selects either the
zero-filled load scratch or discard-only store scratch whose 64-byte device
addresses are published by the ICD at constant-bank offsets
`ROBUST_NULL_LOAD_ADDR`/`ROBUST_NULL_STORE_ADDR`.  A 64-bit or 128-bit vector
is valid only when its full width fits: any partial overlap yields an entire
zero vector for loads and discards the entire store; out-of-range atomics
operate only on discard scratch and return zero.  `offset` overflow is avoided
by checking `offset <= range && range - offset >= size` as unsigned 64-bit.
The simulator relocates both scratch addresses with the other device pointers,
so the host RefBackend and RTL SimBackend observe the same zero/discard bytes
and the same `LDG`/`STG`/`ATOM` instruction widths.

Null and unwritten descriptors (buffer or image) follow the same rule: buffer
descriptors resolve to zero base/range (all accesses out of range), storage
image descriptors to zero base/width/height/row pitch (loads zero, stores
discarded, `imageSize=(0,0)`), and sampled image descriptors to a valid 4 KiB
zero-filled device page described as a 1x1 nearest/clamp texture matching the
shader sampled type and array/cube/volume shape (shadow samplers use R8_UNORM
with compare NEVER, returning zero).  Fixed 2..32 sampled/storage image
descriptor arrays add no new memory model: sampled arrays select one of
consecutive 48-byte TEX descriptors with a dynamically uniform index (per-lane
non-uniform sampled descriptors still fault), storage arrays select one of
consecutive 32-byte descriptors per lane with bounded `LDC`+predicated `MOV`,
and out-of-range indices select a trailing null descriptor slot.  The zero
page and scratch allocations are lazily allocated device allocations released
at device destruction; no new MMIO window is required.  The only RTL change is
a SIMTCore fix that latches the uniform TEX/TXL/TLD descriptor address from the
active lane when the instruction issues instead of indexing the per-lane
operand vector by the descriptor register number; it adds no pipeline cycle
and leaves all default cycle contracts unchanged.

### 3.7 Banked register file and operand collector (G3.2/G3.1b, opt-in)

The default SIMT core keeps the original single logical vector register file
(32 GPRs per lane, 16 uniform registers, 8 predicates per warp) and monolithic
operand-read path: `AuroraConfig.rfBanks=1` and
`operandCollectorEntries=0` elaborate no collector state and preserve every
checked-in cycle contract. The opt-in profile is a separate build
(`AURORA_RF_BANKS=2|4|8`, `AURORA_OP_COLLECTOR_ENTRIES=1|2|4`,
`scripts/build_sim.sh` outputs `build/rtl-rf`, `build/rtl-blocks-rf` and
`build/obj_dir_rf/aurora_sim_rf`):

* **Banking.** A vector GPR address `addr` selects bank `addr % rfBanks`;
  each bank supplies one 32-lane register role per cycle. Uniform-file reads
  and the constant R0 do not consume a vector bank (they take the separate
  uniform/constant path and are counted in `RF_UNIFORM_READS`). Broadcast
  duplicate role addresses are still issued as roles in this bounded model;
  the collector scheduler grants the lowest-numbered pending role in each bank
  and counts every losing same-bank role in `RF_BANK_CONFLICTS` /
  `RF_CONFLICT_CYCLES`.
* **Operand collector.** With entries configured, the core may prefetch the
  next ready warp's instruction while another warp is in `sExec`. The
  prefetched warp is not the executing warp and must be `warpEligible` (active,
  not at a barrier, scoreboard-clear, not parked in a busy LSU/TEX path), so
  its PC, active/predicate masks, mask stack and GPR/UR values cannot change
  before it is consumed. Its source roles (`ra..ra+1`, `rb..rb+1`, `rc..rc+1`
  plus the 128-bit store `rb+2/rb+3` roles for memory ops and the EXIT source
  role) are decoded at prefetch response and read one-per-bank per cycle into
  captured per-lane operands. A ready entry is consumed directly into `sExec`
  when the scheduler picks the same warp/PC; a mismatched or stale entry is
  discarded. A warp that decodes a memory op while no LSU slot can accept it
  parks and retries through the normal fetch path; scoreboard/predication/
  divergence state changes only happen at execute and invalidate stale entries
  by PC comparison. `RF_CTL.bit0=0` disables the collector at run time and
  returns to the legacy fetch path with banked pair writes retained.
* **Banked pair writeback.** With `rfBanks>1`, 64-bit pair results
  (`IADD64`/`ISUB64`/`IMAD.WIDE`/`LEA.64`/class-7 pair ALU and the iterative
  `WIDE64` result) write their even/low and odd/high words through different
  bank write ports in the same cycle instead of using the legacy extra
  `sAluHi` cycle. The result is architecturally identical; `RF_BANKED_WRITES`
  counts the pair commits.
* **Evidence and limits.** `docs/perf.md` §3.20 defines `RF_CFG`, `RF_CTL` and
  the read/conflict/collection/issue/bypass/stall/discard/writeback counters
  at `0x20a0..0x20d4`; `sim/main.cpp` also emits the aggregate under
  `register_file` in the perf JSON. The standalone policy unit
  `RfCollectorUnit` (`RegisterFile.scala`) and `tests/rf/run.sh` exercise bank
  arbitration, uniform/R0 bypass, back-pressure and 120 seeded randomized
  role/conflict/collection patterns; the full-RTL differential
  `tests/run_rf_sim.py` compares the opt-in model against the default model
  and emulator on 64/128-bit windows, predication/divergence, two-warp
  scoreboard memory and pair-heavy ALU code. The feature is a bounded
  register-file/collector model (same 32 GPRs/lane, no physical 256 KiB RF, no
  dedicated scalar/uniform execution unit, no per-warp out-of-order execution,
  and the collector is not supported with `useMmu`/fetch translation); the
  default and wide shader-cluster models remain unchanged.

### 3.7b Opt-in 64-GPR/lane physical RF and wave64 execution (A3.4b)

`AuroraConfig.gprs` (default 32; opt-in 64), `lanes` (default 32; opt-in 64),
`rfWave64` (default false; selects the 64-lane wave64 profile and requires
`lanes=64`, `gprs=64` and `rfBanks>1`) and `rfBanks`/`operandCollectorEntries`
form the bounded A3.4b profile. The build knobs are `AURORA_RF_GPRS=64`,
`AURORA_RF_WAVE64=1`, `AURORA_RF_BANKS=2|4|8` and
`AURORA_OP_COLLECTOR_ENTRIES=0|1|2|4`; a separate profile directory is used
(`build/rtl-rf-g64w64b2e2`, `build/rtl-blocks-rf-g64w64b2e2`,
`build/obj_dir_rf_g64w64b2e2/aurora_sim_rf_g64w64b2e2` for the documented
2-bank/2-entry profile, optionally with an `AURORA_SCHEDULERS=2|4` prefix).
The default 32-GPR x 2-warp profile elaborates none of the extended fetch/RF
state or optional evidence ports; its cycle contracts, ABI and output corpus
are unchanged. No new MMIO window is added. The wave64 profile defaults to
`AURORA_SIM_OUTPUT_SPLIT=2000` and an `AURORA_VMEM_KB=60000000` GCC
address-space budget (other profiles keep `20000`/`28000000`) because its
64-lane register-file writeback produces one large generated C++ translation
unit; this changes only build resource handling, not hardware or ABI.

* **Physical storage and exact indexing.** Each resident warp owns
  `lanes x gprs` 32-bit physical registers: the opt-in profile stores 64
  registers per lane (`R0..R63`) for each 64-lane wave64 warp, with R0
  hardwired zero on reads and ignored on writes. The legacy 64-bit AISA v1 /
  v2-C encoding keeps its 5-bit `rd/ra/rb/rc` fields and therefore still
  addresses only `R0..R31`. The opt-in profile fetches 16-byte-aligned AISA
  v2-L 128-bit instructions as two sequential 64-bit L1I words (PC and PC+8,
  PC advancing by 16); its 8-bit fields validate `index < gprs` and reach
  `R0..R63`. Vector operands use aligned four-register bases `V0..V15`
  (`R4n..R4n+3`). Misaligned/truncated v2-L fetch, reserved marker/field bits,
  out-of-range register/vector bases and unsupported long classes fault code
  1. The bounded v2-L subset is scalar `IADD/ISUB/IMUL/MOV.S32` plus vector
  `VMOV/VADD/VSUB/VAND/VOR/VXOR`; long-word predication uses the high half's
  PE/PI/pred fields and the 64-lane predicate mask. v2-L memory/system other
  classes, and texture instructions in wave64 mode, reject loudly with fault
  code 1 rather than truncating lanes/registers.
* **Banked roles, collector and writes.** The collector entry and
  `RfBankReadScheduler` address width extends to 6 bits; a vector role address
  still maps to bank `addr % rfBanks`. One role per bank is granted per cycle
  (lowest role index first), same-bank losing roles replay deterministically
  on later cycles and increment `RF_BANK_CONFLICTS` /
  `RF_CONFLICT_CYCLES`; uniform-file reads and R0 bypass banks. Long
  instructions are prefetched through both 64-bit fetch halves and their high
  registers are captured per lane through the same collector entries (ALU
  roles 0/1 are `ra/rb`; vector roles 0..3 are the `ra` group and roles 4..7
  the `rb` group). `RF_CTL.bit0=0` returns to the legacy fetch path with
  long/high-register behavior retained. Scalar writes commit one word per
  lane; banked 64-bit pair writes commit even/odd words in one cycle for
  `rfBanks>1`; four-word vector groups commit through a deterministic per-bank
  write-port schedule (one word per bank per cycle, lowest word index first:
  one cycle with 4/8 banks, two cycles with 2 banks), skipping R0. `R0` remains
  hardwired zero and `RF_BANKED_WRITES` counts committed pair/vector words.
* **Wave64 metadata and scheduling.** In wave64 mode a warp has 64 lanes
  (`active`/predicate/reconvergence masks are 64 bits), `%laneid` is 0..63,
  `%tid.x` is `warp*64+lane` for a 1-D launch, `%warpid` is the resident warp
  index, and the existing per-warp scoreboard/barrier/scheduler shell operates
  over those wide masks. A 128-thread block maps to two 64-lane warps; a
  64-thread block maps to one active warp (the second resident warp has an
  empty active mask and counts as arrived at barriers). Wave64 mode is
  rejected loudly with `useMmu`, `useMMA`, `scalarExport` and non-banked RF;
  A2f checkpoint/restore requests reject with code 7; texture instructions
  fault code 1. The bounded `%lanemask`/warp-ballot registers retain their
  32-bit AISA destination width (low 32 lanes) and no 64-lane compiler
  lowering is claimed.
* **Evidence and limits.** The existing `RF_CFG` read at `0x20a0` extends
  bits 9/10 as `gpr64`/`wave64` (bit 8 remains collector enable, banks
  `[3:0]`, entries `[7:4]`), and no new MMIO words are allocated. The optional
  opt-in top debug ports (`rfWaveCfg`/`rfWaveStats`; absent from the default
  top ABI) are emitted as additional `register_file` fields in
  `aurora.perf.v1`: `gprs`, `lanes`, `wave64`, `banks`,
  `collector_entries`, `long_insts`, `long_alu`, `long_vec`, `high_reads`,
  `high_writes`, `vec_groups`, `vec_wb_cycles`, `rejects`. The standalone
  64x64 policy unit `RfWaveCollectorUnit` (`tests/rf/run_wave.sh`), independent
  model (`tests/rf/rfwave_model.py`), Chisel `RfWaveSpec`, and full-RTL
  differential (`tests/run_rfwave_sim.py`) prove 64-register x 64-lane
  storage, high-register reads/writes, bank conflicts, collector behavior and
  wave64 output exactness. This is a bounded opt-in functional/structural
  profile, not a 256 KiB/SM physical timing/area claim, a full v2-L memory/
  texture/MMA implementation, a compiler backend, or four physical SIMD32
  datapaths.

### 3.7a Opt-in scalar/uniform datapath and export bus (A3.2 branch slice)

The default profile elaborates none of this state (`AuroraConfig.scalarExport`
is false): the 16 uniform registers per warp stay a small side file and the
class-4 `UADD`/`USUB`/`UAND`/`UOR`/`UXOR`/`USHL`/`USHR`/`USAR`/`UEXP` words
fault as illegal instructions, preserving every checked-in cycle contract. The
opt-in profile (`AURORA_SCALAR_EXPORT=1`; separate `build/rtl-scalar`,
`build/rtl-blocks-scalar`, `build/obj_dir_scalar/aurora_sim_scalar`; rejected
with `useMmu`, `rfBanks>1` or `operandCollectorEntries>0`) adds:

* **Dedicated scalar lane.** `ScalarUniformUnit` is one 32-bit scalar ALU
  executing uniform instructions once per warp (not once per lane) with
  uniform register operands or a sign-extended 18-bit immediate; `UR0` reads
  zero and ignores writes. All reserved fields/type/saturation/predicate bits
  are rejected with fault code 1.
* **Ordered scalar export bus.** `ScalarExportBus` accepts one uniform word +
  16-bit tag + warp id per CU through a round-robin request port into a
  bounded 16-entry ring (metadata `{seq, cu, warp, tag}`, value word). Ring
  back-pressure stalls the owning warp and increments exact stall evidence;
  host mode validation accepts only mode 0 (scalar/uniform) and rejects
  unsupported modes with sticky fault/count/last-reject evidence. A disabled
  bus faults the export instruction with code 8 (`EXPORT_FAULT`) instead of
  silently dropping it.
* **Evidence and host window.** The disjoint `SCALAR_*` window
  `0x2480..0x24dc` (in the assigned 0x2480..0x24df reservation) reports
  capability/geometry, CTL/status, accepted/popped/occupancy/stalls/rejects/
  faults, last fault/reject, per-CU scalar instructions/reads/exports/stalls/
  instruction rejects/last info, ring head/tail and selected record
  meta/value, plus W1P pop/clear. Host writes validate reserved bits and
  unsupported modes loudly. `SIMTCore` exposes these counters only in the
  opt-in profile (`scalarPerf`), so the default CU ABI/perf bundle is
  unchanged. The feature is a bounded scalar lane/export observability path,
  not a separate scheduler, 64-register uniform file, per-lane fragment export
  bus or full weak-memory system.

### 3.7c A3.4c scale-out completion (64/128-GPR RF, wave64 memory/uniform, physical multi-scheduler SIMD, dedicated scalar/uniform scheduler)

A3.4c completes the bounded scale-out profile started by A3.4a/A3.4b without
changing the default 32-GPR x 2-warp wave32 profile, its ABI, MMIO windows or
checked-in cycle contracts. It uses only the existing `RF_*` and `SCALAR_*`
windows (no new MMIO; free `0x29c0..0x29ff` remains untouched).

* **64/128-entry physical RF.** `gprs` accepts 32/64/128 with banked RF
  (`rfBanks>1`, collector entries optional). The 8-bit v2-L register fields
  address `R0..R127` (`R0` hardwired zero); vector bases are 4-register aligned
  and cover `V0..V31` at 128 GPRs. `RfWaveCollectorUnit`/`RfCollectorUnit`
  parameterize 64/128-entry by 64/32-lane storage; `RfGen`/`RfWaveGen`
  elaborate the opt-in unit benches (`AURORA_RF_GPRS=128`), and the standalone
  Verilator bench `tests/rf/run_wave.sh` now compiles and runs the 128-GPR x
  64-lane (`g128b2e2`) profile alongside the 64-GPR `b2e2`/`b4e1` configs
  (`-DWAVE_GPRS=128` in `tests/rf/rf_wave_tb.cpp`, 7-bit role indexing,
  R0..R127 storage, high-register and directed/random bank-conflict checks);
  `tests/rf/test_rfwave.py` adds 128-GPR storage, V28..V31 alias and
  out-of-range rejects. Bank-conflict policy remains deterministic
  `addr % banks` lowest-role-first with per-bank writes; 64-bit pair writes
  commit even/odd words in one cycle for banked RF and vector groups commit
  one word per bank per cycle. Invalid register/vector indices (`>= gprs`,
  unaligned bases) fault code 1 before any write; 128-GPR + `useMMA`/`useMmu`
  reject loudly. The 128-GPR x 64-lane configuration is covered by the
  standalone RTL bench, Scala simulation and emulator/independent models; a
  128-GPR full-system `aurora_sim` profile remains deferred.
* **Wave64/v2-L execution datapath.** v2-L `VLD.128`/`VST.128` (`MEM` class 0/1,
  `.RELAXED/.ACQ/.REL` + scope validation) execute on the real 128-bit global
  memory path (64-bit base pair + signed imm32, 16-byte alignment fault 2,
  page bounds fault 3, four-register vector window), and an opt-in v2-L
  `UNIFORM` class covers `UR0..UR127` (`UMOV.S32`, `UADD.S32`, `USUB.S32`,
  `UAND.S32`, `UOR.S32`, `UXOR.S32`, `USHL.S32`, `USHR.S32`, `USAR.S32`,
  `UCOPY.S32`; `UR0` zero). Unsupported v2-L classes (FP/TEX/MMA/CTRL/MISC/
  SYSTEM/reserved ops/fields) fault code 1; wave64 TEX/MMA/checkpoint remain
  loud rejects. The Python emulator is parameterized by `lanes` (32/64),
  `gprs` (32/64/128) and `uniform_regs` (16/64/128) and executes the same
  memory/uniform semantics. RefBackend accepts `Kernel.lanes=64` with 64-bit
  lane/predicate masks and 32/64/128 GPR storage for compiled v1 AISA wave64
  kernels (including `%laneid`/`%warpgid`/`%tid.x`/`%warps_per_cta` and
  subgroup shuffle/redux), and loudly rejects v2-L long words (documented
  backend gap). The compiler gains an opt-in `CompileOptions.wave64` target
  that lowers `local_invocation_index`/`num_subgroups` with 64-lane warp size
  and rejects wide 64-bit-mask subgroup primitives (ballot/elect/broadcast-
  first/all-equal/reductions/scans) loudly; `Kernel.lanes`/`CompileResult.
  num_lanes` propagate through the ICD.
* **Physical multi-scheduler SIMD issue.** `schedulerSimd=true` (separate
  `AURORA_SCHED_SIMD=1`, `schedulers=2|4`, `warpsPerCU` a multiple of
  `schedulers` with at least one resident warp per slice) builds
  `MultiSimtCore`: one real `SIMTCore` slice per scheduler context, each with
  its own fetch/decode/issue/scoreboard/banked RF/operand collector/SIMD
  datapath. Resident warps are interleaved across slices
  (`slice = warp % schedulers`, matching the A3.4a shell), so every slice has
  its own local warp scheduler (RR/GTO over its `warpsPerCU/schedulers`
  residents) and may issue one instruction per cycle independently, while
  shared ports accept at most one request per cycle. A `CorePortRouter` per
  shared port (I-cache, D-cache, LDS, TEX) provides round-robin arbitration
  with in-order owner tagging and back-pressure; launch is broadcast; barrier
  arrival is coordinated across live slices (inactive/finished slices do not
  block); a fault aborts all slices; per-scheduler eligible/grant/issue/stall
  counters and aggregated CU/RF perf counters appear in `aurora.perf.v1`.
  With at least two active warps per slice the operand collector performs real
  prefetch/collection; one active warp per slice uses the documented bypass
  path (`collector_bypass`). Unsupported combinations (non-2/4 schedulers,
  warps not a positive multiple of schedulers, MMU, weak-memory,
  scalarExport, multi-slice texture) reject loudly. Build directories append
  `-w<warps>` when `warpsPerCU != schedulers` (for example
  `simd2-w4-u64-rf2e2`); the default `AURORA_WARPS == AURORA_SCHEDULERS`
  profile directories are unchanged. The independent model is
  `SimdSchedulerModel` in `tests/scaleout_model.py` (multi-warp per-slice
  local RR/GTO, fetch/decode/issue/scoreboard/collector, shared-port hazards,
  ages) and `tests/test_scaleout.py` adds multi-warp/random invariants; the
  full-RTL corpus adds `tests/programs/scaleout_simd_warps.s` (block 128,
  four warps across slices, LDS plus cross-slice barrier).
* **Dedicated scalar/uniform scheduler + 64/128-entry uniform file.**
  `uniformScheduler=true` (`AURORA_UNIFORM_SCHED=1`, `uregs=64|128`, separate
  from legacy `scalarExport`) builds one `UniformScheduler` per CU serving up
  to four physical slices (`N=schedulers`). Each slice stalls only its own
  warp in `sUniformWait` while the dedicated scheduler executes once-per-warp
  scalar/uniform ops on its own port (RR or GTO arbitration; one outstanding
  request per slice; export requests hold until the existing `ScalarExportBus`
  accepts; disabled bus faults code 8; malformed opcode/rd/export fields fault
  code 1; second request while busy is back-pressured and counted as a
  conflict). The uniform file is `64/128` entries per warp (UR0..UR63/127) with
  `UR0` hardwired zero; class-4 U-ops address UR0..UR15 and v2-L UNIFORM ops
  address the full 64/128 file. `SCALAR_CAP/CFG` report `uregs` (CFG bit1 flags
  the dedicated scheduler); the scheduler emits the same ordered export ring
  and `SCALAR_*` evidence. Existing `scalarExport` remains unchanged and
  mutually exclusive. `UniformSchedulerModel` in `tests/scaleout_model.py`
  models arbitration/op semantics/export/conflict rules independently.
* **Integration/characterization/default proof.** Build profiles are separate
  directories (`-DAURORA_SCALE_OUT=1`, optional `-DAURORA_UNIFORM_SCHED=1`,
  `-DAURORA_SCHED_SIMD=1`, `-DAURORA_SCHED_SHELL=1`, `-DAURORA_RF_WAVE=1`);
  the opt-in `scale_out` perf JSON object is `aurora.scale_out.v1` and
  reports `schedulers`, `warps_per_scheduler`, `scheduler_simd`, `lanes`,
  `gprs`, `wave64`, `uniform_regs` plus the existing scalar/export counters
  (all read from existing windows/optional top ports; no new MMIO). Default
  `build_sim.sh`
  exports defaults 0/16 and elaborates none of the wrapper/scheduler/128-bit
  long state. New CTest rows are `scaleout_config` (`ScaleOutSpec`),
  `scaleout_model` (`tests.test_scaleout`) and `scaleout_sim_rtl`
  (`tests/run_scaleout_sim.py`, skips 77 if the opt-in simulator is absent).
  `tests/run_scaleout_sim.py` checks the existing corpus word-exact vs the
  emulator, per-scheduler counter sums/geometry, shared-port stalls, RF/
  collector evidence, the uniform 64+ export corpus and wave64/v2-L corpus
  when that profile is built; default builds loudly reject the opt-in kernels.
  Honest gaps: no synthesis/area/timing/FPGA claim (only cycle/throughput
  counters and build wall/elaboration evidence); the 4-slice wrapper is a
  bounded physical-address profile (no MMU/texture-TEX for wave64), checkpoint
  remains slice-0 only and is not supported for scale-out claims (deferred:
  a wave64/multi-slice spill layout and coordinated quiesce were not added);
  wave64 compiler lowering covers v1 register instructions/metadata only
  (wide ballot/elect/reduction subgroup ops reject), RefBackend rejects v2-L
  long words and has no long-memory/uniform execution; 64-bit
  `%lanemask`/ballot destination width remains 32 bits; per-scheduler fetch
  queues are the existing per-slice `SIMTCore` fetch state machines over
  dedicated port routers, not a new out-of-order super-scheduler; the
  128-GPR full-system simulator and full 128-GPR wave64 combination remain
  deferred (standalone RTL bench/models cover the RF).

**G6.6r bounded 3D volume surface and ASTC LDR footprint breadth.** The 48-byte
TEX descriptor ABI and memory bounds are unchanged; the format word now spans
16..43 for all 14 standard 2D ASTC LDR footprints (even UNORM/odd sRGB, 16-byte
blocks, padded `ceil(w/bw) x ceil(h/bh)` edge grids). Compiler lowering adds
explicit `OpImageSampleExplicitLod` Lod (constant zero -> TEX, nonzero/dynamic
float -> TXL with `ra+2` Lod and `ra+7` W/layer) and Grad
(-> TEX.GRAD, including W gradients in `rc`) for 2D/array/cube/3D and compare
forms; integer formats remain constant Lod 0 only. Every fetch remains inside the
validated descriptor extent and ASTC block-row/column range. 3D shadow compare
is additionally exercised through the Vulkan ICD RefBackend/RTL path with a
patched SPIR-V `OpTypeImage` Dim=3D/Depth=1 fixture (real GLSL 450 still has no
`sampler3DShadow` spelling). ASTC HDR formats/block modes, 3/4 partitions and
non-standard footprints are rejected loudly; partial-footprint edges are
decoded from the full padded block grid and clamped only at image edges.

**G6.6r.2 bounded ASTC breadth and partial compressed copies.** The 48-byte TEX
descriptor format word now spans 16..59: the 14 standard 2D footprints (16..43)
plus eight bounded non-standard 2D footprints (44/45 6x4, 46/47 4x6, 48/49 7x5,
50/51 8x7, 52/53 9x8, 54/55 9x9, 56/57 11x9, 58/59 11x11; even UNORM / odd
sRGB; IDs 60..63 remain reserved and fault code 1). The shared exact integer
decoder (`AstcDecode.scala`, `astc.py`, `astc_decode.h`) adds generic 1/2/3
partition configuration (shared CEM or per-partition class/M bits with the
additional CEM bits below the weight stream, `hash52` three-partition selection
and per-partition endpoint offsets). At the G6.6r.2 slice four-partition blocks
were still loudly rejected; G6.6r.3 below adds their generic decode. Descriptor
flag bit 31 opts into a bounded ASTC HDR profile on even
ASTC footprint descriptors only (rejected on odd formats, non-ASTC formats and
with flag bit 0): HDR endpoint modes 2, 3, 7, 11, 14 and 15 plus HDR
void-extent blocks use the specification's exact integer LNS endpoint
unpacking, 16-bit interpolation, 16-bit LNS-to-FP16 conversion and a documented
saturating round-to-nearest FP16->UNORM8 conversion; LDR endpoints inside an
HDR-profile descriptor stay linear. At the G6.6r.2 slice this was explicitly a
bounded HDR-to-RGBA8 decode contract, not an RGBA16F/HDR float surface (G6.6r.6
below adds the bounded additive-ID RGBA16F readback/sampling slice); HDR
blocks/void-extents remain fault code 1 without bit 31. The memory bounds/alignment contract is
unchanged (16-byte blocks, block-row pitch and mip ladder). ASTC
`vkCmdCopyBufferToImage`/`vkCmdCopyImageToBuffer`/`vkCmdCopyImage` now accept
bounded block-aligned partial subregions (x/y block aligned, extent multiple of
the footprint or ending at the mip edge, optional block-aligned
`bufferRowLength`/`bufferImageHeight` padding, edge blocks copied padded, and
block-aligned image-to-image subrects); G6.6r.5 below extends the same
block-aligned partial contract to BC1..BC5. Non-aligned/misaligned/overlapping/
out-of-range copies are rejected loudly; compressed 3D volumes were rejected
at G6.6r.2/r.4 and **Batch 14 X1** now supports BC1..BC5 + standard-footprint
ASTC 2D-slice volumes while BC6H/BC7, non-standard/HDR ASTC volumes and
arrayed/cube compressed volumes remain loud rejects. Unsupported hooks: no new host MMIO
window, no new perf counter (existing TMU/cache counters count these fetches),
and default smoke/G3/cache cycle contracts are unchanged.

**G6.6r.4 bounded compressed 3D ASTC volume sampling.** The 48-byte TEX
descriptor and all memory bounds are unchanged (no new MMIO/perf window,
default cycle contracts unchanged). A volume descriptor (flag bit 28, base
depth in `MIP_COUNT` high 16 bits) may now carry a 2D-slice ASTC volume using
the 14 standard 2D footprints (format IDs 16..43, UNORM/sRGB, 16-byte blocks,
padded `ceil(w/bw) x ceil(h/bh)` edge grids per slice) with depth 1..256 and
depth-halving mips. Each mip packs `depth_i` z-slices at
`slice_size_i = pitch_i * block_rows_i`; sampling/transfer address z slices at
`mip_base + z*slice_size_i` and keep every block-row/column fetch inside the
validated descriptor extent. Non-standard volume footprints 44..59, reserved
IDs 60..63, HDR-profile volumes/HDR blocks, dual-plane volume blocks, BC
volumes and arrayed/cube volume flags fault/reject descriptor code 1 loudly at
G6.6r.4; **Batch 14 X1** extends the 2D-slice volume contract to BC1..BC5
(4x4 blocks, 8/16-byte blocks, block grid per slice) and keeps non-standard/HDR
ASTC, BC6H/BC7 and arrayed/cube compressed volumes loud.

**G6.6r.5 bounded BC1..BC5 block-aligned partial copies.** No new TEX
descriptor/flag/MMIO word or perf counter is added; the compressed-copy
geometry/strides reuse the existing block-row pitch and mip ladder contracts.
BC1/BC4 use 8-byte 4x4 blocks and BC2/BC3/BC5 use 16-byte 4x4 blocks
(BC1/BC2/BC3 expose exact-format UNORM and sRGB variants; BC4/BC5 UNORM). The
ICD `vkCmdCopyBufferToImage`/`vkCmdCopyImageToBuffer`/`vkCmdCopyImage` (+copy2)
accept bounded block-aligned partial subregions for BC1..BC5 2D/array images:
x/y offsets are multiples of the 4x4 block, extents are multiples of four
texels or end exactly at the mip edge (padded edge blocks copy the whole
compressed block), `bufferRowLength`/`bufferImageHeight` are 0 or block-
aligned multiples of four and at least the extent with padded row/slice
strides, `bufferOffset` aligns to the 8/16-byte block, and block-aligned
image-to-image subrects require matching format/type/layerCount (BC
UNORM<->sRGB and cross-BC-format copies reject loudly; no transcoding or
conversion). Full-mip BC copies keep the existing zero-offset/unpadded
behavior when requested; non-block-aligned/misaligned offsets, extents or
strides, buffer-offset misalignment, out-of-range regions, overlaps and
compressed array layer mismatches reject loudly with no partial mutation. BC
3D compressed volumes were loud at G6.6r.5; **Batch 14 X1** adds supported
BC1..BC5 2D-slice volumes (BC6H/BC7 and BC atomics remain loud).

**G6.6r.3 generic four-partition ASTC decode.** The shared exact decoder
(`AstcDecode.scala`, `astc.py`, `astc_decode.h`) now accepts 1, 2, 3 or 4
partitions (the 2-bit `Part` field values 0..3) within the specification's
18-endpoint-integer limit: four-partition shared CEM or per-partition
class/M CEM with the generic `3*N-4` extra bits below the weight stream
(8 bits for N=4), the 4-way `hash52` partition selector including the `d`
term, and per-partition endpoint offsets. It covers the same 14 standard plus
eight bounded non-standard 2D footprints, UNORM/sRGB variants and opt-in bit31
HDR profile, with 16-bit endpoint interpolation and the same fixed-point
filtering path. Four-partition blocks with dual-plane weights, blocks whose
endpoint modes require more than 18 endpoint integers, reserved footprint IDs
60..63, HDR blocks without bit31 and illegal/reserved encodings fault/reject
code 1 loudly. No descriptor format/flag word, host MMIO window, perf counter
or default cycle contract changes; existing TMU/cache counters count these
fetches.

**G6.6r.6 bounded ASTC HDR-profile RGBA16F readback/sampling slice.** The
48-byte TEX descriptor layout and all memory bounds/alignment are unchanged (no
new MMIO window or perf counter). Descriptor format words gain additive
internal IDs 64..77 mapping the 14 standard 2D ASTC footprints (64=4x4,
65=6x6, 66=8x8, 67=5x4, 68=5x5, 69=6x5, 70=8x5, 71=8x6, 72=10x5, 73=10x6,
74=10x8, 75=10x10, 76=12x10, 77=12x12; 60..63 remain reserved and 78+
reject). The shared exact decoder (`AstcDecode.scala`, `astc.py`,
`astc_decode.h`) implements HDR-profile LNS/HDR endpoint mode 2/3/7/11/14/15
plus LDR/CEM14-alpha endpoint decode to four IEEE binary16 words:
`lns_to_half` for LNS channels, exact integer round-to-nearest-even
`unorm16_to_half(C / 65536)` for LNS-off linear channels, raw half words for
HDR void-extent and `(c<<8)|c` expansion for LDR void-extent. A shared exact
integer `half_to_f32_bits` / `astc_half_to_f32` / `AstcDecode.halfToF32`
converts binary16 to binary32 bit-for-bit (signed zero, subnormals, Inf, NaN
payloads); the TMU/emulator/RefBackend nearest TEX/TLD output for these formats
is the resulting F32 bit pattern. The bounded slice accepts only 2D
single-layer descriptors with nearest filtering, one mip, no sRGB/trilinear/
compare/anisotropy/array/cube/volume flags and TEX/TEX.GRAD/TLD only; dual-plane blocks,
bit31 HDR-profile flag on additive IDs, reserved/non-standard formats and
mip/LOD/aniso/array/cube/volume combinations reject or fault descriptor/block
code 1 loudly. The RTL widens the internal format register to 8 bits and adds
`texAstcF16` plus 16-bit per-tap half capture; existing UNORM/sRGB/RGBA8 and
bit31 HDR-profile-to-UNORM8 paths, default cycle contracts and all TMU/cache
counters are unchanged. Additive IDs are internal descriptor IDs; **Batch 14 X1**
maps the 14 Vulkan ASTC HDR `*_SFLOAT_BLOCK` `VkFormat` tokens 1:1 onto them
(bounded 2D single-layer/single-mip nearest sampled/transfer; format queries
and invalid use rejected loudly). RGBA16F render targets and 3D ASTC block
footprints remain out of scope.

### 3.19 A5d bounded asynchronous COPY/FILL/list DMA engine

`DmaEngine.scala` (instantiated in `AuroraTop`) is a real independent 64-byte-
line memory master appended after every pre-existing master on the shared
memory arbiter, so its traffic reaches the same L2 point of coherence as the
CUs, CP, MCU, rasterizer and ROP without changing the round-robin order or
any default cycle contract while disabled. The host configures a physical
64-byte-slot descriptor ring (base/size/tail) and a 32-byte-aligned completion
ring (base/size), enables `DMA_CTL.bit0`, and rings `DMA_DOORBELL` with a
new 64-byte-aligned producer tail; the engine fetches each descriptor through
its own master, decodes the same COPY/FILL/list semantics as the CP
(`docs/cp-abi.md` §5.1 and §9.14, with DMA opcode bits `mode[9:8]` selecting
COPY/FILL), executes byte-exact memmove/FILL/list semantics through its own
`CopyEngine` instance/line port, and writes one little-endian 32-byte
completion record per attempted descriptor before releasing the ring head,
completion sequence, fence ack (`DMA_FENCE_ACK` counts contiguous successful
descriptors) and completion/fault/fence IRQ status. One descriptor executes at
a time in strict ring FIFO order; each line read/write and the completion
record use the same master so a record cannot precede its data writes.

The engine can make progress concurrently with compute/graphics execution
(the `DMA_OVERLAP_COMPUTE_CYCLES`/`DMA_OVERLAP_GRAPHICS_CYCLES` counters count
busy cycles while CU/CP compute or raster/ROP/assembler work is active), at
bounded safe points: ordering across engines uses the existing GPU-submission
and fence/coherent-host contracts, while concurrent accesses to the same live
range from a CU L1 and the DMA master remain unsupported (CU L1s are
non-coherent; launch fences invalidate them and host writes use the coherent
aperture). A5d adds no barrier; its COPY/FILL data lines can carry the
opt-in G4.2g.3 request policy hint (window-selected, descriptor/list/CQ
control traffic stays 0; the descriptor has no policy field). Translation is
not implemented and requests are rejected loudly (`0x5d`), descriptor/list
faults use the CP-compatible `0x57`/`0x58`/`0x59` codes with precise
address/access/list-index evidence, and configuration/doorbell errors use
`0x5e` with a field detail. A5d.3 adds a second independent ring/CQ/fence/
IRQ/fault context in `DMAQ_*` scheduled fairly per descriptor over the same
single serialized master; it does not add simultaneous descriptor execution,
hardware queue-vs-queue hazard detection (serialization prevents line
interleaving), or queue-1 translation/cache policy. Abort/disable-while-busy stop the active transfer
without advancing the ring head and latch an abort hold until `DMA_CMD` clear,
wipe clears runtime/counters while keeping geometry/enable, and soft reset
clears all registers. Evidence lives in the disjoint host window
`0x2200..0x22cf` (`docs/perf.md` §3.22) and in device-memory completion
records. The default disabled path emits no arbitration or memory traffic and
all legacy cycle contracts remain unchanged.

### 3.20 G6.9g/G6.9g.2 render-pass secondary command buffers, multi-subpass and MMIO

The bounded G6.9g/G6.9g.2 render-pass slice is host/ICD command-recording state
only: `vkCmdBeginRenderPass(...,
VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS)`, `vkCmdExecuteCommands`,
`vkCmdNextSubpass`/`vkCmdNextSubpass2` and per-subpass inheritance validate
render-pass/subpass/framebuffer state and expand accepted secondary draws into
the same RefBackend/RTL draw/ROP path as inline draws. G6.9g.2 multi-subpass
composition (1–4 subpasses, preserve lists, bounded ordered dependencies and
1× RGBA8_UNORM input-attachment sampling) performs attachment clear/load/store
in the existing linear image memory and lowers `subpassInput` reads to the
existing `TLD` texel-fetch path over the earlier colour attachment; subpass
transitions only issue a host memory fence and update tracked image layouts.
No new MMIO window, register or counter is allocated for either slice; the free
tail `0x22d0..0x22ff` remains unused and none of the active windows
(`TS_MMU 0x1d80..0x1def`, `ROP_WIDE 0x1ed8..0x1efc`, `ROP_WIDE2 0x20e0..0x20fc`,
`ROP_WIDE3 0x2660..0x2684`, `ROP_WIDE4 0x2720..0x274c`,
`ROP_ATOM 0x2540..0x258c`, `RF 0x20a0..0x20d4`,
`MEMCTL 0x19b0..0x19ff`, `DMA 0x2200..0x22cf`, `DMAQ 0x27e0..0x283f`,
peer reservations `0x20e0..0x21ff`, free reservation `0x2750..0x277f`) is touched. Unsupported
dependency/attachment forms, >4 subpasses, MSAA/non-RGBA8 input attachments
and dynamic-rendering secondary execution remain loudly rejected.

### 3.21 Batch-13 rptmux: render-pass, ASTC HDR RGBA16F and TMU/cache scale-out

The Batch-13 extensions keep the same memory layouts and add no MMIO window:
the free range `0x2a40..0x2a7f` is untouched, and no existing window changes
layout. **S3.1/S3.2** (`sw/vulkan/src/icd/icd.cpp`) add bounded core dynamic
`VIEWPORT`/`SCISSOR` state, partial render areas clipped for draws (CLEAR and
resolve phases with a partial render area are loud-rejected), inherited
render-area/viewport/scissor state in secondary command buffers, 1..8
subpasses, 1..16 non-overlapping partial 2D colour resolve rectangles, and
loud framebuffer/dynamic-rendering attachment and resolve image aliasing
rejection. Partial RTL resolves run the existing ROP resolve job into a scratch
destination and copy back only the requested destination rectangles, so pixels
outside the region stay untouched and exact-format host averages match the RTL
result. These are host/ICD command-recording and copyback changes only; the
same linear image memory, ROP job encoding and draw path are used.

**S3.3** adds additive internal texture descriptor IDs `64..77` (14 standard
2D ASTC footprints as nearest RGBA16F surfaces) and `78..91` (the same
footprints as bounded 2D-slice RGBA16F volumes) across the Python emulator,
RefBackend, Scala/Chisel TMU and RTL ASTC decoder. The decode rounds through an
exact integer LNS conversion to IEEE binary16 (`unorm16_to_half` /
`half_to_f32`), with nearest-only sampling, one mip level, 2D or volume
`TEX`/`TLD` and no sRGB/trilinear/compare/anisotropy/array/cube/profile flags.
Reserved IDs `60..63`, the out-of-subset BC6H/BC7 IDs `92..95` and true 3D
ASTC block footprints are loud rejections (no vendor tables or decoders are
included). `TEXTURE_FORMAT_MAX` is 91; the default RGBA8/BC/ASTC-LDR contract
and descriptor layout are unchanged.

**S3.4** (`AuroraConfig.physicalTmus`/`AURORA_PHYS_TMU=4`) instantiates four
independent `TextureUnit` samplers with four requester contexts. By default
they own private 4 KiB caches and arbitrate their line reads through one
deterministic round-robin, single-outstanding memory port
(`TmuPhysicalUnit`, `hw/src/main/scala/aurora/TmuPhysical.scala`). With
`sharedL1t` (and optionally `sharedL0t`/`sharedHier`) each physical TMU
bypasses its private cache and drives one tagged requester port (four ports
per CU) into the shared L0/L1T hierarchy; `physicalTmus=4` still requires
`tmuSlices=4` and rejects `textureMmu` and the private-L1I-over-shared-L0I
hierarchy. The existing four-slot `TMU_SLICE_*` counters (`0x2160..0x21bf`)
expose exact per-TMU request/response/texel/fault and stall counts (slot `i`
== physical TMU `i`). Per-TMU grants/wait/contention/grant/starvation/
max-wait-age evidence is exposed via the disjoint read-only `TMU_ARB_*`
window (`0x2a40..0x2a7f`, see `docs/perf.md` §3.18d; default/non-physical
builds read zero) as well as the optional CU output (`physTmuStats`). The
default `physicalTmus=1` profile is unchanged.

**S3.5** adds `AuroraConfig.sharedHier`/`AURORA_SHARED_HIER=1` to elaborate the
combined shared L0T/L1T texture hierarchy and shared L0I instruction hierarchy
in one build (default separate profiles still reject cross-combination). The
8-requester `SharedTextureCache8`/`SharedL0TextureCache8`/
`SharedL0InstructionCache8` wrappers preserve the default 4-port module names
and contracts, and 16-requester wrappers (`*16`) are defined in `TmuGen` for the bounded maximum-port scale-out contract (source/model checked; standalone elaboration not rerun). Multi-requester capacity/backpressure/FIFO
ordering, cross-port same-line merges, host/device/global invalidation,
in-flight fill poisoning and exact cache/requester counter sums are covered by
the 8-port standalone L1T bench and the 8/16-requester Python transaction
models. Default profile (`sharedHier=false`, 4-port caches, single TMU, 64 B
L2, cycle contracts smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, L1D 410/
L1I 306/L2 1,064) is unchanged.

**Batch-15 residual closure (G6.6q.4).** The combined
`AURORA_PHYS_TMU=4 AURORA_SHARED_HIER=1` profile (separate
`rtl-phys-tmu-shared-hier`/`rtl-blocks-phys-tmu-shared-hier`/
`obj_dir_phys_tmu_shared_hier` directories) connects four physical TMUs per CU
to four tagged ports of the shared L0T-over-L1T texture hierarchy while the
shared L0I instruction hierarchy remains active; `AURORA_SHARED_L1T=1` and
`AURORA_SHARED_L0T=1` with `PHYS_TMU=4` also map into distinct combined
profiles. The shared caches accept the per-CU port count (`numCU *
physicalTmus <= 16`), per-port stats map slot `i` to physical TMU `i`, and
`TMU_ARB_*` reports arbitration/contention evidence. Default and pre-existing
single-TMU profiles keep their original ABIs, window behavior and cycle
contracts. Honest limits remain: one physical fast CU, fixed four TMUs per CU,
flat shared caches with explicit maintenance/snoop coherence (no hardware
directory/writeback coherence), and wide 2-CU physical/shared top builds are
deferred to configuration/model/standalone evidence rather than a built
Verilator wide simulator.
### 3.22 Coarse memory/coherence/DRAM fabric slices (S5.1–S5.5, opt-in)

The coarse `memfabric` profile (`AuroraConfig.memFabric` /
`AURORA_MEMFABRIC=1`, separate `build/rtl-memfabric`, `rtl-blocks-memfabric`,
`obj_dir_memfabric/aurora_sim_memfabric` directories) enables five bounded
slices together while leaving every default profile, default block ABI and
cycle contract unchanged. The disjoint evidence/control window `FABRIC_*`
(`0x2ac0..0x2aff`, 16 words, end `0x2b00`) is the only new MMIO range; it is
inert/zero when not built and is disjoint from L2X (`0x2420..0x247f`), MEMCTL
(`0x19b0..0x19ff`), MEMHINT (`0x28a0..0x28c3`) and COH_IO
(`0x25a0..0x25ff`). `FABRIC_CAP=0x0000011f`, and `FABRIC_CTL` accepts only
bit0 (fabric snoop mode), bit1 (general class-2 compression), bit2 (clear
sticky fault/meta fault W1P) and bit3 (inject metadata parity fault at
`FABRIC_COMP_ADDR` W1P); all other bits and reserved `FABRIC_SNOOP_ADDR_HI`
bits reject loudly with sticky `FABRIC_FAULTS`/`FABRIC_LAST`.

* **S5.1 multi-outstanding bank-aware controller** —
  `MemControllerMulti.scala`, selected by `memCtlMulti=true` under
  `memCtl=true`. Same MEMCTL window/64 B ABI and an 8-entry request table,
  four banks with one open row each, four outbound transaction slots,
  deterministic row-hit 2-cycle / row-miss 6-cycle bank timing, aged-first
  then row-hit/class(atomic>read>write)/round-robin fairness scheduling,
  refresh every 64 cycles (new grants blocked, in-flight drained, all rows
  closed for 4 cycles, bounded deferral counted), `ready` backpressure and
  original-id response restoration under out-of-order completion. MEMCTL
  capability bits `[27:24]=4` advertise the four slots; the default
  single-outstanding `MemController` and all old MEMCTL checks/cycles stay
  unchanged. The standalone RTL bench (`tests/memctl/run.sh --multi`) and
  independent cycle model (`tests/memctl/memctl_multi_model.py`) cover
  multi-bank peak/out-of-order/reorder/fairness/refresh/backpressure and
  seeded random traffic. Limit: full-top L2 serial external port still issues
  at most one external request at a time, so the integrated top exercises the
  controller's single-request path; multi-outstanding is proven at the
  standalone RTL controller boundary and not claimed as a full DRAM/PHY
  protocol (no DDR command bus, write-recovery/timing corners or silicon
  calibration).
* **S5.2 coherent I/O fabric extension** — `CohIoCoordinator` gains
  `fabricMode`/`snoopReq`/`snoopAck`/`snoopAddr` (and `cohFabric=true`,
  requires `cohIo=true`). With `FABRIC_CTL.bit0=1`, `COH_IO_DESC.cmd=3` is a
  line SNOOP (when bit0 is clear cmd 3 remains the loud unsupported-command
  fault): the line address comes from the 64 B-aligned `FABRIC_SNOOP_ADDR`
  registers (misaligned rejects loudly code 9), the coordinator cleans/writes
  back and invalidates that L2 line through the host-coherence aperture
  (including the compressed backing sidecar), then dispatches ordered
  per-device shootdowns according to the existing CP/CU/MCU/DMA master mask,
  acks/counters, epoch/stale suppression, timeout/retry and precise fault
  fields unchanged. `FABRIC_SNOOPS` counts clean snoops. The default
  coordinator encoding, CAP value and model/bench contract are unchanged.
  Limit: participant shootdown is whole-local-cache (with write-back L1D
  flushing dirty lines first), not a directory/MESI per-line shared state;
  the snoop address is one queued descriptor field (captured at enqueue).
* **S5.3 in-instruction shader/compiler cache-policy sideband** —
  `shaderCachePolicy=true` (requires `l2PolicySideband=true`) decodes a 3-bit
  policy sideband carried in class-2 non-atomic global `LDG/STG/LD/ST` in
  `rc[2:0]` (rc[4:3] reserved zero) and class-5
  `TEX/TLD/TXL/TEX.GRAD/TEX.CUBE` in `{sat,absA,negA}` (`{absB,negB}`
  reserved zero). Encoding is the existing sideband encoding: 0 inherit,
  1 default, 2 evict-first, 3 no-allocate; 4..7 or non-zero reserved fields
  fault loudly code 1 in SIMT before issue (and L2 reserved sideband values
  remain loud-faulted). The policy flows through `L1Req`/LSU/L1D and
  `TexReq`/TMU/TextureCache into `AuroraMemReq.cachePolicy`; shared/constant
  and all control/walk/descriptor traffic stay 0. The LLVM front-end accepts
  clean-room SPIR-V `OpSourceExtension "AURORA.cache_policy=<inherit|default|
  evict_first|no_allocate|0..3>"` (malformed, reserved 4..7 and conflicting
  declarations reject loudly), emits a module-level `@aurora.cache_policy`
  marker, and the AISA backend writes the policy into the instruction
  sideband (default shaders remain rc=0). Compiler/reserved tests are in
  `test_llvm_compiler`; full-RTL checks are in `tests/run_memfabric_sim.py`.
  Limit: module-level metadata only (no per-instruction/opcode-level SPIR-V
  decoration); no vendor cache-operator encodings.
* **S5.4 write-back L1D option and 128 B/sector coherence** —
  `l1WriteBack=true` adds per-sector dirty tracking to the existing 64 B or
  128 B-line/32 B-sector L1D, write-hit byte merges with no external write,
  write-back/no-write-allocate on misses, dirty-victim writeback before fill
  allocation, writeback-before-atomic/store-forward on a dirty line, flush
  FSM that drains in-flight work, writes back all dirty sectors and clears
  valid/dirty, and per-64 B-beat writeback for 128 B lines (only dirty
  sectors' byte strobes are written). CU coordination flushes dirty L1D at
  kernel completion before reporting `WgDone`, before forwarding a GPU-scope
  fence to the L2 flush, and for coherence invalidates before `cohAck`;
  launch is held during a dirty flush. New opt-in `L1WbStats` counters and
  `FABRIC_L1_WRITEBACKS`/`FABRIC_L1_EVICTIONS` expose evidence. Default
  write-through behavior, ports (absent when disabled) and L1D 410-cycle
  contract are unchanged. Limits: write-back remains a private non-coherent
  L1D (no directory/MESI per-line sharing); invalidation/shootdown is
  whole-cache or flush-before-invalidate; no write-allocate on miss; direct
  `io.l1Invalidate` submission pulses are superseded by kernel-end/fence/
  coherence flushes in this opt-in profile.
* **S5.5 general compressed backing and interaction matrix** —
  `l2CompGeneral=true` (under `l2CompBacking`) adds class-2 alternating
  word-pair compression (even words = v1, odd words = v2) to the existing
  zero/constant classes, with cached `generalWrites/generalReads` evidence,
  per-request/global policy eligibility (no-allocate forwards/expands instead
  of allocating; evict-first sets the oldest age so the entry is the next
  victim; reserved sideband encodings are loud-faulted at SIMT/L2 and the
  standalone sidecar treats unknown reserved fields as inherited/global
  fallback), metadata parity over tag/class/values, and loud sticky metadata
  corruption fault (code 1, count, address, drop entry and forward to
  backing) on reads/writes/eviction/drain/coherence. L2 internal zero/
  constant sector compression and its SECDED ECC/scrub interaction stays
  orthogonal and unchanged (compressed sectors have no data codewords; ECC
  faults on compressed lines are covered by the L2 bench/model); the backing
  sidecar's metadata parity is the added integrity gate at the external beat
  boundary. Readers may observe `FABRIC_COMP_GENERAL`/`FABRIC_COMP_FAULTS`
  and the existing L2X compressed-backing counters. Limits: bounded 8-entry
  fully-associative sidecar and three lossless line classes only; no lossy/
  framebuffer delta color compression, no ECC in the sidecar metadata beyond
  parity, no per-surface compression policy descriptor.

Fallback/unupported matrix: `memFabric` requires `memCtl+memCtlMulti+cohIo+
cohFabric+shaderCachePolicy+l1WriteBack+l2PolicySideband+l2CompBacking+
l2CompGeneral+l1LineBytes=128+useL2` with 1 CU / 1-CU cluster / 2 warps / 2 LSU
slots / 64 B serial L2, and rejects slices/pipe/banked/QoS/sector-fill, ATS/PRI,
shared L0/L1T/L0T, texture MMU, weak memory, scalar export, RF/wave64,
scheduler/TMU slices and other geometry overrides loudly at Config/build time
(`tests/test_memfabric_model.py`); `build_sim.sh` rejects combining
`AURORA_MEMFABRIC=1` with other opt-in profile switches. Default builds
instantiate none of the opt-in additions, keep the FABRIC window zero/ignored,
and preserve smoke 1,018/6,138/3,066, G3 297/max_pending=2, L1D 410/L1I 306/L2
1,064 and all default block ABIs.

### 3.23 Batch 14 memory/cache/coherence race closure (H3-H5)

This batch is a bounded verification/hardening closure over the existing
clean-room RTL contracts; it adds no MMIO window, ISA word, block port or
RTL/scala source change. Default profiles, ABI and cycle contracts are
unchanged (smoke 1,018 / 6,138 / 3,066, G3 297 grid cycles / `max_pending=2`,
L1D 410 / L1I 306 / L2 1,064).

- **H3 DRAM/controller trace calibration.** `tests/memclose/h3_dram_trace_tb.cpp`
  drives the bounded `MemController` RTL with deterministic directed
  row-locality, priority/aging, refresh/forced-refresh-deferral and five seeded
  random request queues and emits JSONL evidence (cycles, row hits/misses,
  bank conflicts, refreshes/deferral, aging/class grants, queue peak/cycles,
  active/refresh-active cycles, grant order, memory digest). The independent
  cycle model `tests/memclose/dram_model.py` reproduces all traces exactly
  (0% cycle/counter/digest error; deterministic repeat seeds) and conserves
  `requests = read+write+atomic = row_hits+row_misses` with bounded
  `max_queue <= 4`. This remains a 64 B-line, 4-bank open-row/refresh/aging
  model with one external transaction in flight (multiple queued requests),
  not a bank-group/full-DRAM timing model; QoS/pipe scale-out remains covered
  by the separate L2 wrapper model.
- **H4 coherent fabric race matrix.** `tests/memclose/h4_coh_race_tb.cpp`
  exercises the `CohIoCoordinator` RTL across CP/CU/MCU/DMA ordered acks,
  L2 writeback-before-invalidate ordering, FENCE sequence publication,
  duplicate/late/early acks, per-domain epoch races, queue-full backpressure,
  timeout/retry/terminal faults and clean recovery. The independent
  `RaceFabric` model over `tests/test_coh_io_model.py` adds host stores, dirty
  L2 writeback, participant caches (host/device/CP/CU/MCU/DMA), stale-line
  negatives and epoch/ack/L2 races; it proves that invalidation is applied at
  the accepted ack edge, stale epochs generate zero traffic/counters, and
  terminal faults do not advance the applied epoch. This is still the bounded
  coordinator/participant contract (no per-line sharer protocol or snooping
  fabric).
- **H5 cache policy/compression/writeback stress and loud matrix.**
  `tests/memclose/h5_cache_stress_tb.cpp` stresses the 8-entry
  `CompressedBacking` RTL with seeded mixed full/partial/compressible writes,
  reads, add/exchange atomics, LRU eviction, drain, disable-triggered drain,
  host-coherence gating/expansion and counter clear; the independent model
  `tests/test_memclose_h5.py` additionally stresses the 128 B L2 model across
  policy sidebands (inherit/default/evict-first/no-allocate/reserved loud
  fallback), sector compression, writeback, atomics, host coherence, ECC
  single-bit scrub and double-bit drop/refill recovery. Unsupported
  combinations (128 B lines with slices/pipe/banked/QoS/sectorFill/memCtl,
  128 B L1D with L2 profiles, compressed backing with slices/pipe/banked/QoS/
  sectorFill/memCtl, sideband without L2, QoS/banked without pipe, separate
  opt-in profile collisions) reject loudly in `AuroraConfig` and
  `scripts/build_sim.sh`; the negative matrix script asserts rc 2 with the
  named diagnostic before elaboration. Bounded zero/constant compression and
  the 8-entry backing are not lossy/framebuffer compression.

Measured: H3 standalone RTL bench `PASS h3_dram_trace: checks=32 cycles=104`
and all 8 `H3TRACE` rows byte-exact to the independent cycle model (directed
81/49/66 cycles + seeded 41/86/82/57/94 cycles, 0.0% error); H4 standalone RTL
bench `PASS h4_coh_race: checks=54 cycles=240 l2reqs=1 completed=17 timeouts=3
faults=9`; H5 standalone RTL bench `PASS h5_cache_stress: checks=33
cycles=1079` with five drained seed digests matching the sequential-reference
contract and negative matrix `8/8` unsupported combinations rc=2 with explicit
diagnostics. Evidence details and exact per-slice results are recorded in
[`06-verification.md`](06-verification.md) §12; the bounded controller
calibration table is also summarized in [`perf.md`](perf.md) §6.7.2.


### 3.24 Batch 15 residual memory/MMU/ATS/scanout closure (opt-in `vaiommu`)

This residual closure extends only the existing opt-in `AURORA_VAIOMMU=1`
profile; no new MMIO window, ISA word, default profile, default block ABI or
cycle contract is added (smoke 1,018/6,138/3,066, G3 297 grid cycles /
`max_pending=2`, L1D 410/L1I 306/L2 1,064 stay exact). Owned RTL:
`SharedMmu.scala`, `Vaiommu.scala`, `AtsPri.scala`, `AtsPriVai.scala`,
`AuroraTop.scala`, `SharedMmuVaiGen.scala`; tests: `tests/memres/`,
`tests/vaiommu/`, `tests/run_vaiommu_sim.py`, `tests/test_memres_residual.py`.

- **SharedMmu Sv48/four-level.** Under `vaiommu`, the actual shared GPU
  MMU/TLB accepts `satp.MODE=9` with 9+9+9+9+12 levels, 28-bit PPN, 4 KiB/
  2 MiB/1 GiB/512 GiB leaves with alignment checks and 48-bit canonical
  checks; Sv39 compatibility is unchanged. TLB/PWC entries are mode-tagged so
  Sv39 and Sv48 mappings with the same VA/ASID/VMID cannot alias. Default
  shared builds remain Sv39-only with the exact prior ports.
- **SharedMmu hardware A/D.** `Vaiommu` `CTL.bit3`/`bit4` drive opt-in shared
  `hwAd`/`hwAdAtomic` inputs. Disabled keeps the fault code 7 / untouched PTE
  contract; enabled persists leaf `A|D` on walks and TLB hits as a full-line
  writeback or real 64-bit atomic OR through the shared single memory master,
  after privilege/permission checks, with `adUpdates` evidence and stale
  epoch refill suppression.
- **Precise PWC VA-range invalidation.** Under `vaiommu`, `flushVa` matches
  PWC entries by their recorded VPN/level span instead of dropping every PWC
  entry with matching `(ASID, VMID)`; TLB span overlap remains exact and
  drain/epoch/flush counters are unchanged. Default shared builds retain the
  conservative PWC drop.
- **PRG translation through the shared hierarchy.** `AtsPriVai`
  `ATSPRI_CTL[6:4]` selects the engine tag and `CTL[7]` enables bounded PRG
  translation over `VAIOMMU_SATP1` root/MODE with the descriptor ASID
  injected, VMID/access/user from the PRG and SUM/MXR from `VAIOMMU_CTL`.
  Pages translate sequentially in 4 KiB steps; clean responses return
  `paddr`/`pagesDone`, translation faults return response code 1 with the
  underlying shared fault code and `LAST_FAULT=13`; stage-2/nested profiles
  reject code 14, invalid engine >5 rejects at the doorbell with code 1 and no
  queue movement; default `CTL.bit7=0` and base `AtsPri` behavior are
  unchanged.
- **Scanout line beat stream.** `Vaiommu` exposes a decoupled `scanBeat`
  output carrying each translated scanout page's 64-byte fetched line, HPA,
  GPA, page index and last flag; downstream backpressure holds the memory
  response, abort/faults suppress the failing page's beat, and earlier pages
  remain ordered. Display tiling/YUV/interlace/panel control remain explicit
  deferrals (see `docs/mmu-integration.md` §17 and
  `docs/06-verification.md` §13).

## 4. Memory map
Bring-up/test layout (flat, physical; the Verilator TB supplies 256 MiB):

| Range | Use |
|---|---|
| `0x0000_0000` | `.text` (assembler default code base) |
| `0x0000_1000` | `.data` (assembler default data base) |
| `0x0000_2000` | sample-program output area |

Target driver map (40-bit physical, v1 sizes):

| Range | Size | Use |
|---|---|---|
| `0x0000_0000–0x00FF_FFFF` | 16 MiB | code / constant banks |
| `0x0100_0000–0x01FF_FFFF` | 16 MiB | command ring + CP scratch |
| `0x0200_0000–0x02FF_FFFF` | 16 MiB | framebuffer (256×256×4 default) |
| `0x0300_0000–0x0FFF_FFFF` | 208 MiB | buffers, images, heap |
| `0x1000_0000–0x1FFF_FFFF` | 256 MiB | host-visible system-memory aperture (UMA) |

The ring base is 64-byte aligned and a power-of-two size. Framebuffer base is
64-byte aligned; rows are `width × 4` bytes, 32-bit BGRA8, little-endian.

**MSAA sample arrays and alpha-to-coverage/alpha-to-one (G6.5h).** 4×/8×
colour and depth/stencil attachments keep the documented sample-contiguous
layout (`(x*N+s)` samples in the target format; RGBA8/RGB10A2/sRGB8_ALPHA8
and D24/D32 words are 4 bytes/sample, RGBA16 is two u32 words/sample, and
D32S8 has its N-byte-per-pixel stencil array). Alpha-to-coverage does not move
or reformat memory: it derives an ordered sample mask from the target-0
source alpha field (bits 24..31 for RGBA8/sRGB8_ALPHA8, bits 30..31 for
RGB10A2, bits 48..63 for RGBA16) and gates which sample words the ROP reads
for depth/stencil and writes for colour. Alpha-to-one rewrites only each
target's source alpha field to its format maximum before blending/storage;
destination sample words, depth/stencil arrays and resolve outputs are
unchanged in layout. Unwritten samples therefore keep their clear/load value,
and the exact per-field resolve averages the resulting N samples as before.

**Per-sample MSAA early-Z and Hi-Z (G6.3e/G6.3f).** Early-Z never moves or
reformats the sample arrays either. At 4×/8× the test-only early-Z job reads
each covered sample's depth word from the interleaved D24/D24S8/D32 arrays
and, when stencil is enabled on D24S8/D32S8, its per-sample stencil byte
(packed in the depth word's top byte or the separate N-byte-per-pixel stencil
array). Coverage is the fragment side-record mask intersected with the
pipeline sample mask; inclusive depth bounds, constant bias and clamped final
depth apply per sample. A fragment survives only if at least one covered
sample passes its own stencil/depth/bounds test; survivors compact both
64-byte lines of the 128-byte record in place. All eight depth compares are
exact point tests per fragment/sample, including EQUAL/NOTEQUAL/NEVER and
ALWAYS; NOTEQUAL with same-draw depth writes is deferred loudly by the ICD
because an earlier passing write can change a later equality result. The
multi-level 8×8/16×16/32×32 Hi-Z pyramid is restricted to monotone depth
compares (LESS/LEQUAL/GREATER/GEQUAL; ALWAYS is accepted as trivially
monotone but never depth-rejects) and bounds every stored sample of every
pixel in a tile; for
invariant stencil states on D24S8/D32S8 it also stores the per-tile masked
stencil min/max over every stored pixel/sample value (the job-local pyramid
entries are 80 bits: depth max/min plus stencil max/min). A tile rejects a
fragment only when every covered, unmasked sample provably fails the monotone
depth compare, or when the tile stencil bounds prove every stored stencil
value fails the stencil compare, so no covered sample can pass both. Uncertain
tiles fall back to the exact per-sample/per-fragment test. The pass writes no
colour, depth or stencil, leaves the later normal ROP as the sole writer, and
faults code 3 on clear/resolve, non-monotone depth compare with Hi-Z, mutating
stencil state (invariance requires write mask zero or all three ops KEEP),
alpha flags, invalid depth formats, or unsupported coverage/configuration.

**Averaged centroid, MSAA derivatives and four varying locations (G6.5i/G6.2e).**
None of these features changes the attachment layouts above. The RTL/ICD
fragment record is a sequence of 64-byte lines: line 0 is the 64-byte A20
fragment record (x/y/depth/triangle/flat/1w/primitive plus inline Q8.24
blocks 0/1 at words 8..15); an optional line 1 is the MSAA
coverage/sample-depth side line at 4×/8×; the next optional line is the
64-byte derivative block (ddx0, ddy0, ddx1, ddy1 in Q8.24 for blocks 0/1,
at byte 64 at 1× or byte 128 after MSAA at 4×/8×); and the final optional
line is the G6.2e block 2/3 extension (block 2 in bytes 0..15, block 3 in
bytes 16..31, zero padding in bytes 32..63), appended only when 3 or 4
non-flat varying locations are present. Existing ≤2-block records keep
their 64/128/192-byte strides exactly; 3/4-block jobs use 128/192/256 bytes
(1× without/with derivatives or 4×/8× without/with derivatives), and the
ROP always consumes the unchanged 64-byte 1× or 128-byte 4×/8× prefix. The
G6.2e triangle record grows to 256 bytes when the third/fourth block is
present (base v0/v1/v2, block 1, block 2, block 3 plus the 16-byte
flat/primitive trailer), with the legacy 128-byte and 192-byte layouts
unchanged. Up to four non-flat smooth/noperspective fragment input locations
are interpolated in the RTL (all with exact area-scaled Q8.24 arithmetic);
a fifth non-flat location, unsupported varying precision (only 32-bit
float/integer components are accepted; integer inputs must be flat), or a
missing interpolation block/qualifier rejects or faults loudly. Averaged
centroid smoothing/noperspective values are computed on-chip from the fixed
sample offsets (`offset = floor((sum(covered_offsets) + floor(count/2)) /
count)` in Q16.16, round-nearest ties toward +infinity; full coverage equals
the pixel centre, zero coverage is discarded) and written into the existing
fragment varying words for blocks 0..3; pipeline sample masks,
`gl_SampleMask` and alpha-to-coverage gate sample writes rather than altering
the centroid. Derivatives are forward differences of the unqualified
interpolation plane at the pixel-centre anchor (non-sample-shaded) or
selected-sample anchor (sample-shaded/fractional), extrapolated to helper
neighbours at the same anchor offset; centroid qualifiers do not alter the
derivative plane. The derivative line remains bounded to the first two
non-flat locations (blocks 0/1) even with blocks 2/3 present; derivative
requests for flat inputs or non-input expressions reject at pipeline
creation, and derivative requests for the third/fourth non-flat locations
reject loudly at draw validation. Derivative-producing records and G6.2e
3/4-block extension records stay on the late-Z ROP path (early-Z/Hi-Z are
deferred loudly, so the extension line is never lost by ROP record
compaction).

**G6.5j opt-in wide ROP profile (`ropWide`, `AURORA_ROP_WIDE=1`).** The
default ROP remains the serial 1-fragment/iteration path with every checked-in
cycle contract. A separate opt-in build (`AuroraConfig.ropWide=true`) accepts
`ROP_WIDE_CTL` mode 1 (`0x1edc`; mode 0 is serial, modes 2/3 and mode 1 on a
build without `ropWide` fault 3 before touching memory). For normal 1×
single-target fragment jobs (no clear, early-Z/Hi-Z, MSAA, MRT or
colour/depth/stencil resolve) the ROP fetches two consecutive 64-byte fragment
records into lane registers and executes both lanes' stencil/depth test and
colour blend in the same cycle. Each attachment (depth, optional separate
stencil, colour) owns two pair-local 64-byte line buffers: lane 0 uses slot 0
and lane 1 uses slot 0 for a shared line or slot 1 for a distinct line. The
pair reads each unique line once, writes each dirty line once with the union
of the two lanes' byte strobes, and updates the line buffers in strict lane
order. Lane 1's stencil/depth test and blend read the post-lane-0 line buffer,
so same-pixel/same-sample read-modify-write blends, depth writes, packed
D24S8 or separate D32 stencil operations, bounds/bias, write masks and colour
formats are exactly the serial ordering. Different pixels in one line coalesce
their writes; distinct lines serialize their memory transactions on the
existing single-outstanding 512-bit port. An out-of-range lane pair falls back
to the serial path at the pair's first fragment, preserving partial effects
and fault code 2; an odd tail fragment also uses the serial path.

The opt-in continuation adds `ROP_WIDE2_CTL` group mode (`0x20e4`) under
`ROP_WIDE_CTL` mode 1: group 0 keeps the legacy 2-lane pair path, group 1
selects a bounded 4-lane quad normal-fragment path, and groups 2/3 fault 3
before touching memory (`AuroraConfig.ropWide=false` also faults mode 1).
Quad jobs fetch four consecutive 1× single-target 64-byte records and evaluate
lanes 0..3 in one ordered test/apply chain. Each active attachment line is
loaded once per quad (the first lane owning that line), lane k's stencil/depth
test and colour blend read the lowest earlier lane's post-update line when the
lanes share a line, and each unique dirty line is written once with the union
of the lanes' byte strobes. All same-pixel/same-line collision subsets (pairs,
triples, all four lanes, any mix of distinct pixels on a shared line) therefore
match serial fragment order exactly, including packed D24S8/separate D32
stencil, bounds/bias, all blend modes, write masks and RGBA8/RGB10A2/sRGB/
RGBA16 formats. Out-of-range lanes make the whole quad fall back to the serial
path at the first lane, preserving partial effects and fault code 2; 1–3
trailing records run through the serial tail. Query accumulation, zero-mask
colour skips and counters remain exact; the disjoint `ROP_WIDE2_*` window at
`0x20e0..0x20fc` exposes CFG/CTL plus fast-job/quad/fast-fragment/fallback/
hazard/collision evidence while the legacy `ROP_WIDE_*` pair counters remain
pair-only. Clear, early-Z/Hi-Z compaction, MSAA (including its resolve/depth/
stencil resolve jobs) and MRT jobs stay on the exact serial path when wide
mode/group is selected, with the opt-in zero-write-mask colour-RMW skip
(`wideColorSkips`). All wide line buffers are flushed to memory before the
job finishes, so resolve, query and clear jobs observe coherent attachments.
The 64-bit occlusion-query RMW remains the existing single line read/modify/
write at the end of the fragment loop; query accumulation over wide pairs and
quads is exact. The profile covers pair/quad 1× normal, oct-lane 1× normal and
early-Z/Hi-Z, 4×/8× MSAA early-Z/Hi-Z pair/quad grouping, 4×/8× MSAA
normal/MRT 2/4-lane (and selector-3 oct-lane 8-fragment) grouping, and
extended blend/logic matrix execution in those wide paths; non-integer
RGBA16F binary16 ADD/MIN/MAX atomics land in the opt-in atom profile. Full
8-fragment-lane 4×/8× early-Z/Hi-Z grouping, guaranteed 8 px/cycle
throughput claims and grouped stencil-shadow mutation remain open (shadow
mutation uses the exact serial path with fallback evidence). Evidence is in
`docs/06-verification.md` §9 and the `ROP_WIDE_*`/`ROP_WIDE2_*` windows in
`docs/perf.md` §3.19.

The G6.5j.3 continuation adds `ROP_WIDE3_CTL` (`0x2664`) under `ROP_WIDE_CTL`
mode 1: bits `[1:0]` select `0` serial fallback (default), `1` two-lane
early-Z pairing, `2` four-lane early-Z pairing, and `3` reserved faults 3
before touching memory (ignored when wide mode is 0). Eligibility is bounded
to 1× non-Hi-Z early-Z jobs (no clear/resolve/query): two or four consecutive
64-byte fragment records are loaded into lane registers, each unique depth
line and optional separate D32 stencil line is read once per group, all
lanes' invariant depth/stencil/bounds/bias test is evaluated together in one
cycle without any attachment write, and survivors are compacted in exact
stream order at `fragBase` using the untouched 64-byte record bytes. Shared
pixels/lines are byte-identical to the serial survivor stream; out-of-range
groups fall back to the serial path at the same index (preserving fault code
2 and earlier effects), 1–3 trailing records use the serial tail, and Hi-Z,
4×/8× MSAA, clear, resolve and non-early-Z jobs stay on the exact serial path.
The disjoint `ROP_WIDE3_*` window at `0x2660..0x2684` (inside the assigned
`0x2660..0x26bf` reservation) exposes CFG/CTL plus per-job jobs/fast-jobs/
groups/fast-fragments/passed-fragments/fallback/hazard-groups/collisions
evidence, all reset at `ROP_START` and zero for mode 0; the existing
`ROP_WIDE_*`/`ROP_WIDE2_*` windows are unchanged. Default serial mode and all
checked-in cycle contracts stay exact; the opt-in build keeps the same
`AURORA_ROP_WIDE=1` profile and separate directories. Evidence is in
`docs/06-verification.md` §9 and `docs/perf.md` §3.19.

The G6.5j.4a continuation adds `ROP_WIDE4_CTL` (`0x2724`) under
`ROP_WIDE_CTL` mode 1: bits `[1:0]` select `0` serial fallback (default), `1`
2-lane pair, `2` 4-lane quad, and `3` reserved faults 3 before touching memory
(ignored when wide mode is 0). Eligibility is bounded to in-bounds 4×/8× MSAA
early-Z fragment jobs (optional conservative Hi-Z) with single target and no
clear/resolve/query; two or four consecutive 128-byte records (line 0 plus
side line) are loaded into lane registers, whole-group bounds precheck falls
back to the serial path at the same stream index before any write, and group
lane order preserves the exact serial fault/compaction ordering. With Hi-Z
enabled, each active lane performs the identical per-sample tile rejection
against the current tile masks, updating the same skip/tile-rejected counters
as serial before any depth read. Each unique depth line and optional separate
D32 stencil line is read once per group for active lanes, all lanes' per-sample
depth/stencil/bounds/bias tests evaluate together, and survivors compact both
64-byte lines in exact stream order at `fragBase`. The per-sample depth/stencil
layout is selected from `samples` (4× 16 B/pixel depth and 4 B/pixel separate
stencil, 8× 32 B/pixel and 8 B/pixel). Clear, resolve, MRT, non-early-Z jobs,
out-of-range groups and 1–3 trailing records stay on the exact serial path
(stencil-shadow early-Z uses the exact serial path too, with fallback evidence).
The disjoint 12-register `ROP_WIDE4_*` window at
`0x2720..0x274c` (inside the assigned `0x2720..0x277f` reservation) exposes
CFG/CTL plus per-job jobs/fast-jobs/groups/fast-fragments/passed-fragments/
rejected-fragments/fallback/hazard-groups/collisions/Hi-Z-skips so
passed+rejected equals the wide-group fragment count; all counters reset at
`ROP_START` and read zero for mode 0 or a default build. The default build
omits the `wide4Mode` input and ten evidence outputs from the ROP block port
list, preserving the checked-in default ABI, cycles and pixels exactly. The
existing `ROP_WIDE_*`/`ROP_WIDE2_*`/`ROP_WIDE3_*` windows are unchanged.
Evidence is in `docs/06-verification.md` §9 and `docs/perf.md` §3.19.

The G6.5j.4c/batch-15 continuation extends the same opt-in `AURORA_ROP_WIDE`
profile through the existing `ROP_WIDE4_CTL` (`0x2724`) register without a new
MMIO reservation: bits `[3:2]` select `0` serial fallback/off (default), `1`
2-lane pair, `2` 4-lane quad and `3` reserved for in-bounds 4×/8× MSAA
single-target normal fragment jobs; bits `[31:4]` are reserved control and any
reserved bit, mode 3, or simultaneous 4x early-Z/8x normal selectors faults 3
before memory under wide mode 1 (all selectors are ignored in wide mode 0).
Eligibility is bounded to in-bounds 4×/8× MSAA single-target (`colorCount=1`)
normal fragment jobs with no clear, resolve, early-Z/Hi-Z, alpha-to-coverage/
one or MRT; clear, resolve, MRT, alpha, early-Z/Hi-Z, 1x, out-of-range groups
and 1..3 tails stay on the exact serial path with fallback evidence. Two or
four consecutive 128-byte records (record plus side line) are fetched,
whole-group bounds are prechecked before any write, and lanes 0..N-1 evaluate
their four/eight samples in strict stream order through owner-lane
depth/optional-separate-stencil line buffers: each unique active depth/stencil
line is loaded once, later lanes sharing a pixel/line observe earlier lanes'
per-sample depth and stencil updates, and each unique dirty line is written
once with the union of all lanes' byte strobes. After the test/write phase,
each unique active-passing colour line is loaded once, per-sample colour
blends (including the opt-in extended blend/logic matrix) update the owner
line in lane order with exact forwarding, and each unique dirty colour line is
written once with the union strobes. The ten existing per-job `ROP_WIDE4_*`
counters are shared between the job classes (jobs/fast-jobs/groups/
fast-fragments/passed-fragments/rejected-fragments/fallback/hazard-groups/
collisions; Hi-Z skips remain 0 for the normal path) and reset at each
`ROP_START`; passed and rejected count fragments in wide groups so
passed+rejected equals fast-fragments, and hazards cover shared pixels plus
active depth/separate-stencil/passing-colour lines. The default build omits
the new `wide4NormalMode`/`wide4Reserved` config inputs so the checked-in
default ROP ABI, cycles and pixels are unchanged; opt-in `AURORA_ROP_WIDE=1`
builds grow the ROP block port list by two inputs while misleading host
writes on default builds remain inert/zero.

**G6.5j.4b/batch-13 opt-in bounded per-fragment atomic colour RMW (`ropAtom`,
`AURORA_ROP_ATOM=1`).** A separate opt-in profile (`AuroraConfig.ropAtom`,
default false, own `build/rtl-rop-atom*`/`build/rtl-blocks-rop-atom*`/
`build/obj_dir_rop_atom` directories) adds a bounded hardware ROP colour-atomic
primitive; it is not a Vulkan fragment-shader attachment atomic API and makes
no such claim. The default build omits the atom config inputs and evidence
outputs from the ROP block ABI, keeps `ROP_ATOM_CFG.bit0=0`, all counters zero,
the host window inert (reads zero/ignores writes), and every checked-in
cycle/ABI/pixel contract unchanged. The disjoint `ROP_ATOM_*` window is at
`0x2540..0x258c` (`END 0x2590`, inside the reserved `0x2540..0x259f` range):
`ROP_ATOM_CFG` (RO: supported, format-field sentinel 7, ver=1, max
frags/group=4, op mask 0xff, extended format mask bits[31:24]=0x3f, value
`0x3fff041f`), `ROP_ATOM_CTL` (RW: mode bits[1:0] 0 off/serial default, 1 atomic RMW,
2/3 reserved; upper bits reserved), `ROP_ATOM_OP` (RW: format bits[2:0] 0
`RGBA8_UINT`, 1 `R32_UINT`, 2 `R16_UINT`, 3 `R32_SINT`, 4 `R16_SINT`, 5
bounded `RGBA16F`, 6/7 reserved; op bits[7:4] 0 ADD, 1 MIN, 2 MAX, 3 AND, 4 OR,
5 XOR, 6 EXCH, 7 CAS, 8..15 reserved; bit 3 and
[31:8] reserved), plus 17 per-job counters reset at each `ROP_START` (jobs,
fast jobs, groups, fast fragments, serial atomic fragments, fallback
jobs/fragments, line loads/hits/writes, hazard groups, same-pixel collisions,
RMW updates, mask skips, CAS ok/fail and atom rejects 0/1).

The exact format contract uses the existing 64-byte fragment record with the
legacy `colorFormat=0` (RGBA8 marker, single target) and an atom format that
determines the attachment element stride: `RGBA8_UINT`/`R32_UINT`/`R32_SINT`
4 bytes/pixel (4-byte aligned), `R16_UINT`/`R16_SINT` 2 bytes/pixel (2-byte
aligned), and `RGBA16F` 8 bytes/pixel (8-byte aligned). Fragment word 6 is the
32-bit operation source (low 16 bits for R16 formats); word 4 is the compare
value (low 16 bits for R16, full 32-bit word for 32-bit formats). `RGBA16F`
uses words 7/8 as the 64-bit source payload and `{word5, word4}` as the 64-bit
compare value. It supports raw 64-bit EXCH/CAS and exact per-16-bit-lane
IEEE-754 binary16 ADD/MIN/MAX (round-to-nearest-even, subnormals preserved,
canonical NaN `0x7e00`, minNum/maxNum ignore one NaN and order `-0 < +0`);
AND/OR/XOR remain reserved fault 3 for RGBA16F. `RGBA8_UINT`
applies unsigned 8-bit ops per byte with wrapping ADD; `R32_UINT`/`R16_UINT`
apply unsigned word ops; `R32_SINT`/`R16_SINT` use signed MIN/MAX and wrapping
ADD (AND/OR/XOR/CAS are bitwise/full-width). `writeMask` selects enabled bytes
(bits 0..3 for 4-byte formats, bits 0..1 for 2-byte formats) or 16-bit lanes
(bits 0..3 for RGBA16F); disabled bytes/lanes keep destination bits;
`writeMask=0` performs no colour read/RMW and counts a mask skip. CAS compares
the full element and replaces with source only on equality.

An atomic job is accepted when `atomMode=1`, format/op/reserved validation
passes, `colorFormat=0`, `colorCount=1`, `samples=1`, and clear, early-Z/Hi-Z,
colour/depth/stencil resolve and alpha-to-coverage/one are all disabled.
Unsupported attachment/job combinations (non-RGBA8 marker, MSAA, MRT, clear,
early-Z/Hi-Z, resolve, alpha) are rejected loudly with fault 3 and no memory
writes instead of silently falling back. Eligible jobs with depth/stencil
disabled and at least four fragments process full 4-fragment groups over four
lane-local 64-byte colour-line buffers: each group loads its four records,
prechecks all four lanes in range before any write, loads each unique colour
line once, applies the four atomic RMWs in strict stream order with forwarding
for same-line and same-pixel lanes (later lanes observe earlier updates), and
writes each touched unique line once with the union of lane byte strobes.
Out-of-range groups fall back to the serial atomic path at the same index
preserving earlier partial effects and fault 2; 1..3 trailing records and
depth/stencil-enabled accepted jobs use the strict serial per-fragment atomic
path (one read/modify/write per passing fragment, exact existing depth/stencil
test/write ordering). Reserved modes 2/3, formats 6/7, ops 8..15, RGBA16F
AND/OR/XOR, or reserved CTL/OP bits in mode 1 fault code 3 before
touching memory and set `atom_rejects=1`; mode 0 ignores the format/op/reserved
selectors and stays the unchanged serial default. Occlusion query accumulation
uses the same passed-fragment rule after the atomic writes (not on a faulted
job). All memory traffic remains single-outstanding 64-byte lines with byte
strobes.

**Batch 13 G6 full-width ROP breadth (`ROP_FULL_*`, opt-in `AURORA_ROP_WIDE`).**
The disjoint 16-register `ROP_FULL_*` window at `0x2a00..0x2a3c`
(`ROP_FULL_END=0x2a40`, inside the assigned free `0x2a00..0x2a3f` range) is
gated by the opt-in `AURORA_ROP_WIDE` profile; default builds read zero and
ignore writes and keep the ROP block ABI at 134 ports. `ROP_FULL_CFG` is
`0x00ff0181` on opt-in builds (supported, max lanes 8, ver 1, feature mask
0xff). `ROP_FULL_CTL`: bit0 extended per-target blend/logic matrix, bit1
stencil-shadow early-Z/Hi-Z write-through, bit2 arbitrary 2D partial clear/resolve
with resolve sample mask and zero-base skip, bit3 attachment alias check,
bits[5:4] oct-lane (8-fragment) selector (0 legacy, 1 1x normal, 2 1x
early-Z/Hi-Z, 3 4×/8× MSAA normal/MRT; selector 3 conflicts with
`ROP_WIDE4_CTL` modes and faults 3; ineligible jobs use the serial fallback
with `FALLBACK_FRAGS` evidence; every selector faults 3 when wide mode is 0);
bits[31:6] reserved fault 3. `ROP_FULL_BLEND0..3`
carry per-target `{logicEnable bit15, logicOp bits14:11, blendOp bits10:8,
dstFactor bits7:4, srcFactor bits3:0}` (factors 0..14: ZERO/ONE/SRC_COLOR/
ONE_MINUS_SRC_COLOR/DST_COLOR/ONE_MINUS_DST_COLOR/SRC_ALPHA/
ONE_MINUS_SRC_ALPHA/DST_ALPHA/ONE_MINUS_DST_ALPHA/CONSTANT_COLOR/
ONE_MINUS_CONSTANT_COLOR/CONSTANT_ALPHA/ONE_MINUS_CONSTANT_ALPHA/
SRC_ALPHA_SATURATE; blend ops 0 ADD, 1 SUBTRACT, 2 REVERSE_SUBTRACT, 3 MIN,
4 MAX; logic ops 0..15 standard raw-bit ops; factor 15, op 5..7 or reserved
bits fault 3). `ROP_FULL_CONST` is the RGBA8 constant expanded exactly to the
target channel maximum; logic ops bypass sRGB decode/encode and operate on
stored raw bits. `ROP_FULL_PARTIAL` packs `{h[31:24],w[23:16],y[15:8],x[7:0]}` and supports
arbitrary 2D sub-rectangles (`w,h>0`, `x+w<=width`, `y+h<=height`; row-band
`x=0,w=width` retains the contiguous linear fast path/cycles and arbitrary
rectangles clear/resolve rows in order); any other non-zero rect faults 3.
`ROP_FULL_RESOLVE` carries the 8-bit partial
resolve sample mask (0 = all samples; bits outside the active sample count
fault 3) and bit8 skip-zero-resolve-base. `ROP_FULL_JOBS/GROUPS/FAST_FRAGS/
FALLBACK_FRAGS/HAZARDS/COLLISIONS/REJECTS` report per-job evidence. Alias
checking rejects overlapping colour targets, depth/stencil source arrays,
resolve outputs and source attachments with fault 3 before memory.

The batch-15 residual closure extends the same opt-in profiles without any new
MMIO window or default ABI change:
* `ROP_FULL_CTL` bits[5:4]=3 adds 8-fragment-lane (oct-lane) 4×/8× MSAA normal
  and 1..4 target MRT grouping, sharing the 8-lane owner-line/union-strobe
  test, unique depth/separate-stencil/colour line loads, lane-order
  forwarding, exact fallback for tails/out-of-range/ineligible jobs and the
  seven `ROP_FULL_*` counters. Selector-3 ineligible jobs (1×, early-Z/Hi-Z,
  clear, resolve, alpha) run the exact serial path with fallback evidence.
* `ROP_WIDE4_CTL` pair/quad normal grouping now accepts 4× and 8× MSAA
  single-target normal jobs; `ROP_WIDE4_CTL` early-Z/Hi-Z pair/quad grouping
  accepts 4× and 8× MSAA (including stencil-aware D24S8/D32 and conservative
  Hi-Z), with the same 128-byte record loads, whole-group bounds precheck,
  per-sample survivor compaction and fallback evidence. Stencil-mutating
  shadow early-Z/Hi-Z remains on the exact serial path for 1×/4×/8× (proven
  byte-exact with counters) rather than grouped mutation.
* The extended blend/logic matrix (`ROP_FULL_BLEND0..3`, `ROP_FULL_CONST`) is
  now executed inside wide pair/quad/oct/4×-8× MRT paths instead of forcing
  serial fallback; per-target format/sRGB/constant/write-mask semantics match
  the serial path byte-exactly.
* `ROP_ATOM_OP` format 5 (`RGBA16F`) accepts exact binary16 ADD/MIN/MAX in
  addition to raw 64-bit EXCH/CAS, lane-masked; AND/OR/XOR remain loud fault-3
  rejects. This closes the integer-only atomic format gap honestly within a
  bounded 64-bit half-float contract (no FP32/RGBA32F, NaN canonicalization
  beyond canonical `0x7e00` or FP rounding modes beyond nearest-even).
* Arbitrary 2D partial clear and colour/depth/stencil resolve rectangles plus
  sample masks and zero-base skip replace the row-band-only restriction; all
  targets share the same rect/mask in one job (per-target unmatched rects are
  not a hardware feature). Row-band/full-width jobs retain exact legacy
  cycles.

The 8x MSAA normal wide path (`ROP_WIDE4_CTL` bits[3:2]) now supports 1..4
MRT colour targets with per-target bases/formats/blends/masks and per-sample
line-buffered RMW/forwarding (secondary RGBA16 targets remain loud-faulted).
Oct-lane (8-fragment) grouping loads 8 consecutive records, prechecks bounds,
uses per-owner line buffers with exact lane-order forwarding and union strobes
for normal jobs, and compacts survivors in stream order for early-Z/Hi-Z jobs;
unsupported oct jobs, tails and out-of-range groups fall back to the exact
serial path with fallback evidence. Stencil-shadow early-Z writes stencil
mutations through in stream order while leaving depth/colour untouched and
compacting survivors; shadow Hi-Z requires sfail/zfail KEEP (only zpass may
mutate) and disables stencil tile rejection so depth-only skips lose no
mutation; 4×/8× MSAA shadow early-Z uses the same serial mutation path with
wide grouping fallback evidence. Partial clear/resolve apply arbitrary 2D
rectangles and sample masks with exact rounding; output outside the rectangle
is preserved.

## 5. Alignment, endianness, access rules
- Instructions and `BRA` targets are 8-byte aligned; cache lines are 64 bytes.
- Global 1/2/4/8/16-byte accesses must be naturally aligned. The emulator
  raises `MISALIGNED_ACCESS` (code 2); the RTL checks 8/16-byte (wide) accesses
  at decode on every active lane before allocating an LSU slot (so a faulting
  lane cannot partially commit an earlier lane), while narrow sub-word accesses
  keep the permissive shift path.
- 64-bit values use an aligned even/odd register pair, low word in the even
  register and at the lower address (little-endian). A global address is also
  an aligned even pair; the dedicated pair/window/range checks mirror the
  emulator and fault with `ILLEGAL_INSTRUCTION` (code 1).
- All memory, fetch, descriptors, and MMIO data are little-endian.
- **Bounded 64-bit global memory contract (G2.8).** Narrow-address scalar
  `LDG.U64`/`STG.U64` and generic `LD.U64`/`ST.U64` loads/stores (and the
  existing 64-bit shared `LDS`/`STS`/`LDS.64`/`STS.64` path) are implemented
  as two naturally aligned 32-bit word transactions per lane, low word first.
  The accesses support direct/immediate offsets, dynamic per-lane indexing,
  predication, divergence/reconvergence, and `AuroraConfig.coalesce` line
  grouping. A 64-bit load writes an even destination pair; a store reads an
  even source pair (including uniform source pairs within `UR0..UR15`).
  Inactive lanes neither access nor fault. A misaligned 8-byte address faults
  with code 2; an odd/out-of-range base/destination/source pair, uniform wide
  destination, or 16-byte atomic faults with code 1. The narrow-address LLVM
  compiler now lowers shared `int64_t`/`uint64_t` loads/stores to the
  dedicated `LDS.64`/`STS.64` path (with dynamic shared offsets,
  predication/divergence and 8-byte alignment faults); statically misaligned
  constant shared offsets are rejected at compile time and dynamic/runtime
  misalignment faults code 2 in both backends. **Atomicity boundary:** the
  64-bit load/store is explicitly **non-atomic** at the instruction level: it
  is two independent 32-bit word transactions, so another lane's concurrent
  write may be observed between the low and high words and a predicated/fault
  that aborts the warp does not promise a multi-word rollback. Full 128-bit
  atomicity is not provided.
- **Bounded 128-bit global vector memory contract (G2.10).** The global
  `LDG`/`STG`/`LD`/`ST` opcodes with `typ=7` (`.128`, e.g. `LDG.128`/`STG.128`)
  are implemented for naturally **16-byte-aligned** vectors as four contiguous
  little-endian 32-bit word transactions per active lane (low word at the
  lower address). The address is an aligned even base pair (GPR or uniform)
  plus the signed `imm18` offset. A load writes an even-base four-register GPR
  window (`R2n..R2n+3`, end <= `R31`); a store reads an even-base GPR window or
  a uniform UR window (`UR2n..UR2n+3`, end <= `UR15`); uniform load
  destinations fault code 1. The instruction supports direct/immediate,
  dynamic per-lane indexing, predication and BSSY/BSYNC divergence, with
  inactive lanes neither accessing nor faulting. Misaligned active-lane
  addresses/offsets fault code 2 before any word request, including
  store-prevalidation across all active lanes; malformed/partial/odd windows,
  uniform load destinations, uniform base ranges, shared/constant 128-bit
  forms (`LDS`/`STS`/`LDC` with `typ=7`), 16-byte atomics and other malformed
  forms fault/reject code 1; out-of-range aligned accesses fault code 3.
  **Atomicity boundary:** each 128-bit access is explicitly **non-atomic** at
  the instruction level: four independent 32-bit word transactions, so a
  concurrent lane can observe mixed words and an aborted/faulting warp does
  not promise a four-word rollback. The coalescer groups aligned 128-bit lanes
  by 64-byte line (four lanes per line, no line crossing, four word strobes
  per member); same-start store groups serialise. The LLVM narrow-address
  compiler lowers whole `<4 x i32>`/`<4 x float>` storage-buffer loads/stores
  to `LDG.128`/`STG.128` with even four-register windows, dynamic/constant
  indices and predication/divergence; statically misaligned constant offsets
  and 128-bit shared/constant accesses reject loudly. The emulator,
  `RefBackend`, `SimBackend` and RTL enforce the same contract.
- **64-bit atomic contract (G2.9/G2.9b).** All eight selectors
  (`ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS`) are implemented for 64-bit global
  `ATOM`/`RED` and shared `ATOMS` on naturally aligned 8-byte addresses as
  atomic little-endian word-pair RMW transactions (low/high pair operands,
  old values and CAS compare in aligned even GPR/UR pairs). `typ=U64`
  MIN/MAX are unsigned; the memory `S` bit (`sat=1`) with `typ=U64` encodes
  `.S64` signed MIN/MAX. SIMTCore/LSU serialises each atomic lane through the
  LSU slot, L1D/L2 order same-line loads/stores/32-bit atomics against the
  RMW (L1D invalidates and poisons in-flight fills; L2 serialises atomic
  transactions and forwards one 8-byte RMW to the backing store), and the old
  pair is returned in `rd` for `ATOM`/`ATOMS`. Shared 64-bit `ATOMS` execute
  inside `SharedMem`'s single-outstanding two-cycle RMW; the port serialises
  them with all other shared accesses and applies the same selector/signed
  semantics. Misalignment faults code 2; 16-byte atomics, the `S` bit on
  non-MIN/MAX 64-bit atomics and malformed registers/types fault code 1; the
  compiler, emulator, `RefBackend` and `SimBackend` enforce the same contract.
  This does **not** provide weak/scoped ordering beyond the device-scope
  serialised model and does not add 16-byte atomicity; `shaderInt64` is
  advertised for the bounded scalar 64-bit surface (G5.x), while 16-byte
  atomics, scoped forms and remaining v2-L 64-bit classes stay loud
  rejections.
- RTL implements 64-bit `LDG`/`STG`/`LDS`/`STS` (including the dedicated
  `LDS.64`/`STS.64` opcodes) and bounded 128-bit global
  `LDG`/`STG`/`LD`/`ST` as naturally aligned 32-bit word transactions; see
  [`docs/01-isa.md`](01-isa.md) §6. The 64-bit global scalar subset and the
  bounded 128-bit global vector subset are accepted by the narrow-address LLVM
  compiler path and the Vulkan RTL `SimBackend`; shared/constant 128-bit
  accesses remain rejected/faulting loudly.

## 6. Current RTL gaps
`MEMBAR`/`FENCE` has a bounded CTA/GPU/SYS request/flush path and passes the
RTL MP/SB gate (§3.4). The **default** profile still takes the conservative
GPU handshake for all scopes, has no store buffers or visibility windows, and
faults class-7 scoped `LDG`/`STG`/`ATOM`/`RED`/`ATOMS`; GPU/SYS fences
invalidate L1Ds and flush the whole L2 rather than tracking per-line
ownership. The opt-in `AURORA_WEAK_MEM=1` profile (§3.4b) closes a bounded
slice of this gap (class-7 decode, two-entry per-warp FIFO store buffer,
release drain, acquire local-L1D invalidation and local CTA vs top-level
GPU/SYS fence points) but is not a full production weak/TSO memory model: it
is single-CU / physical / default-L2 only, forbids IRIW disagreement through
its single coherence point, keeps per-warp store order (no MP relaxed
store-store reordering witness), supports only 32-bit scoped load/store and
existing 32/64-bit atomics, and retains all device-scope atomics on the
serialized L2/LSU SC RMW path. Sub-word/16-byte atomics and SoC-scope
atomicity are phase 2; 64-bit global and shared atomics cover all eight
selectors (`.U64`/`.S64` MIN/MAX). No `LDGSTS`, `LDL`/`STL`. The
coalescer (§3.2) groups naturally aligned 4-byte, 8-byte and 16-byte global
accesses (global 128-bit vector only) and serialises same-word store groups;
1/2-byte and unaligned accesses are word-split/fallback on the serialised lane
path. 64-bit and 128-bit global loads/stores are explicitly non-atomic
two-word / four-word transactions (see §5), while the bounded 64-bit global
atomics execute as single atomic 8-byte RMWs (see §5). Shared/constant 128-bit
forms and 16-byte atomics fault/reject loudly. There is still one outstanding
request per master (`MemArbiter`) with a single-outstanding L1/memory path, so
a coalesced group is not pipelined. Narrow sub-word accesses have no
misalignment checks: a misaligned 4-byte load truncates to the containing
word, and the per-lane byte/halfword store path double-applies the sub-word
byte offset (it writes at `addr + addr[1:0]`); both are pre-existing RTL
behaviour that the coalescer deliberately leaves untouched in its fallback.
Wide (8/16-byte) accesses *are* checked and fault at decode.

See [`docs/02-architecture.md`](02-architecture.md) for the block diagram and
[`docs/06-verification.md`](06-verification.md) for the tests.


**Batch 14 X1/X2 note.**  The 48-byte TEX descriptor encoding is unchanged.
Vulkan ASTC HDR `*_SFLOAT_BLOCK` tokens lower to the existing internal RGBA16F
format IDs 64..77 (2D single-layer/single-mip nearest TEX/TEX.GRAD/TLD) and BC1..BC5
formats now accept the same 2D-slice compressed-volume layout as standard ASTC
LDR volumes (per-slice 4x4 block grids, block bytes 8 for BC1/BC4 and 16 for
BC2/BC3/BC5, depth-halving mips, padded edge blocks, block-aligned partial
z-slice transfers).  BC6H/BC7/ETC2, HDR-profile/HDR-SFLOAT volumes, non-standard
ASTC volume footprints, reserved IDs and arrayed/cube compressed volumes remain
loud rejects.  The X2 matrix closure and X5 cache bandwidth/format-limit
conformance rows are verification/scoping additions over the same fixed-point
Q16.16 filter/tap/LOD/compare contract; no MMIO window or block-ABI port was
added.
