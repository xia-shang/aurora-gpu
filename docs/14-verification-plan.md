# Aurora GPU — Layered verification plan (V0–V5)

Status: **planning document.** It defines how the G0–G8 phases in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) are verified, what evidence
is required at each layer, and what is still unverified. It does **not** claim
that any layer beyond the current-stage table in §5 is verified today.
[`06-verification.md`](06-verification.md) remains the command-level reference
for the bring-up baseline; [`10-gem5.md`](10-gem5.md) owns the gem5 model and
the L0 architecture gate.

The plan exists because "the tests pass" is not a verification claim. A GPU is
credible only when each layer answers its own question with recorded evidence,
and when the layers that cannot answer a question are named explicitly.

## 1. Evidence rules

Every run recorded as evidence must state:

1. **Revision** — commit and any worktree/tag, plus submodule SHAs when the
   test uses `thirdparty/picorv32` or `thirdparty/gem5`.
2. **Configuration** — CU/warp counts, `useMmu`, accelerator-unit state,
   coalescer state, cache sizes, memory size/latency, gem5 CPU/GPU parameters.
3. **Command** — the exact script/command line, copied from §5 or the owning
   document.
4. **Seed/iteration** — for random or soak tests, the seed set, instruction
   count or wall-clock budget.
5. **Pass criterion** — byte/word/pixel equality, fault code, tolerance, or
   statistical gate. "No crash" is not a criterion.
6. **Artifact path** — log, stats, coverage or trace file (git-ignored build
   artifacts are referenced by path plus a hash or a checked-in summary).

Verdicts are `PASS`, `FAIL` or `SKIP(reason)`. **A skip is not a pass.** Release
and integration branches run strict modes (for example
`thirdparty/aurora-gem5/tests/run_arch_gate.sh --strict`) so a missing toolchain
cannot turn the gate green. Docs and results change together: a stale "done" is
a defect.

Authority for the sources of truth:

| Question | Authority |
|---|---|
| ISA/software-visible semantics | Python reference emulator (`sw/aurora_asm`) + golden vectors |
| Pre-RTL architecture/SoC behaviour | native gem5 model (`10-gem5.md`), level L0 |
| Implementation, timing, integration | Chisel RTL + Verilator (V0–V2) |
| API conformance (subset) | dEQP-VK CTS subset + Vulkan validation layers (V5) |
| Timing prediction | calibrated gem5 model (V3), confirmed by RTL |

## 2. Layers

| Level | Scope | Primary tools | Current status |
|---|---|---|---|
| V0 | Unit/block testbenches | Verilator C++ TBs, Chisel `assert`, Python reference models, formal for small blocks | partial |
| V1 | Subsystems: CU, L2, MMU/IOMMU, CP, ROP, TMU | Verilator TBs, constrained-random, formal for protocols/arbiters | partial |
| V2 | SoC full-system RTL | Verilator `AuroraSoC` TB, firmware, fault injection, soak | partial |
| V3 | Calibrated gem5 timing | gem5 L0/L1/L2, stats, RTL PMU traces | L0 + L1 calibration v1 (8 fit kernels, snapshot), v2 (refit on current RTL, worst 7.7%) and v3 queued hierarchy (L1/L2 latency, MSHRs, queue, DRAM; 8-kernel worst 7.9%, 5 held-out 4 PASS/1 WARN/0 FAIL, MAPE 7.6%, worst −13.2%); v4 offline analytical breadth, v5 offline structural event hierarchy and v6 offline integrated event-queue/coherence model over recorded RTL tables; open on full gem5 cache/event-model integration (explicit deferred record in `tests/gem5/run_external_record.py`), bank-aware shared timing, coherence/write-back DRAM protocol and divergence coverage |
| V4 | FPGA/emulation | synthesis + FPGA flow, long soak | external-blocked record with portable-constraints audit, 5-item resource/flow requirements/missing list and 6-item gap list (`tests/fpga/run_fpga_trial.py`); no bitstream, timing/power report or board soak |
| V5 | Vulkan CTS/conformance | dEQP-VK subset, loader, validation layers | tracked 43-case dEQP-VK harness with 18 self-tests and optional SHA-256 pin (`tests/cts/run_cts.py`); SKIP without `DEQP_VK_BIN`, no CTS result or conformance claim |

### V0 — Unit/block testbenches

| Field | Plan |
|---|---|
| Scope | Every RTL block with independent state or a protocol: ALU, FPU (FP32/FP16), LSU/coalescer, L1I/L1D, L2 slice, shared memory (banks/swizzle), scheduler/scoreboard/RF, MMU/TLB/walker, IOMMU, CP/rings, rasterizer, ROP, TMU/texture cache, MCU. |
| Tools | Verilator C++ directed + random TBs; Chisel `assert`; the Python models under `tests/` as golden; formal (SymbiYosys-style) for small arbiters, TLB replacement and ring-pointer arithmetic. No UVM framework is checked in yet. |
| Entry gate | Interface and semantics frozen in a document; a reference model or formal contract exists; the TB builds in the normal `scripts/build_sim.sh` flow. |
| Exit gate | Every block in the scope list has a TB; directed corner cases plus N random seeds (N fixed per block); assertions enabled; no X/unknown propagation in TB checks; a coverage report is archived. |
| Coverage metrics | Line/branch/toggle where Verilator supports it; functional bins per block (opcode × type, hit/miss/evict, bank conflict, MSHR full, fault code, ring wrap, filter mode). |
| Pass criteria | Zero mismatches against the reference over directed + random corpora; fault codes match the ISA/ABI; no timeout; reset returns the block to its documented state. |
| Can validate | Block function, corner cases, encode/decode, fault codes, local protocols. |
| Cannot validate | Integration, system deadlock, real timing, area/power, software interaction. |
| Current status | `SharedMem` atomics, MMU, ROP, the CP and (G4.2) the shared `L2` (`tests/l2/`: MSHR merge/full, hit-under-miss, associativity, writeback/flush/invalidate, atomics) have standalone Verilator benches; directed `FPUSpec` (signed zero, subnormal, overflow) and `MmuArbiterSpec` (single-outstanding owner routing/backpressure/round-robin) Chisel benches exist. The G6.6b TMU/texture-cache bench covers TEX/TLD fixed-point sampling, cache hit/miss/merge/MSHR-full/invalidate (`tests/tmu/`). The seeded random ISA differential (`tests/random_isa/run_random_isa.py`) exercises ALU/SETP/MISC, finite FP32 and 32-bit global memory (LDG/STG, registers plus the data window) through the full RTL against the emulator (64×300 int, 32×200 FP, 32×200 mem pass). MISSING: full ALU/FPU unit TBs, wider LSU/coalescer random corpora, L1I/L1D, scheduler/scoreboard/RF, IOMMU. Coverage is disabled (`VM_COVERAGE=0`). |

### V1 — Subsystem verification

| Field | Plan |
|---|---|
| Scope | CU pipeline (schedulers + RF + scoreboard + collector + LSU + caches + smem); L2 slice/subsystem with controller interaction; MMU + IOMMU with two-stage translation and shootdown; CP with multiple rings and preemption; rasterizer + ROP; TMU + texture cache. |
| Tools | Verilator subsystem TBs; constrained-random address/control streams; formal for coherence/arbiter/TLB invariants; Python reference models for pixel and ISA results. |
| Entry gate | V0 exit for the constituent blocks; the subsystem interface and clock/reset contract are documented. |
| Exit gate | Each subsystem runs its workload + fault matrix; random differential vs the reference model is clean; formal properties hold; deadlock/livelock runs terminate. |
| Coverage metrics | Cross-coverage of producers/consumers (e.g. CP opcode × ring state, MMU hit/miss/fault × ASID, raster sample × fill-rule case), queue-occupancy bins, fault-injection bins. |
| Pass criteria | No mismatch or protocol violation over the directed + random corpus; every injected fault produces the documented code and containment; arbitration is fair and starvation-free under the stated bound. |
| Can validate | Block interaction, arbitration, back-pressure, fault containment, subsystem-level memory ordering (with litmus). |
| Cannot validate | CPU/firmware interaction at SoC level, boot/reset sequencing, DRAM protocol, board timing. |
| Current status | CP unit bench passes (131 cycles, 8 launches, 1 raster/1 ROP start). MMU/ROP benches exist, and the G4.2 L2 unit bench covers MSHR/merge/hit-under-miss and writeback. The CU has directed V1 subsystem tests: two-warp scoreboard/background LSU, bank-conflict counters and the G3.3 mask-stack divergence vector (`g3_divergence`, nested if/else + per-lane `PBREAK`, negative fault vector). MISSING: full occupancy/pipeline conformance, IOMMU, TMU subsystem tests; no constrained-random or formal. |

### V2 — SoC full-system RTL

| Field | Plan |
|---|---|
| Scope | `AuroraTop` + `AuroraSoC`: RV32I CPU, GPU CUs/CP/raster/ROP/MCU, UMA memory (system memory after G4), MMU/IOMMU, contexts/preemption, interrupts, boot firmware, reset. |
| Tools | Verilator SoC TB (`tests/soc/`), `sim/main.cpp`, `--mcu-test`, firmware images, fault injection, long-running soak. gem5 L0 is the pre-check, not a substitute. |
| Entry gate | V1 exit for the integrated blocks; firmware and memory map frozen; boot sequence documented. |
| Exit gate | The workload matrix (compute, atomics, coalescer, triangle/cube, CP ring, MCU, MMU, contexts) passes byte/pixel-exactly at the release config; the fault matrix is handled; a soak run (target 24 h or an agreed cycle budget) completes without hang/leak/regression. |
| Coverage metrics | Workload × configuration matrix; CP command/opcode coverage; context-switch and preemption paths; fault-code coverage; interrupt paths. |
| Pass criteria | Every matrix cell PASS or a filed, tracked failure; no hang, no dropped interrupt, no context leak; reset recovers each injected hang. |
| Can validate | Integration, firmware/hardware ABI, boot/reset, UMA data flow, context isolation, system-level memory model, preemption latency. |
| Cannot validate | Timing closure, clock frequency, area/power, analog/DRAM PHY, long-term silicon effects. |
| Current status | Bring-up runs pass at fixed configs: vecadd (1,020 cycles; 32 values), atomics (3,068 cycles; 1,344/1,344 words), coalescer (7 kernels, byte-identical A/B), triangle (101,374 cycles), depth/blend (5,832 fragments, pixel-checked), depth-tested cube, 32×32 SoC triangle (392 fragments), CP ring DISPATCH/DRAW, SoC Sv39 vecadd, MCU `--mcu-test`. A bounded deterministic SoC V2 matrix (`tests/soc/run_matrix.py`, rows in `docs/soc.md` §8.1 and `docs/06` §11) now drives the full-system Verilator `AuroraSoC` with real RV32I firmware for legacy MMIO/ring/triangle fallback, UMA/DRAM shared buffers, Sv39 remap + data/fetch faults + ASID/2-warp, multi-context CP rings with per-context page tables, fault/hang/CU/page-fault isolation, per-context reset recovery and L2 coherent invalidate/repair, mid-grid CP preemption/cursor restore, and GPU MCU firmware download/boot + mailbox + CP ownership handoff/handback. The G8.3b extension adds four scripted fault-injection/recovery rows (L2 ECC/scrub/policy/coherence, CP ring/descriptor/CP-VM/CU with clear/reset recovery, MCU boot trap/mailbox timeout/error replies/update rejection/warm reboot, and async-DMA descriptor fault/isolation/soft-reset recovery), each ending in a clean legacy vecadd rerun with exact cycle/word/fault checks and bounded polls. MISSING: arbitrary hardware fault-injection matrix (AXI bus-error channel, CPU trap/ECC, general IOMMU/queue-overflow), wider system workloads (atomics/coalescer/cube/texture/MSAA), 24 h soak and FPGA/board evidence; the SoC memory model remains flat SRAM plus flat UMA/DRAM with maintenance-based coherence. |

### V3 — Calibrated gem5 timing model

The levels here are the L0/L1/L2 model strategy in
[`13-real-gpu-roadmap.md` §5](13-real-gpu-roadmap.md#5-gem5-strategy-from-functional-model-to-calibrated-architecture-model).
This table is the verification gate around it.

| Field | Plan |
|---|---|
| Scope | Native gem5 GPU model: functional L0 (exists), timing L1, cycle-level calibrated L2. |
| Tools | gem5 `RiscvTimingSimpleCPU` + `AuroraGPU` SimObject, stats, timing DMA, cache/MSHR/DRAM models, RTL PMU traces for calibration. |
| Entry gate | L0 arch gate green on the same ISA revision; RTL PMU baseline exists for the calibration suite. |
| Exit gate | A calibration report per RTL revision: fixed microbenchmark suite, held-out benchmarks, per-metric error table, versioned `model vN ↔ RTL commit`; the model and RTL move in the same direction on changes that alter the model. |
| Coverage metrics | Microbenchmark suite: pointer chase, streaming copy/triad, strided/coalesced access, bank-conflict matrix, divergent branch mix, occupancy sweep, atomic contention, matrix-multiply tiles. |
| Pass criteria | Start with targets of ±15% on kernel cycles and ±10% on memory throughput; tighten only when justified. A held-out benchmark outside budget is a model defect, not an accepted result. |
| Can validate | Queueing, outstanding requests, cache/MSHR pressure, occupancy, bandwidth, relative effects of architecture changes. |
| Cannot validate | Exact RTL pipeline hazards, clock frequency, area/power, analog/DRAM protocol details, silicon. |
| Current status | **L0** green (32 architecture-gate vectors plus smoke), recorded in [`10-gem5.md` §10](10-gem5.md#10-recorded-evidence) and [`16-aisa-v2.md` §9.3](16-aisa-v2.md#93-evidence). **L1 calibration v1 (`g8timing-v1`)** covers eight measured kernels with worst-case error 8.3% against the RTL `sm__cycles_active` counter on its prebuilt snapshot (`run_gem5_timing.sh`, [`10-gem5.md` §5.2](10-gem5.md#52-calibration-v1-measured-set-only)). **Held-out v1** adds five kernels that were not fit ([`10-gem5.md` §5.3](10-gem5.md#53-held-out-validation-v1-five-kernels-not-used-to-fit)): against the fit-set snapshot 2 PASS / 2 WARN / 1 FAIL (worst −44.6%, `holdout_loop`), and 0 PASS / 1 WARN / 4 FAIL on a fresh current-source build (worst −45.7%), which pinned v1 to the old snapshot. **Calibration v2 (`g8timing-v2`, [`10-gem5.md` §5.4](10-gem5.md#54-calibration-v2-g8timing-v2-current-rtl))** refits on the current RTL (`master c6ce681`, 1 CU × 2 warps, 4-way L2) and adds the measured instruction-fetch/icache term (`timing_fetch_cost=2`, `timing_ic_miss_cost=10`) and a control-flow term (`timing_ctrl_cost`, fitted 0 because the RTL has no branch-resolving stall). The eight fit kernels are within ±7.7% and the five held-out kernels are 4 PASS / 1 WARN / 0 FAIL (worst −14.2%, `holdout_strided`; MAPE 6.7%), so the ±15% kernel-cycles target is met on this five-kernel set. **Queued hierarchy v3 (`g8timing-v3`, [`10-gem5.md` §5.5](10-gem5.md#55-queued-hierarchy-v3-g8timing-v3-v3p5))** replaces the fitted per-instruction global adder with a configurable L1/L2 hit latency, L1/L2 MSHR file, per-CU request queue and latency/bandwidth/concurrency DRAM model; the warp scoreboard stall is derived from the outstanding line requests. On the same recorded current-RTL tables it gives an 8-kernel fit worst 7.9% / MAPE 3.5% and a 5-kernel held-out worst −13.2% / MAPE 7.6% (4 PASS / 1 WARN / 0 FAIL); `tests/test_timing_v3.py` fails if either budget is exceeded. **Breadth model v4 (`g8timing-v4-breadth`, `docs/10` §5.6)** adds an offline deterministic analytical/queued model over recorded master `0f635fb` RTL tables for 1/2/4/8/16-slice banked/QoS L2 (fit MAPE 1.35% / held-out 3.15% worst −8.5%; peak-outstanding checks exact), bounded memory controller (active cycles 1126/44/548/59, 4/8-cycle latencies, refresh-active 40 and CAP `0x40424441` exact), sector-fill MSHR accounting (L1 `installs+replays=22=fill_sectors`, 48/600 and 79/1,615 cycle fixtures), 64-bit shared-atomic/COPY-FILL traffic (508 cycles and 20/29 line traffic exact), TMU sampling throughput (fit MAPE 0.27%, held-out worst −4.80%), ROP-wide deltas (13 pairs 1.06x–1.46x, fallback cycle-equal; clear held-out +3.81%) and banked-RF delta (1,714→1,594 cycles); `timing_v4.py`/`fit_timing_v4.py` exit non-zero on budget/fit drift and `tests/test_timing_v4.py` adds 21 unit checks. **Structural cache/event hierarchy v5 (`g8timing-v5-structural`, `docs/10` §5.7)** adds an offline deterministic discrete-event model with L1 slots/MSHRs, hashed sliced/banked L2 slots/MSHRs and wrapper ids, FR-FCFS-like QoS ordering, a bounded memory controller and a latency/bandwidth/concurrency DRAM stage plus request/response event traces; L2 burst fit MAPE 0.88% / held-out exact (peak 4/8/15/15/15 and serial 1 exact), controller contract exact (event latencies 4/8, active 1126/44/548/59, refresh 40, max queue 4), synthetic 24-request hierarchy trace deterministic/bounded/same-line ordered (537 cycles; tight L2 MSHRs=2 647 cycles); `tests/test_timing_v5.py` adds 22 unit checks.  The recorded row-locality RTL cycle rows remain fixtures (the simplified event model does not reproduce their FR-FCFS cycle delta) and v5 is not wired into gem5's event queue or coherence/write-back path. It leaves gem5 functional/queued paths and RTL untouched and is **not** a full gem5 event model. The model still has a tag-only L1/L2 on the uncached DMA path (no gem5 cache event hierarchy or coherence), no bank-aware shared timing (the RTL probe is observational), no divergent-branch coverage and per-warp serialisation only; v4 additionally leaves two-stage MMU timing, per-phase sector-fill/controller wall cycles, global 64-bit atomic latency split and a cross-job ROP-wide equation open. **V3 stays open on those structural gaps, the full cache-hierarchy event model, direction checks and the wider coverage matrix; the ±10% fit-set bound is a regression bound, and the ±15% held-out result is not a generalization claim.** |

### V4 — FPGA and emulation

| Field | Plan |
|---|---|
| Scope | Synthesizable RTL for the GPU subsystem on an FPGA (or an emulation platform): scheduler/CU, caches/smem, CP/MCU, raster/ROP, memory interface. |
| Tools | Synthesis (Vivado/Quartus or an open flow), timing analysis, FPGA board, emulator (if available), long soak. |
| Entry gate | V2 green on RTL; an area/timing trial exists from G3 and a documented clock/reset plan. |
| Exit gate | Bitstream builds and runs vecadd + triangle + MCU control path on real hardware; frequency, utilization and a power estimate are reported; a 24-hour soak completes. |
| Coverage metrics | Hardware workload matrix (same as V2 where feasible), clock-domain crossing checks, reset/power-on cases, thermal/power telemetry if available. |
| Pass criteria | Workload results match the RTL simulation; timing closes at the stated frequency; no hang/corruption in soak; all CDC checks clean. |
| Can validate | Real timing/frequency, long-running stability, resource use, board-level integration, a first power estimate. |
| Cannot validate | Tapeout signoff, PDK corners, full thermal/electrical characterisation, production yield. |
| Current status | Not started. No synthesis target, no FPGA flow, no power/area report. |

### V5 — Vulkan CTS/conformance

| Field | Plan |
|---|---|
| Scope | The Vulkan 1.3 subset and the standard extensions in [D14](13-real-gpu-roadmap.md#d14--software-vulkan-13-core-subset--standard-extensions-cts-subset); compute and graphics pipelines. |
| Tools | dEQP-VK subset, system Vulkan loader, `VK_LAYER_KHRONOS_validation` (errors are failures), the Aurora ICD, the RTL `SimBackend`, `aurora-prof`. |
| Entry gate | A feature is advertised only when the RTL path executes it; the CTest suite is green for both compiler paths (G2); no host-only graphics feature is advertised. |
| Exit gate | A tracked CTS subset passes with an explicit expected-failure list and no unexplained failure; validation layers are clean. |
| Coverage metrics | Feature × CTS test mapping; extensions advertised vs executed; shader stage/opcode coverage. |
| Pass criteria | Every advertised capability has at least one passing CTS test (or a documented exception with an upstream bug id). |
| Can validate | API conformance for the subset, end-to-end software/hardware behaviour, user-visible correctness of the graphics and compute paths. |
| Cannot validate | Full Vulkan CTS conformance, robustness/stress conformance, all vendor extensions, large-workload performance, display/swapchain behaviour. |
| Current status | Harness and tracked selection exist, but no CTS run: `tests/cts/run_cts.py` runs 43 tracked exact dEQP-VK cases (22 host, 21 sim) against a user-supplied `DEQP_VK_BIN` and SKIPs without it; the self-test uses a fake dEQP stub. 40 CTest entries (14 skip without `aurora_sim` or `DEQP_VK_BIN`), including `cts_deqp_api`; the graphics path runs on the host reference rasterizer by default and on the RTL `SimBackend` for the G6 triangle/cube subset (`demo_triangle_rtl`/`demo_cube_rtl`, 64×64); no performance claim. |

## 3. Cross-cutting methods

### 3.1 Random ISA differential (RTL vs emulator)

- **Generator.** Extend the existing `sw/aurora_asm/isa.py` metadata into a
  constrained random program generator. Operands are drawn from directed pools
  (zero, ±1, boundary integers, FP corner cases, address windows) plus uniform
  random values. Opcodes not implemented in RTL are excluded unless the test is
  a fault test; fault tests assert the exact fault code.
- **Execution.** Assemble one flat image; run the reference emulator and the
  RTL on the same image and block/grid; compare per-lane GPRs, predicates,
  uniform registers, memory windows, fault code and termination status.
- **Policy.** A fixed seed set (for example 32 seeds) per change, with an
  expanded set for releases and a target of ≥10⁷ executed lane-instructions per
  release. Seeds are logged; a failure is minimized to a reproducer and added
  as a directed test so the corpus grows monotonically.
- **Start.** Three increments are implemented:
  `tests/random_isa/run_random_isa.py` generates seeded straight-line
  integer-ALU/SETP/MISC kernels (`--kind int`), finite-normal FP32 kernels
  (`--kind fp`: FADD/FSUB/FMUL/FMIN/FMAX/FSETP), and global-memory kernels
  (`--kind mem`: seeded `LDG`/`STG` with 32-bit `.U32`/`.S32`, aligned word
  offsets and optional predication over an initialized 8 KiB data window). It
  runs the same image on the emulator and the RTL and compares every
  GPR/predicate word; the memory corpus also compares the whole data window,
  so untouched initial words and surviving stores are checked. 64 seeds × 300
  integer, 32 seeds × 200 FP and 32 seeds × 200 memory bodies pass. The FP run
  found four real FPU numerics bugs (FMIN/FMAX signed zero, FADD zero sign,
  FP32Mul subnormal normalization/overflow), now fixed with
  `aurora.FPUSpec`. The memory corpus is a directed subset: 64/128-bit,
  unaligned/byte/half-word, atomics, shared/constant/local memory, cache
  operators, MMU translation, cache-miss/coalescing stress, control flow,
  fault injection, uniform registers and a coverage report remain open. It can
  extend to AISA v2 at G1.
- **Failure triage.** A mismatch is first reproduced in the emulator; if the
  emulator disagrees with the spec, the spec/emulator changes with a gate run;
  if only RTL differs, it is an RTL bug. Never "fix" the golden vector by hand.

### 3.2 Memory-model litmus tests

- **Corpus.** SB, MP, LB, IRIW, WRC, RWC, ISA2+addr-style tests, parameterized
  by scope (`.cta`, `.gpu`, `.sys`), access type (relaxed/acquire/release,
  atomics, cache operators) and address aliasing.
- **Expected outcomes.** The test lists the outcomes the model permits. A
  forbidden outcome is a correctness bug; a missing allowed outcome is a
  performance/liveness concern that must be explained.
- **Runs.** gem5 L0 first, then L1, then RTL. The same corpus runs at V1 and
  V2. `MEMBAR`/fence semantics are part of G1; the RTL today treats `MEMBAR` as
  a no-op, so no ordering claim is possible yet.
- **Gate.** G4 exit requires the corpus on both gem5 and RTL; G8 re-runs it
  with the calibrated model.

### 3.3 Fault injection

- **Matrix.** Illegal instruction, misaligned access, data page fault,
  instruction-fetch page fault (permission/privilege/A/D/invalid), IOMMU fault
  (device context/PASID), AXI/Soc error response, ECC correctable/uncorrectable,
  MSHR/queue overflow, ring fault (bad descriptor/ring size), barrier deadlock,
  timeout/hang, preemption abort, firmware trap.
- **Expected behaviour.** A precise, documented fault code; the fault is
  contained to the context (after G7); the device either recovers or resets
  cleanly; no silent data corruption; the soak continues.
- **Current.** ISA codes 1–7 are exercised by directed tests, including the
  G4.4b fetch matrix (`X=0`, `A=0`, invalid PTE, S-mode fetch of U code) with
  the detailed MMU code and the `exec` bit; AXI/ECC/IOMMU/hang injection are
  not. This is a G3/G4/G7 requirement and a G8 closure item.

### 3.4 Performance counters and PMU evidence

- **Required counters.** Issue slots, eligible warps, stall reasons, occupancy,
  L1/L2 hit/miss/sectors, MSHR occupancy, coalescer transactions, shared-memory
  bank conflicts, DRAM bytes and queue depth, CP/preemption events.
- **Validation.** Counters must satisfy invariants on known microbenchmarks
  (for example 32 contiguous lanes produce the expected sector count). A counter
  that cannot be validated is not evidence.
- **Use.** A performance statement names workload, configuration, measurement
  method and counters. Without all four it is removed; this is the D13 rule.
- **Current.** RTL functional counters + per-workgroup trace + `aurora-prof` +
  shared-L2 request/hit/miss/writeback/byte counters; no PMU sampling, no
  calibration, no per-slice/MSHR/DRAM-controller queue counters.

### 3.5 Long-running soak

- **Workload.** A mixed loop (compute + graphics + copy + context switch +
  fault recovery) under a watchdog, repeated for a wall-clock or cycle budget.
- **Checks.** No hang, no lost interrupt, no context/queue/memory leak, stable
  occupancy and counters, identical results across repetitions.
- **Targets.** 24 h on RTL V2 and on the V4 board, shorter smoke runs per
  change. The exact budget and hardware are recorded with the result.
- **Current.** None.

## 4. Gate mapping: phases to levels

| Phase | V-levels required for exit | Additional evidence |
|---|---|---|
| G0 | V0/V1 current evidence + gem5 L0 | Baseline manifest, counter table |
| G1 | V0 + gem5 L0 | Assembler round-trip, divergence and litmus vectors |
| G2 | V0 differential + V5 CTest | Compiler differential, pinned toolchain |
| G3 | V0/V1/V2 + V3 L1 | Calibration report, area/timing trial, PMU explanation |
| G4 | V1/V2 + formal + V3 L1 | Litmus on gem5+RTL, IOMMU isolation, ECC injection, UMA boot |
| G5 | V0/V1/V2 + V5 | General-compute workloads on RTL, validation clean, no host-only claim |
| G6 | V1/V2 + V5 | Pixel-exact demos, graphics CTS subset, bandwidth counters |
| G7 | V1/V2 + V3 L1 | Context isolation, preemption latency, reset recovery |
| G8 | V0–V5 | Release matrix, CTS expected-failure list, calibration bundle, FPGA report |

A phase may borrow evidence from an earlier phase, but it cannot borrow a
verdict: each phase re-runs the gates it depends on at its own revision.

## 5. Current stage: what is verified today

**Current batch-15 closure baseline on merged master `bb11b05` (2026-12-23).**
Full Python discover is **1,258 tests / 5 skipped, OK** (non-legacy release-gate
denominator **1,229** tests; the separate `tests.cts` namespace has **18
self-tests** PASS). The default RTL profile and checked-in contracts are
unchanged and measured exact: smoke vecadd **1,018** / saxpy **6,138** /
shared_reduce **3,066** cycles, G3 `g3_dual_mem` **297 grid cycles /
`max_pending=2`**, standalone L1D **410** / L1I **306** / L2 **1,064** cycles.
This contingent branch changes no RTL/Scala/ISA/MMIO/host-ABI source relative
to merged master, so no fresh simulator build was required on the branch;
[`06-verification.md`](06-verification.md) §12/§13 and
[`17-release-gate.md`](17-release-gate.md) hold the measured evidence. The SoC
matrix is **14 bounded full-system rows** (including `fault-iommu` and
`soak-board` proxies), and explicit external-blocked/deferred records cover
CTS (`docs/17-conformance.md`), FPGA (`docs/soc.md` §8.2) and full gem5
integration (`docs/10-gem5.md` §5.12). The clean-room/licence/vendor-name/
security audit (`scripts/clean_room_audit.py`) passes over all **1,111 tracked
files** with zero findings (`spdx_files=59`, `spdx_missing_sources=967`
documented older-source gap).

The G0 table below is the historical seed of the G0 manifest, retained for
provenance; it is not today's count.

### 5.0 Historical baseline manifest (G0 seed)

| Item | Value on this revision |
|---|---|
| Code base | master `055332a` (this docs change is on top of it) |
| Submodules | gem5 `fed0e07e930fecf1e73dce94dd44e69a5bf70c46`; picorv32 `ef203c2b0a3fb793280f5114941416c425c5b461` |
| Toolchain | JDK 21, sbt 1.10.7, Chisel 6.7.0, Verilator 5.032, g++ 15.2, Python 3.12+ (`docs/08-build.md` §1) |
| Verilator config | `numCU=1`, `warpsPerCU=2`, accelerator unit disabled; SoC adds `useMmu=true`; 256 MiB flat image, 512-bit ports, 4-cycle abstract latency |
| Python suite | 391 tests, 5 skipped, `OK` |
| Vulkan CTest | 31 entries, 8 skip without `aurora_sim` |
| gem5 gate | L0, 9 vectors, `run_arch_gate.sh`; recorded result in `10-gem5.md` §10 |
| Claim status | **partial verification only**; no performance, conformance or total-system claim |

This table is the seed of the G0 manifest; G0.1 expands it with the exact
commands and artifact hashes, and G0.2 re-runs every gate on it.

**Executable form.** [`scripts/run_g0_gate.sh`](../scripts/run_g0_gate.sh)
re-runs this matrix and writes a machine-readable manifest with per-step
PASS/FAIL/SKIP, durations, counts, artifact hashes and a top-level verdict;
see [`15-g0-baseline.md`](15-g0-baseline.md). A no-rebuild run is **partial**
by construction (stale artifacts, gem5 not built); a complete G0.2 run needs
`--build --strict` on the frozen revision.

The release gate [`scripts/run_release_gate.sh`](../scripts/run_release_gate.sh)
extends that matrix with the release-only Vulkan/LLVM/litmus/G3/L2/gem5 rows,
checks the expected counts, maps every row to V0–V5 and writes
`build/release/<UTC timestamp>/manifest.json`; see
[`17-release-gate.md`](17-release-gate.md). Stale artifacts are SKIPs there,
not passes, and project artifacts from another checkout are not evidence. The
Vulkan CTS subset policy is
[`17-conformance.md`](17-conformance.md). No CTS or calibrated-timing result
exists.

### 5.1 Partially verified today

| Area | Evidence | Level | Honest limits |
|---|---|---|---|
| Python assembler/emulator/ISA | 1,258 tests / 5 skipped, `OK` plus 18 CTS harness self-tests; `docs/06` §2/§13 | V0 | Emulator vs independent model, not RTL; skipped tests need the pinned submodules |
| RTL compute: vecadd | 1,020 cycles, C[0..31]=0..31, `STATUS.done` (`docs/06` §9) | V2 (partial) | One fixed config, directed test |
| RTL atomics | `atomic_sum` 3,068 cycles, 1,344/1,344 words vs emulator | V2 (partial) | 32-bit only; SoC-scope atomicity is best-effort RMW |
| RTL coalescer | 7 kernels, coalesced vs serialised byte-identical; 64→4 requests / 36→6 transactions | V1/V2 (partial) | 4-byte-aligned groups only; wide accesses serialised |
| RTL graphics | G6.1 assembler differential (11 cases word/pixel-exact), Vulkan cull/winding, triangle 1,352 pixels, depth/blend 5,832 fragments pixel-checked, depth-tested cube 1,663 pixels | V2 (partial) | Bring-up rasterizer: no top-left rule, quads or perspective-correct interpolation; early-Z open. G6.1 covers culling and near/far/guard-band clip |
| CP ring | CP unit 0 failures, 131 cycles, 8 launches; CP context/preempt benches PASS; SoC ring DISPATCH/DRAW, two-context/fault/reset and mid-grid preemption/restore rows PASS | V1/V2 (partial) | Bounded 16-byte rings and compute workgroup-boundary preemption; no mid-DRAW or full CU checkpoint default, no shared fabric across engines |
| GPU MCU | `--mcu-test` and directed A2c/A2d/A2e/A2g/G74 rows; SoC `--boot-mcu` downloads the real firmware, checks heartbeat/PING and MCU-owned CP ring, then returns ownership to the host legacy path | V1/V2 (partial) | Functional control plane with bounded device IOMMU; no hardware root of trust/live flash, MPU/caches or full production scheduler/power domains |
| gem5 architecture gate | 32 vectors + smoke, `docs/10` §10 | V3 **L0** | Functional default, atomic DMA; unchanged by the timing increment |
| gem5 calibrated timing | v2 fit kernels worst 7.7% (`docs/10` §5.4); v3 queued hierarchy fit worst 7.9% and 5 held-out kernels 4 PASS/1 WARN/0 FAIL, MAPE 7.6%, worst −13.2% (`docs/10` §5.5); v4 offline breadth: L2 fit MAPE 1.35% / held-out 3.15%, TMU held-out worst −4.80%, controller/atomic/copy exact, ROP/RF deltas recorded (`docs/10` §5.6); v5 offline structural event hierarchy: L2 burst fit MAPE 0.88% / held-out exact, controller contract exact, synthetic L1/L2/bank/MSHR/controller/DRAM trace deterministic/bounded (`docs/10` §5.7); v5 coherence (`§5.8`), v6 offline engine/CQ event-queue integration (`§5.9`), v7 trace/replay (`§5.10`) and calibration annotations (`§5.11`); v1/v2/v3 tables retained; explicit deferred-external integration record (`tests/gem5/run_external_record.py`, `§5.12`) | V3 **L1 (v2/v3) + offline v4/v5/v6/v7 models** | v3 adds configurable L1/L2 latency, MSHRs, queue depth and DRAM latency/bandwidth/concurrency; ±15% met on five kernels; v4 covers post-v3 recorded slices offline, v5 adds event-queue structural hierarchy and v6 adds offline CP/CU/DMA/MCU/CQ ordering/coherence and 16-seed/MSHR regression coverage; still no full gem5 cache event hierarchy/integration, no coherence/write-back or DRAM protocol, no bank-aware shared timing, no divergent-branch coverage; row-locality FR-FCFS RTL cycle delta remains a fixture gap |
| Vulkan CTest | 249 configured entries (151 skip-return-code properties with `AURORA_SIM`); `cts_deqp_api` skips without `DEQP_VK_BIN`; tracked 43-case CTS harness with 18 self-tests and optional SHA-256 pin | V5 (partial) | API subset, host graphics/RefBackend + RTL triangle/cube; CTS harness exists, no CTS result |
| SoC | Bounded 14-row full-system Verilator matrix: 8 G8.3a integration rows (legacy MMIO/ring/triangle, UMA/DRAM, Sv39 MMU/faults, multi-context/fault/reset/L2-repair, preemption/restore, MCU boot/mailbox/ownership) + 6 G8.3b rows (4 scripted fault-injection/recovery rows plus `fault-iommu` firmware device-IOMMU self-test and `soak-board` 8-iteration UMA proxy) | V2 (partial) | 4 MiB SRAM + 16 MiB flat UMA/DRAM stand-in with maintenance coherence; scripted MMIO/descriptor/mailbox fault injection only (no arbitrary hardware/AXI bus-error injection or CPU bus-error channel), no full hardware fault-injection/soak/board matrix or FPGA; bounded proxies only |

### 5.2 Not verified today

- **Full-system RTL**: CPU + GPU + real UMA/DRAM + L2/coherence + IOMMU +
  contexts/preemption on one image.
- **Calibrated timing beyond v2**: `g8timing-v3` adds an analytical queued hierarchy (L1/L2 hit latency, L1/L2 MSHRs, request queue, DRAM latency/bandwidth/concurrency) on top of the measured fetch/shared terms. It gives an 8-kernel fit worst 7.9% (MAPE 3.5%) and 4 PASS / 1 WARN / 0 FAIL (MAPE 7.6%, worst −13.2%) on the five held-out kernels. `g8timing-v4-breadth` extends the recorded-table coverage offline to sliced/banked/QoS L2 (fit MAPE 1.35%, held-out 3.15% worst −8.5%), bounded memory controller (exact service/active/latency/CAP), sector-fill accounting, 64-bit shared-atomic/COPY-FILL traffic (508 cycles and 20/29 line traffic exact), TMU sampling (held-out worst −4.80%), ROP-wide deltas (1.06x–1.46x, fallback cycle-equal) and banked-RF delta (1,714→1,594); `timing_v4.py`, `fit_timing_v4.py` and `tests/test_timing_v4.py` reproduce/verify it. It is still analytical/offline on the uncached DMA path, not a gem5 cache event hierarchy: no coherence/writeback, no bank-aware shared timing (the RTL bank probe is observational), no dependency/overlap model beyond per-warp serialisation, no divergent-branch coverage, no two-stage MMU timing and no per-phase sector-fill/controller wall-cycle predictor; the recorded-table results are not generalization claims. V3 remains open on those gaps and the wider coverage matrix. `g8timing-v5-structural` builds on v4 with an offline deterministic discrete-event hierarchy (L1/L2 slices/banks/MSHRs/controller/DRAM, QoS ordering and request/response traces): L2 burst fit MAPE 0.88% / held-out exact, memory-controller contract exact, synthetic hierarchy scenarios deterministic/bounded; it is not full gem5 integration, keeps row-locality RTL cycles as a documented fixture gap, and makes no generalization or performance claim.
- **Random ISA differential RTL-vs-emulator**: first increments only
  (`tests/random_isa/run_random_isa.py`: 64×300 integer ALU/SETP/MISC,
  32×200 finite FP32 and 32×200 32-bit LDG/STG with a compared memory window;
  64/128-bit, unaligned/atomic/shared/MMU, control/fault/coverage corpora
  remain).
- **Memory-model litmus on RTL**: absent; `MEMBAR` is a no-op.
- **Formal and coverage**: no formal properties checked in, coverage disabled.
- **Fault injection**: AXI/ECC/IOMMU/hang paths not exercised.
- **Vulkan CTS**: no CTS result; the tracked 43-case harness (18 self-tests, optional SHA-256 pin) and expected-failure policy are checked in, but the host rasterizer and RTL triangle/cube subset are CTest evidence, not CTS. Explicit external-blocked SKIP; no conformance claim.
- **FPGA/emulation**: external-blocked; static portable-constraints audit plus 5-item resource/flow requirements/missing list and 6-item gap list (`tests/fpga/run_fpga_trial.py`); no synthesis/timing/power/bitstream/board-soak evidence.
- **Full gem5 integration**: deferred-external; offline v1–v7 timing/event-queue/coherence/trace/calibration evidence exists, but not wired into gem5's C++/Python event queue or classic/Ruby caches (`tests/gem5/run_external_record.py`, exit 77); remaining scope is recorded in `docs/10-gem5.md` §5.12.
- **Preemption latency, multi-process isolation, contexts**: not implemented.
- **Graphics v2**: no top-left rule, quads, perspective-correct interpolation,
  clipping/culling, early-Z, MSAA or texture unit.
- **Compiler**: LLVM-only (SPIR-V → LLVM IR → `opt` → AISA); LLVM 18 is required and a missing `opt` fails loudly.

## 6. Plan to reach total-system verification

**Definition.** Total-system verification means V0–V5 are green for the release
configuration with recorded evidence: every advertised feature executes in RTL,
the calibrated model is within its stated budget, the full-system workload and
fault matrices pass (including contexts/preemption/IOMMU), the FPGA trial is
reported, and the CTS subset is tracked. It still does **not** mean full Vulkan
conformance or silicon/tapeout qualification.

| # | Milestone | Exit evidence | Depends on |
|---|---|---|---|
| MV0 | Baseline and V0 scaffold | G0 manifest, evidence table, V0 test inventory, baseline counters | this change |
| MV1 | V0 closure for existing blocks + first random ISA differential | Coverage report, fixed seed set, zero mismatches | G0 — **partial**: seeded random ALU/SETP/MISC, finite-FP32 and 32-bit LDG/STG RTL-vs-emulator differentials (`tests/random_isa/run_random_isa.py`, 64×300 / 32×200 / 32×200 pass); wider memory/control/fault coverage and coverage reports remain |
| MV2 | V1 subsystem closure (CU, L2, MMU, CP, ROP, TMU) | TB + formal results, litmus subset | G3, G4 |
| MV3 | V2 full-system (UMA, IOMMU, contexts, preemption) | Workload × fault × soak matrix, latency report | G4, G7 — **partial**: bounded deterministic 12-row SoC matrix (`tests/soc/run_matrix.py`, full-system Verilator `AuroraSoC` + RV32I firmware) covers legacy fallback, UMA/DRAM, Sv39+faults, multi-context/fault/reset/L2 repair, CP preemption/restore and MCU boot/mailbox/ownership plus G8.3b scripted L2 ECC/scrub/coherence, CP/descriptor/CP-VM/CU, MCU boot/mailbox/update and async-DMA fault/isolation/reset rows with exact cycle/word/fault evidence and clean legacy reruns; arbitrary hardware fault injection, broader system workloads, latency report and soak remain |
| MV4 | V3 calibration v3 (queued hierarchy) + v4 breadth | Report `model v3 ↔ RTL commit`, fit and held-out error tables, budget test | G3, G4 — **partial**: `g8timing-v3` report (`model v3 ↔ recorded current-RTL c9a8371 tables`) + 8-kernel fit table (worst 7.9%, MAPE 3.5%) + 5-kernel held-out table (4 PASS / 1 WARN / 0 FAIL, MAPE 7.6%, worst −13.2%); v1/v2 tables retained; `tests/test_timing_v3.py` enforces the budgets. `g8timing-v4-breadth` adds offline recorded-table models for L2 slices/banked/QoS (fit MAPE 1.35%, held-out 3.15% worst −8.5%), memory controller (exact), sector-fill accounting, shared-atomic/COPY traffic (exact), TMU sampling (held-out worst −4.80%), ROP-wide (1.06x–1.46x, fallback equal) and RF banking (1,714→1,594); `timing_baseline_v4.json`, `timing_v4.py`, `fit_timing_v4.py`, `tests/test_timing_v4.py` enforce fit/held-out budgets. `g8timing-v5-structural` adds an offline discrete-event L1/L2-slice/bank/MSHR/controller/DRAM model with request/response traces (L2 burst fit MAPE 0.88% / held-out exact; controller contract exact; synthetic hierarchy trace deterministic/bounded; `timing_baseline_v5.json`, `timing_v5.py`, `fit_timing_v5.py`, `tests/test_timing_v5.py`). A full gem5 cache event hierarchy/integration, coherence/write-back DRAM protocol, bank-aware shared timing, divergence coverage, direction checks, two-stage MMU timing, per-phase sector-fill/controller wall cycles and the recorded row-locality FR-FCFS cycle delta remain |
| MV5 | V4 FPGA/emulation trial | Bitstream, frequency/utilization/power estimate, 24 h soak | G8 — **external-blocked**: `tests/fpga/run_fpga_trial.py` records the portable constraints audit, requirements/missing list and gap list; no synthesis/board supply |
| MV6 | V5 CTS subset + release gate | CTS results + expected failures, release checklist | G2, G5, G6, G8 — **partial**: 43-case harness (18 self-tests, SHA-256 pin, exit/duplicate checks) and release gate exist; no pinned `DEQP_VK_BIN` result |

Ordering: MV1 can start now and is a prerequisite for a credible G8; MV2/MV3
need the G3/G4/G7 RTL; MV4 needs the G3 model plus RTL counters; MV5/MV6 are
G8 closure. Each milestone produces a checked-in evidence summary (numbers,
commands, artifacts), not just a passing log in a build directory.

## 7. What this plan deliberately does not do

- It does not replace the command-level bring-up reference in
  [`06-verification.md`](06-verification.md).
- It does not claim full Vulkan CTS conformance, silicon signoff, or
  power/thermal lab measurement.
- It does not turn the L0 model into evidence for performance. V3's
  calibrated v2 increment (`g8timing-v2`) reproduces the eight measured fit
  kernels on the current RTL within ±7.7% and the five held-out kernels at
  4 PASS / 1 WARN / 0 FAIL (MAPE 6.7%, worst −14.2%), but those are
  regressions on measured sets, not a generalization claim; the retained v1
  snapshot tables still fail on the current RTL. The queued v3 model adds the
  analytical L1/L2/MSHR/queue/DRAM hierarchy (fit worst 7.9%, held-out worst
  −13.2%); offline v4 breadth and v5 structural event hierarchy add recorded-
  table coverage and requests/responses over slices/banks/MSHRs/controller/
  DRAM, but there is still no full gem5 cache event hierarchy, bank-aware
  shared timing or divergent-branch coverage.
- It does not allow a host reference implementation to stand in for an RTL
  feature: graphics and compute results must name the RTL
  command that produced them.
- It does not treat "tests pass" as coverage; V0/V1 require the coverage and
  formal evidence listed above.

## 8. Legacy, out of product scope

The accelerator path is retained as unmaintained regression history and is not
part of the verification target:

- **Unit bench (legacy):** `MMAUnit` still has a standalone Verilator bench;
  it is not a V0/V1 product block and has no exit-gate commitment.
- **Tensor v2 (legacy):** no BF16/FP8/TF32/INT4, `ldmatrix`, async copies or
  multi-warp `MMA.SYNC`; the FP16 full-top Verilator build exceeds the host
  budget. These are not tracked gaps for the graphics GPU.
- **V5 (legacy):** cooperative matrix runs on the RefBackend, not the RTL
  `SimBackend`; no cooperative-matrix or LLM CTS/performance result is required
  or claimed.
