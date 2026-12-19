# Aurora GPU — Verification
Status: **partial verification of the bring-up baseline.** The Python suite is
green (563 tests, 5 skipped); the Verilator harness runs
compute kernels, the full triangle pipeline, the cube, the CP ring and the SoC;
the Vulkan suite has 132 CTest entries (76 skip without `aurora_sim`/special
L2 build/LLVM or `DEQP_VK_BIN`), including `vecadd`/`saxpy` compute dispatches on
the Verilator RTL model (`AURORA_VK_BACKEND=sim`); the tracked dEQP-VK harness
(`tests/cts/run_cts.py`, 43 exact cases) runs only when the operator supplies a
pinned `DEQP_VK_BIN` and otherwise records a SKIP; `libaurora` passes 415 mock
checks
plus a simulator vecadd integration. RTL module-level testbenches cover
`SharedMem` atomics, MMU, ROP, the CP, the standalone `MMAUnit`, and the G3
Chisel benches for the warp scheduler, per-warp scoreboard and shared-memory
bank probe; dedicated ALU/FPU/LSU/L1/L2 benches, formal, coverage and CI are
still absent. The random ISA differential covers integer ALU/SETP/MISC, finite
FP32 and 32-bit `LDG`/`STG` with a compared memory window; control flow, faults
and wider memory types remain open.

This is the **bring-up baseline** verification status. The production
verification plan is layered (`V0`–`V5`: calibrated gem5 timing/cycle model,
random ISA differential RTL-vs-emulator, UVM/formal for
caches/coherence/MMU/IOMMU/preemption, PMU counters and a tracked Vulkan CTS
subset) in [`14-verification-plan.md`](14-verification-plan.md); the technique
decision is [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) §3 D13 and the
phase gates are §4. **No layer beyond the table in §9 is claimed.**

The runnable non-LLM/non-MMA simulator regression (tiers, feature matrix and
known gaps) is [`19-sim-regression.md`](19-sim-regression.md).

## 1. Status
| Layer | Current | Target |
|---|---|---|
| Python unit/ISA tests | 563, all passing (5 skipped) | Grow with every instruction |
| ISA differential | Emulator vs independent Python model | Emulator vs RTL |
| Module testbenches | `SharedMem` atomics (`tests/atomics/`), MMU (`tests/mmu/`), ROP v2 (`tests/rop/`, G6.4 formats/blends/stencil/clear), CP (`tests/cp/` including the A1a CP-side virtual-memory bench, A1b packet bench and A1c engine/WAIT_OTHER phases), TMU + texture cache (`tests/tmu/`, G6.6b/c), primitive assembler/rasterizer model (`tests/test_primitive_assembler_model.py`), G3 scheduler/scoreboard/bank-probe Chisel benches (`scripts/sbt.sh hw test`), G3.5 L1D v2 (`tests/l1/`) and L1I v2 (`tests/l1i/`) | ALU/FPU/LSU benches; formal checks |
| System tests | vecadd, saxpy, shared reduction, atomics, lane coalescer, triangle/cube (VS→PA→raster→FS→ROP), G6.1 primitive assembly (`tests/graphics/run_assembler.py`), ROP v2 host-register differential, CP ring, A1a CP-VM ring/descriptor/TIMESTAMP translation, A1b packet ring, A1c graphics/compute engine + kernel-ring control tests, SoC MMU/CPU+GPU, SoC UMA/DRAM shared buffer (G4.6), perf counters, G3 two-warp scoreboard, shared-bank and RTL divergence/reconvergence kernels, G3.3b subgroup/warp + exit-code kernels | Wider ISA differential |
| gem5 timing | L0 architecture gate green; `g8timing-v3` analytical queued hierarchy (L1/L2 latency, MSHRs, queue, DRAM latency/bandwidth/concurrency) fit worst 7.9% and held-out 4 PASS/1 WARN/0 FAIL (MAPE 7.6%, worst −13.2%) on recorded current-RTL tables; not a full gem5 cache event hierarchy | Cycle-level cached/queued model with direction checks |
| Driver tests | libaurora mock 415 checks + Verilator vecadd | ioctl + SoC/UMA backend |
| Vulkan tests | 132 CTest entries (76 skip without `aurora_sim`/LLVM or `DEQP_VK_BIN`); dynamic rendering (including 1–4 colour MRT + shared depth), timestamp/occlusion query pools and conditional rendering on host + RTL; G6.5 fractional sample-rate and centroid shading (builtins, per-sample depth/colour/resolve, sample masks) plus G6.5h alpha-to-coverage/alpha-to-one (4×/8× ordered threshold masks, format-max source alpha, MRT/blend/sample-shading interactions, negative matrix) on host + RTL; G6.7 compute geometry staging on host + RTL; bounded 2-D/3-D compute dispatch on host, RTL SimBackend and CP ring; G6.11 wide lines, bounded ASTC 4x4/6x6/8x8 textures and bounded 64-bit integer ALU, scalar 64-bit global/shared memory loads/stores and bounded 64-bit global atomics on host + RTL; A1c dedicated graphics/compute engine classes, cross-engine WAIT_OTHER and firmware kernel command-interface ring; A2b firmware time-slice quantum and host doorbell MMIO; A5b bounded hardware COPY/FILL command engine with CP/CP-VM integration and `COPY_*` evidence; MSAA D24S8/D32S8 stencil and 4x/8x ROP fast-clear; G6.6j bounded 2D array textures (up to 64 layers) on host and RTL; A2c firmware packet producer and SHA-256 verified boot/update rollback; non-RGBA8 MSAA colour targets and depth/stencil resolve breadth; bounded cube/cube-array textures (up to 60 face layers) with G6.6n seamless cross-face cube filtering on host/RTL/raw; G6.6l bounded 3D volumes (depth 1..256, z-slice mips, trilinear U/V/W, integer/shadow formats); 64-bit integer multiply/divide/remainder, negate/not and i64 phi/loop compiler lowering; opt-in shared GPU TLB/PWC hierarchy with VMID/PASID cross-engine shootdown; A2d queue-state persistence and completion records; A2e hardware completion-queue writer/DMA and IRQ/status evidence; bounded wave32 subgroup ops (vote/ballot/shuffle/quad/reductions/scans) on host and RTL; stencil-aware early-Z and multi-level Hi-Z; 8/16 hashed L2 slices, banked slice ports and pipelined QoS scheduler; tracked CTS harness SKIPs without a dEQP binary | CTS subset |
| Coverage / CI | None (`VM_COVERAGE=0`) | Line/branch/toggle; CI on every change |

## 2. Test pyramid
1. **Python unit tests** (`tests/test_asm_sim.py`): encoding round-trip,
   directives/expressions, error paths, emulator semantics, sample programs,
   randomized ALU differential (emulator vs a Python model, not RTL).
2. **Architecture gate:** every new instruction or architecture change runs
   emulator golden vectors, then the native gem5 model (RISC-V CPU +
   `AuroraGPU` SimObject) via
   `thirdparty/aurora-gem5/tests/run_arch_gate.sh`, and only then the RTL/SoC
   tests. A change without gate evidence is not accepted. See
   `docs/07-roadmap.md` §4 and `docs/10-gem5.md` (owned by the gem5
   workstream); the recorded L0 result is in `docs/10-gem5.md` §10 and must be
   re-run on the G0 manifest/release revision, not inferred from this file.
3. **ISA differential** (target): assemble each instruction, run emulator and
   RTL on the same flat image, compare registers, memory, and fault codes.
   Random streams come from `isa.py` with constrained operands.
4. **Module testbenches:** Verilator benches for `SharedMem` atomics, MMU, ROP
   v2 and the CP; Chisel/Verilator benches for the G3 scheduler, scoreboard and
   shared-memory bank probe (`scripts/sbt.sh hw test`); the G3.5 L1D v2 bench
   (`tests/l1/`) covers 2-way LRU, sectors, MSHR merge/full, hit-under-miss,
   write-through, the 512-bit line ABI, atomics and flush. Chisel `assert`s plus
   benches for `ALU`, `FPU` and `MemArbiter` remain target (the shared
   `L2` gained a standalone bench in G4.2: `tests/l2/`; G4.2b adds 32-byte
   sector writeback, SECDED correct/uncorrectable injection and zero/constant
   sector compression (tag/value reconstruction, decompress-on-write,
   same-value store elision, writeback expansion, ECC-on-compressed lines and
   the compressed-dirty atomic fallback); G4.2c runs the same bench with
   `AURORA_L2_SLICES=2` (per-slice counters, same-slice/different-slice alias
   and coherence, merge/hit-under-miss), and the integration runner accepts
   `--slices 1|2` to check byte-identical dumps plus per-slice counter sums and
   load balance; the G6.6b/c
   TMU and texture cache have directed benches in `tests/tmu/`).
5. **System tests:** `sim/main.cpp` loads a flat 256 MiB image, drives
   `HostBus`, services the 512-bit ports with 4-cycle latency, runs scripted
   launches/raster/ROP, and dumps memory or a PPM. The SoC adds CPU+GPU, CP
   ring and MMU runs.
6. **Driver tests:** `libaurora` mock + simulator integration and ICD tests
   against the emulator and Verilator backends; the ioctl backend is target.

## 3. Exact commands (repository root)
```sh
source scripts/env.sh
mkdir -p build
PYTHONPATH=sw python3 -m unittest discover -s tests        # 563 tests (5 skipped)

PYTHONPATH=sw python3 -m aurora_asm.assembler tests/programs/vecadd.s \
    -o build/vecadd.hex --bin build/vecadd.bin --image build/vecadd.img
PYTHONPATH=sw python3 -m aurora_asm.emu build/vecadd.bin \
    --block 32,1,1 --load build/vecadd.img --dump 0x2000:0x80

scripts/sbt.sh hw compile
scripts/sbt.sh hw test                                        # G3 module benches
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"       # hw/build/rtl
scripts/build_sim.sh                                          # build/obj_dir/aurora_sim

python3 tests/make_smoke.py build/smoke.img
./build/obj_dir/aurora_sim --image build/smoke.img --grid 1 --block 32 \
    --dump build/smoke.out --dump-addr 0x1200 --dump-size 128
./build/obj_dir/aurora_sim --image build/vecadd.img --grid 1 --block 32 \
    --dump build/vecadd.out --dump-addr 0x2000 --dump-size 128

# Atomics: SharedMem module TB + full RTL system test (emulator differential)
python3 tests/atomics/run_smem.py
python3 tests/run_atomics_sim.py

# Lane coalescer: coalesced vs serialised A/B on one build (emulator differential)
python3 tests/run_coalesce_sim.py

# G3.5 L1D v2 directed unit bench (2-way, sectors, LRU, MSHRs, hit-under-miss)
tests/l1/run.sh          # also CTest l1_rtl (80 s including elaboration/build)

# G3 first slice: two-warp scoreboard, shared-memory bank-conflict and
# divergence/reconvergence (mask stack BSSY/BSYNC/PBREAK) counters
python3 tests/run_g3_sim.py

# A3 shader-cluster wide model (2 CUs in one cluster x 4 wave32 streams,
# separate rtl-wide/rtl-blocks-wide/obj_dir_wide outputs) and fast-vs-wide
# corpus/throughput differential. The CTest row `cluster_wide_rtl` skips (77)
# when either simulator is absent; tests/cluster/run.sh builds both models.
AURORA_WIDE_SIM=1 scripts/build_sim.sh
python3 tests/run_cluster_sim.py
tests/cluster/run.sh --max-cycles 500000

# G4.3 real RTL fences: two-warp MP/SB litmus, store+ATOM producer/consumer,
# CTA-vs-GPU fence costs and illegal scope/reserved-field faults
python3 tests/run_fence_sim.py

# Build note: a full scripts/build_sim.sh regenerates stale blocks. `SKIP_RTL=1`
# reuses the SV by design, so after a SIMTCore/Memory edit use a full build or
# force the CU block before a SKIP_RTL rebuild:
#   scripts/sbt.sh hw "runMain aurora.GenBlocks build/rtl-blocks cu"

# Seeded random integer-ALU/SETP/MISC differential (emulator vs RTL)
python3 tests/random_isa/run_random_isa.py --seeds 64 --instructions 300

# Seeded random finite-FP32 and global-memory (LDG/STG) differentials
python3 tests/random_isa/run_random_isa.py --seeds 32 --instructions 200 --kind fp
python3 tests/random_isa/run_random_isa.py --seeds 32 --instructions 200 --kind mem

# Bounded 64-bit integer ALU slice (incl. wide mul/div/rem/min/max/neg/not,
# immediates, loop/phi compiler vector): directed RTL differential + random i64
python3 tests/run_alu64_sim.py --sim build/obj_dir/aurora_sim
python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim \
    --seeds 16 --instructions 150 --kind i64

# Bounded narrow-address scalar 64-bit global memory (G2.8): directed
# split/merge/alignment/coalescing RTL differential + seeded random mem64
python3 tests/run_mem64_sim.py --sim build/obj_dir/aurora_sim
python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim \
    --seeds 8 --instructions 80 --kind mem64
PYTHONPATH=sw python3 -m unittest tests.test_mem64
# The FP row found a real RTL bug in seed 14: FSETP.NE compared raw bits and
# reported +0.0 != -0.0. Fixed to !eq (IEEE unordered-or-unequal) in FPU.scala;
# the 32-seed row is the deterministic regression for it.

# G5 MMA-enabled RTL system (opt-in, serial, 28 GB cap). The default build
# stays MMA-free; this rebuilds 1 CU x 2 warps with useMMA=true.
AURORA_MMA_SIM=1 JOBS=1 scripts/build_sim.sh
tests/run_g5_mma_system.sh

# Performance counters + Nsight-style reports (docs/perf.md)
python3 tests/perf/run_perf_sim.py             # vecadd + triangle, end to end
./build/obj_dir/aurora_sim --image build/vecadd.img --grid 1 --block 32 \
    --perf --perf-trace build/perf/vecadd_perf.json
python3 tools/perf/aurora-prof summary build/perf/vecadd_perf.json
python3 tests/graphics/run_triangle.py --perf-trace build/perf/triangle_perf.json
python3 tools/perf/aurora-prof timeline build/perf/triangle_perf.json \
    --html build/perf/triangle.html --chrome-trace build/perf/triangle.chrome.json

# G7.7 compute mid-grid preemption/context restore. The CP bench preempts a
# fake-CU grid A after N workgroups, runs B, resumes A and compares every
# output word; it also checks a held-WG negative (watchdog 0x48) and a DRAW
# deferred/unsupported negative. The system test runs two real compute grids
# through the Verilator top and compares the 448-word output region with the
# uninterrupted run and the AISA emulator.
JOBS=2 tests/cp/run_preempt.sh
python3 tests/run_preempt_sim.py --sim build/obj_dir/aurora_sim

# A1a command-processor unified virtual memory: per-context Sv39 translation
# of ring/descriptor/TIMESTAMP traffic, TLB/ASID shootdown, precise faults.
JOBS=2 tests/cp/run_vm.sh
python3 tests/run_cpvm_sim.py --sim build/obj_dir/aurora_sim

# A1b additive packet-stream ring: legacy regression, packet/legacy output
# equivalence, wrap/line crossing, translated packet ring, negative matrix.
JOBS=2 tests/cp/run_pkt.sh
python3 tests/run_packet_sim.py --sim build/obj_dir/aurora_sim

# A1c dedicated graphics/compute queue engines + kernel command interface ring:
# per-context engine classes, cross-engine WAIT_OTHER, engine evidence window,
# both submission orders, mid-grid compute preempt/graphics reset isolation,
# engine faults, legacy shared ring and kernel-ring control/fault tests.
tests/cp/run_ctx.sh
python3 tests/run_a1c_engine_sim.py --sim build/obj_dir/aurora_sim

# GPU firmware processor: RV32I boot + heartbeat/mailbox + aperture + MCU-driven
# CP ring (doorbell, TIMESTAMP, FENCE, head writeback) + preemption/context
# save/restore + a firmware-built DISPATCH of a real vecadd kernel + the
# interrupt-driven mailbox handler + G7.4 nested-IRQ/idle/update stages. The
# runner asserts every stage (202 stages; includes A2/A1c scheduler + A2b time-slice/doorbell + A2c packet producer/boot rollback + A2d persistence/CQ records).
scripts/build_gpu_fw.sh
./build/obj_dir/aurora_sim --gpu-fw build/gpu-fw/gpu_fw.bin --mcu-test
python3 tests/run_gpu_mcu_sim.py
python3 tests/run_a2d_qpersist_sim.py --sim build/obj_dir/aurora_sim
PYTHONPATH=sw python3 -m unittest tests.test_gpu_mcu
```

The RTL `--mcu-test` is the end-to-end reference: PicoRV32 executes the RV32I
firmware from its private SRAM, the firmware drives the real CP over the MCU
shadow, and the test poll-checks the host-visible MCU/CP registers and the
backing-store timestamp words. The gem5 overlay models the MCU window
functionally but does not execute RV32I or the aperture DMA path; it is not a
cycle-accurate substitute for this test.

G7.4 evidence markers in the same MCU run: nested IRQs
(`PASS mcu-irq-nested-hold`, `mcu-irq-nested-ping`, `mcu-irq-nest-max` >= 2,
`mcu-irq-nested-launch`/`-output`, `mcu-irq-lost` = 0,
`mcu-irq-no-trap`), idle/wake (`mcu-idle-enter`, `mcu-idle-cycles`,
`mcu-idle-wake-ping`, `mcu-idle-wake-doorbell`, `mcu-idle-latency` with
`WAKE_LAT_MAX` nonzero/bounded) and safe boot (`mcu-update-bad` rejected,
`mcu-update-good` accepted, `mcu-update-status`). The RTL evidence registers
live in the second MCU window `0x1520..0x1558`; the old host window is
unchanged.

G7.7 evidence markers: `tests/cp/run_preempt.sh` prints
`CP preempt test: 0 failure(s), ... launches` and `PASS` after checking the
saved cursor, the request-to-pause drain (`CP_CTX_PREEMPT_CYCLES`), the
pre-pause/post-pause output words, the two negative paths and the exact
match of every fake-CU output word after resume. In this tree the directed
run preempts after three workgroups, saves cursor 3, observes a 31-cycle
drain in the CP bench (one 32-cycle workgroup, as configured) and resumes to
completion in 396 cycles. The full RTL run reports `savedWg=3,
drain=92 cycles, status=0x2, 448 output words identical`. The host-visible
evidence window is `0x14f8..0x1508`; `tests/test_host_regs.py` checks it does
not overlap early-Z, L1D v2 or the MCU extension. This is workgroup-boundary
DISPATCH preemption only: no RF/shared-memory, mid-instruction, mid-warp or
mid-DRAW state is saved.

A1a evidence markers (command-processor unified virtual memory; concept in
`docs/22-modern-gpu-architecture.md` A1a, ABI in `docs/cp-abi.md` §1.2.1/§9.7,
integration in `docs/mmu-integration.md` §3.7): `tests/cp/run_vm.sh` is the
directed CP-VM bench (remapped Sv39 ring/descriptor/TIMESTAMP, same-VA private
roots, automatic and explicit flush-by-ASID/flush-all, unmapped/non-canonical/
permission fault codes `0x49`/`0x4a`/`0x4b` with detailed walker code and
evidence, clearFault/reset recovery, legacy physical regression). The full RTL
system test `tests/run_cpvm_sim.py` drives a real DISPATCH/FENCE/TIMESTAMP ring
through translated pages, verifies vecadd output 32/32, runs a second context
with the same VA/ASID and a private root, injects an unmapped-ring fault on a
third context and repairs it with an identity leaf + `CP_VM_FLUSH` +
`clearFault`; it exits 77 without `AURORA_SIM` and is the `cp_vm_rtl` CTest
row. Legacy context 0 stays physical: the CP unit bench remains 131 cycles and
its physical path adds no CP-VM requests. The CP-VM counters/evidence live in
the free window `0x1600..0x1630`, checked disjoint by `tests/test_host_regs.py`.
Remaining gaps: shared GPU MMU/TLB hierarchy, ATS/PRI, two-stage translation,
DMA/copy-engine translation and dedicated queue engines (A1c).

A1d evidence markers (opt-in shared GPU MMU/TLB hierarchy; concept in
`docs/22-modern-gpu-architecture.md` A1d, integration/ABI in
`docs/mmu-integration.md` §8, host window in `docs/perf.md` §3.7b):
`python3 tests/shared_mmu/run_shared_mmu.py` is the directed 3-port Verilator
differential (CP+CU0+CU1: CP fill/CU hit sharing, PWC upper-level reuse, same
VA ASID/VMID isolation, global survival, flush-all/by-ASID/by-VMID,
invalidation/drain counters and concurrent root-change drain, and
CP/CU-data/CU-fetch fault attribution). `AURORA_SHARED_MMU=1 JOBS=2
scripts/build_sim.sh` builds `build/obj_dir_shared/aurora_sim`; `python3
tests/run_shared_mmu_sim.py --sim build/obj_dir_shared/aurora_sim` runs two CP
contexts executing the same `vecadd_mmu` kernel over private Sv39 trees
(CP ring/descriptor/TIMESTAMP and CU fetch/load/store all through the shared
service), remaps a leaf and verifies explicit flush-by-ASID visibility, faults
a context's CU load and recovers it after repair+flush, and checks a
`ptEnable=0` legacy physical context adds no shared translation requests.
Measured evidence (this branch): shared_mmu 26 requests — hits=8, misses=18,
walks=18, PWC hits=14, lines=40, shootdowns=5, invalidated=40, drain=20 total /
16 max, faults=6 (CP=2, CU-data=3, CU-fetch=1); shared_mmu_rtl 4,769 cycles —
shared req=31, hits=25, misses=6, walks=6, PWC hits=8, lines=8, shootdowns=5,
invalidated=37, drain=5/1, faults=1 (CU-data=1), vecadd outputs 32/32 for both
contexts and recovered context, fault VA `0x40000000`/ASID 5/VMID 0x30/code 2.
The default build keeps `sharedMmu=false` and all checked-in cycle contracts
(vecadd 1,018, saxpy 6,138, shared_reduce 3,066, g3_dual_mem 297/max_pending 2,
CP unit 131 cycles, MMU differential 331/331). New CTest rows
`shared_mmu_unit` and `shared_mmu_rtl` skip with exit 77 when their builds are
absent. Remaining gaps: ATS/PRI and remote/device TLB invalidation, two-stage
translation, DMA/copy-engine and rasterizer/ROP translation, MCU device-IOMMU
unification, hardware A/D, and multi-outstanding walkers.

A1b evidence markers (additive packet-stream ring; concept in
`docs/22-modern-gpu-architecture.md` A1b, ABI in `docs/cp-abi.md` §2.1/§9.8,
MMIO in `docs/perf.md` §3.8): `tests/cp/run_pkt.sh` is the directed CP bench
(legacy ring regression unchanged, packet ring NOP/DISPATCH/FENCE/DRAW/
WRITE_REG/TIMESTAMP matching legacy launch/raster/ROP/fence/scratch output,
multi-packet with a line-crossing packet, ring wrap, translated VA packet ring
with a second-line payload fetch, mixed legacy+packet contexts, and the
negative fault matrix `0x4c`/`0x4d`/`0x4e`/`0x4f`/`0x50`/`0x51`/`0x42` with
header/offset/opcode evidence and clearFault/reset recovery).
`tests/run_packet_sim.py` is the full RTL system test: physical packet ring on
context 0 and translated packet ring on context 1 both execute vecadd 32/32,
fence-after works, capability/opcode registers and packet counters are
checked, and a bad packet header on context 2 latches `0x4c` with evidence and
recovers through in-place repair + `CP_CTX_CLEAR_FAULT`. It exits 77 without
`AURORA_SIM` and is the `packet_ring_rtl` CTest row and `packet-rtl` in
`tests/run_all_sim.sh`. Legacy context 0 remains the reset default and its
directed cp_tb cycle/request counts are unchanged. A1c adds dedicated
graphics/compute queue-engine classes, `WAIT_OTHER` (packet opcode 13) and
CP/KCMD evidence; remaining: true overlapping graphics+compute execution,
indirect command buffers inside packets, MCU firmware packet producer/mailbox
path and descriptor-format extensions.

A2 firmware queue-scheduler evidence markers (concept in
`docs/22-modern-gpu-architecture.md` A2, ABI in `docs/11-gpu-mcu.md` §4.8/4.9
and `docs/cp-abi.md` §9.8, MMIO in `docs/perf.md` §3.9): `tests/run_gpu_mcu_sim.py`
runs the extended `--mcu-test` (202 named stages, 1,337,984 cycles on the final
A2d build) on the real PicoRV32 firmware and Verilator RTL. The A2 group covers an 8-slot firmware queue
descriptor table in MCU SRAM, descriptor validation rejection, two vecadd
queues with priorities 1 and 3 submitted low-then-high and dispatched
high-first (`SCHED_ORDER`, dispatch sequence), real DISPATCH output 32/32,
fence ack + fence-IRQ observation and doorbell-to-completion counters; a
packet-stream queue descriptor (firmware programs `CP_CTX_RING_MODE`, packet
NOP/FENCE/TIMESTAMP executes and packet counters advance); mid-grid
preemption of a 128-workgroup real compute grid (`tests/programs/sched_grid.s`)
through the firmware request (workgroup-boundary pause, saved cursor, bounded
CP drain cycles), a waiting 16-workgroup grid completing while the first is
paused, then explicit resume and byte-exact outputs for both grids (4,608
words); a bad-ring queue fault (`0x40`)
isolated from a queued good ring and cleared by `SCHED_RESET`; legacy direct
`CTX_CONFIG`/`DOORBELL`/`FENCE_WAIT` still functioning after the scheduler is
disabled; and isolated power/idle + boot/update service opcodes. The host
evidence window `0x1680..0x16ac` is disjoint (`tests/test_host_regs.py`), and
the `mcu_fw_rtl` CTest row exits 77 when no simulator/firmware is built.
A1c extends the same run to 139 stages / 408,735 cycles with the kernel
command interface ring (configure/doorbell, negative engine/ring/VM/
permission faults and clear-fault recovery, independent graphics+compute queue
dispatch with real vecadd/TIMESTAMP/FENCE, enable/disable/query/reset/preempt
controls); A2b extends it to 153 stages / 615,866 cycles. A2b adds the
bounded time-slice quantum and host/user doorbell MMIO: two equal-priority
compute queues armed through `A2B_DOORBELL_RING` execute real DISPATCHes
time-sliced at workgroup boundaries with word-exact outputs and bounded
slice/preempt cycles; two graphics queues with real triangle DRAWs fall back to
command-boundary completion (deferred/unsupported preemption status, both
colour buffers exact); unmapped/owner/engine/disabled/state/malformed
doorbells report precise accepted/invalid/fault/last evidence, while mailbox
doorbell and kernel-ring paths remain unchanged. The directed script test
`tests/run_a2b_sched_sim.py` (`a2b_sched_rtl`) independently exercises the
`MB`/`DB` simulator scripts with `PASS a2b_sched: quantum=1000, compute
slices=3 expiries=2 slice_cycles=2754, graphics deferred=2 pixels=72/72,
accepted=2 invalid=3 faults=1`.

At A2c the `--mcu-test` run was 177 stages / 940,851 cycles (A2d extends the
final run to 202 stages / 1,337,984 cycles as detailed below) with
the firmware packet producer (`MCU_CMD_PKT_JOB` builds NOP/TIMESTAMP/FENCE
and DISPATCH/FENCE streams and a full 64-byte DISPATCH descriptor in GPU
memory) executing a real vecadd grid through the CP with word-exact outputs,
fences, timestamps, CP packet counters and firmware ring base/tail/head/count
evidence. It also adds a SHA-256 update gate (16-word header + host-computed
payload digest), persistent A/B slot metadata surviving warm MCU reboot, a
monotonic anti-rollback floor, exact rejection evidence for downgrade and
corrupted payload, explicit rollback, failed-boot rollback of a tampered
pending payload, rejection of rollback with no valid alternate slot, and
acceptance of a fresh valid update after rollback while the control plane
stays responsive. The separate directed script `tests/run_a2c_fw_sim.py`
additionally covers a firmware-built DRAW packet stream + 128-byte DRAW
descriptor rendering an exact 16x16 triangle colour buffer and cold `FW`
reload activation/recovery to version 0x76. The firmware image is built as
RV32IC (`COMPRESSED_ISA=1`, `gpu_fw.bin` = 14,579 B, `.bss` end `0x3d04` /
764-byte stack headroom; the unused `.eh_frame` table is discarded by
`link.ld`) to keep the full SHA-256, A2c, A2d and A2e control plane inside the
16 KiB SRAM.

A2d extends the MCU control plane with queue-state persistence across MCU
reset/reload and firmware-written device-memory completion records. The
firmware saves each queue descriptor/state slot on mutation into
MCU-surviving RTL registers (eight slots keyed by queue id plus persisted
scheduler enabled/quantum) and restores/validates them at boot, re-arming
clean enabled READY/CONFIGURED/DONE/FAULT queues, marking in-flight RUNNING/
PAUSED/auto-requeued slots FAULT with `MCU_QUEUE_FAULT_RESTORE=0x60`, clearing
invalid descriptors and publishing restore/restore-fault/fault-code evidence.
Explicit firmware `SCHED_PERSIST` (`0x4a` bit0) and host `A2D_PERSIST_CTL`
W1P wipe paths clear persisted state; `A2D_*` window `0x1900..0x197f` exposes
slot readback, validity/wipe/restore evidence and completion-ring
configuration/tail/count/sequence/fault/last-record evidence. A completion
ring (base/size/entry 32 or 64, configured via mailbox `CQ_CONFIG 0x4b` or
kernel-ring `KCMD_OP_CQ_CONFIG=8`, invalid address/size/entry faulting loudly)
receives exact little-endian 32-byte firmware-written records through the MCU
aperture for completion, fault, preemption and reset events (queue id, engine
class, status/flags, record sequence, 64-bit queue fence, head index, payload),
in completion order, with 64-byte entries zero-padding the tail. The new
directed script `tests/run_a2d_qpersist_sim.py` (`a2d_qpersist_rtl`) covers
compute DISPATCH + triangle DRAW work, warm reset descriptor persistence and
re-arm of a READY packet queue, in-flight cold-reload fault restore, exact
device-memory completion/fault/preempt/reset records, invalid completion-ring
fault evidence, explicit firmware/host persist wipe, and legacy mailbox/
kernel-ring/A2b/A2c paths. On the A2d firmware build the complete 202-stage
`mcu_fw_rtl` run passed in 1,337,984 cycles with all A2/A1c/A2b/A2c stages
retained; on the A2e firmware build the bounded A2d-only stage subset was
rerun (`AURORA_MCU_A2D_ONLY=1`, 25 `mcu-a2d-*` stages PASS, 259,387 cycles),
while the new A2e directed script completed in 207,187 cycles (full 202-stage
rerun intentionally omitted under the bounded-regression rule).

A2e extends the same firmware/MCU path with a bounded **hardware
completion-queue writer/DMA engine** inside `GpuMcu` and a new disjoint host
window `HWCQ_*` at `0x1a00..0x1a7f`. The host stages/validates ring
base/size/entry config (`apply`/`wipe`/`reset` commands) and reads precise
fault code/source/field/address/data evidence, tail/count/sequence/last-record,
DMA-write/last-cycle/commit/abort diagnostics, sticky completion/fault IRQ
status/mask/clear and the masked IRQ-line bit (`io.irq` contribution). When
the engine is enabled, the firmware scheduler's existing `cq_write_record`
path stages completion/fault/preempt/reset events through the MCU mirror/event
block at `0x5000..0x50ff`; the RTL validates the event fields, builds the same
32/64-byte little-endian record (64-byte zero padding) and DMA-writes it
through the shared MCU aperture master and device IOMMU in 32-bit strobed
dwords, committing tail/count/sequence/last-record and completion IRQ only
after every dword succeeds. Reconfig/wipe/disable/reset abort an in-flight
record cleanly (`HWCQ_ABORTS`, no ring-state/IRQ advance, at most one partial
word may remain); MCU reset clears all HWCQ state/evidence. Legacy A2d
firmware-written records remain the default whenever the window is not
enabled. `json-v1` confirmed 127 rows / 72 `SKIP_RETURN_CODE` entries with `AURORA_SIM` configured (base 126/71 + `a2e_hwcq_rtl`), and host `ctest -E 'sim|rtl'` is 53 rows: 51 passed + 2 skipped (`shared_mmu_unit`, `cts_deqp_api`) in 7.23 s; Python suite 544 tests / 5 skipped OK. Firmware remains RV32IC and the linker drops the unused `.eh_frame` table so `.bss` ends at `0x3d04` (764-byte stack headroom below `_stack_top=0x4000`). The new directed script `tests/run_a2e_hwcq_sim.py` (`a2e_hwcq_rtl`)
covers host-window config faults (base alignment/high/range, size, entry),
real compute DISPATCH + graphics DRAW completion, DONE-queue reset, bad-ring
fault, 128-WG preemption/resumed completion records via the hardware DMA path,
exact device-memory 32-byte and zero-padded 64-byte record dumps, completion
and fault IRQ status/line/mask/W1C behavior, wipe/reconfig/restart,
busy-abort/wipe recovery, and warm-reset clearing; it also confirms legacy
mailbox responsiveness. Measured directed run: **PASS** 207,187 cycles /
677.52 s (`PASS a2e_hwcq: cycles=207187 records=6+1+1+1 writes=89 faults=5
aborts=1`), with config-fault status/IRQ evidence `0xA8`/`0x2`/MCU bit5,
completion IRQ `0x1`/status `0xB3`/MCU bit5 then W1C clear, 32-byte records
bit-exact with tail `0xC0`/count 6/seq 6/writes 48, 64-byte records zero-padded
with tail `0x40`/count 1/seq 1/writes 72, busy-wipe `aborts=1` with tail/count
0 then a clean 64-byte restart record (cumulative writes 89/commits 9), and
all HWCQ/IRQ state zero after warm reset. The A2d directed row was also rerun
on this firmware: **PASS** 259,629 cycles / 850.01 s (`cycles=259629
records=6+1 restored=5 wipe_count=2 inflight_fault=0x30002`; the +1 HWCQ
status read per completion record preserves all A2d record/restore evidence
and default behavior).

Remaining A2/A1 gaps: true overlapping graphics+compute execution, full
scatter/gather or multi-entry hardware completion queues with MSI/protected
consumer doorbells (A2e is one outstanding record writer with IRQ/status
evidence, not a general DMA ring), hardware-protected per-user doorbells,
per-queue preemption beyond workgroup/command boundaries, general/indirect
packet buffers beyond the bounded A2c producer, power-fail/flash persistence
(A2d is bounded MCU-reset persistence in model registers and faults in-flight
work rather than resuming it), hardware root-of-trust/signed live flash update
(A2c is a functional SHA-256/A-B metadata model), and real clock/power-domain
gating.

`scripts/build_sim.sh` re-elaborates unless `SKIP_RTL=1`. `--dump-fb` writes a
P6 PPM. Current RTL snapshot: the Verilator `vecadd` writes all 32 values
(1,020 cycles) and `atomic_sum` matches the emulator word-for-word
(3,068 cycles), both with `STATUS.done` asserted. `aurora_sim --coalesce 0`
restores the serialised LSU in the same binary for A/B transaction counts.

## 4. Waveforms, traces, coverage
`aurora_sim --trace` is parsed but a no-op; the Verilator build does not enable
tracing. The target is `--trace --trace-fst` with `Verilated::traceEverOn(true)`
and an FST kept only on failure. Coverage is disabled (`VM_COVERAGE=0`);
enabling `--coverage` and line/toggle reports is a CI task. The emulator
exposes `Result.cycles`, `instructions`, `lane_instructions`, `exit_codes`.
The RTL now has cycle-accurate performance counters, a 512-entry per-CU
workgroup trace ring and a 64-entry PC hotspot table, sampled through the
`0x0200..0x12ff` MMIO window (docs/perf.md); this is a counter snapshot, not an
instruction trace or PMU sampling.

## 5. Rasterizer coverage rules (G6.2 increment 1 + target)
Implemented in the RTL rasterizer, the Python model and the host reference:
- 16.16 edge functions sampled at pixel centres (the 2×2-quad version is the
  next slice), inside the viewport- and scissor-clamped bounding box.
- Vulkan top-left fill rule evaluated in the canonical positive-area
  direction (screen y down): top iff `dy == 0 && dx > 0`, left iff `dy < 0`.
  Both input windings canonicalise to the same traversal.
- Shared edges are owned by exactly one triangle: `run_assembler.py` emits
  the two halves of a quad and asserts the diagonal pixels appear in one
  fragment stream only (`coverage(T1) ∩ coverage(T2) == ∅`, union = 256
  pixels); `raster_rules_rtl` asserts the same at the Vulkan/ICD pixel level,
  including depth (a duplicate would lose the depth test).
- Scissor: signed offset plus non-negative extent intersected with the
  viewport. Negative offsets, zero extents and off-screen rectangles produce
  an empty fragment stream. Directed cases cover subrect, negative and empty
  scissor in `run_assembler.py`; the Vulkan/ICD test covers a subrect and a
  rectangle clipped by the framebuffer.
- Degenerate, zero-area and off-screen triangles produce zero fragments and
  no faults; the reference differential uses a seeded random corpus and both
  windings.
- G6.5 adds fixed-pattern 4×/8× MSAA on the RTL rasterizer/ROP: per-sample
  coverage, per-sample depth test/write, per-sample RGBA8 colour and an exact
  N×→1× resolve. With `sampleShadingEnable` and `minSampleShading = 1.0` the
  rasterizer emits one record per covered sample with sample-position depth
  and smooth/noperspective interpolation; the fragment shader runs once per
  covered sample, reads `gl_SampleID`/`gl_SamplePosition`/`gl_SampleMaskIn`
  and may write `gl_SampleMask`, and the ROP updates only that sample.
  Fractional `minSampleShading` and G6.5h alpha-to-coverage/alpha-to-one are
  supported at 4×/8× (1× alpha flags and MSAA derivatives fail loudly).
  `alpha_coverage_host`/`alpha_coverage_rtl` cover the ordered target-0
  alpha threshold masks, alpha-to-one before blend/store, MRT/sample-mask/
  per-sample-shading/resolve interactions and the negative matrix. G6.5b
  adds per-sample 8-bit stencil on D24S8/D32S8 (all compare ops,
  pass/fail/depth-fail ops, read/write masks) and MSAA fast clear for 1..4
  RGBA8 colour targets and D24/D24S8/D32/D32S8 depth/stencil through the ROP,
  render passes, `vkCmdClear*Image` and dynamic rendering. `msaa_rtl` checks
  edge/interior coverage, the per-sample depth split
  and the resolve average against the host reference model for both counts
  plus raw sample-shaded records; `sample_shading_host`/`sample_shading_rtl`
  check the builtins, sample-position interpolation, per-sample depth pass/fail,
  sample masks and exact resolve against an independent model and a
  RefBackend-vs-RTL byte differential; `msaa_pipeline_rtl` runs the ICD suite
  on `AURORA_VK_BACKEND=sim`.
- G6.2d adds bounded fragment derivatives (`OpDPdx`/`OpDPdy`/`OpFwidth`) for
  the two RTL-interpolated varyings. The rasterizer appends a second 64-byte
  line with forward differences to the helper-extrapolated `(x+1, y)` and
  `(x, y+1)` pixel centres, so partial-edge quads extrapolate the plane rather
  than returning zero; `derivatives_rtl` compares the derivative bands
  RefBackend vs RTL byte-exactly. Flat, third-location and 4×/8× MSAA
  derivative requests fail loudly.
- G6.6f consumes the same staging area for implicit texture LOD: the compiler
  reserves it for `OpImageSampleImplicitLod`/`OpImageSampleDrefImplicitLod`,
  propagates gradients through add/sub/mul/negate and vector composition, and
  lowers the sample to `TEX.GRAD` (`rd..rd+3`, UV derivatives in
  `ra+2..ra+5`, compare reference in `ra+6`). The TMU computes the LOD from
  `rho = max(|ddx_u|·w, |ddx_v|·h, |ddy_u|·w, |ddy_v|·h)`, adds the Q4.4
  bias and applies the integer-quantized `[minLod, maxLod]` clamp before the
  mip-pair/trilinear selection. A coordinate with no fragment-input gradient
  and MSAA derivatives are rejected loudly; `TEX`/`TXL`/`TLD` stay
  explicit/no-LOD. G6.6i reuses the same four derivatives for bounded
  major-axis anisotropy: `TEX.GRAD` compares the L-infinity U/V axis lengths
  (`uLen=max(|ddx_u|·w,|ddy_u|·w)`, `vLen=max(|ddx_v|·h,|ddy_v|·h)`), selects
  the longer axis (ties pick U), and picks 1/2/4 taps from ratio tiers
  `major >= 2*minor` / `major >= 4*minor` capped by `maxAnisotropy`, sampled
  at this LOD; `TEX`/`TXL` retain the fixed U-axis maximum. This is a bounded
  major-axis filter, not a full rotated/elliptical footprint.
- Still deferred: arbitrary implementation-chosen fractional sample subsets
  and averaged centroid aggregation, `gl_FragCoord` sample offsets, more than
  two RTL-interpolated non-flat varying locations, full rotated elliptical
  anisotropy and MSAA derivatives (including derivatives of
  centroid-qualified inputs). Alpha-to-coverage/alpha-to-one are bounded to
  the documented 4×/8× ordered-threshold/format-max contract.
  RTL depth and 2×2 quads are implemented; the 2×2 scan is the emission order
  and the quad mask is explicit at box/viewport edges.

## 6. FP corner cases
Vectors for every FP op: `+0`, `-0`, `1.0`, `-1.0`, smallest/largest normal,
smallest/largest subnormal, `±Inf`, quiet/signaling NaN payloads. Required:
`-0 == +0`; NaN propagates as `0x7fc00000`; `FMIN/FMAX` return the non-NaN
operand; `F2I` saturates and maps NaN to 0; denormals are supported end to end.
`FFMA` must be fused in the target; current RTL computes `FMUL` then `FADD`.
`FDIV`, `FSQRT`, `FRCP`, `FRSQ`, F16/BF16 conversions, and `FLO` currently
fault in RTL (the emulator implements them).

## 7. Validation layers and faults
The Khronos validation layer is external; tests run with
`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` and treat validation errors as
failures. Fault injection covers illegal instruction, misaligned access, page
fault, divergent branch, barrier deadlock, trap, watchdog (ISA codes 1–7), and
AXI errors once the SoC bridge/controller is exercised under fault injection.
Since G7.6b every CU fault also latches a precise first-fault record (PC, fault
code, lane/warp, virtual address, load/store/fetch access) that the directed CP
bench, the SoC `--ring-multi` CU-fault stage and the four `--mmu`
instruction-fetch fault cases check exactly; the CP mirrors it per context with
the command opcode and context id.

## 8. CI plan
No CI file is checked in. Target jobs: Python (`unittest`, assembler
round-trip); RTL (JDK 21 + sbt cache + Verilator build + smoke/vecadd logs);
driver/Vulkan once they exist. `.tools/` (about 3.4 GiB here) is cached by key; RTL/sim
artifacts upload only on failure. Every command above must run unmodified in
CI.

See [`docs/07-roadmap.md`](07-roadmap.md) and
[`docs/08-build.md`](08-build.md).

## 9. Measured bring-up results (simulator)

| Test | Command | Result |
|---|---|---|
| vecadd (32 lanes) | `aurora_sim --image build/vecadd.img --grid 1 --block 32` | 1,018 cycles, C[0..31]=0..31; 6 L1 data requests (6 line) vs 96 serialised |
| saxpy loop (32 iterations) | `aurora_sim --image build/saxpy.img --grid 1 --block 1` | 6,138 cycles, y=3.0..80.5; single-lane groups stay per-lane (97 word requests) |
| shared reduction + barrier | `aurora_sim --image build/shared_reduce.img --grid 1 --block 32` | 3,066 cycles; 496 at 0x2000 |
| atomics (`ATOM`/`ATOMS`/`RED`/CAS) | `python3 tests/run_atomics_sim.py` | 3,068 RTL cycles; 1,344/1,344 words match the emulator; ATOM.ADD old values 0..31, CAS success/failure, RED counter 37, shared ATOMS old values 0..31 |
| Vulkan general-compute atomics (G5 increment) | `ctest -R '^(llvm_compiler|sim_backend_unit)$'` | `llvm_compiler` PASS: `atomic.spv` (2×64 threads, 13 contended atomics per invocation) compiles to 245 AISA words / 13 `ATOM`/`ATOMS` words, executes 980 warp instructions on RefBackend with every final word and returned old value checked; `OpAtomicISub` covered by a hand-built SPIR-V module (RefBackend); 64-bit atomics, unknown selectors, QueueFamily scope, volatile semantics and misaligned addresses rejected. `sim_backend_unit` PASS: same kernel on the RTL model, 20,457 cycles, 2 workgroups × 64 threads. 32-bit integer RMW only; 8/16/64-bit, FP and scoped class-7 atomics deferred |
| Vulkan general-compute storage images (G5 increment) | `ctest -R '^(llvm_compiler|sim_backend_unit|storage_images|storage_images_rtl)$'` | `llvm_compiler` PASS: `storage_image.spv` (16×16 RGBA8 copy, `OpImageRead`/`OpImageWrite`/`OpImageQuerySize`) compiles to 221 AISA words, executes on RefBackend with all 1,024 bytes exact; a 3×3 grid (out-of-range invocations) leaves the image unchanged and `storage_image_robust.spv` returns zero for an out-of-range read; `rgba32f` is rejected with a format diagnostic. `sim_backend_unit` PASS: same copy on RTL, 2,025 cycles, 64 lanes. ICD `storage_images` PASS: descriptor/pipeline-layout validation, image upload, dispatch and `vkCmdCopyImageToBuffer` byte comparison, plus negative RGBA32F/mipmapped/non-STORAGE-image/type-mismatch cases. `storage_images_rtl` PASS: same ICD pipeline on `aurora_sim`, 2,025 cycles. RGBA8 only; RGBA32F/integer formats, mipmapped/arrayed storage images and image atomics deferred |
| Vulkan descriptor arrays + buffer device address (G5 increment) | `ctest -R '^(spirv_compiler\|llm_extensions\|sim_backend_unit)$'` | `spirv_compiler` PASS: `descriptor_indexing.spv` (4-element storage-buffer array, dynamic push-constant index) compiles to 37 AISA words with binding 0 occupying slots 0x100..0x130 and binding 1 at 0x140, executes on RefBackend for indices 2/0 (32/10) and an out-of-range index faults on the zero slot; `bda.spv` (`buffer_reference`, `OpConvertUToPtr`, pointer load/store) compiles to 34 words and executes on RefBackend: result 10.5 written through the pointer plus index 7→8, invalid pointer `0x10` faults, and narrow-address/RTL compilation is rejected with a `PhysicalStorageBuffer` diagnostic. `llm_extensions` PASS: both extensions/features advertised on the host, `vkGetBufferDeviceAddress` returns a 16-byte-aligned address only for an address-usage buffer, and fixed-4/variable-2 descriptor-array layouts plus partial binding/update-after-bind are accepted while image arrays are rejected. `sim_backend_unit` PASS: the same descriptor-array shader on the RTL (1,001 cycles, index 3→43, index 1→21), and BDA compilation is rejected. Runtime/image descriptor arrays and BDA on RTL are deferred and rejected loudly |
| lane coalescer (9 kernels) | `python3 tests/run_coalesce_sim.py` | coalesced vs serialised on one build: contiguous 64 → 4 L1 requests and 36 → 6 external memory requests (data-path 34 → 4); strided/1-2-byte kernels identical; 64-bit contiguous 128 → 8 L1 requests / 70 → 10 memory requests and same-word 192 → 69 L1 requests / 132 → 72 memory requests; all dumps byte-identical to each other and the emulator |
| `SharedMem` atomic unit TB | `python3 tests/atomics/run_smem.py` | 120/120 requests match the Python model (all eight selectors, 32-lane ADD, signed MIN/MAX, CAS) |
| G3 scheduler/scoreboard/bank unit benches | `scripts/sbt.sh hw test` | 7/7 pass: RR rotation and sparse masks, GTO oldest-warp pick, scoreboard per-warp blocking/complete/flush, two-warps-pending `maxPending=2`, bank probe conflict-free/2-way/32-way/broadcast/64-bit, banked `SharedMem` round-trip |
| G3 two-warp scoreboard + bank-conflict RTL | `python3 tests/run_g3_sim.py` | `g3_warp_dual` (block 64, 2 warps) 1,016 total / 242 grid cycles: C[i]=2i+3, 4 dispatch / 4 complete, `max_pending=2`, 229 pending warp-cycles, 47 eligible vs 28 grants; `g3_dual_mem` 305 grid cycles with `max_pending=2` (single-slot A/B: 445 cycles, `max_pending=1`) and 148 vs 261 long-scoreboard stalls; `g3_smem_bank` 1,016 cycles: data matches the emulator, 6 warp accesses / 192 lane-word accesses / 70 bank cycles / 64 conflict cycles |
| G3.4 multi-slot LSU (2 warps, 2 loads) | `python3 tests/run_g3_sim.py --baseline-sim build/obj_dir_s1/aurora_sim_s1` | PASS: `g3_dual_mem` (block 64, two warps, two `LDG` + one `STG` each) matches the emulator word-for-word; 2-slot `max_pending=2`, 305 grid cycles, 148 long-scoreboard stalls, 348 pending warp-cycles vs the `AURORA_LSU_SLOTS=1` build's `max_pending=1`, 445 cycles, 261 stalls and 338 pending warp-cycles. Same 6/6 dispatch/complete. Atomics/MMU stay single-outstanding; L1D/shared/L2 remain single-outstanding. Flow-through request queues keep single-request latency identical to the pre-G3.4 FIFO path. |
| G3.5 L1D v2 unit TB | `tests/l1/run.sh` / CTest `l1_rtl` | PASS: 58/58 checks in 410 cycles. 256 sets x 2 ways, 64 B lines / 2 x 32 B sectors, 4 MSHRs; cold miss then warm hit, both sectors valid after one fill, LRU evicts the clean victim, two same-line misses merge into one external fill, a hit is serviced while a fill is outstanding (`hit_under_miss`), a fifth distinct-line miss waits for an MSHR (`mshr_full`), write-through/no-write-allocate + write-hit invalidation, 512-bit line read/write, atomic RMW invalidation and flush. Summary: `read_req=29 hit=6 miss=49 sector_r=57 sector_h=7 sector_m=50 evict=2 mshr_alloc=22 mshr_merge=1 mshr_full=26 hum=1` |
| G3.3 divergence/reconvergence RTL | `python3 tests/run_g3_sim.py` | `g3_divergence` 1,016 cycles: nested data-dependent if/else + per-lane `PBREAK` loop, every lane value and both reconverged `%lanemask` words match the emulator; `g3_divergence_peel` 1,016 cycles: ten pending continuations in one region drain LIFO and reconverge; `g3_divergence_fault` faults with ISA code 1 as the emulator does |
| A3 shader-cluster wide model (fast vs wide) | `AURORA_WIDE_SIM=1 scripts/build_sim.sh`; `python3 tests/run_cluster_sim.py`; CTest `cluster_wide_rtl` | **PASS**: wide configure/elaboration `numCU=2 clusterCUs=2 clusters=1 warpsPerCU=4 lsuSlots=4`; wide `CU.sv` 544.4 s / 222 MB; ABI check `CU: 169 ports, 2 top instance(s)` / `L2 111`, `GpuMcu 195`, `CP 321`, `ROP 92`, all `[abi] OK` (fast ABI: `CU: 167 ports, 1 top instance(s)`); `run_cluster_sim.py`: vecadd/saxpy/shared_reduce/g3_warp_dual/g3_dual_mem/g3_smem_bank 1,536 words each, cluster_grid 256 words, wide-only cluster_warps (block 128) 256 words, mixed two-grid script 384 words — every word matches the emulator on both models; wide config `num_cus=2, cluster_cus=2, num_clusters=1, warps_per_cu=4`; all 27 checked aggregate counters equal the sum over both CU windows; cluster_grid grid 8 x block 32 distributed 4/4 workgroups over CU0/CU1, **fast 10,055 vs wide 5,052 grid cycles = 1.99x**; cluster_warps grid 2 x block 128 distributed 1/1 over both CUs, 440 wide grid cycles, each CU `warp_issued=[16,16,16,16]`, `max_pending=4`; mixed two-grid script fast 836 vs wide 452 grid cycles = 1.85x. Fast regressions unchanged: smoke 1,018/6,138/3,066 cycles, G3 slice (g3_warp_dual 1,016 cycles, g3_dual_mem 297 grid cycles / `max_pending=2`, g3_smem_bank 1,016 cycles), Chisel 13/13, l1/l1i/l2 unit benches PASS, host CTest `-E 'sim|rtl'` 36 pass + 1 skip, Python 506 tests / 5 skipped. CTest `cluster_wide_rtl` is optional/skip-77 when either simulator is absent (measured 281.05 s when both models are built); the shared single-outstanding MemArbiter/L2 and one time-multiplexed SIMD32 datapath per CU remain documented gaps (true per-SIMD32 datapaths, scalar/SGPR split, vector RF banking, export bus, L2/pipelined fabric and wave64 compute-only are future work) |
| G3.3b subgroup/warp ops + per-lane EXIT codes | `python3 tests/run_g3_subgroup_sim.py` | `g3_subgroup` 2,040 cycles: full 32-lane mask, a divergent even/odd path mask and a post-`KILL` 16-lane mask; every word matches the emulator (`BALLOT.SYNC` 0xffff/0x00ff, `MATCH.ANY` 0xffff0000/0x000f..0xf000, `REDUX.ADD` 496/120/376, signed `MIN` -20/-8, `MAX` 11/7, `AND` 0, `OR` 31/15, `XOR` 0); `g3_exitcode` 1,016 cycles: lanes 0..15 exit with codes 1..16, running lanes read `%exitcode`=0 and the dump matches the emulator; an undefined `REDUX` selector, a split-warp `BALLOT.SYNC` and ten raw reserved-field/operand vectors all fault with code 1 |
| Vulkan wave32 subgroup lowering (G2/G3/G5) | `ctest -R '^(llvm_compiler\|sim_backend_unit)$'`; `ctest -R '^g3_subgroup_rtl$'`; `test_extensions` | `llvm_compiler` PASS: `subgroup_vote` (523 AISA words), `subgroup_arith` (1,815), `subgroup_float` (1,552), `subgroup_shuffle` (199), `subgroup_divergent` (252), `subgroup_workgroup48`/`subgroup_workgroup128` (368 each) match the CPU model word-for-word on RefBackend; raw AISA `BALLOT.SYNC`/`MATCH.ANY`/`REDUX`/`MOV UR`/`SHFL.XOR` executes on RefBackend; clustered/partitioned ops, non-Subgroup scopes, 64-bit/8/16-bit subgroup forms and graphics-stage subgroup use are rejected loudly. ICD extension test PASS: subgroup size 32, compute stage, basic/vote/arithmetic/ballot/shuffle/shuffle-relative/quad operations, `quadOperationsInAllStages=FALSE`, `subgroupBroadcastDynamicId=TRUE`; clustered/partitioned and extended-types capabilities are not advertised. `sim_backend_unit` PASS (240 checks): the six subgroup kernels run on the RTL model and are byte-identical to RefBackend over all output words — `subgroup_vote` 5,097 cycles, `subgroup_arith` 11,241, `subgroup_float` 9,193, `subgroup_shuffle` 2,025, `subgroup_divergent` 3,049, `subgroup_workgroup48` (two waves, partial second wave) 4,073 cycles / 2,048 words. `g3_subgroup_rtl` PASS: raw G3.3b slice unchanged (`g3_subgroup` 2,040 cycles, `g3_exitcode` 1,016 cycles, fault vectors code 1); the RTL path also covers inactive/out-of-range `SHFL.DOWN` returning the issuing lane's own value and signed `REDUX.MIN` over a partial active mask. Fast contracts unchanged: vecadd 1,018, saxpy 6,138, shared_reduce 3,066 cycles; G3 `g3_dual_mem` 297 grid cycles / `max_pending=2`. Deferred: clustered/partitioned operations, 64-bit and 8/16-bit subgroup extended types, subgroup ops/builtins in graphics stages, non-Subgroup scopes, and executing block-128 subgroup kernels on the fast 2-warp RTL model (block-128 is verified on RefBackend/CPU; the wide 4-warp model can execute it) |
| G4.3 RTL fence increment | `python3 tests/run_fence_sim.py` | PASS: MP `(0,1)` and SB `(1,1)` are permitted, forbidden outcomes rejected; directed producer/consumer matches the emulator (`r_x=1, r_cnt=1, r_cnt2=11, r_flag=1`) on both the 2-slot and `AURORA_LSU_SLOTS=1` builds. `g43_fence_mp` and `g43_fence_mp_cta` both report exactly `smsp__membar_gpu_ops=3`, wait=532, L2 flush=532 (3,064 cycles); legal raw `RELAXED.CTA`/`REL.SYS` words execute and scope 3 / reserved `imm18`/`typ`/`sat`/`abs` fields fault with code 1. The fence owns the whole multi-slot LSU and advances the PC at start; MEMBAR is excluded from the generic control PC-advance so a parked fence retries instead of being skipped. |
| G4.2c hashed slices | `AURORA_L2_SLICES=2 tests/l2/run.sh`; `python3 tests/run_l2_sim.py --sim build/obj_dir_s2/aurora_sim_s2 --slices 2` | PASS: unit TB 1 slice 1,064 cycles (118 checks) / 2 slices 854 cycles (126 checks) / 4 slices 731 cycles (126 checks), same-local-set/different-slice alias and coherence, per-slice counter sums, merge/hit-under-miss/ECC/compression/atomic checks; integration 9 kernels byte-identical on/off, `l2_bench` requests spread near-evenly across slices with in-slice counters summing to global, `l2_assoc` 124 hits / 9 misses / 0 evictions, in-slice counters sum to global, external-memory counts unchanged |
| A3b pipelined multi-slice L2/fabric (opt-in) | `AURORA_L2_PIPE=1 AURORA_L2_SLICES={1,2,4} tests/l2/run.sh`; `python3 tests/run_l2_pipe_sim.py`; fast/wide builds loop | **PASS.** Unit TB: default serial 1 slice 1,064 cycles (118 checks) / 2 slices 854 (126) / 4 slices 731 (126); pipelined depth 4 1 slice 134 checks / 2 and 4 slices 142 checks, same-line read/write/atomic ordering + flush, out-of-order response-id routing, per-slice busy/peak/response-cycle sums. 15-request cold burst at latency 24: serial 382 cycles (peak out 1) for 1/2/4 slices; pipe depth 4 **139 / 78 / 46 cycles**, peak external outstanding **4 / 8 / 15** for 1/2/4 slices; pipe depth 2 two slices 110 cycles peak 4. Integrated `l2_pipe_bench` (grid 2, byte-exact vs emulator and L2 on/off, 1,536 words): fast 1 CU block 64 at harness `--mem-latency 64` serial 3,638 grid cycles vs pipe 3,396 (peak out 2; pipe 1/2/4 slices equal because two resident warps cap concurrency); at latency 16 serial 2,044 vs pipe 2,244 with busy cycles reduced; 2 CU wide block 128 latency 16 1 slice grid 1,447 / peak 4 / busy 696 vs 2 slices grid 1,685 / peak 8 / busy 403; latency 64 1 slice grid 2,219 / peak 4 / busy 1,742 / depth-stall 121 vs 2 slices grid 2,404 / peak 8 / busy 1,123 / depth-stall 60 (slice-overlap counters show parallel service; the microbenchmark's lane-walk/scheduler tail dominates wall cycles). RTL ABI check L2 132 ports, CU 167 fast / 169 wide (2 instances). Fast regressions unchanged: smoke 1,018 / 6,138 / 3,066; G3 `g3_dual_mem` 297 grid cycles / `max_pending=2`; l1 410 cycles, l1i 306 cycles; 9-kernel L2 on/off differential passes on both serial and pipe 1-slice builds; atomics/fence RTL slices pass on the pipe build; Python 509 tests / 5 skipped; host CTest `-E 'sim|rtl'` 37 pass + 1 skip. Remaining measurement gaps: wide 4-slice and wide serial RTL rebuilds were not completed on the host time/memory budget; standalone L2 covers the 1/2/4 serial-vs-pipe matrix and fast integrated covers 1/2/4 pipe. |
| Random int ISA differential (ALU/SETP/MISC) | `python3 tests/random_isa/run_random_isa.py --seeds 64 --instructions 300` | PASS: seeds 0..63 × 300 random body instructions, every GPR/predicate dump word matches the emulator; RTL execution count equals the assembled instruction count; max 12,551 RTL cycles |
| Random FP32 differential (finite normals) | `python3 tests/random_isa/run_random_isa.py --seeds 32 --instructions 200 --kind fp` | PASS: seeds 0..31 × 200 FADD/FSUB/FMUL/FMIN/FMAX/FSETP instructions, every GPR/predicate word matches the emulator; max 12,031 RTL cycles. The first FP run found and fixed real FPU bugs (FMIN/FMAX signed zero, FADD zero sign, FP32Mul subnormal normalization and overflow) |
| Random memory differential (G8.2c, 32-bit LDG/STG) | `python3 tests/random_isa/run_random_isa.py --seeds 32 --instructions 200 --kind mem` | PASS: seeds 0..31 × 200 seeded `LDG`/`STG` `.U32`/`.S32` instructions (aligned word offsets, optional predication, load→ALU/store reuse) over an initialized 8 KiB window; every GPR/predicate word and all 2,048 data words match the emulator; RTL execution count equals the assembled count; max 37,775 RTL cycles on the G3.5 v2 L1D. Deferred: 64/128-bit, unaligned/byte/half-word, atomics, shared/constant/local, cache operators, MMU, coalescing/miss stress, control flow and faults |
| L2 scale-out: 8/16 hashed slices, banked slice storage, pipelined QoS scheduler (G4.2c/A3b increment) | `tests/l2/run.sh` matrix `AURORA_L2_SLICES={1,2,4,8,16}` serial/pipeline; `AURORA_L2_BANKED=1 AURORA_L2_QOS=1`; `--random`; `tests/run_l2_sim.py --sim ... --slices 16 --pipe 1`; `tests/run_l2_pipe_sim.py --sim build/obj_dir_l2pipe16/aurora_sim_l2p16 --slices 16 --pipe 1`; CTest `l2_unit_rtl`, `l2_slice16_rtl`, `l2_pipe_banked_qos_rtl`, `l2_integration_rtl`, `l2_pipe_slices16_rtl`, `l2_slices16_integration_rtl` | **PASS.** Directed L2 unit bench (16 KiB/4-way/4-MSHR bench, 1/2/4/8/16 slices): default serial 1-slice 1,064 cycles (119 checks) unchanged; serial 16-slice base phases 643 cycles (127 checks) and with `--random` 2/4/8/16-slice 2,019/1,801/1,672/1,618 cycles (128 checks each); pipelined depth-4 banked+QoS `--random` on 1/2/4/8/16 slices 2,610/2,302/1,937/1,746/1,664 cycles (139/156 checks). All cover same-line read/write/atomic ordering + flush, out-of-order response-id routing, per-slice counter sums/unused zero, **banked even/odd overlap** (`L2_BANKS=2`, `bank_parallel=1`, `bank_conflict=0` in the directed fill-vs-slot phase), same-line ordering with QoS enabled, QoS grant/row/class/age consistency, and **randomized 32-round read/write/atomic mix vs sequential reference model** (`--random`, 16 lines across all slices/banks, periodic flush/invalidate). 15-request cold burst at latency 24 across hashed slices: peak external outstanding **4/8/15/15/15** for 1/2/4/8/16 slices (wrapper 16-id cap; per-slice peak <=4), 138/75/46/46/46 cycles (busy 127/68/39/39/39, resp_n 15, resp_cyc 360). Row-locality A/B (15 reads, even-slice row A / odd-slice row B, 1 KiB row model penalty 16): round-robin vs FR-FCFS cycles **76/35 (2 slices), 53/25 (4), 50/22 (8), 48/21 (16)**. 16-slice pipelined+banked+QoS full-model ABI check `L2 239 / GpuMcu 215 / CP 362 / ROP 98 / CU 173` ports, all `[abi] OK`; build: `L2.sv` 26.0 s, `CU.sv` 185.8 s, Verilator 303.8 MB sources / 82 modules / 430 C++ files, wall 474.1 s (`JOBS=2`), peak alloc 2.8 GB (default 1-slice: 244.9 MB / 64 modules / 445.6 s / 2.2 GB). Integrated `run_l2_pipe_sim.py` on the opt-in 16-slice model: 1,536 words byte-exact vs emulator and L2 on/off, peak external outstanding 2, grid cycles 2,244 (latency 16) / 3,396 (latency 64), QoS grants 44 (row hit 34 / miss 10); `run_l2_sim.py --slices 16 --pipe 1` passes the on/off byte-exact differential for vecadd/saxpy_f32/shared_reduce/atomic_sum/l2_wbstore/coalesce_contig/l2_assoc/l2_zero and l2_bench (16-slice `l2_bench`: 1,541 requests, 1,540 reads, 768 hits / 772 misses, 772 fills, 49,472 read bytes, 16-slice request spread 96..98 each, cycles 112,634 on / 105,466 off), per-slice counters sum to global and unused slots read zero. CTest new rows measured PASS: `l2_unit_rtl` 40.39 s, `l2_slice16_rtl` 242.09 s, `l2_pipe_banked_qos_rtl` 148.76 s, `l2_pipe_slices16_rtl` 73.59 s; skip-77 verified for missing simulator paths. Default serial regressions unchanged: smoke 1,018 / 6,138 / 3,066; G3 `g3_dual_mem` 297 grid cycles / `max_pending=2`; l2_bench latency16 serial grid 2,044; host CTest non-sim 48 pass + 2 skip (50 tests), Python 536 tests / 5 skipped OK. Remaining gaps documented in docs/03/13/22: single-slice external port stays FIFO, wrapper scheduler has no refresh/DRAM-bank timing or request QoS sideband, 128 B lines/write-back, sector-fill MSHRs, ECC scrub-on-read, cache-policy hints, compressed backing/MESI, full memory controller |
| Bounded 64-bit integer ALU slice (G1.7 RTL + compiler) | `python3 tests/run_alu64_sim.py --sim build/obj_dir/aurora_sim`; `python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim --kind i64 --seeds 8 --instructions 100`; `AURORA_SIM=$PWD/build/obj_dir/aurora_sim ./build/vulkan/test_sim_backend`; `ctest --test-dir build/vulkan -E 'sim|rtl' -j2`; `scripts/sbt.sh hw test` | PASS: directed arithmetic/bitwise/shift/compare/select/widen/uniform/R0 program 261 instructions / 1,024 dumped words word-exact in 6,136 RTL cycles (45 SYS instructions); new wide program 729 instructions / 1,024 words word-exact in 15,352 cycles (90 SYS) covering signed/unsigned `MUL64`/`DIV64`/`REM64`/`MIN64`/`MAX64`, `NEG64`/`NOT64`, class-7 immediate forms, uniform pair/scalar sources and predication; predication/divergence program 69 instructions / 1,024 words word-exact in 6,136 cycles (18 SYS); 53/53 raw illegal encodings fault code 1 in both emulator and RTL (odd/misaligned pairs, reserved fields/selectors, uniform pair range, op-31 selector/immediate reserve bits, invalid predicate destination). Random i64: 8 seeds x 100 body instructions (64-bit add/sub/IMAD.WIDE/bitwise/shifts/compares/select/extend/LEA64/mul/div/rem/min/max/negate/not plus immediates, uniform sources and random predication), every one of 2,048 GPR/predicate words matches the emulator, execution count equals assembled words, max 11,665 RTL cycles. Compiler: `int64_alu.spv` 189 AISA words / 23 SYS words; new `int64_wide.spv` (64-bit mul, unsigned/signed div/rem including GLSL `OpSMod` correction, negate/not, loop with 64-bit phis) compiles and matches expected words on RefBackend and the RTL `SimBackend` (`sim_backend_unit` PASS, 198 checks: `int64_alu` 3,049 cycles / 0 mismatches, `int64_wide` 3,049 cycles / 0 mismatches); direct IR tests emit/execute `MUL64`/`DIV64`/`REM64`/`NEG64`/`NOT64`/`MOV64` phi edges and reject 32-bit division and 64-bit shared loads loudly. Host CTest non-sim 47 pass + `cts_deqp_api` skip (48 tests) in 5.98 s; Python suite 536 tests (5 skipped) OK; Chisel 13/13. Default fast contracts unchanged: vecadd 1,018, saxpy 6,138, shared_reduce 3,066 cycles; G3 slice `g3_warp_dual` 1,016, `g3_dual_mem` 297 grid cycles / `max_pending=2`, `g3_smem_bank` 1,016, divergence/peel 1,016 cycles, divergence fault code 1; coalescer 7 kernels unchanged (each 1,018/1,018 cycles); l1 410 cycles, l2 1,064 cycles. Deferred: 128-bit/saturating results, class-7 compare/select immediates, `R32..R63` in v1/v2-C, 64-bit atomics and 128-bit vector memory in the RTL narrow-address path, v2-L 64-bit classes, gem5 interpreter port and Vulkan `shaderInt64` advertisement |
| Bounded narrow-address scalar 64-bit global memory (G2.8) | `python3 tests/run_mem64_sim.py --sim build/obj_dir/aurora_sim`; `python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim --kind mem64 --seeds 8 --instructions 80`; `python3 tests/run_coalesce_sim.py --sim build/obj_dir/aurora_sim`; `PYTHONPATH=sw python3 -m unittest tests.test_mem64`; `AURORA_SIM=$PWD/build/obj_dir/aurora_sim ./build/vulkan/test_sim_backend`; `ctest --test-dir build/vulkan -R '^(mem64_rtl\|random_isa_mem64_rtl\|alu64_rtl\|llvm_compiler)$'` | PASS: targeted CTest 4/4 (`llvm_compiler` 2.72 s, `alu64_rtl` 372.53 s, `mem64_rtl` 87.82 s, `random_isa_mem64_rtl` 872.20 s; 1,335.28 s wall under shared host load). Directed RTL differential `mem64_direct` 40 instructions / 1,344 words (5,376 bytes, including sentinel output rows) word-exact in 1,016 cycles (dynamic `LEA.64` indexing, immediate offsets, predicated load/store, predicated-off misaligned lane, divergent BSSY/BSYNC paths, `IADD64`/`ISUB64`/`NOT64`/`MOV64` on loaded pairs) and `mem64_bounds` 19 instructions / 576 words (2,304 bytes) word-exact in 1,016 cycles at offsets 0/24/32/56 and the next 64-byte line (`LDG.U64`/`STG.U64`/`LD.U64`/`ST.U64`), covering both 32-byte sectors and line fills; 4/4 misaligned load/store/offset vectors fault code 2 in emulator and RTL (including a 64-bit line-tail address); 9/9 raw illegal encodings fault code 1 (odd base/destination/source pairs, uniform pair range, uniform wide destination, odd shared dest/source); RTL 64-bit `ATOM.ADD` faults code 1 loudly. Random `mem64`: 8 seeds x 80 body instructions (predicated `LDG.U64`/`STG.U64`, aligned pairs, offsets 0..248 in steps of 8, load-use pair ALU/compare), every one of 2,048 GPR/predicate words and 2,048 memory words matches the emulator, max 34,743 RTL cycles (sum of seeds 253,895). Coalescer 9 kernels: existing 7 byte-identical with unchanged counters; `coalesce_64_contig` 128→8 L1 requests (4 line loads + 4 line stores; memory 70→10, writes 64→4) and `coalesce_64_sameword` 192→69 L1 requests (1 broadcast line load + 64 word-store fallback + 4 line stores; memory 132→72, writes 128→68), all byte-identical on/off and to the emulator, cycles 1,018/1,018 (contig) and 1,018/2,042 (sameword). Compiler: `int64_mem.spv` (uint64_t/int64_t storage-buffer loads/stores, dynamic `i^3`, divergent even/odd store branch, constant-index lane-0 store) compiles to 66 AISA words default (3 `LDG.U64` / 3 `STG.U64`, `IMAD.WIDE` address math) and 62 words narrow (no `IMAD.WIDE`, BSSY/BSYNC); both execute on RefBackend with 0 mismatches over 32 lanes + tail/tail sentinel checks, including direct IR constant i64 store + load/add/store; 64-bit shared store rejected loudly; `sim_backend_unit` PASS (258 checks; `int64_mem` 1,001 cycles / 0 mismatches, narrow 62-word image; raw 128-bit `LDG` and 64-bit `ATOM` rejected pre-launch), 452.18 s. Python `tests.test_mem64` 8/8 PASS. Deferred/unsupported: 64-bit atomics, 64-bit shared-memory compiler lowering and 128-bit/vector memory in the narrow-address/SimBackend path; 64-bit loads/stores are explicitly non-atomic two-word transactions. Host CTest non-sim 53 rows: 52 pass + `cts_deqp_api` skip in 67.78 s; Python suite 551 tests (5 skipped) OK in 6.86 s. Default contracts unchanged: vecadd 1,018, saxpy 6,138, shared_reduce 3,066 cycles (1,536 words each), G3 `g3_warp_dual` 1,016, `g3_dual_mem` 297 grid cycles / `max_pending=2`, `g3_smem_bank` 1,016, `g3_divergence`/peel 1,016 and divergence fault code 1; coalescer original 7 kernels cycles 1,018/1,018 each; L1D 410 / L1I 306 / L2 1,064 bench contracts untouched (`Memory.scala`/L1/L2 not modified) |
| FPU/MmuPortArbiter unit benches | `scripts/sbt.sh hw "testOnly aurora.FPUSpec aurora.MmuArbiterSpec"` | 5/5 pass: FMIN/FMAX signed-zero rules, FADD/FSUB zero sign, FMUL subnormal/normal/overflow, and the single-outstanding arbiter's owner routing, backpressure and round-robin |
| G6.6b TMU/texture-cache unit benches | `tests/tmu/run.sh` | sampling: 441 cycles, 26 memory line reads, 61 texel fetches, 57 cache hits / 26 misses, 17 checks pass (nearest/bilinear, clamp/repeat, TLD, invalid descriptor, hit/invalidate); cache: 91 cycles, 12 requests, 1 same-line merge, 4 MSHR-full cycles, 2 evictions, 12 checks pass |
| G6.6b raw TEX/TLD differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` | five positive cases (nearest clamp/repeat, bilinear clamp/repeat, TLD) match the fixed-point emulator word-for-word; TLD OOB, invalid descriptor and non-uniform `rb` fault with codes 3/1/1; 13,264 counted cycles, 0 mismatched words |
| G6.6c TMU mip/trilinear/sRGB benches | `tests/tmu/run.sh` | sampling: 1,092 cycles, 68 memory line reads, 189 texel fetches, 7 TXL / 3 TLD, 5 bilinear + 8 trilinear lanes, 6 faults, 175 cache hits / 68 misses; new checks cover TXL nearest-mip selection at 4 LODs, trilinear weights, a strided ladder, descriptor LOD bias, sRGB nearest/bilinear/TLD decode, four loud descriptor rejections and cache hits across mips. Backward-compatible LOD-0 subset unchanged |
| G6.6c raw TEX/TXL mip differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` | `tex_mip.s` executes TEX + TXL per lane over an 8x8/4x4/2x2/1x1 ladder: six positive cases match the fixed-point emulator word-for-word; four negative descriptors fault with code 1; 31,636 counted cycles, 0 mismatched words |
| G6.6d TMU BC/address/integer benches | `tests/tmu/run.sh` | sampling: 1,933 cycles, 117 memory line reads, 350 texel fetches, 6 TLD / 8 TXL, 8 bilinear + 8 trilinear lanes, 327 cache hits / 117 misses, 8 expected faults; new checks cover exact BC1/BC2/BC3/BC4/BC5 decode (nearest, bilinear, TLD and a BC1 mip ladder), MIRRORED_REPEAT nearest/bilinear, all three CLAMP_TO_BORDER colours, RGBA8 UINT/SINT TLD/nearest, and six loud descriptor rejections (format 12, integer+linear, unaligned BC pitch, mip count, reserved flag, border colour). Cache bench unchanged (91 cycles, 12 checks) |
| G6.6d host texture (RefBackend) | `ctest -R '^texture_sampling$'` | PASS (0.25 s): nearest/linear/repeat/clamp/texelFetch, mips + sRGB, plus MIRRORED_REPEAT nearest/linear, CLAMP_TO_BORDER transparent/opaque-black, and BC1 nearest/bilinear + BC3 nearest, all 4096/4096 pixels exact (bilinear tolerance 1 LSB); BC1/BC3 upload through full-mip compressed copies; BC colour-attachment rejected loudly (RGBA8 UINT/SINT were rejected at G6.6d and are exposed by G6.6g; R8/RG8 integer formats stay rejected) |
| G6.6e TMU depth-compare/anisotropy benches | `tests/tmu/run.sh` | sampling: 6,695 cycles, 361 memory line reads, 1,918 texel fetches, 36 bilinear + 24 trilinear lanes, 17 expected faults, 1,807 cache hits / 361 misses; adds exact nearest/linear compare for all eight `VkCompareOp`s across R8/R16/D16/D32, border-depth interaction, 2x/4x nearest/linear and trilinear anisotropy, and loud rejection of compare-on-colour, depth-without-compare, compare+aniso, reserve/aniso-on-integer, aniso+TLD and compare+TLD/TXL. Cache bench unchanged (91 cycles, 12 checks) |
| G6.6e host texture compare/anisotropy | `ctest -R '^texture_sampling$'` | PASS in 0.38 s: the previous rows stay green and 18 new host rows pass 4096/4096 pixels exactly: D16 all eight compares, D16/D32 linear 2x2 PCF, R16/R8 compares, compare with transparent/white border, 2x/4x nearest/linear anisotropy, plus `maxSamplerAnisotropy=4`/`maxSamplerLodBias=8` and loud rejection of 8x anisotropy and compare+anisotropy |
| G6.6e raw depth-compare/anisotropy differential | `ctest -R '^texture_tmu_diff_sim$'` (`tests/run_tex_sim.py`) | PASS in 425.67 s: 63 positive cases and 17 fault cases, 122,400 counted cycles, 0 mismatched words. Adds `tex_dref.s` (TEX with the reference in `ra+2`): all four formats nearest and D16/D32 2x2 linear PCF across the compare ops, NaN reference, and compare-with-border; anisotropy 2x/4x nearest/linear and trilinear; negative depth-without-compare, compare-on-colour, aniso code 3/on-integer/on-TLD, compare+aniso and compare+TLD, plus the pre-existing TLD-OOB, descriptor and non-uniform faults |
| G6.6f compiler/ICD implicit-LOD lowering | `ctest -R '^llvm_compiler$'` | PASS in 1.27 s: `texture_sample.frag` reserves a 32-byte derivative area (fragment stride 80), passes four UV gradients through `@aurora.texture_sample_grad` and lowers to `TEX.GRAD`; `texture_lod_bad.frag` (a `gl_FragCoord` coordinate) is rejected with "needs the fragment UV derivatives"; `deriv_bad.frag` now differentiates a quotient and is still rejected; the existing `dFdx` metadata (two locations, stride 128) is unchanged |
| G6.6f host implicit-LOD pixel matrix | `ctest -R '^texture_lod$'` | PASS in 0.17 s: 7 draws on a 16x16 target, 256/256 pixels exact each: span 2/4/8 selects LOD 0/1/2 (nearest and trilinear), -0.5 and +1.5 Q4.4 bias produce exact 0/1 and 1/2 blends, `minLod=2` clamps LOD 1 up, `maxLod=1` clamps LOD 2 down, and a 4x MSAA draw of the same pipeline is rejected with `VK_ERROR_FEATURE_NOT_PRESENT` naming implicit texture LOD |
| G6.6f TMU implicit-LOD bench | `tests/tmu/run.sh` | PASS: sampling bench 7,300 cycles, 382 line reads, 2,212 texel fetches, 40 bilinear + 59 trilinear lanes, 2,090 hits / 17 expected faults; the C++ fixed-point model and RTL agree on five new TEX.GRAD cases (nearest/trilinear over LOD 0/0.5/1/1.5/2/2.5/3, negative derivatives, +0.5 bias, minLod/maxLod clamp). Cache bench unchanged (91 cycles, 12 checks) |
| Bounded 64-bit shared-memory lowering + 64-bit global atomics (G2.9) | `JOBS=2 scripts/build_sim.sh`; `python3 tests/run_atomic64_sim.py --sim build/obj_dir/aurora_sim`; `python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim --kind atom64 --seeds 8 --instructions 60`; `python3 tests/run_mem64_sim.py --sim build/obj_dir/aurora_sim`; `PYTHONPATH=sw python3 -m unittest discover -s tests`; `AURORA_SIM=$PWD/build/obj_dir/aurora_sim ./build/vulkan/test_llvm_compiler`; `AURORA_SIM=$PWD/build/obj_dir/aurora_sim ./build/vulkan/test_sim_backend`; `ctest --test-dir build/vulkan -R '^sim_backend_unit$'`; `ctest --test-dir build/vulkan -R '^(llvm_compiler|atomic64_rtl|mem64_rtl)$'`; smoke/G3/coalescer/L1/L1I/L2 scripts | PASS: fresh `JOBS=2 scripts/build_sim.sh` (CU block 263.984 s; Verilator 577.828 s, 66 modules, 249.134 MB sources → 208.098 MB in 285 C++ files, 2.236 GB alloc; ABI `L2 239 / GpuMcu 215 / CP 362 / ROP 105 / CU 173` OK; command wall 26m42 s including shared-lock wait). Directed RTL `atomic64_direct` 78 instructions / 0x1600 bytes word-exact in 7,160 cycles (ATOM.ADD/EXCH/CAS.U64 + RED.ADD/EXCH.U64, 32-lane contention, little-endian old pairs, predicated misaligned inactive lane, divergent BSSY/BSYNC paths, final LDG.U64 checks) and 8/8 fault vectors in both emulator and RTL (misaligned address code 2; unsupported MIN/AND selectors, shared 64-bit ATOMS, RED.CAS and odd dest/operand/compare pairs code 1). Random `atom64`: 8 seeds × 60 instructions (predicated aligned ATOM/RED/LDG/STG.U64 with offsets 0..248 in steps of 8), all 2,048 GPR/predicate words and 2,048 memory words match the emulator, max 27,711 RTL cycles (sum 212,944); direct wall 12m17 s. `tests/test_mem64.py` 13/13 PASS (shared dynamic index/divergence, 64-bit global atomic endianness/contention/CAS/EXCH/RED, unsupported selector/type/pair and lane-prevalidated misalignment faults). Compiler/backends: `int64_shared.spv` 58 AISA words (`LDS.64`/`STS.64`, dynamic index, divergence/barrier) executes byte-exact on RefBackend; `atomic64.spv` emits 3 `ATOM.U64` words (ADD/EXCH/CAS) and matches exact final/old 64-bit values on RefBackend; direct IR rejects misplaced/misaligned shared 64-bit loads/stores and 64-bit atomic MIN/shared/misaligned cases; `llvm_compiler` CTest PASS 2.20 s. RTL `SimBackend`: `atomic64` 1×32 threads 2,025 cycles / 0 old-value mismatches, `int64_shared` 1×32 threads 1,001 cycles / 0 mismatches (smem=256 B); `test_sim_backend` / CTest `sim_backend_unit` PASS 285 checks (16 workgroups, 8,169 cycles, 1024/1024 elements) in 482.01 s; targeted CTest 3/3 PASS in 168.78 s (`llvm_compiler` 2.20, `mem64_rtl` 88.29, `atomic64_rtl` 78.28; `mem64_rtl` retains 2 directed programs 2,032 cycles, 4 misaligned code-2 and 9 illegal code-1 vectors). CTest configured 133 rows / 77 `SKIP_RETURN_CODE` entries (base 131/75 + `atomic64_rtl`/`random_isa_atomic64_rtl`). Python suite 561 tests / 5 skipped OK (6.30 s); `tests.test_mem64` covers the emulator's bounded global 64-bit atomic subset and shared pair path. Default contracts unchanged: smoke vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066 cycles (1,536 words each), G3 `g3_warp_dual` 1,016 / `g3_dual_mem` 297 grid cycles / `max_pending=2` / `g3_smem_bank` 1,016 / divergence/peel 1,016 + fault code 1, coalescer 9 kernels byte-identical (7 original + 64-bit contig 1,018 / sameword 2,042 cycles; contig 128→8 L1 requests, sameword 192→69), 32-bit `atomic_sum` 3,066 cycles / 1,344 words match, L1D 410 / L1I 306 / L2 1,064 unit cycles unchanged. Scope: bounded global 64-bit atomics `ATOM.{ADD,EXCH,CAS}.U64` and `RED.{ADD,EXCH}.U64` plus scalar shared 64-bit loads/stores; shared 64-bit atomics, other 64-bit selectors, 16-byte/128-bit vector memory, weak/scoped ordering and `shaderInt64` advertisement remain outside the contract/deferred (rejected/fault repeatedly). |

| G6.6f raw implicit-LOD differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` (CTest `texture_tmu_diff_sim`) | PASS: 64 positive cases and 18 fault cases, 131,604 counted cycles, 0 mismatched words. `tex_grad.s` issues five TEX.GRAD per lane (nearest, trilinear, +/- bias, min/max clamp) in 8,186 cycles; the runner also checks the expected mip/weight directly and faults minLod>maxLod with code 1 |
| G6.6f Vulkan implicit-LOD RTL | `ctest -R '^texture_lod_rtl$'` | PASS in 1,015.98 s: 7 draws, 256/256 pixels each, 0 RefBackend-vs-RTL byte differences on the 7,168-byte image. Integer-LOD draws: raster 5,029 / FS 18,409 / ROP 8,109 cycles; trilinear two-mip draws 26,601 FS cycles. The RTL log shows seven `aurora-gfx-rtl: draw` and `aurora-rtl: raster` records. **G6.6g rerun:** PASS in 960.23 s, 7/7 draws 256/256 pixels exact, 0/7,168 RefBackend-vs-RTL byte differences, raster 4,082 / nearest FS 18,409 / trilinear FS 26,601 / ROP 8,109 cycles |
| G6.6g compiler/LLVM integer sampled images | `ctest -R '^llvm_compiler$'` | PASS in 1.22 s: `integer_fetch_u/i.spv` (45 AISA words) and `integer_sample_u/i.spv` (67 words) lower `usampler2D`/`isampler2D` to `TLD`/`TEX` with `uvec4`/`ivec4` i32 lanes and no float conversion; RefBackend execution matches the CPU reference 256/256 words per case (zero-extension for UINT, sign-extension for SINT) over 0, 255, +127, -128, -2 and -1 edges plus a patterned 8x8 image. `integer_implicit.frag` is rejected with "implicit-LOD sampling of integer sampled images is not supported" |
| G6.6g host/RTL Vulkan integer sampled images | `ctest -R '^(texture_sampling\|texture_integer_rtl)$'` | Host `texture_sampling` PASS in 0.81 s (whole host suite 35/35 in 8.02 s, CTS skipped): RGBA8 UINT/SINT `texelFetch` and explicit Lod-0 nearest return 256/256 words exact per case; negative matrix rejects linear filtering on UINT/SINT, linear mipmapMode, FLOAT border colour, usampler2D↔SINT/UNORM and isampler2D↔UINT mismatches, integer mipLevels>1, integer attachment/storage usage, wrong 3D view / non-integer view format, implicit-LOD fragment pipeline and R8/RG8 integer formats. `texture_integer_rtl` PASS in 23.80 s: 4 RTL kernel dispatches at 2,025 cycles each (8,100 cycles total), 4,096 output bytes word-exact vs CPU and 0 RefBackend-vs-RTL byte differences; log shows Verilator SimBackend and `aurora-sim: kernel` |
| G6.6g TMU integer-format bench | `tests/tmu/run.sh` | PASS: sampling bench 7,642 cycles, 402 line reads, 2,236 texel fetches, 23 expected faults, 2,118 hits / 402 misses (cache bench unchanged 91 cycles, 12 checks). Adds 16-texel UINT/SINT TLD fetch, integer CLAMP_TO_BORDER 0/1 channels for all three border colours, UINT/SINT TLD out-of-range code-3 faults, and integer mip/TLD-mip/TXL/implicit-TEX.GRAD descriptor faults |
| G6.6g raw integer texture differential | `ctest -R '^texture_tmu_diff_sim$'` (`tests/run_tex_sim.py`) | PASS in 505.26 s: 67 positive cases and 21 fault cases, 0 mismatched words. Adds RGBA8_UINT transparent-border, RGBA8_SINT opaque-black/white-border records, integer mip-level and trilinear-flag descriptor faults, and integer implicit-LOD TEX.GRAD rejection |
| G6.6h TMU ASTC bench | `tests/tmu/run.sh` | PASS: sampling bench 12,853 cycles, 586 line reads, 228 instructions, 48 TLD / 13 TXL, 3,727 texel fetches, 64 bilinear + 59 trilinear lanes, 36 expected faults, 3,597 hits / 586 misses (cache bench unchanged 91 cycles, 12 checks). Adds 27 positive directed ASTC blocks from `tests/astc_test_blocks.h` (void-extent, 4x4/6x6/8x8, single/two partitions, dual-plane, all 12 weight ranges incl. trit/quint, CEM modes 0/1/4/5/6/8/9/10/12/13, sRGB, ASTC mip ladder) and 11 negative out-of-subset/illegal blocks (HDR CEM, 3/4 partitions, reserved mode, void reserved/HDR/extent, grid overflow, weight-stream bounds) plus ASTC unaligned-pitch and unsupported-format descriptor faults |
| G6.6h raw ASTC differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` (CTest `texture_tmu_diff_sim`) | PASS: 89 positive cases and 34 fault cases, 198,942 counted cycles, 0 mismatched words. Adds 22 positive ASTC TEX/TLD cases (4x4/6x6/8x8, void-extent, single/two partition, dual-plane, sRGB, CEM modes, bilinear interpolation) and 11 negative ASTC block faults plus ASTC unaligned-pitch/unsupported-format descriptor faults; directed Python checks pin void-extent, CEM8 all-zero/all-up weights, sRGB endpoint expansion and every negative block. Existing RGBA8/sRGB/BC/mip/trilinear/compare/anisotropy/integer cases remain exact |
| G6.6i TMU major-axis anisotropy bench | `tests/tmu/run.sh` | PASS: sampling bench 13,580 cycles, 620 line reads, 237 instructions, 48 TLD / 13 TXL, 4,006 texel fetches, 67 bilinear + 63 trilinear lanes, 37 expected faults, 3,860 hits / 620 misses (cache bench unchanged 91 cycles, 12 checks). Adds TEX.GRAD anisotropic cases for U-major/V-major stretch, 1/2/4 tap ratio tiers, diagonal derivatives (equal axis lengths -> 1 tap; U 4x -> 4 taps), zero-minor maximum, sampler 2x cap, nearest/linear, repeat/border, trilinear LOD 1.5 interaction, compare+aniso rejection and TEX.GRAD compare/2x2 PCF regression |
| G6.6i raw TEX/TEX.GRAD anisotropy differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` (CTest `texture_tmu_diff_sim`) | PASS in 769.48 s (concurrent RTL-test load): 98 positive cases and 37 fault cases, 220,374 counted cycles, 0 mismatched words. Adds `tex_aniso.s` (TEX.GRAD with u/v/ddx/ddy and a patterned 4-level ladder) for U/V major-axis selection, ratio 1/2/4 tiers, diagonal derivatives, zero minor, 2x sampler cap, nearest/linear, repeat/clamp-to-border, trilinear fractional LOD 0.585/1.585 and no-aniso 1x; directed Python checks pin the expected tap-averaged words; 17-case TEX anisotropy regression (1x/2x/4x nearest/linear/trilinear/border) stays exact; TEX.GRAD code-3, compare+aniso and reserved-flag descriptors fault code 1 |
| G6.6i host/RTL Vulkan major-axis anisotropy | `ctest -R '^(texture_anisotropy_host\|texture_anisotropy_rtl)$'` | Host `texture_anisotropy_host` PASS in 0.06 s (whole host suite 43 tests: 42 pass + CTS skip in 4.63 s): 8 16x16 draws (8,192 bytes) exact, including U-major/V-major nearest/linear, ratio-3 U/V -> 2 taps, 2x cap, isotropic 1x, U-vs-V image-difference checks, `maxSamplerAnisotropy=4`, and loud rejection of maxAnisotropy 8 and compare+anisotropy. RTL `texture_anisotropy_rtl` PASS in 1,191.78 s with 0/8,192 RefBackend-vs-RTL byte differences; 8 RTL 16x16 draws (256/256 pixels each): raster 5,021 / ROP 8,096 cycles each, FS 21,481 (U/V 4x nearest, 1x isotropic), 33,769 (U/V 4x linear) and 25,577 (ratio-3 U/V 2 taps, 2x cap U) cycles; the RTL log shows eight `aurora-gfx-rtl: draw` and `aurora-rtl: raster` records. Python suite: 522 tests (5 skipped) in 6.82 s, OK |
| G6.6j TMU array bench | `tests/tmu/run.sh` (`SKIP_RTL=1 JOBS=2`) | PASS: sampling bench 14,749 cycles, 713 line reads, 262 instructions, 54 TLD / 14 TXL, 4,185 texel fetches, 72 bilinear + 69 trilinear lanes, 46 expected faults, 3,996 hits / 713 misses; cache bench unchanged 91 cycles, 12 checks. Adds bounded 2D-array cases: layer selection/rounding (`floor(x+0.5)`, half/negative/NaN/inf), per-layer packed mips + TXL trilinear + `TEX.GRAD`, repeat/border inside a layer, TLD signed layer, RGBA8 UINT/SINT, R8 compare nearest/2x2 PCF, BC1 array bilinear, and descriptor faults (layer count 0/65, non-arrayed layer count, reserved bit 28). |
| G6.6j raw array differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` (CTest `texture_tmu_diff_sim`) | PASS: 114 positive cases and 47 fault cases, 273,466 counted cycles, 0 mismatched words; array differential section = 53,092 cycles. Adds `tex_array.s`/`tex_array_aniso.s`/`tex_array_basic.s`/`tex_array_dref.s`: RGBA8 3-layer 3-mip nearest/linear/trilinear/TEX.GRAD/repeat/border (4,090 cycles each) plus array TEX.GRAD 4x anisotropy (2,042), RGBA8 UINT/SINT TEX+TLD (2,042 each), R8 and D16 compare nearest/linear (1,018/2,042), BC1 nearest/linear (2,042 each), ASTC 4x4 nearest/linear (2,042 each), layer-count/one-layer descriptor faults code 1, and layer 4/-1/NaN/inf/TLD faults code 3 all word-exact RTL vs emulator. Existing 98 positive/37 fault cases remain exact. |
| G6.6j compiler/SPIR-V array lowering | `ctest -R '^llvm_compiler$'` | PASS in 1.45 s: `array_sample.frag`/`array_shadow.frag` lower `sampler2DArray`/`sampler2DArrayShadow` vec3/vec4 coordinates to `@aurora.texture_sample_grad_array`/`..._dref_grad_array` + `TEX.GRAD`; `array_fetch.comp`/`array_fetch_i.comp` lower `usampler2DArray`/`isampler2DArray` `ivec3` fetch to `@aurora.texture_fetch_i32_array` + `TLD`; binding metadata records `sampled_arrayed=true` (and false for `sampler2D`), input record stride 80 for implicit LOD; cube/3D and arrayed storage images are rejected loudly. |
| G6.6j host Vulkan array matrix | `ctest -R '^texture_array_host$'` | PASS in 0.11 s: `maxImageArrayLayers=64`, format properties 64 layers for sampled/transfer and 1 for colour attachment; 3 layers x 3 mips tight layout `layer stride 336 bytes` verified via `vkGetImageSubresourceLayout`; 1,008-byte per-layer/mip readback and 768-byte `layerCount=3` multi-layer copy/readback exact; `baseArrayLayer=1, layerCount=2` subset view; usampler2DArray/isampler2DArray texelFetch 32/32 records exact; 16x16 nearest/linear/trilinear 256/256 pixels each match CPU reference with distinct layer bands; negative matrix rejects 3D images/views, cube views on non-cube images, `CUBE_COMPATIBLE` with 5 layers (G6.6k now supports valid cube images), `2D_ARRAY_COMPATIBLE` flags, layer counts 0/65, overrun/partial-mip/2D-view layer violations, multisample/attachment/storage arrays and shader/view type mismatches. |
| G6.6j RTL Vulkan array | `ctest -R '^texture_array_rtl$'` (RefBackend vs RTL) | PASS: 0/4,096 RefBackend-vs-RTL byte differences across 3 concatenated 16x16 draws (nearest/linear/trilinear, 256/256 pixels each matching CPU) + two 32-lane array integer fetches. RTL: 2 compute dispatches x 2,025 cycles; 3 draws raster 4,082 / ROP 8,096 cycles each, FS 21,481 (nearest), 24,553 (linear), 29,673 (trilinear); log shows Verilator SimBackend, `aurora-sim: kernel`, `aurora-gfx-rtl: draw` and `aurora-rtl: raster`. |
| G6.6j targeted regressions + Python | `ctest -E 'sim\|rtl'`; targeted `texture_sampling`, `texture_lod`, `texture_anisotropy_host`, `texture_astc_host`, `texture_integer_rtl`; Python suite | Host CTest 44 pass + `cts_deqp_api` skip (45 tests) in 9.82 s; `texture_sampling` PASS 0.82 s, `texture_lod` 0.10 s, `texture_anisotropy_host` 0.06 s, `texture_astc_host` 0.05 s, `texture_integer_rtl` PASS 29.42 s; Python `unittest discover` 523 tests / 5 skipped OK; `tests/tmu/run.sh` and `run_tex_sim.py` green. |
| G6.6k TMU cube bench | `tests/tmu/run.sh` (`SKIP_RTL=1 JOBS=2`) | PASS: sampling bench 16,607 cycles, 843 line reads, 282 instructions, 55 TLD / 15 TXL, 4,663 texel fetches, 77 bilinear + 81 trilinear lanes, 56 expected faults, 4,384 hits / 843 misses; cache bench unchanged 91 cycles, 12 checks. Adds cube six-face/edge/corner nearest + linear box-seam cases (historical face-local behavior; G6.6n below supersedes with seamless cross-face taps), cube TXL trilinear, cube `TEX.GRAD` anisotropy, cube-array two-cube nearest/linear, cube R8 compare nearest/2x2 PCF, cube BC1 bilinear, cube RGBA8_UINT nearest, and code-1/code-3 faults (bad cube layer counts, cube TLD, cube compare `TEX.GRAD`, zero direction, out-of-range/NaN/inf cube indices). |
| G6.6k compiler/SPIR-V cube lowering | `ctest -R '^llvm_compiler$'` | PASS in 1.52 s: `cube_sample.frag`/`cube_array_sample.frag` lower `samplerCube`/`samplerCubeArray` vec3/vec4 coordinates to `@aurora.texture_sample_grad_cube[_array]` + `TEX.GRAD`; `cube_lod.frag` lowers `OpImageSampleExplicitLod` Lod 0 to `@aurora.texture_sample_cube` + `TEX`; `cube_shadow.frag`/`cube_array_shadow.frag` lower explicit Lod 0 shadow to `@aurora.texture_sample_dref_cube[_array]` + `TEX`; `cube_integer_lod.frag` lowers `usamplerCube` explicit Lod 0 to `@aurora.texture_sample_i32_cube` + `TEX`; binding metadata records `sampled_cube=true` and matching arrayed bit; implicit-LOD cube shadow (`cube_bad_implicit_shadow.frag`) is rejected loudly ("explicit Lod 0 only"); 3D and arrayed storage images remain rejected. Direct run reports "cube textures/LLVM" PASS. |
| G6.6k raw cube differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` (CTest `texture_tmu_diff_sim`) | PASS: 139 positive cases exact and 63 fault cases, 353,092 counted cycles, 0 mismatched words; cube differential section = 79,626 cycles (25 positive cases + 16 fault cases). Adds `tex_cube.s`/`tex_cube_basic.s`/`tex_cube_dref.s`/`tex_cube_tld.s`: RGBA8 single-cube/array nearest/linear/repeat/trilinear/TEX.GRAD-aniso (3,066/4,090 cycles per instruction batch), BC1/ASTC 4x4/int cube (1,018/2,042), R8/R16/D16/D32 compare nearest/linear and cube-array R8 compare (2,042 each); directed emulator checks pin six-face (+X,-X,+Y,-Y,+Z,-Z) axis-center texel (4,4) mapping and cube-index 0.0/0.5/1.0/-0.5 -> layer 0/6/6/0; 8 cube/descriptor layer-count code-1 faults, cube TLD and compare-implicit-GRAD code-1 faults, zero/NaN-direction and out-of-range/NaN/inf cube-index code-3 faults all match RTL; existing array differential stays 53,092 cycles. |
| G6.6k host Vulkan cube matrix | `ctest -R '^texture_cube_host$'` | PASS in 0.17 s: `maxImageDimensionCube=4096`, `maxImageArrayLayers=64`, cube format properties advertise 60 face layers and reject colour-attachment usage; 12 face layers x 3 mips tightly packed layer-major layout (`layer stride 336 bytes`); 6-face transfer readback and cube-array `baseArrayLayer=6, layerCount=6` readback exact; 2D face, 2D_ARRAY, subset CUBE/CUBE_ARRAY views accepted; 16x16 nearest/linear/explicit-Lod/cube-array nearest/linear/shadow-cube draws all 256/256 pixels within tolerance of the exact CPU face-map reference (face coverage +X=48 -X=21 +Y=41 -Y=15 +Z=95 -Z=36 pixels); negative matrix rejects cube create flags/layer counts 5/8/64/66, cube+MSAA/attachment/storage/combined flags/3D/numeric, bad CUBE/CUBE_ARRAY face ranges and partial mips, cube views without the cube flag, and samplerCube/samplerCubeArray/sampler2D view mismatches. |
| G6.6k RTL Vulkan cube | `ctest -R '^texture_cube_rtl$'` (RefBackend vs RTL) | PASS in 783.09 s: 0/6,144 RefBackend-vs-RTL byte differences (both cube images SHA-256 `ef0455f2...98ffe`); all 6 16x16 draws report 256/256 pixels matching the exact CPU reference and the RTL log shows 6 `aurora-gfx-rtl: draw` + `aurora-rtl: raster` records: cube nearest raster 5,021 / FS 24,553 / ROP 8,096 cycles, cube linear 5,021 / 27,625 / 8,096, explicit Lod0 cube 3,997 / 14,313 / 8,096, cube-array nearest 5,021 / 26,601 / 8,096, cube-array linear 5,021 / 30,697 / 8,096, cube shadow compare 3,997 / 15,337 / 8,096 (256 fragments passed in every draw). Same run verifies layout/transfer/readback, views, face coverage and the negative matrix on both backends. |
| G6.6k targeted RTL regressions | `ctest -R '^(texture_array_rtl|texture_integer_rtl)$'`; host suite `ctest -E '(rtl|sim)'`; Python `unittest discover` | PASS: `texture_cube_rtl` 783.09 s (0/6,144 RefBackend-vs-RTL byte differences, 6 draws), `texture_array_rtl` 412.95 s (0/4,096 RefBackend-vs-RTL byte differences, 3 draws + 2 array fetch dispatches), `texture_integer_rtl` 28.75 s (0/4,096 byte differences, kernel hash `d3d9618f...624c`), host CTest 46 pass + 1 CTS skip (47) in 10.63 s including `texture_sampling`/`texture_lod`/`texture_anisotropy_host`/`texture_astc_host`/`texture_array_host`/`texture_cube_host`/`llvm_compiler`, and Python suite 529 tests / 5 skipped OK. |
| G6.6h host/RTL Vulkan ASTC | `ctest -R '^(texture_astc_host\|texture_astc_rtl)$'` | Host `texture_astc_host` PASS in 0.05 s; `texture_astc_rtl` PASS in 440.09 s: 3 RTL 16x16 draws (ASTC 4x4 UNORM nearest/bilinear and explicit mip-level selection) all 256/256 pixels match the CPU decode and the 3,072-byte concatenated RefBackend/RTL image has 0 byte differences. RTL draws: raster 5,023 / FS 18,409 (nearest), 21,481 (bilinear), 18,409 (mip) / ROP 8,096 cycles. Full-level 4x4/6x6/8x8 transfer/readback matches blocks; partial-block/non-aligned copies are dropped; unsupported ASTC footprints, attachment/storage usage and an HDR CEM block fault loudly |
| G6.6l TMU volume bench | `tests/tmu/run.sh` (`SKIP_RTL=1 JOBS=2`) | PASS: sampling bench 18,118 cycles, 948 line reads, 300 instructions, 59 TLD / 16 TXL, 5,143 texel fetches, 83 bilinear + 89 trilinear lanes, 63 expected faults, 4,795 hits / 948 misses; cache bench unchanged 91 cycles, 12 checks. Adds volume nearest, trilinear U/V/W (8 taps across two slices), TXL and TEX.GRAD mip-depth-halving (depths 4/2/1), W repeat/mirror/opaque-white border, TLD z slices, RGBA8_UINT nearest/TLD, R8 trilinear compare, and code-1 volume depth/arrayed/anisotropy/BC descriptor faults plus code-3 TLD z faults. |
| G6.6l raw volume differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` (CTest `texture_tmu_diff_sim`) | PASS: 148 positive cases exact and 72 fault cases, 353,092 counted cycles, 0 mismatched words; volume differential section = 41,876 cycles (10 positive cases + 9 fault cases) reusing the `tex_array*.s` kernels with `ra+7` carrying W/z: RGBA8 nearest/linear/trilinear mip-depth-halving/W repeat/mirror/white-border (4,090 cycles each), RGBA8_UINT nearest/TLD (2,042), R8 compare nearest/linear (1,018/2,042), depth 0/257/compressed/anisotropy/arrayed/cube/reserved-W descriptor code-1 faults, TLD z 4/-1 code-3 faults; existing 139 positive/63 fault cube/array cases remain exact. |
| G6.6l host Vulkan volume matrix | `ctest -R '^texture_volume_host$'` | PASS in 0.31 s: `maxImageDimension3D=256`, 3D format properties 4096x4096x256/1 layer and rejection of attachment/compressed queries; 3 mips x depths 4/2/1 tightly packed z-slice layout (1,168 bytes) verified through `vkGetImageSubresourceLayout` (`arrayPitch=0`, `depthPitch=slice`); full-mip, z-offset=1/depth=2 dense and padded rowLength=10/imageHeight=9 readbacks exact; R8/R16/D16/D32 volume transfers exact; 16x16 nearest/linear/trilinear/explicit-Lod0 draws 256/256 pixels match the CPU reference with distinct per-slice bands (z0=(61,98,135,172) ... z3=(13,50,87,124)); RGBA8_UINT/SINT volumetric `texelFetch` and nearest Lod-0 compute 128/128 words exact per case; negative matrix rejects 3D arrays/MSAA/attachment/storage/BC/ASTC/D24S8/RGB10A2/cube or 2D_ARRAY flags/depth 0/257/integer mips, non-3D and volume view mismatches, sampler3D↔2D/sampler2D↔3D mismatches, 3D anisotropy, and bad z/layer/overrun copies without modifying the destination. |
| G6.6l RTL Vulkan volume | `ctest -R '^texture_volume_rtl$'` (RefBackend vs RTL) | PASS: 0/6,144 RefBackend-vs-RTL byte differences across four concatenated 16x16 draws + four 32-lane integer compute records; RTL logs four `aurora-sim: kernel` 2,025-cycle dispatches and four `aurora-gfx-rtl: draw`/`aurora-rtl: raster` records (256/256 fragments passed each): nearest raster 5,021 / FS 21,481 / ROP 8,088 cycles, linear 5,021 / 28,649 / 8,088, trilinear 5,021 / 37,865 / 8,088, explicit Lod0 3,997 / 15,337 / 8,088. Negative matrix, layout/transfer/readback and shadow-format transfers pass on both backends. |
| G6.6l compiler/SPIR-V volume lowering | `ctest -R '^llvm_compiler$'` | PASS in 1.65 s: `sampler3D` implicit (`array_bad_3d.frag`, now valid) lowers to `@aurora.texture_sample_grad_3d` + `TEX.GRAD`; `volume_lod.frag` explicit Lod0 to `@aurora.texture_sample_3d` + `TEX`; `usampler3D` fetch/nearest to `_fetch_i32_3d`/`_sample_i32_3d` + `TLD`/`TEX`; binding metadata records `sampled_volume=true` (arrayed/cube false). Host CTest `-E '(sim\|rtl)'` 48 pass + 1 CTS skip (49); Python suite 534 tests / 5 skipped OK. |
| G6.6n seamless cross-face cube filtering (TMU bench + raw differential) | `tests/tmu/run.sh` (`SKIP_RTL=1 JOBS=2`); `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` (CTest `texture_tmu_diff_sim`) | PASS: sampling bench 18,813 cycles, 1,002 line reads, 311 instructions, 59 TLD / 18 TXL, 5,307 texel fetches, 91 bilinear + 97 trilinear lanes, 65 expected faults, 4,927 hits / 1,002 misses; cache bench unchanged 91 cycles, 12 checks. Adds seamless cross-face taps (edge/corner/cube-array same-cube mapping, trilinear TXL, `TEX.GRAD` anisotropy and R8 shadow compare; explicit expected edge/corner/array/trilinear/compare blends) and loud code-1 faults for non-square cube faces and cube compare+anisotropy. Raw differential: 149 positive cases exact and 74 fault cases, 358,194 counted cycles, 0 mismatched words; cube section 84,728 cycles (new seamless edges/corners differential 3,066 cycles; existing array/volume sections 53,092 / 41,876 cycles); directed emulator checks pin edge/corner/cube-array same-cube blends, and the bad-descriptor matrix adds non-square cube faces and cube compare+anisotropy code-1 faults. |
| G6.6n host cube/ICD rows | `ctest --test-dir build/vulkan -R '^(texture_cube_host|texture_sampling|texture_lod|texture_anisotropy_host|texture_astc_host|texture_array_host|texture_volume_host)$'` | PASS 7/7 in 1.92 s: `texture_cube_host` 0.24 s (shared seamless tap CPU reference, six-face/linear/array/shadow draws 0 byte mismatches; negative matrix adds non-square cube extent rejection; syntax/validation passed), `texture_sampling` 0.93 s, `texture_lod` 0.10 s, `texture_anisotropy_host` 0.06 s, `texture_astc_host` 0.06 s, `texture_array_host` 0.15 s, `texture_volume_host` 0.37 s. |
| G6.6n fresh build + default contracts | `JOBS=2 scripts/build_sim.sh` (block generation: L2 6.9 s, GpuMcu 1.9 s, CP 1.9 s, ROP 10.1 s, CU 205.6 s; top 9 s; ABI OK); `SKIP_RTL=1 JOBS=2 scripts/build_sim.sh` (Verilator 246.115 MB sources, 66 modules, 283 C++ files, 490.556 s wall, 2.2 GB alloc); `python3 tests/run_smoke_sim.py --sim build/obj_dir/aurora_sim`; `python3 tests/run_g3_sim.py --sim build/obj_dir/aurora_sim`; `tests/l1/run.sh`; `tests/l1i/run.sh`; `tests/l2/run.sh`; `PYTHONPATH=sw python3 -m unittest discover -s tests` | PASS: smoke vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066 cycles (1,536 words each match), G3 `g3_warp_dual` 1,016 / `g3_dual_mem` 297 grid cycles / `max_pending=2` / `g3_smem_bank` 1,016 / divergence 1,016 + 1,016 + fault code 1, L1D unit 410 cycles, L1I unit 306 cycles, L2 unit 1,064 cycles (all default contracts unchanged), Python suite 543 tests / 5 skipped OK. The fresh block generation initially stopped at Verilator input lookup because the worktree submodule `thirdparty/picorv32` was not populated; it was checked out at the pinned commit from the local module object store and the same generated RTL then passed the Verilator build. |
| G6.6f textured cube with derivatives | `ctest -R '^demo_textured_cube_rtl$'` | PASS in 1,332.32 s: 1,663/1,663 covered pixels match the exact Q16.16 CPU reference (0 mismatches); raster 50,085 / FS 311,273 / ROP 102,317 cycles. Early-Z is now deferred (`early_z=off`) because derivative records are two 64-byte lines; `derivatives_rtl` stays green (192.44 s) |
| G6.6f existing texture-sampling RTL regression | `ctest -R '^texture_sampling_sim$'` | PASS in 7,776.34 s: the four 64x64 draws (nearest, linear, repeat, texelFetch) still match 4096/4096 pixels through TEX.GRAD and the enlarged LOD datapath. The per-dispatch simulator bound was raised to 3,600,000 ms and the CTest row to 14,400 s because the old 15-minute cap expired before the first fragment pass finished |
| G6.6f integrated final-master texture row | `ctest -R '^texture_sampling_sim$'` | PASS in 6,933.59 s (1/1) on the combined TEX.GRAD + integer-texture + point/line + MRT+MSAA master build: five 64x64 draws (nearest, linear, REPEAT, clamp-wrap, texelFetch) match 4096/4096 each, with the 40-min textured-cube row also passing (1,453.43 s). |
| G6.6e integrated RTL texture row | `ctest -R '^texture_sampling_sim$'` | PASS 5,589.40 s (1/1) on the combined 8x MSAA + L1D v2 + preemption + G6.6e master build: all five 64x64 draws (nearest, linear, REPEAT, clamp-wrap, texelFetch) match 4096/4096 through the depth-compare/anisotropy TMU, with the 7200 s bound. |
| G6.6d raw TEX/TLD/TXL differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` | 29 positive cases and 9 fault cases, 70,428 counted cycles, 0 mismatched words. Adds mirrored-repeat nearest/bilinear, all three CLAMP_TO_BORDER colours, RGBA8 UINT/SINT samples, BC1/BC2/BC3/BC4/BC5 TEX+TLD (sRGB variants included), a BC1 mip ladder, five directed Python BC decode checks, and six negative descriptors (format 12, integer+linear, unaligned BC pitch, mip count, reserved flags, unaligned stride) plus TLD-OOB and non-uniform `rb` faults with codes 3/1 |
| G6.6c Vulkan mip/sRGB (host RefBackend) | `ctest -R '^texture_sampling$'` | PASS in 0.4 s: 23/23 host cases, including mips LOD bias 1 and sRGB mip decode; the same two cases pass on `AURORA_VK_BACKEND=sim` with 4096/4096 pixels each (shade 184,297 / raster 33,779 / ROP 109,545 per 64x64 draw) |
| G6.1 primitive assembly directed RTL | `PYTHONPATH=sw:tests python3 tests/graphics/run_assembler.py` | PASS: 69 cases (both windings/culling, near/far crossing, behind-camera, guard-band reject/partial clip, first/last provoking vertex, mixed lists, G6.2 shared-edge and scissor cases, G6.1b shared-vertex strips/fans plus UINT16/UINT32 indexed lists/strips/fans with firstIndex/vertexOffset, G6.1c UINT16/UINT32 restart strips/fans with degenerate segments, G6.11 point/line cases, and G6.1 adjacency line-list/line-strip/triangle-list/triangle-strip cases with shared/reordered index, vertexOffset/base, segment restart and out-of-range adjacency-vertex fault). 64,999 assemble + 122,938 raster cycles, 8,415 fragments; packed 128-byte records and transformed vertices are word-exact, fragments pixel-exact. The separate out-of-range adjacency fault job aborts with `assemble FAULT status=0x6`, proving the full 6-vertex window is fetched/validated |
| G6.2 rasterizer model differential | `python3 -m unittest tests.test_rasterizer_model` | PASS: 41 tests. Top-left/shared-edge ownership for both windings, a seeded 60-quad corpus (every pixel owned once), 80 random scissor rectangles matching the viewport intersection, negative/empty/off-screen scissor, degenerate triangles producing no fragments, RTL-interpolated depth gradients, a second Q8.24 block, and smooth/noperspective slot arithmetic |
| G6.2 directed RTL scissor/shared edge | `PYTHONPATH=sw:tests python3 tests/graphics/run_assembler.py` | PASS: 16 jobs, 69,729 cycles (15,681 assemble + 54,048 raster). Shared-edge halves emit 136+120 fragments with an empty intersection and 256/256 union (diagonal owned by one winding); subrect/negative/empty scissor emit 88/44/0 fragments, all (x,y,primitive) pixel-exact |
| G6.2 RTL depth + two varying blocks | `PYTHONPATH=sw:tests python3 tests/graphics/run_assembler.py`; `ctest -R '^(perspective_rtl\|perspective2_rtl)$'` | PASS: `run_assembler` 23 A jobs, 22,403 assemble + 80,574 raster cycles, 2,705 fragments; the two-block cases (`persp_attrs2`, `persp_attrs2_clip`, `persp_attrs2_nopersp`) emit 112/102/112 fragments and the noperspective case 112, all word-exact for x/y/depth/1/w/flat/primitive and both Q8.24 blocks. `perspective_rtl` 285.8 s, 1,128 fragments, raster 10,177 / FS 74,729 / ROP 48,085 cycles. `perspective2_rtl` (smooth + noperspective + sloped depth) 281.1 s, 1,128 fragments, raster 10,177 / FS 76,777 / ROP 48,085, 0 CPU colour/depth mismatches and 0 ref-vs-RTL byte differences |
| G6.2 Vulkan/ICD shared edge + scissor | `ctest -R '^raster_rules_rtl$'` | PASS: both windings on RefBackend and SimBackend with 0 byte differences; 64x64 quad 2304/2304 covered pixels, subrect 256/256, bottom-right clip 256/256; RTL full draw raster 20,423 (assembler+raster) / FS 72,681 / ROP 93,141 cycles, 2304/2304 ROP-passed |
| G6.1b indexed + strip/fan RTL | `ctest -R '^indexed_rtl$'` | PASS 757.4 s (G6.1b run; rerun with adjacency PASS 1,916.17 s): uint16/uint32 indexed quads (one with `firstIndex=1`), triangle strip and fan with `vertexOffset=1`, all on RefBackend and SimBackend; 4/4 draws covered 912/912/912/1364 pixels and the concatenated images are byte-identical (0 differences). RTL draws: list/strip rasters 9,135 cycles (vs 3,049, FS 32,745, ROP 25,549), fan raster 12,207 (FS 48,105, ROP 37,837). Negative matrix on both backends: list primitive restart rejected at pipeline creation (adjacency now accepted; see G6.1 adjacency row), missing/invalid index buffer draw dropped, out-of-range index fails submit |
| G6.1c indexed primitive restart | `PYTHONPATH=sw:tests python3 tests/graphics/run_assembler.py`; `ctest -R '^indexed_rtl$'` | PASS: the directed `assembler_rtl` row (now 69 cases, 64,999 assemble + 122,938 raster cycles, 8,415 fragments; see G6.1 adjacency row) keeps the six restart cases (UINT16/UINT32 strip segments and fans, degenerate/empty segments, trailing reset, segment-local provoking vertex) word-exact and asserts second-strip-segment parity and fan origin. `indexed_rtl` PASS 1,781.6 s (G6.1c run)/1,916.17 s (adjacency rerun): six draws (912/912/912/1364/912/1364 covered pixels) with 0 RefBackend-vs-RTL byte differences; the restart strip takes raster 16,299 / FS 64,489 / ROP 49,101 cycles, the restart fan raster 23,467 / FS 96,233 / ROP 73,677. Negative matrix accepts strip restart (including adjacency strips), rejects list restart, drops missing/invalid index draws and fails out-of-range submits; UINT8 still rejected loudly |
| G6.11 point/line topology + raster | `PYTHONPATH=sw:tests python3 tests/graphics/run_assembler.py`; `ctest -R '^primitives_rtl$'` | PASS: G6.11 made `assembler_rtl` 60 directed cases (40 triangle/index/restart + 8 point + 12 line), 56,521 assemble + 105,656 raster cycles; the current row is 69 cases with adjacency (see the G6.1 adjacency row), and the rerun `primitives_rtl` stays green in 116.71 s. Points: centre = 1 fragment, pixel corner = 4, PointSize 4.0 = 16, scissored PointSize 4.0 = 4; near/far clip keeps only the in-range point; packed records and transformed vertices word-exact. Lines: horizontal/vertical/diagonal/steep = 5 fragments each, strip = 6 with the shared vertex emitted once, indexed line-strip restart = 3 segments with provoking payloads 0x22/0x33/0x55, near-clipped line = 5, 2w guard-band-clipped line = 31 in-viewport fragments, scissored line = 3, flat FIRST/LAST provoking correct, and `line_attrs`/`line_attrs_nopersp` are 9 fragments each with x/y/depth/1-w/flat/primitive/attribute words exact. `primitives_rtl` RefBackend vs SimBackend: 0 byte differences; RTL draws point list (4 records / 7 fragments), line list (4 / 59) and line strip (3 / 26), each raster 1,953 cycles, FS 2,025/3,049/2,025 and ROP 1,965/2,989/1,965. The loud matrix rejects point/line culling, 4× lines, line-list restart and invalid widths (`lineWidth` 0/negative/NaN/>8); wide lines are covered by the `wide_lines_rtl` row. |
| G6.11 wide lines | `ctest --test-dir build/vulkan -R '^wide_lines_rtl$'`; `PYTHONPATH=sw:tests python3 tests/graphics/run_assembler.py`; `python3 -m unittest tests.test_rasterizer_model` | PASS: `wide_lines_rtl` 314.56 s at 32×32, 6 RTL draws (gradient + widths 2/3.5/8 line lists + strip + indexed restart), 365 fragments total (`raster` 1,951/1,951/2,975/1,951/1,951/1,951 cycles, FS 2,025/4,073/6,121/5,097/2,025/2,025, ROP 929/2,977/5,025/4,001/929/1,953), 4096-byte image byte-identical RefBackend vs SimBackend (0 differences); test asserts the exact fixed-point rectangle model, limits `lineWidthRange=[1,8]`/`lineWidthGranularity=1/16`, 0/negative/NaN/>8 and 4×/8× MSAA rejection, and wide line-list adjacency acceptance. `run_assembler` is 80 A jobs (69 prior + 11 wide: horizontal width2, vertical width3.5, diagonal width3, steep width8, shared collinear strip width2, indexed strip restart width3.5, near-clip/guard-clip width2, both varying blocks width2, FIRST provoking width2, wide adjacency width2), 75,201 assemble + 134,048 raster cycles, 8,699 fragments; wide fragment counts 10/15/35/59/20/18/15/64/23/15/10 and every packed record/transformed vertex/fragment word is exact (including attr2 and flat payload); the raw bad-lineWidth job faults 2. Python model (`tests.test_rasterizer_model`, 60 tests) covers widths 1/2/3.5/8, shared-endpoint half-open ownership, interpolation and invalid widths. Targeted regressions stay green in the same build: `primitives_rtl` 129.00 s, `adjacency_rtl` 735.89 s, `assembler_rtl` 570.38 s, `demo_triangle_rtl` 349.80 s, `earlyz_rtl` 266.73 s (5/5). |
| G6.1 adjacency topologies | `PYTHONPATH=sw:tests python3 tests/graphics/run_assembler.py`; `ctest -R '^adjacency_rtl$'` | PASS: directed `assembler_rtl` adds 9 adjacency cases (all four topologies, shared-vertex/index reuse, reordered `firstIndex`/`vertexOffset`/`vertexBaseIndex`, first/last provoking, strip winding/cull, segment-local restart, out-of-range adjacency index fault), 64,999 assemble + 122,938 raster cycles, 8,415 fragments, word/pixel-exact. `adjacency_rtl` PASS 711.41 s at 16x16 with 0 RefBackend-vs-RTL byte differences across 8 adjacency dumps (8,192 B): each adjacency image equals its base topology image byte-for-byte direct and indexed (line list 23/23, line strip 20/20, triangle list 66/66, triangle strip 45/45 covered pixels); all 16 RTL draws take raster 1,953 cycles (FS 2,025/3,049/4,073 and ROP 929/1,953 by topology). Validation rejects line-adjacency cull/MSAA, adjacency-list restart and an out-of-range trailing adjacency index; accepts triangle-adjacency cull/MSAA and adjacency-strip restart; geometry/tessellation stages remain rejected (no stage exists). `primitives_rtl` 116.71 s, `indexed_rtl` 1,916.17 s and `demo_triangle_rtl` 381.69 s stay green |
| G6.10 instancing RTL | `ctest --test-dir build/vulkan -R '^instancing_rtl$'` | PASS 994.70 s: 9 draw cases, 147,456-byte RefBackend/RTL images byte-identical (0 differences). The RTL assembler emitted 1/3/4/4/3/3/3/3/3 triangle records for single/three/four-first2/four-divisor2/indexed/indirect cases, i.e. one triangle per instance in instance-major order. `three` (divisor 1) and `four_divisor2` cover 216/288 fragments with raster 2,034/3,058, FS 8,169/10,217, ROP 7,085/9,133 cycles; the single-instance regression is 1 triangle / 72 fragments (raster 1,010, FS 4,073, ROP 2,989). Direct==indirect for both list and indexed. The zero-instance and over-limit draws leave the clear image unchanged; divisor 33 and a vec4 overrunning an 8-byte instance stride are rejected at pipeline creation |
| G6.1 Vulkan cull/winding | `ctest -R '^cull_rtl$'` | PASS 196.2 s: CW/front+cull-back draws match on RefBackend and SimBackend; CCW/back cull produces `raster 0 triangle(s)` on both |
| G3 4-warp elaboration | `AURORA_WARPS=4 scripts/sbt.sh hw "runMain aurora.Generator build/rtl4"` | 1 CU x 4 warps elaborates (421 s); unit benches run at 4 warps; future simulation coverage is provided by the A3 wide model row above (2 CUs in one cluster x 4 warps, block 128) |
| G5 legacy MMA system differential (opt-in) | `AURORA_MMA_SIM=1 JOBS=1 scripts/build_sim.sh`; `tests/run_g5_mma_system.sh` | Legacy/out of product scope; retained as regression: INT8/FP16/BF16 GEMM kernels word-match the emulator |
| triangle pipeline, 128×128 | `python3 tests/graphics/run_triangle.py` | PASS after G6.2: single triangle VS 1,001 · raster 48,105 (5,832 frags) · FS 220,146 · ROP 154,581 (all 5,832 passed); depth/blend demo raster 52,201 (6,382 frags) · FS 240,626 · ROP 239,573 (5,832 depth-passed, 550 rejected). All 16,384 colour pixels, all 16,384 depth words and packed vertices match the models |
| cube pipeline, 128×128 | `python3 tests/graphics/run_cube.py` | PASS after G6.1: all 16,384 pixels match, 6,650 covered, no hidden-face colour wins |
| G6.4 ROP v2 unit TB | `python3 tests/rop/run_rop.py --random 100` | PASS: 82/82 directed (plus 100/100 seeded random trials) covering RGBA8/RGB10A2/sRGB8A8/RGBA16, 9 blends, write masks, D24/D24S8/D32, stencil, fast clear, early-Z/Hi-Z, depth bounds and constant bias, G6.3c stencil-aware early-Z (D24S8/D32S8 mixed/all-pass/all-reject) and multi-level Hi-Z (32×32/64×64 L2 reject, L1-only reject, mixed boundary, loud fault 3 matrix), plus G6.5b 4×/8× D24S8/D32S8 stencil and MSAA fast-clear/resolve jobs; 26,344 ROP cycles (665 fragment-path fragments in 22,457 cycles, 9,455 clear target-pixels in 3,887 cycles) |
| G6.5b ROP MSAA model/host-window | `PYTHONPATH=sw:tests python3 -m unittest tests.test_rop_model`; `python3 tests/graphics/run_rop_v2.py --sim build/obj_dir/aurora_sim` | PASS: model suite 92 tests (G6.3c adds stencil-aware early-Z D24S8/D32S8 direct-vs-late differential, multi-level Hi-Z per-level counters/L1/L2 rejections, partial-boundary and negative fault-3 tests; G6.5c adds non-RGBA8 MSAA storage/format clear/resolve, RGBA16 32/64-byte alignment, depth/stencil resolve modes and validation); host-window differential 15/15 cases including the prior 10 plus 4× MSAA RGB10A2 additive mask+resolve, 8× MSAA sRGB8 additive mask+resolve, 4× MSAA RGBA16 src-alpha mask+resolve, 4× MSAA D24S8 depth average+stencil max resolve and 8× MSAA D32S8 depth sample-zero+stencil min resolve |
| G6.5c non-RGBA8 MSAA + depth/stencil resolve host | `ctest --test-dir build/vulkan -R '^msaa_breadth_host$'` | PASS 0.25 s on the bounded 8×4 target: mixed-format 4×/8× MRT (RGBA16 target 0, RGB10A2/sRGB8_ALPHA8/RGBA8 targets 1..3) matches the independent per-sample edge/interior/depth/additive-blend/mask/clear/resolve model byte-for-byte for all per-sample colour (1,024/2,048 B), depth (512/1,024 B) and 1× resolves (256/128/128/128 B); render-pass2 depth/stencil resolve cases (4× D24S8 average+stencil max, 8× D24S8 sample-zero+stencil min, 4× D32S8 min+stencil sample-zero, 8× D32 depth max) and dynamic-rendering 4× D32 average match the exact 24-bit-depth/8-bit-stencil model; validation rejects unsupported resolve modes/combinations, mismatched/bad resolve attachments, secondary RGBA16 MRT and bad MSAA usage/format loudly |
| G6.5c non-RGBA8 MSAA + depth/stencil resolve RTL | `ctest --test-dir build/vulkan -R '^msaa_breadth_rtl$'` (with `AURORA_SIM`) | PASS 631.61 s: 23 attachment dumps have 0 RefBackend-vs-RTL byte differences and `test_msaa_breadth: PASS`; RTL mixed 4×/8× MRT draws ran 64/65 fragments (FS 12,265/18,409, ROP 9,112 cycles each; raster 1,010, assembler+raster 1,949), the five resolve draws ran 24-25 fragments (FS 2,025, ROP 1,944 cycles each) plus 920-cycle resolve-only ROP jobs, and all depth/stencil-resolve outputs match the host model byte-for-byte |
| G6.9b/G6.9c CP query/conditional unit paths | `tests/cp/run.sh`; `tests/cp/run_pkt.sh`; `python3 -m unittest tests.test_rop_model tests.test_packet_builder tests.test_host_regs` | PASS: CP unit 0 failures at legacy 131 cycles / 19 mem requests; packet unit 0 failures with capability bitmap `0x3fe7`, legacy 127-cycle regression unchanged, and the conditional phase proving predicate-0 DRAW/DISPATCH skip with no launch/raster/ROP, query commands/fences/head progression, predicate-1/inverted run, nested `0x40`, misaligned predicate `0x54` address/load evidence, CP-VM predicate fault `0x53`, and a CP-VM translated predicate read that runs the following DISPATCH (1,501 cycles, 116 packets, 230 payload dwords, 8 faults); ROP model 76 tests; Python packet builder + host-register windows 8 tests green |
| G6.4 ROP v2 system differential | `python3 tests/graphics/run_rop_v2.py` | PASS 7/7 through the host window; colour/depth/stencil byte-identical; 40×30 clear = 1,200 pixels/169 line writes |
| G6.4 graphics CTest rows | `ctest --test-dir build/vulkan -R 'graphics_pipeline|msaa_pipeline|demo_triangle_rtl|demo_cube_rtl'` | 4/4 pass in 596 s; triangle/cube pixel-exact with ROP v2 |
| G6.8 ICD ROP v2 host | `ctest --test-dir build/vulkan -R '^rop_v2_host$'` | PASS: RGBA8/RGB10A2/sRGB8A8/RGBA16 fast clear with D24S8/D32S8, styled blend+stencil+write-mask triangle, loud rejection matrix |
| G6.9 MRT host | `ctest --test-dir build/vulkan -R '^mrt_host$'` | PASS: 4×32×32 colour targets (RGBA8/RGB10A2/sRGB/RGBA8) + shared D32, per-target clear/load/blend/mask, fragment locations 0..3; rejects 5 targets, format mismatch, missing attachment and a 4× MSAA RGBA16 secondary target (mixed non-RGBA8 MRT is supported by G6.5c) |
| G6.9 dynamic-rendering MRT host | `ctest --test-dir build/vulkan -R '^dynamic_rendering_mrt_host$'` | PASS 0.45 s: dynamic rendering matches the equivalent render pass byte-for-byte (0 colour and 0 depth differences) for 2 attachments (RGBA8 + RGB10A2 with CLEAR/LOAD, D32 depth) and 4 attachments (RGBA16 target 0 + RGB10A2 + sRGB + RGBA8 with CLEAR/CLEAR/LOAD/DONT_CARE, mixed blend/mask, shared D32 depth), plus 2×RGBA8 4× MSAA MRT (0 differences); the near/far depth-tested scene keeps both near (512 samples) and far (1,288 samples; 2,048/5,393 at 4×) depth regions. The negative matrix rejects 0/5 colour attachments, mismatched extents/sample counts/formats/pipeline counts, RGBA16 secondary target, D24S8 depth, stencil attachment, dynamic colour resolve, non-full render area, multiview/layers/flags (secondary/suspend/resume), bad layout/load/store/sType, active rendering at `vkEndCommandBuffer`, begin/end outside recording, secondary command buffer allocation, 4× MSAA RGBA16 secondary target/MRT transfer usage and mismatched draws write nothing; 4× MSAA RGB10A2 image/pipeline creation is accepted |
| G6.9 dynamic-rendering MRT RTL | `ctest --test-dir build/vulkan -R '^dynamic_rendering_mrt_rtl$'` | PASS 1226.14 s on `AURORA_VK_BACKEND=sim` at 16×16: 22 dumps (2/4 colour + shared D32 + 4× MSAA, dynamic and render-pass) — all 16 colour dumps are byte-identical RefBackend vs RTL (0 differences), and the 6 depth dumps differ only by one 24-bit depth step (96 bytes at 1×, 384 bytes at 4×; the pre-existing RTL primitive-assembler floor vs host round at constant viewport depth). Dynamic rendering equals the equivalent render pass byte-for-byte for every colour and depth dump on both backends (0 differences). RTL draws: 1× 160 fragments (128 passed), raster 2,973 / FS 30,697 / ROP 9,120 cycles for 2 targets and ROP 13,216 cycles for 4 targets (early-Z on: 160 tested / 0 rejected, 4 Hi-Z tiles; each attachment clear 928 ROP cycles); 4× MSAA 167 fragments (143 passed, 192 FS invocations), raster 3,997 / FS 36,841 / ROP 12,192 cycles; the negative matrix passes on both backends |
| G6.12 MRT+MSAA host | `ctest --test-dir build/vulkan -R '^mrt_msaa_host$'` | PASS 0.16 s: 2 and 4 RGBA8 targets at 4× and 8× with shared D32 depth, far/near edge split at x=4.5, per-target clear/blend/mask, exact-average per-attachment resolves, target-0 replace edge resolves (128,128,0,255), disabled-channel destination preservation; validation accepts RGB10A2/sRGB8_ALPHA8/RGBA16 MSAA images and mixed non-RGBA8 render passes, and rejects RGBA16 secondary targets and MSAA transfer usage loudly |
| G6.5b MSAA stencil/fast-clear host | `ctest --test-dir build/vulkan -R '^msaa_stencil_host$'` | PASS 0.51 s: 4×/8× D24S8 and D32S8 per-sample stencil equal/incr-sat/incr-wrap/decrement-sat with depth pass/fail interaction, colour writes and per-sample attachment readback (1024/2048 samples per case); every sample matches the independent model. Render-pass clears for color+D32_SFLOAT/D24S8/D32S8, dynamic-rendering D32 clears (0 byte differences vs render pass) and `vkCmdClearColorImage`/`vkCmdClearDepthStencilImage` (stencil preserved) match the per-sample clear model. Validation accepts 4×/8× D24S8/D32S8 and all four MSAA colour formats, rejects MSAA transfer/sampled usage and keeps stencil on D32_SFLOAT loud |
| G6.5b MSAA stencil/fast-clear RTL | `ctest --test-dir build/vulkan -R '^msaa_stencil_rtl$'` | PASS 1595.29 s: 24 dumps (4×/8× D24S8/D32S8 stencil colour+depth, D32/D24S8/D32S8 render-pass clear colour+depth, dynamic-render clear colour+depth; 172,032 bytes per backend) with 0 RefBackend-vs-RTL byte differences and `test_msaa_stencil: PASS`. RTL stencil draws (272/158-162/272 fragments): 4× D24S8 ROP 15,264/9,120/11,168 cycles, 4× D32S8 19,360/12,192/12,192, 8× D24S8 16,288/11,168/12,192, 8× D32S8 21,408/14,240/13,216 (raster 3,997-5,021 / FS 6,121-10,217 cycles); the 16×16 MSAA clear jobs are 928-1,952 ROP cycles each; targeted `rop_v2_rtl` (259.36 s), `earlyz_rtl` (306.72 s) and `mrt_msaa_rtl` (510.66 s) stay green on the same build, and `sample_shading_host` passes (included in 43/43 host CTest) |
| G6.5c targeted RTL regressions | `ctest --test-dir build/vulkan -R '^(rop_v2_rtl|earlyz_rtl|mrt_msaa_rtl)$'` (with `AURORA_SIM`) | PASS on the G6.5c simulator: `rop_v2_rtl` 260.03 s, `earlyz_rtl` 284.16 s, `mrt_msaa_rtl` 532.02 s (all byte-identical RefBackend/RTL); host CTest `-E 'rtl\|sim'` 46 passed + 1 CTS skip in 4.86 s; Python 534 tests / 5 skipped in 6.88 s. Long legacy rows `msaa_stencil_rtl`, `msaa_pipeline_rtl`, `sample_shading_rtl` and the 64×64 raw `msaa_rtl` were not rerun because their `-O0` simulator time exceeds the bounded budget; the 8×4 `msaa_breadth_rtl` row exercises the new colour/resolve breadth |
| G6.12 MRT+MSAA RTL | `ctest --test-dir build/vulkan -R '^mrt_msaa_rtl$'` | PASS 429.29 s: 28 dumps (2/4 targets × 4×/8× colour, depth and per-attachment resolves) have 0 RefBackend-vs-RTL byte differences. RTL batched draws: 4×2-target/8×2-target raster 1,010 / FS 12,265 / ROP 6,049 cycles (64/65 fragments) and 4×4-target/8×4-target ROP 9,121 cycles (FS 12,265/18,409) with the same single batched job per draw over 64/65 fragments; assembler+raster 1,953 cycles; early-Z/Hi-Z off for MSAA |
| G6.12 MRT+MSAA raw RTL | `PYTHONPATH=sw:tests python3 tests/graphics/run_msaa.py --sim build/obj_dir/aurora_sim` | PASS: existing 4×/8× single-target regressions still byte-match (raster 89,046 / FS 168,947 / ROP 385,965 at 4×; raster 89,046 / FS 169,971 / ROP 412,589 at 8×; 6,328/6,344 fragments), plus 2- and 4-target RGBA8 MRT cases at both counts with per-target blend/mask and per-target resolves: 224/226 fragments, raster 4,054, FS 13,299/14,323, ROP 17,313/31,649 (4×) and 18,337/32,673 (8×) cycles; every per-sample colour (4,096/8,192 B), depth (4,096 B) and resolve (1,024/2,048 B) matches the independent model byte-for-byte; RGBA16 secondary-target MRT MSAA faults loudly |
| G6.3b Hi-Z + depth state RTL | `ctest --test-dir build/vulkan -R '^hiz_rtl$'` | PASS (~1000 s): fully occluded far draw keeps colour byte-identical and adds no depth change (<=1 24-bit ULP vs the host, the pre-existing fixed-point viewport difference), `hiz_rejected=4` tiles / `hiz_skipped=256` fragments of 512 tested; partial draw keeps 322/450 survivors with 0 colour differences; depth-bound, clamp and constant-bias colour/depth dumps match the RefBackend |
| G6.3c stencil-aware early-Z + multi-level Hi-Z | `python3 tests/rop/run_rop.py --random 100`; `PYTHONPATH=sw:tests python3 -m unittest tests.test_rop_model`; `ctest --test-dir build/vulkan -E 'rtl\|sim'`; `ctest --test-dir build/vulkan -R '^(earlyz_stencil_rtl\|hiz_multi_rtl)$'` (with `AURORA_SIM`) | PASS: standalone ROP bench 82/82 directed jobs + 100/100 seeded random jobs match the independent model (D24S8/D32S8 stencil-aware mixed `6/2/4`, all-reject `4/4/0`, all-pass `4/0/4` with no attachment mutation and late-Z image byte-identical to direct; 32×32 L2 reject `hz_l2=1/1`, 64×64 four-L2-tile reject `hz_l2=4/4`, L1-only reject `hz_l1=4/1` with uncertain L2, mixed boundary; mutating stencil/stencil+Hi-Z/non-monotone/clear/resolve/MSAA/>128×128 fault 3). Python suite 542 tests / 5 skipped (model 92 incl. new tests); host CTest 52 rows (50 passed + 2 skipped) incl. `earlyz_stencil_host` 0.32 s and `hiz_multi_host` 0.09 s. `earlyz_stencil_rtl` PASS 582.75 s at 16×16: D24S8 and D32S8 colour/stencil byte-identical to RefBackend, depth within 1 24-bit ULP (worst 5.96e-8 D24, 4.47e-8 D32); RTL stencil-aware draws (D24S8 mixed tested=256 rejected=32 shaded=224 ez_cycles=6278, all-reject 256/256/0 cycles=4934, all-pass 32/0/32 cycles=834; D32S8 256/32/224 cycles=7830, 256/256/0 cycles=6486, 32/0/32 cycles=1034), seed stencil-write pipeline deferred loudly to late-Z. `hiz_multi_rtl` PASS 385.28 s at 16×16: full near quad 256 fragments (tested 256/rejected 0/shaded 256), far quad all rejected (tested 256/rejected 256/shaded 0, 0 FS, 0 ROP) by the 32×32 L2 tile (`hiz_l2=1/1`, `hiz_l1=1/0`, base `hiz=4/4`, skipped 256, levels 3, 3,843 ez cycles); partial triangle pair 96 survivors of 128 tested (32 rejected, 96 FS invocations, base `hiz=4/0`, L1/L2 `1/0`, levels 3, 3,779 ez cycles); colour byte-identical and D32 depth within fixed-point ULP vs RefBackend. Targeted RTL regressions on the same build: `earlyz_rtl` 331.64 s, `hiz_rtl` 1,060.22 s, `rop_v2_rtl` 333.99 s, `mrt_msaa_rtl` 583.55 s, `occlusion_rtl` 1,610.75 s all PASS; `msaa_stencil_host` 0.53 s PASS; `python3 tests/graphics/run_rop_v2.py --sim` 15/15 PASS (2m49 s). Baseline `tests/graphics/run_triangle.py --only earlyz` 56,331 total cycles (450 tested/128 rejected/322 shaded, FS grid 11 vs 15, all 1024 colour/depth words match the late-Z model). |
| G6.8 ICD ROP v2 RTL | `ctest --test-dir build/vulkan -R '^rop_v2_rtl$'` | PASS 201.3 s: ref and RTL attachments byte-identical; each 32×32 fast clear 973 ROP cycles, styled draw 338 fragments with ROP 14,285 (blend+stencil) and 12,237 (R-only mask) cycles |
| G6.9 MRT RTL | `ctest --test-dir build/vulkan -R '^mrt_rtl$'` | PASS 386.2 s: 4×32×32 colour attachments byte-identical (0 differences each); one batched MRT ROP job over 338 fragments takes 31,661 cycles, while early-Z/Hi-Z is on (tested 338, rejected 0, 16 tiles, 11,069 cycles) and the image still matches RefBackend |
| G6.7 compute geometry staging host | `ctest --test-dir build/vulkan -R '^geometry_staging_host$'` | PASS: `geometryShader`/`tessellationShader` false, geometry/TES/TCS/pTessellationState pipelines rejected with `VK_ERROR_FEATURE_NOT_PRESENT`, and plain adjacency VS/FS pipelines accepted (G6.1f); a 1×16 compute dispatch expands a 4-point control quad into 64 vertices + 96 UINT32 indices in device buffers, a compute→vertex-input buffer barrier orders them, and `vkCmdDrawIndexed` renders 32×32 (580 covered pixels, 8 cell colours); all staged vertex/index words match the CPU bilinear expansion and the staged image matches the equivalent host-filled direct draw with 0 byte differences |
| G6.7 compute geometry staging RTL | `ctest --test-dir build/vulkan -R '^geometry_staging_rtl$'` | PASS: the compute dispatch executes on the RTL SimBackend (`1 workgroup × 16 threads`, 11,241 cycles, image 2,110,272 B) followed by barrier (0 RTL cycles, host `seq_cst` fence) and the real indexed draw (VS 5,097 + raster 11,169 + FS 20,457 + ROP 16,289 = 53,012 cycles, image 2,114,368 B); staged total 64,253 cycles vs direct draw 53,012 cycles (+11,241 cycles / 17.49% staging overhead), logical device bytes 2,464 staged writes + 2,432 draw read vs 2,432 direct; 6,528-byte image+vertex+index dump is byte-identical RefBackend vs RTL (0 differences). Skips 77 without `AURORA_SIM` |
| Bounded 2-D/3-D compute dispatch + invocation builtins (host + RTL + CP) | `ctest --test-dir build/vulkan -R '^(dispatch3d_host\|dispatch3d_rtl\|dispatch3d_cp_rtl)$'`; `PYTHONPATH=sw python3 -m unittest tests.test_dispatch3d` | **PASS.** `dispatch3d_host`/`dispatch3d_rtl`: all six compute builtins (WorkgroupID, NumWorkgroups, LocalInvocationID, WorkgroupSize, GlobalInvocationID, LocalInvocationIndex) verified against the CPU model for 1-D (`3x1x1` grid, `8x1x1` block), 2-D (`5x3x1`, `4x2x1`) and 3-D (`3x2x2` grid with `4x2x1` block and `4x3x2` grid with `2x2x2` block) direct and indirect dispatch; RefBackend vs RTL SimBackend 57,344-byte output is byte-identical (0 differences) and every word matches CPU; RTL kernel cycles: `3x8` 4,073, `15x8` 17,377, `12x8` 14,305, `24x8` 27,617 (each direct==indirect). Negative matrix rejects direct zero dimensions, grid axis >65535, total-workgroup overflow, 16x16x1 (256-thread) pipeline creation, and indirect total-count overflow at submit; indirect zero dimension is a no-op; advertised limits are 65535 per grid axis / 128 per block axis / 128 invocations. `dispatch3d_cp_rtl`: real CP ring 3-D descriptors schedule A `3x2x2` (96 words) and B `2x2x1` (32 words) in x-fastest order, preempt at a workgroup boundary (`savedWg=5`, drain 195 cycles, resumed status `0x2`), and the preempted/uninterrupted outputs match the emulator/CPU exactly. Emulator limits reject `grid>65535`, 32-bit total overflow, block axis >128 and >128 invocations. Regressions unchanged: smoke cycles 1,018 / 6,138 / 3,066 words match; G3 slice `g3_dual_mem` 297 grid cycles / `max_pending=2`, other G3 kernels exact; CP unit 131 cycles / 19 mem requests, CP preempt 831 cycles / 31 launches, CP packet 1,501 cycles / 116 packets; `preempt_rtl` savedWg=3 drain=92 448 words; `packet_ring_rtl` PASS; host CTest `-E 'sim\|rtl'` 40 pass + 1 skip; Python suite 522 tests / 5 skipped |
| A5b bounded hardware COPY/FILL command engine (directed CP + full RTL + host model) | `JOBS=2 tests/cp/run_copy.sh`; `python3 tests/run_copy_sim.py --sim build/obj_dir/aurora_sim`; `PYTHONPATH=sw:tests python3 -m unittest tests.test_copy_engine tests.test_packet_builder tests.test_host_regs`; `SKIP_RTL=1 JOBS=2 tests/cp/run.sh`, `run_pkt.sh`, `run_vm.sh`; `python3 tests/run_smoke_sim.py --sim build/obj_dir/aurora_sim`; `python3 tests/run_g3_sim.py --sim build/obj_dir/aurora_sim` | **PASS.** Directed CP copy bench 861 cycles (96 mem reads, 29 writes, 13 walk lines; `cmds=12 copied=900 filled=396 faults=16`) covers physical legacy COPY/word+byte FILL/zero-length/line-crossing, overlap clean memory + `clearFault` repair recovery, `0x57`/`0x58`/`0x59` matrix plus unknown-opcode `0x40`, packet COPY/FILL framing/bitmap `0x3fff`, and CP-VM translated cross-page COPY/FILL with source/destination faults `0x5a`/`0x5b` + detailed MMU evidence. Full-RTL `copy_ring_rtl` PASS in 18.07 s direct / **5,499 simulator cycles** (`cmds=10 copied=0x384 filled=0x18c line_reads=20 line_writes=29 faults=2 pkt_opcodes=0x3fff vm_req=16 vm_walks=8 fault=0x59 recovered_head=0x10`) with word-exact physical/packet/CP-VM dumps and `COPY_*` evidence window checks; existing `packet_ring_rtl` still PASS in 4.98 s / 1,224 simulator cycles with bitmap `0x3fff`. Python suite 563 tests / 5 skipped OK; host-register disjointness checks the `0x1e00..0x1e5f` COPY window. Default contracts unchanged: `cp_tb` 131 cycles / 19 mem reqs, `cp_pkt` 1,501 cycles / 116 packets, `cp_vm` 926 cycles, smoke vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066 cycles, G3 `g3_dual_mem` 297 grid cycles / `max_pending=2`. Build: blocks `L2` 5.9 s, `GpuMcu` 1.9 s, `CP` 2.2 s, `ROP` 8.5 s, `CU` 267.6 s; ABI `CP 384 ports` all OK; final `SKIP_RTL=1 JOBS=2 scripts/build_sim.sh` Verilator wall 400.3 s (25m19.7 total including shared-lock wait). CTest now 132 rows / 76 skip (new skip-77 `copy_ring_rtl` row). L1D/L1I/L2 sources were not touched; their standalone benches were not rebuilt in this slice (existing 410 / 306 / 1,064 contracts remain the checked-in defaults). |
| Vulkan 1.3 indirect draw/dispatch (host) | `ctest --test-dir build/vulkan -R '^indirect_(host\|compute_host\|negative_host\|compute_negative_host)$'` | PASS 4/4 in 0.13 s: `maxDrawIndirectCount=64`, `maxDrawIndexedIndexValue=0xffffffff`; direct vs indirect triangle/indexed 338 covered pixels, multi-draw (argument offset 16, stride 48) 404, zero count 0, clamped count 404, count=1 338, all 0 byte differences; dispatch output 2,048 bytes with 0 differences and `C=2*A+B` exact; record-time offset/usage/stride/range/count-limit/index-buffer rejects draw nothing; `instanceCount=65` fails the submit with the backend limit in the message |
| Vulkan 1.3 indirect draw/dispatch (RTL) | `ctest --test-dir build/vulkan -R '^indirect_rtl$'` | PASS 1,285.96 s: RefBackend and SimBackend dumps are byte-identical (six 32×32 cases × direct+indirect = 49,152 bytes, 0 differences; dispatch 2,048 bytes, 0 differences). The RTL run executed 14 `aurora-gfx-rtl` draws (338-fragment direct/indirect triangles: vs 3,049 + raster 4,009 + FS 12,265 + ROP 10,183 cycles; 72-fragment partial draws; 404-pixel multi) and two 2,025-cycle compute dispatches. Both negative matrices pass on both backends. |
| Vulkan 1.3 dynamic rendering (host) | `ctest --test-dir build/vulkan -R '^dynamic_rendering_host$'` | PASS: `vkCmdBeginRendering`/`vkCmdEndRendering` triangle covers 1,352 pixels and matches the render-pass image byte-for-byte (0 differences); the clear-only path differs by 0 bytes; format, render-pass-pipeline, nested-begin, render-area and `vkCmdBeginRenderPass`-inside-dynamic mismatches are rejected loudly and draw nothing |
| Vulkan 1.3 query pools (host) | `ctest --test-dir build/vulkan -R '^queries_host$'` | PASS: queue family reports `timestampValidBits=64`/`timestampComputeAndGraphics`; timestamps increase across submissions, `vkCmdResetQueryPool` and `vkResetQueryPool` make results unavailable/zero, 32-bit and availability reads work, out-of-range reads/writes are rejected, `occlusionQueryPrecise` is advertised, an occlusion pool creates/reads empty ranges with WAIT/PARTIAL availability and reset semantics, and pipeline-statistics pool creation still fails with `VK_ERROR_FEATURE_NOT_PRESENT` |
| G6.9b occlusion queries (host) | `ctest --test-dir build/vulkan -R '^occlusion_host$'` | PASS: exact 1x counts 256 (single no-depth), 512 (two draws between begin/end), 256 (all depth pass), 0 (all depth fail), 128 (near-left partial and far partial early-Z/Hi-Z), 128 (8-column discard exclusion), 0 (empty query outside render pass); 4x/8x MSAA sample counts 512/1024 for both near-left all-pass and partial occlusion; nested/mismatched/end-without-begin/unsupported-flag/secondary-command-buffer/render-pass-boundary/active-at-end/reset-inside-pass validation rejected loudly; host/command reset, 64-bit, availability and WAIT/PARTIAL read matrix pass |
| G6.9c conditional rendering (host) | `ctest --test-dir build/vulkan -R '^conditional_host$'` | PASS: `VK_EXT_conditional_rendering` advertised (`conditionalRendering=TRUE`, `inheritedConditionalRendering=FALSE`), feature-without-extension and inherited feature refused; predicate 0 skips the draw (8×8 image all-zero, fence signaled) and an occlusion query around it stays 0; predicate 1 runs the draw and query counts 32 fragments (matching image); inverted flag flips both; `vkCmdCopyQueryPoolResults` copies a previous occlusion result into the predicate buffer and gates the later draw on (nonzero runs) and off (zero overwrites a 1 predicate); predicate offset 4 compute dispatch skips unchanged output and runs `C=2*A+B` exactly; nested/end-without-begin/active-at-end/bad offset/range/flags/sType/render-pass and dynamic-rendering boundary crossing and bad query-copy range validation are rejected loudly |
| G6.9c conditional rendering (RTL) | `ctest --test-dir build/vulkan -R '^conditional_rtl$'` | PASS 267.77 s on `AURORA_VK_BACKEND=sim`: RefBackend and SimBackend dumps for executed/skipped/inverted/query-gated/compute-run/compute-skip are byte-identical (7 files, 0 differences); real CP `COND_BEGIN`/`COND_END` ran 8 times each (4 run / 4 skip; 79 CP cycles per command), only the 3 enabled conditional draws reached the RTL rasterizer/FS/ROP (32 fragments each, raster 1,951 / FS 2,025 / ROP 1,952 cycles per draw), skipped draws left no image or query contribution, `COND_BEGIN` fetched predicates from device memory at buffer offsets 0 and 4 (relocated image addresses 0x200280 / 0x200204), and the raw CP script on a misaligned predicate reports fault `0x54` with head 0, opcode 11, address 0x2001 and access load |
| Vulkan 1.3 dynamic rendering (RTL) | `ctest --test-dir build/vulkan -R '^dynamic_rendering_rtl$'` | PASS 577.1 s on `AURORA_VK_BACKEND=sim`: both the render-pass and dynamic-rendering triangles cover 1,352/1,352 pixels with 0 byte differences (vs 3,049 / raster 12,207 / FS 48,105 cycles; ROP 37,837 render-pass vs 38,861 dynamic). Dynamic clear differs by 0 bytes. The format, render-pass-pipeline, renderArea, nested-begin and render-pass-inside-dynamic cases are rejected loudly and draw nothing |
| Vulkan 1.3 timestamp queries (RTL) | `ctest --test-dir build/vulkan -R '^queries_rtl$'` | PASS 29.68 s: each `vkCmdWriteTimestamp` is a real CP `TIMESTAMP` write (69 CP cycles, raw `cp=1099`); the SimBackend carries a device epoch because `aurora_sim` restarts its cycle counter per invocation, so the four writes return 1099→1100→1101→1102. Reset/availability/32-bit/out-of-range checks pass, the empty occlusion range runs real CP `QUERY_BEGIN`/`QUERY_END` commands, and pipeline-statistics pool creation is still rejected |
| G6.9b occlusion queries (RTL) | `ctest --test-dir build/vulkan -R '^occlusion_rtl$'` | PASS 1316.55 s on `AURORA_VK_BACKEND=sim`: all host counts are reproduced exactly — 1x no-depth 256/512 multi-draw, all-pass 256, all-fail 0, partial 128+128 under early-Z/Hi-Z (far draw tested 256/rejected 128, `hiz_rejected=2` tiles/`hiz_skipped=128` fragments, ROP 6,048 cycles), discard 128, outside empty 0, re-begin zeroes previous 512 to 0; 4x MSAA 512+512 and 8x 1024+1024 sample counts. `QUERY_BEGIN`/`QUERY_END` are real CP commands (79 CP cycles each), the final ROP adds the mapped counter (256-fragment 1x ROP 8,096 cycles; 4x 9,120/13,216 and 8x 10,144/14,240 cycles with 144/272 fragments at 160/288 FS invocations), and the re-begin case proves the CP write zeroed a previously 512-populated result |
| G6.9b regression rows | `ctest --test-dir build/vulkan -R '^(earlyz_rtl\|mrt_msaa_rtl)$'` | earlyz_rtl PASS 298.95 s; mrt_msaa_rtl PASS 386.94 s with byte-identical RefBackend/RTL MSAA dumps |
| Timeline semaphores (host) | `ctest --test-dir build/vulkan -R '^timeline_semaphores$'` | PASS 0.03 s: `timelineSemaphore`/`maxTimelineSemaphoreValueDifference` advertised, timeline creation feature-gated, host signal/wait plus ANY/ALL and finite/zero timeout, a waiter woken by another thread, monotonic host and queue signals, two submits chained in one `vkQueueSubmit`, binary+timeline mixing, and loud rejection of binary initialValue≠0, unknown types, duplicate signals, missing `VkTimelineSemaphoreSubmitInfo`, non-advancing values, non-zero sync2 binary values and HOST-stage timeline waits. A failed submission runs nothing and signals nothing |
| Timeline semaphores (RTL) | `AURORA_SIM=<aurora_sim> ctest --test-dir build/vulkan -R '^timeline_semaphores_sim$'` | PASS 26.9 s on `AURORA_VK_BACKEND=sim`: each queue-submission timeline signal (values 7, 35, 40, 50, 55, 60, 70) is a real CP `FENCE` command, taking 38 CP cycles and publishing the host counter only after `CP_FENCE_ACK` equals the value. The same host checks and rejection matrix run; no simulator means SKIP (77) |
| G6.5 RTL 4×/8× MSAA | `PYTHONPATH=sw:tests python3 tests/graphics/run_msaa.py`; `ctest -R '^(msaa_rtl\|msaa_pipeline_rtl)$'` | PASS `msaa_rtl`: 4× 6,328 fragments (far 4,160 + near 2,168), raster 89,046 / FS 168,947 / ROP 385,965 cycles; 8× 6,344 fragments, raster 89,046 / FS 169,971 / ROP 412,589 cycles. The full 4× colour/D24 depth (65,536 B each), 8× colour/D24 depth (131,072 B each) and 1× resolve (16,384 B) match the fixed-pattern model byte-for-byte. Column 32 keeps samples 0/2 at 4× and 1/3/4/5 at 8× at depth `0x400000`, the rest at `0xc00000`, and resolves to (128,128,0,255); columns 31/33 resolve to pure green/red. 2×/3× raster/ROP jobs, derivatives with MSAA, 8×+stencil on the stencil-less D24 format, out-of-range/MSAA resolve configuration and 8× early-Z fault loudly. `msaa_pipeline_rtl` PASS (`test_msaa: PASS`): the 4× edge draw ran raster 31,661 / FS 75,753 / ROP 137,165 cycles (2,168 fragments), the 8× far+near draws raster 59,309+31,661 / FS 145,385+77,801 / ROP 286,669+179,149 (4,160+2,184 fragments, 8× edge resolves 4:4), the 1× regression raster 18,349 / FS 71,657 / ROP 56,269 cycles with 0 intermediate pixels, and the complete rejection matrix (2×/16×, sampled/transfer 4×/8× usage, sample-count mismatch, out-of-range minSampleShading, framebuffer mismatch) fired. `AURORA_VK_MSAA_ONLY=edge` keeps the `-O0` row bounded; the raw `msaa_rtl` row owns the per-sample-depth proof. Both rows skip (77) without `aurora_sim`. G6.8 re-ran `msaa_pipeline_rtl` after the ROP v2 ICD changes: PASS in 970.6 s (edge-only row). |
| G6.5 sample-rate shading (host + RTL) | `ctest -R '^(sample_shading_host\|sample_shading_rtl)$'`; raw sample subset via `tests/graphics/run_msaa.py` helpers | `sample_shading_host` PASS 0.30 s: 4×/8× per-sample shading, `gl_SampleID`/`gl_SamplePosition`/`gl_SampleMaskIn`/`gl_SampleMask`, sample-position smooth interpolation, edge depth split 2/4 and 4/8, exact resolve model, pipeline sample masks, non-sample-shaded regression, fractional `minSampleShading` acceptance, `minSampleShading <= 0`/`> 1`/1× alpha-to-coverage/one and sampled-MSAA-target rejection. `sample_shading_rtl` PASS 1087.78 s: 16 attachment dumps, 0 RefBackend-vs-RTL byte differences; 8×8 draws — 4× shaded 400 fragments / 416 FS invocations (raster 8,093 / FS 20,457 / ROP 21,408 cycles), 8× shaded 800 / 800 (12,189 / 39,913 / 41,888), 4×/8× non-sample-shaded 132/134 fragments at 160 invocations (5,021 / 8,169 / 8,096 and 9,120), 4×/8× sample-mask 144/288 fragments with 80/136 passed (2,973 / 5,021 / 4,000 and 6,048), 4×/8× pipeline-mask 256/512 fragments with 128/256 passed (5,021 / 8,093 / 8,096 and 16,288). Bounded raw `msaa_rtl` sample cases (16×16, 4×/8×) PASS: 4× 1,568 sample records raster 20,434 / FS 64,499 / ROP 69,536 cycles; 8× 3,136 records raster 38,866 / FS 124,915 / ROP 156,576 cycles; per-sample colour/depth and exact resolve match the model; 4×/8× edge splits samples 0/2 and 1/3/4/5; 1× sample-shading raw job faults 2. Full 64×64 raw `msaa_rtl` and legacy 4×/8× raw draws not rerun (>1 h each on `-O0`); targeted ICD rows cover the non-sample MSAA regression. Host CTest `-E 'rtl\|sim'` 41/41 (CTS skip), Python 520 tests / 5 skipped, `llvm_compiler` PASS, and targeted RTL `msaa_pipeline_rtl` 3,331.00 s, `mrt_msaa_rtl` 351.27 s, `rop_v2_rtl` 250.98 s, `earlyz_rtl` 281.17 s, `occlusion_rtl` 1,264.32 s all PASS |
| G6.5 centroid and fractional sample-rate shading (host + RTL + raw) | `ctest -R '^(centroid_fractional_host\|centroid_fractional_rtl)$'`; `PYTHONPATH=sw:tests python3 tests/graphics/run_msaa.py --only-fractional-raw --sim build/obj_dir/aurora_sim` | `centroid_fractional_host` PASS 1.08 s: fractional `minSampleShading` 0.25/0.5/0.75/1.0 at 4×/8× (N = 1/2/3/4 and 2/4/6/8), per-sample colour/depth/exact resolve against an independent per-triangle model, `gl_SampleMask` output under fractional shading, centroid smooth and centroid-noperspective edge/interior/diagonal/perspective bands at the lowest covered sample, centroid + fractional sample shading interaction, `Sample` input decoration forcing per-sample shading with `sampleShadingEnable = VK_FALSE`, and loud rejection of `minSampleShading <= 0`/`>1`/NaN/infinity, 1× alpha-to-coverage/one and centroid derivatives. `centroid_fractional_rtl` PASS in 775.49 s: 14 attachment dumps, 0 RefBackend-vs-RTL byte differences over the bounded 8×8 subset (fractional 4× min 0.25/0.75, 8× min 0.5, fractional sample-mask 4× min 0.25, centroid non-sample 4×, centroid+fractional sample 8× min 0.5); RTL draws ran 160/352/480/96/64/160 FS invocations with raster 5,019/7,067/8,091/2,971/1,947/2,971 cycles and FS 8,169/17,385/23,529/6,121/6,121/13,289 cycles. Bounded raw 16×16 `--only-fractional-raw` cases PASS: 4× N=1/2/3 records 430/847/1,213; 8× N=2/4/6 records 861/1,696/2,427; every per-sample colour/depth/resolve byte matches the independent model; raw `shaded_samples > samples` and non-zero count without sample shading fault 2. Targeted RTL regressions on the same build: `earlyz_rtl` 300.77 s, `mrt_msaa_rtl` 485.21 s, `msaa_breadth_rtl` 620.86 s and `sample_shading_rtl` 1,281.01 s all PASS; host CTest `-E '(rtl|sim)'` 51/51 (2 skipped: `shared_mmu_unit`, `cts_deqp_api`) in 14.16 s, and Python `unittest discover` 536 tests / 5 skipped in 7.14 s. |
| G6.5h alpha-to-coverage and alpha-to-one (host + RTL + ROP model) | `ctest --test-dir build/vulkan -R '^(alpha_coverage_host\|alpha_coverage_rtl)$'`; `PYTHONPATH=sw:tests python3 -m unittest tests.test_rop_model` | `alpha_coverage_host` PASS 0.97 s: all 4×/8× threshold sweep columns (4×/8× RGBA8, depth + exact resolve), RGB10A2/sRGB8_ALPHA8/RGBA16 formats at both counts, pipeline sample mask, per-sample/fractional shading interactions, MRT+blend with both flags (target-0 alpha drives coverage; alpha-to-one forces each target's source alpha to format max), and validation (alphaToOne advertised; 4×/8× flags accepted; 1× alpha flags and 2× image rejected). `alpha_coverage_rtl` PASS 498.01 s: bounded 8×4 subset 23 attachment dumps, 0 RefBackend-vs-RTL byte differences; 4× sweep 40 fragments/26 passed raster 1,010 / FS 3,049 / ROP 2,969 cycles; 8× sweep 40/30 raster 1,010 / FS 3,049 / ROP 2,969; RGB10A2 4× 40/32 raster 1,010 / FS 2,025 / ROP 2,969; RGBA16 4× 40/32 raster 1,010 / FS 2,025 / ROP 2,969; sRGB8 8× 40/32 raster 1,010 / FS 2,025 / ROP 2,969; per-sample 4× 128/64 raster 2,034 / FS 5,097 / ROP 6,041; MRT 4× 40/32 raster 1,010 / FS 4,073 / ROP 3,993. `tests.test_rop_model` 96 tests PASS (new ordered-threshold/alpha-to-one/unsupported-config cases); full Python suite 547 tests / 5 skipped PASS in 6.30 s; host `ctest -E 'sim|rtl'` 54 rows: 52 passed + 2 skipped (`shared_mmu_unit`, `cts_deqp_api`) in 16.54 s; existing RTL regressions `sample_shading_rtl` PASS 1,285.98 s and `centroid_fractional_rtl` PASS 790.71 s (run `-j2`, total wall 1,285.99 s). Smoke contracts unchanged: vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066 cycles; G3 `g3_dual_mem` 297 grid cycles / `max_pending=2`. |
| Post-merge combined regression batch (G2.7 subgroup, G6.3d stencil early-Z/Hi-Z, G6.5g centroid/fractional shading, A3b2 16-slice L2, plus shared MMU/A2d/legacy carries) | `JOBS=2 scripts/build_sim.sh` (default); `AURORA_L2_SLICES=16 AURORA_L2_PIPE=1 AURORA_L2_BANKED=1 AURORA_L2_QOS=1 AURORA_RTL_DIR=build/rtl-l2pipe16 AURORA_BLOCK_RTL_DIR=build/rtl-blocks-l2pipe16 AURORA_OBJ_DIR=build/obj_dir_l2pipe16 AURORA_SIM_NAME=aurora_sim_l2p16 JOBS=2 scripts/build_sim.sh`; `cmake --build build/vulkan -j$(nproc)`; targeted `ctest --test-dir build/vulkan -R '^(llvm_compiler|sim_backend_unit|g3_subgroup_rtl|earlyz_stencil_host|hiz_multi_host|centroid_fractional_host|l2_unit_rtl|l2_slice16_rtl|l2_pipe_banked_qos_rtl|l2_integration_rtl|l2_pipe_slices16_rtl|l2_slices16_integration_rtl|earlyz_stencil_rtl|hiz_multi_rtl|centroid_fractional_rtl|earlyz_rtl|hiz_rtl|msaa_breadth_rtl|shared_mmu_rtl|dispatch3d_rtl|a2d_qpersist_rtl)$' --output-on-failure -j4`; `ctest --test-dir build/vulkan -E 'sim|rtl' --output-on-failure`; `PYTHONPATH=sw python3 -m unittest discover -s tests`; smoke/G3/CP/L1/L1I scripts | **PASS.** One post-merge rebuild batch: default model 550.2 s (66 modules, 205.2 MB C++, 2.2 GB alloc) and opt-in 16-slice pipelined+banked+QoS model 656.5 s (84 modules, 277.3 MB, 2.8 GB alloc) both built; Vulkan suite configured with 126 CTest entries at that batch (71 skip without `aurora_sim`/special L2 build/LLVM/`DEQP_VK_BIN`; the G6.5h branch adds `alpha_coverage_host`/`alpha_coverage_rtl` for 128 entries / 72 skip conditions). Combined targeted RTL/host batch **21/21 PASS**: `dispatch3d_rtl` 383.34 s, `msaa_breadth_rtl` 626.03 s, `earlyz_rtl` 297.73 s, `shared_mmu_rtl` 18.78 s, `g3_subgroup_rtl` 70.53 s, `a2d_qpersist_rtl` 782.38 s, `l2_pipe_slices16_rtl` 79.77 s, `hiz_rtl` 1,028.42 s, `sim_backend_unit` 434.61 s, `hiz_multi_rtl` 364.43 s, `l2_integration_rtl` 798.82 s, `earlyz_stencil_rtl` 632.21 s, `centroid_fractional_rtl` 915.26 s, `l2_slices16_integration_rtl` 2,569.58 s, `l2_unit_rtl` 41.04 s, `l2_slice16_rtl` 302.89 s, `l2_pipe_banked_qos_rtl` 167.53 s, plus host rows `llvm_compiler` 2.00 s, `earlyz_stencil_host` 0.30 s, `hiz_multi_host` 0.08 s, `centroid_fractional_host` 1.10 s. Non-sim host CTest 53 rows: 51 passed + 2 skipped (`shared_mmu_unit`, `cts_deqp_api`) in 14.03 s; Python suite 543 tests (5 skipped) OK in 6.66 s; default cycle contracts unchanged: smoke vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066 cycles with 1,536 words matching, G3 `g3_dual_mem` 297 grid cycles / `max_pending=2`, CP unit/VM PASS, L1D 410 cycles, L1I 306 cycles. The opt-in L2 rows all ran against the built `build/obj_dir_l2pipe16/aurora_sim_l2p16` (no skip). |
| Post-merge combined regression batch 2 (G6.6n seamless cube filtering, G6.5h alpha-to-coverage/one, A2e hardware completion DMA/IRQ, G2.8 scalar 64-bit global memory, plus affected ROP/MSAA/MCU/L2/legacy rows) | `JOBS=2 scripts/build_sim.sh` (default); `AURORA_L2_SLICES=16 AURORA_L2_PIPE=1 AURORA_L2_BANKED=1 AURORA_L2_QOS=1 AURORA_RTL_DIR=build/rtl-l2pipe16 AURORA_BLOCK_RTL_DIR=build/rtl-blocks-l2pipe16 AURORA_OBJ_DIR=build/obj_dir_l2pipe16 AURORA_SIM_NAME=aurora_sim_l2p16 JOBS=2 scripts/build_sim.sh`; `scripts/build_gpu_fw.sh`; `cmake --build build/vulkan -j$(nproc)`; targeted `ctest --test-dir build/vulkan -R '^(llvm_compiler|sim_backend_unit|mem64_rtl|random_isa_mem64_rtl|random_isa_i64_rtl|g3_subgroup_rtl|shared_mmu_rtl|dispatch3d_rtl|earlyz_rtl|earlyz_stencil_rtl|hiz_multi_rtl|rop_v2_rtl|mrt_msaa_rtl|msaa_breadth_rtl|sample_shading_rtl|centroid_fractional_rtl|alpha_coverage_rtl|alpha_coverage_host|sample_shading_host|centroid_fractional_host|rop_v2_host|texture_cube_host|texture_tmu_diff_sim|texture_cube_rtl|a2e_hwcq_rtl|a2d_qpersist_rtl|mcu_fw_rtl|l2_unit_rtl|l2_pipe_slices16_rtl|l2_slices16_integration_rtl)$' --output-on-failure -j4`; `ctest --test-dir build/vulkan -E 'sim|rtl'`; `PYTHONPATH=sw python3 -m unittest discover -s tests`; smoke/G3/coalescer/CP/L1/L1I scripts | **PASS.** Default Verilator build 579.4 s (66 modules, 249.1 MB sources → 208.0 MB in 285 C++ files, 2.23 GB alloc) and opt-in 16-slice pipelined+banked+QoS build 644.1 s (84 modules, 308.0 MB → 280.1 MB/438 files, 2.84 GB); ABI `L2 239 / GpuMcu 215 / CP 362 / ROP 105 / CU 173`; firmware `gpu_fw.bin` 14,579 B SHA-256 `a6228b4a0095a3ac19fc8d72c555228f8eba3cb07d350429ebdb3ca9ff25d264`; CTest configured with 131 rows / 75 skip. All 30 targeted rows PASS: `texture_tmu_diff_sim` 1,668.61 s, `centroid_fractional_rtl` 826.35 s, `sample_shading_rtl` 1,343.46 s, `alpha_coverage_rtl` 504.87 s, `rop_v2_rtl` 335.17 s, `msaa_breadth_rtl` 661.66 s, `mrt_msaa_rtl` 527.59 s, `earlyz_rtl` 308.57 s, `earlyz_stencil_rtl` 592.34 s, `hiz_multi_rtl` 371.66 s, `dispatch3d_rtl` 378.42 s, `g3_subgroup_rtl` 74.54 s, `shared_mmu_rtl` 15.46 s, `a2e_hwcq_rtl` 646.09 s, `a2d_qpersist_rtl` 793.50 s, `mem64_rtl` 79.20 s, `random_isa_mem64_rtl` 950.41 s, `random_isa_i64_rtl` 327.90 s, `sim_backend_unit` 440.84 s, `l2_unit_rtl` 39.58 s, `l2_pipe_slices16_rtl` 79.01 s, `l2_slices16_integration_rtl` 2,305.83 s, host rows `alpha_coverage_host` 0.84 s / `sample_shading_host` 0.42 s / `centroid_fractional_host` 1.18 s / `rop_v2_host` 0.08 s / `texture_cube_host` 0.20 s / `llvm_compiler` 2.06 s; `texture_cube_rtl` PASS 988.80 s after updating its driver marker from the old face-local name to `cube linear seamless edges` (Ref/RTL images 0 byte differences); `mcu_fw_rtl` PASS 5,420.93 s (all 202 named stages; after correcting the legacy hand-encoded `stage_dispatch_kernel` in `sim/main.cpp` to spec-aligned even GPR base pairs (16 instructions), since G2.8 now strictly rejects odd global base pairs, and raising the timeout to 10,800 s; default rebuilt 512.9 s). Host CTest 54 rows: 52 passed + 2 skipped (`shared_mmu_unit`, `cts_deqp_api`) in 3.95 s; Python 556 tests / 5 skipped OK in 6.85 s; smoke vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066 cycles, G3 `g3_dual_mem` 297 grid cycles / `max_pending=2`, 9-kernel coalescer incl. 64-bit contig/sameword (byte-identical; 1,018/2,042 cycles), CP unit/VM, L1D 410 cycles and L1I 306 cycles all PASS. No full 131-row suite rerun beyond this combined targeted set. |
| G6.1 graphics CTest rows | `demo_triangle_rtl`/`demo_cube_rtl`/`demo_textured_cube_rtl`/`cull_rtl` | PASS; triangle 1,352/1,352, cube 1,663/1,663, textured cube 0 CPU mismatches, cull/winding cases pass |
| G6.2 graphics CTest rows | `ctest --test-dir build/vulkan -R '^(demo_triangle_rtl|demo_cube_rtl|assembler_rtl|raster_rules_rtl|perspective_rtl|perspective2_rtl)$'` | PASS 6/6 in 1,155.5 s (parallel -j3): demo_triangle_rtl 213.03 s, demo_cube_rtl 516.80 s, assembler_rtl 194.81 s, raster_rules_rtl 1,155.47 s, perspective_rtl 285.82 s, perspective2_rtl 281.14 s |
| perf: vecadd counters | `aurora_sim ... --perf --perf-trace` | 208 grid cycles, 205 SM-active, 16 issued; 65.9% long-scoreboard, 18.5% icache; 4 L1D reads (0% hit), 6 L1D→mem (384 B), top port 8 req / 384 B read + 128 B write; scoreboard 135 pending warp-cycles, 16 eligible/16 grants, 0 bank conflicts |
| perf: triangle trace | `run_triangle.py --perf-trace ...` | 184 workgroups in 2 kernels (VS 563 cycles, FS 142,876), 30,148-cycle raster/host gap, 173,587-cycle GPU window; 83.5% long-scoreboard; L1D 67.1% hit |
| perf: analyzer/tests | `python3 tests/perf/run_perf_sim.py`, `tests/test_perf.py` | end-to-end PASS, 12 analyzer unit tests; 348-test Python suite green |
| SoC MMU (Sv39) regression | `scripts/build_soc.sh`; `build/soc_obj/aurora_soc_sim --mmu` | PASS: vecadd through real page tables, `VECADD OK`, injected fault `0x03000201` reported, `ptes_ok=1`, 70,826 cycles |
| G6.6b/c/e Vulkan RTL texture | `ctest -R '^texture_sampling_sim$'`; `texture_tmu_diff_sim`; `texture_sampling` | `texture_sampling_sim` PASS in 3,441 s: all 4096/4096 pixels match for nearest, linear, REPEAT, clamp-wrap and texelFetch; `demo_textured_cube_rtl` PASS in 678 s: 0 CPU-reference mismatches, 44/4,096 pixels one 8-bit LSB; the G6.6c host run is 23/23 in 12.35 s, including mip-LOD-bias and sRGB mip decode 4096/4096 on both RefBackend and `AURORA_VK_BACKEND=sim` (shade 184,297 / raster 33,779 / ROP 109,545 per 64x64 draw). **Merged-master rerun:** triangle/cube/textured RTL 3/3 pass in 1,187 s (textured cube 613.87 s). |
| G6.6b/c Vulkan RTL texture | `ctest -R '^texture_sampling_sim$'`; `demo_textured_cube_rtl`; `texture_sampling` | `texture_sampling_sim` PASS in 3,441 s: all 4096/4096 pixels match for nearest, linear, REPEAT, clamp-wrap and texelFetch; `demo_textured_cube_rtl` PASS in 678 s: 0 CPU-reference mismatches, 44/4,096 pixels one 8-bit LSB; the G6.6c host run is 23/23 in 12.35 s, including mip-LOD-bias and sRGB mip decode 4096/4096 on both RefBackend and `AURORA_VK_BACKEND=sim` (shade 184,297 / raster 33,779 / ROP 109,545 per 64x64 draw). **Merged-master rerun:** triangle/cube/textured RTL 3/3 pass in 1,187 s (textured cube 613.87 s). |
| G6.6d Vulkan RTL texture | `ctest -R '^texture_sampling_sim$' --timeout 7200` | PASS in 4,347.58 s (1/1): the same five 64x64 draws (nearest, linear, REPEAT, clamp-wrap, texelFetch) still match 4096/4096 pixels through the enlarged TMU. The row hit the old 3600 s CTest bound on a loaded host after ~55 min of simulation, so the committed row timeout is now 7200 s; the raw-kernel differential owns the full BC/address/integer matrix. |
| Vulkan suite | `ctest --test-dir build/vulkan` | 37 entries; 13 RTL entries skip without `aurora_sim`. Full run 36/37 in 4,025.8 s; the only failure was the stale `icd_lifetime` expectation that `STORAGE_IMAGE` be unsupported, fixed before the rerun. After the fix, host `ctest -E 'sim\|rtl'` 24/24 in 5.9 s and targeted `llvm_compiler\|icd_lifetime\|storage_images\|storage_images_rtl\|sim_backend_unit` 5/5 in 125.0 s. All 13 RTL rows pass: `demo_vecadd_sim` 24.3 s, `demo_saxpy_sim` 43.7 s, `demo_matmul_sim` 44.4 s, `sim_backend_unit` 109.5 s, `storage_images_rtl` 5.7 s (2,025 cycles), `demo_triangle_rtl` 187.8 s, `demo_cube_rtl` 532.0 s, `demo_textured_cube_rtl` 667.5 s, `assembler_rtl` 125.1 s, `cull_rtl` 214.5 s, `raster_rules_rtl` 994.5 s, `texture_sampling_sim` 3,590.5 s, `graphics_breadth_sim` 679.0 s |
| G2 shader breadth: matrices, helper functions, specialization constants | `ctest -R '^llvm_compiler$'`; `ctest -R '^sim_backend_unit$'` | RefBackend: `matrix_ops` 771 AISA words (mat4 transpose/`A*v`/`v*A`/matrix*scalar + mat3 stride-16 loads/`N*M`/`N*w`/`transpose(N)*w`/element access), all 49 output words match the scalar reference; `helper_functions` 101 words (scalar/vector/matrix helpers, nested call, loop helper; no helper definitions or allocas survive `always-inline,globaldce,sroa,mem2reg`) and `spec_const` 33 words (default values), both 32/32 values exact. RTL `sim_backend_unit`: `matrix_ops` 22,505 cycles, `helper_functions` 1,001, `spec_const` 1,001, all differentials match. `mat_transform.vert` compiles a push-constant `mat3 * vec3` through the vertex staging ABI (48-byte push block), executes 184 warp instructions for 64 RefBackend vertex records and the same 64 records on the RTL (5,097 cycles). 64-bit integer ALU deferred (no RTL support; no 64-bit multiply/shift/ordered compare) |
| G2 shader breadth: GLSL.std.450, discard/FragCoord/FrontFacing, flat varyings, OpSwitch | `ctest -R '^llvm_compiler$'`; `sim_backend_unit`; `ctest -R '^graphics_breadth_sim$'` | RefBackend: `glsl_math` 82 AISA words (clamp/min/max/sqrt/abs/floor/ceil/trunc/fract, 32/32 values), `glsl_int` 28 words (SAbs + signed clamp, 32/32), uniform `OpSwitch` 49 words (6/6 workgroups); RTL `sim_backend_unit`: `glsl_math_rtl` 1,001 cycles, `glsl_int` 1,001, `switch` 2,025; RTL graphics: discard kills the left 2,048 pixels while keeping 676 right-half pixels, `gl_FrontFacing` CCW/CW both polarities, flat integer varying red=459/green=459. `FSqrt` is RefBackend-only until the RTL FPU model implements div/sqrt |
| G6.2 raster top-left/scissor/depth | `tests/test_rasterizer_model.py`; `tests/graphics/run_assembler.py`; `raster_rules_rtl` | Model 41 tests + 60-quad/80-scissor corpus plus depth-gradient and two-block cases; assembler 23 jobs/22,403+80,574 cycles, shared-edge halves 136+120 fragments with 256/256 union, scissor 88/44/0, two-block cases word-exact; `raster_rules_rtl` full quad 2,304/2,304, subrect 256/256, bottom-right clip 256/256; triangle/cube/perspective regressions pass |


The triangle image is written to `build/triangle.ppm`; `build/triangle.png` is
a convenience conversion. These numbers are functional bring-up measurements,
not performance claims, and they are not total-system verification; the
current-stage table and its limits are in
[`14-verification-plan.md` §5](14-verification-plan.md#5-current-stage-what-is-verified-today).

## 10. ROP depth/blend bring-up (Verilator)

### 10.1 Triangle/depth regression

Command: `python3 tests/graphics/run_triangle.py --max-cycles 1000000`

- Single triangle: VS 1005 · raster 24,563 · FS 75,762 (5,832 fragments) · ROP pass.
- Two-triangle depth/blend demo: 6,382 rasterized fragments, 5,832 pass depth
  (550 rejected), all 16,384 RGB pixels and depth words match the ROP model.
- Near opaque blue triangle wins the overlap; the far alpha-128 red triangle
  is visible only outside it and blends to (128,0,0) over black.
- Outputs: `build/triangle.ppm/png`, `build/triangle_depth.ppm/png`.

SoC (RV32I CPU + GPU): `tests/soc/run_soc.sh` and
`tests/soc/run_soc.sh --triangle32`; the 32×32 path now runs FS→ROP in
hardware (392 fragments) and writes `build/soc/triangle32.png`.

### 10.2 ROP v2 (G6.4)

The standalone ROP bench (`tests/rop/`) and the system differential
(`tests/graphics/run_rop_v2.py`) are the two G6.4 gates. The unit bench
elaborates `ROP.sv`, runs 34 directed jobs plus a seeded random differential
and compares every byte of a 128 KiB memory image, plus `passed`, `fault`,
`cleared` and `clear_lines`, against `tests/test_rop_model.py`:

- colour: RGBA8 (all nine blend modes, write masks), RGB10A2 (source-alpha,
  additive, min, per-field masks, clear), sRGB8_ALPHA8 (all 256 code values,
  source-alpha, min, decode/encode round-trip), RGBA16 (source-alpha,
  reverse-subtract, byte-pair masks, line preservation);
- depth/stencil: D24 (legacy top-byte preservation), packed D24S8 (stencil
  equal/incr, fail ops, write masks, depth+stencil combined write), D32 with
  the separate u8 buffer and `GREATER`/`GEQUAL`/`EQUAL`/`NOTEQUAL`;
- clear: colour/depth/stencil, D24S8 depth-only (preserves stencil) and
  stencil-only (preserves depth), RGBA16/RGB10A2 colour, and line-offset
  bases that exercise a partially strobed first line;
- faults: bad config, out-of-range fragment and unsupported
  (stencil with D24) configurations.

The system differential stages the same kinds of cases through the host
window (registers `0x0400..0x0434` and the extended `O` script), which is the
path a driver would use; seven cases pass with colour/depth/stencil dumps
byte-identical to the model. The ROP's existing graphics rows also stay
green: `demo_triangle_rtl` (169 s, 1,352 fragments, ROP 37,845 cycles) and
`demo_cube_rtl` (427 s, 1,663 fragments, ROP 69,589 cycles, 0 colour/depth
mismatches).

**G6.8 ICD exposure.** `rop_v2_host` runs the focused `test_graphics` mode on
RefBackend: it fast-clears RGBA8, RGB10A2, sRGB8_ALPHA8 and RGBA16 colour
attachments with D24S8/D32S8 depth+stencil, then draws a styled triangle
through src-alpha blending, a stencil `INCR_SAT` pass and an R-only write
mask. `rop_v2_rtl` runs the same executable on the SimBackend and compares
every dumped colour/depth/stencil attachment byte for byte. The host
RefBackend ROP uses the same integer blend/stencil formulas as `ROP.scala`,
so the comparison is exact. The mode also asserts loud rejection of stencil
without a stencil format, unsupported blend factors, different front/back
stencil state, and sampled usage on the numeric colour formats. On the
reference host each 32x32 fast clear is 973 ROP cycles; the styled draw
rasterizes 338 fragments (vs 3,049 / raster 4,031 / fs 7,145) with ROP 14,285
cycles for the blend+stencil pass and 12,237 for the R-only write-mask pass.
All ten attachment dumps compare byte-for-byte between RefBackend and RTL.

**G6.3 early-Z.** The ROP has a depth-test-only `earlyZ` mode that reads each
fragment's depth, applies the configured compare, compacts survivors in place
and reports tested/rejected/shaded/cycle counters (`0x14e0..0x14f4`); it never
writes colour or depth, so the normal late-Z job still owns every write. The
standalone bench runs an early-Z pass followed by a normal pass and requires a
byte-identical image plus exact counters (45 directed jobs, with an optional
seeded random differential).
`tests/graphics/run_triangle.py` adds a 32x32 near then far draw (also
reachable alone with `--only earlyz`): the far draw's early-Z pass tests 450
fragments, rejects 128 occluded ones and shades 322, so the FS grid drops
from 15 to 11 workgroups and the colour/depth buffers still match the
independent late-Z ROP model exactly (59,393 total cycles). The 32x32 size
keeps this directed stage to a few minutes on the ~400–800 cycles/s -O0
Verilator model; the 128x128 base demos are unchanged. `earlyz_rtl` drives a
32x32 Vulkan near/far pair through the ICD on both backends: 450 fragments
tested, 128 rejected, 322 shaded, 352 FS invocations instead of 480, 0 byte
differences (RTL run 205 s). A draw whose fragments are all rejected still
emits one `aurora-gfx-rtl: draw` line with the early-Z counters (no FS, no
normal ROP), so the graphics CTest stage accounting sees one raster per draw,
at least one ROP and at most one FS launch. 4×/8× MSAA skips the pass with a
loud one-line fallback.

**G6.3b/G6.3c Hi-Z, stencil-aware early-Z and depth state.**  The standalone
ROP bench builds the three-level conservative pyramid (8×8 base plus 16×16 and
32×32 reductions) at the start of an eligible early-Z job. Directed jobs prove
a fully occluded 8×8 tile (`hz_tiles=1`, `hz_rejected=1`, `hz_skipped=4`,
tested/rejected/shaded `4/4/0`), an uncertain mixed tile where only the
occluded half is skipped (`4/2/2`, `hz_skipped=2`), a 32×32 L2 rejection
(`hz_l2_tiles=1`, `hz_l2_rejected=1`, `hz_skipped=4`), a 64×64 four-L2-tile
rejection (`hz_l2=4/4`, base 64 tiles, skipped 4), an L1-only rejection where
the 32×32 L2 tile stays uncertain (`hz_l1=4/1`, `hz_l2=1/0`, skipped 1) and a
mixed 32×32 boundary keeping the two survivors exactly. Stencil-aware early-Z
is tested on D24S8 and D32S8 with mixed pass/reject (`6/2/4`), all-reject
(`4/4/0`) and all-pass (`4/0/4`) patterns while asserting no depth/stencil
memory write; the late ROP over the compacted survivors reproduces the direct
late-Z image byte-for-byte. Mutating stencil ops, stencil+Hi-Z, non-monotone
compares, clear/resolve, MSAA, depth-writing Hi-Z and >128×128 pyramids fault
3 loudly. The same bench adds inclusive depth bounds (`min <= z <= max`, both
endpoints kept) and a constant bias applied once before the late depth write,
including negative-bias saturation at zero. `hiz_rtl` drives the ICD on both
backends at 32x32: a fully occluded far draw produces byte-identical colour
and no depth change (depth compared within the one-ULP fixed-point viewport
difference that predates Hi-Z) with Hi-Z tile rejections, a partially visible
far draw keeps every survivor, and the depth-bounds plus clamp/bias image/depth
dumps match the RefBackend. `AURORA_VK_HIZ=0` restores the per-fragment-only
early-Z path; `earlyz_rtl` still runs with Hi-Z enabled and remains
byte-identical. D32/D32S8 1× fragment depths are scaled once from the
rasterizer's 24-bit domain to the full 32-bit ROP domain before early-Z and the
late ROP.

**Deferred:** 4–8 pixels/cycle throughput (one fragment per iteration, one
outstanding memory request), per-sample MSAA early-Z/Hi-Z, the EQUAL/NOTEQUAL
depth early-Z and EQUAL/NOTEQUAL/NEVER Hi-Z compares, stencil-mutating early-Z
(needs shadow stencil state), slope-scaled depth bias, compression, partial
render-pass colour resolves (all-or-none per attachment; use `vkCmdResolveImage` per attachment),
dynamic-render colour resolve/stencil/combined depth-stencil attachments
(dynamic D32 depth resolve is implemented by G6.5c), second/resolve breadth
beyond the bounded G6.5c mode contract, and Vulkan blend factor/op pairs
outside the nine ROP modes. Fractional sample shading and centroid
interpolation are implemented over deterministic lowest-covered-sample rules
(lowest N covered sample ids shaded and replicated, lowest covered sample
position used as centroid; centroid/MSAA derivatives still rejected, alpha-to-
coverage not implemented).(all-or-none per attachment; use `vkCmdResolveImage` per attachment),
dynamic-render colour resolve/stencil/combined depth-stencil attachments
(dynamic D32 depth resolve is implemented by G6.5c), second/resolve breadth
beyond the bounded G6.5c mode contract, and Vulkan blend factor/op pairs
outside the nine ROP modes.



## 11. Command processor integration (Verilator)

The CP and `DrawEngine` are instantiated in `AuroraTop` and selected by the
`CP_ENABLE` BAR0 bit. When it is clear the legacy MMIO launch/raster/ROP
semantics are unchanged; when set, a ring DISPATCH or DRAW drives launches,
the rasterizer and the ROP, and the CP reports fences/IRQs/faults.

```sh
# CP unit bench: ring, descriptor decode, launch/raster/ROP sequencing
scripts/sbt.sh hw "runMain aurora.CommandProcessorGen build/rtl-cp"
tests/cp/run.sh
# G7 multi-context bench: 4 hardware rings, per-context fences/faults/reset
tests/cp/run_ctx.sh

# Full RV32I SoC integration through the ring
scripts/build_soc.sh
tests/soc/run_soc.sh --ring
tests/soc/run_soc.sh --ring-multi
tests/soc/run_soc.sh --ring --triangle32

# G4.6 UMA/DRAM shared buffer (CPU init, GPU compute, CPU readback, no copy)
tests/soc/run_soc.sh --uma
```

Measured results (Verilator, 1 CU / 2 warps / MMA off, 4 MiB SRAM + 16 MiB UMA/DRAM model):

| Test | Result |
|---|---|
| CP unit bench | `CP unit test: 0 failure(s), 131 cycles, 19 mem reqs, 8 launches, 1 raster starts, 1 ROP starts — PASS` (unchanged legacy physical context path) |
| CP multi-context bench (G7/A1a/A1c; phases 12–14 add engine classes/WAIT_OTHER/faults) | `CP context test: 0 failure(s), 1681 cycles, 4 mem writes, 139 ctx0 active, 739 ctx1 active, 4 walk lines — PASS` (G7.6b adds directed CU-fault evidence phases 10/11; phase-11 translated no-op rings now walk through `mmuMem`; A1c phases prove both-engine pending/fences, `WAIT_OTHER` in both directions, wrong-engine `0x55`/reserved `0x56`, and preempt/reset isolation) |
| A1a CP-VM directed bench | `tests/cp/run_vm.sh`: `CP VM test: 0 failure(s), 926 cycles, 10 mem writes, 49 walk lines, 5 flush-asid pulses (legacy phase=22, translated phase=89 cycles) — PASS` (legacy physical, VA!=PA DISPATCH/FENCE/TIMESTAMP, same-VA isolation, auto/explicit ASID flush, precise `0x49`/`0x4a`/`0x4b` faults, recovery). Physical context 0 adds zero translation cycles; a translated CP metadata access adds a translation FSM round trip (3 cycles on a TLB hit in the RTL) plus walk-line latency on a miss |
| A1a CP-VM full RTL | `python3 tests/run_cpvm_sim.py --sim build/obj_dir/aurora_sim` / CTest `cp_vm_rtl`: `PASS cpvm: vecadd 32/32, ctx0 req=6 hit=3 miss=3 walks=3 lines=5 flushAsid=2 fault=0x49(ctx2) tsA=0x28a tsB=0x313`; 962 total simulator cycles including script staging |
| A1a host CTest + Python suite | `ctest --test-dir build/vulkan -E 'sim|rtl' -j4`: 36/36 pass (`cts_deqp_api` skipped); targeted `ctest -R '^(aisa_encoding|llvm_compiler|icd_lifetime|sim_backend_unit|cp_vm_rtl)$'`: 5/5 pass; `PYTHONPATH=sw python3 -m unittest discover -s tests`: 499 tests, 5 skipped, OK |
| A1a regression reruns | `cp` benches (unit/context/preempt/VM), `preempt_rtl` (`savedWg=3, drain=92`), `run_gpu_mcu_sim` (84 stages, 65,298 cycles), smoke (vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066), G3 slice, l1/l1i/l2 unit benches, L2 integration, fence slice and 32-seed random memory differential all PASS |
| A1b packet-stream directed bench | `tests/cp/run_pkt.sh`: `CP packet test: 0 failure(s), 959 cycles, legacy=127 cycles, 76 packets, 110 payload dwords, 8 faults — PASS`; legacy cp_tb ring 131 cycles / 19 mem reqs (109-cycle ring alone); 7-command packet ring is 104 B / 119 cycles vs legacy 112 B / 109 cycles for identical launch/raster/ROP/fence/scratch outputs; covers multi-packet, 64-byte line crossing, ring wrap, translated VA packet ring with second-line payload fetch, mixed legacy+packet contexts, and fault codes `0x4c`/`0x4d`/`0x4e`/`0x4f`/`0x50`/`0x51`/`0x42` with header/offset/opcode evidence and clearFault/reset recovery |
| A1b packet-stream full RTL | `python3 tests/run_packet_sim.py --sim build/obj_dir/aurora_sim` / CTest `packet_ring_rtl`: `PASS packet: vecadd 32/32 (physical+translated), cap=0x10301 opcodes=0x3fe7, c0 packets=5 payloads=11, c1 vm req=7 walks=3, fault=0x4c recovered head=0x8`; 1,224 simulator cycles total including script staging; `ctest --test-dir build/vulkan -R '^(packet_ring_rtl|cp_vm_rtl|preempt_rtl)$'` 3/3 pass; Python suite 509 tests, 5 skipped, OK; MCU 84 stages / 65,298 cycles, smoke (1,018 / 6,138 / 3,066), G3 slice (`g3_dual_mem` 297 grid cycles, max_pending=2) and Chisel 13/13 benches pass |
| A2/A1c/A2b/A2c firmware queue scheduler + kernel command interface ring + time-slice/doorbell + packet producer/verified rollback (full RTL) | `python3 tests/run_gpu_mcu_sim.py --sim build/obj_dir/aurora_sim` / CTest `mcu_fw_rtl` (runner PASS, 177 stages, **940,851 cycles**, `gpu_fw.bin` 14,743 B, RV32IC `-Os` + `COMPRESSED_ISA=1`, 676-byte SRAM stack headroom after `.bss` (640-byte worst static main+IRQ chain)). A2/A1c/A2b evidence retained as above. A2c extension: firmware-built packet control job (NOP/TIMESTAMP/FENCE, header/ring evidence, timestamp and fence, CP `CP_PKT_*` counters), DISPATCH job (firmware-built 64-byte descriptor + DISPATCH/FENCE packets execute real vecadd 32/32 outputs, fence 0x602, ring head 0x20), with `A2C_PKT_*` jobs/built/dwords/last/base/tail/bytes/head/fence evidence; SHA-256 verified update (host digest accepted, pending slot B metadata/digest), reboot activation to version 0x75 with slot flags A=0x09/B=0x0b and floor 0x75, explicit rollback to A (version 0x74, floor unchanged, rollback count 1), downgrade 0x75 rejected BAD_VERSION, corrupted payload rejected BAD_HASH, tampered-pending-payload reboot rejected BAD_HASH with rollback to A and fault evidence (code 4/slot 1/source 1), no-alternate rollback rejected NO_ROLLBACK_SLOT, fresh 0x76 update accepted and control plane responsive to ping (warm MCU reset between boots; the directed script covers cold firmware reload, firmware-built DRAW and recovery reboot/activation); A2C host window `0x17a0..0x184f` disjoint. |
| A2/A1c/A2b/A2c/A2d firmware queue scheduler + kernel command interface ring + time-slice/doorbell + packet producer/verified rollback + queue persistence/completion records (historical full RTL run on A2d firmware build) | `python3 tests/run_gpu_mcu_sim.py --sim build/obj_dir/aurora_sim` / CTest `mcu_fw_rtl` | PASS (historical A2d build): **202 stages**, **1,337,984 cycles**, `gpu_fw.bin` 14,696 B, RV32IC `-Os -mrelax -msave-restore` + `COMPRESSED_ISA=1`, `.bss` end `0x3d78` / 648-byte stack headroom, SHA-256 `0053d3f0f11c206c902391aaa9f0ccfdcf14a5a5984ff57dd4cf9c9936267b5d`. On the A2e firmware build (14,579 B / SHA-256 `a6228b4a0095a3ac19fc8d72c555228f8eba3cb07d350429ebdb3ca9ff25d264`, `.bss` `0x3d04` / 764-byte headroom) the bounded `AURORA_MCU_A2D_ONLY=1` rerun passed all 25 `mcu-a2d-*` stages / 259,387 cycles; full 202-stage rerun not repeated on the bounded budget. Retains all A2/A1c/A2b/A2c evidence above and adds the 25 `mcu-a2d-*` stages: invalid completion-ring config codes/evidence, valid CQ config, real compute DISPATCH completion + DONE-queue reset + bad-ring fault + 128-WG workgroup-boundary preempt/resumed-completion records (exact 32-byte little-endian words, CQ tail/count/sequence/last-record), persisted slots across warm MCU reset (`valid=0x3c`, restored READY/VM-root/DONE/FAULT descriptors, QSTATE `0x00126500`), rearmed READY packet completion, explicit firmware `SCHED_PERSIST` and host `A2D_PERSIST_CTL` W1P wipes plus wipe reboot, cold-reload in-flight RUNNING queue restored as FAULT with `MCU_QUEUE_FAULT_RESTORE=0x60`/restore-fault evidence, and final ping. |
| A2b directed simulator script (MMIO doorbell + time-slice + graphics fallback) | `python3 tests/run_a2b_sched_sim.py --sim build/obj_dir/aurora_sim` / CTest `a2b_sched_rtl` | PASS: `quantum=1000, compute slices=3 expiries=2 slice_cycles=2754, graphics deferred=2 pixels=72/72, accepted=2 invalid=3 faults=1`; uses the simulator `MB` (mailbox) and `DB` (host doorbell MMIO) script commands, checks word-exact 32-WG + 16-WG compute outputs, 16x16 colour buffers/timestamps, and doorbell rejection last/reason fields. |
| A2c directed simulator script (firmware packet producer + verified boot/rollback) | `python3 tests/run_a2c_fw_sim.py --sim build/obj_dir/aurora_sim` / CTest `a2c_fw_rtl` | PASS: 309,001 cycles; `PASS a2c_fw: cycles=309001 firmware-built packets=2 bytes=32 cp_packets=2 rollback_count=2 floor=0x76 active_ver=0x76`; uses `S`/`MB`/`FW`/`RG`/`D` script commands and Python `hashlib.sha256` as an independent host digest; checks firmware-built ring/descriptor dumps (DISPATCH and DRAW), word-exact 4-WG compute output formula, exact 16x16 triangle colour buffer from the firmware-built DRAW packet, pending/apply/explicit rollback/downgrade/corrupt-payload/bad-boot-rollback/recovery evidence across three cold firmware reloads. |
| A2d directed simulator script (queue-state persistence + device-memory completion records) | `python3 tests/run_a2d_qpersist_sim.py --sim build/obj_dir/aurora_sim` / CTest `a2d_qpersist_rtl` | PASS: 259,629 cycles (850.01 s direct on the A2e firmware build; prior A2d build 260,205); `PASS a2d_qpersist: cycles=259629 records=6+1 restored=5 wipe_count=2 inflight_fault=0x30002`; exercises kernel-ring CQ config + invalid address/size faults, real 4-WG compute DISPATCH + 16x16 triangle DRAW, exact device-memory 32-byte completion/reset/fault/preempt records in completion order (6 records), 128-WG compute grid host-doorbell preempt/resume, warm-reset restore of READY packet/DONE/FAULT/VM-root descriptors (`valid=0x3e`, `restored=5`), 64-byte-stride post-reset packet DISPATCH completion with zero padding, firmware and host W1P wipes (`wipe_count=2`) with no restore, in-flight RUNNING queue cold-reload fault (`last_fault=0x30002`, fault aux `0x60`), and legacy mailbox/kernel-ring/A2b/A2c paths. |
| A2e directed simulator script (hardware completion-queue writer/DMA + host window/IRQ) | `python3 tests/run_a2e_hwcq_sim.py --sim build/obj_dir/aurora_sim` / CTest `a2e_hwcq_rtl` | PASS: 207,187 cycles in 677.52 s direct; `PASS a2e_hwcq: cycles=207187 records=6+1+1+1 writes=89 faults=5 aborts=1`; host-window config faults (base misalign/high/range code 1, size code 2, entry code 3; fault status `0xA8`, exact code/source/field/addr/data, IRQ status `2` + masked `io.irq` line via STATUS bit7/MCU_IRQ_STATUS bit5, W1C keeps latch); valid apply/enable; hardware-DMA completion (`STATUS=0xB3`, `IRQ_STATUS=1`, clear→`0x13`, last record 0x200, writes 8/payload cycle 72), reset, fault, preempt, resumed completion and graphics completion records (32-byte phase 1: records bit-exact, tail `0xC0`, count/seq 6, writes 48); wipe state and 32-byte restart record (`tail 0x20`, count/seq 1, writes 56); reconfig to 64-byte stride (`STATUS=0x03`, writes 72) with zero-padded record; busy-wipe abort (`ABORTS=1`, tail/count/seq 0, no commit) then clean 64-byte restart record (`COMMITS=9`, writes 89); warm MCU reset clears every HWCQ config/state/fault/IRQ register and legacy mailbox ping passes. |
| A2e bounded MCU + regression batch | `AURORA_MCU_A2D_ONLY=1 ./build/obj_dir/aurora_sim --gpu-fw build/gpu-fw/gpu_fw.bin --mcu-test --max-cycles 20000000`; `python3 tests/run_smoke_sim.py --sim build/obj_dir/aurora_sim`; `python3 tests/run_g3_sim.py --sim build/obj_dir/aurora_sim`; `PYTHONPATH=sw python3 -m unittest discover -s tests`; `ctest --test-dir build/vulkan -E 'sim|rtl' -j2`; `ctest --test-dir build/vulkan-sim --show-only=json-v1` (with `-DAURORA_SIM`) | PASS: bounded MCU 25 `mcu-a2d-*` stages / 259,387 cycles `GPU MCU TEST PASS`; default contracts smoke vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066 (1,536 words each), G3 `g3_warp_dual` 1,016 / `g3_dual_mem` 297 grid cycles / `max_pending=2` / `g3_smem_bank` 1,016 / divergence/peel 1,016 / fault code 1; Python 544 tests / 5 skipped OK (5.59 s); host CTest 53 rows 51 pass + 2 skip (7.23 s); CTest 127 rows / 72 SKIP entries (base 126/71 + new row). Default `build_sim.sh` Verilator walltime 416.725 s (66 modules, 246.367 MB sources, 284 C++ files, 2.2 GB alloc). L1D/L1I/L2 RTL files were untouched; their standalone benches were not rebuilt under the single-build rule (existing 410/306/1,064-cycle contracts remain unchanged). |
| A2c host CTest + Python suite + regression rows | `ctest --test-dir build/vulkan -E 'sim|rtl' -j2`: 43 pass + `cts_deqp_api` skip (44 tests); targeted `ctest -R '^(preempt_rtl|cp_vm_rtl|packet_ring_rtl|a1c_engines_rtl|a2b_sched_rtl)$'`: 5/5 PASS (11.41 / 3.50 / 4.93 / 46.50 / 420.37 s); `ctest -R '^a2c_fw_rtl$'`: PASS (917.48 s); smoke vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066 cycles, 1,536 words each match; G3 slice exact (`g3_warp_dual` 1,016, `g3_dual_mem` 297 grid cycles / `max_pending=2`, `g3_smem_bank` 1,016, divergence/peel/fault code 1); CP benches all PASS (unit 131, context 1,681, preempt 831, VM 926, packet 1,501 cycles); Python suite 524 tests / 5 skipped, OK; `gpu_fw.bin` 14,743 B, SHA-256 `3a1a3c0480f45c7a5a2bea6cec85dcef1cebfd3981190601e45aa7445955d6fd`. |
| A2d host CTest + Python suite + regression rows | `ctest --test-dir build/vulkan -E 'sim|rtl' -j2`: 45 pass + `cts_deqp_api` skip (46 tests); Python suite 530 tests / 5 skipped, OK; `gpu_fw.bin` 14,696 B, SHA-256 `0053d3f0f11c206c902391aaa9f0ccfdcf14a5a5984ff57dd4cf9c9936267b5d`; CP benches all PASS (unit 131 context 1,681 preempt 831 VM 926 packet 1,501 cycles); smoke vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066 and G3/fence rows PASS; A2c directed 309,001 cycles, A2b directed `slice_cycles=2754`, A1c engine 17,871 cycles; A2d directed PASS 260,205 cycles; full 202-stage `mcu_fw_rtl` run PASS 1,337,984 cycles. |
| A2b host CTest + Python suite + regression rows | `ctest --test-dir build/vulkan -E 'sim|rtl' -j4`: 41 pass + `cts_deqp_api` skip (42 tests); `ctest --test-dir build/vulkan -R '^(a1c_engines_rtl|preempt_rtl|cp_vm_rtl|packet_ring_rtl)$'`: 4/4 PASS (71.22 s); `ctest --test-dir build/vulkan -R '^a2b_sched_rtl$'`: PASS (336.48 s); smoke vecadd 1,018 / saxpy 6,138 / shared_reduce 3,066 cycles, 1,536 words each match; G3 slice `g3_warp_dual` 1,016, `g3_dual_mem` 297 grid cycles / `max_pending=2`, `g3_smem_bank` 1,016, divergence/peel/fault exact; CP benches all PASS (unit 131, context 1,681, preempt 831, VM 926, packet 1,501 cycles); Python suite 523 tests / 5 skipped, OK. |
| A1c dedicated queue engines + kernel command interface ring (directed CP + full RTL) | `tests/cp/run_ctx.sh` + `tests/cp/run.sh/run_vm.sh/run_pkt.sh/run_preempt.sh`: all PASS (`cp_tb` 131 cycles / 19 mem reqs; `cp_ctx` 1681 cycles; `cp_vm` 926 cycles; `cp_pkt` 1501 cycles, bitmap `0x3fe7`; `cp_preempt` 831 cycles `savedWg=3` drain 31). `python3 tests/run_a1c_engine_sim.py --sim build/obj_dir/aurora_sim` / CTest `a1c_engines_rtl`: PASS (50.35 s CTest; script reports `cycles=17871, triangle pixels=72/72 (both orders), vecadd 32/32, both_pending=13251, switches=10, gfx_retired=6, cmp_retired=6, savedWg=3, wrongEngine=0x55, badEngine=0x56`). Covers real triangle DRAW on graphics engine + real vecadd DISPATCH on compute engine in both submission orders, independent head/fence acks, cross-engine `WAIT_OTHER` in both directions, mid-grid compute preemption with a graphics ring pending and graphics-reset isolation of the paused compute state, wrong-engine `0x55`/reserved class `0x56`, and legacy shared-class two-ring regression. Host CTest `-E 'sim|rtl' -j4`: 39 pass + `cts_deqp_api` skip (40 tests). Python suite: 520 tests, 5 skipped, OK. |
| SoC two-context ring, fault isolation + L2-invalidate repair + reset (`--ring-multi`) | PASS, `CP RING MULTI OK`, 238,237 cycles (historical pre-A1a measurement; the SoC firmware identity maps its ring/descriptor pages, so A1a CP translation keeps the same VA path); isolation ctx0 h=0x60/f=0x33/fault=0, ctx1 h=0x40/f=0x22/fault=0x40; final ctx0 h=0x80/f=0x55, ctx1 h=0x20/f=0x44; hang 0x48 at head 0/opcode 6; G7.6b CU fault `code=6 pc=0x40008 info=0x1 opcode=1`, CU window `0x00060001`/PC `0x40008`, ctx1 h=0x20/f=0xaa/fault=0 |
| SoC MMU fetch-fault evidence (`--mmu`) | PASS, `IFETCH FAULT OK`; four negative fetch cases each report `CU_FAULT` code 3/access 3/lane 0/warp 0 with `CU_FAULT_PC = CU_FAULT_ADDR_LO = 0x40003000`; 211,097 cycles |
| SoC vecadd, MMIO path (regression) | PASS, `errors=0`, 10,697 cycles |
| SoC vecadd, ring DISPATCH + TIMESTAMP + FENCE | PASS, 12,004 cycles, `CP_IRQ_STATUS=0x5`, head==tail |
| SoC UMA/DRAM shared vecadd (`--uma`, G4.6) | PASS, `UMA OK`; CPU initialises A/B/C at `0x4000_0100/0200/0400`, GPU writes C in place, CPU reads `4*i+7`; second in-place launch reads new A and yields `4*i+107`; SRAM/DRAM alias probe distinct (`5a5a5a5a`/`a5a5a5a5`); 18,795 cycles; DRAM acc=440/wr=193 |
| SoC 32×32 triangle, MMIO path (regression) | PASS, 392 fragments / 392 pixels, 109,529 cycles |
| SoC 32×32 triangle, one ring DRAW (VS→raster→FS→ROP) | PASS, 392 fragments, 392 ROP-passed, pixel-identical, ~141k–146k cycles |

Cycle counts move with the firmware and RTL revision; the earlier 76,691 figure
was stale, and the values above are approximate same-revision measurements
(see `docs/soc.md` §8 for the exact console output of one run). The ring DRAW
is in the same range as the MMIO path because the hardware, not the CPU,
sequences the three stages. These are functional bring-up numbers, not
performance claims.
