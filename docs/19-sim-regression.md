# Aurora GPU — simulator regression (non-LLM / non-MMA)

Status: **functional regression harness for the real RTL.**  `tests/run_all_sim.sh`
builds or reuses `build/obj_dir/aurora_sim` and runs the non-LLM, non-MMA
feature set serially: the Python model/ISA suite, the AISA v1 system kernels,
the atomics/coalescer/L2/G3/MCU/CP/MMU/IOMMU/ROP/TMU unit benches, the
performance counters, and the generic Vulkan compute/graphics path (loader
demos, LLVM compiler and the RTL `SimBackend`).  The slow tier adds the RTL
triangle/cube graphics pipelines, the full generic CTest run and the RV32I SoC.
The release gate (`docs/17-release-gate.md`) treats the RTL triangle/cube,
texture differential (`tests/run_tex_sim.py`) and TMU benches (`tests/tmu/run.sh`)
as required graphics rows; the legacy tensor/LLM/MMA assets below are excluded
from its denominator.

Current batch-15 release-candidate snapshot: Python **1,264 tests / 5 skipped**
(non-legacy release-gate denominator **1,235** PASS), configured Vulkan CTest
**270 rows / 161 `SKIP_RETURN_CODE` properties**, and fresh default simulator
plus subsystem/differential evidence in
[`06-verification.md`](06-verification.md) §9.  The measured table in §5 below
retains earlier bring-up numbers as historical context; it is not a
replacement for the current-tree evidence in `docs/06`.

This document is the operational counterpart to
[`06-verification.md`](06-verification.md).  It records the exact commands,
what each step covers, the measured cycles, and what is deliberately not
covered.  LLM/MMA work (`VK_KHR_cooperative_matrix`, FP16/int8 tensor-core
lowering, the GEMV/GEMM LLM demos, the standalone MMA model and the
`AURORA_MMA_SIM=1` build) is preserved on `feature/llm-mma`; it is excluded
here and must not be added back to master.

## 1. Prerequisites

- Self-contained toolchain under `.tools/` (`scripts/bootstrap-toolchain.sh`),
  including JDK 21 + sbt, Verilator 5.032, glslang, LLVM 18 `opt`, the Vulkan
  loader/headers and the RV32I toolchain.
- The `thirdparty/picorv32` submodule populated:
  `git submodule update --init thirdparty/picorv32`.  A Git worktree does not
  populate submodules; the MCU/simulator build needs `picorv32.v`.
- Free disk and memory for one Verilator build.  `scripts/build_sim.sh` runs
  with `JOBS=2` by default and the 28 GB virtual-memory guard
  (`AURORA_VMEM_KB=28000000`); the default config is 1 CU × 2 warps, MMA-free,
  shared L2 enabled.

## 2. Commands

```sh
# Fast functional tier (default): all non-graphics simulator features.
tests/run_all_sim.sh --fast

# Strict fast run: any SKIP (missing firmware, missing Vulkan build, ...) fails.
tests/run_all_sim.sh --fast --strict

# Slow tier: 128x128 triangle + cube, full generic CTest, RV32I SoC.
tests/run_all_sim.sh --slow

# Everything, with a Markdown report (pass a .json path for JSON instead).
tests/run_all_sim.sh --fast --slow --report build/sim-regression/report.md

# Reuse an existing simulator / skip the automatic builds.
tests/run_all_sim.sh --fast --sim build/obj_dir/aurora_sim --no-build
```

The script sources `scripts/env.sh`, runs every step serially, writes each
step's log to `build/sim-regression/logs/<step>.log`, and writes the result
table to `build/sim-regression/results.tsv`.  It exits non-zero if any step
fails; `--strict` additionally rejects SKIPs.  A single step is bounded by
`STEP_TIMEOUT` (default 7200 s).  `MAX_CYCLES` (default 1000000) bounds the
graphics runs.

Individual steps can be rerun from the repository root; all runners accept
`--sim build/obj_dir/aurora_sim`:

```sh
python3 tests/run_smoke_sim.py --sim build/obj_dir/aurora_sim
python3 tests/run_atomics_sim.py
python3 tests/run_mem64_sim.py --sim build/obj_dir/aurora_sim
python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim \
    --kind mem64 --seeds 8 --instructions 80
python3 tests/run_coalesce_sim.py
python3 tests/run_l2_sim.py
python3 tests/run_g3_sim.py
python3 tests/run_gpu_mcu_sim.py
tests/cp/run.sh
tests/cp/run_ctx.sh
tests/cp/run_pkt.sh
python3 tests/run_packet_sim.py --sim build/obj_dir/aurora_sim
python3 tests/run_a1c_engine_sim.py --sim build/obj_dir/aurora_sim
python3 tests/run_a2d_qpersist_sim.py --sim build/obj_dir/aurora_sim
python3 tests/mmu/run_mmu.py
python3 tests/rop/run_rop.py
python3 tests/iommu/run_iommu.py
tests/l2/run.sh
python3 tests/atomics/run_smem.py
python3 tests/perf/run_perf_sim.py
python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim
tests/tmu/run.sh
```

## 3. Feature inventory

The table lists every simulator-visible feature and the step that exercises
it.  "Slow" means the step is only in `--slow`.

| Feature | Evidence / step |
|---|---|
| Kernel launch + control (`CONTROL`, `STATUS.done/fault`, IRQ, fence ack) | `smoke-*`, every kernel step |
| Flat image load, memory dump/save, PPM framebuffer dump (`--image`, `--save`, `--dump*`, `--dump-fb`) | `smoke-*`, `triangle-rtl`, `vulkan-*_sim` |
| Script commands `W S L LF R O D P C G FW` | `triangle-rtl`/`cube-rtl` (`L`, `LF`, `R`, `O`, `D`, `P`), `vulkan-*_sim`/`sim-backend-unit` (`L`), ROP scenario runner (`O` via the ROP unit), `C`/`G`/`FW` parsed by `sim/main.cpp` |
| vecadd, saxpy, shared reduction | `smoke-vecadd`, `smoke-saxpy`, `smoke-shared-reduce` |
| Global/shared atomics, CAS, RED | `atomics`, `smem-unit` |
| Scalar 64-bit global memory (`LDG.U64`/`STG.U64`, little-endian split/merge, predication/divergence, alignment faults, seeded random, 64-bit line coalescing) | `mem64-rtl`, `random-isa-mem64`, `coalescer` |
| SIMT lane coalescer on/off (A/B transaction counts) | `coalescer` |
| Shared L2 on/off, hit/miss/writeback/MSHR/associativity | `l2-on-off`, `l2-unit` |
| G3 per-warp scoreboard and banked shared memory | `g3-scoreboard-smem`, `g3-unit` (Chisel benches) |
| MMU data path (Sv39 leaves, permissions, TLB/PWC, faults) | `mmu-unit`; SoC page-table run in `soc-mmu` (slow) |
| CP single ring (DISPATCH/DRAW/TIMESTAMP/FENCE/fault) | `cp-unit`, `mcu` ring stages; `soc-ring` (slow) |
| CP multi-context rings (isolation, fences, reset) | `cp-context`; MCU context save/restore; `soc-ring-multi` (slow) |
| CP additive packet-stream rings (header/payload validation, wrap, VM translation, faults) | `cp-packet`; `packet-rtl` (physical + translated vecadd, fault evidence/recovery) |
| MCU firmware: boot, heartbeat, mailbox, aperture | `mcu` |
| MCU device IOMMU: PASID tables, remap, read-only, contained fault, clear | `mcu` (`mcu-iommu-*`); standalone `iommu-unit` |
| MCU-driven DISPATCH, context switch, hardware preemption, interrupt-driven mailbox | `mcu` |
| ROP: depth test, blend, write mask, fault | `rop-unit`; `triangle-rtl` |
| Rasterizer + VS/FS triangle and cube | `triangle-rtl`, `cube-rtl` (slow tier; required release rows) |
| Texture sampling (nearest/bilinear, clamp/repeat, TEX/TLD) | `tests/run_tex_sim.py` (RTL-vs-fixed-model differential); `tests/tmu/run.sh` (TextureUnit/TextureCache benches); `demo_textured_cube_rtl` CTest |
| 4x/8x MSAA | host RefBackend/ICD CTests `msaa_pipeline`/`demo_msaa` plus bounded RTL rows `mrt_msaa_rtl`, `msaa_breadth_rtl`, `earlyz_msaa_rtl` (throughput remains bounded) |
| Performance counters, workgroup trace, PC hotspots, `--perf-trace` JSON | `perf`, `g3-scoreboard-smem` |
| UART | `soc-*` (slow; `soc_tb` prints the UART stream) |
| Fault paths | MMU/IOMMU unit fault cases, MCU IOMMU fault, SoC MMU fault, ROP fault; illegal-instruction/watchdog RTL path is not a separate step (gap) |
| Generic Vulkan compute through the loader: vecadd, saxpy, plain 16x16x16 FP32 matmul (no cooperative matrix) | `vulkan-demo-vecadd`, `vulkan-demo-saxpy`, `vulkan-demo-matmul`; the same demos on RTL: `vulkan-demo-*-sim` |
| LLVM shader compiler (SPIR-V → LLVM IR → `opt` → AISA) | `llvm-compiler`, `spirv_compiler`, `spirv2aisa_cli`; the loader demos also compile through the LLVM pipeline |
| RTL `SimBackend` contract (relocation, descriptors, push constants, copy-back, loud rejection) | `sim-backend-unit`; loader sim demos |
| ICD/loader object lifetime, enumeration, negative compiler cases | `vulkan-api` |

## 4. Legacy exclusions (tensor/LLM/MMA)

The regression deliberately does **not** run or gate on:

- `tests/test_mma_model.py`, `tests/run_mma_f16_sim.py`,
  `tests/run_g5_mma_system.sh` (the release gate excludes
  `test_mma_model.py` from the required Python denominator and lists the MMA
  system row as `legacy`);
- `tests/programs/gemm_mma.s`, `coopmat_gemm_f16.s`, `coopmat_gemm_int8.s`;
- CTest `llm_extensions`, `coopmat_lowering`, `demo_llm`, `demo_coopmat`
  (the release gate excludes them from the required host CTest denominator and
  lists them as `legacy`);
- the `AURORA_MMA_SIM=1` build (`build/obj_dir_mma/aurora_sim_mma`) and the
  LLM/coopmat demos/shaders.

These assets are legacy/unmaintained per
[`21-graphics-gpu-plan.md`](21-graphics-gpu-plan.md): they must not be
advertised and do not gate the graphics scope. A legacy row is never counted
as a skip in the required release denominator.

The ordinary Vulkan compute shaders (`vecadd`, `saxpy`, the new `matmul`) and
the LLVM compiler are in scope: plain GEMM is normal Vulkan compute, not
tensor-core work.  `test_llvm_compiler`/`test_compiler` still compile the
LLM/MMA category shaders that exist on master as part of their generic
compiler coverage; the separate cooperative-matrix and LLM execution tests are
excluded.

## 5. Measured results

See `build/sim-regression/report.md` from the run for the live table.  The
checked-in numbers below were measured on the current master revision with the
default 1 CU × 2 warps, MMA-free, L2-enabled build.  Cycle counts are
functional RTL cycles, not performance claims.

| Step | Status | RTL cycles / evidence |
|---|---|---|
| python-suite (1,264 total tests incl. legacy; 1,235 non-legacy release-gate denominator, 5 skipped legacy rows) | PASS | — |
| smoke-vecadd | PASS | 1018 |
| smoke-saxpy | PASS | 7162 |
| smoke-shared-reduce | PASS | 3066 |
| atomics | PASS | 3066 |
| coalescer (9 kernels) | PASS | 1018–2042 per kernel (64-bit sameword off 2042) |
| l2-on-off (9 kernels) | PASS | `l2_bench` 78842 on / 73722 off; `l2_zero` 2042 on / 1018 off |
| g3-scoreboard-smem | PASS | 1016 per kernel |
| g3-unit (6 Chisel benches) | PASS | — |
| mcu (202 stages, A2/A1c/A2b/A2c/A2d scheduler + kernel ring + doorbell/quantum + packet producer/boot rollback + persistence/CQ records; historical full run on A2d build; A2e firmware bounded 25-stage mcu-a2d subset PASS 259387) | PASS | 1337984 |
| a2b-sched-rtl (directed script: MMIO doorbell + time-slice + graphics fallback) | PASS | slice_cycles=2754 |
| a2c-fw-rtl (directed script: firmware packet producer + SHA-256 update/rollback/reboot) | PASS | 309001 |
| a2d-qpersist-rtl (directed script: persisted queue state across reset + device-memory completion records + wipes; 259629 on A2e firmware) | PASS | 260205 |
| a2e-hwcq-rtl (directed script: hardware completion-queue writer/DMA window faults/IRQ + exact 32/64-byte records + wipe/reconfig/abort/reset) | PASS | 207187 |
| cp-unit / cp-context | PASS | 131 / 338 |
| mmu-unit | PASS | 3219 (331 requests, 165 fault cases) |
| rop-unit | PASS | 10/10 jobs |
| iommu-unit | PASS | 937 (150 requests, 88 fault cases) |
| l2-unit | PASS | 1047 (105 checks; incl. compression) |
| smem-unit | PASS | 240 request cycles (120 requests) |
| perf (vecadd + triangle) | PASS | vecadd 1016; triangle 219714/240916 grid cycles |
| vulkan-api (6 CTests) | PASS | — |
| llvm-compiler | PASS | — |
| vulkan-demo-vecadd / saxpy / matmul (RefBackend) | PASS | — |
| vulkan-demo-vecadd-sim / saxpy-sim / matmul-sim | PASS | 10217 / 23529 / 23529 |
| sim-backend-unit | PASS | — |
| triangle-rtl (slow) | PASS | 460630 grid cycles (single+depth; validated inside `perf`) |
| cube-rtl (slow) | PASS | 951223 |
| soc-vecadd / soc-mmu | PASS | 10697 / 185871 |
| soc-ring / soc-ring-multi | PASS | 11999 / 20075 |
| soc-triangle32 | PASS | 104722 (392 fragments/pixels) |
| vulkan-ctest-full (slow) | SKIP | not run (time); generic CTests are in the fast tier, RTL graphics in triangle/cube |

The fast run took 3565 s wall time on the development host (simulator build
excluded; it was built once beforehand, 209 s Verilator wall time).  The
triangle/cube/SoC rows were measured with the same binary in a separate slow
run; `triangle-rtl` is covered by the `perf` step, which invokes the full
`tests/graphics/run_triangle.py` (single and depth demos) and validates the
pixels/ROP through that runner's checks.

## 5.1 Structured coverage/regression matrix (batch 14 G5)

`scripts/coverage_matrix.py` is an offline inventory/reporting tool (not
structural code coverage).  It discovers Python `def test_*` methods and
`sw/vulkan/CMakeLists.txt` CTest names, matches them against explicit
per-feature module/CTest/script selectors, classifies names into
positive/negative/combo counts, and prints explicit per-feature gaps.

Current checked-in report: **14 features, 1,074 matched test entries** (689
positive, 224 negative, 161 combo), **20 explicit gaps**, `missing_selectors=0`,
`matrix_digest=39dd98842d662a24…`.  It covers the G1–G5 batch slices plus ISA,
memory/L1/L2/controller, MMU/IOMMU/ATS, coherence/atomics/ordering,
CP/DMA/MCU/driver, ROP/MSAA, TMU/texture/ASTC, Vulkan host/RTL rows.  The
report honestly records missing category combinations (for example the RTL
SimBackend entry has no name-matched negative/combo tests in this inventory)
and opt-in/heavy/external gaps.

```sh
python3 scripts/coverage_matrix.py --check
python3 scripts/coverage_matrix.py --check --json-out build/coverage-matrix.json
PYTHONPATH=sw:tests python3 -m unittest -v tests.test_coverage_matrix
```

The release gate includes this as `coverage-matrix` (V0/V5).  Counts are
transparent name-derived inventory labels, not line/branch/toggle coverage;
no coverage-instrumented rebuild is claimed.

## 6. Known gaps

- **AISA fault injection is not a dedicated RTL step.**  The MMU/IOMMU and ROP
  fault cases are covered; illegal instruction, misaligned access, barrier
  deadlock and watchdog faults are only exercised by the emulator/models.
- **Trace/waveforms and coverage are off.**  `--trace` is parsed but not wired
  (`VM_TRACE=0`), and Verilator coverage is disabled (`VM_COVERAGE=0`).
- **Random ISA differential RTL-vs-emulator does not exist**; the regression
  uses directed kernels plus the unit-level random differentials in the MMU,
  IOMMU and ROP runners.
- **The 4-warp RTL config is not simulated here.**  The default model is
  1 CU × 2 warps; `matmul_f32.s` (128 threads) is emulator-only until a 4-warp
  build is regressed.
- **SoC coverage is slow-tier only** and uses the fixed bare-metal firmware;
  UART is observed through `soc_tb`, not a standalone device test.
- **Vulkan graphics on RTL is still maturing.** Triangle/cube and TEX/TLD run
  at the documented 64×64/128×128 subset, and texture sampling plus the
  TextureUnit/TextureCache benches are in scope. RTL MSAA, mipmaps/LOD,
  geometry/tessellation and ray tracing are not implemented; 4× MSAA is a host
  RefBackend/ICD CTest today.
- **The combined `--slow` CTest invocation was not run end-to-end** in this
  environment.  Its generic CTests already ran in the fast tier, the RTL
  triangle/cube graphics ran as separate slow steps, and so did the five SoC
  modes; only the duplicated `vulkan-ctest-full` umbrella step is marked SKIP
  in the report.
- **No CI.**  The script is the CI entry point when one is added.
