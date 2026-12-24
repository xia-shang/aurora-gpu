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
as required graphics rows; the legacy accelerator assets below are excluded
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
covered.  Legacy accelerator work (`VK_KHR_cooperative_matrix`, FP16/int8
accelerator lowering, the legacy accelerator model/demo assets and the
`AURORA_MMA_SIM=1` build) is preserved on `feature/llm-mma`; it is excluded here
and must not be added back to master.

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
| 4x MSAA | host RefBackend/ICD CTests `msaa_pipeline` and `demo_msaa`; RTL MSAA breadth is covered by bounded batching rows in `docs/06` §9, not by this default regression script |
| Performance counters, workgroup trace, PC hotspots, `--perf-trace` JSON | `perf`, `g3-scoreboard-smem` |
| UART | `soc-*` (slow; `soc_tb` prints the UART stream) |
| Fault paths | MMU/IOMMU unit fault cases, MCU IOMMU fault, SoC MMU fault, ROP fault; illegal-instruction/watchdog RTL path is not a separate step (gap) |
| Generic Vulkan compute through the loader: vecadd, saxpy, plain 16x16x16 FP32 matmul (no cooperative matrix) | `vulkan-demo-vecadd`, `vulkan-demo-saxpy`, `vulkan-demo-matmul`; the same demos on RTL: `vulkan-demo-*-sim` |
| LLVM shader compiler (SPIR-V → LLVM IR → `opt` → AISA) | `llvm-compiler`, `spirv_compiler`, `spirv2aisa_cli`; the loader demos also compile through the LLVM pipeline |
| RTL `SimBackend` contract (relocation, descriptors, push constants, copy-back, loud rejection) | `sim-backend-unit`; loader sim demos |
| ICD/loader object lifetime, enumeration, negative compiler cases | `vulkan-api` |

## 4. Legacy exclusions (accelerator-only assets)

The regression deliberately does **not** run or gate on:

- `tests/test_mma_model.py`, `tests/run_mma_f16_sim.py`,
  `tests/run_g5_mma_system.sh` (the release gate excludes
  `test_mma_model.py` from the required Python denominator and lists the
  accelerator-only system row as `legacy`);
- the legacy accelerator program/shaders named in `docs/21-graphics-gpu-plan.md`;
- CTest `llm_extensions`, `coopmat_lowering`, `demo_llm`, `demo_coopmat`
  (the release gate excludes them from the required host CTest denominator and
  lists them as `legacy`);
- the `AURORA_MMA_SIM=1` build (`build/obj_dir_mma/aurora_sim_mma`) and the
  legacy accelerator demos/shaders.

These assets are legacy/unmaintained per
[`21-graphics-gpu-plan.md`](21-graphics-gpu-plan.md): they must not be
advertised and do not gate the graphics scope. A legacy row is never counted
as a skip in the required release denominator.

The ordinary Vulkan compute shaders (`vecadd`, `saxpy`, the new `matmul`) and
the LLVM compiler are in scope: plain GEMM is normal Vulkan compute, not
accelerator-only work.  `test_llvm_compiler`/`test_compiler` still compile the
legacy-category shaders that exist on master as part of their generic compiler
coverage; the separate cooperative-matrix and legacy execution tests are
excluded.

## 5. Measured results (Batch-15 RC2, merged base `d4abc1e`)

The authoritative Batch-15 RC2 run table, exact pass/skip/failure counts,
failure triage and owned files are in
[`06-verification.md`](06-verification.md) §13. The merged base is master
`bb11b05` merged into `feature/rcverify` at `d4abc1e`; it contains Batch-14
RTL/ICD changes beyond the pre-merge base `632fc00`. A fresh default build on
the merged base remained queued behind the shared build lock
(`/tmp/opencode/aurora-build.lock`) and was not completed, so pre-merge fresh
default-build rows below are explicitly labelled **pre-merge baseline** and are
not claimed as merged-RTL fresh evidence. Cycle counts are functional RTL
cycles, not performance claims.

| Step | Status | RTL cycles / evidence |
|---|---|---|
| python-suite (merged) | PASS | **1,252 tests / 5 skipped OK** (non-legacy release-gate **1,223 / 0 skipped OK**; `/tmp/opencode/rc_base_discover_v2.log`, `/tmp/opencode/rcverify_gate_merge/logs/01-python-suite.log`) |
| driver-ioctl unit (merged) | PASS | 824 mock/transport checks (`make -C sw/driver test-unit`; `/tmp/opencode/rcverify_driver_unit_v2.log`) |
| litmus-emulator (merged) | PASS | 54 variants, only permitted outcomes (`/tmp/opencode/rcverify_litmus_v2.log`) |
| astc-differential (merged) | PASS | 10,955 cases, 0 mismatches (4,058 valid / 6,897 rejected; `/tmp/opencode/rcverify_astc_diff_v2.log`) |
| scope + release-manifest tests (merged) | PASS | `test_scope_docs` + `tests.test_release_manifest` 16/16 OK; release manifest suite 15/15 OK |
| Vulkan configure/build (merged) | PASS | 270 CTest rows / 161 `SKIP_RETURN_CODE` properties; `VULKAN_BUILD_EXIT=0` (`/tmp/opencode/rcverify_ctest_list_v2.json`, `/tmp/opencode/rcverify_vulkan_build_v2.log`) |
| Vulkan fast host CTest (merged) | **FAIL triage** | 79 rows = **76 PASS + 1 SKIP + 2 FAIL** in 13.28 s (`cts_deqp_api` SKIP; `msaa_breadth_host` return-code expectation and `copy_commands2_negative_host` stale 3D BC1 expectation triaged in `docs/06` §13) |
| Vulkan config CTests (merged) | NOT RERUN | 7 rows invoke `scripts/sbt.sh`/shared lock; pre-merge baseline was 7/7 PASS in 329.86 s (`/tmp/opencode/rcverify_host_config_ctest.log`) |
| smoke-vecadd / saxpy / shared-reduce | PASS (pre-merge baseline) | 1,018 / 6,138 / 3,066 cycles, 1,536 words each match emulator (`/tmp/opencode/rc2_smoke.log`) |
| atomics | PASS (pre-merge baseline) | `atomic_sum` 3,066 cycles, 1,344/1,344 words match emulator (`/tmp/opencode/rc2_atomics.log`) |
| coalescer | PASS (pre-merge baseline) | 10 kernels byte-identical on/off (1,018 cycles each; 64-bit same-word and 128-bit off 2,042 cycles) in 190 s |
| g3-scoreboard-smem | PASS (pre-merge baseline) | g3_warp_dual 1,016 / g3_dual_mem **297 grid cycles / `max_pending=2`** / g3_smem_bank 1,016 / divergence+peel 1,016 / fault code 1 (`/tmp/opencode/rc2_g3.log`) |
| l1-unit / l1i-unit / l2-unit | PASS (pre-merge baseline) | 410 cycles / 306 cycles / 1,064 cycles (unchanged-source prebuilt binaries; `/tmp/opencode/rc1_*_prebuilt.log`) |
| fence (default) | PASS (pre-merge baseline) | litmus MP/SB fence 2,040/2,040 cycles; G43 MP/CTA 3,064/3,064 cycles; legal/illegal raw fence words and default class-7 scoped code-1 rejection PASS (`/tmp/opencode/rc2_fence.log`) |
| random-isa-int (1 seed × 20 instructions) | PASS (pre-merge baseline) | 9,938 RTL cycles, 2,048 words match emulator; bounded smaller run, full 4×100 not rerun |
| targeted RTL CTests | PASS 12/12 (pre-merge baseline) | 468.90 s total: `demo_vecadd_sim`, `demo_saxpy_sim`, `demo_matmul_sim`, `atspr_rtl`, `g72_iso_rtl`, `cq_sg_rtl`, `preempt_gfx_rtl`, `l2x_mmio_rtl`, `memhint_mmio_rtl`, `l2_policy_mmio_rtl`, `memfabric_probe_rtl`, `texture_l0i_window_rtl` (`/tmp/opencode/rc2_rtl_ctest.log`) |
| SoC fresh build + selected rows | **NOT COMPLETED** | merged fresh default/SoC builds blocked by shared-lock queue; pre-merge SoC build was interrupted on merge; no merged-base SoC evidence claimed |
| dEQP-VK CTS subset (merged) | SKIP external-blocked | exit 77, `DEQP_VK_BIN` absent, `conformance_claim=false`, 43 tracked cases (`/tmp/opencode/rcverify_cts_v2.log`) |
| FPGA/emulation trial (merged) | SKIP external-blocked | exit 77, no synthesis toolchain/board, 82-file static audit only, 6 gaps (`/tmp/opencode/rcverify_fpga_v2.log`) |

## 6. Known gaps

- **Merged-base fresh default build/SoC blocker:** no merged-RTL fresh
  default simulator or SoC build was completed because the shared build lock
  queue was saturated by parallel batch-15 jobs (each holder ~20+ min).
  Pre-merge baseline results are labelled above; `docs/07` also records this
  post-merge fresh-build gap. Fresh merged default ABI/Verilator/block metrics
  and merged-base default contracts remain open evidence.
- **Two merged-base host test failures:** `msaa_breadth_host` expects
  `VK_ERROR_FEATURE_NOT_PRESENT` while merged ICD returns
  `VK_ERROR_FORMAT_NOT_SUPPORTED` for a loudly rejected RGBA16F MSAA colour
  attachment; `copy_commands2_negative_host` still expects 3D BC1 creation
  rejected although merged Batch-14 X1 intentionally accepts BC1..BC5 3D
  2D-slice volumes. Neither is a default-contract regression; both are open
  triage items for the hardening task (`docs/06` §13).
- **Long RTL CTest rows and full matrix were not rerun on the merged base.**
  The configured matrix is 270 rows / 161 `SKIP_RETURN_CODE` properties; the
  merged RC run executed the fast host subset (76 PASS + 1 SKIP + 2 triaged
  FAIL), while config rows, long standalone unit rows, long full-ICD
  graphics/texture/SoC rows, and merged targeted RTL rows remain documented
  gaps.
- **Heavy standalone unit/config rebuilds:** the long sbt/Verilator unit rows
  are covered by checked-in slice evidence; merged driver unit passed via
  `make -C sw/driver test-unit` (824 checks).
- **SoC matrix:** full 14-row SoC matrix was not rerun on the merged base, and
  the SoC memory model remains flat 4 MiB SRAM + 16 MiB UMA/DRAM with
  maintenance-based coherence; no 24 h hardware/board soak or FPGA evidence.
- **AISA fault injection is not a dedicated RTL step.** MMU/IOMMU/ROP and
  scripted SoC fault rows cover the documented fault codes; illegal
  instruction, misaligned access, barrier deadlock and watchdog faults remain
  emulator/model-level or bounded scripted rows.
- **Trace/waveforms and coverage are off.** `--trace` is parsed but not wired
  (`VM_TRACE=0`), and Verilator coverage is disabled (`VM_COVERAGE=0`).
- **Random ISA differential is bounded.** `tests/random_isa/run_random_isa.py`
  covers integer ALU/SETP/MISC, finite FP32, 32/64-bit and bounded 128-bit
  memory, and 64-bit immediate/divergence paths; unaligned/sub-word, wider
  atomics, shared/constant/local, cache operators, MMU, coalescing/miss stress,
  control/fault/coverage corpora remain open.
- **4-warp/default-profile scope.** The default build is 1 CU × 2 warps with
  legacy RF pass-through; 4-scheduler/RF/wave64 profiles are opt-in and bounded
  as recorded in `docs/06` §9 (no timing/area/FPGA claim).
- **RTL graphics is bounded.** Triangle/cube, textured/TEX/TLD, MSAA/early-Z/
  Hi-Z, render passes/subpasses, bounded ROP and formatted texture rows are
  implemented and tested; full geometry/tessellation/ray tracing, production
  4–8 px/cycle throughput and full compressed-texture breadth remain deferred.
- **Vulkan CTS is external-blocked.** The tracked harness (43 cases) returns
  SKIP exit 77 without an operator-pinned `DEQP_VK_BIN`; no conformance claim
  exists. The full CTest matrix is not a CTS result.
- **No CI.** `tests/run_all_sim.sh` remains the local CI entry point; there is
  no hosted CI pipeline yet.
