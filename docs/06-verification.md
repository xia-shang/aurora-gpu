# Aurora GPU — Verification
Status: **partial verification of the bring-up baseline.** The Python suite is
green (421 tests, 5 skipped); the Verilator harness runs
compute kernels, the full triangle pipeline, the cube, the CP ring and the SoC;
the Vulkan suite has 29 CTest entries (5 skip
without `aurora_sim`), including `vecadd`/`saxpy` compute dispatches on the
Verilator RTL model (`AURORA_VK_BACKEND=sim`); `libaurora` passes 415 mock checks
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
| Python unit/ISA tests | 421, all passing (5 skipped) | Grow with every instruction |
| ISA differential | Emulator vs independent Python model | Emulator vs RTL |
| Module testbenches | `SharedMem` atomics (`tests/atomics/`), MMU (`tests/mmu/`), ROP v2 (`tests/rop/`, G6.4 formats/blends/stencil/clear), CP (`tests/cp/`), TMU + texture cache (`tests/tmu/`, G6.6b/c), G3 scheduler/scoreboard/bank-probe Chisel benches (`scripts/sbt.sh hw test`); rasterizer/ROP Python reference models | ALU/FPU/LSU/other cache benches |
| System tests | vecadd, saxpy, shared reduction, atomics, lane coalescer, triangle/cube (VS→raster→FS→ROP), ROP v2 host-register differential (`tests/graphics/run_rop_v2.py`), CP ring, SoC MMU/CPU+GPU, perf counters, G3 two-warp scoreboard, shared-bank and RTL divergence/reconvergence kernels, G3.3b subgroup/warp + exit-code kernels | Wider ISA differential |
| Driver tests | libaurora mock 415 checks + Verilator vecadd | ioctl + SoC/UMA backend |
| Vulkan tests | 29 CTest entries (5 skip without `aurora_sim`) | CTS subset |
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
   shared-memory bank probe (`scripts/sbt.sh hw test`). Chisel `assert`s plus
   benches for `ALU`, `FPU`, `L1D` and `MemArbiter` remain target (the shared
   `L2` gained a standalone bench in G4.2: `tests/l2/`; G4.2b adds 32-byte
   sector writeback and SECDED correct/uncorrectable injection; the G6.6b/c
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
PYTHONPATH=sw python3 -m unittest discover -s tests        # 391 tests (5 skipped)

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

# G3 first slice: two-warp scoreboard, shared-memory bank-conflict and
# divergence/reconvergence (mask stack BSSY/BSYNC/PBREAK) counters
python3 tests/run_g3_sim.py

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

# GPU firmware processor: RV32I boot + heartbeat/mailbox + aperture + MCU-driven
# CP ring (doorbell, TIMESTAMP, FENCE, head writeback) + preemption/context
# save/restore + a firmware-built DISPATCH of a real vecadd kernel + the
# interrupt-driven mailbox handler. The runner asserts every stage.
scripts/build_gpu_fw.sh
./build/obj_dir/aurora_sim --gpu-fw build/gpu-fw/gpu_fw.bin --mcu-test
python3 tests/run_gpu_mcu_sim.py
PYTHONPATH=sw python3 -m unittest tests.test_gpu_mcu
```

The RTL `--mcu-test` is the end-to-end reference: PicoRV32 executes the RV32I
firmware from its private SRAM, the firmware drives the real CP over the MCU
shadow, and the test poll-checks the host-visible MCU/CP registers and the
backing-store timestamp words. The gem5 overlay models the MCU window
functionally but does not execute RV32I or the aperture DMA path; it is not a
cycle-accurate substitute for this test.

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

## 5. Rasterizer coverage rules (target, M3)
- Edge functions in fixed point (1/256 subpixel) at pixel centers, inside the
  bounding box, in 2×2 quads.
- Top-left fill rule: a sample on an edge is inside iff it is top or left. For
  edge `(dx,dy)`, top-left iff `dy > 0 || (dy == 0 && dx < 0)`
  (sign-adjusted for winding).
- Shared edges are owned by exactly one triangle: rasterize two adjacent
  triangles and assert `coverage(T1) + coverage(T2)` equals the union once,
  with no double shading.
- Degenerate, zero-area, and off-screen triangles produce zero fragments and
  no faults; compare pixel-exact against a scalar reference rasterizer for a
  random corpus including near-edge samples.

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
| shared reduction + barrier | `aurora_sim --image build/shared_reduce.img --grid 1 --block 32` | 496 at 0x2000 |
| atomics (`ATOM`/`ATOMS`/`RED`/CAS) | `python3 tests/run_atomics_sim.py` | 3,068 RTL cycles; 1,344/1,344 words match the emulator; ATOM.ADD old values 0..31, CAS success/failure, RED counter 37, shared ATOMS old values 0..31 |
| lane coalescer (7 kernels) | `python3 tests/run_coalesce_sim.py` | coalesced vs serialised on one build: contiguous 64 → 4 L1 requests and 36 → 6 memory transactions; strided/1-2-byte kernels identical; all dumps byte-identical to each other and the emulator |
| `SharedMem` atomic unit TB | `python3 tests/atomics/run_smem.py` | 120/120 requests match the Python model (all eight selectors, 32-lane ADD, signed MIN/MAX, CAS) |
| G3 scheduler/scoreboard/bank unit benches | `scripts/sbt.sh hw test` | 6/6 pass: RR rotation and sparse masks, GTO oldest-warp pick, scoreboard per-warp blocking/complete/flush, bank probe conflict-free/2-way/32-way/broadcast/64-bit, banked `SharedMem` round-trip |
| G3 two-warp scoreboard + bank-conflict RTL | `python3 tests/run_g3_sim.py` | `g3_warp_dual` (block 64, 2 warps) 1,016 cycles: C[i]=2i+3, 4 dispatch / 4 complete, max_pending 1, 180 pending warp-cycles, 47 eligible vs 31 grants; `g3_smem_bank` 1,016 cycles: data matches the emulator, 6 warp accesses / 192 lane-word accesses / 70 bank cycles / 64 conflict cycles |
| G3.3 divergence/reconvergence RTL | `python3 tests/run_g3_sim.py` | `g3_divergence` 1,016 cycles: nested data-dependent if/else + per-lane `PBREAK` loop, every lane value and both reconverged `%lanemask` words match the emulator; `g3_divergence_peel` 1,016 cycles: ten pending continuations in one region drain LIFO and reconverge; `g3_divergence_fault` faults with ISA code 1 as the emulator does |
| G3.3b subgroup/warp ops + per-lane EXIT codes | `python3 tests/run_g3_subgroup_sim.py` | `g3_subgroup` 2,040 cycles: full 32-lane mask, a divergent even/odd path mask and a post-`KILL` 16-lane mask; every word matches the emulator (`BALLOT.SYNC` 0xffff/0x00ff, `MATCH.ANY` 0xffff0000/0x000f..0xf000, `REDUX.ADD` 496/120/376, signed `MIN` -20/-8, `MAX` 11/7, `AND` 0, `OR` 31/15, `XOR` 0); `g3_exitcode` 1,016 cycles: lanes 0..15 exit with codes 1..16, running lanes read `%exitcode`=0 and the dump matches the emulator; an undefined `REDUX` selector, a split-warp `BALLOT.SYNC` and ten raw reserved-field/operand vectors all fault with code 1 |
| G4.3 RTL fence increment | `python3 tests/run_fence_sim.py` | PASS: MP `(0,1)` and SB `(1,1)` are permitted, forbidden outcomes rejected; MP/SB 2,040 cycles (MP L2 flush 269, SB 9), directed producer/consumer 3,064 cycles with `smsp__membar_gpu_ops=3`, wait=532, L2 flush=532; legal raw `RELAXED.CTA`/`REL.SYS` words execute and scope 3 / reserved `imm18`/`typ`/`sat`/`abs` fields fault with code 1 against the reference. The fence now owns the memory FSM (`memIsFence`) and advances the PC at start; the previous post-fence skip was a PC-handoff/re-fetch race. |
| Random int ISA differential (ALU/SETP/MISC) | `python3 tests/random_isa/run_random_isa.py --seeds 64 --instructions 300` | PASS: seeds 0..63 × 300 random body instructions, every GPR/predicate dump word matches the emulator; RTL execution count equals the assembled instruction count; max 12,551 RTL cycles |
| Random FP32 differential (finite normals) | `python3 tests/random_isa/run_random_isa.py --seeds 32 --instructions 200 --kind fp` | PASS: seeds 0..31 × 200 FADD/FSUB/FMUL/FMIN/FMAX/FSETP instructions, every GPR/predicate word matches the emulator; max 12,031 RTL cycles. The first FP run found and fixed real FPU bugs (FMIN/FMAX signed zero, FADD zero sign, FP32Mul subnormal normalization and overflow) |
| Random memory differential (G8.2c, 32-bit LDG/STG) | `python3 tests/random_isa/run_random_isa.py --seeds 32 --instructions 200 --kind mem` | PASS: seeds 0..31 × 200 seeded `LDG`/`STG` `.U32`/`.S32` instructions (aligned word offsets, optional predication, load→ALU/store reuse) over an initialized 8 KiB window; every GPR/predicate word and all 2,048 data words match the emulator; RTL execution count equals the assembled count; max 42,515 RTL cycles. Deferred: 64/128-bit, unaligned/byte/half-word, atomics, shared/constant/local, cache operators, MMU, coalescing/miss stress, control flow and faults |
| FPU/MmuPortArbiter unit benches | `scripts/sbt.sh hw "testOnly aurora.FPUSpec aurora.MmuArbiterSpec"` | 5/5 pass: FMIN/FMAX signed-zero rules, FADD/FSUB zero sign, FMUL subnormal/normal/overflow, and the single-outstanding arbiter's owner routing, backpressure and round-robin |
| G6.6b TMU/texture-cache unit benches | `tests/tmu/run.sh` | sampling: 441 cycles, 26 memory line reads, 61 texel fetches, 57 cache hits / 26 misses, 17 checks pass (nearest/bilinear, clamp/repeat, TLD, invalid descriptor, hit/invalidate); cache: 91 cycles, 12 requests, 1 same-line merge, 4 MSHR-full cycles, 2 evictions, 12 checks pass |
| G6.6b raw TEX/TLD differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` | five positive cases (nearest clamp/repeat, bilinear clamp/repeat, TLD) match the fixed-point emulator word-for-word; TLD OOB, invalid descriptor and non-uniform `rb` fault with codes 3/1/1; 13,264 counted cycles, 0 mismatched words |
| G6.6c TMU mip/trilinear/sRGB benches | `tests/tmu/run.sh` | sampling: 1,092 cycles, 68 memory line reads, 189 texel fetches, 7 TXL / 3 TLD, 5 bilinear + 8 trilinear lanes, 6 faults, 175 cache hits / 68 misses; new checks cover TXL nearest-mip selection at 4 LODs, trilinear weights, a strided ladder, descriptor LOD bias (positive and clamped negative), sRGB nearest/bilinear/TLD decode, four loud descriptor rejections and cache hits across mips. Backward-compatible LOD-0 subset unchanged (441-cycle pre-G6.6c run still passes). Cache bench unchanged: 91 cycles, 12 requests, 1 merge, 4 MSHR-full, 2 evictions |
| G6.6c raw TEX/TXL mip differential | `python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim` | `tex_mip.s` executes TEX + TXL per lane over an 8x8/4x4/2x2/1x1 ladder: six positive cases (nearest mip, trilinear, strided ladder, descriptor bias, sRGB nearest, sRGB trilinear) match the fixed-point emulator word-for-word; four negative descriptors (integer format, mip count >13, reserved flags, unaligned stride) fault with code 1; the Python/C++/RTL sRGB ROM copies are checked identical. 31,636 counted cycles (2,042 per single-mip positive case, 3,066 for each trilinear case, 1,018 per fault), 0 mismatched words |
| G6.6c Vulkan mip/sRGB (host RefBackend) | `ctest -R '^texture_sampling$'` | PASS in 0.4 s: the existing nearest/linear/REPEAT/clamp/fetch cases still match exactly, plus two new ICD cases — `mips: LOD bias 1 selects mip 1` and `sRGB mip decode: bias 2 selects mip 2` — render 4096/4096 pixels at the expected decoded colour, and sRGB render-target / oversized mip creation are rejected loudly. The same two cases also pass on `AURORA_VK_BACKEND=sim` (`AURORA_VK_TEXTURE_ONLY=mips`, `AURORA_SIM_TIMEOUT_MS=900000`): 4096/4096 pixels each at the expected colours, with shade 184,297 / raster 33,779 / ROP 109,545 cycles per 64x64 draw |
| G3 4-warp elaboration | `AURORA_WARPS=4 scripts/sbt.sh hw "runMain aurora.Generator build/rtl4"` | 1 CU x 4 warps elaborates (421 s); the scheduler/scoreboard unit benches already run at 4 warps. Not simulation-regressed at 4 warps. |
| G5 MMA-enabled system differential (opt-in) | `AURORA_MMA_SIM=1 JOBS=1 scripts/build_sim.sh`; `tests/run_g5_mma_system.sh` | PASS: `smem_wide` + four fault cases unchanged; `gemm_mma_f16` 5,112 cycles / 40 issued / 2 MMA, `gemm_mma` INT8 3,064 / 53 / 2, `coopmat_gemm_f16` 7,160 / 144 / 2, `coopmat_gemm_int8` 7,160 / 143 / 2; every 0x1000..0x25ff dump matches the emulator word-for-word. Build: 4.25 min elaboration + 18 min Verilator, 9.6 GiB peak RSS, 121 MB SV, 372 C++ files, 29.8 MB binary. |
| G5 MMA-enabled system build on the default config | `scripts/build_sim.sh` | Unchanged: MMA-free `build/obj_dir/aurora_sim`; the G5 differential SKIPs when `build/obj_dir_mma/aurora_sim_mma` is absent |
| triangle pipeline, 128×128 | `python3 tests/graphics/run_triangle.py --max-cycles 1000000` | PASS: VS 1,001 · raster 52,211 (6,382 frags) · FS 240,626 · ROP 239,573; 5,832 passed the depth test (550 rejected), all 16,384 colour pixels and depth words match the model |
| cube pipeline, 128×128 | `python3 tests/graphics/run_cube.py --max-cycles 2000000` | PASS: VS 1,001 · raster 111,603 (13,300 frags) · FS 499,698 · ROP 352,213; all 16,384 pixels match, 6,650 covered, no hidden-face colour wins |
| G6.4 ROP v2 unit TB | `python3 tests/rop/run_rop.py` | PASS: 34/34 directed jobs and 500/500 seeded random trials match the model; 6,423 ROP cycles for the directed suite (322 fragment-path fragments in 5,183 cycles ≈ 16.1 cycles/fragment; 1,978 clear target-pixels in 1,240 cycles ≈ 1.6 px/cycle; RGBA8/RGB10A2/sRGB8A8/RGBA16, 9 blends, write masks, D24/D24S8/D32, stencil funcs/ops/masks, colour/depth/stencil fast clear) |
| G6.4 ROP v2 system differential | `python3 tests/graphics/run_rop_v2.py` | PASS 7/7: host-window (0x0400) formats/blends/stencil/clear through `AuroraTop`; colour, depth and stencil dumps byte-identical to the model; the 40×30 RGB8+D32+stencil clear reports 1,200 pixels and 169 line writes |
| G6.4 SoC triangle | `tests/soc/run_soc.sh --triangle32` | PASS: 392 raster fragments, ROP passed 392, `TRIANGLE OK`, 32×32 PNG written |
| G6.4 graphics CTest rows | `ctest --test-dir build/vulkan -R 'graphics_pipeline\|msaa_pipeline\|demo_triangle_rtl\|demo_cube_rtl'` | 4/4 pass in 596 s: `demo_triangle_rtl` 169 s (1,352/1,352 fragments, ROP 37,845 cycles, pixel-exact), `demo_cube_rtl` 427 s (1,663/1,663 fragments, ROP 69,589 cycles on the first pass, 0 colour and 0 depth mismatches), `graphics_pipeline`/`msaa_pipeline` 0.1 s each |
| perf: vecadd counters | `aurora_sim ... --perf --perf-trace` | 208 grid cycles, 205 SM-active, 16 issued; 65.9% long-scoreboard, 18.5% icache; 4 L1D reads (0% hit), 6 L1D→mem (384 B), top port 8 req / 384 B read + 128 B write; scoreboard 135 pending warp-cycles, 16 eligible/16 grants, 0 bank conflicts |
| perf: triangle trace | `run_triangle.py --perf-trace ...` | 184 workgroups in 2 kernels (VS 563 cycles, FS 142,876), 30,148-cycle raster/host gap, 173,587-cycle GPU window; 83.5% long-scoreboard; L1D 67.1% hit |
| perf: analyzer/tests | `python3 tests/perf/run_perf_sim.py`, `tests/test_perf.py` | end-to-end PASS, 12 analyzer unit tests; 348-test Python suite green |
| SoC MMU (Sv39) regression | `scripts/build_soc.sh`; `build/soc_obj/aurora_soc_sim --mmu` | PASS: vecadd through real page tables, `VECADD OK`, injected fault `0x03000201` reported, `ptes_ok=1`, 70,826 cycles |
| G6.6b/c Vulkan RTL texture | `ctest -R '^texture_sampling_sim$'`; `demo_textured_cube_rtl`; `texture_sampling` | `texture_sampling_sim` PASS in 3,441 s: all 4096/4096 pixels match for nearest, linear, REPEAT, clamp-wrap and texelFetch; `demo_textured_cube_rtl` PASS in 678 s: 0 CPU-reference mismatches, 44/4,096 pixels one 8-bit LSB; the G6.6c host run is 23/23 in 12.35 s, including mip-LOD-bias and sRGB mip decode 4096/4096 on both RefBackend and `AURORA_VK_BACKEND=sim` (shade 184,297 / raster 33,779 / ROP 109,545 per 64x64 draw). **Merged-master rerun:** triangle/cube/textured RTL 3/3 pass in 1,187 s (textured cube 613.87 s). |
| Vulkan suite | `ctest --test-dir build/vulkan` | 31 entries; 8 skip without `aurora_sim`; previous full run 29/29 in 776 s (`demo_cube_rtl` 455 s, `demo_triangle_rtl` 165 s); `demo_vecadd_sim`/`demo_saxpy_sim` run on the RTL (19,437 / 46,061 cycles); RTL triangle/cube/textured render 64×64 graphics |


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
mismatches). The ICD `vkCmdDraw` path still programs the legacy
RGBA8/D24/replace subset (see `docs/vulkan-rtl-backend.md` §5).

**Deferred:** 4–8 pixels/cycle throughput (one fragment per iteration, one
outstanding memory request), MSAA/resolve (G6.5), early-Z/Hi-Z (G6.3),
compression, and an ICD lowering that selects the v2 formats/blends/stencil.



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
```

Measured results (Verilator, 1 CU / 2 warps / MMA off, 4 MiB SRAM):

| Test | Result |
|---|---|
| CP unit bench | `CP unit test: 0 failure(s), 131 cycles, 19 mem reqs, 8 launches, 1 raster starts, 1 ROP starts — PASS` |
| CP multi-context bench (G7) | `CP context test: 0 failure(s), 1344 cycles, 2 mem writes, 83 ctx0 active, 609 ctx1 active — PASS` (G7.6b adds directed CU-fault evidence phases 10/11) |
| SoC two-context ring, fault isolation + L2-invalidate repair + reset (`--ring-multi`) | PASS, `CP RING MULTI OK`, 238,237 cycles; isolation ctx0 h=0x60/f=0x33/fault=0, ctx1 h=0x40/f=0x22/fault=0x40; final ctx0 h=0x80/f=0x55, ctx1 h=0x20/f=0x44; hang 0x48 at head 0/opcode 6; G7.6b CU fault `code=6 pc=0x40008 info=0x1 opcode=1`, CU window `0x00060001`/PC `0x40008`, ctx1 h=0x20/f=0xaa/fault=0 |
| SoC MMU fetch-fault evidence (`--mmu`) | PASS, `IFETCH FAULT OK`; four negative fetch cases each report `CU_FAULT` code 3/access 3/lane 0/warp 0 with `CU_FAULT_PC = CU_FAULT_ADDR_LO = 0x40003000`; 210,942 cycles |
| SoC vecadd, MMIO path (regression) | PASS, `errors=0`, ~11.5k cycles |
| SoC vecadd, ring DISPATCH + TIMESTAMP + FENCE | PASS, ~12.7k cycles, `CP_IRQ_STATUS=0x5`, head==tail |
| SoC 32×32 triangle, MMIO path (regression) | PASS, 392 fragments / 392 pixels, ~146k cycles |
| SoC 32×32 triangle, one ring DRAW (VS→raster→FS→ROP) | PASS, 392 fragments, 392 ROP-passed, pixel-identical, ~141k–146k cycles |

Cycle counts move with the firmware and RTL revision; the earlier 76,691 figure
was stale, and the values above are approximate same-revision measurements
(see `docs/soc.md` §8 for the exact console output of one run). The ring DRAW
is in the same range as the MMIO path because the hardware, not the CPU,
sequences the three stages. These are functional bring-up numbers, not
performance claims.
