# Aurora GPU — Roadmap
Status (updated): M0–M3 complete (VS→raster→FS→ROP with depth/blend); M4 compute subset complete, graphics pending; M5/M6 in progress.
Dates are relative project months from the M0 tag, not calendar commitments.

## 1. Status and milestones
| Milestone | State | Exit criteria |
|---|---|---|
| M0 Skeleton | ✅ Implemented | Specs 00–09, JDK/sbt/Chisel/Verilator toolchain, `AuroraTop` elaborates, 57 Python tests green |
| M1 SIMT core | ✅ Implemented | ALU/FP/load-store/branch subset matches the emulator; vecadd and branch_loop complete in RTL with correct memory |
| M2 Compute | ✅ Implemented (barriers/shared memory/32-bit standalone atomics/conservative coalescer) | Workgroup dispatch, shared memory, barriers, 32-bit device-scope atomics, coalescer; vecadd/SAXPY/shared_reduce/atomic_sum pass in RTL |
| M3 Graphics | ✅ VS→raster→FS→ROP→PPM works, including depth/blend | Triangle pipeline (VS, PA, raster, FS, ROP) renders a PPM in Verilator; top-left/shared-edge tests pass |
| M4 Vulkan | 🟡 Compute ICD passes 17 CTest entries (3 RTL tests skip without `aurora_sim`); graphics subset has a depth-tested 3D cube; LLM extensions/timeline/sync2/tracing done, cooperative matrix next | CP/ring + `libaurora`; ICD loads; headless Vulkan compute then triangle/cube run through the API |
| M5 AI | 🟡 Emulator kernels + MMA unit in progress | INT8/FP16 MMA unit, tiled GEMM kernel, numerics tests |
| M6 Host | 🟡 AXI/DRM/XiangShan skeleton in progress | PCIe endpoint model, DMA/MSI, Linux DRM skeleton, XiangShan/RV64 integration |

### M0 — Skeleton
- **Entry:** empty repository.
- **Exit:** `scripts/sbt.sh hw compile` and `scripts/sbt.sh hw "runMain
  aurora.Generator build/rtl"` succeed; `scripts/build_sim.sh` produces
  `build/obj_dir/aurora_sim`; `PYTHONPATH=sw python3 -m unittest discover -s
  tests` passes 57 tests; docs 00–09 exist.
- **Dependencies:** none.
- **Risks:** the referenced `scripts/bootstrap-toolchain.sh` is absent and
  `.tools/` is a 2.9 GiB untracked cache; CI must be able to recreate it.

### M1 — SIMT core
- **Entry:** M0; Verilator harness loads a flat image.
- **Exit:** every implemented ALU/FP/MEM/CTRL/MISC instruction produces the
  same register/memory result as the emulator on directed and random programs;
  `vecadd` and `branch_loop` complete with `STATUS.done` and exact results.
- **Dependencies:** fix the current completion/placement debug; add Chisel
  module benches; align FPU/ALU corner cases.
- **Risks:** FP rounding (FFMA is non-fused in RTL), unsupported FP ops, missing
  misalignment checks, and the lack of a per-warp scoreboard.

### M2 — Compute
- **Entry:** M1; RTL system tests green.
- **Exit:** 2-D/3-D workgroup dispatch, `BAR.SYNC` across four warps, shared
  memory banking, `ATOM`/`RED` at device scope, a coalescer that merges
  contiguous lanes, and passing vecadd/SAXPY/shared_reduce in RTL.
- **Dependencies:** M1; memory-ordering spec (`docs/03-memory-model.md`).
- **Risks:** atomics ordering, coalescer correctness on misaligned lanes,
  deadlock detection, and the single-outstanding memory port.

### M3 — Graphics
- **Entry:** M2; compute kernels green.
- **Exit:** `DRAW` decomposes into VS, primitive assembly, rasterization, FS,
  ROP; a 256×256 triangle PPM matches the scalar reference; top-left and
  shared-edge tests pass; early depth and blending are bit-exact.
- **Dependencies:** M2; fragment payload format; DrawEngine state machine.
- **Risks:** no divergence means FS code must be warp-uniform; shared-edge
  ownership; clipping and perspective interpolation; no texture unit yet.

### M4 — Vulkan
- **Entry:** M3; CP/ring design frozen.
- **Exit:** CP consumes `AuroraCmd`, fences/IRQ/MSI work, `libaurora` exposes
  the API in `docs/04-driver-api.md`, the ICD enumerates, and headless Vulkan
  compute then a triangle run end-to-end.
- **RTL compute backend (done):** `AURORA_VK_BACKEND=sim` runs the existing
  `vecadd`/`saxpy` Vulkan pipelines through the system loader on
  `build/obj_dir/aurora_sim`; see
  [`vulkan-rtl-backend.md`](vulkan-rtl-backend.md).  Graphics remains on the
  host `RefBackend` until the RTL rasterizer is integrated.
- **LLM feature set (done):** `VK_KHR_shader_float16_int8`, 16/8-bit storage,
  `VK_KHR_shader_integer_dot_product`, timeline semaphores, `synchronization2`
  and the `AURORA_VK_TRACE`/`tools/perf/aurora_api_trace.py` profiler; the
  `demos/llm/` INT8+FP16 GEMV demo verifies against CPU references.  The next
  LLM feature is `VK_KHR_cooperative_matrix`, which needs real cooperative
  matrix load/store/mul-add lowering in the software backend before it can be
  advertised; it is currently reported unsupported.
- **Dependencies:** M3; `aurora_spirv`; loader; CP/ring RTL.
- **Risks:** SPIR-V divergence, descriptor lowering, synchronization bugs,
  ICD loader versioning, and scope creep beyond the documented subset.

### M5 — AI
- **Entry:** M4; compute path and descriptors stable.
- **Exit:** `MMA.M16N8K16` INT8 and `.F16` units, fragment load/store, a tiled
  GEMM kernel matching a NumPy reference within stated tolerances.
- **Dependencies:** M2/M4; shared-memory layout; descriptor tables.
- **Risks:** numerics, fragment layout mistakes, area/timing, and the lack of
  a matrix compiler path.

### M6 — Host
- **Entry:** M3/M4; stable command ABI.
- **Exit:** PCIe endpoint model with BAR0/BAR1, bus-master DMA, MSI; Linux
  DRM/KMS skeleton with GEM-like BOs and fences; XiangShan integration with
  IOMMU and interrupt routing.
- **Dependencies:** M4; host platform availability; IOMMU model.
- **Risks:** no host cache coherence, IOMMU programming, MSI routing, driver
  upstreaming, and hardware availability.

## 2. Twelve-month sequencing
| Month | Workstream | Gate |
|---|---|---|
| 0–1 | M0: toolchain, docs, elaboration, CI | M0 tag |
| 1–3 | M1: fix RTL completion, ALU/FP/MEM parity, module benches | M1 tag |
| 3–5 | M2: atomics (done), coalescer (done), barriers, 3-D dispatch | M2 tag |
| 5–7 | M3: rasterizer, FS dispatch, ROP, PPM test | M3 tag |
| 7–8 | CP/ring, fences, IRQ, `libaurora` | command ABI frozen |
| 8–10 | M4: SPIR-V compute, ICD, headless triangle | M4 tag |
| 10–11 | M5: MMA + GEMM | M5 tag |
| 11–12 | M6: PCIe model, Linux driver skeleton, XiangShan | M6 tag |

The priority order is deliberate: finish compute RTL, then raster+FS, then
CP/ring, Vulkan compute, Vulkan graphics, MMA, host integration. Vulkan cannot
start before the CP/ring exists, and graphics cannot be validated before the
rasterizer is bit-exact.

## 3. Known gaps (specific)
1. **No divergence/reconvergence.** `BRA.P` raises fault 4 when active lanes
   disagree; `BSSY`/`BSYNC` are reserved and do nothing.
2. **No MMU/TLB/page walker in RTL.** All RTL addresses are physical; the
   48-bit VA / Sv39 design exists only on paper.
3. **Coalescer is conservative.** `SIMTCore` groups only 4-byte-aligned global
   32-bit loads/stores by 64-byte line; same-word store groups, >4-byte
   accesses, unaligned lanes, atomics and shared/constant accesses still use
   the serialised one-lane-per-request path.
4. **No texture unit.** `TEX`/`TXL`/`TLD` fault with illegal instruction.
5. **No MMA.** `MMA.*`/`WMMA.*` fault with illegal instruction.
6. **FFMA is not fused in RTL.** `FPU.scala` computes `FP32Mul` then `FP32Add`.
7. **RTL atomics are 32-bit and standalone-only.** `ATOM`/`ATOMS`/`RED`
   implement ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS for `U32`/`S32`; 8/16/64-bit
   widths fault. Device-scope atomicity on the AXI/SoC path is phase 2 (the
   bridge does a best-effort RMW). The emulator implements the wider widths.
8. **RTL lacks 64/128-bit memory.** `typ=6/7` global accesses fault; `LDGSTS`,
   `LDL`, `STL`, `LDSM` are unimplemented.
9. **CP/ring/DMA/PCIe.** The top still exposes the simplified MMIO launch
   path; the CP/DrawEngine feature branch adds the ring/DRAW sequencer.
10. **Graphics hardware is partial.** The Rasterizer exists and the
    VS→raster→FS flow renders a triangle; ROP/depth/blend and a hardware
    DrawEngine are in progress.
11. **Host software is partial.** `libaurora`, the Vulkan compute ICD and the
    SPIR-V compiler exist; the DRM driver and PCIe/AXI bridges are in progress.
12. **No RTL module benches.** `hw/src/test/scala/aurora/` is empty; system
    tests are the only RTL tests, and completion is not yet green.
13. **No coherence/ECC/IOMMU.** Single device domain, no host coherence, no
    error-correcting memory.
14. **Documentation overstates RTL.** `docs/02-architecture.md` describes TLB,
    L2 slices, CP, and graphics blocks that are not in the Chisel today; its
    status note and `docs/03-memory-model.md` are the authoritative split.
15. **No benchmarks or CTS results.** None are claimed.

See [`docs/06-verification.md`](06-verification.md) for how each gap will be
tested and [`docs/09-host-integration.md`](09-host-integration.md) for M6.
