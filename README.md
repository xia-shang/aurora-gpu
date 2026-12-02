# Aurora GPU
Aurora is a clean-sheet, fully open-source SIMT GPU: a Chisel-generated RTL core
simulated with Verilator, the AISA v1 instruction set, a dependency-free Python
assembler and reference emulator, a user-space driver, and a Vulkan 1.3 compute
ICD. The compute path, the programmable triangle pipeline (vertex shader →
hardware rasterizer → fragment shader → ROP with depth test and blending), and
a Vulkan compute subset all run today against the simulator; an Sv39 MMU/TLB is
integrated on the global load/store path (the RV32I SoC runs vecadd through real
page tables), while PCIe and the full Vulkan graphics path remain roadmap items
and are labelled as such.

## Architecture
```
 Vulkan application                         (libvulkan_aurora.so: compute + graphics subset)
        │
        ▼
 libaurora: BOs, command buffers, fences    (planned)
        │  AISA code + Aurora command buffer (ACB)
 ───────┼──────────────────────────────────────────────────────────────
        │  PCIe BAR0 (MMIO) + bus-master DMA (planned)
 ┌──────▼──────────────────────────────────────────────────────────────┐
 │ AuroraTop (implemented subset)                                      │
 │  HostBus → launch regs → per-CU scheduler → CU0..CU1                 │
 │                                      │  SIMT core + L1I/L1D + smem  │
 │                                      └────────────► shared L2       │
 │  CommandProcessor/DrawEngine → scheduler + raster → FS → ROP         │
 │  (ring DRAW, or legacy MMIO launch/raster/ROP when CP disabled)      │
 └─────────────────────────────────────────────────────────────────────┘
        │
        ▼
   AXI4 master → DRAM (target; Verilator TB models 256 MiB)
```

The current `AuroraTop` implements the host register file, workgroup launch,
two `ComputeUnit`s with 32-lane SIMT cores, private 8 KiB L1I/16 KiB L1D, 32 KiB
shared memory, a shared 256 KiB L2, the graphics rasterizer, and the ROP
(depth test + color blending). The rasterizer and ROP share one 512-bit
graphics memory master through a two-input arbiter. The command processor and
DrawEngine are integrated: a DISPATCH or DRAW command in a host-written ring
runs VS → raster → FS → ROP, with fences and interrupts. The legacy MMIO
launch path remains available while CP mode is disabled. A per-CU Sv39
MMU/TLB/page walker translates global `LDG`/`STG` when the build sets
`AuroraConfig.useMmu` and firmware enables `MMU_ENABLE`; the walker gets its
own CU memory master but shares the existing top-level port. I-fetch
translation, texture unit, PCIe, and driver integration do not exist yet.

## Repository layout
| Path | Contents |
|---|---|
| `docs/` | Vision, ISA, architecture, memory model, driver API, Vulkan, verification, roadmap, build, host integration |
| `hw/src/main/scala/aurora/` | Chisel RTL: `SIMTCore`, `ALU`, `FPU`, `Memory`, `MMU`, `ComputeUnit`, `Rasterizer`, `ROP`, `AuroraTop`, `ISA`, `Host` |
| `hw/src/test/scala/aurora/` | Empty; module testbenches are a roadmap item |
| `sw/aurora_asm/` | AISA assembler, encoder (`isa.py`), reference emulator, AI kernels |
| `sw/libaurora/` | User-space driver: BOs, launches, raster control, simulator backend |
| `sw/vulkan/` | Vulkan 1.3 compute ICD, SPIR-V→AISA compiler, reference backend |
| `sw/soc/` | Bare-metal RV32I firmware and AISA kernels for `AuroraSoC` |
| `tests/` | 185 Python tests, AISA kernels, driver tests, ROP/rasterizer/MMU models, triangle demo, AI kernels |
| `tests/soc/` | Verilator CPU+GPU SoC testbench and runner |
| `sim/main.cpp` | Verilator testbench: flat 256 MiB memory, host MMIO, dumps/PPM |
| `scripts/` | `env.sh`, `sbt.sh`, `build_sim.sh`, `build_soc.sh` |
| `build/`, `hw/build/`, `.tools/` | Generated artifacts and the self-contained toolchain cache (git-ignored) |

## Quick start
```sh
source scripts/env.sh

# Python assembler/emulator/AI/MMU tests (185 tests)
PYTHONPATH=sw python3 -m unittest discover -s tests

# Assemble and run vecadd in the reference emulator
PYTHONPATH=sw python3 -m aurora_asm.assembler tests/programs/vecadd.s \
    -o build/vecadd.hex --bin build/vecadd.bin --image build/vecadd.img
PYTHONPATH=sw python3 -m aurora_asm.emu build/vecadd.bin \
    --grid 1,1,1 --block 32,1,1 --load build/vecadd.img --dump 0x2000:0x20

# Build the RTL and Verilator simulator
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"
scripts/build_sim.sh

# Run a compute kernel in RTL (vecadd, 32 threads)
./build/obj_dir/aurora_sim --image build/vecadd.img --grid 1 --block 32 \
    --dump build/vecadd.out --dump-addr 0x2000 --dump-size 128

# Lane coalescer: same image with and without coalescing (L1/memory counters)
./build/obj_dir/aurora_sim --image build/vecadd.img --grid 1 --block 32 --coalesce 0
python3 tests/run_coalesce_sim.py

# Render both triangle demos: VS -> hardware raster -> FS -> ROP -> PPM/PNG
# build/triangle.ppm        one gradient triangle (ROP copy)
# build/triangle_depth.ppm  two triangles, depth LESS + src-alpha blending
python3 tests/graphics/run_triangle.py --max-cycles 500000

# Run the RV32I CPU + GPU SoC (bare-metal vecadd firmware)
tests/soc/run_soc.sh

# Same SoC, but the CPU submits DISPATCH/DRAW through the command ring
tests/soc/run_soc.sh --ring
tests/soc/run_soc.sh --ring --triangle32

# Same SoC, vecadd through Sv39 page tables (identity + remapped pages, fault test)
tests/soc/run_soc.sh --mmu

# Vulkan compute ICD (through the real loader)
sw/vulkan/scripts/fetch-vulkan.sh
cmake -S sw/vulkan -B build/vulkan && cmake --build build/vulkan -j8
ctest --test-dir build/vulkan --output-on-failure
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
    build/vulkan/aurora_vk_demo build/vulkan/shaders/vecadd.spv
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
    build/vulkan/aurora_vk_llm build/vulkan/shaders/gemv_int8.spv \
                                  build/vulkan/shaders/gemv_fp16.spv
```

`AURORA_VK_TRACE=trace.json` turns on the API/GPU trace;
`sw/vulkan/tools/perf/aurora_api_trace.py trace.json --html report.html`
prints the Nsight-Systems-style summary and writes a standalone report.

![Aurora RTL triangle](docs/images/triangle.png)

The image above is produced by the RTL: vertex shader → hardware rasterizer →
fragment shader (shaded RGBA8 written to fragment word 6) → ROP → 128×128 color
buffer, all simulated with Verilator. `build/triangle_depth.ppm` exercises the
same path with two overlapping triangles, a depth buffer and src-alpha
blending.

The 32×32 image below is rendered by the **RV32I CPU + GPU SoC**: the CPU copies
the kernels/inputs, launches the GPU via AXI4-Lite MMIO, and polls completion.

![RV32I SoC triangle](docs/images/soc-triangle32.png)

## Current status
| Component | Status |
|---|---|
| AISA v1 spec, assembler, reference emulator | Implemented; 193 Python tests pass (3 skipped) |
| Chisel SIMT core (ALU/FP/MEM/CTRL/MISC subset) | Implemented; vecadd, saxpy, shared-memory reduction and 32-bit atomics pass in Verilator |
| L1I/L1D/shared memory | Implemented, direct-mapped 64 B lines; L2 exists but is bypassed in the top |
| Workgroup launch and barriers | Implemented (1-D grids, ≤128 threads/workgroup) |
| Graphics (VS + raster + FS + ROP) | Working end-to-end (128×128 PPM/PNG); ROP depth test + blending wired into `AuroraTop`, two-triangle depth/blend demo checked pixel-exactly |
| MMU / TLB / page walker | Sv39 per-CU MMU integrated on the global LSU path (`useMmu`), 32-entry TLB + 8-entry walker cache, walker master on the existing top port; MMIO `MMU_ENABLE`/`SATP`/`MMU_FLUSH`/`MMU_FAULT`; SoC vecadd runs mapped pages and faults with ISA code 3. I-fetch translation and ASIDs are planned |
| Memory coalescing | Conservative 32-lane LSU coalescer (`AuroraConfig.coalesce`, runtime `COALESCE_CTL`): 4-byte-aligned lanes grouped by 64-byte line, one line-mode L1D read/write per group, per-lane fallback for atomics, shared/constant, unaligned, non-4-byte and same-word store groups; 32 contiguous lanes drop from 64 to 4 L1 data requests. `tests/run_coalesce_sim.py` checks coalesced-vs-serialised data byte-identically and reports the counters. Same-word store ordering and >4-byte widths remain phase 2 |
| Atomics | 32-bit `ATOM`/`RED` (global, standalone Verilator memory model) and `ATOMS` (shared) with ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS; old-value return, CAS success/failure, L1D/L2 bypass+invalidate; `tests/run_atomics_sim.py` and `tests/atomics/run_smem.py`; wider widths and SoC-scope atomicity are phase 2 |
| Command processor / DrawEngine | Integrated in `AuroraTop`: ring DISPATCH (vecadd) and DRAW (VS→raster→FS→ROP) pass in the RV32I SoC; CP unit testbench checks launches, raster, ROP, fences/IRQs |
| `libaurora` user-space driver | Implemented (simulator backend) |
| Vulkan 1.3 subset (compute + graphics) | Compute + headless graphics ICD, 16 CTest entries (3 skip without aurora_sim); LLM extensions (FP16/INT8 storage+math, INT8 dot), timeline/sync2, `AURORA_VK_TRACE` + perf report, INT8/FP16 GEMV demo; compute runs on the Verilator RTL model too, graphics host rasterizer only, no conformance |
| AI kernels + MMA | INT8/FP32 kernels; `MMA.M16N8K16` INT8 RTL unit + 53-instruction GEMM kernel; MMA is gated out of the Verilator bring-up configs |
| RV32I + GPU SoC (`AuroraSoC`) | Implemented: RV32I core, 4 MiB SRAM, AXI4-Lite/AXI4 bridges; vecadd, 32×32 VS→raster→FS→ROP triangle and Sv39 MMU vecadd pass in Verilator, MMIO-driven and command-ring-driven |
| Host integration | RV32I SoC passes CPU→GPU vecadd and 32×32 triangle (legacy MMIO and CP ring); PCIe/DRM intentionally deferred |
| CI, module testbenches, coverage | Local checks only (per project direction); Python + CTest + RTL unit TBs; no coverage yet |

## Documentation
- [Vision and scope](docs/00-vision.md)
- [AISA v1 ISA](docs/01-isa.md)
- [Architecture](docs/02-architecture.md) — target view; see the status notes
- [Memory model](docs/03-memory-model.md)
- [Driver API](docs/04-driver-api.md)
- [Vulkan 1.3 subset](docs/05-vulkan.md)
- [Vulkan on the RTL simulator](docs/vulkan-rtl-backend.md)
- [Verification](docs/06-verification.md)
- [Roadmap](docs/07-roadmap.md)
- [Build and run](docs/08-build.md)
- [Host integration](docs/09-host-integration.md)
- [RV32I SoC](docs/soc.md)

## License and contributing
Aurora is licensed under the **Apache License 2.0**; see `LICENSE`.

Contributions are welcome. Start with `docs/00-vision.md`,
`docs/01-isa.md`, and `docs/08-build.md`, run the Python tests before and after
your change, and keep the RTL, `sw/aurora_asm/isa.py`, and `docs/01-isa.md`
in sync. New interfaces must be labelled implemented or target, as the rest of
these documents are.
