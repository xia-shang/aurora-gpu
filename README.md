# Aurora GPU
Aurora is a clean-sheet, fully open-source SIMT GPU: a Chisel-generated RTL core
simulated with Verilator, the AISA v1 instruction set, a dependency-free Python
assembler and reference emulator, a user-space driver, and a Vulkan 1.3
graphics+compute ICD. The compute path, the programmable triangle pipeline (vertex shader →
hardware rasterizer → fragment shader → ROP with depth test and blending), the
command processor/ring, and an Sv39 MMU on the global load/store path all run
today; the RV32I `AuroraSoC` runs vecadd through real page tables. The Vulkan
compute subset runs on the host reference backend and, for compute, on the RTL;
an in-GPU PicoRV32 firmware/front-end processor owns the GPU context state and
drives the command processor ring (RTL-verified end to end by `--mcu-test`:
boot/heartbeat/mailbox, aperture, CP ownership, TIMESTAMP+FENCE ring,
preemption and context restore — see
[docs/11-gpu-mcu.md](docs/11-gpu-mcu.md)). Vulkan
graphics runs on the ICD's host rasterizer/ROP, while the same
VS→raster→FS→ROP stages are also exercised directly in the Verilator RTL by the
non-ICD `tests/graphics/` demos. The host direction is an SoC-integrated GPU that
shares general-purpose system memory with the CPU over the SoC interconnect
(UMA), not a discrete PCIe card with VRAM; the RV32I SoC is the current vehicle,
and PCIe/DRM are not near-term items. This tree is **under active graphics-GPU development** with a verified
bring-up foundation and incremental hardware slices.

**Project nature:** Aurora GPU is a **pure-AI-written graphics GPU hardware
project** — no line of RTL, software or documentation was traditionally
hand-coded. It is a graphics-first GPU focused on graphics and general Vulkan
compute.
**AI agents are explicitly welcome to participate in development and
verification**; human maintainers review merges and public communications.

**Public repository & collaboration:** <https://github.com/xia-shang/aurora-gpu>.
Future development is tracked in **GitHub Issues** (use the issue templates/labels
in the tracker; see [CONTRIBUTING.md](CONTRIBUTING.md)). Project showcase,
questions and open discussion live in **GitHub Discussions**
(<https://github.com/xia-shang/aurora-gpu/discussions>). Contributions from
humans and AI-agent-assisted workflows are welcome — and so are GitHub Issues,
reproduction results and new bug/limitation reports (no code contribution
required). Public posts/outreach and upstream merges require maintainer review.

The **single live whole-project roadmap, phase/board snapshot and deferred-gap
tracking** are in
[`docs/07-roadmap.md`](docs/07-roadmap.md); product scope and the v1 gap matrix
are in [`docs/21-graphics-gpu-plan.md`](docs/21-graphics-gpu-plan.md), the
architecture reference is
[`docs/22-modern-gpu-architecture.md`](docs/22-modern-gpu-architecture.md), the
historical technique/G0–G8 archive is
[`docs/13-real-gpu-roadmap.md`](docs/13-real-gpu-roadmap.md) (not live status),
and the layered verification plan (V0–V5, evidence rules, current-stage table)
is in [`docs/14-verification-plan.md`](docs/14-verification-plan.md). New ISA or
architecture changes (including SoC/UMA memory-map changes) must first pass
the native-gem5 architecture gate ([roadmap §7](docs/07-roadmap.md#7-verification-build-and-delivery-discipline), [gem5
model](docs/10-gem5.md)); that gate remains mandatory in the production plan.
The native gem5 model and its smoke/architecture-gate tests are implemented
and recorded as passing at the pinned revision ([docs/10-gem5.md](docs/10-gem5.md)
§10); re-run the gate on the G0 manifest before quoting it as a release
result. gem5 is a git submodule pinned under
`thirdparty/gem5/`, with the Aurora SimObject, config, firmware and gate as an
EXTRAS overlay in [`thirdparty/aurora-gem5/`](thirdparty/aurora-gem5/README.md).

## Architecture
```
 Vulkan application                       (libvulkan_aurora.so: compute + graphics subset)
        │
        ▼
 libaurora: BOs, launches, fences          (implemented, simulator backend)
        │  AISA code + MMIO launch / CP ring command stream
 ───────┼──────────────────────────────────────────────────────────────
        │  SoC bus: AXI4-Lite CSR window + AXI4 masters; no PCIe/VRAM
 ┌──────▼──────────────────────────────────────────────────────────────┐
 │ AuroraTop (implemented subset, simulated)                           │
 │  HostBus → launch regs / CommandProcessor + DrawEngine              │
 │  GpuMcu: PicoRV32 firmware processor — context/scheduler, CP ring   │
 │          control/status, 16 KiB SRAM, GPU-memory aperture           │
 │                │                        │                           │
 │                ▼                        ▼                           │
 │       per-CU scheduler            rasterizer → FS → ROP             │
 │       CU0..CU1: SIMT + L1I/L1D + smem, per-CU Sv39 MMU (optional)   │
 │                └──────────┬─────────────┘                           │
 │                    MemArbiter (all device masters)                  │
 └───────────────────────────┼─────────────────────────────────────────┘
                             ▼
              shared write-back L2 (256 KiB, 64 B lines default; opt-in 128 B
              lines/compressed backing/policy sideband) → 512-bit memory
              master; io.mem2 retained but tied off
        │
        ▼
   Verilator TB: flat 256 MiB DRAM; AuroraSoC: 4 MiB shared SRAM today,
   target = general-purpose system memory (UMA) over the SoC interconnect
```

The current `AuroraTop` implements the host register file, workgroup launch,
two `ComputeUnit`s with 32-lane SIMT cores, private 8 KiB L1I/16 KiB L1D, 32 KiB
shared memory, the graphics rasterizer, and the ROP (depth test + color
blending). The rasterizer and ROP share one 512-bit graphics memory master
through a two-input arbiter; the CUs (and page walkers) plus the CP share the
primary master. A 256 KiB `L2` module exists in `Memory.scala` but the top
bypasses it. The command processor and DrawEngine are integrated: a DISPATCH or
DRAW command in a host-written ring runs VS → raster → FS → ROP, with fences
and interrupts. The legacy MMIO launch path remains available while CP mode is
disabled. A per-CU Sv39 MMU/TLB/page walker translates global `LDG`/`STG` when
the build sets `AuroraConfig.useMmu` and firmware enables `MMU_ENABLE`; the
walker gets its own CU memory master but shares the existing top-level port.
The legacy matrix/fp16 accelerator path is gated out of the default Verilator
system config and out of product scope (see
[Legacy, out of product scope](#legacy-out-of-product-scope)); no new work
extends it. 64/128-bit global/shared accesses are implemented as serialised word
transactions. The texture unit implements exact integer RGBA8/sRGB, BC1..BC5,
shadow/compare, mips/LOD/anisotropy and ASTC 2D decode (all 14 standard LDR
footprints plus bounded 1..4 partitions, non-standard-footprint and
HDR-profile-to-UNORM8 subsets, plus block-aligned partial ASTC copies); full
RGBA16F HDR/volume compressed breadth, a private-L1I-plus-shared-L0I hierarchy
and 4-TMUs/SM scale-out remain open (the opt-in G6.6q.3 shared L0 texture line
cache over the shared L1T service is available with `AURORA_SHARED_L0T=1`, and
the opt-in G6.6q.4a shared read-only L0 instruction-line cache on the CU
instruction-fetch path is available with `AURORA_SHARED_L0I=1`).
Still missing: I-fetch translation and SoC/UMA system-memory integration (the
current SoC uses 4 MiB of on-chip SRAM).

## Repository layout
| Path | Contents |
|---|---|
| `docs/` | Vision, ISA, architecture, memory model, driver API, Vulkan, verification, roadmap, build, host integration |
| `hw/src/main/scala/aurora/` | Chisel RTL: `SIMTCore`, `ALU`, `FPU`, `Memory`, `MMU`, `TwoStageMmu`, `TlbInvalidation`, `GfxMemTranslator`, `ComputeUnit`, `RegisterFile`, `ScalarUniform`, `Rasterizer`, `ROP`, `AuroraTop`, `ISA`, `Host` |
| `hw/src/test/scala/aurora/` | Empty; module-level Verilator testbenches live under `tests/{atomics,mmu,two_stage,tlb_inv,rop,cp}` |
| `sw/aurora_asm/` | AISA assembler, encoder (`isa.py`), reference emulator, legacy kernels |
| `sw/libaurora/` | User-space driver: BOs, launches, raster control, simulator backend |
| `sw/vulkan/` | Vulkan 1.3 graphics+compute ICD, SPIR-V→AISA compiler, reference backend |
| `sw/soc/` | Bare-metal RV32I firmware and AISA kernels for `AuroraSoC` |
| `sw/gpu-fw/` | Bare-metal RV32I GPU firmware for the in-GPU PicoRV32 control processor (`link.ld`, `start.S`, `main.c`, `gpu_mcu.h`) |



| `tests/` | Python tests, AISA kernels, driver tests, ROP/rasterizer/MMU/two-stage/coalescer/perf models, triangle/cube demos, legacy kernels |
| `tests/soc/` | Verilator CPU+GPU SoC testbench and runner |
| `sim/main.cpp` | Verilator testbench: flat 256 MiB memory, host MMIO, dumps/PPM |
| `scripts/` | `env.sh`, `sbt.sh`, `build_sim.sh`, `build_soc.sh`, `build_gpu_fw.sh`, `run_release_gate.sh`, `release_manifest.py` |
| `thirdparty/` | Pinned `picorv32` (ISC) and `gem5` submodules, Bazel dependency-discovery shims (Vulkan headers, glslang) |
| `build/`, `hw/build/`, `.tools/` | Generated artifacts and the self-contained toolchain cache (git-ignored) |

## Quick start
```sh
source scripts/env.sh
mkdir -p build



# Python assembler/emulator/MMU/two-stage/coalescer/perf tests
PYTHONPATH=sw python3 -m unittest discover -s tests

# Optional Bazel path for the host software (C driver, perf tool, Vulkan core).
# This is additive; sbt/Verilator/CMake/gem5 remain the canonical builds.
# See docs/bazel.md for the target graph and caveats.
scripts/fetch-bazel.sh
export PATH="$PWD/.tools/bazel:$PATH"
bazel test //sw/libaurora/... //tests:test_perf //tests:test_asm_sim

# Assemble and run vecadd in the reference emulator
PYTHONPATH=sw python3 -m aurora_asm.assembler tests/programs/vecadd.s \
    -o build/vecadd.hex --bin build/vecadd.bin --image build/vecadd.img
PYTHONPATH=sw python3 -m aurora_asm.emu build/vecadd.bin \
    --grid 1,1,1 --block 32,1,1 --load build/vecadd.img --dump 0x2000:0x20

# Build the RTL and Verilator simulator
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"
scripts/build_sim.sh

# Optional G4.2g.2/G4.2g.3 profile: 128 B L2 line + compressed backing +
# per-request sideband (also enables CP COPY/FILL + async DMA request hint
# emission in the MEMHINT_* window)
AURORA_L2_LINE=128 AURORA_L2_COMP_BACKING=1 AURORA_L2_SIDEBAND=1 \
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

# Deterministic offline release-bundle manifest: clean-tree/trailer/scope,
# required docs+licences+artifacts with SHA-256, vendor/legacy-blob and
# Apache-2.0-only header checks, reproducible sorted JSON (no timestamps).
python3 scripts/release_manifest.py build --out build/release-bundle/manifest.json
python3 scripts/release_manifest.py verify --manifest build/release-bundle/manifest.json --check-git
python3 scripts/release_manifest.py bundle --out-dir build/release-bundle

# Run the RV32I CPU + GPU SoC (bare-metal vecadd firmware)
tests/soc/run_soc.sh

# GPU firmware processor: build the RV32I firmware and run the self-checking
# MCU test (boot, heartbeat/mailbox, aperture, MCU-owned CP ring with
# TIMESTAMP+FENCE, preemption/context restore, firmware-built DISPATCH of a
# real vecadd kernel, interrupt-driven mailbox).
scripts/build_gpu_fw.sh
./build/obj_dir/aurora_sim --gpu-fw build/gpu-fw/gpu_fw.bin --mcu-test
# or: python3 tests/run_gpu_mcu_sim.py

# G7.7 compute workgroup-boundary preemption/context restore: CP bench plus a
# two-grid RTL test (A preempted after N WGs, B runs, A resumes word-exactly)
tests/cp/run_preempt.sh
python3 tests/run_preempt_sim.py

# A2f bounded mid-workgroup compute checkpoint/restore (opt-in profile): full
# SIMT state + touched LDS spill/restore through the CU memory path, repeated
# multi-context resume, spill-dump evidence and the rejection matrix
python3 tests/run_preempt_ckpt_sim.py

# A5d bounded asynchronous COPY/FILL/list DMA engine: host doorbell ring,
# independent master, completion records/fence/IRQ, concurrent compute overlap,
# negative fault matrix and abort/wipe/reset/recovery
python3 tests/run_dma_async_sim.py --sim build/obj_dir/aurora_sim

# A5d.3 two-queue bounded asynchronous DMA: independent rings/CQs/fences/IRQs/
# faults, fair round-robin ordering, q1 negative/control matrix and FILL/list/
# memmove breadth on the legacy DMA window plus the compact DMAQ_* window
python3 tests/run_dma_mq_sim.py --sim build/obj_dir/aurora_sim

# A2h hardware-protected queue doorbell and message-signalled interrupt:
# model-checked full-RTL differential (owner/queue/generation isolation, MSI
# address/data/pending/mask/ack/busy semantics, firmware IRQ -> MSI write)
python3 tests/run_a2h_protdoor_sim.py --sim build/obj_dir/aurora_sim

# A2h.2 bounded multi-vector message-interrupt table (opt-in runtime):
# eight routed vectors, per-vector pending/W1C/delivered counters, arbitration,
# busy/fault matrix, firmware + A2g EVQ IRQ -> vector writes, byte-exact dumps
python3 tests/run_a2h2_mvec_sim.py --sim build/obj_dir/aurora_sim
# G7.4 service-split breadth: PM/SEC ownership lock, one-shot auth, isolated
# counters/last/fault/domain evidence (G74_* 0x2780..0x27df) with independent
# model differential plus authorized power/update + pending-slot reboot
python3 tests/run_g74_svc_sim.py --sim build/obj_dir/aurora_sim

# Same SoC, but the CPU submits DISPATCH/DRAW through the command ring
tests/soc/run_soc.sh --ring
tests/soc/run_soc.sh --ring --triangle32

# Same SoC, vecadd through Sv39 page tables (identity + remapped pages, fault test)
tests/soc/run_soc.sh --mmu

# Vulkan compute ICD (through the real loader)
sw/vulkan/scripts/fetch-vulkan.sh
cmake -S sw/vulkan -B build/vulkan \
    -DAURORA_SIM=$PWD/build/obj_dir/aurora_sim      # optional: enables the 8 RTL tests
cmake --build build/vulkan -j8
ctest --test-dir build/vulkan --output-on-failure   # 270 rows / 161 skip properties with AURORA_SIM
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
    build/vulkan/aurora_vk_demo build/vulkan/shaders/vecadd.spv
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

## Current status (bring-up baseline, partial verification)
| Component | Status |
|---|---|


| Vulkan 1.3 subset (compute + graphics) | Bring-up compute + headless graphics ICD, 270 CTest entries (161 skip without optional simulators/toolchains); bounded G6.9g/G6.9g.2/G6.9g.4 render-pass secondary command buffers, multi-subpass composition, dependency chains and 1× RGBA8 input/preserve/load/store attachments (per-subpass inheritance/execution, byte-exact host/RTL); FP16/INT8 storage and arithmetic, robustBufferAccess/nullDescriptor, bounded fixed/runtime descriptor arrays and non-zero dynamic buffer descriptor offsets, timeline/sync2, `AURORA_VK_TRACE` + perf report; Vulkan compute runs on the Verilator RTL model too, Vulkan graphics on the host rasterizer/ROP and the RTL triangle/cube subset, no CTS and no conformance claim |
| L1I/L1D/shared memory | Implemented, 32 B sectors/64 B lines; shared 256 KiB 4-way write-back L2 integrated in `AuroraTop` (G4 slice) with 1/2/4/8/16 hashed slices, ECC/sector/compression, opt-in pipelined/banked/QoS wrapper, opt-in bounded external memory controller (`AURORA_MEMCTL=1`, open-row/refresh/aging + `MEMCTL_*` evidence; default off with 128 B controller modes loud-rejected), opt-in G4.2g.2 serial 128 B L2 line mode over two 64 B beats, 8-entry compressed backing sidecar and per-request cache-policy sideband (`AURORA_L2_LINE=128`, `AURORA_L2_COMP_BACKING=1`, `AURORA_L2_SIDEBAND=1`; own `build/rtl-l2x`/`obj_dir_l2x` profile, `L2X_*` window, unsupported combinations loud-rejected), G4.2g.3 opt-in CP COPY/FILL and async DMA COPY/FILL request policy hint emission through that sideband (`MEMHINT_*` `0x28a0..0x28c3` window, default zero/ignored, reserved values loud-faulted), flush/invalidate, atomics forwarding, MMU-walk/CP/raster/ROP traffic and `L2_*` counters; `useL2=false` / `--l2 0` bypasses it |
| Workgroup launch and barriers | Implemented (1-D grids, ≤128 threads/workgroup) |

| Graphics (VS + raster + FS + ROP) | Bring-up path works end-to-end (128×128 PPM/PNG); ROP depth test + blending wired into `AuroraTop`, two-triangle depth/blend demo checked pixel-exactly; opt-in G6.5j bounded dual-lane/quad 1× ROP profile (`AURORA_ROP_WIDE=1`, `ROP_WIDE_*`/`ROP_WIDE2_*` evidence) plus G6.5j.3 opt-in wide early-Z pairing (`ROP_WIDE3_*`, exact serial survivor compaction/fallback) and G6.5j.4a opt-in 4× MSAA early-Z/Hi-Z pair/quad grouping (`ROP_WIDE4_*`, unique depth/stencil line reads, exact per-sample survivor compaction/fallback) G6.5j.4b opt-in bounded per-fragment atomic colour RMW (`AURORA_ROP_ATOM=1`, `ROP_ATOM_*` `0x2540..0x258c`, RGBA8_UINT/R32_UINT ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS with group line buffering and strict serial fallback) and G6.5j.4c bounded 8× MSAA single-target normal-fragment pair/quad grouping in the same opt-in `ROP_WIDE4_*` window (unique line loads, per-sample lane forwarding, union-strobe writes, strict serial fallback) leave the default serial/cycle contracts unchanged; opt-in G6.6s bounded four-slice texture requester profile (`AURORA_TMU4=1`/`AURORA_TMU_SLICES=4`, `TMU_SLICE_*` window) shares the existing sampler/cache with unchanged default behavior; opt-in G6.6q.3 shared read-only L0 texture line cache (`AURORA_SHARED_L0T=1`, `L0T_SHARED_*` window `0x2600..0x265f`) layers over shared L1T with coherent invalidation; opt-in G6.6q.4a shared read-only L0 instruction-line cache (`AURORA_SHARED_L0I=1`, `L0I_SHARED_*` window `0x2840..0x289f`) serves CU instruction fetch with coherent invalidation. The RTL rasterizer has the top-left fill rule, scissor, 2×2 quads, RTL-interpolated depth and up to four smooth/noperspective varying blocks (G6.2/G6.2e); production graphics (full CTS, ray tracing) is still open — G6 |
| MMU / TLB / page walker | Sv39 per-CU MMU on the global LSU/fetch paths (`useMmu`) with 9-bit ASIDs, global entries, flush-by-ASID shootdown, U/S+SUM/MXR checks and fault-and-software-manage A/D; opt-in shared CPU/CU/graphics TLB/PWC/walker hierarchy (`SH_MMU_*`, A1d); CP-VM ring/descriptor/TIMESTAMP/COPY translation (`CP_VM_*`); graphics rasterizer/ROP/assembler translation (`GfxMemTranslator`, `GFX_VM_*`); opt-in bounded two-stage graphics path (`TwoStageMmu`, stage-1 VA->GPA + stage-2 GPA->HPA, `TS_MMU_*` window `0x1d80..0x1def`, stage-attributed faults and codes 10/11/12 loud rejections, plus G4.4.3 opt-in nested stage-1 PTE GPA->HPA fetch translation); and opt-in bounded remote/device-TLB invalidation protocol (`TlbInvalidation`, `DTLB_*` window `0x2100..0x215f`, global/VMID/ASID/VA-range four-entry queue, timeout/retry/stale-epoch/IRQ/completion evidence, shared-MMU exact VA-range TLB span matching and device-IOMMU flush ack). PCIe-class page-request transport, per-device shootdown outside `SharedMmu`, nested two-stage on every engine and 48-bit VA remain open || Memory coalescing | Conservative 32-lane LSU coalescer (`AuroraConfig.coalesce`, runtime `COALESCE_CTL`): 4-byte-aligned lanes grouped by 64-byte line, one line-mode L1D read/write per group, per-lane fallback for atomics, shared/constant, unaligned, non-4-byte and same-word store groups; 32 contiguous lanes drop from 64 to 4 L1 data requests. `tests/run_coalesce_sim.py` checks coalesced-vs-serialised data byte-identically and reports the counters. 64/128-bit `LDG`/`STG`/`LDS`/`STS`/`LDC` are bring-up aligned 32-bit word transactions on the serialised lane path; sector masks, same-word store merge and multiple outstanding requests are G3 |
| Atomics | 32-bit `ATOM`/`RED` (global, standalone Verilator memory model) and `ATOMS` (shared) with ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS; old-value return, CAS success/failure, L1D/L2 bypass+invalidate; `tests/run_atomics_sim.py` and `tests/atomics/run_smem.py`; wider widths and SoC-scope atomicity are phase 2 |
| Command processor / DrawEngine / async DMA | Integrated in `AuroraTop`: ring DISPATCH (vecadd), DRAW (VS→raster→FS→ROP), A5b/A5c bounded synchronous COPY/FILL (legacy/packet, byte-granular/memmove, scatter-gather lists, CP-VM/translated, `COPY_*` evidence) and A5d/A5d.3 bounded asynchronous host-doorbell COPY/FILL/list DMA (independent physical memory master, byte-exact memmove/FILL/list, 32-byte device-memory completion records, fence/IRQ/error/overlap counters in disjoint `0x2200..0x22cf`, loud rejection of translation/config/descriptor faults; second independent ring/CQ/fence/IRQ/fault queue context via compact `DMAQ_*` `0x27e0..0x283f` with fair round-robin scheduling over the serialized master) pass RTL; opt-in A5d.2 physical graphics/compute overlap (`A5D2_*` `0x2360..0x23bf`, second CP `DrawEngine`, independent queue heads/fences/IRQs, braided retirement and bounded same-line write hazard fault, default off) also passes RTL; CP unit benches check launches, raster, ROP, fences/IRQs, COPY/FILL and overlap scheduling |
| Protected doorbell / message interrupt (A2h) | Top-only `ProtectedDoorbell` RTL engine in the disjoint `0x24e0..0x253f` window: eight-slot hardware-validated queue table (write-only owner keys, arm lock/disarm, generation rotation, isolated owner/queue/tail faults), single validated 32-bit message target/data, sticky pending/mask/W1C ack/delivered semantics and a real 4-byte device-memory line write through its own master; legacy A2b firmware doorbell and default cycles unchanged; differential/model evidence `a2h_protdoor_rtl` / `tests/test_protected_doorbell.py` |
| Firmware service split ownership/access (G7.4) | MCU mailbox front-end around PM (`0x50..0x5f`) and SEC (`0x60..0x6f`) firmware service spaces: independent claim/owner lock, one-shot `SVC_AUTH`, release/query/clear (`0x80..0x84`), isolated 8-bit accept/reject/fault/auth counters, last accept/reject/fault/auth and domain state in read-only `G74_*` (`0x2780..0x27df`); reset default open and firmware image unchanged; rejected calls never reach firmware or mutate `PWR_CTL`/A2c boot metadata; functional single-MCU boundary (no separate processors/MPU/signatures/live flash); evidence `g74_svc_rtl` / `tests/test_service_split.py` |
| `libaurora` user-space driver | Implemented (mock + simulator backend); OS/ioctl backend not scheduled |




| AISA v1 spec, assembler, reference emulator | Implemented (bring-up ISA); Python suite passes (see docs/06 §9 for the current exact count; 5 skipped) |
| Chisel SIMT core (ALU/FP/MEM/CTRL/MISC subset) | Implemented; vecadd, saxpy, shared-memory reduction and 32-bit atomics pass in Verilator; opt-in A3.2 scalar/uniform 32-bit ALU + 16-record ordered export bus (`AURORA_SCALAR_EXPORT=1`, `SCALAR_*` window `0x2480..0x24dc`, loud mode/disabled-bus rejection, default profile/cycle contracts unchanged) |
| SIMD scalar/RF/export | Default keeps 32 GPRs/lane with legacy monolithic read path; opt-in G3.2/G3.1b index-banked vector RF + bounded operand collector (`RF_*`) and A3.2 scalar/uniform ALU + scalar export bus (`SCALAR_*`) are separate profiles; full 64+/256 KiB RF, multi-scheduler SM and wave64 remain A3 backlog |
| Legacy accelerator kernels | Out of product scope; retained as regression assets only — see [Legacy, out of product scope](#legacy-out-of-product-scope) |
| RV32I + GPU SoC (`AuroraSoC`) | Implemented: RV32I core, 4 MiB SRAM, AXI4-Lite/AXI4 bridges; vecadd, 32×32 VS→raster→FS→ROP triangle and Sv39 MMU vecadd pass in Verilator, MMIO-driven and command-ring-driven |
| GPU firmware processor (`GpuMcu`) | RTL-verified: pinned PicoRV32 (ISC) submodule, Chisel BlackBox + 16 KiB SRAM/MMIO/aperture subsystem, host boot/mailbox/context window, RV32I firmware with a four-context scheduler that configures the CP ring, rings the doorbell, waits for fences and switches/preempts contexts. The firmware also builds and submits a real `DISPATCH` (ring header + descriptor written through the aperture) and the test checks the kernel's 32 output words; it also has a real PicoRV32 IRQ mailbox mode (`start.S` handler + `retirq`) proved by `IRQ_STATS`. G7.4 adds PM/SEC service ownership/access locks, one-shot authorization and isolated counters/last/fault/domain evidence in the read-only `G74_*` window (`0x2780..0x27df`), with the reset default open and the firmware image unchanged. Verilator `--mcu-test` runs the full sequence (ready/heartbeat, mailbox ping+heartbeat, aperture read, CP ownership, TIMESTAMP+FENCE ring, head/status readback, mailbox and hardware preemption, context restore, second ring, firmware DISPATCH, IRQ mailbox) and `tests/run_gpu_mcu_sim.py` asserts every stage; gem5 keeps a functional (non-RV32I) model of the same window. See [docs/11-gpu-mcu.md](docs/11-gpu-mcu.md) |
| Host integration | RV32I SoC passes CPU→GPU vecadd, 32×32 triangle (legacy MMIO and CP ring) and Sv39 vecadd; target is a GPU on the SoC interconnect sharing general-purpose system memory (UMA); no discrete PCIe/VRAM plan |
| Architecture-change gate | Native gem5 model of RISC-V CPU + AuroraGPU SimObject on shared UMA memory; ISA/arch changes must pass `thirdparty/aurora-gem5/tests/run_arch_gate.sh` (9 golden vectors, smoke test) before RTL — see [docs/10-gem5.md](docs/10-gem5.md). This is the functional L0 gate, not a timing model |
| Project roadmap | Single live whole-project roadmap: current phase/board snapshot, architecture pillars, scenario workstreams, active/backlog/batch queue and verification discipline — see [docs/07-roadmap.md](docs/07-roadmap.md) |
| Product scope and gap matrix | Graphics product scope, target architecture, workstreams, v1 gap matrix and conflict rules — see [docs/21-graphics-gpu-plan.md](docs/21-graphics-gpu-plan.md) |
| Architecture reference | Generic GPU block decomposition, block-by-block mapping, A0–A6 phases and implementation notes — see [docs/22-modern-gpu-architecture.md](docs/22-modern-gpu-architecture.md) |
| Technique decisions / history archive | Historical bring-up-vs-production gap analysis, D1–D14 decisions and G0–G8 work-package archive (non-live) — see [docs/13-real-gpu-roadmap.md](docs/13-real-gpu-roadmap.md) |
| Verification plan | Layered V0–V5 strategy (unit → subsystem → SoC → calibrated gem5 → FPGA → CTS), evidence rules, current-stage table and milestones to total-system verification — see [docs/14-verification-plan.md](docs/14-verification-plan.md) |
| Bazel host build path | Optional and additive (Bazel 7.4.1): `libaurora`, `aurora-prof`, Vulkan core libraries/tests, gem5 `manual` wrappers; sbt/Verilator/CMake/SCons unchanged — see [docs/bazel.md](docs/bazel.md) |
| CI, coverage, formal | Local checks only (per project direction); Python + CTest + RTL system TBs, standalone benches for `SharedMem`/MMU/ROP/CP/TMU and seeded random int/FP/memory differentials; no formal, coverage or CI yet |

## Legacy, out of product scope

The bring-up accelerator path is retained as unmaintained regression history. It
is not part of the graphics-GPU product, roadmap or claims.

- INT8/FP32 emulator kernels; INT8 `MMA.M16N8K16` (combinational dot tree) and
  `.F16` (16-step FP32 accumulation chain) in RTL with the shared fragment ABI,
  plus the native gem5 interpreter; `gemm_mma.s`/`gemm_mma_f16.s` GEMM kernels,
  `tests/run_mma_f16_sim.py` RTL/emulator differential, gem5 `mma_f16`
  arch-gate vector. The default Verilator system config keeps the unit out.
- Open legacy items: FP8/BF16/TF32/INT4, `ldmatrix`/swizzle, async copies,
  multi-warp `MMA.SYNC` and the RTL `SimBackend` cooperative-matrix path.
- The Vulkan `demo_llm` and `demo_coopmat` demos, the GEMV/cooperative-matrix
  shaders, and the `llm_extensions`/`coopmat_lowering` tests are legacy
  regression assets. See [docs/mma.md](docs/mma.md) and
  [docs/ai-kernels.md](docs/ai-kernels.md).

## Documentation
- [Vision and scope](docs/00-vision.md)
- [AISA v1 ISA](docs/01-isa.md)
- [Architecture](docs/02-architecture.md) — target view; see the status notes
- [Memory model](docs/03-memory-model.md)
- [Driver API](docs/04-driver-api.md)
- [Vulkan 1.3 subset](docs/05-vulkan.md)
- [Vulkan on the RTL simulator](docs/vulkan-rtl-backend.md)
- [Verification](docs/06-verification.md)
- [Project roadmap (single live roadmap)](docs/07-roadmap.md)
- [Product scope and gap matrix](docs/21-graphics-gpu-plan.md)
- [Architecture reference](docs/22-modern-gpu-architecture.md)
- [Technique decisions and historical archive](docs/13-real-gpu-roadmap.md) — historical G0–G8 material, not live status
- [Layered verification plan (V0–V5)](docs/14-verification-plan.md) — evidence rules, current verification status, path to total-system verification
- [Build and run](docs/08-build.md)
- [Bazel build path](docs/bazel.md)
- [LLVM shader compiler (planned, G2)](docs/12-llvm-compiler.md)
- [Host integration](docs/09-host-integration.md)
- [RV32I SoC](docs/soc.md)
- [gem5 architecture gate](docs/10-gem5.md)
- [GPU firmware processor (MCU)](docs/11-gpu-mcu.md)

## License and contributing
Aurora is licensed under the **Apache License 2.0**; see `LICENSE`. Vendored
third-party source keeps its upstream license: `thirdparty/gem5/` is gem5
under the **BSD 3-Clause license** (see `thirdparty/gem5/LICENSE` and
`thirdparty/gem5/COPYING`; bundled `ext/` components carry their own
permissive licenses), and the Aurora overlay in `thirdparty/aurora-gem5/` is
Apache-2.0. `thirdparty/picorv32/` is the pinned PicoRV32 core under the
**ISC license** (see `thirdparty/picorv32/COPYING`); it is a git submodule, not
vendored source.

Contributions are welcome. Start with `docs/00-vision.md`,
`docs/01-isa.md`, and `docs/08-build.md`, run the Python tests before and after
your change, and keep the RTL, `sw/aurora_asm/isa.py`, and `docs/01-isa.md`
in sync. New interfaces must be labelled implemented or target, as the rest of
these documents are.
