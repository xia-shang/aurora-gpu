# Vulkan on the Aurora RTL simulator (`SimBackend`)

Status: **implemented and verified for the compute subset** (a bring-up
fragment, not a production backend).  The existing Vulkan ICD
(`sw/vulkan`) can execute the compute subset on the Verilator RTL model
(`build/obj_dir/aurora_sim`) instead of the host `RefBackend`.  The `vecadd`
and `saxpy` demos run end-to-end through the system Vulkan loader and verify
1024/1024 elements on the RTL.  `SimBackend` is **compute-only**: Vulkan
graphics stays on the host `RefBackend` (the RTL top does contain a rasterizer
and ROP, but the ICD graphics path is not lowered to it; the non-ICD
`tests/graphics/` demos drive the RTL stages directly).  The LLM feature set
(FP16, 16/8-bit storage, INT8 dot) is **not** part of the RTL test matrix: the
RTL AISA build has no `F2F.F16`/`FADD.F16`/`FMUL.F16` units, so the FP16 GEMV
path is RefBackend-only; run the LLM demo and feature tests with the default
backend.  `VK_KHR_cooperative_matrix` is still RefBackend-only: the RTL `MMAUnit`
implements both INT8 `MMA.M16N8K16` and `MMA.M16N8K16.F16`, and the 128/64-bit
`LDS`/`STS` staging widths now exist in the RTL LSU, but the Vulkan
`SimBackend` does not yet emit the cooperative-matrix staging sequence.  The
reference backend remains the executor until that lowering lands (stretch
item, docs/mma.md §11).

The production backend gates (graphics/cooperative matrix on the RTL, CTS) are
G5/G6 in [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan)
and V5 in [`14-verification-plan.md`](14-verification-plan.md). This document
does not claim them.

```
Vulkan app
   │  libvulkan.so.1 (system loader)
   ▼
libvulkan_aurora.so                     ← unchanged ICD object model
   │  SPIR-V → AISA (narrow 32-bit addressing for the RTL)
   ▼
SimBackend                              ← src/backend/sim_backend.cpp
   │  relocate device memory → image.bin, emit script.sim
   ▼
aurora_sim (Verilator)  --image … --script … --save device.bin
   │  RTL executes the grid, writes results back to the 256 MiB store
   ▼
SimBackend reloads device.bin, copies each allocation back into host memory
```

## 1. Selecting the backend

The host interpreter is still the default.  Opt in per process:

```sh
export AURORA_VK_BACKEND=sim
export AURORA_SIM=/path/to/build/obj_dir/aurora_sim   # optional, see §5
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_demo build/vulkan/shaders/vecadd.spv
```

| `AURORA_VK_BACKEND` | Behaviour |
|---|---|
| unset / empty / `ref` | host AISA interpreter (`RefBackend`, default) |
| `sim` | Verilator RTL model; `vkCreateDevice` fails if no simulator is found |
| anything else | `vkCreateDevice` fails with `VK_ERROR_INITIALIZATION_FAILED` and names the accepted values |

When `sim` is selected the physical device is reported as
`Aurora GPU (AISA SimBackend)` so logs and tests can confirm which path ran.
`AURORA_SIM`/`AURORA_VK_BACKEND` are read when the device is created; changing
them later has no effect.

## 2. Device-memory mapping

The ICD's `aurora::Memory` is host memory whose address is the device virtual
address.  The RTL model instead reads a flat 256 MiB little-endian image
through a 40-bit address port.  Each dispatch therefore relocates a snapshot of
device memory into the image:

| Image offset | Contents |
|---|---|
| `0x00100000` | kernel AISA code (max 512 KiB) |
| `0x00180000` | 64 KiB constant bank (headers, descriptor table, push constants) |
| `0x00200000 …` | every live allocation, sorted by device address, 16-byte aligned |

The relocation order is deterministic for a given set of allocations, so all
image addresses stay below 2 MiB + allocation bytes and therefore below 2^32.
Descriptor-table entries (`0x100 + 16·slot`) are rewritten from host address to
image address; every other constant-bank byte (grid/block headers, shared
memory size and the 256-byte push-constant block) is copied verbatim.  The
shader code is untouched.

After a successful run, `device.bin` (a full 256 MiB image) is mapped and each
live allocation is copied back to host memory, so `vkMapMemory` observes GPU
writes.  Consequences:

- **Host-visible contents are respected**: the snapshot is uploaded at the
  start of every dispatch, and every dispatch writes results back.
- **Per-dispatch full-image copy**: the simulator's only reliable result path
  is `--save`, so every dispatch writes and reads 256 MiB.  This dominates the
  runtime of small kernels (see §7).
- **Device addresses stored inside buffers are not rewritten.**  The ICD does
  not expose buffer device addresses (no `VK_KHR_buffer_device_address`), and
  the compiler subset has no pointer loads/stores, so this only affects apps
  that smuggle host pointers through `vkCmdUpdateBuffer`.
- Device memory used per dispatch must fit under ~254 MiB (2 MiB is reserved).

## 3. RTL AISA limits and the narrow-address compile mode

The RTL `SIMTCore` implements the AISA v1 subset but **faults on the 64-bit
ALU ops** (`IMAD.WIDE`, `IADD64`, `ISUB64`, `SETP.EQ64`) and on 64/128-bit
memory widths (`TYP_U64`, `TYP_128`).  The SPIR-V compiler previously emitted
`IMAD.WIDE` for every dynamically indexed storage-buffer access, so stock
`vecadd` faulted with status bit 2 set.

`aurora::CompileOptions::narrow_addresses` switches those two lowering sites to
a 32-bit `IADD` on the address low word.  It is safe because every simulator
image address fits in 32 bits (the relocation above), so the add cannot carry
into the high word.  The ICD sets this automatically when the device uses
`SimBackend`; the compiler CLI exposes it as `--narrow-addresses`.

Everything else the compiler emits for the compute subset (`S2R`, `LDC`,
`LDG.U32`/`STG.U32`, `IADD`, `IMAD`, `SETP`, `BRA`, `BRA.P`, `EXIT`, FP
add/mul/mov, …) is in the RTL subset.  64-bit and 128-bit vector loads/stores
(`TYP_U64`/`TYP_128`) still fault and are not supported by this backend.
Before launching the simulator the backend scans the AISA words and rejects
`IMAD.WIDE`/`IADD64`/`ISUB64`/`SETP.EQ64`, 64/128-bit memory accesses and
TEX/MMA/SYS instructions with a diagnostic naming the offending
`code word N (pc …)`; such a kernel would otherwise fault inside the RTL.

## 4. How a dispatch runs

1. Validate the launch: 1-D grid/block, ≤128 threads, ≤65535 workgroups,
   ≤32 KiB shared memory, code ≤512 KiB, 8-byte-aligned entry, non-empty
   constant bank.  Rejections are `FaultCode::IllegalInstruction` with an
   explanatory message; nothing is silently clamped.
2. Build `image.bin` (relocated allocations + code + constant bank).
3. Emit `script.sim` with one line:
   `L <code> <grid> <block> <const> <entry>` — `L` performs a 1-D grid launch
   and waits for `STATUS.done`.  `LF` is the fragment-shader variant and is not
   used for compute.
4. Run `aurora_sim --image … --script … --save device.bin` with stdout/stderr
   captured to `sim.log`.  `AURORA_SIM_TIMEOUT_MS` (default 300000) bounds the
   wall clock; `AURORA_SIM_MAX_CYCLES` is forwarded as `--max-cycles`.
5. Check exit status and the final `status=0x…` word (bit1 done, bit2 fault),
   parse the kernel cycle count from `script: kernel done in N cycles`, reload
   `device.bin` and copy allocations back.
6. Log one line and return:
   `aurora-sim: kernel 'main': 16 workgroup(s) x 64 thread(s), cycles=19437, image=2109440 bytes`

Failures are reported as `VK_ERROR_DEVICE_LOST` with the AISA fault code and
the tail of `sim.log`.  The image/script/log are kept on failure for debugging.

## 5. Build and simulator discovery

The backend is built by default:

```sh
cd /path/to/aurora-gpu
sw/vulkan/scripts/fetch-vulkan.sh
cmake -S sw/vulkan -B build/vulkan            # AURORA_VK_SIM_BACKEND=ON
cmake --build build/vulkan -j"$(nproc)"
```

| CMake option / variable | Meaning |
|---|---|
| `-DAURORA_VK_SIM_BACKEND=ON/OFF` | compile the backend (default `ON`; `OFF` still builds, `sim` selection then fails with a clear message) |
| `-DAURORA_SIM=<path>` | exported to the two sim tests as `AURORA_SIM` |
| target `aurora_sim_rtl` | runs `scripts/build_sim.sh` in the repository root (needs the `.tools` sbt/verilator toolchain) |

A plain Vulkan build does **not** need the RTL simulator; only the two
`*_sim` tests do.  At runtime the simulator path is resolved in this order:

1. `$AURORA_SIM` (fails loudly if set but not executable),
2. `$PWD/build/obj_dir/aurora_sim`,
3. `<repository>/build/obj_dir/aurora_sim` (recorded by CMake at configure time).

If none exists, `vkCreateDevice` fails with a message listing every path it
tried and telling you to run `make sim` (or the `aurora_sim_rtl` target).

To build the simulator from a clean checkout:

```sh
make sim          # scripts/env.sh + scripts/build_sim.sh → build/obj_dir/aurora_sim
```

## 6. Tests

```sh
cmake -S sw/vulkan -B build/vulkan -DAURORA_SIM=$PWD/build/obj_dir/aurora_sim
cmake --build build/vulkan -j"$(nproc)"
ctest --test-dir build/vulkan -R 'demo_vecadd_sim|demo_saxpy_sim|sim_backend_unit' \
      --output-on-failure
```

| Test | What it does |
|---|---|
| `demo_vecadd_sim` | runs `aurora_vk_demo vecadd.spv` through the **system loader** with `AURORA_VK_BACKEND=sim`; checks the SimBackend device name, `phase 1 vecadd: PASS (1024 elements`, `demo: PASS`, and reports the RTL cycle count |
| `demo_saxpy_sim` | same for `saxpy.spv` (4-iteration shader loop) |
| `sim_backend_unit` | links the ICD libraries directly: compiles `vecadd.spv`, builds the constant bank, dispatches twice through `SimBackend`, verifies 1024/1024 results each time (host-visible updates + new push constants), and checks that oversized blocks / 2-D grids are rejected |

All three exit 77 (CTest "skipped") when no simulator is available, so a Vulkan
build without the RTL still passes `ctest`.  Expected output on the default RTL
configuration:

```
demo_vecadd_sim:  phase 1 vecadd: PASS (1024 elements, C = 2*A + B)
                  aurora-sim: kernel 'main': 16 workgroup(s) x 64 thread(s), cycles=19437
demo_saxpy_sim:   phase 1 saxpy loop: PASS (1024 elements, y = 2*x)
                  aurora-sim: kernel 'main': 16 workgroup(s) x 64 thread(s), cycles=46061
sim_backend_unit: test_sim_backend: PASS (… checks, 16 workgroups, 19437 cycles, 1024/1024 elements)
```

Cycle counts are properties of the RTL, not the backend: they change whenever
`hw/` or the compiler output changes.

### Manual run

```sh
export AURORA_VK_BACKEND=sim
export AURORA_SIM=$PWD/build/obj_dir/aurora_sim
export VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json
build/vulkan/aurora_vk_demo build/vulkan/shaders/vecadd.spv
build/vulkan/aurora_vk_demo build/vulkan/shaders/saxpy.spv saxpy
```

```
physical device: Aurora GPU (AISA SimBackend)
apiVersion: 1.3.0, driverVersion: 0x00000001
aurora-sim: kernel 'main': 16 workgroup(s) x 64 thread(s), cycles=19437, image=2109440 bytes
phase 1 vecadd: PASS (1024 elements, C = 2*A + B)
phase 2 fill/update/copy: PASS (1024 elements)
demo: PASS
```

The `test_sim_backend` unit test can also be run directly with
`AURORA_SIM=… build/vulkan/test_sim_backend`.

## 7. Performance expectations

`aurora_sim` is a Verilator model of two compute units (4 warps × 32 lanes
each) and is roughly **10^4 RTL cycles per second** of wall time.  Measurements
on the default RTL configuration (one dispatch, including the 256 MiB image
round trip):

| Kernel | RTL cycles | Wall time |
|---|---|---|
| `vecadd`, 16 workgroups × 64 threads | 19,437 | ≈1.4–2.0 s |
| `saxpy`, 16 workgroups × 64 threads (4-iteration loop) | 46,061 | ≈3–4.5 s |

Rough model: `wall ≈ cycles / 10,000` seconds plus ≈0.2–0.5 s for writing and
reloading the 256 MiB device image.  A 10^6-cycle kernel therefore takes a
couple of minutes; a 10^7-cycle kernel hits the simulator's default 20M-cycle
budget and is impractical.  This backend is for functional validation on the
RTL, **not** a performance path: use `RefBackend` for fast iteration and the
`tests/` Python model/`aurora_run` for ISA-level checks.

Useful environment knobs:

| Variable | Effect |
|---|---|
| `AURORA_SIM` | simulator executable |
| `AURORA_SIM_WORKDIR` | directory for `image.bin`/`script.sim`/`device.bin`/`sim.log` (default: `mkdtemp` under `$TMPDIR`) |
| `AURORA_SIM_KEEP=1` | keep the workdir files of successful runs (failures are always kept) |
| `AURORA_SIM_VERBOSE=1` | print the full simulator log to stderr |
| `AURORA_SIM_TIMEOUT_MS` | wall-clock limit per dispatch (default 300000) |
| `AURORA_SIM_MAX_CYCLES` | forwarded to `aurora_sim --max-cycles` (default 20,000,000) |

## 8. Limitations and known gaps

| Area | Limit |
|---|---|
| Graphics | `vkCreateGraphicsPipelines` returns `VK_ERROR_FEATURE_NOT_PRESENT` on `SimBackend`: the backend implements compute only. The RTL top's rasterizer/ROP is reached by the non-ICD `tests/graphics/` demos, not by the ICD. The `aurora_vk_triangle` demo does not expect pipeline-creation failure and aborts after reporting the error. |
| Dispatch shape | 1-D only: `grid = gx × 1 × 1`, `block = n × 1 × 1` (the RTL has a single GRID and BLOCK register).  Multi-dimensional dispatches are rejected. |
| Workgroup size | ≤128 threads (4 warps × 32 lanes).  Larger blocks are rejected because the RTL would silently drop the extra threads. |
| Grid | ≤65535 workgroups (16-bit `GRID` register). |
| Shared memory | ≤32 KiB; barriers work (warp-synchronous release); 32-bit `ATOMS`/`ATOM`/`RED` exist in the RTL, but the Vulkan compiler subset does not emit them.  The RTL `MMAUnit` implements both INT8 `MMA.M16N8K16` and `MMA.M16N8K16.F16`; the Vulkan cooperative-matrix lowering still runs on the reference backend because the `SimBackend` staging sequence is not implemented yet. |
| Memory ops | 32-bit and smaller loads/stores only.  64/128-bit (`vec2`/`vec4` at 8/16 bytes per thread) memory operations fault in the RTL; 64-bit ALU ops are avoided by the narrow-address compile mode. |
| Bounds checking | The RTL does not bounds-check against Vulkan allocations.  An out-of-range access lands somewhere in the 256 MiB image; only live allocations are copied back, so corruption can be silent.  `RefBackend` remains the bounds-checked reference. |
| Concurrency | Every dispatch is a synchronous `fork`/`exec` of `aurora_sim`; no queue overlap, no async compute. |
| Memory scale | 254 MiB usable (2 MiB reserved); every dispatch moves the full 256 MiB image. |
| Relocation | Device addresses embedded in buffer *contents* are stale after relocation.  Not observable through the supported Vulkan subset. |
| Compiler subset | Unchanged: no images/samplers, atomics, 64-bit integers, function calls, or divergent control flow (AISA v1 uniform-control-flow rule), now enforced by the LLVM front-end. The RTL's 32-bit atomics are reachable from hand-written AISA kernels and `tests/run_atomics_sim.py`. |

## 9. Files

| Path | Purpose |
|---|---|
| `sw/vulkan/src/backend/sim_backend.cpp` | relocation, constant-bank rewriting, script generation, `aurora_sim` process management, copy-back |
| `sw/vulkan/include/aurora/backend.hpp` | `Memory::regions()`, `DispatchResult::cycles`, backend capability flags, `make_sim_backend` |
| `sw/vulkan/src/icd/icd.cpp` | `AURORA_VK_BACKEND` selection, physical-device naming, narrow-address compile option, graphics rejection |
| `sw/vulkan/include/aurora/compiler.hpp`, `sw/vulkan/llvm/llvm_ir_to_aisa.cpp` | `CompileOptions::narrow_addresses` |
| `sw/vulkan/tools/spirv2aisa_main.cpp` | `--narrow-addresses` CLI flag |
| `sw/vulkan/tests/run_sim.sh` | loader-level CTest driver (`demo_vecadd_sim`, `demo_saxpy_sim`) |
| `sw/vulkan/tests/test_sim_backend.cpp` | direct backend unit test (`sim_backend_unit`) |

Related docs: [`05-vulkan.md`](05-vulkan.md), [`04-driver-api.md`](04-driver-api.md),
[`08-build.md`](08-build.md), and [`../sw/vulkan/README.md`](../sw/vulkan/README.md).
