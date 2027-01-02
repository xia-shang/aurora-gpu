# Vulkan on the Aurora RTL simulator (`SimBackend`)

Status: **implemented and verified for the compute subset and, since G6, for a
64×64 triangle/cube graphics slice** (a bring-up fragment, not a production
backend).  The existing Vulkan ICD (`sw/vulkan`) can execute both subsets on
the Verilator RTL model (`build/obj_dir/aurora_sim`) instead of the host
`RefBackend`.  The `vecadd`, `saxpy` and plain `matmul` demos run end-to-end
through the system Vulkan loader and verify 1024/1024/256 elements on the RTL.
`vkCmdDraw`/`vkCmdDrawIndexed` now
lower to the A20 rasterizer, the AISA vertex/fragment stages and the ROP
(§5); a draw outside the documented subset fails loudly instead of silently
falling back to the host rasterizer.  Vulkan 1.3 `copy_commands2` copy/blit
commands run on the same SimBackend memory image, explicit 4×/8× colour
resolves execute the real RTL ROP resolve job, and the bounded 2,336-byte
RefBackend/RTL copy/resolve dump is byte-identical (§5.10).  G5.xb promotes the
bounded buffer-device-address/`buffer_reference` scalar/vector path to the RTL
SimBackend/narrow-address mode, with exact feature/pipeline gating and loud
rejection of unsupported pointer graphs/arithmetic/atomics (§2, §3).  The non-ICD
`tests/graphics/` demos still
drive the raw stage scripts directly.  The LLM feature set
(FP16, 16/8-bit storage, INT8 dot) is **not** part of the RTL test matrix: the
RTL AISA build has no `F2F.F16`/`FADD.F16`/`FMUL.F16` units, so the FP16 GEMV
path is RefBackend-only; run the LLM demo and feature tests with the default
backend.  `VK_KHR_cooperative_matrix` is still RefBackend-only: the RTL `MMAUnit`
implements both INT8 `MMA.M16N8K16` and `MMA.M16N8K16.F16`, and the 64-bit
`LDS.64`/`STS.64` staging width exists in the RTL LSU (shared 128-bit is
unsupported and faults), but the Vulkan
`SimBackend` does not yet emit the cooperative-matrix staging sequence.  The
reference backend remains the executor until that lowering lands (stretch
item, docs/mma.md §11).

The remaining production backend gates (geometry, cooperative matrix on the
RTL, CTS) are G5/G6 in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan)
and V5 in [`14-verification-plan.md`](14-verification-plan.md). This document
does not claim them.

```
Vulkan app
   │  libvulkan.so.1 (system loader)
   ▼
libvulkan_aurora.so                     ← unchanged ICD object model
   │  SPIR-V → AISA (narrow 32-bit addressing for the RTL)
   │  graphics: host attribute fetch + varying interpolation, then
   │            VS → A(assemble+raster) → FS → O scripts (see §5)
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
export AURORA_SIM=/path/to/build/obj_dir/aurora_sim   # optional, see §6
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
| `0x00200000 …` | every live allocation, sorted by device address, 64-byte aligned |

The relocation order is deterministic for a given set of allocations, so all
image addresses stay below 2 MiB + allocation bytes and therefore below 2^32.
Descriptor-table entries (`0x100 + 16·slot`) are rewritten from host address to
image address; every other constant-bank byte (grid/block headers, shared
memory size and the 256-byte push-constant block) is copied verbatim.  The
graphics staging bases (`GRAPHICS_IN_BASE`/`GRAPHICS_OUT_BASE`) are relocated
the same way, but their strides are copied unchanged.  The shader code is
untouched.

After a successful run, `device.bin` (a full 256 MiB image) is mapped and each
live allocation is copied back to host memory, so `vkMapMemory` observes GPU
writes.  Consequences:

- **Host-visible contents are respected**: the snapshot is uploaded at the
  start of every dispatch, and every dispatch writes results back.
- **Per-dispatch full-image copy**: the simulator's only reliable result path
  is `--save`, so every dispatch writes and reads 256 MiB.  This dominates the
  runtime of small kernels (see §8).
- **Buffer device addresses (G5.xb).**  The default relocation above is
  unchanged for devices that do not enable `bufferDeviceAddress`.  When the
  RTL SimBackend device enables the `bufferDeviceAddress` feature (with
  `VK_KHR_buffer_device_address`), `Memory` switches to its deterministic
  image-address mode: every `vkAllocateMemory` allocation receives a 16-byte-
  aligned 64-bit device address inside `[0x00200000, 256 MiB)` and is placed at
  that same offset in the simulator image.  `vkGetBufferDeviceAddress` values
  stored in buffers or push constants are therefore directly valid RTL memory
  addresses and need no pointer-graph rewrite; the host bytes remain behind
  `Memory::host_pointer`/`vkMapMemory`.  Live allocation addresses are stable
  until released (first-fit reuse may assign a freed address to a new
  allocation); each allocation consumes address space equal to its requested
  alignment and size, and the per-dispatch image must still fit under 254 MiB.
  Compute `PhysicalStorageBuffer` loads/stores are checked against the live
  allocation window with natural alignment; null/low/out-of-window/misaligned
  addresses trap loudly instead of wrapping modulo 256 MiB.  There is no
  rewrite of arbitrary host pointers smuggled through `vkCmdUpdateBuffer`, no
  generic BDA pointer graph/loop/atomics claim, and graphics BDA is rejected.
- Device memory used per dispatch must fit under ~254 MiB (2 MiB is reserved).

## 3. RTL AISA limits and the narrow-address compile mode

The RTL `SIMTCore` implements the AISA v1 subset plus the bounded 64-bit
integer ALU slice (the v1 `IMAD.WIDE`, `IADD64`, `ISUB64`, `SETP.EQ64` words
and class-7 `LEA.64`, `AND64..MOV64`, `SETP.*64`, `SEL64`, `SEXT64/ZEXT64`)
and the bounded G2.8 narrow-address scalar 64-bit memory slice: naturally
aligned non-atomic global/shared `LDG.U64`/`STG.U64`/`LD.U64`/`ST.U64` and
`LDS`/`STS`/`LDS.64`/`STS.64` loads/stores, split into two little-endian
32-bit word transactions per lane (low word at the lower address), with
predication, divergence, aligned/misaligned fault checks and 64-bit line
coalescing for aligned global accesses. G2.9 adds compiler lowering for
scalar 64-bit shared loads/stores (`int64_shared`: dynamic shared index,
divergence/barrier, `LDS.64`/`STS.64`); G2.9b adds all eight 64-bit atomic
selectors for global `ATOM`/`RED` and shared `ATOMS` (`ADD/MIN/MAX/AND/OR/
XOR/EXCH/CAS`, `.U64`/`.S64` signed MIN/MAX, atomic little-endian word-pair
RMW through LSU/SharedMem/L1D/L2/backing memory).  G2.10 adds bounded
128-bit global vector memory: naturally 16-byte-aligned `LDG.128`/`STG.128`/
`LD.128`/`ST.128` (`typ=7` on global `LDG`/`STG`/`LD`/`ST`) split/merge as
four little-endian 32-bit word transactions in aligned even four-register
GPR windows (stores may use even uniform UR windows), with code-1/2/3 fault
checks, predication/divergence and 128-bit global line coalescing; whole
`<4 x i32>`/`<4 x float>` storage-buffer loads/stores lower to
`LDG.128`/`STG.128` and execute on both backends.  In the narrow-address
Vulkan/SimBackend contract, shared/constant 128-bit memory (`LDS`/`STS`/`LDC`
with `typ=7`), 16-byte atomics and the unimplemented class-7/TEX/MMA encodings
are still rejected/fault loudly.  The SPIR-V compiler keeps emitting
`IMAD.WIDE` in its default wide-address mode, which now also executes; the ICD
still selects the narrow-address mode for `SimBackend` for unchanged existing
behavior.

`aurora::CompileOptions::narrow_addresses` switches dynamic descriptor address
lowering sites to a 32-bit `IADD` on the address low word.  It is safe because
every simulator image address fits in 32 bits (the relocation above), so the
add cannot carry into the high word.  The ICD sets this automatically when the
device uses `SimBackend`; the compiler CLI exposes it as `--narrow-addresses`.
`PhysicalStorageBuffer`/`buffer_reference` pointers are deliberately outside
that 32-bit shortening: even in narrow-address mode they stay a full 64-bit
GPR pair, `inttoptr`/`ptrtoint` copy both words, dynamic `OpAccessChain`
indexing uses the existing 64-bit `IMAD.WIDE` word (constant offsets use the
instruction immediate or `IADD64`), and 64-bit/128-bit scalar/vector loads and
stores lower to `LDG.U64`/`STG.U64`/`LDG.128`/`STG.128`.  No new ISA word is
added; the RTL's existing 64-bit ALU and memory slice executes the result.

Every physical load/store is wrapped by a compiler-emitted guard built from
existing words (`LDC`, unsigned 64-bit `SETP`/`SEL64`, `IADD64`/`ISUB64`,
`AND`, `BSSY`/`BRA.P`/`BSYNC`, `TRAP`).  The guard requires natural alignment
and checks `[addr, addr+size)` against the contiguous live-allocation window
published by the ICD at the additive constant-bank offsets `BDA_VALID_BASE`
(`0x1c10`) and `BDA_VALID_LIMIT` (`0x1c18`); direct compiler/backend launches
can publish their own window (SimBackend fills it from `Memory::regions()` when
left zero, and a zero limit disables only the range check for direct callers,
never alignment).  Failures execute `TRAP` (fault code 6) on both RefBackend and
RTL.  This is a bounded window guard, not per-allocation
a bounded live-allocation window check (the descriptor-range/per-component
`robustBufferAccess2` guards are compiler-level and execute on the same RTL
words), and does not add an MMIO window or change the default constant-bank
layout (the fields were previously unused).

Supported BDA forms on the RTL path are compute scalar/vector
`PhysicalStorageBuffer` loads/stores, constant/dynamic `OpAccessChain`
field/array offsets, one-hop pointer load/store and explicit
`OpConvertPtrToU`/`OpConvertUToPtr`/`OpBitcast` address round-trips, including
divergent lane-0 blocks.  `OpPtrAccessChain`/`OpInBoundsPtrAccessChain`,
pointer comparisons/differences, pointer phis (generic pointer graphs/loops),
`PhysicalStorageBuffer` atomics, misaligned constant offsets and BDA graphics
pipelines are rejected loudly at compile/pipeline creation.  These gaps are
intentional: the RTL path does not claim generic BDA pointer graphs, barriers
or atomics.

The graphics stages use the same mode.  Their staging pointer is
`base + invocation × stride`, where both the base and the stride come from
the constant bank (`GRAPHICS_IN/OUT_BASE`, `GRAPHICS_IN/OUT_STRIDE`); in
narrow mode that is an `IMAD` on 32-bit words instead of `IMAD.WIDE`.  Reading
the stride at run time keeps the record layout a launch-time choice (the RTL
path uses 16-byte float fragment colours and packs the ROP's RGBA8 source word
on the host).

Everything else the compiler emits for the compute subset (`S2R`, `LDC`,
`LDG.U32`/`STG.U32`, scalar `LDG.U64`/`STG.U64`, `IADD`, `IMAD`, `SETP`,
`BRA`, `BRA.P`, `EXIT`, FP add/mul/mov, the bounded 64-bit integer ALU
words, …) is in the RTL subset.  The scaled 64-bit global memory contract is
non-atomic: each aligned 8-byte access is two 32-bit word transactions, so
concurrent access to the same 8 bytes can observe mixed halves; full 128-bit
atomicity is not provided.  The bounded 128-bit global memory contract is
likewise explicitly non-atomic: four independent 32-bit word transactions per
lane in an aligned even four-register GPR window (stores may read a UR
window), natural 16-byte address alignment, little-endian low word at the
lower address, active-lane misalignment faults code 2, malformed windows/
shared-or-constant `typ=7`/16-byte atomics code 1, and aligned out-of-range
bounds code 3; inactive lanes neither access nor fault.  The 64-bit
global/shared atomics are single atomic 8-byte RMWs with natural 8-byte
alignment (code 2 otherwise); all eight selectors are supported for global
`ATOM`/`RED` and shared `ATOMS` (`.U64`/`.S64` MIN/MAX), while 16-byte
atomics, malformed pairs/modifiers and unsupported encodings fault/reject
code 1.  Shared/constant 128-bit forms and malformed windows are rejected by
the backend's pre-launch AISA scan with a diagnostic naming the offending
`code word N (pc …)` (or fail loudly in RTL).  Before launching the simulator
the backend scans the AISA words and rejects shared/constant 128-bit accesses,
malformed 128-bit windows, 16-byte atomics, async copies, TEX/MMA instructions
and unimplemented SYS opcodes; such a kernel would otherwise fault inside
the RTL.

## 4. How a dispatch runs

1. Validate the launch: bounded 3-D grid/block (grid axes 1..65535, total
   workgroups 1..2^32-1; block axes 1..128 and total ≤128 threads), ≤32 KiB
   shared memory, code ≤512 KiB, 8-byte-aligned entry, non-empty constant
   bank.  Rejections are `FaultCode::IllegalInstruction` with an explanatory
   message; nothing is silently clamped.
2. Build `image.bin` (relocated allocations + code + constant bank).
3. Emit `script.sim` with one line:
   `L <code> <grid> <block> <const> <entry>` for a legacy 1-D launch, or
   `L3 <code> <gx> <gy> <gz> <bx> <by> <bz> <const> <entry>` for a 2-D/3-D
   shape (per-axis host registers `GRID_X..BLOCK_Z` at `0x1664..0x1678`).
   Both wait for `STATUS.done`; the 1-D script/register path is unchanged.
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

## 5. Graphics on the RTL (G6)

Status: **implemented and verified for the triangle/cube subset at 64×64**
(`demo_triangle_rtl`, `demo_cube_rtl`).  With `AURORA_VK_BACKEND=sim`,
`vkCmdDraw` no longer runs the host software rasterizer: both shader stages,
the A20 fixed-function rasterizer and the ROP execute on the RTL model.  The
subset is bounded by what the A20 RTL actually implements; a draw outside it
fails loudly (see §5.4) and nothing is silently re-rendered on the host.

### 5.1 What runs where

| Stage | Executes on | Notes |
|---|---|---|
| Input attribute fetch | host | attributes → canonical 16-byte-per-location record (no primitive work) |
| Vertex shader | **RTL** | AISA kernel via `L`; `GRAPHICS_IN/OUT_BASE` + `STRIDE` |
| Primitive assembly (lists/strips/fans), optional UINT8/UINT16/UINT32 index fetch, primitive restart for indexed strips/fans and feature-enabled list/adjacency-list topologies, near/far + guard-band clip, user `ClipDistance` plane clipping and `CullDistance` discard (up to 8 combined planes, Q16.16 vertex distances), culling, perspective divide, viewport transform, provoking vertex | **RTL** | `PrimitiveAssembler`, driven by the `A` script command (G6.1/G6.1b/G6.1c); indexed draws fetch indices in the assembler |
| Rasterization (coverage) | **RTL** | `A`/`R`; 128-byte legacy or 192/256-byte extended triangle/point/line records → multi-line fragment records (line 0 64 bytes, optional MSAA/derivative lines, final block 2/3 extension line; 64..256 bytes), scanned as 2×2 pixel quads with a partial-quad mask at box/viewport edges. Lines: width 1 diamond-exit, widths 1..8/16-step fixed-point butt-capped rectangle |
| MSAA (G6.5/G6.5h/G6.5i) | **RTL** | fixed-pattern 4×/8× sample coverage in the 2×2 scan; one fragment per covered pixel with a 4-/8-bit coverage mask and four/eight per-sample depths in the second 64-byte line. With `RASTER_SAMPLE_SHADING=1` (`sampleShadingEnable`) the rasterizer shades the lowest `N = max(1, ceil(minSampleShading * samples))` covered sample ids (or all with `N=0`): depth and smooth/noperspective/centroid varyings are evaluated at each selected sample position, coverage is that sample's bit, the lowest selected sample's record also owns the remaining unshaded covered samples (replicated colour/depth), and side-record words 25/26 carry the selected sample id and full pixel coverage for `gl_SampleID`/`gl_SampleMaskIn`. `RASTER_SHADED_SAMPLES` (`0x052c`) selects `N` (1..samples; 0 = all); `RASTER_INTERP` bits 4/5 select averaged centroid interpolation for RTL varying blocks 0/1 and bits 10/11 select it for G6.2e blocks 2/3 (rounded Q16.16 average of the covered sample positions; full coverage equals the pixel centre; sample shading overrides with the selected sample position). `ROP_ALPHA_TO_COVERAGE` (`0x04ac`) and `ROP_ALPHA_TO_ONE` (`0x04b0`) gate 4×/8× MSAA fragment jobs with the ordered target-0 alpha threshold mask and format-max source alpha before blend/store |
| Derivatives (G6.2d/G6.5i/G6.6f/G6.2e) | **RTL** | `ddx`/`ddy` for the first two interpolated varying blocks (blocks 0/1) in a 64-byte derivative line: byte 64 at 1× or byte 128 after the MSAA side line at 4×/8× (offsets unchanged when the G6.2e block 2/3 extension line is present, because that line is appended last), as forward differences of the unqualified interpolation plane to the helper-extrapolated `(x+1, y)`/`(x, y+1)` anchors at the pixel-centre anchor (non-sample-shaded) or selected-sample anchor (sample-shaded/fractional). Centroid qualifiers do not change the derivative plane; the fragment shader reads the derivative line through the staging derivative area. G6.6f reserves this area for `OpImageSampleImplicitLod`/`OpImageSampleDrefImplicitLod` even when the shader never spells out `dFdx`, lowers the sample to `TEX.GRAD` and lets the TMU select the mip. Derivative requests for flat/non-input expressions reject at pipeline creation and for the third/fourth non-flat locations reject loudly at draw validation |
| Varying interpolation | **RTL** (up to four non-flat locations, G6.2e) | the assembler carries four signed Q8.24 attributes per vertex per block: 128-byte record for ok/block0 only, 192-byte record for blocks 0/1 (second block at bytes 96..143), and 256-byte record for blocks 0..3 (blocks 2/3 at bytes 144..239 plus the flat/primitive trailer at 240..255). The rasterizer emits perspective-correct 1/w (fragment word 5), RTL-interpolated depth (word 2), inline blocks 0/1 in line 0 words 8..15, and G6.2e blocks 2/3 in a final 64-byte extension line (bytes 0..15 block 2, bytes 16..31 block 3, zero padding) when the 256-byte record is selected. Each block is smooth, noperspective or averaged centroid (rounded Q16.16 average of the covered sample positions when MSAA is active, full coverage equals the pixel centre, overridden by the selected sample position under sample shading) per the pipeline metadata; flat inputs still use the provoking payload. Existing ≤2-block records/strides are unchanged; 3/4-block records are 128/192/256 bytes (line 0 + optional MSAA line + optional derivative line + final extension line), and 5+ non-flat locations or unsupported varying precision reject loudly at pipeline creation |
| Scissor | **RTL** | `RASTER_SCISSOR_*` (`0x0500..0x050c`); signed offset + non-negative extent (G6.2) |
| Fragment shader | **RTL** | AISA kernel via `L`; canonical fragment input staging, including an optional 16-byte sample-builtins block (`gl_SampleID`, `gl_SamplePosition`, `gl_SampleMaskIn`) and a sample-mask output slot for `gl_SampleMask` when the shader uses them |
| Early-Z + Hi-Z (G6.3/G6.3b/G6.3c/G6.3e/G6.3f) | **RTL** | before the fragment-shader pass the ICD runs an `O` job with `earlyZ=1` and (by default) `hizEnable=1` for monotone compares: the ROP rebuilds a job-local conservative pyramid (8×8 base plus 16×16 and 32×32 reductions over every stored sample) from the current depth attachment, stores bounded per-tile masked stencil min/max when stencil is enabled on an invariant D24S8/D32S8 state, conservatively rejects whole tiles for monotone LESS/LEQUAL/GREATER/GEQUAL only when every covered unmasked sample fails depth or the tile stencil metadata proves every stored stencil value fails, then per-sample-exact-tests uncertain tiles and compacts survivors (64-byte 1× records, 128-byte two-line 4×/8× records) in place. All eight depth compares are exact early-Z point tests; non-monotone compares fall back to that path loudly, and NOTEQUAL with same-draw depth writes defers loudly. Stencil-aware early-Z applies the per-sample or per-pixel stencil compare/read mask on D24S8/D32S8 when the attachment is invariant (write mask 0 or all ops KEEP). The FS launches only `ceil(shaded/32)` workgroups. No clear/resolve; the normal `O` still writes colour/depth/stencil (late-Z policy) |
| Depth bounds/clamp/bias (G6.3b/G6.3e) | **RTL** | inclusive `minDepthBounds`/`maxDepthBounds` in 1× and per-sample 4×/8× early-Z and the late ROP; constant depth bias applied once in raw storage units before bounds/depth/write; `depthClampEnable` skips the assembler near/far depth clip planes and clamps z into the sorted viewport `[min(n,f),max(n,f)]` range (which may lie outside [0,1] with `VK_EXT_depth_range_unrestricted`; fixed-point attachments saturate into the bounded 24-bit depth domain and out-of-range D32 viewport/clear requests reject loudly); with `VK_EXT/KHR_depth_clamp_zero_one` enabled the bounded ICD staging clamps `FragDepth` to `[0,1]` (composing viewport clamp first when `depthClampEnable` is set) and rejects unrepresentable unrestricted/bias/multiviewport combinations loudly; `VK_EXT_depth_clamp_control` static/dynamic viewport/user-defined clamp ranges are applied in the same bounded ICD staging (user ranges outside active viewport ranges reject loudly, no RTL source change); `VK_EXT_depth_clip_control` `negativeOneToOne` moves the near plane to `z >= -w` and maps NDC z `[-1,1]` to `[0,1]` before the viewport min/max transform (defaults bit-exact). Non-zero slope bias is rejected loudly; bounds/bias are supported at 1×/4×/8× |
| float → RGBA8 conversion | host | the AISA fragment ABI writes float; the ROP consumes packed RGBA8 |
| Depth test/write, stencil, colour mask/blend/format | **RTL** | `O` + the ROP v2 window (`0x0400`); the ICD selects the G6.8 formats/blend/stencil/fast-clear from the Vulkan pipeline and render pass (§5.9) |
| D32 float ↔ 24-bit depth | host | the ICD path quantises the RTL-interpolated 24-bit depth to/from D32 at the attachment boundary |

**Memory translation contract (A4a/A1e).** The ICD/SimBackend graphics path
above runs in the legacy physical address mode by default (`MMU_ENABLE=0`,
`CP_CTX_PT_ENABLE=0`), and every existing 1x/4x/8x RTL graphics output is
unchanged. The raw RTL script path (`A`/`R`/`O` and CP DRAW/DISPATCH) also
supports opt-in Sv39 graphics translation: with a CP ring context's
`CP_CTX_PT_ENABLE/SATP_LO/SATP_HI/VMID` set, or with all CP rings disabled
and the global `MMU_ENABLE`/`MMU_SATP_*` window programmed, the top-level
`GfxMemTranslator` translates the rasterizer vertex/fragment/count pages, ROP
fragment/colour/depth/stencil/resolve/clear/query pages and
primitive-assembler index/vertex/triangle/TV/count pages. Legacy physical
addresses remain a zero-latency combinational pass-through when translation
is disabled. There is no Vulkan/ICD page-table submission API yet: the ICD
continues to build contiguous physical allocations and raw stage scripts; a
translated graphics job is a raw RTL/ABI contract (`docs/cp-abi.md` §9.12,
`docs/mmu-integration.md` §3.8). Unsupported translation attributes (128-bit
graphics attributes are not part of this line-based contract; an atomic
sideband on a graphics port faults code 9), reserved PTEs, noncanonical VAs
and bad `satp` modes are rejected loudly rather than silently falling back to
identification. The ICD keeps rejecting shared/constant 128-bit memory and
other unsupported AISA encodings before launch (§3).

The A20 rasterizer (`hw/src/main/scala/aurora/Rasterizer.scala`) samples pixel
centres with 16.16 edge functions.  Since the G6.2 first increment it applies
the Vulkan top-left fill rule: edges are evaluated in the canonical
positive-area direction, so both windings produce the same coverage and a
pixel centre on a shared edge belongs to exactly one triangle.  It also
intersects a scissor rectangle (signed offset, non-negative extent) with the
viewport before the scan.  The second G6.2 increment scans 2×2 pixel quads:
`curX`/`curY` are the even quad origin, each quad is evaluated as two 2-pixel
row masks, the rows are emitted in global row-major order, and pixels outside
the clamped bounding box are cleared in the partial-quad mask.  Coverage and
top-left ownership are therefore unchanged from the per-pixel scan.  When the
assembler ran in interpolation mode the rasterizer also computes area-scaled
barycentrics and writes perspective-correct 1/w (fragment word 5), inline
four-component Q8.24 blocks 0/1 (fragment words 8..11 and 12..15), and — when
G6.2e blocks 2/3 are present — a final 64-byte extension line carrying block 2
(bytes 0..15) and block 3 (bytes 16..31); each block is smooth or
screen-linear (noperspective) according to the pipeline metadata.  The
legacy 64/128/192-byte ≤2-block fragment records are unchanged.  No per-pixel
barycentric divide is needed because the area cancels in N/S.  The 24-bit
viewport depth is interpolated in the same scan (Vulkan viewport depth is
affine in screen space), so the ICD no longer maps NDC z on the host for the
supported RTL path.  With `RASTER_SAMPLES = 4` or `8` (G6.5) the same quad
scan evaluates the fixed sample positions and raises a pixel's quad bit when
any sample is covered; line 1 carries the 4- or 8-bit coverage mask and the
four/eight per-sample depths.  With `RASTER_SAMPLE_SHADING = 1` (4×/8× only;
other sample counts fault 2) the scan emits one record per selected covered
sample (`N = max(1, ceil(minSampleShading * samples))`, selected as the lowest
covered sample ids; `RASTER_SHADED_SAMPLES = 0` selects all), evaluating depth
and smooth/noperspective/centroid varying interpolation at that sample
position; side-record word 25 is the selected sample id and word 26 is the
full pixel coverage. For fractional shading the lowest selected sample's
record also carries the unshaded covered samples' bits in its coverage word
and replicates its depth/result to them, so every covered sample is updated
and the shader runs only N times per pixel. `RASTER_INTERP` bits 4/5 (and
G6.2e bits 10/11 for blocks 2/3) evaluate centroid varyings at the rounded
Q16.16 average of the covered sample positions for non-sample-shaded MSAA
(sample shading uses the selected sample position); centroid without the
matching block or missing block predecessors faults 2.  The ROP tests and
writes depth per sample, writes the per-sample colour in the target format
(RGBA8, RGB10A2, sRGB8_ALPHA8, or 64-bit RGBA16), and resolves N×→1× with the
exact per-format average.  With `RASTER_DERIV = 1` (G6.2d/G6.5i) the
rasterizer appends a 64-byte derivative line with `ddx`/`ddy` for blocks 0/1
(ddx0, ddy0, ddx1, ddy1) at byte 64 at 1× or byte 128 after the MSAA side
line at 4×/8×; the G6.2e block 2/3 extension line is appended last, so the
derivative offset and content are unchanged for 3/4-block jobs. Each value is
the forward difference of the same Q8.24 slot in fragment words 8..15 to the
`(x+1, y)` or `(x, y+1)` anchor at the pixel-centre (non-sample-shaded) or
selected-sample (sample-shaded/fractional) offset. A neighbour outside the
triangle is the Vulkan helper invocation: the interpolation plane is
extrapolated to that centre, a deterministic documented choice for
partial/edge quads. The G6.1 `PrimitiveAssembler` in front of it performs the
primitive work: it clips triangle lists against `0 <= z <= w` and a guard band
`|x|,|y| <= 2w`, culls back/front faces with the Vulkan winding rule, performs
the perspective divide and viewport transform in fixed point, and applies the
provoking-vertex rule to the flat payload. In interpolation mode it reads one
16-byte float attribute block per vertex, converts each to four Q8.24 words,
and moves the flat payload/primitive id to the record trailer; with a second
block it uses the 192-byte layout and with a third/fourth block the 256-byte
layout. The host still owns flat component forwarding and float→RGBA8
packing; scissor is not a host pass. The RTL still owns every pixel decision
it implements: top-left/scissor coverage, depth/1/w/varying interpolation,
fragment shading, depth comparison/write and the colour write mask.

### 5.2 One draw, four simulator passes

```
pass 1  L <VS code> <grid> <block> <const> <entry>       vertex shader
pass 2  L <EXIT> 1 1 <const> 0
        A <clip base> <vcount> <in stride> <tri base> <prim count> <tv base>
          <vp x> <vp y> <vp w> <vp h> <depth min> <depth max> <cull>
          <front ccw> <provoking> <guard> <payload offset>
          <frag base> <count addr> <w> <h>
          [<scissor x> <scissor y> <scissor w> <scissor h>
           [<attribute byte offset> [<second attribute offset>
            <interp mode> [<samples> [<derivative flag>
             [<sample-shading flag> [<shaded-sample count>]]]]]]
           [V <third attribute offset> <fourth attribute offset>]]
          [K <prim kind> <point size 16.16> [<line width 16.16>]]
          [C <clip offset> <clip count> <cull offset> <cull count>]
          [P <topology> <prim count> <indexed> <index base> <index format>
             <first index> <vertex offset> <vertex base index> [<restart>]]
pass 3  L <FS code> <grid> <block> <const> <entry>       fragment shader
pass 4  L <EXIT> 1 1 <const> 0
        O <frag base> <color base> <depth base> <count addr> <w> <h>
          <depth enable> <depth write> <depth func> <blend mode> <write mask>
          [color format depth format stencil enable stencil func stencil ref
           stencil read mask stencil write mask sfail zfail zpass stencil base
           clear mask clear color0 clear color1 clear depth clear stencil
           samples sample mask resolve base resolve enable
           early-Z count-out-address
           depth-bounds-enable bounds-min bounds-max depth-bias hiz-enable]
```

`<samples>` is 1 (default), 4 or 8.  `<interp mode>` bit0/bit1 select
noperspective for blocks 0/1, bit2/bit3 averaged centroid for blocks 0/1,
G6.2e bits 4/5 select noperspective for blocks 2/3 and bits 6/7 averaged
centroid for blocks 2/3 (rounded Q16.16 covered-sample average, MSAA
non-sample shading; sample shading overrides with the selected sample
position).  The optional `V` block supplies the G6.2e third/fourth attribute
offsets (non-zero selects the 256-byte triangle record and the final 64-byte
fragment extension line; third requires second, fourth requires third, and a
missing/duplicate/unaligned predecessor faults 2).  At 4×/8× the rasterizer
consumes the same triangle records and emits line 0 plus the MSAA side line
(and, when present, the derivative and final block 2/3 extension lines).  Without sample shading the fragment shader still runs once
per pixel; with `<sample-shading flag>` (or `RASTER_SAMPLE_SHADING = 1`) the
rasterizer emits one record per selected covered sample and the fragment
shader runs once per selected sample (sample-level workgroup count and ROP
writes). The optional `<shaded-sample count>` (0 = all, 1..samples) selects
the lowest N covered sample ids and replicates the first selected sample to
the remaining covered samples.
The ROP uses an N×4-byte-per-pixel depth array, N×4 or N×8-byte-per-pixel
colour arrays depending on the target format (RGBA16 is 8 bytes/sample), and
optional 1× colour/depth/stencil resolve outputs.  The optional tail tokens
after the resolve fields carry `alphaToCoverage`/`alphaToOne` for 4×/8× MSAA
fragment jobs (also exposed at host registers `0x04ac`/`0x04b0`).  The
alpha-to-coverage mask is computed from the target-0 source alpha in its
storage format: sample `s` survives iff `a * N >= (s + 1) * amax`; it
intersects the record coverage, pipeline sample mask and any `gl_SampleMask`
already applied before the ROP.  Alpha-to-one ORs each target's source alpha
field with its format maximum before blending; when both flags are set the
coverage mask uses the original alpha and blended/stored alpha becomes 1.0.
Each per-sample record uses its own source alpha under per-sample/fractional
shading, so replicated bits are gated by the record's threshold mask. The
flags apply uniformly to every MRT target (target-0 alpha only for coverage)
and only gate per-sample depth/stencil and colour writes; resolves see the
resulting sample words unchanged. Unsupported sample counts fault instead of
falling back to 1×; alpha flags on 1×, other counts, clear or early-Z jobs
fault 3 in the ROP (and are rejected before launch by the ICD/SimBackend). `<derivative flag>` (G6.2d) is 1 to append the derivative line; it is
only valid with `<samples> = 1` and requires interpolation mode. The optional
sample-shading flag is valid only with `<samples> = 4` or `8`; a non-zero
shaded-sample count without sample shading, a count above `<samples>`, centroid
with derivatives or without its interpolation block, 1× sample shading or a
derivative/sample-shading combination faults 2.

**Early-Z (G6.3/G6.3c/G6.3e/G6.3f).**  The ICD inserts one extra `O` job between the
rasterizer and the fragment shader for the supported 1× and fixed-pattern 4×/8×
paths. That job sets `ROP_EARLY_Z=1` and `ROP_EZ_COUNT_OUT=<count addr>`; the
ROP tests each 1× fragment once or, at 4×/8×, each covered sample in the record
coverage intersect the pipeline sample mask against its own per-sample depth
and (on D24S8/D32S8) stencil word, applies inclusive depth bounds, constant
bias and clamped depth per sample, compacts survivors in place in the fragment
buffer (both 64-byte lines at 4×/8×), and writes the survivor count. It never
writes colour, depth or stencil. A 4×/8× fragment survives iff at least one
covered sample passes; a record with no covered sample is dropped. The ICD then
launches the fragment shader over `ceil(shaded/32)` workgroups instead of
`ceil(rasterized/32)`, and the normal `O` still runs over the surviving records
and owns every write, so the image is unchanged. All eight depth compares are
exact per-fragment/per-sample point tests (G6.3f): `NEVER` rejects all,
`EQUAL`/`NOTEQUAL` test the exact stored compare value, and `ALWAYS` applies
bounds only. `NOTEQUAL` with same-draw depth writes is deferred loudly by the
ICD (an earlier passing write can change a later equality result); the ROP
Hi-Z path rejects non-monotone compares with fault 3. Stencil-aware early-Z
(D24S8/D32S8, both sample counts) supports all eight stencil compares and read
masks but is conservative: the stencil attachment must be invariant across the
pass (`stencilWriteMask == 0` or all three stencil operations `KEEP`), so a
rejected sample's late `sfail`/`zfail`/`zpass` operation is a guaranteed
no-op. Pipelines with mutating stencil ops, derivative-producing fragment
records and alpha-to-coverage/alpha-to-one pipelines (coverage derived after
shading) are deferred loudly to the late-Z ROP with a one-line diagnostic
instead of silently dropping writes/coverage; the ROP job itself faults 3 for
such configurations. D32/D32S8 fragment depths (1× and every 4×/8× sample
depth) are scaled once from the rasterizer's 24-bit domain into the ROP's full
32-bit domain before the early-Z pass and the hosted fragments/late ROP.

**Hi-Z (G6.3b/G6.3c/G6.3e/G6.3f).**  With `hizEnable=1` the early-Z `O` job first
rebuilds a job-local three-level pyramid from the current depth attachment
using the same ROP memory port: an 8×8 base min/max table (up to 256 entries,
128×128) plus 16×16 (up to 64 entries) and 32×32 (up to 16 entries) reductions.
At 4×/8× each tile bound covers every sample word of every pixel in the tile.
For invariant stencil states on D24S8/D32S8 (write mask zero or all ops KEEP)
the same bounded entries (80 bits) also carry the masked stencil min/max over
every stored pixel/sample stencil byte in the tile, reduced through all three
levels. The tables never cross jobs, so an attachment change or any earlier
depth write is automatically invalidated by the next build. A fragment checks
the coarsest level first and is skipped without a depth read only when every
covered, unmasked sample's final (biased) depth proves every depth in the tile
fails the compare: LESS/LEQUAL compare against the tile maximum, GREATER/GEQUAL
against the minimum; or when the tile stencil min/max prove every stored
stencil value fails the configured stencil compare (then no covered sample can
pass both depth and stencil). Uncertain tiles fall back to the exact
per-sample/per-fragment test, so a possibly-visible fragment is never rejected.
A mutating stencil state, `NEVER`/`EQUAL`/`NOTEQUAL`, clear/resolve, a
depth-writing job and a base tile grid larger than the 256-entry (128×128)
table fault 3 loudly; `AURORA_VK_HIZ=0` restores the per-fragment-only A/B path.
For non-monotone depth compares the ICD keeps exact early-Z and logs a one-line
Hi-Z deferral. Counters
(`ROP_EZ_TESTED`/`REJECTED`/`SHADED`/`CYCLES`, `0x14e0..0x14f4`;
`ROP_HIZ_TILES`/`TILES_REJECTED`/`FRAGS_SKIPPED`/`CYCLES`,
`0x15a0..0x15ac`; and the level counters `ROP_HIZ_L1_TILES`/
`L1_TILES_REJECTED`/`L2_TILES`/`L2_TILES_REJECTED`/`LEVELS`,
`0x15ec..0x15fc`, see [perf](perf.md) §3.6) appear in the
`aurora-gfx-rtl: draw` line. `earlyz_rtl` keeps the 32×32 partial-occlusion
regression; `hiz_rtl` runs a fully occluded draw (identical colour/depth, tile
rejections required), a partially visible draw (survivors exact), and the
depth-bounds/clamp/bias state, comparing colour and depth against the
RefBackend. `earlyz_stencil_rtl` drives D24S8/D32S8 stencil-aware early-Z
(mixed, all-reject and all-pass patterns) plus G6.3f exact non-monotone depth
compares and stencil-aware Hi-Z scissor strips, and `hiz_multi_rtl` drives a
fully occluded full-screen quad (requiring 32×32 L2 rejections) and a partially
visible triangle pair, both at 16×16 with byte-exact colour/stencil and
fixed-point-tolerant depth comparison. `earlyz_msaa_host` validates the same
per-sample early-Z, stencil-aware, bounds/bias/clamp and multi-level Hi-Z cases
on the host ICD path, while `earlyz_msaa_rtl` runs bounded raw 4×/8× MSAA
early-Z/Hi-Z jobs through the full RTL simulator host window. A draw whose
fragments are all rejected by early-Z/Hi-Z still logs one draw line (with
`shaded=0` and `fs_invocations=0`) and returns without launching the FS or the
normal ROP, because no colour/depth write can result.

**Depth state (G6.3b/G6.3e).**  `ROP_DEPTH_BOUNDS`/`MIN`/`MAX` (raw attachment
units) implement Vulkan's inclusive bounds test in 1× and per-sample 4×/8×
early-Z and late ROP paths; the ICD quantises `minDepthBounds`/`maxDepthBounds`
with the same 24/32-bit conversion as the attachment. `ROP_DEPTH_BIAS` is a
signed constant offset in storage units applied exactly once before the
bounds/depth test and the late write; the ICD maps one Vulkan `r` unit to one
storage unit and rejects a non-zero `depthBiasSlopeFactor` at pipeline
creation. `depthClampEnable` is carried into the primitive assembler through
`ASM_DEPTH_CLAMP` bit0, which skips the near/far clip planes; bit1 carries
`VK_EXT_depth_clip_control` `negativeOneToOne` (near plane `z + w >= 0` and
NDC `[-1,1]` mapped to window `[0,1]` before `minDepth`/`maxDepth`), and the
packed script depth-clamp word uses the same two bits with no new register or
port. `VK_EXT_depth_clip_enable` static/dynamic `depthClipEnable` state and EDS3
dynamic `VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT` consume the same
shared depth-clip fields/bits (explicit `depthClipEnable` overrides core
`depthClampEnable` when present; no RTL source change).
`VK_EXT_depth_bias_control` representations/`depthBiasExact` scale the ICD
raw-offset staging (FORMAT/FORCE_UNORM/FLOAT) with no RTL source, port or
register change; absent structures preserve the legacy staging. The viewport
transform then saturates z into [0,1].

**User clip/cull distances.** `ASM_ATTR16` bits `[7:4]`/`[11:8]` carry the
active `gl_ClipDistance`/`gl_CullDistance` plane counts (0..8 each, combined
<= 8) and bits `[21:12]`/`[31:22]` the byte offsets of their 32-byte blocks
inside the vertex output record (0 counts keep the legacy register contents and
PA fetch path). The assembler fetches each active block from the staged
firmware record into per-vertex Q16.16 values, discards a primitive when an
active cull distance is negative for all vertices of that primitive, clips triangles/lines against every active
clip plane with Sutherland-Hodgman interpolation of positions, attributes,
PointSize and all distances, and rejects points whose active clip distance is
negative. `MaxPoly` is 20 and `TrisPerInput` is 16 so a triangle clipped by the
six geometry planes plus eight user planes (at most 17 vertices / 15 fan
triangles) fits; the existing six-plane path and cycle counts are unchanged
when both counts are zero. The ROP and CU block ABI contracts are untouched
(`L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU 238` defaults preserved). The
ICD validator still rejects fragment clip/cull reads and >8 combined planes
loudly at pipeline creation.

The bracketed `O` fields are the G6.4 ROP v2 configuration; omitted fields
keep the legacy RGBA8/D24/no-stencil/no-clear defaults. The ICD emits only
the first eleven fields (replace blend), so its draws are unchanged. §5.9 is
the host/no-ICD path that exercises the full set.

`A` runs the primitive assembler and then the rasterizer in the same
simulator pass; `R` and `O` are the existing `aurora_sim` script commands used
by `tests/graphics/run_triangle.py`; the fragment `L` replaces the `LF`
convenience command.  The optional four `A`/`R` scissor words are a signed
framebuffer offset and a non-negative extent; omitting them resets the
rectangle to the full viewport.  All viewport/depth arguments to `A` are
signed 16.16.

Between passes the ICD relocates device memory into the image, runs
`aurora_sim --save`, and copies every live allocation back — exactly the
compute dispatch path.  The optional `<attribute byte offset>` is the
G6.2 interpolation switch: non-zero makes the assembler carry a 16-byte
attribute block per vertex and the rasterizer interpolate it plus 1/w; zero
keeps the flat-only layout.  A non-zero `<second attribute offset>` selects the
192-byte triangle record with blocks 0/1; the optional `V <third> <fourth>`
block (third/fourth non-zero) selects the 256-byte record with blocks 0..3 and
requires its predecessors.  `<interp mode>` bits 0/1 select screen-linear
(noperspective) interpolation for blocks 0/1, bits 4/5 for blocks 2/3, and
bits 2/3 and 6/7 averaged centroid for blocks 0/1 and 2/3.  The ICD sets these
for up to four non-flat fragment inputs (a fifth rejects loudly at pipeline
creation) and always gets RTL-interpolated depth.  When the fragment shader
uses `dFdx`/`dFdy`/`fwidth`, the ICD sets the derivative flag and maps the
rasterizer's derivative line (byte 64 at 1× or byte 128 after the MSAA line at
4×/8×; blocks 0/1 only) into the fragment staging derivative area (32 bytes per
input location: `ddx` then `ddy`, Q8.24 → float).  The ICD accepts derivative
requests only for the first two non-flat locations; flat/non-input expressions
reject at pipeline creation and third/fourth non-flat locations reject loudly
at draw validation.  The host work between passes is then:
flat component forwarding, float→RGBA8 packing (after pass 3), and rejecting
derivative requests for flat or third/fourth non-flat inputs.  No host stage
clips, culls, divides by W, builds triangle records, filters fragments by
scissor, interpolates depth, or interpolates the RTL-carried varying blocks.
The `P` block selects the G6.1b input-assembly mode. `<topology>` uses the
Vulkan enumeration order (4-bit encoding in `ASM_TOPOLOGY`, values 0..5
unchanged): 0 triangle list, 1 strip, 2 fan, 3 point list, 4 line list,
5 line strip, 6 line list with adjacency, 7 line strip with adjacency,
8 triangle list with adjacency, 9 triangle strip with adjacency.
`<prim count>` is the host-derived number of primitives (the assembler no
longer divides `vcount` itself). With
`<indexed> = 1`, `<index base>` is the device address of the bound index
buffer, `<index format>` is 0 (UINT16) or 1 (UINT32), `<first index>` and the
signed `<vertex offset>` implement `vkCmdDrawIndexed`, and `<vertex base
index>` is the effective index of staged record 0 (the assembler subtracts it
after adding the vertex offset). The host stages one contiguous record range
covering every referenced index, including the full fetched adjacency window;
a draw whose range exceeds 65,536 vertices is rejected before any RTL work.
The optional `<restart>` bit (G6.1c) enables primitive restart for indexed
strips/fans (including adjacency strips) and, when the ICD gates the pipeline
on `VK_EXT_primitive_topology_list_restart`'s `primitiveTopologyListRestart`
feature, point/line/triangle lists and adjacency lists: the format's reset
value (0xFF/0xFFFF/0xFFFFFFFF) ends the current segment, is never fetched as a
vertex, and resets the strip winding parity/fan origin or list primitive
alignment; `<prim count>` is the host's post-restart primitive count (complete
list primitives only). Patch-list topology/restart rejects at pipeline
creation. No new config field or port is added: the existing per-draw
`<restart>` bit is only asserted for list topologies after the host feature
check. Without `P`, the legacy list/non-indexed behaviour is unchanged.
The assembly records identify the primitive by its 0-based index within the
draw; the host glue uses the same host-computed post-restart `(index slot,
slot, slot)` mapping to expand a strip's odd triangles as `(v[i+1], v[i],
v[i+2])`, a fan's as `(v[0], v[i+1], v[i+2])`, and the adjacency main
primitives below when it forwards flat values and any host-side varyings.
Line strips are expanded as `(v[i], v[i+1])`; a restart reset value ends the
segment and the next segment restarts at the index after the reset. Points are
`(v[i])`, line lists `(v[2i], v[2i+1])`.

Adjacency topologies (G6.1) fetch and validate the full adjacency window in
both the host staging range and the RTL assembler, but there is no geometry
shader stage, so only the Vulkan main primitive is clipped and rasterized:

- line list with adjacency: four vertices `[adj, v0, v1, adj]` per primitive,
  main line slots 1,2 (provoking LAST uses slot 2, FIRST slot 1);
- line strip with adjacency: segment-local window `[j, j+1, j+2, j+3]`,
  main line slots 1,2; N segment vertices produce `max(0, N-3)` primitives;
- triangle list with adjacency: six vertices `[v0, a, v1, a, v2, a]`, main
  triangle slots 0,2,4 (provoking LAST is slot 4, FIRST slot 0);
- triangle strip with adjacency: a six-vertex segment-local window starting
  at `2*i`, main triangle `(v[2i], v[2i+2], v[2i+4])` on even primitives and
  `(v[2i], v[2i+4], v[2i+2])` on odd primitives (Vulkan's `p0,p2,p4` winding
  order; provoking LAST uses `v[2i+4]`/`v[2i+2]`, FIRST always `v[2i]`);
  N segment vertices produce `max(0, floor((N-4)/2))` primitives.

The bounded simplification for triangle-strip adjacency is the fetched window:
without a geometry shader the non-final Vulkan geometry-shader `p_i` sets can
mention the neighbouring strip vertices `v[2i-2]`/`v[2i+6]`, which the
assembler never fetches (only the six consecutive window slots that decide
primitive existence and validation). Restart splits adjacency strips into
segments before applying these formulas; the segment-local window starts at
0 after every reset and never crosses it. The host and RTL use the identical
window expansion, so index validation, out-of-range faults, and the staged
vertex range agree.

The optional `K` block (G6.11) sets the rasterizer's primitive kind, point size
and line width: `<prim kind>` 0 triangle (default), 1 point, 2 line;
`<point size>` is 16.16 in `[1.0, 64.0]` and must be a multiple of 1/16 pixel;
the optional `<line width>` is 16.16 in `[1.0, 8.0]` and must be a multiple of
1/16 pixel (default 1.0). Width 1.0 keeps the diamond-exit path; widths above
1.0 select the fixed-point rectangle rule documented in §5.3. Points/lines are
1× only, ignore culling, and reject derivatives. The raw R command takes the
same `K` block. The ICD programs kind from the pipeline topology, point size
1.0 (the compiler subset has no `gl_PointSize`), and the quantised pipeline
`lineWidth`.

The `L <EXIT> …` in passes 2 and 4 primes `STATUS.done` because the
rasterizer and ROP have no completion status of their own; the harness exits
non-zero for a script that launches no kernel.

The A20 rasterizer and ROP address 64-byte lines, so the simulator now
relocates every live allocation on a 64-byte boundary (`kAllocAlign`).
`GRAPHICS_IN_STRIDE`/`GRAPHICS_OUT_STRIDE` are read from the constant bank at
run time (the graphics ABI already documented them); this lets the fragment
shader write 16-byte float colours in pass 3 while the host packs the ROP's
RGBA8 source word for pass 4.

### 5.3 Supported subset (exact)

- topology `TRIANGLE_LIST`, `TRIANGLE_STRIP`, `TRIANGLE_FAN`, `POINT_LIST`,
  `LINE_LIST`, `LINE_STRIP`, `LINE_LIST_WITH_ADJACENCY`,
  `LINE_STRIP_WITH_ADJACENCY`, `TRIANGLE_LIST_WITH_ADJACENCY` and
  `TRIANGLE_STRIP_WITH_ADJACENCY`, with or without a UINT16/UINT32 index
  buffer (`vkCmdDraw`/`vkCmdDrawIndexed`, `firstIndex`, signed
  `vertexOffset`), one viewport and scissor (static in the pipeline or set by
  the bounded dynamic-state commands), bounded dynamic cull mode/front face/
  line width/depth test/write/compare snapshotted at draw record time,
  `FILL`, `lineWidth` in `[1, 8]` in 1/16-pixel steps for line topologies
  (width 1.0 unchanged;
  wider lines are butt-capped rectangles), no depth bias/clamp/discard;
  primitive restart (G6.1c) for indexed
  strips/fans and G6.11 line strips plus adjacency strips with the index
  type's reset value (0xFF/0xFFFF/0xFFFFFFFF), segment-local winding parity and
  fan origin, and reset-aware provoking vertices; list/adjacency-list restart
  additionally requires `VK_EXT_primitive_topology_list_restart`'s
  `primitiveTopologyListRestart` feature (patch list rejects), and UINT8
  indices require `VK_EXT/KHR_index_type_uint8`. The four adjacency
  topologies are accepted without a geometry shader stage (the ICD requires
  exactly vertex+fragment stages and exposes no geometry/tessellation stage);
  adjacency vertices are fetched/validated only and never rasterized. Points
  are rasterized as a `PointSize` square (RTL/model support 1.0..64.0 at 1/16
  granularity; the ICD uses the default 1.0), lines at width 1 with a
  documented half-open diamond-exit rule or widths 1..8 in 1/16 steps with the
  fixed-point butt-capped rectangle rule; culling does not apply and is
  rejected for points/lines and adjacency lines. Wide adjacency lines use the
  same line record/path and are supported exactly;
- line rasterization is the Vulkan diamond-exit rule at width 1, implemented
  as an exact integer parameter-interval test against each pixel diamond with a
  half-open final endpoint: the pixel containing the segment's final endpoint
  is not produced when that endpoint is inside the diamond, and a segment that
  merely touches a diamond corner or lies exactly on a pixel boundary produces
  no fragment. `strictLines` and `VK_KHR_line_rasterization` are not exposed;
  the documented tie-break is the non-strict allowance for single-pixel lines,
  while the coverage test itself is the diamond rule (not Bresenham's
  approximation). For `lineWidth > 1` the line is the Vulkan rectangular
  segment: a butt-capped rectangle of width `lineWidth` centred on the clipped
  segment (long edges parallel at distance `lineWidth/2`, end caps
  perpendicular through the endpoints). With endpoints A/B and pixel centre P
  in Q16.16, `d = B-A`, `q = P-A`, `L2 = d.d`, `U = q.d`, `V = d x q`, a sample
  is covered when `L2 > 0`, `0 <= U < L2` (full-width rectangle, final cap
  half-open so a shared strip vertex belongs only to the segment starting
  there), and `4*V^2 <= L2*lineWidth^2` (lateral edges inclusive). All products
  use the same signed 128-bit truncating datapath as the rest of the
  rasterizer and the Python/C++ models mirror the wrap bit for bit. The ICD
  advertises `lineWidthRange = [1.0, 8.0]` and `lineWidthGranularity = 1/16`;
  unsupported widths are rounded to the nearest 1/16 by the ICD, while <= 0,
  NaN, > 8, non-finite values and MSAA wide lines are rejected loudly. Width
  = 1.0 stays byte-identical to the diamond-exit path. `VK_KHR_line_rasterization`/
  `VK_EXT_line_rasterization` expose only `rectangularLines = TRUE` and
  `lineSubPixelPrecisionBits = 4`; pipeline `DEFAULT`/`RECTANGULAR` modes use
  this same coverage contract (explicit width-1 rectangular retains the
  width-1 diamond-exit contract), while bresenham/smooth/stippled features,
  stippled-line pipelines and `VK_DYNAMIC_STATE_LINE_STIPPLE` reject loudly;
  `vkCmdSetLineStippleKHR/EXT` validates/stores non-observable reset state. Line 1/w and varyings
  use the t-projection weights with the weighted 1/w normalised to Q16.16
  (exact when 1/w is 1.0, a bounded fixed-point approximation otherwise; the
  RTL and model are bit-identical);
- early-Z/Hi-Z stay enabled for point/line jobs: they consume the fragment
  depth the RTL interpolated at the point/along the line, and the monotone
  compare proof is independent of the primitive topology (there is no
  per-sample or order-dependent state to defer);
- cull `NONE`/`FRONT`/`BACK` and both front-face windings for triangles (RTL,
  G6.1, exact);
- 2×2 quad rasterization with a partial-quad mask, top-left ownership and
  scissor exact (RTL, G6.2); perspective-correct 1/w, RTL-interpolated 24-bit
  depth and up to four four-component varying blocks (smooth or noperspective,
  the first four non-flat fragment input locations; G6.2e blocks 2/3 in a
  final 64-byte extension line, unchanged ≤2-block records) interpolated in
  RTL; flat inputs use the provoking vertex (forwarded on the host); a fifth
  non-flat location or unsupported varying precision rejects loudly at
  pipeline creation;
- bounded `dFdx`/`dFdy`/`fwidth` (G6.2d/G6.5i) for the first two non-flat
  inputs (blocks 0/1), computed in the rasterizer from helper-extrapolated
  quad neighbours as forward differences of the unqualified interpolation
  plane at the pixel centre (non-sample-shaded) or selected sample anchor
  (sample-shaded, 1× or 4×/8× MSAA, including centroid-qualified inputs;
  centroid changes only the interpolated value). The derivative line stays at
  byte 64 (1×) or byte 128 (4×/8×) and covers blocks 0/1 only even when blocks
  2/3 are present. The front-end lowers ops to staging loads and rejects
  non-input expressions, flat inputs and point/line derivatives loudly; the
  ICD rejects derivative requests for the third/fourth non-flat locations at
  draw validation. Implicit texture LOD uses the same staged derivatives
  (`TEX.GRAD`);
- fixed-pattern 4×/8× MSAA (G6.5/G6.5b/G6.5c/G6.12) for 1..4 colour
  attachments in RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 (RGBA16 attachment 0 only)
  sharing per-sample D32/D24S8/D32S8 depth/stencil, with per-sample
  depth/stencil test/write, per-sample colour storage per target, per-target
  blend/mask, MSAA ROP fast clear and per-attachment exact per-field colour
  resolves (`ROP_RESOLVE_BASE`/`base1..3`).  D24S8 packs each sample's depth
  and stencil in one u32; D32S8 uses full 32-bit depth (scaled from the RTL
  24-bit sample depth) plus a separate N-byte-per-pixel stencil array.
  Without sample shading one fragment per pixel is shaded at the pixel centre;
  with `sampleShadingEnable` and `minSampleShading = 1.0` one fragment record
  per covered sample is shaded with sample-position depth/varyings and
  `gl_SampleID`/`gl_SamplePosition`/`gl_SampleMaskIn`/`gl_SampleMask`
  builtins.  Fractional `minSampleShading`, averaged-centroid interpolation,
  alpha-to-coverage/alpha-to-one (4×/8× ordered target-0 alpha threshold
  coverage and format-max source alpha before blend/store), mixed-format MRT
  resolve and bounded 4×/8× MSAA derivatives (line 2 / byte 128 of the record,
  with the G6.2e block 2/3 extension line appended after it) are implemented;
  MSAA secondary 8/16-byte MRT targets, MSAA float blend, dual-source SRC1
  float factors, batched multi-target wide clears, RGBA32F logicOp, 1× alpha
  flags and unsupported resolve modes are rejected; 1× mixed-width 8/16-byte
  secondary MRT targets and 1× binary32 float blending on RGBA32F/SFLOAT
  targets (factors 0..14, ADD/SUBTRACT/REVERSE_SUBTRACT/MIN/MAX, RNE half
  encode) execute through the two-line 128-byte source record with no new
  block port;
  depth/stencil resolve uses `vkCreateRenderPass2` with
  `VkSubpassDescriptionDepthStencilResolve` or dynamic-rendering depth
  resolve, with bounded sample-zero/average/min/max depth and
  sample-zero/min/max stencil 24-bit-quantized behavior; Vk `D32_SFLOAT` is
  staged through the 24-bit ROP depth as in the 1x path;
- lists/strips/fans, near (`z >= 0`, or `z >= -w` with
  `VK_EXT_depth_clip_control` `negativeOneToOne`) / far (`z <= w`) clip and a symmetric
  guard band `|x|,|y| <= 2w`; strips swap the first two vertices of every odd
  triangle so culling sees a consistent winding, and the provoking vertex is
  Vulkan's default last vertex (the first fragment-output word is the flat
  payload);
- colour: one linear `R8G8B8A8_UNORM` attachment, replace blend (no blending),
  any `colorWriteMask`;
- depth: `D32_SFLOAT` attachment, no stencil, test and/or write, compare
  `LESS` / `LESS_OR_EQUAL` / `ALWAYS` / `NEVER` (the A20 ROP has exactly these
  four); stored precision is 24-bit;
- render pass: `loadOp` `CLEAR` or `LOAD`, `storeOp` `STORE`; depth store is
  not consulted (the attachment is always written back);
- framebuffer **1..128 × 1..128 pixels** (a bring-up bound: four simulator
  passes and 64-byte fragment records per draw);
- shaders: any vertex/fragment pair the compiler accepts that writes
  `gl_Position` and uses the canonical 16-byte staging layout; fragment
  builtins include `gl_FragCoord` (pixel centre even under sample shading),
  `gl_FrontFacing`, `gl_SampleID`, `gl_SamplePosition`, `gl_SampleMaskIn` and
  `gl_SampleMask` output. `gl_SampleMaskIn` is coverage AND the pipeline
  sample mask; `gl_SampleMask` output is ANDed with coverage and the pipeline
  mask before the ROP write. No textures, atomics, MMA or shared/constant
  128-bit memory operations (bounded global 128-bit vector loads/stores are
  available in the compute path);
- push constants: the 256-byte block, as on the host path.

G6.11/G6.1 adjacency limits: wide lines are supported at 1× for line
lists/strips, indexed line-strip restart and line adjacency (no stipple, no
`VK_KHR_line_rasterization`, no MSAA wide lines, no joins beyond the butt
caps); point/line and line-adjacency draws use cull `NONE` only; triangle
adjacency uses the same culling/MSAA policy as triangles (4×/8× MSAA supported
like triangle topologies). There is no
geometry shader or tessellation stage, so the adjacency vertices are only
validated/fetched and the non-final triangle-strip-adjacency neighbor
references are not fetched (see the bounded window above); adjacency cannot be
combined with tessellation (no tessellation stage exists). The
ICD cannot yet forward a shader `PointSize` (the AISA compiler subset has no
`gl_PointSize` output), so Vulkan point draws use 1.0 while the raw RTL and
reference model support the full 1.0..64.0/1-16 granularity; a >1 point size
therefore needs a direct `A`/`R` job. The RefBackend rasterizes
points/width-1 lines in double precision while the RTL uses 16.16 screen
coordinates and Q16.16 line weights; wide-line coverage additionally uses the
same Q16.16 fixed-point rectangle test on both backends (interpolation stays
double in the RefBackend). The directed
`assembler_rtl`/`primitives_rtl`/`wide_lines_rtl` corpus is byte-exact, but
arbitrary sub-16.16 tie geometry is guaranteed against the integer model, not
against the host double path.

### 5.4 Loud failures (no host fallback)

| Rejected | Reported as |
|---|---|
| framebuffer larger than 128×128 | `VK_ERROR_FEATURE_NOT_PRESENT`, message names the limit |
| `primitiveRestartEnable` on a list topology without `VK_EXT_primitive_topology_list_restart` `primitiveTopologyListRestart` (or on patch-list topology even with the feature) | `VK_ERROR_FEATURE_NOT_PRESENT` at `vkCreateGraphicsPipelines`; patch-list feature request rejects at `vkCreateDevice` |
| cull NONE/FRONT/BACK on a point/line/line-adjacency topology, 4×/8× MSAA points/lines/line-adjacency, `lineWidth` outside finite `[1, 8]` (0/negative/NaN/>8), or restart on an unsupported topology | `VK_ERROR_FEATURE_NOT_PRESENT` at `vkCreateGraphicsPipelines`; a point/line job that reaches the rasterizer with culling/MSAA/derivatives or lineWidth outside 1..8/1-16-step faults 2 |
| a geometry or tessellation shader stage (including with an adjacency topology) | `VK_ERROR_FEATURE_NOT_PRESENT` at `vkCreateGraphicsPipelines` (exactly vertex+fragment stages) |
| `vkCmdDrawIndexed` with a non-UINT16/UINT32 index type | logged at bind/record time; the draw is dropped |
| index buffer missing, too small or with an out-of-range vertex | `VK_ERROR_INITIALIZATION_FAILED`/`VK_ERROR_DEVICE_LOST` from `vkQueueSubmit`, message names the range; a referenced spread above 65,536 vertices is rejected as `VK_ERROR_FEATURE_NOT_PRESENT` |
| indirect argument buffer without `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT`, misaligned offset, short stride, out-of-range block, `drawCount > 64` | logged and dropped at record time |
| `instanceCount > 64`, `firstInstance + instanceCount` 32-bit overflow, or more than 1,048,576 instanced vertex records | dropped at record time (direct) or `VK_ERROR_FEATURE_NOT_PRESENT` from `vkQueueSubmit` (indirect), message names the limit |
| divisor above 65535, a vertex-rate binding with a divisor, or an INSTANCE-rate binding with divisor 0 | `VK_ERROR_FEATURE_NOT_PRESENT` at `vkCreateGraphicsPipelines` |
| indirect dispatch group count above `maxComputeWorkGroupCount` | `VK_ERROR_FEATURE_NOT_PRESENT` from `vkQueueSubmit`, message names the limit |
| ISA the RTL cannot execute (unsupported texture/MMA, shared/constant 128-bit memory, malformed 128-bit windows, 16-byte atomic/async) | `VK_ERROR_DEVICE_LOST` naming the code word |
| device memory not fitting 256 MiB | `VK_ERROR_DEVICE_LOST` naming the allocation count |
| more than 2^20 fragments | RTL rasterizer fault 1 → `VK_ERROR_DEVICE_LOST` |
| derivative of a flat input, a non-input expression, a third/fourth non-flat varying location (derivative lines carry only the first two), or a derivative on points/lines | `VK_ERROR_FEATURE_NOT_PRESENT` (front-end/ICD) naming the location/feature; raw RTL jobs fault 2 |
| more than four non-flat fragment input locations, unsupported varying precision (non-32-bit components; integer inputs must be flat) | pipeline creation fails loudly (the LLVM front-end names the limit/type); the ICD draw path also rejects >4 non-flat locations with `VK_ERROR_FEATURE_NOT_PRESENT` |
| `minSampleShading <= 0`/`> 1`/NaN/infinity, missing interpolation block/qualifier (centroid, interp3 without interp2, interp4 without interp3, noperspective2/3 without block, derivatives without any block) or 1× alpha-to-coverage/alpha-to-one, sample shading with an empty mask / non-D32 depth / unsupported colour format or usage, or unsupported MSAA resolve modes/attachments | `VK_ERROR_FEATURE_NOT_PRESENT` at image/render-pass/pipeline/draw validation; raw 1× sample-shading, invalid shaded-sample count, missing block/qualifier or 1×/clear/early-Z alpha-flag configuration faults 2 (rasterizer) / 3 (ROP) |

`AURORA_VK_BACKEND=ref` remains the only path for anything outside the subset
(including framebuffers larger than 128×128).  Nothing re-renders a rejected
draw on the host.

### 5.5 Commands and observed output

```sh
cmake -S sw/vulkan -B build/vulkan -DAURORA_SIM=$PWD/build/obj_dir/aurora_sim
cmake --build build/vulkan -j2
ctest --test-dir build/vulkan \
      -R 'demo_triangle_rtl|demo_cube_rtl|assembler_rtl|cull_rtl' \
      --output-on-failure
```

Manual run at 64×64 (`AURORA_VK_GRAPHICS_SIZE` overrides both dimensions;
the demos default to 256×256 and 512×512):

```sh
export AURORA_VK_BACKEND=sim AURORA_VK_GRAPHICS_SIZE=64
export AURORA_SIM=$PWD/build/obj_dir/aurora_sim
export VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json
build/vulkan/aurora_vk_triangle build/triangle_rtl.png
build/vulkan/aurora_vk_cube     build/cube_rtl.png
```

Observed triangle output (cycles are RTL properties and change with `hw/`):

```
physical device: Aurora GPU (AISA SimBackend)
aurora-rtl: raster 1 triangle(s) 64x64: 1352 fragment(s), 11250 cycles
aurora-rtl: shade 1376 invocation(s), 48105 cycles
aurora-rtl: rop 1352 fragment(s), passed=1352, 37845 cycles
aurora-gfx-rtl: draw 3 vertices, 1/1 triangles, 1352 fragments (1352 passed),
                vs=3049 raster=12227 fs=48105 rop=37845 cycles
triangle: PASS
```

The `raster=` figure now includes the primitive-assembly pass (the `A`
command runs assembler then rasterizer in one simulator pass).

The cube draws twice (six camera-facing triangles, then six hidden ones) and
produces 1,663 covered pixels per draw:

```
aurora-gfx-rtl: draw 18 vertices, 6/6 triangles, 1663 fragments (1663 passed),
                vs=4073 raster=15299 fs=58345 rop=69589 cycles
aurora-gfx-rtl: draw 18 vertices, 6/6 triangles, 1663 fragments (0 passed),
                vs=4073 raster=15299 fs=58345 rop=32725 cycles
cube: 64x64, 36 vertices / 12 triangles, depth VK_FORMAT_D32_SFLOAT
cube: coverage gpu=1663 cpu=1663 (40.6% of 4096 pixels), background 2433
cube: depth buffer 64x64, centre z=0.803939, corner z=1.000000,
      written=1663, sampled=13 mismatches=0
cube: PASS
```

The second draw's `passed=0` is the depth test rejecting every hidden-face
fragment; the PNG stays equal to the host reference.

| RTL triangle (64×64) | RTL cube (64×64, depth-tested) |
|---|---|
| ![RTL triangle](images/g6-triangle-rtl-64.png) | ![RTL cube](images/g6-cube-rtl-64.png) |

Both images are bit-identical to the `AURORA_VK_BACKEND=ref` render of the same
scene.

### 5.6 Tests

`demo_triangle_rtl` and `demo_cube_rtl` (`sw/vulkan/tests/run_graphics_rtl.py`)
run the same demo twice through the loader — `AURORA_VK_BACKEND=ref` first,
then `sim` — require the SimBackend device name and one `raster`/`shade`/`rop`
stage run per draw, and compare the two 64×64 PNGs pixel for pixel.  The cube
matches exactly (0 mismatches).  The triangle is now interpolated by the RTL
rasterizer using its 16.16 screen positions while the RefBackend interpolates
at double precision, so a smooth gradient differs by one 8-bit LSB on 52 of
1,352 covered pixels (max channel delta 1); the driver allows at most one LSB
on at most 10% of pixels for that case.  Sampled points still match exactly,
and `perspective_rtl` uses exactly representable positions for a byte-exact
comparison.

**Instancing (G6.10).**  `vkCmdDraw`/`vkCmdDrawIndexed` and both indirect draw
forms accept `instanceCount` 1..64 and a non-zero `firstInstance`.  The ICD
runs the vertex stage once per instance (setting `GRAPHICS_INSTANCE_INDEX` so
`gl_InstanceIndex` is the real `firstInstance + i`), fetches each instance's
`VkVertexInputBindingDivisorDescription{EXT,KHR}` attributes as
`floor((firstInstance + i) / divisor) * stride`, and stages the output in
contiguous blocks.  A single `PrimitiveAssembler` job then loops over
`[0, instanceCount)` via `ASM_INSTANCE_COUNT`/`ASM_INSTANCE_STRIDE`, emits the
same list/strip/fan/indexed/restart primitives for each block in instance-major
order, and stamps a global primitive id so the host glue can recover both the
instance and the topology position.  `instancing_rtl` compares divisor 1 and
divisor 2, 1/3/4 instances, a non-zero `firstInstance`, indexed and direct
vs indirect draws byte-exactly against the RefBackend; it also checks the
zero-instance no-op and the loud divisor/stride rejection matrix. The vertex
stage itself is launched once per instance (the real `firstInstance + i` is
`GRAPHICS_INSTANCE_INDEX`), so `TV_BASE` holds instance 0's transformed
vertices; there is no consumer of that side buffer in the ICD.

`assembler_rtl` (`tests/graphics/run_assembler.py`) is the directed
G6.1/G6.2/G6.11/adjacency differential: 69 32×32 cases cover front/back
culling under both winding conventions, near- and far-plane crossings, a
vertex behind the camera, a triangle outside the guard band, a partially
guard-band-clipped triangle, first/last provoking vertex, a two-triangle list
with one culled primitive, shared-diagonal and scissor cases, perspective and
derivative cases, point/line cases, the G6.1b shared-vertex triangle
strip/fan and indexed list/strip/fan cases (UINT16 and UINT32, non-zero
`firstIndex`, `vertexOffset`, odd-triangle winding and both provoking
vertices), and the G6.1 adjacency cases (all four adjacency topologies,
indexed/reordered offsets, shared adjacency indices, strip winding/culling,
segment-local restart and a separate out-of-range trailing adjacency-index
fault job). Every 128-byte triangle record and
32-byte transformed vertex is compared word-for-word against
`tests/test_primitive_assembler_model.py`. Legacy cases compare the fragment
stream pixel-for-pixel against `tests/test_rasterizer_model.py`;
interpolation cases compare the full 64-byte fragment record (x, y, depth,
flat payload, interpolated 1/w, primitive id and four interpolated attributes)
word-for-word.

`indexed_rtl` (`sw/vulkan/tests/run_indexed_rtl.py`) runs `test_graphics` in
indexed mode on both backends: four shared-vertex quads through UINT16 and
UINT32 triangle lists (with a leading dummy index and non-zero `firstIndex`),
a triangle strip and a triangle fan with `vertexOffset`, plus UINT16 strip and
UINT32 fan draws split by primitive restart. The executable checks coverage
and concatenates the colour images; the driver requires the RefBackend and RTL
images to be byte-identical and the RTL assembler and rasterizer to have run.
The same executable runs a negative process per backend that rejects
list-topology restart pipelines when `primitiveTopologyListRestart` is not
enabled, accepts strip restart (including adjacency strips), drops draws with a
missing or invalid index buffer, and requires an out-of-range index to fail the
submit. `primitive_restart_rtl` (`run_primitive_restart_rtl.py`) additionally
diffs feature-enabled point/line/triangle list and line/triangle adjacency-list
restart dumps byte-for-byte between RefBackend and RTL.

`adjacency_rtl` (`sw/vulkan/tests/run_adjacency_rtl.py`) runs `test_graphics`
in adjacency mode at 16×16 on both backends: each of the four adjacency
topologies is drawn direct and indexed (with `firstIndex=1`/`vertexOffset=1`)
and its image must equal the corresponding base topology image byte-for-byte,
with adjacency vertices deliberately placed on-screen so accidental
rasterization changes the image. The executable also checks the validation
matrix (line-adjacency cull/MSAA rejection, triangle-adjacency cull/MSAA
acceptance, adjacency-list restart rejection without the list-restart
feature, adjacency-strip restart acceptance, and an out-of-range trailing
adjacency index failing submit); the
driver requires byte-identical RefBackend vs RTL adjacency dumps.

`perspective_rtl` (`sw/vulkan/tests/run_perspective_rtl.py`) runs
`test_graphics` in perspective mode on both backends: a triangle with
per-vertex 1/w = 1, 1/2, 1/4 and a different four-component varying at each
vertex. The fragment shader band-quantises the varying, so the image shows
where the perspective-correct contours land. The executable checks every
strictly interior pixel against an independent double-precision perspective
reference and requires depth 0.5; the driver requires the RefBackend and RTL
colour images to be byte-identical and requires the RTL rasterizer/FS/ROP
stages to have run.

`cull_rtl` (`sw/vulkan/tests/run_cull_rtl.py`) drives the triangle demo
through the loader with `AURORA_VK_CULL=back` and both front-face conventions:
clockwise front draws on RefBackend and SimBackend (one-LSB gradient
differences allowed, max delta 1), counter-clockwise front is back-facing and
the RTL assembler emits `raster 0 triangle(s)` (the reference also reports the
empty draw).  The demo itself asserts
its internal consistency: the triangle checks the three corner colours, the
cube checks CPU-reference coverage, face colours, hidden-face rejection and
the depth buffer against its CPU model.  Measured on the reference host with
the `-O0` Verilator build in one CTest run: triangle ~206 s, cube ~544 s,
perspective ~319 s (four simulator passes per draw, each moving the 256 MiB
`--save` image).  All exit 77 (CTest skip) when `AURORA_SIM` is absent and
have a 3600 s timeout.

### 5.7 Limitations

- Four simulator passes per draw; a synchronous `fork`/`exec` and a 256 MiB
  `--save` per pass.  This is a functional validation path, not a throughput
  path (use `AURORA_VK_BACKEND=ref` for iteration).
- MSAA is fixed-pattern 4×/8× only: 1..4 colour targets in
  RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 (RGBA16 attachment 0 only) with a shared
  D24/D24S8/D32/D32S8 depth/stencil attachment, per-target blend/mask,
  per-attachment resolves, per-sample 8-bit stencil and ROP fast clear of
  colour/depth/stencil are supported; sample-rate shading supports fractional
  `minSampleShading` in `(0, 1]` (lowest N covered sample ids shaded,
  replicated to the remaining covered samples), averaged-centroid/`Sample`
  input qualifiers, bounded 4×/8× MSAA dFdx/dFdy/fwidth/implicit-LOD
  derivatives (unqualified plane at the pixel-centre or selected-sample
  anchor; centroid does not change the derivative plane) and `gl_FragCoord`
  stays at the pixel centre; `ROP_ALPHA_TO_COVERAGE`/
  `ROP_ALPHA_TO_ONE` add ordered target-0 alpha threshold coverage and
  format-max alpha before blend/store at 4×/8×. D24S8 packs per-sample words,
  D32S8 uses a separate N-byte-per-pixel stencil array at `stencilBase`
  (the ICD stages it into and out of the linear image), and D32S8 sample
  and D32/D32S8 1× fragment depths are quantised through the RTL rasterizer's
  24-bit depth domain before the 32-bit ROP early-Z/late compare/write.
  Depth/stencil resolve is bounded to
  `VkSubpassDescriptionDepthStencilResolve` render-pass resolve attachments
  (depth SAMPLE_ZERO/AVERAGE/MIN/MAX, stencil SAMPLE_ZERO/MIN/MAX, 24-bit
  depth quantization and 8-bit stencil; NONE for one aspect preserves that
  aspect, both NONE is rejected) and dynamic-rendering D32 depth resolve;
  stencil AVERAGE, both-NONE, bad/mismatched resolve attachments and dynamic
  stencil/colour resolve are rejected loudly. No anisotropy beyond the
  bounded 1/2/4/8-tap rotated-ellipse contract (G6.6o
  forms derivative covariance/eigenvector rotation and minor-axis LOD for
  `TEX.GRAD` and bounds linear filtering to 8 sub-samples/32 raw taps; `TEX`/
  `TXL` keep the fixed U axis extended to 8 taps; G6.6p extends the same
  contract to 3D/volume U/V/W footprints with a capped total budget and to
  shadow-compare anisotropy on depth formats), 3D/multisample-array, Vulkan
  ASTC `*_SFLOAT_BLOCK`/RGBA16F render-target surfaces or 3D ASTC block
  footprints (G6.6r.6 adds only the bounded additive-ID 64..77 nearest 2D
  single-mip RGBA16F readback/sampling slice; bounded 2D-slice ASTC volumes
  using standard 2D footprints and 2D arrays up to 64 layers and
  cube/cube-array up to 60 face layers are supported with slice-local 2D/3D
  filtering and seamless cross-face cube filtering within a cube; BC volumes
  and non-standard/HDR/dual-plane ASTC volume combinations are loud faults),
  geometry/tessellation,
  slope-scaled depth bias. The 1× and 4×/8× depth paths have per-sample
  stencil-aware early-Z, conservative multi-level (8×8/16×16/32×32)
  sample-bounded Hi-Z, inclusive depth bounds, constant bias and depth clamp
  (early-Z is deferred when a derivative line makes the fragment record two
  non-MSAA lines, and alpha-to-coverage/alpha-to-one pipelines wait for the
  late-Z ROP). The RTL
  TMU implements the G6.6b/c/d/e/f/g/h/i/j/k subset (RGBA8
  UNORM/sRGB/UINT/SINT, BC1..BC5, bounded ASTC LDR 4x4/6x6/8x8 UNORM/sRGB,
  R8/R16/D16/D32 shadow, `TEX`/`TXL`/`TLD`/`TEX.GRAD`, packed/strided mips
  with derivative-based implicit LOD, bias and integer min/max clamp,
  nearest/bilinear/trilinear, clamp/repeat/mirror/border, 2x2-linear compare
  PCF, bounded rotated elliptical 1/2/4/8-tap anisotropy for `TEX.GRAD`
  (fixed U axis extended to 8 taps for `TEX`/`TXL`), bounded 2D array layers
  and cube/cube-array faces with layer-major mip ladders, additive `ra+6` z /
  `ra+7` layer operands and exact cube face mapping, G6.6p volume U/V/W
  anisotropy with `TEX.GRAD` `rc` W-gradient pairs and capped UV×W budgets,
  shadow-compare anisotropy for 2D/array/cube/cube-array/volume depth formats,
  plus Vulkan `usampler2D[Array]`/`isampler2D[Array]`/cube nearest-only
  integer sampling); a class-5 op outside it and a sampler feature the ICD
  cannot represent fail loudly.
- G6.8 exposes the ROP v2 surface through `vkCmdDraw`: RGBA8/RGB10A2/sRGB/
  RGBA16 colour, D24S8/D32S8 depth+stencil, the nine encodable blend modes,
  per-channel write masks and ROP fast clear. G6.12/G6.5c add 4x/8x
  MRT+MSAA for 1..4 mixed-format colour targets (RGBA16 attachment 0 only)
  sharing D32/D24S8/D32S8 depth with per-attachment colour resolves (Vulkan
  render-pass `pResolveAttachments` resolves each colour target in
  attachment-index order, or `VK_ATTACHMENT_UNUSED` leaves a slot unresolved;
  partial render areas resolve only inside the render area). Dynamic
  rendering supports the same 1..4 colour attachments + shared
  D32/D24S8/D32S8 depth/stencil on the 1x and 4x/8x MSAA paths, with
  per-attachment partial AVERAGE/NONE colour resolves, partial render areas
  and bounded depth/stencil resolve modes (depth sample-zero/average/min/max,
  stencil sample-zero/min/max; combined formats require matching
  pStencilAttachment same view/layout; dual aspects share one resolve view).
  Unmatched/alias
  colour or depth/stencil resolves, mismatched resolve views, unsupported
  modes, dynamic-rendering secondary inheritance mismatches, suspend-resume
  and non-full render areas stay rejected loudly; render-pass and
  dynamic-rendering draw-only secondary command buffers (G6.9g/G6.9g.3) are
  expanded host-side into these same RTL draw jobs. G6.5b adds MSAA per-sample D24S8/D32S8 stencil and ROP fast clear
  for colour/depth/stencil; G6.5c/G6.9f add bounded depth/stencil resolve
  attachments, dynamic colour/combined depth-stencil resolve and the exact
  colour format/resolve breadth. Remaining gaps: 4–8 px/cycle throughput,
  compression, arbitrary Vulkan blend factor/op pairs, different front/back
  stencil state, logic ops, and `vkCmdClearDepthStencilImage` with a stencil
  aspect. Unsupported format/blend/stencil combinations fail at
  image/render-pass/pipeline creation; there is no host fallback.
- G6.1 primitive assembly covers triangle lists, strips and fans, points,
  lines, the four adjacency topologies (full adjacency window fetched and
  validated, main line/triangle rasterized with Vulkan provoking rules),
  indexed draws through `vkCmdDrawIndexed`/`vkCmdBindIndexBuffer`
  (UINT8/UINT16/UINT32) and `firstIndex`/`vertexOffset`, and primitive restart
  for indexed strips/fans, adjacency strips, and feature-enabled list/adjacency
  lists (format reset value, segment-local topology/provoking rules).
  Dynamic primitive-restart *state* outside pipeline creation, geometry/
  tessellation stages (and hence tessellation with adjacency and patch-list
  topology/restart) and `VK_EXT_provoking_vertex` remain unsupported; indexed
  draws stage one contiguous vertex range (at most
  65,536 entries, including adjacency vertices). The Q32.32
  clip/perspective divides are combinational in this increment. Clipping is
  exact against the Vulkan depth range and a fixed `2w` guard band, plus the
  active user `ClipDistance` planes; provoking vertex uses the ordered triangle
  (odd strip triangles swap the first two vertices), and clipped polygons are
  fan-triangulated (one input primitive can produce up to fifteen outputs when
  eight user clip planes are active: six geometry planes + eight user planes ->
  at most 17 vertices). Perfect symmetry is not assumed between host double and
  RTL Q16.16 user distances; axis-aligned and exact-distance cases are
  byte-exact in the differential, while interpolated-color checks are bounded
  tolerance checks on each backend.
- G6.2 (third increment): the RTL rasterizer now interpolates 24-bit viewport
  depth in screen space, so the ICD no longer maps NDC z on the host. It also
  interpolates up to two four-component varying blocks, each smooth or
  noperspective, with the second block in a 192-byte triangle-record extension
  (one 16-byte block per vertex was already carried). G6.2e extends this to up
  to four non-flat locations: the 256-byte triangle record adds block 2/3 per
  vertex and the fragment record appends a final 64-byte extension line
  carrying blocks 2/3, preserving the existing 64/128/192-byte ≤2-block
  records and side-line offsets; centroid bits cover all four blocks, and 5+
  non-flat locations or unsupported precision reject loudly at pipeline
  creation. The ICD stops interpolating those locations; flat inputs still use
  the provoking-vertex host forwarding, and a fifth non-flat location is
  rejected instead of falling back to the host. Q8.24
  represents every binary32 value in [-128,128) exactly at or below 24
  fractional bits, which covers colour/UV/normal attributes (a 16.16 attribute
  would truncate values such as 0.9f across an 8-bit rounding boundary).
  G6.5 adds fixed-pattern 4×/8× MSAA on this path: the quad scan evaluates
  the four or eight sample positions, the ROP tests/writes depth and colour
  per sample, and resolves exactly into the render-pass resolve attachment.
  Sample-rate shading with `minSampleShading` in `(0, 1]` shades the lowest
  `max(1, ceil(minSampleShading * samples))` covered sample ids per pixel
  (sample id/position/mask builtins; smooth, noperspective or centroid
  interpolation and depth evaluated at each selected sample position), one FS
  invocation per selected sample, replication of the first selected sample to
  the remaining covered samples, and per-sample ROP depth/colour updates.
  G6.5i upgrades centroid inputs to the rounded Q16.16 averaged covered-sample
  position (full coverage equals the pixel centre; zero coverage is discarded;
  sample shading overrides with the selected sample position); centroid
  without its interpolation block and invalid shaded-sample counts fault 2.
  Bounded derivatives (G6.2d/G6.5i) are implemented at 1× and 4×/8× MSAA,
  including centroid-qualified inputs (the unqualified plane) and
  sample-shaded/fractional anchors, with the derivative line at byte 64 (1×)
  or byte 128 after the MSAA side line at 4×/8×; it covers blocks 0/1 only
  and keeps that offset when the G6.2e block 2/3 extension line is present.
  Derivative-producing early-Z is deferred to late-Z; derivative requests for
  the third/fourth non-flat locations reject loudly at draw validation.
- Depth is quantised to 24 bits; a depth-writing draw rewrites the whole
  `D32_SFLOAT` attachment from the 24-bit buffer (`q / 16777215`).
- The colour write mask, top-left/scissor coverage, first varying
  interpolation, depth test/write are RTL.
- The fragment shader is launched as 32-thread blocks (one warp per block),
  because the ROP walks the same fragment stream; the host reference uses 64.
- Instancing and bounded core/EXT dynamic state (viewport/scissor/count forms,
  line width, cull/front face, depth test/write/compare/bounds/bias, stencil
  test/op/masks/reference, primitive topology/restart and vertex binding
  stride) are supported through the same per-draw snapshot on both backends;
  blend/logic/extended-dynamic-state3 and geometry/tessellation remain
  unsupported. Multiple colour
  attachments are supported on the 1x render-pass path and, for 1..4
  RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 (RGBA16 attachment 0 only) targets with
  shared D24/D24S8/D32/D32S8 depth/stencil, at fixed-pattern 4x/8x MSAA
  (including per-sample stencil and fast clears). The same MRT attachments
  are accepted through dynamic rendering (1..4 colour + optional shared
  D32/D24S8/D32S8 depth/stencil, 1x or 4x/8x MSAA, per-attachment partial
  AVERAGE/NONE colour resolves when 4x/8x, combined D24S8/D32S8 depth/
  stencil with matching stencil attachment view/layout); partial render areas
  and per-attachment partial resolves are supported, while unmatched/aliased
  resolves, mismatched resolve views, unsupported resolve modes, mismatched
  secondary inheritance and suspend/resume are rejected loudly. Per-attachment
  render-pass colour resolves accept `VK_ATTACHMENT_UNUSED` slots, while
  `vkCmdResolveImage` remains per colour attachment; depth/stencil resolve uses
  a render-pass depth/stencil resolve attachment or dynamic depth/stencil
  resolve (one shared resolve view for dual aspects).
- **G6.9g render-pass secondary command buffers.** The RTL ICD path accepts
  `vkCmdBeginRenderPass` with `VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS`
  and `vkCmdExecuteCommands` for the single-subpass render pass. Secondary
  command buffers allocate at secondary level, begin with inheritance
  (matching render pass, subpass 0, optional matching framebuffer or null
  resolved to the active framebuffer at execution), and record only graphics
  state binds plus draws for the inherited render pass; nested/dynamic/
  outside-render-pass execution, query/conditional/copy/dispatch/barrier/
  timestamp/clear commands inside secondaries, mismatched render pass/
  framebuffer, unended entries and direct queue submission reject loudly with
  no partial mutation. Each accepted secondary draw runs the ordinary RTL
  PrimitiveAssembler/rasterizer/FS/ROP path (no new RTL hardware command or
  MMIO window). G6.9g.2 extends the same host-expanded path to 1..4 subpasses
  (`vkCmdNextSubpass(2)` issues only a host fence/layout update), preserve
  attachments and 1× RGBA8_UNORM colour plus bounded depth/stencil aspect
  input attachments lowered to the existing `TLD` texel fetch (RTL depth/
  stencil aspects use additive TMU format IDs 120..127 with TLD-only
  linear-layout decode); per-subpass secondary command buffers produce the same
  RTL draw jobs and byte-identical inline/secondary output
  (`multi_subpass_rtl` 399.25 s, 8 dumps/1,024 B, 4 RTL draws at 32 fragments,
  0 colour differences RefBackend vs RTL, depth within 1 24-bit step; >4
  subpasses and MSAA/non-RGBA8 input attachments remain loudly rejected).
  `secondary_commands_host`/`secondary_commands_rtl` compare 10 colour/depth/
  resolve dumps: inline vs secondary is byte-identical on each backend, and
  RefBackend vs RTL has 0 colour/resolve differences with depth within one
  24-bit step (1× and 4× MSAA resolve). `secondary_commands_rtl` runs 8 ordinary
  RTL draws in 711.16 s (1× and 4× MSAA resolve, plus rejected/valid validation
  draws) with raster 1,010 / assemble+raster 1,943, FS 2,025 or 3,049 and ROP
  1,943 or 2,967 cycles per draw. G6.9g.4 extends the same host-expanded
  multi-subpass path with multi-edge dependency chains and validated
  `VK_SUBPASS_EXTERNAL` source/destination semantics (bounded graphics
  stage/access masks, `NONE`/`BY_REGION`, self-dependency rules, loud rejection
  of unsupported flags/stages/accesses), LOAD/CLEAR/DONT_CARE/NONE_EXT and STORE
  DONT_CARE/NONE_EXT combinations (direct-write NONE contract: NONE load performs
  no clear/load access, untouched NONE-store attachments stay byte-identical and
  written attachments retain direct-rendered values as a permitted DONT_CARE
  outcome), multi-subpass preserve lists and loud rejection of aliased
  framebuffer attachment storage; a three-subpass, four-colour-attachment chain
  runs the same RTL draw/FS/TLD/ROP path with inline==secondary and
  RefBackend-vs-RTL byte-exact colour dumps (`multi_subpass_rtl`: 875.11 s,
  16 dumps/2,048 B, 0 RefBackend-vs-RTL differences on all 14 colour dumps and
  depth within one 24-bit step on the 2 original depth dumps, 10 RTL draws at
  32 fragments each). No new RTL hardware command, port, configuration or MMIO
  window is added. `VK_EXT_subpass_merge_feedback` reports truthful unmerged
  render-pass/subpass feedback (`postMergeSubpassCount` = actual count,
  per-subpass `DISALLOWED_EXT`/`NOT_MERGED_*`, original `postMergeIndex`) and
  never claims `MERGED_EXT`, with no RTL hardware or execution change.
- **G6.9g.3 dynamic-rendering secondary command buffers.** `vkCmdBeginRendering`
  accepts `VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT` and
  `vkCmdExecuteCommands` executes dynamic-rendering secondary command buffers
  (allocated at secondary level and begun with `VkCommandBufferInheritanceInfo`
  `renderPass = VK_NULL_HANDLE`, null framebuffer, subpass 0 and one
  `VkCommandBufferInheritanceRenderingInfo` in `pNext` carrying 1–4 colour
  formats, optional D32/D24S8/D32S8 depth/stencil formats and 1×/4×/8× sample
  count). The whole execute list is validated atomically against the active
  primary attachments (colour count/formats, depth/stencil formats, sample
  count, flags/viewMask, same device); secondary record-time draws validate
  their dynamic pipeline against the inherited rendering info and carry static
  viewport/scissor/depth/blend state. Non-multiview layered (`layerCount`
  1..256) dynamic secondaries are supported: the primary render instance's
  `layerCount` governs shader Layer routing, out-of-range discard, fragment
  `gl_Layer` input and per-layer RTL ROP jobs at execution, while layered
  clear-attachment validation is deferred to execution against the active
  layer count. Query/conditional/viewport-scissor inheritance, suspend/resume,
  secondary multiview (`viewMask != 0`) or primary multiview + secondary
  contents, invalid formats/sample counts, mismatched layer counts/execution,
  inline draws inside secondary contents, active query/conditional contexts and
  nested/destroyed/re-recorded secondary entries are rejected loudly with no
  partial recording or partial execution. Accepted draws are expanded
  host-side into the ordinary RTL PrimitiveAssembler/rasterizer/FS/ROP draw
  jobs (no new ISA/RTL command or MMIO window): `dynamic_rendering_secondary_host`/`_rtl`
  compare 20 dumps across 1× two-secondary colour/depth, 1× 2-target MRT + D32
  + static left-half scissor and 4× MSAA colour/depth/resolve; inline==secondary
  is byte-identical on each backend and RefBackend vs RTL colour/resolve dumps
  match byte-for-byte with depth within one 24-bit step. `run_multiview_rtl.py`
  covers 16 dumps including layered render-pass/dynamic secondaries with 0
  byte differences.
- Indirect draw/dispatch (`vkCmdDrawIndirect`, `vkCmdDrawIndexedIndirect`,
  `vkCmdDispatchIndirect` and the bounded `*IndirectCount` forms) is supported
  from the ICD.  The RTL CP has no indirect-argument fetch command, so the host
  glue reads the argument block from the UMA memory image at submit time and
  feeds the existing direct draw/dispatch path; the raster/ROP and AISA work
  still runs in the model.  `drawCount`/`maxDrawCount` is bounded by
  `maxDrawIndirectCount = 65535`.  Instancing is supported: the ICD launches the
  vertex stage once per instance with `GRAPHICS_INSTANCE_INDEX`
  (`firstInstance + i`), stages that instance's divisor-selected attributes,
  and the RTL primitive assembler loops over the contiguous per-instance
  vertex blocks internally (`ASM_INSTANCE_COUNT`/`ASM_INSTANCE_STRIDE`).  The
  backend limit is 64 instances per draw, divisor 1..65535, and 1,048,576
  instanced vertex records; a zero `instanceCount` is a recorded no-op.

### 5.8 RTL texture unit (G6.6b/c/d/e increments 1–4)

Status: **implemented and verified for the frozen increment-5 subset.**  A
class-5 `TEX`/`TXL`/`TLD`/`TEX.GRAD` no longer faults on the RTL path.  Each CU
owns one `TextureUnit` (`hw/src/main/scala/aurora/TextureUnit.scala`) and its
memory port is the third input of the CU's `CuMemArbiter`; no top-level memory
port was added.  The SIMT core treats it as a second single-outstanding unit
beside the LSU (`texActive`, per-warp `texBlocked`, scoreboard dispatch/complete,
and a done latch that waits for it).

**Supported.**  One sampled 2D image, bounded 2D array image, bounded
cube/cube-array image or bounded 3D volume image (RGBA8 UNORM/sRGB/UINT/SINT,
BC1/BC2/BC3 UNORM/sRGB, BC4/BC5 UNORM, bounded ASTC LDR all 14 2D footprints
(4x4,5x4,5x5,6x5,6x6,8x5,8x6,8x8,10x5,10x6,10x8,10x10,12x10,12x12)
UNORM/sRGB, and R8/R16/D16/D32 shadow formats; G6.6l/G6.6r.4 volumes accept
the uncompressed RGBA8 and shadow formats plus bounded 2D-slice ASTC standard
2D footprints and reject BC/non-standard/HDR-profile volumes loudly), up to
13 packed or strided mip levels, up to 64 array layers (G6.6j), 6..60 cube
face layers in multiples of 6 (G6.6k), or depth 1..256 for a volume (G6.6l),
a 48-byte descriptor at constant-bank offset `rb` (`0x900 + slot*48` from the
ICD), warp-uniform `rb`, `TEX` sample with nearest/bilinear filtering (LOD 0
for explicit/no-mip sampling, descriptor bias), `TXL` with an explicit
per-lane F32 LOD in `ra+2`, `TLD` integer texel fetch with optional explicit
mip selection (`imm18` `0x20|GPR` names a per-lane signed i32 Lod in the existing
`TexReq.bias` slot, validates against the descriptor mip count with code-3
out-of-range faults, selects `mipW/mipH/mipD`/base/pitch/slice and scales cube
gather taps; cube/cube-array integer texel fetch uses the additive TLD selector
4 in `ra+2` with flattened face/layer in `ra+6`; legacy `imm18=0` keeps mip-0
encoding/addresses/dimensions; legacy
RGBA8 UINT/SINT/A8B8G8R8 integer sampled descriptors support multi-mip
TEX/TXL/TEX.GRAD/TLD nearest selection while non-legacy integer formats stay
single-mip), and `TEX.GRAD` with
the four UV derivatives in `ra+2..ra+5` (`ddx_u, ddx_v, ddy_u, ddy_v`) and an
optional compare reference in `ra+6`.  Arrayed descriptors set flag bit 7,
carry the layer count in the high 16 bits of the `MIP_COUNT` word, and pass
the per-lane layer coordinate in the additive operand slot `ra+7` (F32 bits
for normalized sampling converted with exact `floor(x + 0.5)`, signed i32 for
TLD).  Cube descriptors set flag bit 27, carry the face count (6 or 6*N) in
the `MIP_COUNT` high 16 bits, and read direction F32 bits from `ra+0`, `ra+1`
and `ra+6`; cube-array mode also sets bit 7 and passes the per-lane cube index
in `ra+7` (validated over `layerCount/6`). Cube/cube-array gradient LOD uses
compiler-projected face-local `(s,t)` derivatives (shared face table and
major-axis tie rule), and 3D non-anisotropic gradient LOD includes W
derivatives scaled by depth; implicit LOD is signed Q16.16 log2 so positive
bias can cancel magnification LOD before minLod/maxLod clamping.  Each layer/face stores a complete
mip ladder at `base + layer*layerStride` (`layerStride = mipStride*mips` when
strided, otherwise the packed total of all levels, including BC/ASTC block
rows); filtering/clamping/anisotropy/compare never cross into another layer.
An out-of-range layer or cube index deterministically faults with code 3 (the
Vulkan undefined/robust case), as does a zero/NaN cube direction; non-arrayed
non-volume descriptors ignore `ra+7` and always select layer 0.  Cube TLD is
accepted for the bounded gather tap selector 0..3 and the additive integer
texel-fetch selector 4; other selectors, legacy cube compare+`TEX.GRAD`
without the `rc` reference encoding and bad cube layer counts fault with
descriptor code 1; implicit-LOD cube/cube-array
shadow compare uses class-5 `TEX.CUBE` opcode 9 (x/y in `ra+0/1`, gradients
in `ra+2..5`, z in `ra+6`, cube index/layer in `ra+7`, compare reference in
`rc`) with the same seamless cross-face tap mapping; shadow-compare
anisotropy is supported on depth formats (G6.6p) and compares per ellipse/W
tap before the exact equal-tap average.  Volume descriptors set flag bit 28, carry base depth in the
`MIP_COUNT` high 16 bits (must have bits 7/27 clear), put the W address mode
in flags bits 29..30, and read normalized W / signed TLD z from `ra+7`; mip
levels halve depth (minimum 1) and pack `depth_i` z-slices per level.  W uses
the same exact `FloatToQ16` transform as U/V, nearest selects one texel,
linear filters U/V bilinearly per z slice for the two clamped slices and
blends the two 8-bit results by `(b0*(65536-tz)+b1*tz+32768)>>16` (8 taps
maximum), `CLAMP_TO_BORDER` in W returns the border colour, integer volumes
stay nearest/TLD raw, and TLD z out of `[0, depth)` faults code 3.  G6.6p
adds volume anisotropy: `TEX.GRAD`'s optional `rc` names two registers with
raw `(ddx_w, ddy_w)` F32 bits scaled by depth, W taps are selected from
`wLen = max(|ddx_w*depth|, |ddy_w*depth|)` relative to the in-plane minor
length, W offsets use the same centred Q16.16 spacing, `uvTaps*wTaps` is
capped at 4 linear (32 raw taps) or 8 nearest, the implicit-LOD minor length
is `min(uvMinor,wLen)` when `wLen!=0`, and fixed-axis `TEX`/`TXL` volumes cap
UV taps at the same budget with one W slice.  Volume compressed formats are bounded to 2D-slice ASTC using standard 2D
footprints 16..43 (UNORM/sRGB); BC volumes, non-standard volume footprints
44..59, reserved IDs 60..63, HDR-profile volumes/HDR blocks and dual-plane
volume blocks fault/reject code 1; array/cube flags on volume descriptors and
out-of-range volume depth fault descriptor code 1; compare+anisotropy on
volume depth formats is supported.  ASTC volume mip geometry packs
`depth_i = max(1, depth>>i)` slices with `slice_size_i = pitch_i * ceil(height_i/bh)`
(block rows), addresses `z` at `mip_base + z*slice_size`, and decodes block
local `(x%bw, y%bh)` with padded edge blocks; TLD z, nearest/linear/trilinear
U/V/W and 2D-slice transfers all use that same geometry.
G6.6r wires the GLSL/Vulkan explicit-gradient and nonzero-Lod surface onto
the existing TMU (`textureGrad` -> `TEX.GRAD` with W gradients in `rc`,
nonzero/dynamic float `textureLod` -> `TXL` with `ra+2` Lod and `ra+7`
W/layer; non-cube compare TXL with explicit Lod in `ra+2` and reference in
`ra+3` also executes on the RTL TMU, while raw cube compare+TXL remains a
loud descriptor fault and cube explicit Lod uses `TEX.CUBE`); the RTL TMU
executes the same TXL/TEX.GRAD semantics for 3D volumes and depth compare. 3D shadow compare on the Vulkan
path is tested through a patched SPIR-V Dim=3D/Depth=1 Dref fixture for
implicit and explicit Lod 0.
Nearest/bilinear, nearest-mip or trilinear mip selection,
CLAMP_TO_EDGE/REPEAT/MIRRORED_REPEAT/CLAMP_TO_BORDER (transparent black,
opaque black or opaque white), and per-lane RGBA F32 in `rd..rd+3`.  RGBA8
UINT/SINT return raw zero/sign-extended 32-bit channel words from `TEX`/`TLD`
with nearest filtering only.  Depth compare
(`ra+2` reference for TEX / `ra+3` for TXL / `ra+6` for TEX.GRAD, all eight
`VkCompareOp`s, R8/R16/D16/D32, 1/2/4-byte
texels, nearest or 2×2 weighted-linear PCF, border-depth interaction) and a
bounded rotated elliptical anisotropy filter (G6.6o: 1/2/4/8-tap budget,
signed derivative covariance and major eigenvector rotation, minor-axis LOD,
max 8 sub-samples/32 raw bilinear taps per mip; `TEX.GRAD` derives the
ellipse, while `TEX`/`TXL` keep the fixed U-axis maximum extended to odd
sixteenths, volumes use the bounded UV/W budget and compare+anisotropy samples
each tap as compare/PCF before the equal-tap average) are supported.
The descriptor is validated (width/height 1..4096, the
format-dependent row size, filter 0/1, wrap 0..3, format 0..15, BC
base/pitch/stride block alignment, integer formats require nearest filtering,
no sRGB/trilinear flags; non-legacy integer formats require exactly one mip
level and TEX/TLD only (TXL and implicit-LOD `TEX.GRAD` fault), while legacy
RGBA8 UINT/SINT/A8B8G8R8 integer formats allow packed multi-mip ladders and
nearest TEX/TXL/TEX.GRAD/TLD selection; depth formats only with compare, compare only
on depth formats and only for TEX/TXL (non-cube; `ra+3` reference)/TEX.GRAD/
TEX.CUBE or bounded R8/R16/D16/D32 raw-depth TLD (raw cube compare TXL
faults code 1; raw-depth TLD bypasses descriptor swizzle so the
compiler applies the scalar shadow-result mapping after compare), cube TLD accepted only for the bounded gather tap encoding (selector 0..3) and integer cube/cube-array texel fetch (selector 4),
compare+anisotropy
accepted on depth formats (including volumes), anisotropy only on colour or
depth formats and not TLD, `TEX.CUBE` only on cube compare descriptors, legacy format 0..43 plus the additive ranges 64..77/78..91, 96..119, 120..127, 128..166 and 167..174 below, compressed
base/pitch/stride alignment to the 8/16-byte block size, mip count <= 13, mip
stride 0 or a multiple of 4, `minLod <= maxLod`, arrayed layer count 1..64
with flag bit 7 and exactly 0 without it, cube face count 6 or 6*N up to 60
with bit 27, volume depth 1..256 with bit 28 (and no array/cube; compressed volumes only
2D-slice ASTC standard 2D footprints 16..43 without bit 31, or the additive
HDR RGBA16F volume IDs 78..91), W address bits 29..30 zero without bit 28,
bit 31 ASTC HDR-profile selector (not on volumes, and not on RGBA16F IDs
64..91) and border colour 0..2); the G6.9g/rptmux additive HDR RGBA16F
descriptor IDs 64..77 (2D) / 78..91 (2D-slice volume) require nearest
filtering, one mip level, no sRGB/trilinear/compare/anisotropy/array/cube
flags and 2D/volume TEX/TLD only, returning exact half->float32 channel words;
reserved 60..63, BC6H/BC7 92..95 and true 3D ASTC blocks reject loudly. A bad
descriptor or unsupported/illegal ASTC block faults
with code 1, TLD outside the image with code 3, non-uniform `rb` with code 1.
Integer CLAMP_TO_BORDER yields integer words (0/0/0/0, 0/0/0/1 or 1/1/1/1),
matching the emulator and RefBackend.
`useMmu=true` faults loudly because the TMU samples physical image addresses.

**Separate image/sampler objects.** Non-arrayed `SAMPLED_IMAGE` + `SAMPLER` descriptor pairs are merged by the compiler/ICD into the same 48-byte TEX descriptor slots used by combined image samplers at compile/dispatch time; distinct `(image,sampler)` pairs consume distinct slots within the existing 32-slot table, and combined-image-sampler encodings/ABI remain unchanged. This is a host/ICD/compiler path with no RTL/ISA change; separate-sampler arrays and YCbCr separate combinations reject loudly on both backends.

**Packed 4:4:4:4 formats (`VK_EXT_4444_formats`).** The TMU bounded generic Vulkan-magic decode path accepts `VK_FORMAT_A4R4G4B4_UNORM_PACK16` and `VK_FORMAT_A4B4G4R4_UNORM_PACK16` (large-format magic payloads `0xbb9ffa20`/`0xbb9ffa21`), expanding packed 4-bit nibbles exactly to 8-bit channels for nearest/linear/TLD sampling with canonical 2-byte alignment/pitch; unknown magic, sRGB/compare flags and odd alignment fault code 1. Host/ICD format table, extension dependency metadata and per-format feature gating gate image/view use; attachment/storage/vertex roles reject loudly.

**Bounded YCbCr planar and packed conversion (`VK_KHR_sampler_ycbcr_conversion` / `VK_EXT_ycbcr_2plane_444_formats`).** Internal descriptor format IDs 96/97 carry the 8-bit 2-plane 4:2:0/4:2:2 and 3-plane 4:2:0 formats (3-plane chroma uses the interleaved even/odd chroma bytes); additive IDs 102..116 carry the 15 core Vulkan 1.1 10/12/16-bit planar formats (2-plane 420/422, 3-plane 420/422/444; 10X6/12X4 samples unpack from 16-bit words with residual-bit masking); IDs 101 (8-bit) and 117..119 (10/12/16-bit) carry the optional `VK_EXT_ycbcr_2plane_444_formats` 2-plane 444 formats with full-resolution chroma geometry; IDs 167..174 carry the eight single-plane packed 4:2:2 UNORM formats (2x1 texel blocks of 4 bytes for 8-bit or 8 bytes for 10/12/16-bit packed words, G-style `Y0,Cb,Y1,Cr` or B-style `Cb,Y0,Cr,Y1` layout, `TEXTURE_FORMAT_MAX=174`). The 48-byte descriptor uses the unused `MIP_STRIDE` bits for conversion model/range/chroma-offset/filter/swizzle config. The 8-bit path keeps its pinned round-to-integer bilinear/output contract; high-bit paths use a Q16.16 fractional raw-sample contract with generalized integer range expansion `K=floor(2^32/span)` over `2^32` and exact integer Q16/UNORM conversion, plus wide raw tap registers and nearest Q16 high-bit coordinates. RTL TMU implements high-bit multi-planar and packed 4:2:2 sampling; companion single-plane high-bit formats (`R10X6*`, `R12X4*`, `R16G16_UNORM`) use the generic Vulkan-magic decode path on RefBackend, while RTL reports them transfer-only and rejects generic integer/high-bit descriptor sampling loudly. Packed 4:2:2 images are bounded to 2D single-mip/single-layer 1x sampled/transfer with `COLOR` aspect block copies/views and CLAMP_TO_EDGE-only samplers; optional high-bit 2-plane 444/packed unsupported shapes, odd subsampled extents, misaligned copies, reserved config bits, TLD/TEX.CUBE and invalid descriptors reject loudly. With `VK_EXT_ycbcr_image_arrays`, feature-gated 2D/2D_ARRAY YCbCr images use 64-byte aligned per-layer strides and `TextureUnit` selects the arrayed layer for sampling, while cube/plane-array/feature-off forms reject loudly. See `docs/06` §101/§124/§157.

**Bounded generic-format decode (IDs 128..166).** Additive descriptor IDs `128..166` map supported R5G6B5/A1R5G5B5/A2B10G10R10 UNORM/UINT and R8/R8G8/R16/R16G16/R16G16B16A16/R32/R32G32/R32G32B32A32 UNORM/SNORM/UINT/SINT/SFLOAT and packed UFLOAT formats onto the bounded generic decoder for bounded nearest single-mip 2D/2D-array/cube/cube-array TEX/TLD sampling/fetch, 4x/8x `sampler2DMS` sample-index fetch and block-texel raw `R16G16B16A16*`/`R32G32*`/`R32G32B32A32*` views (1/2/4/8/16-byte texel extraction, exact half/word/UNORM/SNORM/packed-UFLOAT decode with 3-bit kind metadata, layer-major array indexing/layer-stride mode, raw nearest cube edge taps, MSAA sample address interleave, border/swizzle, alignment/pitch validation). IDs `154..163` add the mandatory SNORM/UNORM formats (R8_SNORM, R8G8_UNORM/SNORM, canonical R8G8B8A8_SNORM/A8B8G8R8_SNORM, non-compare R16_UNORM, R16_SNORM, R16G16_UNORM/SNORM, R16G16B16A16_UNORM/SNORM); IDs `164`/`165` add `B10G11R11_UFLOAT_PACK32`/`E5B9G9R9_UFLOAT_PACK32` (kinds 5/6, layouts 12/13; exact zero/subnormal/inf/canonical-NaN handling and alpha 1.0, bit-identical to `format_info.cpp`); ID `166` adds `R10X6G10X6B10X6A10X6_UNORM_4PACK16` (layout 14, 8-byte packed four 10-bit UNORM at offsets 6/22/38/54, high bits of each 16-bit word; `VK_EXT_rgba10x6_formats` feature gating in the ICD). Compare-enabled R16_UNORM shadow sampling keeps legacy ID 13. The ICD emits these IDs for supported sampled descriptors and rejects unsupported generic RTL forms (linear/aniso/trilinear, multi-mip, volume, compare/min-max reduction) loudly; host RefBackend keeps its wider generic 2D linear/packed-mip path while array/cube use the bounded nearest single-mip contract; IDs `0..127`, the `VK_EXT_4444_formats` magic path and legacy magic encodings remain unchanged. IDs `167..174` are the packed 4:2:2 YCbCr space above; other IDs above 174 and non-generic/unmapped formats stay RefBackend-only with loud RTL faults.

**Bounded depth/stencil input-attachment decode.** Additive TMU format IDs 120..127 select the linear image layout and aspect for render-pass depth/stencil input attachment reads: D16/X8_D24/D24S8 depth decode UNORM to exact RNE binary32 and return `(depth,0,0,1)`, D32/D32S8 depth return raw F32 bits, and S8/D24S8/D32S8 stencil return raw 8-bit integer in `.x` with `.y=.z=0`, integer `.a=1` matching RefBackend. The path is TLD-only with mip 0, layer 0, nearest/clamp identity addressing and aligned base/pitch; non-TLD ops, flags/mips/layers, unaligned layout and mismatched aspects fault code 1. Other input-attachment format IDs reject loudly (IDs 128..166 are the generic-format path below, not depth/stencil input attachments).

**Descriptor flags (G6.6f/G6.6j/G6.6k/G6.6l).**  In addition to the existing
bit 0 sRGB, bit 1 trilinear, bits 2..3 border colour, bits 4..5 anisotropy,
bit 6 compare, bit 7 arrayed (G6.6j 2D array / G6.6k cube array; layer or
face count in `MIP_COUNT` bits 16..31, with `MIP_COUNT` bit 15 selecting the
backward-compatible partial-range sampled-view layer-stride mode where
`MIP_STRIDE` carries the absolute full-image per-layer byte stride and view
mips remain packed relative to the descriptor base), bits 8..15 signed Q4.4 bias, bits
16..18 compare op, bits 19..22 / 23..26 implicit-LOD `minLod` / `maxLod`
clamp (each quantized to an integer mip level 0..15, 15 saturating to
`mipCount-1` = `VK_LOD_CLAMP_NONE`), and bit 27 cube descriptor (G6.6k),
**bit 28 is the G6.6l volume descriptor**, **bits 29..30 are its W address
mode (clamp/repeat/mirror/border)**, and bit 31 remains reserved.  The ICD writes `round(clamp(VkSampler
minLod/maxLod, 0, 15))`; the clamp is applied after the bias and only for
`TEX.GRAD`. `VK_EXT_image_view_min_lod` folds the view-relative `minLod` into
these same Q8.8 bounds (raising both after the sampler clamp so the view
minimum wins), and rejects fetch/gather bindings whose `minLodInteger`
exceeds the view `baseMipLevel` loudly without changing RTL fields.

**Fixed-point contract (normative).**  UV is converted to Q16.16 with exact
integer arithmetic (`FloatToQ16`): clamp saturates to `[0, 0x10000]`, repeat
uses the fractional part (`floor(x*65536) mod 65536`), and mirrored repeat
flips `frac` when `floor(x)` is odd (the parity comes from the F32 bits, not
floating-point arithmetic).  Nearest uses `floor(u*width)` clamped; bilinear
uses `fx = u*width*65536 - 0x8000`, floor for `x0`, 16-bit `tx`,
index-clamped `x0/x1`, then `h = c0*(65536-t) + c1*t`,
`v = h0*(65536-ty) + h1*ty`, `out8 = (v + (1<<31)) >> 32`.  RGBA8 becomes F32
through a 256-entry exact `float(c)/255.0f` ROM (UNORM) or the canonical sRGB
EOTF ROM (sRGB), so the sampling result is bit-exact against the Python
fixed-point model.  The host float reference is only allowed a one-LSB
difference on bilinear edges.

**Implicit-LOD contract (G6.6f, normative).**  `TEX.GRAD` converts each F32
derivative to `mag(x) = floor(min(|x|, 64) * 65536)` (NaN -> 0, infinities
saturate), scales it by the mip-0 width or height, clamps each product to
`0xffffffff`, and takes
`rho = max(mag(ddx_u)*w, mag(ddx_v)*h, mag(ddy_u)*w, mag(ddy_v)*h)` in
Q16.16.  This is the largest axis-aligned derivative, not the Euclidean
ellipse.  The LOD is piecewise-linear log2: with `msb` the highest set bit of
`rho`, `lodQ = (msb-16)<<16 + ((rho >> (msb-8)) & 0xff)<<8` (0 when
`rho < 65536`).  The signed Q4.4 bias times 4096 is added, then the
`[minLod, maxLod]` clamp from the descriptor; `mipA = lodQ>>16`,
`mipB = min(mipA+1, mipCount-1)`, and the trilinear weight is `lodQ&0xffff`
(nearest-mip rounds with `(lodQ+0x8000)>>16`).  The Python emulator,
RefBackend and RTL implement exactly this integer contract.

**Cube/cube-array fixed-point contract (G6.6k, normative).**  Each F32
direction component is converted to an unsigned magnitude with the same
integer contract as `FloatToQ16.magnitude`: `floor(min(|x|, 64) * 65536)`
(NaN -> 0, infinity -> 64.0, subnormals floored); its sign is the F32 sign
bit.  The major axis is selected by unsigned magnitude with ties ordered X,
then Y, then Z, and face plus signed two's-complement `sc`/`tc` follow the
public Vulkan/GLSL table (+X face 0 `sc=-z tc=-y`, -X face 1 `sc=+z tc=-y`,
+Y face 2 `sc=+x tc=+z`, -Y face 3 `sc=+x tc=-z`, +Z face 4 `sc=+x tc=-y`,
-Z face 5 `sc=-x tc=-y`).  With `ma = |major|` and signed fixed-point
`sc`/`tc`, the face-local Q16.16 coordinates are
`sQ = floor(((ma + sc) * 32768) / ma)` and
`tQ = floor(((ma + tc) * 32768) / ma)` (range 0..65536).  The face layer is
`face`, or `face + cubeIndex * 6` for a cube array where
`cubeIndex = floor(x + 0.5)` (ties toward +infinity) over `layerCount/6`;
out-of-range/NaN/infinity indices and zero/NaN directions fault code 3.
G6.6n makes cube filtering seamless across face edges within the same cube:
out-of-face integer filter taps on bilinear/trilinear/TEX.GRAD-anisotropy,
BC/ASTC and compare paths map to the adjacent face at the cube edge/corner
with flipped/rotated coordinates (`face` offset changes, cube-array
`cubeIndex*6` base stays fixed, so taps never cross array layers); single-tap
nearest keeps face-edge clamping.  Cube faces must be square (`width ==
height`), and non-square cube descriptors fault code 1 loudly.  Cube
`TEX.GRAD` uses the bounded rotated-ellipse LOD/anisotropy contract over the
x/y direction derivatives; cube shadows accept explicit Lod 0 `TEX` compare
and implicit-LOD `TEX.CUBE` opcode 9 compare (compare reference in `rc`) with
seamless cross-face compare taps.  Bounded cube TLD gather (class-5 opcode 3,
flag bit 27) reads per-lane direction x/y/z in `ra+0/1/6`, tap selector 0..3
in `ra+2`, signed cube array index in `ra+7` when bit 7 is set, and the
descriptor offset via `rb` (compiler uses `ra+3`); each tap computes
`x0=floor((sQ*size-32768)/65536)`, `y0=floor((tQ*size-32768)/65536)` and maps
`(x0+dx, y0+dy)` through the same seamless face table (R=+Y, G=+X+Y, B=+X,
A=base).  Compare-enabled `D32_SFLOAT` cube TLD returns raw depth in channel
0 (0/0/1.0 in G/B/A) before swizzle; invalid tap selector faults code 1 and
zero/NaN directions or out-of-range cube indices fault code 3.  Cube/cube-array
shadow compare uses class-5 `TEX.CUBE` for implicit LOD (direction x/y/z in
`ra+0/1/6`, face-local derivatives in `ra+2..5`, compare reference in `rc`,
optional cube index in `ra+7`) and for explicit nonzero/dynamic Dref Lod via the
compiler's synthesized isotropic per-level face-local gradients in the same
gradient slots; raw cube compare TXL is a loud code-1 fault and cube
explicit-Lod compare keeps this `TEX.CUBE` synthesized path (non-cube compare
TXL uses explicit `ra+2` Lod and `ra+3` reference), and the existing TMU
gradient/compare semantics are unchanged.
Additive cube/
cube-array integer texel fetch (selector 4 in `ra+2`) reads signed i32 `(u,v)`
from `ra+0/1` and the signed i32 flattened face/layer selector from `ra+6`
(0..layerCount-1) without direction mapping, applies the selected mip
dimensions from the optional TLD Lod operand, faults code 3 for out-of-range
layer/u/v/Lod, and faults code 1 for selector values outside 0..4.  The ICD
compiler lowers the bounded integer `ivec3(layer,u,v)` cube fetch extension to
this encoding; cube fetch offsets and Sample operands reject loudly.
The Python emulator, RefBackend, RTL TMU and TMU testbench implement exactly
this integer contract.

**Block compression (increment 3).**  Each tap computes the 4x4 block address
from `(x>>2, y>>2)` and the descriptor pitch (bytes per 4-row block line); the
64-byte cache line is already resident, so an 8- or 16-byte block is extracted
from it without a second memory access.  Decode is the exact integer contract
shared with `sw/aurora_asm/bc.py` and `sw/vulkan/src/backend/bc_decode.h`:
RGB565 bit replication, truncating `/3` colour interpolation, BC2/BC3
four-colour mode, BC1 transparent black in three-colour mode, truncating `/7`
and `/5` alpha tables, BC2 nibble alpha (`a*17`), BC4 R-only and BC5 R/G.
Compressed mip geometry uses `ceil(w/4)*blockBytes` per block line and
`ceil(h/4)` lines; level 0 uses the descriptor pitch.  Filtering and sRGB
decode consume the decoded RGBA8 values exactly like the RGBA8 path.

**Bounded ASTC (G6.6h/G6.6r/G6.6r.2/G6.6r.3/G6.6r.4/G6.6r.6).**  ASTC descriptor format words 16..43
cover all 14 standard 2D footprints (4x4,5x4,5x5,6x5,6x6,8x5,8x6,8x8,10x5,
10x6,10x8,10x10,12x10,12x12) and 44..59 cover eight bounded non-standard
footprints (6x4,4x6,7x5,8x7,9x8,9x9,11x9,11x11), UNORM (even) / sRGB (odd)
with 16-byte blocks (60..63 reserved/rejected).  A tap computes the block address from
`(x/bw, y/bh)` and the descriptor pitch (bytes per block row) and slices the
16-byte block from the resident 64-byte cache line (`(addr[5:4])*128` bits),
so blocks never straddle a line because the descriptor enforces 16-byte
alignment.  The combinational `AstcDecode` object implements the same exact
integer contract as `sw/aurora_asm/astc.py` and
`sw/vulkan/src/backend/astc_decode.h`: 2D LDR void-extent blocks (UNORM16
colour and extent validation); all valid 2D block modes whose weight grid fits
the footprint with 24..96-bit weight streams and at most 64 weights; all 12
weight ranges with exact BISE decode/unquantization; 1, 2, 3 or 4 partitions
with `hash52` partition selection (including the 4-way `d` term) and shared
CEM or generic per-partition class/M bits (additional CEM bits below the
weight stream; 8 extra bits for four partitions, <=18 endpoint integers);
dual-plane weights with CCS (dual-plane four-partition blocks are illegal,
and all dual-plane volume blocks are rejected by the volume contract);
LDR endpoint modes 0,1,4,5,6,8,9,10,12,13; fixed-point weight infill
(`Ds = (1024+floor(bw/2))/(bw-1)`, `Dt = (1024+floor(bh/2))/(bh-1)` for
non-square footprints, 4:4 grid coordinates and `w11=(fs*ft+8)>>4`,
`i=(p00*w00+...+p11*w11+8)>>4`); and endpoint interpolation
`C=floor((C0*(64-i)+C1*i+32)/64)` with 16-bit expansion `(c<<8)|c` in linear
mode / `(c<<8)|0x80` for sRGB RGB endpoints.  The top 8 bits feed the same
filter and sRGB LUT as BC.  Descriptor flag bit 31 opts into the bounded HDR
profile on even ASTC descriptors only: HDR endpoint modes 2,3,7,11,14,15 and
HDR void-extent decode with exact integer LNS endpoint unpacking, 16-bit
interpolation, LNS-to-FP16 and saturating round-to-nearest FP16->UNORM8 output
(not an RGBA16F/HDR float surface; LDR endpoints inside the HDR profile stay
linear).  G6.6r.6 adds additive internal format IDs 64..77 for the 14 standard
2D footprints as bounded ASTC HDR-profile RGBA16F surfaces: the shared decoder
returns four binary16 words (exact `lnsToHalf`, exact integer
`unorm16ToHalf(C/65536)` for LDR/CEM14-alpha linear channels, raw HDR
void-extent half words and `(c<<8)|c` LDR void-extent expansion) and the TMU,
emulator and RefBackend convert them to F32 output bit-for-bit via
`AstcDecode.halfToF32`/`astc_half_to_f32`.  This bounded slice is 2D
single-layer nearest TEX/TLD with one mip; bit31, sRGB/trilinear/compare/
anisotropy/array/cube/volume, multi-mip, TXL/TEX.GRAD, dual-plane blocks and
non-standard/reserved IDs fault/reject code 1 loudly.  The RTL widens the
internal format register to 8 bits, adds `texAstcF16` and 16-bit per-tap half
capture, and leaves all existing UNORM/sRGB/RGBA8 and bit31 HDR-profile paths
unchanged.  Without bit 31 (or on odd/non-ASTC descriptors) HDR endpoint
modes/void-extent, dual-plane four-partition blocks, blocks requiring more
than 18 endpoint values, reserved footprint IDs 60..63, reserved/illegal block
modes, grid overflow and insufficient endpoint bits assert the decode fault
flag and the TMU returns fault code 1; they never produce garbage.  Compressed mip geometry
uses `ceil(w/bw)*16` bytes per block row and `ceil(h/bh)` rows, with level 0
using the descriptor pitch.  The same block geometry/alignment rules apply to all
footprints in the ICD and RefBackend; partial-footprint image edges use the
padded `ceil(w/bw) x ceil(h/bh)` grid and decode the whole edge block with
image-edge clamping.  G6.6r.2/G6.6r.5 compressed copies accept bounded
block-aligned partial 2D/array subregions, block-aligned padded row/height
strides and padded edge blocks (image-buffer and image-image) for both ASTC
and BC1..BC5 (8-byte BC1/BC4 and 16-byte BC2/BC3/BC5 4x4 blocks, UNORM/sRGB
exact-format), including 2D-slice z ranges in ASTC volumes; BC compressed 3D
volumes and non-standard/HDR/dual-plane volume combinations are rejected
loudly, and Vulkan ASTC HDR (`*_SFLOAT_BLOCK`) formats stay rejected by the
ICD.
The `AstcDecode` volume flag accepts only standard 2D footprints 16..43 and
rejects HDR-profile/HDR blocks, non-standard footprints 44..59, reserved
60..63 and dual-plane blocks with fault code 1; the exact per-texel bytes are
shared with `astc.py` and `astc_decode.h` (2D-slice volume sampling adds no
new descriptor/flag word).

**Mips and LOD (increment 2).**  Level geometry is the descriptor contract:
level 0 uses `width/height/rowPitch`, level *i* is
`max(1,width>>i) x max(1,height>>i)` with `width_i*4` bytes/row (or
`ceil(width_i/4)*blockBytes` for BC); a non-zero `mipStride` places level *i*
at `base + i*stride`, zero means the packed ladder.  LOD is
`floor(clamp(lod,0,32)*65536)` (TXL) or 0 (TEX), plus the signed Q4.4
descriptor bias, clamped to `[0, (mipCount-1)<<16]`.  Nearest mip is
`floor((lodQ+0x8000)/65536)` clamped.  Trilinear (flag bit 1) samples
`mipA = lodQ>>16` and `mipB = min(mipA+1, mipCount-1)` and blends the two
8-bit bilinear results with `(a*(65536-w) + b*w + 32768) >> 16`.  sRGB decode
(table bit 0 or a format-1/5/7/9 encoding) is applied to all four filtered
8-bit channels including alpha; filtering in linear space is deferred.

**Depth compare (increment 4).**  UNORM depth quantises the reference as
`round(clamp01(ref)*maxv)` and compares integers; D32 compares IEEE-754 bit
patterns with ordered predicates (NaN makes every ordered compare false and
NOTEQUAL true).  The reference is the left operand.  A nearest compare
returns 0/255 in the 8-bit lane domain; linear averages a 2×2 set of compare
bits with the same Q16.16 blend as colour filtering, then encodes through the
exact `c/255` ROM.  CLAMP_TO_BORDER compares against border depth 0
(transparent/opaque black) or 1 (opaque white).  This is documented 2×2 PCF,
not an implementation-defined multi-tap hardware PCF.

**Bounded rotated elliptical anisotropy (G6.6o, LOD from G6.6f).**  The
descriptor bits 4..5 carry the sampler maximum `maxAnisotropy` 1/2/4/8
(codes 0..3; `maxSamplerAnisotropy` reports 8).  For `TEX.GRAD` (including
cube/cube-array and the implicit-LOD cube-shadow path) the shared fixed-point
contract in `texture_aniso_ellipse()` (`backend.hpp`) is:
- raw derivative magnitude `mag(x) = floor(min(|x|,64)*65536)`; signed scaled
  components `a = sgn(ddx_u)*min(mag*width,0x7fffffff)` (b/c/d likewise with
  `ddx_v*height`, `ddy_u*width`, `ddy_v*height`);
- covariance `xx = sat(((a*a+c*c)>>16),0x7fffffff)`,
  `yy = sat(((b*b+d*d)>>16),0x7fffffff)`,
  `xy = clamp_floor((a*b+c*d)>>16, ±0x7fffffff)`, using arithmetic right shift
  (floor) for `xy`;
- discriminant `discSq = sat(min(qmul(dx,dx)+min(4*qmul(|xy|,|xy|),
  0x7fffffff),0x7fffffff))` where `dx=|xx-yy|`, `qmul(u,v)=min((u*v)>>16,
  0x7fffffff)`, `disc=isqrt(discSq<<16)`, `lambdaMax/LambdaMin =
  sat((trace ± disc)>>1)`;
- minor footprint `minorLen = isqrt(lambdaMin<<16)` selects the signed Q16.16
  implicit LOD through the existing piecewise-linear `lod_from_rho` (`rho==0`
  maps to -128 levels so positive bias can cancel magnification LOD before
  the bias and `[minLod,maxLod]` clamp); cube/cube-array gradients arrive with
  direction derivatives already projected to face-local `(s,t)` and 3D
  gradients include W derivatives scaled by depth; taps are 1 when
  `maxAnisotropy==1` or `lambdaMax==0`, cap when
  `lambdaMin==0`, else 8/4/2 when the cap permits and `lambdaMax` is at least
  64/16/4 times `lambdaMin`, else 1;
- major eigenvector `vx = max(lambdaMax-yy,0)`, `vy = xy`; zero vector
  falls back to +U; otherwise `vlen = isqrt(min(qmul(vx,vx)+qmul(|vy|,|vy|),
  0x7fffffff)<<16)`, `cos = min((vx<<16)/vlen,65536)`,
  `sin = sign(vy)*min((|vy|<<16)/vlen,65536)`;
- ellipse tap `s` of N uses `off = (2*s+1-N)*32768` Q16.16 texels,
  `du = floor(cos*off/65536)`, `dv = floor(sin*off/65536)`; taps are spaced
  one texel across N texels and each is nearest or bilinear at the selected
  mip, with seamless cross-face cube mapping and at most 8 sub-samples
  (32 raw bilinear taps per mip).  `TEX`/`TXL` (no derivatives) keep the fixed
  U-axis maximum with offsets `((2*s+1-N)*65536)/(2*N)` (old ±0.25 and
  ±0.125/±0.375 plus odd sixteenths for N=8).  Non-anisotropic `TEX.GRAD`
  (`maxAnisotropy==1`) keeps the original L-infinity LOD and single tap.
  The 8-bit results are averaged with round-to-nearest; offsets are applied
  before index clamping (REPEAT/MIRROR tap offsets clamp, not wrap).
  **G6.6p 3D/W continuation:** W signed components
  `e = sgn(ddx_w)*min(mag*depth,0x7fffffff)` and
  `f = sgn(ddy_w)*min(mag*depth,0x7fffffff)` (from the optional `TEX.GRAD`
  `rc` register pair on volumes) give `wLen = min(max(|e|,|f|),0x7fffffff)`.
  W taps are 1 when `maxAnisotropy==1` or `wLen==0`, the sampler maximum when
  the UV minor length is zero, else 8/4/2 when capped and `wLen` is at least
  8/4/2 times the UV minor length.  Total sub-samples `uvTaps*wTaps` are
  capped at 4 for linear filtering (8 raw fetches per 3D sample, <=32 raw
  taps) or 8 for nearest filtering: `wTaps` is clipped to the budget first,
  then `uvTaps = min(uvTaps,max(1,budget/wTaps))`.  W tap `s` of N uses
  `(2*s+1-N)*32768` Q16.16 texel offsets; each sub-sample applies the rotated
  UV offsets and the W offset before nearest/bilinear/trilinear clamped
  indexing, with compare handled per raw tap and all sub-samples averaged
  with round-to-nearest.  The implicit-LOD minor length is
  `min(uvMinor,wLen)` when `wLen!=0`, else `uvMinor`; fixed-axis `TEX`/`TXL`
  volumes use `min(maxAnisotropy,budget)` UV taps, one W slice and no
  rotation.  Compare+anisotropy is accepted for depth formats on 2D, arrays,
  cube/cube-arrays and volumes (per-tap compare/PCF then exact equal-tap
  average); anisotropy on integer/compressed/TLD, compare on colour, depth
  without compare, compare with TLD (except bounded R8/R16/D16/D32 raw-depth TLD) or raw cube compare+TXL,
  legacy cube-compare `TEX.GRAD` without `rc`, non-cube `TEX.CUBE`,
  invalid cube TLD tap selectors and non-square cube faces fault code 1
  loudly.  Implicit-LOD cube/cube-array shadow compare uses `TEX.CUBE`
  opcode 9 (x/y/z, gradients, layer, compare reference in `rc`) and shares
  the same seamless cube/array tap mapping.  The Python emulator, RefBackend,
  ICD, RTL TMU and TMU testbench implement the same contract.

**Deferred in the TMU.**  Anisotropy beyond the bounded 1/2/4/8-tap
rotated-ellipse/3D contract (no unaligned wider kernels), multisample-array
sampling (bounded 2D arrays up to 64 layers, cube/cube arrays up to 60 face
layers and 3D volumes up to depth 256 are implemented slice-locally with
seamless cross-face cube filtering), anisotropy on compressed/3D volumes,
3D shadow compare via a GLSL source surface (GLSL 450 has no
`sampler3DShadow` type; the shared TMU/emulator/RefBackend/compiler implement
and test the SPIR-V `OpImageSampleDref*` path, raw AISA and TMU contract, so
only the GLSL spelling is absent; G6.6r additionally exercises it through the
Vulkan ICD via patched SPIR-V), Vulkan ASTC HDR `*_SFLOAT_BLOCK` tokens,
RGBA16F render-target/blit surfaces, 3D ASTC block footprints (the additive
internal descriptor IDs 64..77 provide only the bounded 2D nearest RGBA16F
readback/sampling slice), compressed 3D BC volumes, four TMUs/SM, a shared
instruction L0/L1 cache,
MMU-translated texture addresses, MSAA fragment derivatives, and sRGB
render-target encode. G6.6r.3 supplies the generic four-partition decode path
(shared/class-M, 4-way hash52 selector and per-partition offsets) on the same
shared decoder/RTL/emulator/RefBackend contract, with dual-plane four-partition
and >18-endpoint blocks faulting code 1.  The read-only shared L1T texture-cache service is
available opt-in in G6.6q (`AURORA_SHARED_L1T=1`) across CU TMUs.  Vulkan
exposes RGBA8 UINT/SINT (nearest-only; legacy encodings support multi-mip TEX/TXL/TEX.GRAD/TLD with no filtering or
LOD sampling) plus R8/R8G8/R16/R16G16/R16G16B16A16/R32/R32G32/R32G32B32A32
UNORM/SNORM/UINT/SINT/SFLOAT and packed-UFLOAT B10G11R11/E5B9G9R9 generic
formats through additive descriptor IDs
128..166 (nearest single-mip 2D/2D-array/cube/cube-array TEX/TLD and 2D
4x/8x sampler2DMS fetch, no linear filtering); integer render targets/storage images beyond the bounded
residual storage slice are rejected loudly, and BC1..BC5 plus the bounded ASTC subset above
are implemented (3D volumes additionally support RGBA8 UNORM/sRGB/UINT/SINT,
R8/R16/D16/D32 shadow formats and bounded 2D-slice ASTC standard 2D
footprints 16..43 UNORM/sRGB; BC volumes, non-standard/HDR/dual-plane ASTC
volume combinations are loud faults).

**G6.6l volume evidence.**  `tests/tmu/run.sh` reports the sampling bench at
18,118 cycles / 948 line reads / 300 instructions / 59 TLD / 16 TXL / 5,143
texel fetches / 83 bilinear + 89 trilinear lanes / 63 expected faults /
4,795 hits / 948 misses, adding volume nearest/trilinear, TXL and TEX.GRAD
mip-depth-halving, W repeat/mirror/white-border, TLD z fetch, RGBA8_UINT
nearest/TLD, R8 compare trilinear and volume descriptor/depth/z faults
(cache bench unchanged at 91 cycles / 12 checks).  `tests/run_tex_sim.py`
reports 148 positive cases and 72 fault cases matched word-for-word in
353,092 counted cycles (volume section 41,876 cycles: RGBA8 nearest/linear/
trilinear/W-repeat/mirror/border, UINT nearest/TLD, R8 compare nearest/linear,
seven code-1 descriptor faults and two code-3 TLD z faults).  The Vulkan
`texture_volume_host` row passes with 1,168-byte layout/readback across 3
mips (depths 4/2/1), z-offset and padded slice copies, four shadow-format
transfers, four 16x16 draws (nearest/linear/trilinear/explicit Lod0), four
32-lane integer compute records and the negative matrix; `texture_volume_rtl`
reports 0/6,144 RefBackend-vs-RTL byte differences, four 2,025-cycle compute
dispatches and four 16x16 draws (raster 5,021 / ROP 8,088 cycles, FS 21,481 /
28,649 / 37,865 / 15,337 cycles).

**G6.6r.4 compressed 3D ASTC volume evidence.**  The shared exact decoder
gains the bounded `volume` contract (standard 2D footprints 16..43 UNORM/sRGB
only; non-standard 44..59, reserved 60..63, HDR-profile/HDR blocks and
dual-plane blocks fault code 1), and the TMU/RTL, emulator, RefBackend and ICD
share block-row slice geometry (`slice = pitch * ceil(height/bh)`), depth-halving
mips, z-slice addressing/TLD z, nearest/linear/trilinear U/V/W and padded edge
blocks.  The Python/C++ deterministic differential matches **10,045 cases
(0 mismatches; volume 1,388: 178 valid / 1,210 rejected)**; raw RTL
`run_volsurf_sim.py` passes **25 cases / 45,930 cycles** including new 4x4/6x6/
8x8 padded ASTC volumes nearest/linear/trilinear/sRGB and BC/non-standard/
reserved/HDR/dual-plane faults (20 positive cases 3,072 bytes exact at 2,042
cycles + 5 faults at 1,018 cycles); `tests/tmu/run.sh` passes under the shared build lock (sampling bench **50,302 cycles / 2,526 line reads / 845 instructions / 478 TLD / 19 TXL / 13,230 texel fetches / 153 bilinear + 104 trilinear / 356 expected faults / 12,394 hits / 2,526 misses**, including the fixed 104-block ASTC volume random corpus **21 valid / 83 rejected**, directed volume nearest/linear/trilinear/sRGB/padded-edge cases and code-1 dual-plane/non-standard/reserved/HDR faults; cache 91 cycles / 12 checks, shared cache 6,659 cycles / 78 checks).  Host
`texture_volume_host`/`texture_astc_host` pass with ASTC volume layout, full and
z-slice compressed transfer/readback, padded 10x7x2 blocks, mip1 selection and
loud dual-plane submit fault.  Fresh default build/ABI/Verilator and smoke/G3
contracts are unchanged.

**G6.6r.6 bounded ASTC HDR RGBA16F evidence.**  Additive internal descriptor
formats 64..77 select the 14 standard 2D footprints as bounded ASTC HDR-profile
RGBA16F surfaces; the shared exact decoder returns four binary16 words (exact
`lns_to_half`, exact integer `unorm16_to_half(C/65536)` for LDR/CEM14-alpha,
raw HDR void-extent half words and `(c<<8)|c` LDR void-extent) and
`half_to_f32_bits` converts them bit-for-bit to F32 for nearest TEX/TLD output.
The Python/C++ deterministic differential matches **13,872 cases / 0
mismatches** (existing 10,045 unchanged at 3,577 valid / 6,468 rejected; new
HDR RGBA16F 3,827: 823 valid / 3,004 rejected).  `tests/tmu/run.sh` under the
shared lock passes with sampling **65,008 cycles / 3,186 line reads / 1,125
instructions / 702 TLD / 19 TXL / 16,002 texel fetches / 153 bilinear + 104
trilinear / 485 faults / 15,066 hits / 3,186 misses**, cache 91 cycles / 12
checks, shared cache 6,659 cycles / 78 checks, covering all-14 directed
HDR/LDR/four-partition/void TEX/TLD cases, a 143-block random corpus (39 valid
/ 104 rejected) and loud code-1 reserved/flag/filter/multi-mip/array/cube/
volume/aniso/dual-plane negatives.  Raw `run_volsurf_sim.py` passes **59 cases
/ 101,022 cycles / 0 mismatches** in 724 s (20 new positive HDR RGBA16F cases
3,072 bytes exact at 2,042 cycles = 40,840 cycles, 14 faults at 1,018 cycles =
14,252 cycles, prior 45,930-cycle baseline unchanged).  Host
`texture_astc_host` includes the exact readback/conversion matrix and loud
rejection checks; targeted host texture/copy rows pass 10/10 in 1.10 s.
Configured CTest JSON has 219 rows / 134 skip properties.  Fresh default
`JOBS=2 scripts/build_sim.sh` passes (blocks L2 9,587 / GpuMcu 3,249 / CP
2,827 / ROP 19,247 / CU 315,473 ms; ABI L2 275 / GpuMcu 240 / CP 439 / ROP 134
/ CU 238 unchanged; Verilator 536.339 s, 75 modules, 273.616 MB -> 238.684 MB
in 337 C++ files, 2,529.309 MB alloc); smoke vecadd 1,018 / saxpy 6,138 /
shared_reduce 3,066 cycles and G3 297 grid cycles / max_pending=2 contracts
remain exact.  Additive IDs are internal descriptors, not Vulkan `VkFormat`
tokens; Vulkan ASTC `*_SFLOAT_BLOCK`, RGBA16F render targets, linear/trilinear/
aniso/mipped/arrayed/cubed/volume HDR RGBA16F, dual-plane blocks, 3D ASTC block
footprints and compressed 3D BC volumes remain loud/deferred.

**Texture cache.**  4 KiB per CU, 64-byte lines, 2-way, 32 sets
(`addr[10:6]` index, `addr[39:11]` tag), 4x16-byte sector-valid bits, LRU,
read-only.  A miss issues exactly one 64-byte line read to L2; two MSHR entries
merge same-line misses, and a third distinct miss stalls (`req.ready` low) and
increments `mshrFull`.  The default cache is invalidated on every launch and
by a `TMU_CTL` write (W1P bit 0, host `0x01d8`).

**G6.6q opt-in shared L1T cache.**  With `AuroraConfig.sharedL1t`
(`AURORA_SHARED_L1T=1`, separate RTL/object directories) each CU TMU sends
tagged 64-byte line requests to one top-level `SharedTextureCache`
(`SharedTextureCache.scala`) shared by all CU TMUs instead of a private cache.
The bounded default geometry is 16 KiB, 2-way, 128 sets (64-byte lines), exact
per-set LRU and 4 MSHRs; `AURORA_SHARED_L1T_BYTES`, `AURORA_SHARED_L1T_WAYS`
(1/2/4) and `AURORA_SHARED_L1T_MSHRS` (2..8) select other bounded shapes.
Round-robin arbitration accepts tagged requests from up to 16 requester ports
(integrated for all CUs: 1 in the fast model, 2 in the wide model); hits,
same-line MSHR merges and hit-under-miss are shared across ports, and each
port has an 8-entry response FIFO with backpressure instead of request drops.
Responses echo the transaction tag and source port (`src`). Exact matching
covers the full physical line tag, so high address bits, mip/layer offsets and
same-address format reinterpretation never alias. The shared cache is
retained across workgroup launches and is invalidated coherently: `TMU_CTL`,
`L2_CTL` invalidate or `L1T_SHARED_CTL` bit0 drops all lines/MSHRs; host
coherent-write apertures drop the matching line; and device writes snooped on
the merged arbiter output (COPY/FILL, STG, ROP) drop the matching line. A
matching in-flight fill is poisoned so stale data is never installed. Evidence
is exposed in the disjoint `L1T_SHARED_*` host windows (`0x1e80..0x1ed7`,
`0x1f40..0x1f7f`; docs/perf.md §3.18). The default per-CU 4 KiB cache and
every checked-in cycle contract are unchanged; 4 TMUs/SM, a shared
instruction cache and MMU-translated texture addresses remain open.  The
opt-in G6.6q.3 shared read-only L0 texture line cache
(`AURORA_SHARED_L0T=1`, requiring `AURORA_SHARED_L1T=1`) layers above this
service with default 2 KiB/2-way/16-set/2-MSHR geometry, cross-port
hits/merges, backpressure, host/device line invalidation with fill poisoning,
global invalidates for both levels and an L0-only `L0T_SHARED_CTL` invalidate;
its `L0T_SHARED_*` window is at `0x2600..0x265f` (docs/perf.md §3.18b).

**G6.6s four-slice texture requester profile.**  With
`AURORA_TMU_SLICES=2|4` (or `AURORA_TMU4=1`; `AuroraConfig.tmuSlices`) the CU
maintains 2 or 4 bounded requester context slots and assigns each texture
instruction round-robin to the next free slot (up to `min(warps, slots)`
outstanding concurrently; the default 2-warp fast CU rotates through all four
slots).  `TmuSliceScheduler` buffers one request per slot, round-robins
buffered slots into the existing `TextureUnit` sampler/cache (per-CU 4 KiB or
shared L1T), tags the in-flight request with its owner slot and routes the
response only to that slot with backpressure to the sampler.  Every slot
drives the complete decoded operands, so texel/LOD/format/fault behavior
matches the single-TMU path; a fault response aborts the kernel cleanly and
drained responses are discarded.  The `TMU_SLICE_*` window
(`0x2160..0x21bf`, docs/perf.md §3.18a) exposes enabled/slices/CU geometry,
aggregate reqs/resps/texels/faults/stalls and per-slot
reqs/resps/texels/faults.  This is requester breadth over one sampler/cache
(not physical four-sampler replication); the default `tmuSlices=1` path, CU
ABI, and all checked-in cycle contracts are unchanged.  Shared L0
texture-cache breadth is the G6.6q.3 hierarchy above; physical four-TMU/SM
sampler replication and a shared instruction cache remain open.

**G6.6q.4b opt-in MMU-translated texture addresses.**  With
`AuroraConfig.textureMmu` / `AURORA_TEX_MMU=1` (requires `useMmu`, separate
build profile) a descriptor extension at bytes 48..63 provides a Sv39 root
PPN, 9-bit ASID, 8-bit VMID, mode and `TEXM` magic. Mode 1 translates each
computed TEX/TLD/TXL texel-line guest VA through the existing per-CU
MMU/shared-MMU TLB/PWC/walker before the texture cache lookup; mode 0 (all-zero
extension) keeps physical descriptor-computed fetching. Root/ASID/VMID tag
the caches, MMU flush/ASID shootdowns also drop texture/shared-cache lines and
host/device coherent writes retain their line invalidation. Translation faults
return the existing texture page-fault code 3 and descriptor/format rejects
return code 1; detailed walker code, faulting VA, lane, ASID/VMID and CU are
reported in the disjoint `TEX_MMU_*` window `0x268c..0x26bf`. Unsupported
descriptor extensions/formats (reserved bits, bad magic, mode 2/3, compressed
formats under translation, CTL-disabled translation) reject loudly. Default
builds read zero in this window and preserve every cycle/ABI contract. This
slice is raw/ICD-model-level only: existing Vulkan sampled-image setup still
fills zero extension bytes (physical path), compressed translated formats and
nested CP/CU/DMA two-stage translation remain open, and physical 4-TMU/SM
replication is not claimed.

**Counters.**  Per-CU `PERF_CU_TMU_REQS/HITS/MISSES/TEXELS`
(`0x00f0..0x00fc`); the global `PERF_TEX_INSTS` counts executed TEX-class
instructions.  The TMU also exposes fills, evictions, merges, MSHR-full cycles,
invalidations and busy cycles through `TexStats` (used by `tests/tmu`).

**Where the host stops.**  The host still performs fixed-function
clip/viewport/culling/interpolation and image upload.  It does not sample,
pre-filter or fall back to the RefBackend: on `AURORA_VK_BACKEND=sim` the
fragment shader's `TEX`/`TLD` executes in the TMU.

**Evidence.**  `tests/tmu/run.sh` builds `TmuGen`'s `TextureUnit`/`TextureCache`
plus the standalone `SharedTextureCache` bench and runs the fixed-point
sampling, per-CU cache and shared-L1T directed/randomized benches; on the
current revision
the sampling bench finishes in 441 cycles with 61 texel fetches (57 cache hits,
26 misses) and the cache bench in 91 cycles (12 requests, 1 merge, 4
MSHR-full cycles, 2 evictions).  `tests/run_tex_sim.py` runs
`tests/programs/tex_sample.s` (five nearest/bilinear/clamp/repeat/TLD cases,
word-for-word) and `tex_nonuniform.s` on `aurora_sim` and the fixed-point
emulator: five positive cases match exactly and three negative cases fault
with codes 3 (TLD OOB), 1 (invalid descriptor) and 1 (non-uniform `rb`),
13,264 counted cycles.  CTest adds `texture_sampling_sim` (nearest, bilinear,
REPEAT and TLD at 64x64 through the ICD; the raw kernel covers the full matrix)
and `demo_textured_cube_rtl` at 64x64.  `texture_sampling_sim` passed in
3,441 s with 4096/4096 pixels matching in every selected case (nearest,
linear, REPEAT, clamp-wrap and texelFetch; RTL shade cycles 184,297 /
235,497 / 195,561 / 195,561 / 190,441).  `demo_textured_cube_rtl` passed in
678 s: raster 28,659 / shade 222,185 / ROP 99,305 cycles, 1,663 covered
pixels, 0 CPU-reference mismatches and 44 pixels differing from the host float
reference by one 8-bit LSB.

**Increment 2 (G6.6c) evidence.**  `tests/tmu/run.sh` grows to 1,092 cycles /
68 line reads / 189 texel fetches, with 7 `TXL` instructions, 8 trilinear
lanes, 6 expected descriptor faults, 175 cache hits and 68 misses; the
pre-increment LOD-0 cases still pass unchanged.  `tests/run_tex_sim.py` adds
`tex_mip.s` (TEX + TXL per lane over a packed or strided 8x8→1x1 ladder):
nearest-mip, trilinear, strided, descriptor-bias, sRGB-nearest and
sRGB-trilinear cases match the fixed-point emulator word-for-word, and
integer-format, mip-count, reserved-flag and stride defects fault with code 1.
The run reports 11 positive cases, 7 faults and 31,636 counted cycles (2,042
for a single-mip positive case, 3,066 for a trilinear case, 1,018 per fault).
The ICD/host `texture_sampling` test adds a bias-1 mip case and a bias-2 sRGB
case (both 4096/4096 pixels exact) and rejects sRGB render targets and mip
counts above the ladder.  The same two cases pass on
`AURORA_VK_BACKEND=sim` (`AURORA_VK_TEXTURE_ONLY=mips`,
`AURORA_SIM_TIMEOUT_MS=900000`): 4096/4096 pixels each, raster 33,779 / shade
184,297 / ROP 109,545 cycles per 64×64 draw.  The default 300 s
per-dispatch simulator timeout is too short for the sRGB case on a loaded
host; the CTest wrapper already uses 900 s.

**Increment 3 (G6.6d) evidence.**  `tests/tmu/run.sh` reports the sampling
bench at 1,933 cycles / 117 line reads / 350 texel fetches / 8 bilinear + 8
trilinear lanes / 327 cache hits / 117 misses / 8 expected faults; the cache
bench is unchanged (91 cycles, 12 checks).  The directed checks cover
BC1..BC5 nearest, bilinear and TLD decode, a BC1 packed mip ladder,
MIRRORED_REPEAT nearest/bilinear, all three CLAMP_TO_BORDER colours,
RGBA8 UINT/SINT fetch/sample, and six descriptor rejections.  The Python
differential (`tests/run_tex_sim.py`) runs 29 positive cases and 9 fault cases
in 70,428 RTL cycles with zero mismatched words: BC1/BC2/BC3/BC4/BC5 TEX+TLD,
BC sRGB variants, BC1 mip selection, mirrored/border addressing and integer
formats, plus five directed decode checks that pin the exact BC contract.
The host `texture_sampling` row passes in 0.25 s with 4096/4096 pixels for
MIRRORED_REPEAT nearest/linear, transparent and opaque-black border, BC1
nearest/bilinear and BC3 nearest; BC1/BC3 uploads use full-mip compressed
copies and the negative matrix rejects BC attachments (RGBA8 integer sampled
formats are exposed by G6.6g; R8/R8G8 and wider integer formats plus packed UFLOAT use bounded
generic descriptor IDs 128..166).  On the RTL path `texture_sampling_sim` passes in 4,347.58 s
with the same five 64x64 draws (nearest, linear, REPEAT, clamp-wrap and
texelFetch) still 4096/4096; the CTest bound was raised to 7200 s because the
old 3600 s value expired on a loaded host.

**Increment 4 (G6.6e) evidence.**  `tests/tmu/run.sh` reports the sampling
bench at 6,695 cycles / 361 line reads / 1,918 texel fetches / 36 bilinear +
24 trilinear lanes / 1,807 cache hits / 361 misses / 17 expected faults; the
cache bench is unchanged (91 cycles, 12 checks).  The directed checks cover
all eight compares on R8/R16/D16/D32 (nearest), D16/D32 2x2 weighted-linear
PCF, compare with transparent/white border depth, NaN references, 2x/4x
nearest/linear and trilinear anisotropy, and the loud-fault matrix.
`tests/run_tex_sim.py` via CTest `texture_tmu_diff_sim` passes in 425.67 s:
63 positive cases and 17 fault cases, 122,400 counted cycles, zero mismatched
words.  `tex_dref.s` supplies the compare reference in `ra+2`; the anisotropy
cases use the mip kernel.  The host `texture_sampling` row passes in 0.38 s
with 18 new pixel-exact rows and the existing rows unchanged; the RTL ICD
nearest row (`AURORA_VK_TEXTURE_ONLY=nearest`) passes 4096/4096 pixels.

**Increment 5 (G6.6f) evidence.**  `tests/tmu/run.sh` reports the sampling
bench at 7,300 cycles / 382 line reads / 2,212 texel fetches / 40 bilinear +
59 trilinear lanes / 2,090 hits / 17 expected faults; the cache bench is
unchanged.  Five new `TEX.GRAD` checks compare the C++ fixed-point model with
the RTL for nearest/trilinear LOD 0/0.5/1/1.5/2/2.5/3, negative derivatives,
+0.5 bias and a `minLod=1`/`maxLod=2` clamp.  `tests/run_tex_sim.py` runs 64
positive and 18 fault cases in 131,604 cycles with zero mismatched words; the
`tex_grad.s` kernel itself takes 8,186 cycles.  The host `texture_lod` row
passes seven 16x16 cases (256/256 pixels) and the 4x MSAA negative.
`texture_lod_rtl` passes in 1,016 s with zero RefBackend/RTL byte differences
(integer-LOD draws FS 18,409 cycles; trilinear draws 26,601).  The textured
cube now consumes derivatives: 0/1,663 CPU-reference mismatches in 1,332 s,
with early-Z deferred to the 64-byte late-Z path.  The existing
`texture_sampling_sim` row passes in 7,776 s with its per-dispatch simulator
bound raised to 1 h and row bound to 4 h (the -O0 TMU datapath now carries
the LOD logic).

**Increment 6 (G6.6g, Vulkan integer sampled images) evidence.**
`tests/tmu/run.sh` reports the sampling bench at 7,642 cycles / 402 line
reads / 2,236 texel fetches / 23 expected faults / 2,118 hits / 402 misses
(cache bench unchanged at 91 cycles).  New checks cover 16-texel RGBA8
UINT/SINT TLD fetches, integer CLAMP_TO_BORDER words (0/0/0/0, 0/0/0/1 and
1/1/1/1), integer TLD out-of-range code-3 faults, and integer descriptor
rejections for mip levels (TEX and TLD), TXL, implicit-LOD TEX.GRAD, linear
filtering and trilinear flag.  `ctest -R '^texture_tmu_diff_sim$'` passes in
505.26 s with 67 positive and 21 fault cases, zero mismatched words, adding
three integer border records plus integer mip/trilinear/implicit-LOD fault
cases.  On the Vulkan surface `texture_sampling` passes in 0.81 s (whole host
suite 35/35 in 8.02 s) and `texture_integer_rtl` passes in 23.80 s: four
8x8 compute dispatches (UINT/SINT `texelFetch` and explicit Lod-0 nearest)
at 2,025 RTL cycles each = 8,100 cycles total, 4,096 output bytes word-exact
against the CPU reference with 0 RefBackend/RTL byte differences.  The
compiler gate (`llvm_compiler`, 1.22 s) compiles the integer fetch/sample
shaders to 45/45/67/67 AISA words with `uvec4`/`ivec4` i32 lanes and rejects
implicit-LOD integer sampling (and the ICD rejects the matching graphics
pipeline).  `texture_lod_rtl` remains green (960.23 s, 0/7,168 byte
differences, nearest FS 18,409 / trilinear FS 26,601 cycles).

**Increment 7 (G6.6h, bounded ASTC LDR) evidence.**  `tests/tmu/run.sh`
passes with the sampling bench at 12,853 cycles / 586 line reads / 228
instructions / 48 TLD / 13 TXL / 3,727 texel fetches / 64 bilinear + 59
trilinear lanes / 36 faults / 3,597 hits / 586 misses (cache bench unchanged
91 cycles).  The 35 directed blocks in `tests/astc_test_blocks.h` cover
void-extent, 4x4/6x6/8x8, one/two partitions, dual-plane, all weight ranges
including trit/quint, LDR CEM modes 0/1/4/5/6/8/9/10/12/13, sRGB, an ASTC mip
ladder, and negative HDR/partition/reserved/void-extent/grid/weight-stream
faults; `tests/run_tex_sim.py` completes 89 positive and 34 fault cases in
198,942 cycles with zero mismatched words and directed Python checks for the
void-extent, all-zero/all-up weight and sRGB endpoint-expansion contracts.
On the Vulkan surface `texture_astc_host` passes in 0.05 s and
`texture_astc_rtl` passes in 440.09 s: three 16x16 RTL draws (ASTC 4x4 UNORM
nearest/bilinear and mip-level 1) match 256/256 pixels each, the
RefBackend/RTL 3,072-byte image has zero byte differences, and the RTL reports
raster 5,023 / FS 18,409 (nearest), 21,481 (bilinear), 18,409 (mip) / ROP
8,096 cycles.  Full-level 4x4/6x6/8x8 transfer readback matches the uploaded
blocks; partial-block/non-aligned copies are dropped; unsupported ASTC
footprints (`5x4`/`8x6`/`10x10`/`12x12`), attachment/storage usage and an HDR
CEM2 block fail loudly.  The existing `texture_lod_rtl` and
`texture_integer_rtl` rows remain green with the ASTC decoder in the TMU.

**Increment 8 (G6.6i, bounded major-axis anisotropy) evidence.**
`tests/tmu/run.sh` passes with the sampling bench at 13,580 cycles / 620 line
reads / 237 instructions / 48 TLD / 13 TXL / 4,006 texel fetches / 67
bilinear + 63 trilinear lanes / 37 faults / 3,860 hits / 620 misses (cache
bench unchanged 91 cycles).  New TEX.GRAD cases cover U/V major-axis
selection, ratio 1/2/4 tiers, diagonal derivatives, zero-minor maximum,
sampler 2x cap, nearest/linear, repeat/border, trilinear LOD 1.5, compare+aniso
rejection and TEX.GRAD compare/2x2 PCF regression.  `tests/run_tex_sim.py`
passes in 769.48 s with 98 positive cases and 37 fault cases, 220,374 counted
cycles and zero mismatched words; the new `tex_aniso.s` kernel supplies
TEX.GRAD u/v/ddx/ddy over a patterned 4-level ladder, directed Python checks
pin the tap-averaged words for U/V axis and 1/2/4 tiers, and code-3,
compare+aniso and reserved-flag descriptors fault code 1.  On Vulkan,
`texture_anisotropy_host` passes in 0.06 s (8 16x16 cases, 8,192 bytes; host
suite 43 tests 42 pass + CTS skip in 4.63 s) and `texture_anisotropy_rtl`
passes in 1,191.78 s with 0/8,192 RefBackend-vs-RTL byte differences
(eight 16x16 draws, 256/256 pixels each: raster 5,021 / ROP 8,096 cycles
each, FS 21,481 for U/V 4x nearest and 1x isotropic, 33,769 for U/V 4x
linear, 25,577 for ratio-3 U/V 2 taps and 2x cap U); the negative checks
reject maxAnisotropy above 8 and (at that increment) compare+anisotropy;
G6.6p supersedes the compare+anisotropy rejection in the updated row.  Targeted regressions remain green: `texture_lod_rtl`
926.97 s, `texture_astc_rtl` 402.68 s, `texture_integer_rtl` 34.59 s.

**Increment 9 (G6.6o, bounded rotated elliptical anisotropy + implicit-LOD cube shadows) evidence.**  `tests/tmu/run.sh` passes in 7.96 s with the sampling bench at 20,047 cycles / 1,052 line reads / 321 instructions / 59 TLD / 18 TXL / 6,027 texel fetches / 96 bilinear + 97 trilinear lanes / 67 faults / 5,617 hits / 1,052 misses (cache bench unchanged 91 cycles, 12 checks).  New cases pin 8x rotated rank-1 (+45/-45 deg) and nonzero-minor ellipses, 4x rotated covariance, fixed-U 8-tap `TEX`, implicit-LOD cube/cube-array shadow compare nearest/linear with seamless compare taps, and the `TEX.CUBE`/legacy-`TEX.GRAD`/compare+anisotropy code-1 negatives at G6.6o (G6.6p enables compare+anisotropy and volume anisotropy).  A 200-case random C++/Python differential confirms the shared contract (`texture_aniso_ellipse` in `backend.hpp`) matches exactly including negative rotation and saturation caps.  Host ICD/compiler rows pass 8/8 in 3.69 s: `texture_anisotropy_host` 0.06 s (8x cases, `maxSamplerAnisotropy=8`), `texture_cube_host` 0.24 s (implicit-LOD cube shadow nearest/linear), `llvm_compiler` 1.95 s (`dref_grad_cube[_array]` + `TEX.CUBE` lowering, derivative-less negative rejected), `texture_sampling` 0.89 s, `texture_lod` 0.09 s, `texture_astc_host` 0.05 s, `texture_array_host` 0.12 s, `texture_volume_host` 0.29 s.  Raw `tests/run_tex_sim.py` passes in 1,907.99 s with 154 positive cases and 75 fault cases, 369,422 counted cycles and 0 mismatched words (8x rotated nearest/linear, directed covariance/eigenvector/tap-budget check, cube/cube-array implicit-LOD compare nearest/linear, `TEX.CUBE`/legacy-`TEX.GRAD`/compare+anisotropy negatives; cube section 92,890 cycles).  CTest with `AURORA_SIM` remains 131 rows / 75 skip.  Historical `texture_anisotropy_rtl`/`texture_cube_rtl` RTL Vulkan rows were not rerun in this bounded batch; the raw RTL/emulator differential and TMU RTL bench cover the new RTL paths.

**Increment 10 (G6.6p, bounded 3D/volume anisotropy + shadow-compare anisotropy) evidence.**  `tests/tmu/run.sh` passes in 1m10.03 s with the sampling bench at 21,731 cycles / 1,105 line reads / 329 instructions / 59 TLD / 18 TXL / 7,127 texel fetches / 103 bilinear + 97 trilinear lanes / 62 expected faults / 6,680 hits / 1,105 misses (cache bench unchanged 91 cycles, 12 checks): new directed cases cover volume UV/W nearest/linear budget caps, zero-W one-slice, fixed-axis volume TEX, 2D R8 compare anisotropy (TEX and TEX.GRAD), cube TEX.CUBE compare anisotropy and volume R8 compare nearest/linear, plus `texture_aniso_volume()`/`_fixed()` budget checks.  Raw `tests/run_tex_sim.py` passes in 32m57.91 s with 169 positive cases, 70 fault cases, 374,542 counted cycles and zero mismatched words (`tex_aniso3d.s` W-gradient `rc` pair, volume UV/W color/compare, 2D/array/cube/cube-array compare anisotropy; new 3D/compare section 26,558 cycles; directed Python checks pin the budget tiers).  Host ICD/compiler rows pass 8/8 in 3.95 s: `llvm_compiler` 2.17 s (`volume_aniso.frag` -> `TEX.GRAD` with W-gradient `rc` pair), `texture_sampling` 0.78 s (D16 compare anisotropy 4x linear / 2x nearest 4096/4096 exact; compare+anisotropy accepted), `texture_anisotropy_host` 0.06 s, `texture_cube_host` 0.27 s, `texture_volume_host` 0.36 s (three volume anisotropy draws 256/256 exact), `texture_lod` 0.10 s, `texture_astc_host` 0.06 s, `texture_array_host` 0.13 s; host-only CTest `-E 'sim|rtl'` 55 rows: 53 passed + 2 skipped in 17.07 s; Python suite 573 tests / 5 skipped OK; CTest JSON 135 rows / 78 `SKIP_RETURN_CODE` entries.  Fresh branch `JOBS=2 scripts/build_sim.sh`: CU block 199.811 s; ABI `L2 239 / GpuMcu 215 / CP 384 / ROP 105 / CU 173` OK; Verilator 250.717 MB sources in 67 modules into 210.451 MB/289 C++ files, wall 415.259 s (elaborate 9.247 s, convert 21.070 s, build 370.136 s; 2,257.551 MB alloc); default contracts smoke 1,018/6,138/3,066 cycles and G3 297 grid cycles/`max_pending=2` preserved, L1D/L1I/L2 sources untouched (410/306/1,064 cycles).

### 5.9 ROP v2 through the host window (G6.4)

`tests/graphics/run_rop_v2.py` drives the ROP v2 surface through the
`AuroraTop` host window rather than the ROP module directly. It stages a
fragment buffer and colour/depth/stencil patterns with `S` word writes, then
issues one extended `O` job and dumps the three attachments with `D`. Seven
cases cover RGBA8 min + write mask + D24, RGB10A2 source-alpha, sRGB min +
mask, RGBA16 source-alpha, packed D24S8 stencil, D32 + separate stencil with
`GREATER`, and a colour+depth+stencil fast clear over a 40x30 target. Each
dump is compared byte-for-byte with `tests/test_rop_model.py`. This validates
the host register wiring (0x0400 window), the host/ROP configuration split and
the fast-clear path in the full `AuroraTop` model; the standalone
`tests/rop/run_rop.py` remains the exhaustive directed/randomised reference.

**G6.8 ICD exposure.** `vkCmdDraw` now carries the same surface from the
Vulkan pipeline and render pass into the ROP job: RGBA8_UNORM,
A2B10G10R10_UNORM_PACK32 (the ROP's RGB10A2), R8G8B8A8_SRGB and
R16G16B16A16_UNORM colour attachments; D24_UNORM_S8_UINT,
D32_SFLOAT_S8_UINT and the existing D32_SFLOAT depth (the last is staged
through the 24-bit ROP depth as before); the nine ROP blend modes (the Vulkan
factor/op pairs that map one-to-one onto them), per-channel colour write
masks, single front=back stencil state with all eight compares and ops, and
G6.9 MRT: up to four 1x colour attachments with per-target format/blend/mask
read from fragment output locations 0..3 in one batched ROP pass. G6.12
extends the same batched ROP job to 1..4 mixed-format targets at 4x/8x MSAA
with shared per-sample depth, per-target blend/mask and per-attachment
resolves (registers `0x0488..0x0490` for resolve bases 1..3); a secondary
RGBA16 target or unsupported resolve mode/attachment is rejected loudly;
dynamic rendering exposes the same 1..4 colour + shared D32/D24S8/D32S8
MRT path (including 4x/8x MSAA, per-attachment partial AVERAGE/NONE colour
resolves, optional D32/D24S8/D32S8 depth/stencil resolve with one shared resolve view
for dual aspects), while unmatched/aliased resolves, unsupported resolve modes
or invalid render areas are rejected loudly. G6.5b adds
4x/8x D24S8/D32S8 per-sample stencil and MSAA fast clear (1..4 colour targets
in any supported format plus D24/D24S8/D32/D32S8 depth/stencil) through
render passes, `vkCmdClear*Image` and dynamic-rendering clears. G6.5c adds
depth/stencil resolve via `vkCreateRenderPass2` + `VkSubpassDescription
DepthStencilResolve` and dynamic-rendering D32 depth resolve, with the
bounded depth sample-zero/average/min/max and stencil sample-zero/min/max
contracts exposed by `ROP_RESOLVE_DEPTH_MODE`/`ROP_RESOLVE_STENCIL_MODE`
(registers `0x049c..0x04a8`). G6.5h adds 4×/8× `alphaToCoverageEnable` and
`alphaToOneEnable` from the pipeline through `ROP_ALPHA_TO_COVERAGE`
(`0x04ac`) / `ROP_ALPHA_TO_ONE` (`0x04b0`): ordered target-0 alpha threshold
coverage, format-max source alpha before blend/store, per-target uniform MRT
coverage, sample-mask/per-sample-shading interaction and exact resolves.
`alpha_coverage_host` checks the independent model and validation matrix, and
`alpha_coverage_rtl` compares 23 bounded 8×4 attachment dumps byte-for-byte
between RefBackend and RTL (0 differences; 7 draws; 4×/8× sweep, all colour
formats, per-sample shading and MRT+blend). `mrt_msaa_host` and `mrt_msaa_rtl`
compare every per-sample colour, depth and per-attachment resolve byte for
byte between RefBackend and RTL; `msaa_stencil_host`/`msaa_stencil_rtl`
compare the bounded 16x16 per-sample stencil/clear matrix byte for byte. Render-pass
`loadOp=CLEAR` and `vkCmdClear*Image` use the ROP fast-clear on the RTL path
instead of a host memset, including packed D24S8 and staged D32S8 (and the
same clear jobs at 4x/8x MSAA). `AURORA_VK_ROP_V2=1` selects the focused
`test_graphics` mode;
`tests/run_rop_v2_rtl.py` runs it on `ref` and `sim` and compares every
colour/depth/stencil attachment byte for byte. The `RefBackend` host ROP
mirrors the same integer blend/stencil rules so the differential is exact.

**G6.5j opt-in wide ROP profile.**  `ROP_WIDE_CFG`/`ROP_WIDE_CTL` and the
`ROP_WIDE_*` per-job counters (`0x1ed8..0x1efc`), plus the continuation
`ROP_WIDE2_CFG`/`ROP_WIDE2_CTL` and quad counters (`0x20e0..0x20fc`), sit in
disjoint host windows; mode 0 is the unchanged serial default, mode 1 is
available only in an `AURORA_ROP_WIDE=1 scripts/build_sim.sh` build (separate
RTL/block/object directories) and reserves modes 2/3 plus mode 1 on default
builds as loud fault 3 rejections. Normal 1× single-target fragment jobs
process two fragment records per pair through dual-lane stage logic over
pair-local depth, stencil and colour line buffers; same-pixel/same-line
collisions execute in strict lane order, distinct lines serialize on the
single 512-bit port, odd tails and out-of-range pairs fall back to the serial
path at the same index, and clear, early-Z/Hi-Z, MSAA/resolve and MRT jobs use
the exact serial path with an optional zero-write-mask colour skip.
`ROP_WIDE2_CTL` group mode 1 extends the same eligible job class to a bounded
four-lane quad path: four records are loaded, lanes 0..3 test/blend in strict
order through shared attachment line buffers (each unique line read and
written once per quad), same-pixel/same-line collisions and mixed hazard
subsets are exact, and odd tails/out-of-range quads fall back to the same
serial path. Group modes 2/3 fault 3 under wide mode 1. The G6.5j.3 continuation adds
`ROP_WIDE3_CFG`/`ROP_WIDE3_CTL` and eight early-Z counters at
`0x2660..0x2684` inside the assigned `0x2660..0x26bf` reservation: wide3 mode
1/2 pairs 2 or 4 consecutive 1× non-Hi-Z early-Z records, reads each unique
depth/optional-stencil line once per group, evaluates the invariant
depth/stencil/bounds/bias test in one cycle and compacts surviving records in
exact stream order with full 64-byte record bytes; out-of-range groups fall
back to serial at the same index, Hi-Z/MSAA/clear/resolve/non-early-Z jobs use
the exact serial path and report fallback evidence, and wide3 mode 3 faults 3
under wide mode 1. G6.5j.4a adds `ROP_WIDE4_CFG`/`ROP_WIDE4_CTL` and ten
per-job counters at `0x2720..0x274c` inside the assigned `0x2720..0x277f`
reservation: mode 1/2 pair or quad-group in-bounds 4× MSAA early-Z records
with optional conservative Hi-Z (lane-order tile lookup with exact masks/
counters), read each unique depth/optional-stencil line once per group,
evaluate all lanes' per-sample depth/stencil/bounds/bias tests together and
compact both 64-byte lines of each survivor in exact stream order; clear,
resolve, MRT, 8×, non-early-Z jobs, truncated groups and out-of-range groups
fall back to the exact serial path at the same index, and mode 3 faults 3
under wide mode 1 (ignored in mode 0). G6.5j.4c reuses the same register's
bits `[3:2]` for bounded 2/4-lane 8x MSAA single-target normal-fragment
grouping (0 off/serial, 1 pair, 2 quad, 3 reserved; bits `[31:4]` reserved and
4x/8x selector conflicts fault 3 under wide mode 1, ignored in mode 0),
sharing the ten wide4 counters (`HIZ_SKIPS` stays 0 for the normal path).
Eligible in-bounds 8x MSAA normal groups precheck bounds, read each unique
active depth/optional-separate-stencil line once, evaluate lanes in exact
order through owner line buffers with per-sample forwarding and union-strobe
writes, then load/blend/write each unique passing colour line once in lane
order; clear/resolve/MRT/alpha/early-Z/Hi-Z/1x/4x jobs, out-of-range groups
and 1..3 tails stay on the exact serial path with fallback evidence. The
`wide4Mode`/`wide4NormalMode`/`wide4Reserved` inputs and ten wide4 outputs
exist only in the opt-in build so the default block ABI stays unchanged. The
focused standalone
bench is `tests/rop/run_wide.py` (CTest `rop_wide_bench_rtl`) covering serial,
pair, quad and wide early-Z jobs byte-for-byte plus a seeded-random early-Z
differential and exact pair/quad/early-Z counters and measured cycle deltas;
the host-window raw differential is
`tests/graphics/run_rop_wide.py` (default-build mode-0/wide3/wide4-ignore/
rejection verification and opt-in pair/quad/early-Z/MSAA-Hi-Z window checks; its CTest row
`rop_wide_raw_rtl` skips 77 until the opt-in `build/obj_dir_rop_wide/aurora_sim`
simulator is built). G6.5j.4b adds a separate opt-in bounded per-fragment atomic colour RMW slice
(`AURORA_ROP_ATOM=1`, `ROP_ATOM_*` `0x2540..0x258c`) over the existing host ROP
window/fragment records: `RGBA8_UINT`/`R32_UINT` ADD/MIN/MAX/AND/OR/XOR/EXCH/
CAS with byte masks and CAS compare in word 4, 4-fragment line-buffered group
forwarding, strict serial atomic fallback for tails/depth-stencil/out-of-range
groups, strict serial fallback for non-integer formats/MSAA/clear/resolve/MRT/
alpha, and loud reserved mode/format/op/bit fault-3 rejects. It is a hardware
ROP-atomic primitive driven only by raw ROP jobs; no Vulkan fragment-shader
attachment-atomic API path is implemented and none is claimed.
Default Vulkan/host behaviour and all existing ROP
contracts are unchanged.

### 5.10 Copy, blit and resolve commands (Vulkan 1.3 copy_commands2)

`VK_KHR_copy_commands2` is advertised on both backends (it has no feature bit;
the core Vulkan 1.3 six entry points and their KHR aliases are exported).  On
the RTL SimBackend:

- `vkCmdCopyBuffer`/`2`, `vkCmdCopyImage`/`2`,
  `vkCmdCopyBufferToImage`/`2` and `vkCmdCopyImageToBuffer`/`2` execute in the
  ICD memory glue over the UMA allocation image, exactly like the existing
  copy commands: the next dispatch/ROP snapshots the moved bytes and writes
  back each allocation, so RTL shaders consume and produce the copied data.
- `vkCmdBlitImage`/`2` uses the same bounded nearest/linear 4-byte RGBA8
  contract as the RefBackend (linear only RGBA8_UNORM; Q16.16 clamped
  destination-centre sampling).
- `vkCmdResolveImage` and `vkCmdResolveImage2` execute the real RTL ROP
  resolve job (`ROP_RESOLVE_BASE`, zero-fragment `O` job, exact per-field
  4×/8×→1× average over the matching colour-attachment format), not a host
  resolve fallback.  The existing full-image 2D mip-0/layer-0 contract and
  validation are unchanged.

`copy_commands2_rtl` runs `test_copy_commands2 positive` on `ref` and `sim`
and requires:

- byte-exact concatenated dump (6,464 bytes: buffer copy, padded 2D
  upload/readback, 3D z-slice copies, BC1 full-mip copy, nearest/linear blits,
  4×/8× resolves, the storage-image compute readback and the G6.6r.5
  BC1..BC5 partial-copy matrix: padded two-layer uploads/readbacks,
  image-to-image subrects and padded edge blocks) with 0 differences;
- one real RTL compute dispatch (`storage_image_rtl`, 1 workgroup × 64 threads,
  3,049 cycles) between `CopyBufferToImage2` and `CopyImageToBuffer2`;
- two real RTL ROP resolve jobs (`aurora-rtl: rop 0 fragment(s), ... 913
  cycles` for the 4× and 1,937 cycles for the 8× 8×8 resolves).

Measured CTest wall time on the default `-O0` model: 26.39 s (29.20 s in a
re-run with `-V`).  The negative matrix stays host-validated at record time
(before any simulator launch).  Limits are the same as docs/05 §5.8: no
format-converting copy/blit, no 2D↔3D copy mixing, no copy-transform/non-null
pNext chains, no multisampled copy, no depth/stencil copy/resolve, linear blit
only RGBA8_UNORM, and no hardware copy-engine command is issued by the Vulkan
path (the A5b/A5c CP COPY/FILL engine remains reachable only through the CP
packet/legacy tests).

### 5.11 Robust access, null descriptors and image descriptor arrays (G5.4)

The same G5.4 shader kernels execute on RefBackend and the RTL model:

- **Robust buffer access / null descriptor guards** lower entirely to the
  existing predicated memory path (`LDC` descriptor range, 64-bit range
  predicate, pointer `select`, predicated `LDG`/`STG`/`ATOM`).  The ICD
  lazily allocates two 64-byte device scratch blocks and publishes their
  addresses at constant-bank `ROBUST_NULL_LOAD_ADDR`/`ROBUST_NULL_STORE_ADDR`;
  `SimBackend::relocate_constant_addresses` relocates both pointers through
  `map_address` exactly like other descriptor pointers.  In-range accesses
  execute unchanged; out-of-range/null reads return zero and stores/atomics
  are discarded (atomic results masked to zero).  Plain scalar/64-bit
  accesses are all-or-nothing; S6.4 `robustBufferAccess2` scalarises 128-bit
  vector loads/stores into four guarded 32-bit components so each component
  independently zeroes/discards (a 24-byte vector descriptor range leaves
  out-of-range components untouched while in-range components execute).
  `robustImageAccess2`, core `robustImageAccess` and the
  `VK_EXT_image_robustness` extension path use the same per-format
  predicated storage-image guards; both share the RTL `LDG`/`STG`/`ATOM`
  path with no new RTL or ISA word. `VK_EXT_pipeline_robustness` reuses this
  compiler path: the ICD resolves `VkPipelineRobustnessCreateInfoEXT` into
  additive per-class storage/uniform guard options executed as identical
  words on RefBackend and RTL, default behavior is unchanged without the
  structure, and vertex-input/image behaviors outside the bounded contract
  reject loudly.
- **Sampled-image descriptor arrays** (2..32 elements) calculate a dynamic
  TEX descriptor offset (`base + index*48`, out-of-range selects the trailing
  null descriptor).  The RTL TMU still requires the descriptor offset to be
  warp-uniform; this matches core `shaderSampledImageArrayDynamicIndexing`
  and the advertised `shaderSampledImageArrayNonUniformIndexing = FALSE`,
  while a lane-varying index faults loudly on both backends.
- **Storage-image descriptor arrays** select base/width/height/row-pitch
  fields per lane with bounded `LDC`+`SETP.EQ`+predicated `MOV` and issue the
  ordinary predicated `LDG`/`STG` sequence; zero-extent null descriptors
  return `imageSize=(0,0)`, load zero and discard stores. Bounded 3D storage
  images (`image3D`/`uimage3D`/`iimage3D`) reuse the same 32-byte descriptor
  with depth in the upper 32 bits of the flags word (`0x1c`) and the guarded
  `LDG`/`STG` path with `z*(rowPitch*height)` addressing and Z clamp/OOB
  guards; `VK_EXT_image_sliced_view_of_3d` adjusts base/depth only for
  `STORAGE_IMAGE` descriptors. 3D storage arrays and 3D image atomics reject
  loudly; no new RTL/ISA/MMIO word is added. `VK_EXT_mutable_descriptor_type`
  active-type tracking, update/copy validation and runtime consuming-type
  resolution are ICD-side and shared by both backends; no new RTL descriptor
  encoding, ISA word or MMIO window is added.  Per-lane
  non-uniform storage-image indexing executes because no TMU descriptor is
  involved.
- **Null sampled images** use a lazily allocated 4 KiB zero-filled device
  page; the TEX descriptor is a valid 1x1 nearest/clamp image with the
  binding's float/uint/sint/shadow format and array/cube/volume shape.  The
  simulator relocates the zero page (and the null descriptor entries in the
  constant bank) with the normal TEX descriptor table scan.

The SIMTCore latches the uniform TEX/TXL/TLD descriptor-bank address from the
active lane when the instruction issues (`texDescAddr`).  The previous RTL path
indexed the per-lane operand vector by the descriptor register number, so a
block with fewer active lanes than that number (for example the G5.4
`local_size_x = 2` image-array shader) read zero instead of the selected
descriptor.  The latch is combinational on the issue path, adds no pipeline
cycle and does not change any TEX/TLD encoding.

No new RTL port, MMIO window or block ABI is added for RGBA8_UNORM,
RGBA8_UINT, RGBA8_SINT, R32_UINT, R32_SINT or RGBA16F: the compiled kernels
emit the existing guarded `LDG.U32`/`STG.U32` against the same 32-byte
storage-image descriptor, plus predicated `ATOM.{ADD,MIN,MAX,AND,OR,XOR,EXCH,CAS}.U32`
for R32_UINT and `ATOM.{ADD,SUB,MIN,MAX,AND,OR,XOR,EXCH,CAS}.S32` for
R32_SINT.  RGBA8_UINT/SINT unpack/sign-extend the four bytes and pack with
per-component saturation in AISA ALU words, with no image atomics; R32_SINT
uses the identical 4-byte address stride and signed result typing.  RGBA16F
uses two predicated 32-bit `LDG`/`STG` at +0/+4 with an 8-byte texel stride
and emits the exact f16↔f32 conversion as integer ALU (`CLZ`/shifts/masks/
selects) because the RTL has no `F2F.F16`/`F2F.F32` unit; the RTL SimBackend
relocates the descriptor base through the same `pitch * height * max(depth,1)`
scan (the row pitch is bytes, so 8-byte texels and bounded 3D storage images
are covered unchanged).  The bounded
G5.xa/G5.xc/S6.1 differential is driven by
`sw/vulkan/tests/run_storage_images_rtl.py`: on RefBackend and RTL it
validates the 64×1 RGBA8 baseline (3,049 cycles) and six 32×1 kernels —
R32_UINT load/store + eight atomics (11,241 cycles), R32_SINT load/store
(3,049), R32_SINT signed atomics (10,217), RGBA8_UINT (3,049), RGBA8_SINT
(3,049) and RGBA16F (7,145) — requiring byte-identical address/format checks,
a byte-exact **11,328-byte** concatenated image/buffer dump (0
RefBackend-vs-RTL differences) and loud unsupported format/op/descriptor
mismatch monitor rows, without changing any default cycle contract or
RTL/Scala source.  RGBA8/RGBA16F image atomics and unsigned image atomics on
R32_SINT are rejected at compile time.

`robust_descriptor_rtl` runs `test_robust_descriptor` under
`AURORA_VK_BACKEND=sim`: exact uint output words, normalized image outputs,
byte-exact storage-image readbacks, explicit null descriptor, dynamic
out-of-range index, update-after-bind, variable-count, S6.4
`robustBufferAccess2` partial 128-bit vector and `robustImageAccess2`
OOB-zero/discard checks all match the host RefBackend expected values.  Batch
13's RTL rerun passed with a byte-identical 852-word RefBackend/RTL dump; the
new partial-vector dispatch executes in 6,121 RTL cycles and the
robustImageAccess2 dispatch in 2,025 cycles (1 workgroup x 1 thread), while
the existing null/image-array checks keep their prior cycles.  No new MMIO
window, RTL module or ISA word is added; default cycle contracts are
unaffected.  Still deferred and rejected loudly: separate-sampler arrays,
1-element image arrays, uniform-buffer `robustBufferAccess2` remapping,
robust access beyond the bounded storage-buffer/image/count window, and
descriptor classes outside the documented subset.

Batch-13 S6.3 BDA pointer graphs also stay on the existing RTL path
(`bda_graphs.comp` pointer loop/phi, `bda_atomics.comp` physical atomic +
barrier, `bda_ptr_ops.spvasm` compare/diff/PtrAccessChain): `run_bda_rtl.py`
passes with a **612-byte** RefBackend-vs-RTL byte-exact dump (0 differences)
at RTL cycles **7,145 / 3,049 / 2,025 / 4,073** for the breadth/graph/atomics/
pointer-ops dispatches, including null/misaligned BDA atomic `TRAP` negatives.
The S6.5 dynamic-state/multi-draw host test uses the same RTL draw path with
no new RTL encoding, and the storage-image S6.1 differential adds the six
format dump described above.

## 6. Build and simulator discovery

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

## 7. Tests

```sh
cmake -S sw/vulkan -B build/vulkan -DAURORA_SIM=$PWD/build/obj_dir/aurora_sim
cmake --build build/vulkan -j"$(nproc)"
ctest --test-dir build/vulkan -R 'demo_vecadd_sim|demo_saxpy_sim|demo_matmul_sim|sim_backend_unit' \
      --output-on-failure
```

| Test | What it does |
|---|---|
| `demo_vecadd_sim` | runs `aurora_vk_demo vecadd.spv` through the **system loader** with `AURORA_VK_BACKEND=sim`; checks the SimBackend device name, `phase 1 vecadd: PASS (1024 elements`, `demo: PASS`, and reports the RTL cycle count |
| `demo_saxpy_sim` | same for `saxpy.spv` (4-iteration shader loop) |
| `demo_matmul_sim` | same for `matmul.spv`, an ordinary 16×16×16 FP32 GEMM (no cooperative matrix): checks all 256 outputs |
| `sim_backend_unit` | links the ICD libraries directly: compiles `vecadd.spv`, builds the constant bank, dispatches twice through `SimBackend`, verifies 1024/1024 results each time (host-visible updates + new push constants), and checks that oversized blocks / 2-D grids are rejected |
| `copy_commands2_rtl` | runs the copy2/blit/resolve positive suite on RefBackend and RTL: byte-exact 6,464-byte dump (including the BC1..BC5 partial-copy matrix), one real `storage_image_rtl` dispatch (3,049 cycles) and two RTL ROP resolve jobs (913/1,937 cycles for 4×/8× 8×8) |
| `robust_descriptor_rtl` | runs the G5.4 robust buffer access/null descriptor and image descriptor array shader suite on the RTL SimBackend; exact uint words, normalized image bytes, image readback bytes and update-after-bind/variable-count checks must match the host RefBackend expectations; skips 77 without a simulator |
| `robust_descriptor_host` | same suite on the default RefBackend (fast host validation) |
| `demo_triangle_rtl` | renders the triangle at 64×64 twice (`ref`, then `sim`), requires the SimBackend device and one `raster`/`shade`/`rop` stage run, and compares the images pixel for pixel (§5) |
| `demo_cube_rtl` | same at 64×64 for the depth-tested cube (two draws, culling and the ROP depth test); the cube demo also checks its CPU reference, hidden faces and depth buffer |

All six exit 77 (CTest "skipped") when no simulator is available, so a Vulkan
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

## 8. Performance expectations

`aurora_sim` is a Verilator model of the RTL top; its wall-clock cost is
dominated by the simulated cycle count and by the 256 MiB `--save` image
moved on every pass.  Wall time depends strongly on the Verilator/CFLAGS
optimsation of the build: the reference `-O0` build measured here is roughly
**1.5–2 × 10^3 RTL cycles per second**, while an optimised local build is
much faster.  Always report the build when quoting a number.  Measured on the
reference `-O0` build in this tree:

| Workload | RTL cycles | Passes | Wall time |
|---|---|---|---|
| `vecadd`, 16 workgroups × 64 threads | 19,437 | 1 | ≈13 s |
| `saxpy`, 16 workgroups × 64 threads (4-iteration loop) | 46,061 | 1 | ≈28 s |
| `demo_triangle_rtl`, 64×64 | 79,790 | 4 | ≈164 s |
| `demo_cube_rtl`, 64×64 (two draws) | ≈300,000 | 8 | ≈394 s |

A 10^6-cycle kernel therefore takes several minutes; a 10^7-cycle kernel hits
the simulator's default 20M-cycle budget and is impractical.  This backend is
for functional validation on the RTL, **not** a performance path: use
`RefBackend` for fast iteration and the `tests/` Python model/`aurora_run` for
ISA-level checks.

Useful environment knobs:

| Variable | Effect |
|---|---|
| `AURORA_SIM` | simulator executable |
| `AURORA_SIM_WORKDIR` | directory for `image.bin`/`script.sim`/`device.bin`/`sim.log` (default: `mkdtemp` under `$TMPDIR`) |
| `AURORA_SIM_KEEP=1` | keep the workdir files of successful runs (failures are always kept) |
| `AURORA_SIM_VERBOSE=1` | print the full simulator log to stderr |
| `AURORA_SIM_TIMEOUT_MS` | wall-clock limit per dispatch (default 300000) |
| `AURORA_SIM_MAX_CYCLES` | forwarded to `aurora_sim --max-cycles` (default 20,000,000) |

## 9. Limitations and known gaps

| Area | Limit |
|---|---|
| Graphics | The triangle/cube subset in §5 runs on the RTL (including G6.9g/G6.9g.2/G6.9g.4 render-pass secondary command-buffer inheritance/execution, G6.9g.3 dynamic-rendering secondary command buffers with embedded format/sample inheritance and bounded 1..4-subpass input/preserve/dependency composition expanded into the same draw jobs; >4 subpasses, MSAA/non-RGBA8 input attachments, unsupported dependency flags/stages/accesses, aliased framebuffer attachment storage, mismatched query/conditional/suspend-resume/multiview secondary inheritance and nested secondary execution rejected): linear colour attachments in RGBA8, RGB10A2, sRGB8_ALPHA8, RGBA16, RGBA32F and bounded SFLOAT formats; D32/D24S8/D32S8 depth with all eight compares; nine ROP blend modes, bounded Vulkan blend/logic/dual-source modes and per-channel masks plus bounded 1× binary32 float blend factors 0..14 on SFLOAT/RGBA32F; single front=back stencil with all eight compares/ops (1× and 4×/8× MSAA); static viewport/scissor, RTL 2×2 top-left coverage/scissor, culling, near/far + 2w clip, RTL 1/w/depth/smooth/noperspective interpolation, bounded derivatives, RTL 1×/4×/8× per-sample stencil-aware early-Z with conservative multi-level (8×8/16×16/32×32) Hi-Z and inclusive depth bounds/constant bias/clamp, fixed-pattern 4×/8× MSAA with per-sample depth/stencil/colour, MSAA fast clear and per-attachment exact resolves, fractional sample-rate shading (`minSampleShading` in `(0,1]`, lowest N covered sample ids shaded/replicated), alpha-to-coverage/alpha-to-one at 4×/8× (ordered target-0 alpha threshold masks and format-max alpha before blend/store) and centroid/`Sample` interpolation qualifiers evaluated at the lowest covered sample with `gl_SampleID`/`gl_SamplePosition`/`gl_SampleMaskIn`/`gl_SampleMask`, 1× MRT with 1..4 colour attachments including mixed-width 8/16-byte secondary targets through the two-line source record and 4×/8× MRT for 1..4 mixed-format colour targets (RGBA16 attachment 0 only; MSAA secondary wide targets rejected) + shared D24/D24S8/D32/D32S8 depth through render passes and dynamic rendering, bounded depth/stencil resolve attachments and dynamic depth/stencil/combined D24S8/D32S8 resolve (one shared resolve view for dual aspects), and lists/strips/fans plus the four adjacency topologies with UINT8/UINT16/UINT32 indexed draws plus strip/fan/adjacency-strip primitive restart and `VK_EXT_primitive_topology_list_restart`-gated point/line/triangle list and adjacency-list restart. G6.11 adds point lists, line lists and line strips (indexed line-strip restart and wide adjacency lines), point squares up to PointSize 64 in the raw RTL/model, half-open diamond-exit line coverage at width 1.0, and fixed-point butt-capped rectangular coverage for widths 1..8 in 1/16 steps with `lineWidthRange=[1,8]`/`lineWidthGranularity=1/16`. Framebuffers up to 128×128. Vertex `BuiltIn ViewportIndex`/`BuiltIn Layer` select viewport/scissor slot and relative framebuffer layer per primitive on the host/RTL paths (out-of-range discarded; RTL SimBackend expands Layer draws into per-layer RTL ROP jobs and stages fragment `gl_Layer`; `EarlyFragmentTests`+`gl_Layer` and `gl_Layer` with D32 scratch depth reject loudly). TMU: RGBA8 UNORM/sRGB/UINT/SINT, BC1..BC5, bounded ASTC LDR all 14 standard 2D footprints 4x4..12x12 UNORM/sRGB (padded partial edge blocks), G6.6r.2/G6.6r.3 generic 1..4 partitions, 8 non-standard 2D footprints and opt-in bounded HDR-profile-to-UNORM8 (bit31) plus G6.6r.6 additive internal IDs 64..77 bounded HDR-profile RGBA16F nearest 2D single-mip TEX/TLD (exact half/binary32 output; no Vulkan SFLOAT render target) and R8/R16/D16/D32 shadow, packed/strided mips with implicit `TEX.GRAD` LOD (UV derivatives, bias, integer minLod/maxLod) or explicit TXL, nearest/bilinear/trilinear, clamp/repeat/mirror/border, 2×2-linear compare PCF and bounded rotated elliptical derivative-covariance/eigenvector anisotropy with minor-axis LOD and a 1/2/4/8-tap budget for `TEX.GRAD` (fixed U-axis maximum extended to 8 taps for `TEX`/`TXL`, G6.6p volume/3D U/V/W anisotropy via the optional `TEX.GRAD` `rc` W-gradient pair with capped UV×W sub-samples, and shadow-compare anisotropy on depth formats) at that LOD; integer RGBA8 is nearest-only/unfiltered with multi-mip TEX/TXL/TEX.GRAD/TLD on legacy formats and raw `uvec4`/`ivec4` results; non-legacy integer formats stay single-mip; bounded 2D arrays (up to 64 layers, layer-major mip ladders, additive `ra+7` layer operand, deterministic code-3 out-of-range layer faults) and cube/cube-array images (6 faces per cube up to 60 face layers, seamless cross-face filtering within the same cube, square faces with non-square descriptors rejected code 1, explicit-Lod0 `TEX` shadow compare and implicit-LOD or explicit nonzero/dynamic-Lod `TEX.CUBE` shadow compare with seamless compare taps, cube-array layer = face + cubeIndex*6) run through the same TMU. No MSAA derivatives or anisotropy beyond the bounded 1/2/4/8-tap rotated ellipse/3D budget; derivative-producing fragments defer early-Z to late-Z. Render-pass/explicit clears use the ROP fast-clear. Centroid/MSAA derivatives and 1× alpha flags are rejected; centroid uses the lowest covered sample position (not an averaged centroid), fractional shading uses the deterministic lowest-N covered subset, alpha-to-coverage/alpha-to-one use the bounded 4×/8× ordered-threshold/format-max contract, and `gl_FragCoord` remains the pixel centre. No unmatched/aliased resolves, mismatched dual-aspect resolve views, stencil resolve AVERAGE, resolve modes beyond the bounded sample-zero/average/min/max depth and sample-zero/min/max stencil contract, MSAA secondary wide MRT target, MSAA float blend, dual-source SRC1 float factors, batched multi-target wide clears, RGBA32F logicOp, MSAA derivatives, anisotropy beyond the bounded 1/2/4/8-tap rotated ellipse/3D budget, 3D shadow compare GLSL source spelling, 3D/multisample arrays and cube-array attachments/storage; Vulkan ASTC `*_SFLOAT_BLOCK`/RGBA16F render-target surfaces, reserved footprint IDs 60..63 and compressed 3D volumes, geometry, slope-scaled depth bias, stippling, line joins beyond butt caps, MSAA wide lines or MSAA points/lines/line-adjacency, or culling of points/lines/line-adjacency; geometry/tessellation stages and adjacency with tessellation; at most two non-flat locations interpolate in RTL. Unsupported combinations fail loudly. |
| Indirect commands | `vkCmdDrawIndirect`, `vkCmdDrawIndexedIndirect`, `vkCmdDispatchIndirect` and the bounded `vkCmdDraw*IndirectCount` forms read the argument block from the UMA image on the host at submit time (the RTL CP has no indirect fetch); the existing direct draw/dispatch path then runs in the model. `maxDrawIndirectCount = 65535`; instancing supports `instanceCount` 1..64 and any 32-bit `firstInstance` whose range does not overflow. |
| Dispatch shape | Bounded 2-D/3-D: grid axes 1..65535 with total workgroups 1..2^32-1 in x-fastest order; blocks axes 1..128 with total ≤128 threads. Legacy 1-D `GRID`/`BLOCK` registers remain totals; the per-axis `GRID_X..BLOCK_Z` window `0x1664..0x1678` carries 2-D/3-D. Zero axes, over-limit axes and total-count overflow are rejected loudly. |
| Workgroup size | ≤128 threads (4 warps × 32 lanes) with each axis ≤128.  Larger blocks are rejected because the RTL would silently drop the extra threads. |
| Grid | Each axis ≤65535 workgroups with total ≤2^32-1. |
| Shared memory | ≤32 KiB; barriers work (warp-synchronous release); 32-bit and 64-bit `ATOMS`/`ATOM`/`RED` exist in the RTL, and the Vulkan compiler lowers 32/64-bit workgroup atomics (all selectors, `.U64`/`.S64` MIN/MAX) to `ATOMS`.  The RTL `MMAUnit` implements both INT8 `MMA.M16N8K16` and `MMA.M16N8K16.F16`; the Vulkan cooperative-matrix lowering still runs on the reference backend because the `SimBackend` staging sequence is not implemented yet. |
| Copy/blit/resolve | `VK_KHR_copy_commands2` (core 1.3 + KHR aliases) with buffer copy2, buffer↔image copy2 (2D/array/3D mips/layers/z slices, padded row/height, block-aligned partial BC1..BC5/ASTC compressed subrects and full-mip compressed copies), image copy2 subregions, bounded nearest/linear RGBA8 blits, and full-image 4×/8× colour `ResolveImage2` on the RTL ROP; copy/blit moves run in the ICD UMA memory glue on both backends. Unsupported formats, aspects, sample counts, transform/pNext chains, non-block-aligned/misaligned/out-of-range/overlapping compressed copies, compressed 3D BC volumes, and subresource/strides reject loudly at record time. |
| Compute RF/operand reads | Default RTL keeps the 32-GPR/lane monolithic operand-read path; the G3.2/G3.1b opt-in banked vector-RF/operand-collector profile (`AURORA_RF_BANKS=2|4|8`, `AURORA_OP_COLLECTOR_ENTRIES=1|2|4`, separate `build/obj_dir_rf/aurora_sim_rf`) preserves word-exact results and exposes `RF_*` evidence, while the default Vulkan SimBackend path and default cycle contracts are unchanged. No 64+ GPR, scalar/SGPR datapath or physical 256 KiB RF is claimed. |
| Memory ops | 32-bit and smaller loads/stores plus the bounded narrow-address scalar 64-bit `int64_t`/`uint64_t` global/shared loads/stores (little-endian split into two 32-bit word transactions per lane, naturally aligned, non-atomic; 64-bit global line coalescing; 64-bit shared compiler lowering to `LDS.64`/`STS.64` with dynamic index/divergence) and all-selector 64-bit global/shared atomics (`ATOM`/`RED`/`ATOMS` `ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS`, `.U64`/`.S64` MIN/MAX; atomic little-endian word-pair RMW, same-line ordering). 128-bit/vector memory (`vec2`/`vec4` at 16 bytes per thread), 16-byte atomics and unimplemented encodings fault/reject loudly. The bounded 64-bit integer ALU slice also executes in the RTL; the default simulator compile mode still uses 32-bit narrow addressing for unchanged behavior. |
| Bounds checking | The RTL does not bounds-check against Vulkan allocations.  An out-of-range access lands somewhere in the 256 MiB image; only live allocations are copied back, so corruption can be silent.  `RefBackend` remains the bounds-checked reference. |
| Concurrency | Every dispatch is a synchronous `fork`/`exec` of `aurora_sim`; no queue overlap, no async compute. |
| Memory scale | 254 MiB usable (2 MiB reserved); every dispatch moves the full 256 MiB image. |
| Relocation / BDA | Default relocated-image addresses are unchanged for non-BDA devices; with `bufferDeviceAddress` enabled, image-address allocation makes device addresses directly valid in the simulator image, with compiler range/alignment guards and no generic pointer-graph rewrite. |
| Descriptor indexing/robustness | Fixed/runtime 1..32 storage-buffer and 2..32 sampled/storage image descriptor arrays, partial binding, variable count, update-after-bind, conservative `robustBufferAccess`/`nullDescriptor`, per-component `robustBufferAccess2`, storage-image `robustImageAccess`/`robustImageAccess2`/`VK_EXT_image_robustness`, `VK_EXT_pipeline_robustness` per-pipeline storage/uniform overrides, bounded `VK_EXT_image_sliced_view_of_3d` 3D storage slicing, `VK_EXT_mutable_descriptor_type` active-type dispatch resolution and bounded core dynamic state (viewport/scissor/count forms, line width, cull/front face, depth test/write/compare/bounds/bias, stencil test/op/masks/reference, primitive topology/restart, vertex binding stride, blend/logic constants, colour write mask/enable and `VK_EXT_vertex_input_dynamic_state` snapshots) execute on both backends; unserialized/unmatched descriptor forms, blend/extended-dynamic-state3 states, transform feedback and geometry/tessellation remain loudly rejected. |
| Compiler subset | The compiler accepts combined 2D sampled images (`sampler2D`, `usampler2D`, `isampler2D`) with `texelFetch`, explicit Lod 0, explicit Grad/nonzero TXL and implicit LOD, and the same TEX/TLD/TEX.GRAD ops execute on the RTL TMU; non-cube explicit-Lod Dref lowers to native compare TXL (explicit Lod `ra+2`, reference `ra+3`), while cube/cube-array and Offset/MinLod keep synthesized compare `TEX.CUBE`/`TEX.GRAD` and raw cube compare+TXL rejects loudly; 1D/1D-array/2D/2D-array/3D `OpImageFetch` accepts constant/dynamic Lod through TLD mip selection (`imm18=0x20|GPR`, signed per-lane i32 Lod). `imageCubeArray` is advertised/gated and cube/cube-array/3D gradient LOD uses face-local projected derivatives, W-gradient depth scaling and signed Q16.16 LOD (RefBackend and RTL TMU). `OpImageQueryLod` lowers to existing ALU/FPU shader math for bounded spatial 1D/1DArray/2D/2DArray/3D/Cube/CubeArray and shadow forms (`flat`/multisampled/anisotropic forms reject loudly). Integer formats require `uvec4`/`ivec4` results and reject linear filtering/trilinear/anisotropy/compare; legacy RGBA8 UINT/SINT/A8B8G8R8 encodings support multi-mip nearest TEX/TXL/TEX.GRAD/TLD selection while non-legacy integer formats stay single-mip; cube/texel-buffer/multisampled fetch Lod rejects loudly. The bounded 64-bit integer ALU/control-flow lowering, scalar 64-bit global/shared memory loads/stores (`int64_t`/`uint64_t`, `int64_mem.spv`, `int64_shared.spv`), all-selector 64-bit global/shared atomics (`atomic64.spv` ADD/EXCH/CAS, `atomic64_breadth.spv` all selectors with `.S64`/`.U64` MIN/MAX and shared contention) and bounded 128-bit vector global memory (`vec128_mem.spv`: whole `<4 x i32>`/`<4 x float>` storage-buffer `LDG.128`/`STG.128` lowering with dynamic/constant 16-byte indices) run on the RTL `SimBackend`; 16-byte atomics, shared/constant 128-bit memory, saturating/128-bit ALU forms, function calls (outside the bounded helper path) and unstructured divergent control flow remain unsupported (the latter enforced by the LLVM front-end). The RTL's 32-bit atomics are reachable from hand-written AISA kernels and `tests/run_atomics_sim.py`. 8-bit integer elements in SPIR-V `Input`/`Output` storage classes are rejected per Vulkan VUID-RuntimeSpirv-None-10980 rather than executed; the `Int8` capability is recorded as `uses_int8_capability` and gated on the enabled `shaderInt8` feature at pipeline creation. `SPV_KHR_subgroup_uniform_control_flow`/`SubgroupUniformControlFlowKHR` is accepted on compute entry points with `shaderSubgroupUniformControlFlow` gating and leaves AISA/RTL words identical. `SPV_KHR_maximal_reconvergence`/`MaximallyReconvergesKHR` is accepted on compute entry points with `shaderMaximalReconvergence` gating, structured-CFG validation and byte-identical AISA, using the existing structured divergence lowering on RTL. `SPV_KHR_expect_assume`/`ExpectAssumeKHR` lowers `OpExpectKHR` to an identity copy and `OpAssumeTrueKHR` to a no-op hint with byte-identical AISA and feature/extension gating. `SPV_KHR_workgroup_memory_explicit_layout`/`WorkgroupMemoryExplicitLayoutKHR` aliases explicit Workgroup Blocks at shared offset 0 and lowers through the existing AISA `LDS`/`STS` path with base/scalar features true and 8/16-bit access false. `VK_KHR_line_rasterization`/`VK_EXT_line_rasterization` advertise only `rectangularLines` and `lineSubPixelPrecisionBits=4`, mapping `DEFAULT`/`RECTANGULAR` to the existing host/RTL line-coverage contract while rejecting bresenham/smooth/stipple modes and dynamic line stipple. `VK_EXT_subgroup_size_control` advertises fixed wave32 `subgroupSizeControl`/`computeFullSubgroups` with compute-only required-size and full-subgroup validation, leaving AISA/RTL execution unchanged. `VK_EXT_shader_replicated_composites` accepts `SPV_EXT_replicated_composites` replicate instructions (4461/4462/4463) and expands supported homogeneous composites to existing operations with byte-identical AISA on both backends. `VK_KHR_shader_float_controls2` accepts `SPV_KHR_float_controls2`/`FloatControls2` (6029), `OpExecutionModeId FPFastMathDefault` (6028) and `FPFastMathMode` (40) with exact mask/type/interaction validation while keeping strict IEEE lowering and byte-identical AISA on both backends. `VK_EXT_shader_stencil_export` accepts `SPV_EXT_shader_stencil_export`/`StencilExportEXT`/`FragStencilRefEXT`/`StencilRefReplacingEXT` in fragment shaders and carries the low-8-bit reference through a trailing fragment output slot and RTL fragment-record word 4 into the ROP with no new port/MMIO/ISA/reported-ABI change; `VK_EXT/KHR_depth_clamp_zero_one` bounded clamp behavior is applied in ICD staging with no RTL source change. `VK_EXT_discard_rectangles` applies inclusive/exclusive per-pixel discard filtering before RTL shading/ROP staging with no RTL source/port/MMIO/ABI change. `VK_EXT_non_seamless_cube_map` propagates sampler non-seamless flag via reserved cube-descriptor `TEXTURE_FLAGS` bit 29 and uses face-local tap addressing with sampler U/V modes in RTL TMU, RefBackend and emulator while preserving seamless defaults. `VK_KHR_maintenance5` and `VK_EXT_legacy_vertex_attributes` add bounded ICD validation/buffer-range/vertex-staging behavior on both backends with no RTL/ISA/MMIO/ABI change. |

## 10. Files

| Path | Purpose |
|---|---|
| `sw/vulkan/src/backend/sim_backend.cpp` | relocation, constant-bank rewriting, script generation (`L`/`R`/`O`), `aurora_sim` process management, copy-back, RTL raster/shade/ROP jobs |
| `sw/vulkan/include/aurora/backend.hpp` | `Memory::regions()`, `DispatchResult`, `RasterJob`/`ShadeJob`/`RopJob`, backend capability flags, `make_sim_backend` |
| `sw/vulkan/src/icd/icd.cpp` | `AURORA_VK_BACKEND` selection, physical-device naming, narrow-address compile option, graphics pipeline gates, `execute_rtl_draw`, copy/blit/resolve validation and execution |
| `sw/vulkan/tests/test_copy_commands2.cpp`, `sw/vulkan/tests/run_copy_commands2_rtl.py` | positive/negative copy2/blit/resolve host suite and RefBackend-vs-RTL differential |
| `sw/vulkan/include/aurora/compiler.hpp`, `sw/vulkan/llvm/llvm_ir_to_aisa.cpp` | `CompileOptions::narrow_addresses` |
| `sw/vulkan/tools/spirv2aisa_main.cpp` | `--narrow-addresses` CLI flag |
| `sw/vulkan/tests/run_sim.sh` | loader-level CTest driver (`demo_vecadd_sim`, `demo_saxpy_sim`, `demo_matmul_sim`) |
| `sw/vulkan/tests/test_sim_backend.cpp` | direct backend unit test (`sim_backend_unit`) |
| `sw/vulkan/tests/run_graphics_rtl.py` | loader-level RTL graphics CTest driver (`demo_triangle_rtl`, `demo_cube_rtl`) |
| `sw/vulkan/demos/triangle`, `sw/vulkan/demos/cube` | `AURORA_VK_GRAPHICS_SIZE` (16..1024) selects the render size; the RTL tests use 64 |

Related docs: [`05-vulkan.md`](05-vulkan.md), [`04-driver-api.md`](04-driver-api.md),
[`08-build.md`](08-build.md), and [`../sw/vulkan/README.md`](../sw/vulkan/README.md).
