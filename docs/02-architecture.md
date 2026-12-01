# Aurora GPU — Architecture

> **Implementation status.** This document describes the target architecture.
> The current RTL contains the SIMT cores, L1I/L1D, shared memory, the
> fixed-function rasterizer, the ROP (depth test + blending), the simplified
> launch register file, and the Verilator harness. The compute path and the
> VS→raster→FS→ROP triangle flow run in Verilator, including a two-triangle
> depth/blend test; the Vulkan compute subset runs against a reference backend.
> The command processor, ring, DMA, MMU/TLB/page walker, DrawEngine, primitive
> assembly, texture unit, MMA unit, host bridges, and L2 integration are
> not implemented yet. Concretely, the top bypasses the L2 and exposes two
> memory master ports (CUs, and the rasterizer+ROP graphics arbiter) to the
> harness; transfers are one 64-byte line and stores are write-through. A
> conservative lane coalescer lives inline in the SIMT LSU (no standalone
> `Coalescer` module); see `docs/03-memory-model.md` §3.2.
> The current MMIO map is in `docs/04-driver-api.md §3`; the ring map in §6
> below is the target. `AuroraConfig.fbWidth/fbHeight` are not wired into
> `AuroraTop`; the demo uses 128×128 via the raster MMIO registers.
>
> An Sv39-compatible MMU/TLB/page walker (`MMU.scala`, `tests/mmu/`) is
> implemented, verified against a Python reference model, and integrated on the
> SIMT global data path (`AuroraConfig.useMmu`): per-CU TLB + page-walk cache,
> a dedicated walker memory master joined into the primary memory port, and an
> `MMU_ENABLE`/`SATP`/`MMU_FLUSH`/`MMU_FAULT` CSR window. Instruction fetch
> translation, ASIDs and privilege checks remain phase 2; see
> `docs/mmu-integration.md`.

## 1. System overview

```
        Vulkan application
                │  Vulkan 1.3 API
        libvulkan_aurora.so  (ICD)
                │  libaurora: device memory, command buffers, pipelines
                │  AISA code + Aurora command stream (ACB)
────────────────┼──────────────────────────────────────────────────────────────
                │  PCIe BAR0 (MMIO) + bus-master DMA (AXI4)
┌───────────────▼─────────────────────────────────────────────────────────────┐
│ AuroraGPU SoC                                                               │
│                                                                             │
│  HostIF ──► CommandProcessor ──► WorkgroupScheduler ──► CU0 ──► L1I/L1D ──┐  │
│    │             │   │                                 CU1 ──► L1I/L1D ──┤  │
│    │             │   └──► DrawEngine ──► PrimitiveAssembly ──► Rasterizer │  │
│    │             │                       │                                │  │
│    │             │                       └──► FragmentBuffer              │  │
│    │             ├──► DMA                                                   │  │
│    │             └──► ROP (depth, blend) ◄── fragment export                │  │
│    │                                                                        │  │
│    └──► IRQ                         L2 slices (2 × 128 KiB) ◄──────────────┘  │
│                                          │                                    │
│                                          └──► AXI4 master ──► DRAM           │
└──────────────────────────────────────────────────────────────────────────────┘
```

Single clock domain in v1 (target 500 MHz on a modern process; simulation uses
an abstract memory latency). The design is fully parameterized by
`AuroraConfig` (number of CUs, warps/CU, cache sizes, framebuffer size).

## 2. Compute unit (CU)

A CU is an independent SIMT processor with:

- 4 resident warps (configurable), each 32 lanes.
- 32 × 32-bit GPRs per lane, 16 uniform registers, 8 predicates per lane.
- A 4-stage in-order pipeline per issue slot: fetch, decode, execute, writeback.
- One warp instruction issued per cycle; execution of all 32 lanes is
  combinational (the `sublanes` parameter reserves a time-multiplexed datapath
  for area-optimized builds).
- Functional units: integer ALU, FP32 FMA/div/sqrt, branch unit, LSU, SFU.
- 32 KiB shared memory (16 banks of 2 KiB), workgroup barriers, atomics.
- 16 KiB L1 data cache, 8 KiB L1 instruction cache, both 64-byte lines.
- TLB (32 entries) and a page-table walker request port to the MMU.

### 2.1 Scheduling

Warps are scheduled round-robin among *ready* warps. A warp is not ready while:

- it waits for an instruction-cache fill,
- it has an outstanding memory operation (v1 is in-order per warp),
- it is at a barrier that has not been released,
- all lanes have exited.

The scheduler holds one instruction in flight per warp. Memory latency is hidden
by switching to other warps. This is deliberately simple; a scoreboarded,
out-of-order memory pipeline is a roadmap item (see `docs/07-roadmap.md`).

### 2.2 Memory path

Per-lane virtual addresses (64-bit) are translated by the CU TLB, then sent to
L1D. The conservative coalescer in the SIMT LSU merges 4-byte-aligned lanes
that share a 64-byte line into one line-mode L1D request (one line read per
group, or one strobed 512-bit line write), and falls back to one lane per L1
transaction for everything else. It is implemented inline in `SIMTCore`
(`AuroraConfig.coalesce`) rather than behind a separate `Coalescer` module
boundary.

L1D is direct-mapped, 64-byte lines, write-through with no write-allocate.
The target L2 is shared, two slices interleaved on address bit 6, 64-byte
lines, and write-through in v1 (write-back is a later optimization). The
target memory port carries a full 64-byte line per request; the current RTL
uses one 512-bit line transfer, not 32-byte beats.

## 3. Graphics pipeline

Draws are executed as a sequence of hardware stages orchestrated by the
`DrawEngine`:

1. **Vertex fetch + vertex shader.** The vertex shader is an ordinary AISA
   kernel. Each thread reads its attributes from the vertex buffer, computes
   the clip-space position, and writes a 32-byte vertex record
   `{x,y,z,w, r,g,b,a}` to the vertex output buffer.
2. **Primitive assembly.** Reads the vertex output buffer, forms triangles
   (list/strip), computes the signed area, culls back faces (configurable),
   clips against the near plane, and performs perspective divide + viewport
   transform.
3. **Rasterization.** Edge-function rasterizer walks 2×2 pixel quads inside the
   triangle bounding box, applies the top-left fill rule, interpolates
   varyings perspective-correctly, and performs early depth test.
4. **Fragment shading.** For every covered pixel the rasterizer writes a
   64-byte fragment payload to the fragment buffer. A fragment-shader kernel is
   then dispatched over all pixels; threads with an empty coverage bit exit
   immediately. The shader reads the payload, computes its color, and exports it
   through `STG`/`EXP`.
5. **ROP.** The fragment shader writes its shaded RGBA8 color to fragment
   record word 6 (byte offset 24). The ROP then reads each record, performs
   the depth test/write (`LESS`/`LEQUAL`/`ALWAYS`/`NEVER`) against a 24-bit
   depth buffer, blends the shaded color with the destination
   (`none`/`src-alpha`/`additive`), applies the per-channel write mask, and
   writes the final color buffer. In the current top the host programs the ROP
   through MMIO and starts it after the fragment-shader kernel completes.

Stages 1 and 4 run on the same SIMT cores as compute kernels; there is no
separate shader ISA. This is the central design choice: *graphics is compute
with fixed-function helpers*.

## 4. Command processor

The CP reads 16-byte command headers from a ring buffer in device memory:

```
struct AuroraCmd { u32 opcode; u16 flags; u16 size; u64 payload; };
```

Supported commands: `NOP`, `DISPATCH`, `DRAW`, `COPY`, `FILL`, `FENCE`,
`WAIT`, `TIMESTAMP`, `WRITE_REG`. Descriptors are fetched through the L2.
The CP owns the workgroup scheduler, retires fences, raises MSI interrupts, and
updates the ring head pointer.

Draw commands are decomposed by the DrawEngine into VS dispatch, rasterization,
and FS dispatch. The engine is a state machine, not a general-purpose core, so
its behavior is fully documented and testable.

## 5. Memory hierarchy and MMU

- Unified 48-bit virtual address space shared with the host driver.
- 4 KiB pages, 3-level page table (Sv39-compatible layout: 9+9+9+12).
- Per-CU 32-entry TLB; a shared page-walk cache; 2 MiB megapage support.
- Device memory is a 256 MiB window in simulation and a configurable BAR in
  silicon; the framebuffer, command ring, and buffers live there.
- v1 can run with translation disabled (`MMU_ENABLE=0`) for bring-up.

## 6. Host interface

BAR0 register file:

| Offset | Register |
|---|---|
| 0x0000 | `MAGIC` = `0x4155524F` ("AURO") |
| 0x0004 | `VERSION` |
| 0x0008 | `STATUS` (idle, busy, fault, irq) |
| 0x000C | `CONTROL` (enable, reset, irq enable) |
| 0x0010 | `RING_BASE` (64-bit) |
| 0x0018 | `RING_SIZE` |
| 0x0020 | `RING_HEAD` (device writeback) |
| 0x0028 | `RING_TAIL` (doorbell, host write) |
| 0x0030 | `IRQ_STATUS` |
| 0x0034 | `IRQ_MASK` |
| 0x0038 | `FENCE_SEQ` |
| 0x003C | `FENCE_ACK` |
| 0x0040 | `SCRATCH[8]` |

A doorbell write to `RING_TAIL` starts command processing. The CP writes
`RING_HEAD` after retiring commands and raises an interrupt when
`IRQ_STATUS & IRQ_MASK != 0`.

For real hosts the register file is wrapped in an AXI4-Lite slave and the
memory port in an AXI4 master; the Verilator harness drives the register
interface directly. XiangShan integration is described in
`docs/09-host-integration.md`.

## 7. Configuration

| Parameter | Default | Notes |
|---|---|---|
| `numCU` | 2 | 1–16 |
| `warpsPerCU` | 4 | power of two |
| `lanes` | 32 | fixed for AISA v1 |
| `smemBytes` | 32 KiB | per CU |
| `l1Bytes` | 16 KiB | per CU |
| `l2Bytes` | 256 KiB | shared |
| `addrBits` | 40 | physical address |
| `fbWidth × fbHeight` | 256 × 256 | demo framebuffer |

## 8. Verification strategy

- **ISA level:** Python reference simulator, random instruction tests against
  the RTL, assembler round-trip tests.
- **Unit level:** Chisel `assert`s plus Verilator testbenches for ALU, FPU,
  caches, rasterizer coverage, and ROP blending.
- **System level:** Verilator runs real kernels and renders triangles; the
  resulting memory images are compared against the reference simulator.
- **Driver level:** Vulkan ICD tests run against both the reference backend and
  the RTL simulator backend.

See `docs/06-verification.md`.
