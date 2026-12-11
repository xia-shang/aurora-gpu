# Aurora GPU — SoC Integration and Unified Memory

Status: the implemented host platform is the simulated RV32I + GPU SoC
(`AuroraSoC`): an AXI4-Lite path into the GPU BAR0 CSR window, two AXI4 memory
masters, and 4 MiB of on-chip SRAM shared by the CPU and GPU. The target is an
**SoC-integrated GPU using general-purpose system memory**: the GPU is a master
on the SoC interconnect and reads/writes the same system memory as the CPU
(unified/shared memory), instead of being a discrete PCIe card with its own
VRAM. PCIe, MSI/MSI-X and a Linux DRM driver are **not** near-term roadmap
items; §8 records them only as an explicitly optional long-term transport.

> **Direction.** The earlier PCIe/BAR1/DMA/MSI/DRM plan is replaced by the
> SoC/UMA target. AXI4-Lite and AXI4 bridge RTL written for that plan is reused
> in `AuroraSoC`; no BAR1 aperture, PCIe endpoint or DRM work is scheduled.
>
> **Production note.** This document is the **bring-up** SoC/UMA contract. The
> production plan (G4 in [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md))
> adds an I/O-coherent L2 with a non-coherent L1, ECC, and a shared GPU MMU +
> RISC-V IOMMU; the "no hardware coherence" row below is the v1 baseline, not
> a permanent restriction.

**Verification status:** the simulated SoC runs fixed bring-up workloads
(vecadd, 32×32 triangle, CP ring, Sv39 MMU) against 4 MiB of on-chip SRAM. It is
not a general-purpose UMA/DRAM system: there is no IOMMU isolation, context
isolation or coherence test. The UMA/IOMMU exit gates are G4/G7 in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan)
and the evidence layers are V2 in
[`14-verification-plan.md`](14-verification-plan.md).

## 1. Status

| Layer | Current (simulated `AuroraSoC`) | Target (SoC/UMA) |
|---|---|---|
| Host link | AXI4-Lite CSR + two AXI4 memory masters | Same SoC interconnect; no discrete PCIe link |
| CSR window | 64 KiB BAR0-style window at `0x8000_0000` over AXI4-Lite | Same window in the SoC address map |
| GPU memory | 4 MiB on-chip SRAM shared with the CPU | General-purpose system memory (DRAM/UMA) over the interconnect |
| Device memory / VRAM | None (no VRAM concept) | None: buffers, framebuffer and ring live in system memory |
| DMA | GPU is a bus master; no separate DMA engine | GPU masters system memory; an SoC DMA engine is optional |
| Interrupts | Level `irq` output + CP `IRQ_STATUS`/`IRQ_MASK` | SoC interrupt controller (PLIC/CLINT-class) |
| Coherence | No hardware coherence; explicit fences | I/O-coherent L2 with a non-coherent L1 (G4); acquire/release + kernel-boundary maintenance |
| Linux / DRM | None | Not near-term; userspace `libaurora`/Vulkan only |
| Firmware | Bare-metal RV32I loads kernels and rings the CP | SoC boot firmware + memory-map/DT description |

## 2. Block diagram

```
+------------------------------- SoC -----------------------------------------+
|                                                                             |
|  RISC-V CPU ── AXI4-Lite ──────────────────────────────► Aurora BAR0 CSRs    |
|      │                                                                      |
|      │  system interconnect (AXI4)                                          |
|      ├──────────────► system memory (UMA: code, BOs, ring, framebuffer) ◄──┐ |
|      │                                                     ▲               │ |
|      │                                                     │ AXI4 masters  │ |
|      │                                              ┌──────┴──────┐        │ |
|      │                                              │ Aurora GPU  │────────┘ |
|      │                                              │ CUs / CP /  │          |
|      │                                              │ raster /ROP │          |
|      │                                              └─────────────┘          |
|  interrupt controller ◄── irq / CP IRQ status                               |
+-----------------------------------------------------------------------------+
```

There is no PCIe root complex, BAR1 aperture or VRAM in the target. The GPU is
another master on the SoC interconnect, and the framebuffer/ring/buffers are
ordinary system-memory allocations.

## 3. Unified memory model

- **One physical memory.** The CPU and GPU address the same system memory (UMA).
  The current SoC uses a 4 MiB 64-bit-word SRAM; the target replaces it with
  general-purpose system memory behind the SoC interconnect.
- **No VRAM split.** `aurora_bo_*` allocations are system-memory ranges with a
  GPU-visible device address. There is no separate local-memory pool to copy
  into or out of.
- **GPU page tables.** The Sv39 MMU on the GPU global data and instruction
  fetch paths can translate GPU virtual addresses to system physical addresses
  when enabled (G4.4b). On the SoC the boot firmware owns the page tables and
  the code VA is 32-bit; without the MMU, addresses are physical. Fetch
  translation still uses the per-CU MMU (no shared GPU MMU, fetch uTLB or
  remote shootdown yet).
- **Coherence.** v1 has no hardware CPU↔GPU cache coherence. The first UMA
  implementation must use uncached/write-combined mappings for shared buffers or
  explicit `MEMBAR.GPU` plus CPU cache maintenance at command boundaries. A
  coherent interconnect is a later option, not an assumption.
- **Memory attributes.** The SoC must define which system-memory regions are
  cacheable by the CPU, which are device/uncached for the GPU, and where the
  framebuffer lives. A framebuffer row is `width × 4` bytes of 32-bit BGRA8,
  little-endian; the base is 64-byte aligned.

## 4. SoC bus contract

- **AXI4-Lite slave (CSR):** 32-bit data, 16-bit address within the 64 KiB CSR
  window, one outstanding read and write, mapped 1:1 onto `HostBus`
  (`valid/write/addr/wdata/rdata/ready`). The register map is
  [`docs/04-driver-api.md`](04-driver-api.md) §3 and the CP window is
  [`docs/cp-abi.md`](cp-abi.md) §9.
- **AXI4 masters (memory):** one per `AuroraMemPort`: 512-bit data, 40-bit
  address, INCR bursts, byte strobes. `AuroraSoC` currently has two (the CU/CP
  primary port and the rasterizer/ROP graphics port); `Axi4Master` converts a
  512-bit line request into eight 8-byte beats and reassembles read responses.
- **Clock domain:** one clock in v1. If the SoC interconnect runs at a different
  clock, a simple asynchronous bridge with a synchronous handshake is required;
  no cache-coherent AXI connection is assumed.
- **Ordering:** the GPU memory port is single-outstanding per master. The
  interconnect must not reorder same-master requests; different masters may
  interleave. Atomics are best-effort read-modify-write in the AXI bridge, so
  device-scope atomicity across masters remains phase 2.

## 5. Interrupts, firmware and software

- The GPU exposes a level `irq` plus the CP `IRQ_STATUS`/`IRQ_MASK`/`IRQ_CLEAR`
  window. The SoC wires these to its interrupt controller; the current
  bare-metal firmware polls `STATUS`/fence registers instead.
- Firmware copies kernels and data into system memory, writes the launch
  registers (legacy path) or the ring registers (`CP_ENABLE`), rings the
  doorbell and waits for completion/fence. `tests/soc/` exercises both paths.
- Userspace accesses the GPU through `libaurora` and the Vulkan ICD; both
  currently use the simulator backend. A future OS port would add an ioctl
  backend behind the same API (`docs/driver-impl.md` §8), but DRM/KMS is not a
  near-term deliverable.

## 6. gem5 gate for SoC/UMA changes

SoC, memory-map, UMA and coherence changes are architecture changes and must
pass the native gem5 gate before RTL: a RISC-V CPU plus the `AuroraGPU`
SimObject in gem5, with the GPU executing AISA kernels against gem5's memory
system. The required flow is in [`docs/07-roadmap.md`](07-roadmap.md) §4:
specify + emulator golden vectors, run
`thirdparty/aurora-gem5/tests/run_arch_gate.sh` (built from the pinned gem5
submodule at `thirdparty/gem5/`), then RTL and SoC tests. The model and gate are
implemented and passing; see
[`10-gem5.md`](10-gem5.md). A UMA change without
gate evidence is not accepted.

## 7. Phased plan

| Phase | Deliverable | Exit |
|---|---|---|
| S0 | SoC bus + CSR bridge | **Done:** RV32I writes/reads BAR0, GPU masters SRAM, MMIO and CP-ring workloads pass |
| S1 | General-purpose system memory (UMA) | GPU and CPU share a system-memory image; framebuffer/BOs/ring live there; memory attributes documented; gem5 gate first |
| S2 | Interrupt controller + boot firmware | SoC routes GPU IRQ/fence events; firmware sets up the memory map and page tables |
| S3 | OS/userspace backend (optional) | An ioctl backend behind `libaurora` if an OS port is in scope; DRM/KMS only if display support is added |
| — | PCIe/DRM (not scheduled) | See §8; not part of the current roadmap |

## 8. Optional long-term transport (not scheduled)

If the project later targets a discrete card, a PCIe endpoint (BAR0 CSRs, a
system-memory aperture, bus-master DMA and MSI-X) and a Linux DRM driver could
be added behind the same command ABI. This is explicitly **out of scope for the
current roadmap**: there is no BAR1/VRAM plan, no MSI/MSI-X work, no device-tree
or ACPI work and no DRM schedule. The SoC/UMA target in this document is the
primary and only active host integration.

See [`docs/soc.md`](soc.md) for the implemented SoC, [`docs/04-driver-api.md`](04-driver-api.md)
for the register window, [`docs/03-memory-model.md`](03-memory-model.md) for the
memory model, and [`docs/07-roadmap.md`](07-roadmap.md) for milestone/gate
sequencing.
