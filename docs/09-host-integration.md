# Aurora GPU — SoC Integration and Unified Memory

Status: the implemented host platform is the simulated RV32I + GPU SoC
(`AuroraSoC`): an AXI4-Lite path into the GPU BAR0 CSR window, two AXI4 memory
masters, 4 MiB of on-chip SRAM, and — since the G4.6 first increment — a
16 MiB general-purpose system-memory (DRAM/UMA) aperture at `0x4000_0000`
shared by the CPU and GPU. The target is an **SoC-integrated GPU using
general-purpose system memory**: the GPU is a master on the SoC interconnect
and reads/writes the same system memory as the CPU (unified/shared memory),
instead of being a discrete PCIe card with its own VRAM. PCIe, MSI/MSI-X and a
Linux DRM driver are **not** near-term roadmap items; §8 records them only as
an explicitly optional long-term transport.

> **Direction.** The earlier PCIe/BAR1/DMA/MSI/DRM plan is replaced by the
> SoC/UMA target. AXI4-Lite and AXI4 bridge RTL written for that plan is reused
> in `AuroraSoC`; no BAR1 aperture, PCIe endpoint or DRM work is scheduled.
>
> **Production note.** This document is the **bring-up** SoC/UMA contract. The
> production plan (G4 in [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md))
> adds an I/O-coherent L2 with a non-coherent L1, ECC, and a shared GPU MMU +
> RISC-V IOMMU; the "no hardware coherence" row below is the v1 baseline, not
> a permanent restriction.

**Verification status:** the simulated SoC runs a bounded deterministic
`AuroraSoC` V2 matrix (`tests/soc/run_matrix.py`) over the real Verilator
RTL with RV32I firmware: legacy MMIO/CP-ring/32×32 triangle fallback,
CPU-initialised / GPU-computed / CPU-read-back vecadd in the 16 MiB UMA
aperture, Sv39 remap + data/fetch faults, multi-context CP rings with
per-context page tables, fault/hang/CU/page-fault isolation, per-context reset
recovery and L2 coherent invalidate/repair, mid-grid CP preemption/cursor
restore, and GPU MCU firmware download/boot + mailbox + CP ownership
handoff/handback. Each row records exact cycle and word/pixel/fault checks in
`docs/soc.md` §8.1 and `docs/06` §11. It is still not a general-purpose
UMA/DRAM system: the memory is a flat model, and there is no CPU
cache/coherent fabric, IOMMU isolation for general buffers, or OS/process
context isolation. The UMA/IOMMU exit gates are G4/G7 in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan)
and the evidence layers are V2 in
[`14-verification-plan.md`](14-verification-plan.md).
G7.5 defines the user-space context/VM/queue handoff (§3.1) and the mock
backend enforces its isolation rules, but this is not an OS/IOMMU isolation
test and no kernel module or DRM is included.

## 1. Status

| Layer | Current (simulated `AuroraSoC`) | Target (SoC/UMA) |
|---|---|---|
| Host link | AXI4-Lite CSR + two AXI4 memory masters | Same SoC interconnect; no discrete PCIe link |
| CSR window | 64 KiB BAR0-style window at `0x8000_0000` over AXI4-Lite | Same window in the SoC address map |
| GPU memory | 4 MiB on-chip SRAM + 16 MiB DRAM/UMA model shared with the CPU | General-purpose system memory (DRAM/UMA) over the interconnect |
| Device memory / VRAM | None (no VRAM concept) | None: buffers, framebuffer and ring live in system memory |
| DMA | GPU is a bus master; no separate DMA engine | GPU masters system memory; an SoC DMA engine is optional |
| Interrupts | Level `irq` output + CP `IRQ_STATUS`/`IRQ_MASK` | SoC interrupt controller (PLIC/CLINT-class) |
| Coherence | No hardware coherence; explicit fences | I/O-coherent L2 with a non-coherent L1 (G4); acquire/release + kernel-boundary maintenance |
| Linux / DRM | None | Not near-term; userspace `libaurora`/Vulkan only |
| Contexts / VM / queues (G7.5) | User-space ABI in `libaurora`, enforced by the mock backend; no kernel/DRM | Kernel shim + shared GPU page tables/IOMMU on the SoC |
| Firmware | Bare-metal RV32I loads kernels, rings the CP, and in the matrix `--boot-mcu` row downloads/boots the GPU MCU firmware and tests mailbox/CP ownership handoff + legacy fallback | SoC boot firmware + memory-map/DT description |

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
  The current SoC keeps the 4 MiB 64-bit-word SRAM (firmware, kernels,
  framebuffer) and adds a 16 MiB general-purpose aperture at `0x4000_0000`
  (`0x4000_0000`–`0x40ff_ffff`) that both masters address with the same
  physical addresses. The aperture is a flat functional/timing model, not a
  DDR controller: no banks, refresh, ECC or QoS. The memory map is in
  [`soc.md`](soc.md) §2.
- **No VRAM split.** `aurora_bo_*` allocations are system-memory ranges with a
  GPU-visible device address. There is no separate local-memory pool to copy
  into or out of.
- **GPU page tables.** The Sv39 MMU on the GPU global data and instruction
  fetch paths can translate GPU virtual addresses to system physical addresses
  when enabled (G4.4b). On the SoC the boot firmware owns the page tables and
  the code VA is 32-bit; without the MMU, addresses are physical. Fetch
  translation still uses the per-CU MMU (no shared GPU MMU, fetch uTLB or
  remote shootdown yet).
- **Coherence.** v1 has no hardware CPU↔GPU cache coherence. The implemented
  G4.6 policy is maintenance at submission boundaries, and it is explicit:
  the CPU has no data cache, every CPU store into SRAM **or** the UMA aperture
  is announced on the G4.3 host-write aperture (the L2 cleans and invalidates
  the matching line before the store commits), `AuroraTop` invalidates the
  selected CU's non-coherent L1D at each kernel launch, and a kernel
  completion is released only after the L2 flush. No hardware-coherent L1 or
  fabric is claimed. `MEMBAR.GPU` remains available for intra-kernel
  acquire/release. A coherent interconnect and a real CPU cache are later
  options, not assumptions.
- **Memory attributes.** The SoC must define which system-memory regions are
  cacheable by the CPU, which are device/uncached for the GPU, and where the
  framebuffer lives. A framebuffer row is `width × 4` bytes of 32-bit BGRA8,
  little-endian; the base is 64-byte aligned.

### 3.1 G7.5 user-space context/VM handoff

The context/VM/queue ABI in [`04-driver-api.md`](04-driver-api.md) §2.1 is the
UMA handoff contract between an application and a future SoC kernel shim. In
the current tree it is implemented entirely in user space by `libaurora`'s
mock backend; **no kernel module, DRM, ioctl or hardware page-table root is
included**.

What the ABI fixes for the SoC path:

- **Context identity.** `aurora_context_create()` allocates an opaque context
  and an 8-bit ASID/VMID (explicit or automatic). A future shim maps that to a
  per-process GPU page-table root; the RTL currently has no shared GPU
  MMU/PASID, so nothing programs a root yet.
- **UMA mapping.** `aurora_vm_map()` gives each context its own GPU
  virtual-address map over system-memory BOs. Device-global BOs are shareable;
  a private BO (`aurora_bo_alloc_ctx`) is owner-only. Mapping a BO in one
  context does not make it addressable in another, which is the user-space
  half of UMA isolation.
- **Queues.** `aurora_queue_create()` reserves a power-of-two ring BO in
  shared system memory. `aurora_queue_submit()` is the doorbell: it validates
  descriptor VAs against the submitting context's map, publishes a 16-byte
  `AuroraCmd` header and advances the ring. A kernel shim maps this to
  `CP_CTX_BASE/SIZE/TAIL`, as in [`cp-abi.md`](cp-abi.md) §9.4.
- **Fences and reset.** A context has a monotonic sequence timeline. Fence
  objects are owner-scoped (cross-context wait/query is `EPERM`), and
  per-context/queue reset destroys only that context's fault/timeline. A shim
  maps them to `CP_CTX_FENCE_SEQ/ACK`, `CP_CTX_IRQ_*`, `CP_CTX_RESET` and
  `CP_CTX_CLEAR_FAULT`.
- **Coherence.** The ABI adds no cache hardware. CPU writes to a ring or BO
  still need the §3 uncached/`MEMBAR`/host-write-aperture rules; the doorbell
  is the release point per `cp-abi.md` §9.2.

The Verilator script backend does not have the `CP_CTX` doorbell/wait/readback
hook and therefore rejects context creation with `AURORA_ERR_NOSYS` instead of
pretending to isolate contexts. The next step for real SoC evidence is a
kernel shim (or a simulator script command) that programs the existing
`CP_CTX_*` bank and reports fences/faults; that is explicitly **not** a Linux
DRM deliverable in this revision.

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
  The matching `Axi4Ram` selects the SRAM or DRAM backing port from the
  64-byte line base; both apertures are line-aligned, so a burst never
  straddles them.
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
- The bounded `--boot-mcu` SoC row (`tests/soc/fixtures/soc_boot_mcu.c`) also
  preloads the real `gpu_fw.bin` into a free shared-SRAM window, streams it
  into the GPU MCU private SRAM through the BAR0 RAM-load window, checks firmware-ready,
  heartbeat and mailbox PING/HEARTBEAT, hands CP ownership to the MCU
  (`MCU_CTL.cp_owner`) for a mailbox-submitted vecadd ring, then hands
  ownership back and re-runs the legacy MMIO path. This is a bounded
  control-plane regression on the simulated SoC, not a secure bootloader,
  root of trust or production firmware-update flow.
- Userspace accesses the GPU through `libaurora` and the Vulkan ICD; both
  currently use the simulator backend. The G7.5 context/VM/queue calls are the
  user-space side of the future SoC kernel shim; a future OS port would add an
  ioctl backend behind the same API (`docs/driver-impl.md` §8), but DRM/KMS is
  not a near-term deliverable and is not part of G7.5.

## 6. gem5 gate for SoC/UMA changes

SoC, memory-map, UMA and coherence changes are architecture changes and must
pass the native gem5 gate before RTL: a RISC-V CPU plus the `AuroraGPU`
SimObject in gem5, with the GPU executing AISA kernels against gem5's memory
system. The required flow is in [`docs/07-roadmap.md`](07-roadmap.md) §7:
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
| S1 | General-purpose system memory (UMA) | **First increment (G4.6):** CPU+GPU share a 16 MiB aperture with no copy; map and maintenance policy documented; SRAM path still passes. **Remaining:** real DDR controller (banks/refresh/QoS), CPU cache/coherent fabric, IOMMU over general buffers, gem5 memory-system evidence |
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
