# Aurora GPU — Host Integration
Status: **entirely planned**. There is no PCIe endpoint, AXI bridge, MSI,
Linux driver, device tree, ACPI table, or XiangShan integration in the tree.
This document defines the M6 target and the contracts the RTL and driver must
meet; the current top is exercised only through the Verilator `HostBus`.

> **M6 direction change.** The current milestone instead builds a local
> RV32I + GPU SoC (`AuroraSoC`) with AXI4-Lite MMIO and AXI4 memory bridges;
> see [`docs/soc.md`](soc.md). This document is retained as the target for a
> future PCIe/XiangShan endpoint and is not part of the current deliverable.

## 1. Status
| Layer | Current | Target |
|---|---|---|
| Host link | None | PCIe Gen4 ×8 endpoint |
| BARs | None | BAR0 64 KiB CSRs, BAR1 256 MiB aperture |
| DMA | None | Bus-master, 64-bit, descriptor ring |
| Interrupts | Level `irq` pin in simulation | MSI-X, four vectors |
| SoC bus | Direct `HostBus`/`AuroraMemPort` | AXI4-Lite CSR + AXI4 master |
| Linux | None | DRM/KMS skeleton, GEM-like BOs, fences |
| Firmware | None | Device tree and ACPI bindings |
| XiangShan | None | RV64 PCIe RC, IOMMU, IMSIC routing |

## 2. Block diagram
```
+---------------------------+          PCIe Gen4 x8          +-----------------------------+
| XiangShan RV64 host       |<------------------------------->| Aurora PCIe endpoint       |
|  CPUs  DDR  IOMMU  IMSIC  |          root complex           |  BAR0 64 KiB  BAR1 256 MiB |
+---------------------------+                                 |  DMA engine   MSI-X        |
                                                              +--------------+--------------+
                                                                             |
                                                     +-----------------------+---------------------+
                                                     | AXI4-Lite 32-bit CSR  | AXI4 512-bit master |
                                                     +-----------------------+---------------------+
                                                                             |
                                                              +--------------v--------------+
                                                              | AuroraTop                   |
                                                              |  CP / DrawEngine / CUs / L2 |
                                                              +-----------------------------+
```

`AuroraTop` currently exposes `HostBus` (32-bit register bus) and
`AuroraMemPort` (40-bit address, 512-bit data, one outstanding request). The
bridges wrap those; the CP/ring and DMA engine do not exist yet.

## 3. PCIe endpoint
- Device ID and class code are assigned at M6; BAR0 is a 64 KiB non-prefetchable
  MMIO window, BAR1 a 256 MiB prefetchable aperture for BOs.
- Bus-master DMA uses 64-bit addresses and a 32-byte descriptor:
  `{ u64 src; u64 dst; u64 len; u32 flags; u32 next; }`, where `flags` selects
  host→device/device→host and completion IRQ, and `next` links a ring.
- MSI-X vectors: 0 = workgroup/grid done, 1 = fault, 2 = fence complete, 3 =
  CP/ring event. `IRQ_MASK` gates each source; a masked source stays pending in
  `IRQ_STATUS`.
- A DMA transfer is coherent only at explicit command boundaries. The host must
  not mutate a buffer while a command referencing it is in flight.

## 4. AXI4-Lite / AXI4 bridge
- AXI4-Lite slave: 32-bit data, 16-bit address within BAR0, one outstanding
  read and write, maps 1:1 onto `HostBus` (`valid/write/addr/wdata/rdata/ready`).
- AXI4 master: 512-bit data, 40-bit address, INCR bursts, write strobes,
  4-bit IDs to distinguish L1I, L1D, and walker traffic. The bridge must
  convert the single-outstanding `AuroraMemPort` into AXI transactions without
  reordering same-ID requests.
- One clock domain in v1. If the PCIe/AXI clock differs, a simple asynchronous
  bridge with a synchronous handshake is required; no cache-coherent AXI
  connection is assumed.

## 5. Linux DRM/KMS skeleton
Target modules: `aurora_pci.c` (probe/remove, BAR mapping, MSI-X),
`aurora_drm.c` (DRM device, file ops), `aurora_gem.c` (BO create/mmap/dma-buf),
`aurora_fence.c` (`dma_fence` over `FENCE_SEQ`/`FENCE_ACK`), `aurora_ioctl.c`.

| ioctl | Purpose |
|---|---|
| `AURORA_IOCTL_GET_PARAM` | MAGIC/VERSION, memory size, CU count, IRQ |
| `AURORA_IOCTL_GEM_CREATE` | size/alignment/flags → GEM handle + mmap offset |
| `AURORA_IOCTL_GEM_MMAP` | map a BO (uncached or write-combined) |
| `AURORA_IOCTL_SUBMIT` | BO handles + command-buffer bytes + fence out |
| `AURORA_IOCTL_WAIT_FENCE` | wait for a 64-bit sequence with timeout |
| `AURORA_IOCTL_RESET` | GPU reset, bumps the fence epoch |
| `AURORA_IOCTL_GET_TIMESTAMP` | 64-bit device timestamp |

A GEM-like BO is a `drm_gem_object` with a scatter-gather table or physically
contiguous allocation, a device address, and optional dma-buf export. Fences
wrap the CP sequence and complete from the MSI handler. DRM/KMS modesetting is
out of scope for the first skeleton: there is no display controller in v1, so
only the render node and dumb/linear buffers are exposed initially.

## 6. Device tree and ACPI
Device tree (target):

```dts
gpu@40000000 {
    compatible = "aurora,gpu-v1";
    reg = <0x0 0x40000000 0x0 0x00010000>,   /* BAR0 CSRs */
          <0x0 0x80000000 0x0 0x10000000>;   /* BAR1 aperture */
    reg-names = "csr", "vram";
    interrupts = <0 32 4>, <0 33 4>, <0 34 4>, <0 35 4>;
    interrupt-names = "done", "fault", "fence", "ring";
    dma-ranges = <0x0 0x0 0x0 0x0 0x100000000>;
    iommus = <&iommu 0x10>;
};
```

ACPI uses HID `AUR0001`, `_CRS` for the two BARs and interrupts, and `_DSD`
for the same names. Firmware must describe the IOMMU stream ID; without it the
driver falls back to identity-mapped, pinned DMA.

## 7. XiangShan integration
- **Host:** RV64 application cores, PCIe root complex, DDR, PLIC/IMSIC, IOMMU.
- **No host cache coherence in v1.** BAR1 must be mapped write-combined or
  uncached. The driver flushes CPU caches around submissions, and the GPU
  issues `MEMBAR.GPU` at command boundaries. Shared buffers are pinned and
  owned by one side at a time.
- **Translation:** a GPU VA is translated by the GPU page tables
  (`docs/03-memory-model.md`) to a GPU physical address; the IOMMU translates
  that to a host physical address. Without an IOMMU, the driver programs
  identity mappings and pins all BOs.
- **Interrupt routing:** MSI-X messages target the IMSIC; the driver requests
  one Linux IRQ per vector. Shared/legacy INTx is a fallback only.
- **Address width:** XiangShan's physical address map must reserve the BAR1
  aperture and the DMA window; 64-bit DMA masks are required.

## 8. Phased plan
| Phase | Deliverable | Exit |
|---|---|---|
| P0 | Verilator host model: AXI4-Lite shim over `HostBus`, DMA model | CPU writes/reads BAR0 and moves a buffer via DMA |
| P1 | FPGA PCIe endpoint with BAR0/BAR1 and MSI | Linux enumerates the device and runs a DMA test |
| P2 | XiangShan root complex + IOMMU + IMSIC | GPU enumerated, MSI delivered, translation verified |
| P3 | DRM/KMS skeleton with GEM/fences and `libaurora` | Headless compute and triangle through the driver |
| P4 | Upstreaming and hardening | Reset/error recovery, hotplug, CI on real hardware |

Each phase reuses the same command ABI and fence sequence, so the Verilator
backend, FPGA, and XiangShan paths differ only in the transport.

See [`docs/04-driver-api.md`](04-driver-api.md) for the userspace contract and
[`docs/07-roadmap.md`](07-roadmap.md) for M6 dependencies.
