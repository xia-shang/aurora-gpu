# Aurora GPU — Memory Model
Status: this document separates **current RTL** (what the Chisel in
`hw/src/main/scala/aurora/` actually does) from the **target** v1 memory
model. The target does not exist today.

> Note: an Sv39-compatible MMU/TLB/page walker lives in
> `hw/src/main/scala/aurora/MMU.scala`, is verified by `tests/mmu/` (Verilator
> + a Python reference model), and is now integrated on the SIMT global data
> path whenever `AuroraConfig.useMmu=true` (the RV32I SoC build). Global
> `LDG`/`STG` are translated before the L1D request; shared (`LDS`/`STS`) and
> constant (`LDC`) accesses and instruction fetch stay physical. See
> `docs/mmu-integration.md` for the page-table ABI, the CSR window and the
> remaining phase-2 items.

## 1. Status
| Area | Current RTL (this revision) | Target |
|---|---|---|
| Translation | Sv39 on global LSU accesses when `useMmu=true`; I-fetch/shared/constant physical | 48-bit VA container, 40-bit PA |
| MMU / TLB | Per-CU 32-entry TLB + 8-entry page-walk cache + walker on a separate CU master | Per-CU TLB + shared page-walk cache + walker |
| MMU bypass | `MMU_ENABLE=0` gives `PA = VA[39:0]`; `useMmu=false` builds no MMU | `MMU_ENABLE=0` plus per-dispatch bypass |
| L1D | Direct-mapped 16 KiB, 64 B lines, 512-bit port, write-through, no write-allocate | Same, plus MMU/coalescer |
| L2 | One shared direct-mapped 256 KiB cache, 64 B lines, write-through stores | Sliced/banked L2, ECC, write-through, device-scope coherence |
| Coalescing | None; one lane per L1 transaction | 32-lane coalescer |
| Atomics / fences | Atomics fault; `MEMBAR` is a no-op | Device-scope SC atomics; real fences |
| Host coherence | None | None in v1; explicit fences only |

## 2. Address spaces
AISA addresses in register pairs are 64-bit containers. Aurora defines a
**48-bit VA container** and a **40-bit PA**; `AuroraMemPort` is
`addrBits = 40` (`Config.scala`). MMIO is a separate BAR space.

The page table is Sv39-style: 512-entry tables, 8-byte PTEs, 9+9+9+12 = 39
translated bits. That is narrower than the 48-bit container, so:

- `VA[47:39]` must replicate `VA[38]` (canonical), and bits `63:48` must do the
  same when a full 64-bit pointer is used; otherwise page fault;
- a future 4-level (`9+9+9+9+12`) format is the route to full 48-bit
  translation and is **not** in v1.

This resolves the shorthand "48-bit VA, three levels": the pointer container
is 48 bits; v1 translates 39.

### 2.1 Page tables and TLB
| Property | v1 value |
|---|---|
| Pages | 4 KiB leaf at level 0; 2 MiB leaf at level 1 |
| 1 GiB leaf | Reserved; walker faults |
| PTE | 64-bit with `V R W X U G A D RSW PPN[39:12]`, page-aligned root |
| `satp`-equivalent | `MMU_ROOT` (PA of level-2 table) + `MMU_MODE` |
| TLB | Per-CU 32 entries, 4-way, 8 sets, 4 KiB and 2 MiB |
| Page-walk cache | Shared 64 entries keyed by `(root, VPN[2:1])` |
| Shootdown | `CCTL` TLB-invalidate selector + fence sequence; no remote shootdown |

The walker checks `V`, `R/W/X`, user/supervisor, and `A/D`; `W=1,R=0` is
reserved. Faults set `STATUS.fault` with ISA fault code 3. On a TLB miss the
warp stalls while other warps continue. `MMU_ENABLE=0` is the current bypass
mode.

## 3. Caches and coherence
v1 is a **single-GPU, single-device** coherence domain. There is no host cache
coherence: the driver uses uncached/write-combined mappings plus explicit
fences, or copies through DMA.

The target v1 keeps **write-through L1 and L2** (no dirty lines, no writeback
traffic to reason about); a write-back L2 is a later optimization. Ordering
rules: a lane observes its own accesses in program order;
`MEMBAR.CTA` orders within a workgroup; `MEMBAR.GPU` is release/acquire at
device scope; `ATOM`/`ATOMS` are sequentially consistent at device scope and
`RED` matches them; a CP `FENCE` is an implicit `MEMBAR.GPU` before
`FENCE_ACK`; a command boundary and doorbell are CP ordering boundaries.

Current RTL: L1D and L2 are direct-mapped 64-byte lines with 512-bit (64-byte)
transfers. L1D is write-through, no write-allocate: a store hit invalidates and
sends the strobed write to L2; a store miss goes straight to L2. L2 is a single
shared cache (not the two slices in `docs/02-architecture.md`), also
write-through on stores and allocate-on-read. No dirty writeback, ECC, MESI,
snooping, or host coherence.

## 4. Memory map
Bring-up/test layout (flat, physical; the Verilator TB supplies 256 MiB):

| Range | Use |
|---|---|
| `0x0000_0000` | `.text` (assembler default code base) |
| `0x0000_1000` | `.data` (assembler default data base) |
| `0x0000_2000` | sample-program output area |

Target driver map (40-bit physical, v1 sizes):

| Range | Size | Use |
|---|---|---|
| `0x0000_0000–0x00FF_FFFF` | 16 MiB | code / constant banks |
| `0x0100_0000–0x01FF_FFFF` | 16 MiB | command ring + CP scratch |
| `0x0200_0000–0x02FF_FFFF` | 16 MiB | framebuffer (256×256×4 default) |
| `0x0300_0000–0x0FFF_FFFF` | 208 MiB | buffers, images, heap |
| `0x1000_0000–0x1FFF_FFFF` | 256 MiB | host-visible/DMA aperture |

The ring base is 64-byte aligned and a power-of-two size. Framebuffer base is
64-byte aligned; rows are `width × 4` bytes, 32-bit BGRA8, little-endian.

## 5. Alignment, endianness, access rules
- Instructions and `BRA` targets are 8-byte aligned; cache lines are 64 bytes.
- Global 1/2/4/8/16-byte accesses must be naturally aligned (the emulator
  raises `MISALIGNED_ACCESS`; RTL does not yet check).
- 64-bit values use an aligned even/odd register pair, low word in the even
  register and at the lower address.
- All memory, fetch, descriptors, and MMIO data are little-endian.
- RTL lacks 64/128-bit global accesses; they fault. Target enables `LDG.64`,
  `LDG.128`, `STG.64`, `STG.128`.

## 6. Current RTL gaps
No MMU/TLB/walker/`MEMBAR`; no atomics, `LDGSTS`, `LDL`/`STL`; no coalescer
(32-lane load = 32 serialized L1 transactions); one outstanding request per
master (`MemArbiter`), single-outstanding L1/L2; no misalignment or permission
checks.

See [`docs/02-architecture.md`](02-architecture.md) for the block diagram and
[`docs/06-verification.md`](06-verification.md) for the tests.
