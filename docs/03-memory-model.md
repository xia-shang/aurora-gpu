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
| Atomics / fences | 32-bit `ATOM`/`RED` (global) and `ATOMS` (shared) implemented in the standalone Verilator system; SoC/AXI is best-effort RMW; 8/16/64-bit widths fault; `MEMBAR` is a no-op | Device-scope SC atomics for all widths; real fences |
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

### 3.1 Atomics (current RTL)

The RTL implements 32-bit atomics on two paths:

| Path | Instruction | Where the RMW happens |
|---|---|---|
| Global | `ATOM`, `RED` | backing memory behind L1D/L2 (Verilator `sim/main.cpp`) |
| Shared | `ATOMS` | `SharedMem`'s single-outstanding port |

**Sideband encoding.** `AuroraMemReq` and `L1Req` carry
`atomic`, `atomicOp[2:0]`, `atomicSize[1:0]` (0=1B, 1=2B, 2=4B),
`atomicData[31:0]` (`rb`), `atomicCmp[31:0]` (CAS `rc`) and `atomicSigned`.
`SmemReq` carries the same fields. On an atomic request the memory port's
`write` is 0 and the backing store returns the *old* 32-bit word in
`resp.data[31:0]` (the rest of the 512-bit line is zero). When `useMmu=true`
the LSU sends `write=1` to the MMU for `ATOM`/`RED` because an RMW needs write
permission, even when a CAS ultimately fails.

**Cache behaviour.** L1D and L2 treat atomics as uncached read-modify-writes:
the request bypasses the arrays, the matching line (if present) is invalidated,
and the response is forwarded to the LSU. This prevents a later load from
observing a stale line. The L1D/L2 request path remains single-outstanding,
so atomics naturally serialise with all other traffic in this design.

**Ordering.** The standalone Verilator memory model executes each lane's RMW
in order at the memory port, so 32 lanes issuing `ATOM.ADD` to one address see
old values 0..31 in lane order. `ATOMS` is serialised by the shared-memory
port. `MEMBAR` remains a no-op (the model is sequentially consistent).

**Limitations.** The SoC `Axi4Master` has no AXI5 atomic channel; it emulates
the RMW with an AXI read burst followed by a one-word-strobed write burst.
That is correct for a single master but is **not** atomic across the two GPU
bridges or the CPU, so `ATOMS`/`ATOM` are officially standalone-system scope
until a memory-side atomic unit (or AXI5 atomics) lands (phase 2). The AXI
bridge also assumes 4-byte atomics.

### 3.2 Coalescer (phase 2 design)

The current LSU serialises active lanes, one word per L1D request. A
conservative coalescer can be added without changing the cache:

1. In `sExec`, compute `line(l) = memAddr(l) >> 6` for every active lane and
   group lanes by line id with a priority encoder (leader = lowest active
   lane per group).
2. Loads: issue one 64-byte `L1Req` per group (new `line` flag), let L1D fill
   the line once, then extract each lane's word from the returned line and
   apply the existing 1/2-byte zero/sign-extension before write-back.
3. Stores: build a 64-byte data/strb word from the group's lanes (byte strobes
   already exist in `AuroraMemReq`) and issue one strobed write per line.
4. Keep the current per-lane path as the fallback for a group with one lane,
   for atomics (RMW ordering), for constant/shared accesses, and for lanes
   whose addresses are not in the same 4 KiB page when translation is enabled.
5. Expose an L1-request counter in the debug window; the test asserts fewer
   L1 requests and bit-identical results versus the serialised path.

This was not implemented in this revision: the atomics path is the priority
and a partial coalescer risks the verified serialised ordering.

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
`MEMBAR` is still a no-op; 8/16/64-bit atomics and SoC-scope atomicity are
phase 2; no `LDGSTS`, `LDL`/`STL`; no coalescer (32-lane load = 32 serialized
L1 transactions); one outstanding request per master (`MemArbiter`),
single-outstanding L1/L2; no misalignment checks.

See [`docs/02-architecture.md`](02-architecture.md) for the block diagram and
[`docs/06-verification.md`](06-verification.md) for the tests.
