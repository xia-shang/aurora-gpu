# Aurora GPU — Memory Model
Status: this document separates **current RTL** (what the Chisel in
`hw/src/main/scala/aurora/` actually does) from the **target** v1 memory
model. Most of the target now exists: Sv39 translation, the coalescer and
32-bit atomics are implemented; the rows below mark what is still target.
Memory-model changes are architecture changes, so they must pass the gem5 gate
before RTL (`docs/07-roadmap.md` §4, `docs/10-gem5.md`).

**Verification status:** this is a description of the bring-up model, not a
proof of it. RTL `MEMBAR` is a no-op, RTL atomics are 32-bit and the SoC
bridge's RMW is best-effort.  The AISA v2 scoped-memory *operations* are
implemented in the reference assembler/emulator and the gem5 interpreter, and
the G1.4 litmus corpus (`tests/litmus/`) runs there, but both models are
sequentially consistent: they do not model weak visibility or TSO, so fences
have no observable ordering.  The production memory model (weak
scoped acquire/release, all-width atomics, I/O-coherent L2, MMU/IOMMU) is G4
in [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan);
the litmus and full-system evidence required for it is in
[`14-verification-plan.md`](14-verification-plan.md) §3.2 and §5.

The AISA v2 ordering contract (`.cta`/`.gpu`/`.sys` scope inclusion,
acquire/release, scoped and all-width atomics, cache operators) is specified
in [`16-aisa-v2.md`](16-aisa-v2.md#5-addressing-and-memory-model).  The
scoped memory *instructions* are implemented in the reference emulator and
the gem5 interpreter (G1.4, [`16-aisa-v2.md`](16-aisa-v2.md) §9.6), but both
models are sequentially consistent; the weak visibility model, cache
operators and the RTL fences/atomics are **not implemented** and remain G4.

> **Production note.** This is the **bring-up v1** memory model. It is not the
> final production choice: I/O-coherent L2 with a non-coherent L1, ECC, and a
> shared GPU MMU + RISC-V IOMMU are G4 requirements in
> [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) §3 D5/D6. The
> "no host cache coherence / no ECC" target below describes v1, not a permanent
> restriction.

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
| L2 | `L2` in `L2.scala`, **instantiated in `AuroraTop`** between the merged CU/MMU/CP/MCU/rasterizer/ROP master stream and the external memory port. G4.2: shared 256 KiB, 64 B lines, **4-way set-associative** (`AuroraConfig.l2Ways`, 1/2/4; 1024 sets at 4-way), exact age-LRU, **4 MSHR fill entries** with merging and hit-under-miss, write-back, allocate-on-read, write-through on a store miss, flush/invalidate, and cycle/MSHR/eviction counters. `AuroraConfig.useL2=false` builds the pre-G4 bypass; `L2_CTL` toggles it at run time (`--l2 0/1`); `AURORA_L2_WAYS=1` builds the direct-mapped A/B model | G4.2 remainder: 16+ hashed slices/banks, ECC, sectored lines, zero/constant compression, memory controller with FR-FCFS/QoS |
| Coalescing | Conservative 32-lane coalescer in the SIMT global LSU: 4-byte-aligned lanes grouped by 64-byte line, line-mode L1D reads/stores, per-lane fallback (`AuroraConfig.coalesce`, `COALESCE_CTL`) | Full coalescer with same-word store ordering and >4-byte widths |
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
| 1 GiB leaf | Supported at level 2; `pte[27:10]` must be zero (misaligned superpage otherwise) |
| PTE | 64-bit with `V R W X U G A D RSW PPN[39:12]`, page-aligned root |
| `satp`-equivalent | `MMU_ROOT` (PA of level-2 table) + `MMU_MODE` |
| TLB | Per-CU 32 entries, 4-way, 8 sets, 4 KiB/2 MiB/1 GiB |
| Page-walk cache | Target: shared 64 entries keyed by `(root, VPN[2:1])`; current RTL: per-CU 8-entry cache |
| Shootdown | `MMU_FLUSH` (write-1-pulse) flushes the per-CU TLB/PWC; no remote shootdown |

The walker checks `V`, `R/W/X`, user/supervisor, and `A/D`; `W=1,R=0` is
reserved. Faults set `STATUS.fault` with ISA fault code 3. On a TLB miss the
warp stalls while other warps continue. `MMU_ENABLE=0` is the current bypass
mode.

## 3. Caches and coherence
v1 is a **single-GPU, single-device** coherence domain. There is no host cache
coherence: the driver uses uncached/write-combined mappings plus explicit
fences/cache maintenance.

The L1 stays **write-through, no write-allocate**; the integrated L2 is
**write-back** and is the GPU point of coherence for the devices behind it.
Because the Verilator host writes device memory out of band, `sim/main.cpp`
models an I/O-coherent writer: it flushes the L2 and then invalidates the
written lines around each host-side memory write. The RV32I SoC CPU has no
cache of its own but also bypasses the GPU L2, so ring publishers there must
use the same discipline (or append only into a fresh 64-byte line); see
[`cp-abi.md` §9.2](cp-abi.md#92-caveats). ECC and
the fabric-level coherent protocol are still G4.2/G4.3 work. Ordering
rules: a lane observes its own accesses in program order;
`MEMBAR.CTA` orders within a workgroup; `MEMBAR.GPU` is release/acquire at
device scope; `ATOM`/`ATOMS` are sequentially consistent at device scope and
`RED` matches them; a CP `FENCE` is an implicit `MEMBAR.GPU` before
`FENCE_ACK`; a command boundary and doorbell are CP ordering boundaries.

Current RTL: L1D is a direct-mapped 64-byte-line cache with 512-bit (64-byte)
transfers, write-through and no write-allocate: a store hit invalidates and
sends the strobed write to the memory port; a store miss goes straight to the
port. All device masters (CU L1 data/instruction, MMU page-walk ports, CP, MCU,
rasterizer and ROP) are merged into one round-robin arbiter and then the
shared `L2`; `io.mem2` is retained for interface compatibility but is tied off.
The L2 is one shared **256 KiB, 4-way set-associative** array of 64-byte lines
(1024 sets; `l2Ways=1/2/4` is a build-time choice). Replacement is exact
age-based LRU; invalid ways are preferred, and a way reserved by an in-flight
fill is never chosen as a second victim. A read miss chooses a victim (writing
back a dirty one first), allocates an MSHR entry and issues one line fill; a
write hit merges the request's byte strobes and leaves the line dirty; a store
miss is write-through without allocation. An atomic is an uncached RMW: a
matching dirty line is written back and invalidated before the RMW reaches the
backing store. The host-visible boundaries (grid completion, rasterizer done,
ROP done, CP fence) release only after the L2 has flushed its dirty lines, so
a host read of the backing store observes the architectural result.

The MSHR table has `AuroraConfig.l2MshrEntries` entries (default 4, max 8). A
request that misses a line already covered by an entry attaches to it instead
of issuing a second fill (merging), and a request that hits while a fill is
outstanding is serviced without waiting for that fill (hit-under-miss). Up to
`l2MshrEntries + 2` requests are accepted before their responses are returned;
responses echo the 4-bit request `id` and may be out of order. Every integrated
device master still holds at most one request in flight and the top-level
arbiter presents one at a time, so the integrated stream observes
single-outstanding behaviour; the wider window is exercised by the L2 unit
testbench (`tests/l2/`) and is there for a future pipelined arbiter. ECC,
slices/banks, sectors, MESI and a full host-coherent fabric are **not** built:
the ECC/bank counter registers are documented zero stubs.

**Store-strobe convention.** Two forms reach the L2. Line-mode writes
(coalescer 512-bit stores, rasterizer fragment lines) and the ROP/MCU/CP paths
send a line-aligned address with a 64-bit strobe positioned in the line. The
L1D per-lane word path and the rasterizer count word send the byte address and
a 4-bit strobe relative to that address. The L2 shifts the second form by
`addr[5:0]` bytes before merging into a cached line; write-through misses keep
the original address/strobe because the backing store applies them at the
unaligned address. The triangle test caught an unshifted merge: the fragment
shader's shaded-color word landed at line bytes 0..3 instead of word 6,
corrupting the fragment x/y that the ROP reads.

The LSU coalescer (§3.2) also sends *full-line* requests over this path: one
line read fills L1D once for a group of lanes, and one strobed 512-bit line
write replaces a group of word stores. L1D remains write-through/no
write-allocate; a line store that hits a dirty L2 line merges in place, and a
miss reaches the backing store. Line fills still transfer one 64-byte line.

### 3.1 Atomics (current RTL)

The RTL implements 32-bit atomics on two paths:

| Path | Instruction | Where the RMW happens |
|---|---|---|
| Global | `ATOM`, `RED` | backing memory behind the L1D and the shared `L2` (the L2 forwards the RMW; Verilator `sim/main.cpp`) |
| Shared | `ATOMS` | `SharedMem`'s single-outstanding port |

**Sideband encoding.** `AuroraMemReq` and `L1Req` carry
`atomic`, `atomicOp[2:0]`, `atomicSize[1:0]` (0=1B, 1=2B, 2=4B),
`atomicData[31:0]` (`rb`), `atomicCmp[31:0]` (CAS `rc`) and `atomicSigned`.
`SmemReq` carries the same fields. On an atomic request the memory port's
`write` is 0 and the backing store returns the *old* 32-bit word in
`resp.data[31:0]` (the rest of the 512-bit line is zero). When `useMmu=true`
the LSU sends `write=1` to the MMU for `ATOM`/`RED` because an RMW needs write
permission, even when a CAS ultimately fails.

**Cache behaviour.** L1D and the L2 treat atomics as uncached
read-modify-writes: the request bypasses the arrays, the matching line (if
present) is invalidated, and the response is forwarded to the LSU. If the
matching L2 line is dirty it is written back *before* the RMW reaches the
backing store, so the old value the atomic returns is current. This prevents a
later load from observing a stale line. The request path remains
single-outstanding, so atomics naturally serialise with all other traffic in
this design.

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

### 3.2 Lane coalescer (implemented)

The SIMT LSU has a conservative coalescer for **global 32-bit loads and
stores** (`AuroraConfig.coalesce`, default `true`). It is inline in the `sMem`
state machine (`SIMTCore.scala`) rather than a separate module: the machine
still walks the lanes in order, but for each lane not yet covered by a line
request it forms the set of remaining active lanes whose 4-byte addresses fall
in the same 64-byte line and issues one line request for that whole set.

**Grouping.** `memServed[l]` records the lanes a line request already covered
and is cleared when a memory instruction enters `sMem`. The member mask for
the current lane `c` is
`memExec(l) && !memServed(l) && addr(l)[39:6] == addr(c)[39:6]`, so the scan
visits only group leaders (the lowest remaining lane of each line) and no
group straddles two lines. A group uses line mode only when *all* of the
following hold:

- the instruction is a global load/store (not shared, constant or atomic), and
  `AuroraConfig.coalesce` is set and `COALESCE_CTL[0]` is 1;
- the access size is 4 bytes (`typ` = `U32`/`S32`, which also covers `F32`
  loads/stores);
- the group has at least two lanes (one lane keeps the original per-lane
  request: one-line requests would not reduce the count);
- every member address is 4-byte aligned (a single unaligned lane sends the
  whole group back to the serialised path; the RTL has no byte-masked word
  loads);
- for stores, no two members write the same word: a masked line write cannot
  express "later lane wins", so same-word store groups are serialised lane by
  lane (v1 limitation, see §6).

Everything else (atomics, shared/constant accesses, 1/2/8/16-byte accesses,
unaligned lanes, single-lane groups, same-word store groups) falls back to
exactly the pre-coalescer one-lane-per-request path.

**L1D line mode.** `L1Req` gains `line`, `lineData[511:0]` and `lineStrb[63:0]`;
`L1Resp` gains `line` and `lineData[511:0]`. A line read uses the 64-byte base
as its address, fills L1D once on a miss and returns the whole line; the LSU
hands every member lane the word at `addr[5:2]` and then applies the existing
zero/sign extension. A line store sends the full 512-bit data word plus 64-bit
byte strobes (one 4-byte strobe per member) in a single request; L1D
invalidates a matching line and forwards it to the memory port, which writes
the strobed line through to backing memory. Word mode is unchanged: 32-bit data
with a 4-bit strobe at the lane address.

**MMU.** A 64-byte line always lies inside one 4 KiB page, so a translated
group translates only its leader and reuses the leader's physical line base
for the whole group. Coalescing is therefore compatible with `useMmu` (the
`AuroraSoC` build), and no extra TLB lookups are needed per member.

**Diagnostics.** `COALESCE_CTL` (0x00d4) bit 0 enables the coalescer at
runtime; its reset value is `AuroraConfig.coalesce`, and `aurora_sim
--coalesce 0` drives it low to measure the serialised path on the same build.
`COALESCE_L1_REQ` (0x00d8) counts L1D data requests, `COALESCE_L1_LINE`
(0x00dc) counts the line-mode subset, and `COALESCE_L1_MEM` (0x01d4) counts the
L1D → memory requests they produced. All are free-running since reset and summed
over the CUs. The testbench additionally counts external memory-port requests
(`mem_req`/`mem_write` on its `coalesce:` summary line).

**Measured effect** (`python3 tests/run_coalesce_sim.py`, Verilator): for the
32-lane contiguous kernel (one 4-byte load and one 4-byte store per lane), L1D
data requests drop from 64 to 4 (2 line loads + 2 line stores) and data-path
memory transactions from 34 to 4; including instruction fetch the external
count drops 36 → 6. `vecadd` (two 32-lane loads plus one 32-lane store) drops
from 96 to 6 L1D requests and 38 → 8 external requests. The strided and
1/2-byte kernels report *identical* counts in both modes, so the fallback is
transaction-identical to the serialised path, and all seven kernels produce
byte-identical data.

**Limitations (v1).** Same-word store groups are serialised; only 4-byte
aligned accesses coalesce, while 8/16-byte accesses are word-split on the
serialised lane path (`LDG.64`/`LDG.128` are implemented, but not
line-coalesced); the LSU is still single-outstanding, so a group costs a full
L1 round trip; group masks are evaluated combinationally per lane; and
requests are never merged across instructions or warps.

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
| `0x1000_0000–0x1FFF_FFFF` | 256 MiB | host-visible system-memory aperture (UMA) |

The ring base is 64-byte aligned and a power-of-two size. Framebuffer base is
64-byte aligned; rows are `width × 4` bytes, 32-bit BGRA8, little-endian.

## 5. Alignment, endianness, access rules
- Instructions and `BRA` targets are 8-byte aligned; cache lines are 64 bytes.
- Global 1/2/4/8/16-byte accesses must be naturally aligned. The emulator
  raises `MISALIGNED_ACCESS`; the RTL checks 8/16-byte (wide) accesses at
  decode, while narrow sub-word accesses keep the permissive shift path.
- 64-bit values use an aligned even/odd register pair, low word in the even
  register and at the lower address.
- All memory, fetch, descriptors, and MMIO data are little-endian.
- RTL implements 64/128-bit `LDG`/`STG`/`LDS`/`STS` (including the dedicated
  `LDS.64`/`STS.64` opcodes) as naturally aligned 32-bit word transactions;
  see [`docs/01-isa.md`](01-isa.md) §6.

## 6. Current RTL gaps
`MEMBAR` is still a no-op; 8/16/64-bit atomics and SoC-scope atomicity are
phase 2; no `LDGSTS`, `LDL`/`STL`. The coalescer (§3.2) only groups 4-byte,
4-byte-aligned global accesses and serialises same-word store groups; 8/16-byte
accesses are word-split on the serialised lane path. There is still one
outstanding request per master (`MemArbiter`) with a single-outstanding
L1/memory path, so a coalesced group is not pipelined. Narrow sub-word
accesses have no misalignment checks: a misaligned 4-byte load truncates to
the containing word, and the per-lane byte/halfword store path double-applies
the sub-word byte offset (it writes at `addr + addr[1:0]`); both are
pre-existing RTL behaviour that the coalescer deliberately leaves untouched in
its fallback. Wide (8/16-byte) accesses *are* checked and fault at decode.

See [`docs/02-architecture.md`](02-architecture.md) for the block diagram and
[`docs/06-verification.md`](06-verification.md) for the tests.
