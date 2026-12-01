# Aurora Command Processor ABI

Status: **implemented RTL, unit-tested with Verilator**. This document is
normative for `CommandProcessor`, `DrawEngine`, the command ring and the
descriptors. `AuroraTop` does not instantiate the CP yet; the integration
points are listed in §9.

Files:

- `hw/src/main/scala/aurora/CommandProcessor.scala` — ring, command decode,
  descriptors, fences, IRQ, timestamp, watchdog, memory master.
- `hw/src/main/scala/aurora/DrawEngine.scala` — DISPATCH and VS→raster→FS
  sequencing.
- `hw/src/main/scala/aurora/CommandProcessorGen.scala` — elaboration to
  `CommandProcessor.sv`.
- `tests/cp/cp_tb.cpp` — Verilator bench with a 64 KiB memory model, a fake
  launch/CU backend and a fake rasterizer.

The CP assumes **physical device addresses**. There is no MMU/TLB in this
block; a future IOMMU/page-table front end must translate before the memory
master or be placed in front of it.

## 1. Top-level interfaces

`CommandProcessor` has one clock and one synchronous active-high reset, plus
the following ports.

### 1.1 Host-visible configuration and status

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `ringBase` | in | `addrBits` (40) | Byte address of the ring; must be 64-byte aligned |
| `ringSize` | in | 32 | Ring size in bytes; power of two, at least 64 |
| `ringTail` | in | 32 | Doorbell / producer byte offset; 16-byte aligned, free-running |
| `ringHead` | out | 32 | Consumer byte offset written back by the CP; free-running |
| `enable` | in | 1 | Gate for starting new commands; in-flight commands finish |
| `fenceSeq` | in | 64 | Host fence sequence; sampled into `fenceAck` on DRAW and on `flags.fence-after` |
| `fenceAck` | out | 64 | Monotonic completed-fence sequence |
| `irq` | out | 1 | `(irqStatus & irqMask) != 0` |
| `irqStatus` | out | 4 | Sticky IRQ status, see §7 |
| `irqMask` | in | 4 | Per-bit IRQ mask |
| `irqClear` | in | 1 | Clear `irqStatus` (one-cycle pulse or level) |
| `busy` | out | 1 | The CP is executing a command (not idle or faulted) |
| `fault` | out | 1 | Sticky fault; processing is halted |
| `faultCode` | out | 8 | Fault code, see §7 |
| `clearFault` | in | 1 | Clear `fault`/`faultCode` and return to idle at the same head |
| `clockCount` | in | 64 | Timestamp source for the `TIMESTAMP` command |
| `scratch` | out | 8 × 32 | Debug registers writable by `WRITE_REG` |

There is intentionally **no AXI/MMIO bus** here. An integrator maps these
ports onto its existing 32-bit host register file (or a simple
`write/addr/wdata/rdata` CSR interface) and exposes `irq` to the interrupt
controller. `fenceSeq`/`fenceAck` are 64-bit because the command payload is
64-bit; a 32-bit CSR file can use two adjacent registers and must zero-extend
the upper half.

### 1.2 Memory master

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `mem.req.valid` | out | 1 | One 64-byte line request |
| `mem.req.bits.write` | out | 1 | 1 = write, 0 = read |
| `mem.req.bits.addr` | out | 40 | Byte address (line-aligned for reads) |
| `mem.req.bits.data` | out | 512 | Write data, low byte at `addr` |
| `mem.req.bits.strb` | out | 64 | Byte strobes, `strb[i]` applies to `addr+i` |
| `mem.req.bits.id` | out | 4 | Always 0 |
| `mem.resp.valid` | in | 1 | Response for the outstanding request |
| `mem.resp.bits.data` | in | 512 | 64-byte line |
| `mem.resp.bits.id` | in | 4 | Ignored |
| `mem.resp.ready` | out | 1 | Always 1 |

Exactly one request is outstanding at a time. Header and descriptor reads use
64-byte aligned lines; a descriptor is consumed in 32-byte granules (the low or
high half of the line depending on address bit 5). `TIMESTAMP` writes 8 bytes
with a byte strobe, and requires an 8-byte aligned address whose 8 bytes stay
inside one 64-byte line.

### 1.3 Kernel-launch master

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `launch.valid` | out | 1 | A workgroup launch is offered |
| `launch.bits` | out | — | `KernelLaunch`: `codeAddr[32]`, `constAddr[40]`, `wgId[32]`, `gridDim[16]`, `blockDim[10]`, `entryPc[32]` |
| `launch.ready` | in | 1 | Scheduler accepted the launch |
| `wgDone.valid` | in | 1 | A workgroup completed |
| `wgDone.bits.wgId` | in | 32 | Must match the workgroup the engine launched |
| `wgDone.bits.fault` | in | 1 | Workgroup faulted |
| `wgDone.bits.faultCode` | in | 8 | AISA fault code 1–7 |
| `wgDone.ready` | out | 1 | Engine is waiting for a completion |

The CP uses this interface for DISPATCH workgroups, the VS grid and the FS
grid. It launches **one workgroup at a time**: the next launch is issued only
after the previous `WgDone` is accepted. A scheduler that can overlap
workgroups can queue launches outside the CP, but the CP itself is
single-outstanding.

`wgId` is the linear workgroup index within the current grid, starting at 0.
For the VS stage the existing SIMT core derives `VERTEXID` as
`wgId * blockDim + warp * 32 + lane`, so a VS grid of
`ceil(vertex_count / blockDim)` workgroups covers the vertex range.

### 1.4 Rasterizer control

`raster` is a `RasterCtl` bundle with the `RasterizerIO` field set, excluding
the rasterizer's own memory port:

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `raster.start` | out | 1 | One-cycle start pulse (only when `busy` is low) |
| `raster.vertexBase` | out | 40 | Vertex output buffer base, 64-byte aligned |
| `raster.triCount` | out | 32 | Number of triangles |
| `raster.fragBase` | out | 40 | Fragment buffer base, 64-byte aligned |
| `raster.countAddr` | out | 40 | Address for the final fragment-count store, 4-byte aligned |
| `raster.widthIn` | out | 16 | Viewport width, 1–4096 (`RasterizerIO` hardware name `width`) |
| `raster.heightIn` | out | 16 | Viewport height, 1–4096 (hardware name `height`) |
| `raster.busy` | in | 1 | Rasterizer busy |
| `raster.done` | in | 1 | One-cycle completion pulse |
| `raster.fragCount` | in | 32 | Final covered-fragment count |
| `raster.fault` | in | 8 | 0 none, 1 fragment cap, 2 bad config |

The rasterizer keeps its own `AuroraMemPort`; the CP only drives control and
observes `fragCount`. The CP does **not** read `countAddr` back from memory;
the fragment count used for the FS grid is the live `fragCount` port value at
`done`. `fb_base` and `depth_base` are parsed and validated by the DRAW
descriptor but are not consumed until a ROP/depth block is integrated.

## 2. Ring format

Commands are 16-byte headers in device memory:

```c
struct AuroraCmd {           /* 16 bytes, 16-byte aligned */
    uint32_t opcode;
    uint16_t flags;          /* bit0: fence-after, bit1: irq-on-complete */
    uint16_t size;           /* descriptor bytes for DISPATCH/DRAW, else 0 */
    uint64_t payload;        /* descriptor address or inline value */
};
```

Ring rules:

- `ringBase` is 64-byte aligned; `ringSize` is a power of two and at least 64.
- `ringHead` and `ringTail` are free-running 32-bit **byte offsets**. Only the
  low `log2(ringSize)` bits index into the ring.
- Both pointers are 16-byte aligned. Each command advances the head by 16
  bytes after retirement.
- A command header is read from the 64-byte line containing it; 16-byte
  alignment guarantees that a header never crosses a 64-byte line.
- The host writes `RING_TAIL` to submit; the doorbell is the `head != tail`
  condition. The CP writes `ringHead` back only after successful retirement.
- The host must not overwrite ring entries between `head` and `tail`.
  `(tail - head) > ringSize` is treated as an overrun and faults (`0x42`).
- Descriptors are **not** inline. `payload` is the device address of a
  descriptor; `size` is its byte length. Descriptor addresses are 32-byte
  aligned.
- On a fault the head is not advanced; the same command is retried after
  `clearFault`.

## 3. Commands

| Opcode | Name | `size` | `payload` / action |
|---|---|---|---|
| 0 | `NOP` | 0 | Ignored; retire |
| 1 | `DISPATCH` | 64 | Address of `aurora_dispatch_desc`; launch a compute grid |
| 2 | `DRAW` | 128 | Address of `aurora_draw_desc`; run VS → raster → FS |
| 3 | `COPY` | — | Reserved; faults with `0x40` (not implemented) |
| 4 | `FILL` | — | Reserved; faults with `0x40` (not implemented) |
| 5 | `FENCE` | 0 | Inline 64-bit sequence; set `fenceAck = max(ack, seq)` |
| 6 | `WAIT` | 0 | Inline 64-bit sequence; stall until `fenceAck >= seq` |
| 7 | `TIMESTAMP` | 0 | 64-bit device address; store `clockCount` there |
| 8 | `WRITE_REG` | 0 | `(offset << 32) | value`; write `scratch[offset]` if `offset < 8` |
| other | — | — | Fault `0x40` |

`flags` bit 0 (`fence-after`) makes any command retire by setting
`fenceAck = max(fenceAck, fenceSeq)` and raising the fence IRQ. Bit 1
(`irq-on-complete`) sets the done IRQ on retirement. `DRAW` always fences at
the end in addition to these flags.

Strict size checking is deliberate: a mismatch faults instead of guessing.

## 4. DISPATCH descriptor (64 bytes)

Little-endian; all addresses are device physical addresses.

| Offset | Size | Field | Notes |
|---|---|---|---|
| `0x00` | 8 | `code_addr` | Low 32 bits used; upper 32 bits must be 0 |
| `0x08` | 4 | `code_size` | Informational; not consumed by the CP |
| `0x0c` | 4 | `entry_pc` | Entry byte offset; passed through |
| `0x10` | 8 | `const_addr` | 40-bit constant-bank base |
| `0x18` | 4 | `const_size` | Informational |
| `0x1c` | 4 | `smem_bytes` | Informational (CU launch today does not take it) |
| `0x20` | 4 | `grid[0]` (x) | Workgroups in x |
| `0x24` | 4 | `grid[1]` (y) | Workgroups in y |
| `0x28` | 4 | `grid[2]` (z) | Workgroups in z |
| `0x2c` | 4 | `block[0]` (x) | Threads per workgroup in x |
| `0x30` | 4 | `block[1]` (y) | Threads per workgroup in y |
| `0x34` | 4 | `block[2]` (z) | Threads per workgroup in z |
| `0x38` | 4 | `num_gprs` | Informational |
| `0x3c` | 4 | `flags` | Reserved; ignored |

Validation:

- total workgroups `grid[0]*grid[1]*grid[2]` is in `1..65535` (the
  `KernelLaunch.gridDim` port is 16 bits); the linear `wgId` runs 0..N-1,
- total threads per workgroup `block[0]*block[1]*block[2]` is in `1..128`
  (`blockDim` is 10 bits),
- `code_addr < 2^32` and `const_addr < 2^addrBits`.

`code_size`, `const_size`, `smem_bytes`, `num_gprs` and `flags` are part of the
64-byte ABI for the driver but are not yet used by the launch port.

## 5. DRAW descriptor (128 bytes)

| Offset | Size | Field | Notes |
|---|---|---|---|
| `0x00` | 8 | `vs_code_addr` | VS code address; low 32 bits, upper must be 0 |
| `0x08` | 8 | `vs_const_addr` | VS constant-bank base |
| `0x10` | 4 | `vs_grid[0]` (x) | VS workgroups |
| `0x14` | 4 | `vs_grid[1]` (y) | |
| `0x18` | 4 | `vs_grid[2]` (z) | |
| `0x1c` | 4 | `vs_block[0]` (x) | VS threads per workgroup |
| `0x20` | 4 | `vs_block[1]` (y) | |
| `0x24` | 4 | `vs_block[2]` (z) | |
| `0x28` | 4 | `vertex_count` | Informational; VS grid is explicit |
| `0x2c` | 4 | `tri_count` | Triangles passed to the rasterizer |
| `0x30` | 8 | `vertex_base` | Vertex buffer, 64-byte aligned |
| `0x38` | 8 | `frag_base` | Fragment buffer, 64-byte aligned |
| `0x40` | 8 | `fb_base` | Framebuffer base; validated, reserved for ROP |
| `0x48` | 8 | `depth_base` | Depth base; validated, reserved for ROP |
| `0x50` | 8 | `count_addr` | Fragment-count store address, 4-byte aligned |
| `0x58` | 8 | `fs_code_addr` | FS code address; low 32 bits, upper must be 0 |
| `0x60` | 8 | `fs_const_addr` | FS constant-bank base |
| `0x68` | 4 | `fs_entry_pc` | FS entry byte offset |
| `0x6c` | 4 | `flags` | Reserved; ignored in v1 |
| `0x70` | 4 | `viewport_width` | 1–4096 |
| `0x74` | 4 | `viewport_height` | 1–4096 |
| `0x78` | 8 | `reserved` | Must be ignored; future extension |

Validation:

- `vs_grid` total in `1..65535`; `vs_block` total in `1..128`;
- `vs_code_addr`/`fs_code_addr` fit in 32 bits, all other addresses fit in
  `addrBits`;
- `vertex_base` and `frag_base` are 64-byte aligned; `count_addr` is 4-byte
  aligned;
- viewport dimensions are in `1..4096`;
- descriptor address is 32-byte aligned and the header `size` is exactly 128.

The VS entry PC is fixed at 0; there is no VS entry field. The fragment shader
workgroup size is fixed at **32** threads, matching the AISA warp size. The FS
grid size is derived at runtime as `ceil(frag_count / 32)`.

## 6. Execution sequences

### 6.1 DISPATCH

1. Fetch the 64-byte descriptor.
2. Launch workgroups `n = 0 .. total_grid-1` sequentially. Each launch carries
   `gridDim = total_grid`, `blockDim = total_block`, and `wgId = n`.
3. Wait for each matching `WgDone`; propagate a CU fault immediately.
4. Retire: apply `flags`, advance `ringHead`.

### 6.2 DRAW

1. Fetch the 128-byte descriptor.
2. Launch the VS grid (`vs_grid` total workgroups, `vs_block` total threads)
   sequentially; wait for each `WgDone`.
3. Pulse `raster.start` with the descriptor's
   `vertexBase/triCount/fragBase/countAddr/width/height`; wait for
   `raster.done`.
4. If `raster.fault != 0`, fault with `0x45`.
5. Compute `fs_workgroups = ceil(raster.fragCount / 32)` and launch that many
   FS workgroups with `blockDim = 32`, the descriptor's FS code/const and
   `fs_entry_pc`; wait for each `WgDone`. If `fragCount == 0`, skip the FS
   launch.
6. Fence: `fenceAck = max(fenceAck, fenceSeq)`, set `IRQ_STATUS.fence`, then
   retire and advance `ringHead`.

The whole sequence is a single command: the host no longer writes separate
launch/raster/FS register sets.

### 6.3 FENCE and WAIT

`FENCE seq` sets `fenceAck = max(fenceAck, seq)` and sets the fence IRQ. It
retires immediately because all preceding commands are synchronous.

`WAIT seq` stalls until `fenceAck >= seq`. Because a single CP owns the only
producer of `fenceAck`, a WAIT for a future sequence would otherwise deadlock;
the watchdog therefore faults it with `0x44` after `timeoutCycles`. WAIT is
useful for checking that an earlier fence has completed, or for a future
multi-ring integration that supplies the acknowledgement from another queue.

### 6.4 TIMESTAMP and WRITE_REG

`TIMESTAMP addr` writes the 64-bit `clockCount` input to `addr` as two
little-endian words. `addr` must be 8-byte aligned and the write must stay
within one 64-byte line. The CP waits for the memory write response before
retiring.

`WRITE_REG (offset << 32) | value` writes `value` to `scratch[offset]` when
`offset < 8`, then retires. Other offsets are ignored. This is a debug command,
not a general CSR write path; it cannot corrupt the CP configuration.

## 7. Fences, interrupts and faults

`fenceAck` is monotonic; it never decreases.

`IRQ_STATUS` bits:

| Bit | Name | Set by |
|---|---|---|
| 0 | done | Command `flags.bit1`, on retirement |
| 1 | fault | Any latched fault |
| 2 | fence | `FENCE`, `DRAW` completion, or `flags.bit0` |
| 3 | reserved | 0 |

`irq = (irqStatus & irqMask) != 0`. `irqClear` clears the sticky status bits;
it does not clear `fault` or the head pointer.

Fault codes:

| Code | Meaning |
|---|---|
| 0 | none |
| 1–7 | AISA/CU fault, passed through from `WgDone.faultCode` |
| `0x40` | bad/unsupported command, or wrong `size` |
| `0x41` | bad descriptor (address, alignment, limits) |
| `0x42` | bad ring configuration (size/base/alignment/overrun) |
| `0x43` | memory/launch/rasterizer timeout |
| `0x44` | `WAIT` timeout |
| `0x45` | rasterizer reported a fault |
| `0x46` | launch fault with no CU fault code |

On a fault:

- `fault`/`faultCode` latch, `IRQ_STATUS.fault` is set, `busy` drops;
- the engine is aborted and the head pointer is **not** advanced;
- no further commands are fetched until `clearFault`;
- the CU/rasterizer may still be busy (the CP only aborts its own engine), so
  a clean recovery should reset or drain the launch/raster blocks before
  clearing the CP fault.

Every wait — memory response, launch acceptance, `WgDone`, raster completion
and `WAIT` — is bounded by the `timeoutCycles` constructor parameter
(default `1 << 24` cycles). A timeout raises `0x43`/`0x44` instead of hanging.

## 8. Reset and ordering

- Reset clears the head pointer to 0, `fenceAck` to 0, IRQ status, fault and
  scratch registers. The host should also set `ringTail = 0` (or the intended
  producer position) at reset.
- Commands execute strictly in ring order. There is no prefetch of the next
  command and no out-of-order completion.
- The CP issues `MEMBAR.GPU`-equivalent ordering by construction: a command
  observes all memory effects of its predecessor because it does not start
  until the predecessor retires. There is no separate cache to flush; the
  memory master is the point of coherence.

## 9. Integration notes

### 9.1 Suggested top-level wiring

- Instantiate `CommandProcessor` in `AuroraTop` and arbitrate its `mem` port
  with the CU and rasterizer masters (the existing `MemArbiter` accepts N
  single-outstanding masters).
- Connect `launch`/`wgDone` to the workgroup scheduler. The current
  `ComputeUnit` has one `launch`/`done` pair; a scheduler can multiplex the
  CP's single launch stream across CUs. The CP already launches one
  workgroup at a time, so a simple round-robin dispatcher is sufficient.
- Connect `raster` to the existing `Rasterizer` control fields
  (`start/vertexBase/triCount/fragBase/countAddr/widthIn/heightIn` and the
  status outputs). Leave the rasterizer's `mem` port on its own master.
- Map the host ports to the BAR0 CSR file. `fenceSeq`/`fenceAck` need two
  32-bit registers each; `clockCount` can be a free-running cycle counter or a
  nanosecond counter.

### 9.2 Caveats

- **Single outstanding memory request.** Header and descriptor fetches are
  serialized. A 128-byte DRAW descriptor takes four line reads. This is
  functional, not performance-optimal.
- **Sequential workgroup launches.** DISPATCH/VS/FS throughput is limited by
  one launch + completion per workgroup. Pipelining is a later optimization;
  the ABI does not change.
- **Code addresses are 32-bit.** `KernelLaunch.codeAddr`/`entryPc` are 32-bit
  in the current CU. Descriptors carry a 64-bit field but the upper 32 bits
  must be zero. Data addresses are 40-bit.
- **Grid/block limits.** Total grid ≤ 65535 workgroups; total threads per
  workgroup ≤ 128. These are `KernelLaunch` field widths, not CP choices.
- **3D grids are flattened.** `grid[0..2]` and `block[0..2]` are multiplied
  into `gridDim`/`blockDim`; the current `KernelLaunch`/CU interface only
  carries a linear `wgId` and a total block size, so `CTAID_Y/Z` and
  `TID_Y/Z` are not derived from the descriptor. A future 3D launch port can
  extend the ABI without changing the ring.
- **Ring constraints.** Power-of-two size, 64-byte base alignment, 16-byte
  pointer alignment. These are checked and fault rather than silently
  misbehaving.
- **No COPY/FILL yet.** Opcodes 3 and 4 are reserved and fault with `0x40`.
- **WAIT is single-producer.** See §6.3; a WAIT for a sequence this CP cannot
  produce times out.
- **Fault recovery.** `clearFault` only clears the CP. In-flight CU work is
  not cancelled; reset/drain it first if a clean restart is required.
- **No MMU.** All addresses are physical device addresses. Translation must
  happen in front of the memory master.
- **No memory error response.** `AuroraMemPort` has no error channel; a
  non-responding or malformed memory target is detected only by the watchdog.
- **Fence sampling.** `fenceSeq` is sampled when the fence is retired (DRAW
  completion or `fence-after`), so the host should program it before ringing
  `ringTail` if a specific sequence must be acknowledged.
- **DRAW flags / ROP state.** `fb_base`, `depth_base` and DRAW `flags` are part
  of the ABI but not consumed until ROP/depth is integrated.
- **`busy` semantics.** `busy` is high while a command is executing; it drops
  when the CP enters the fault state.

## 10. Build and verification

```sh
# Repository root, toolchain under .tools/.
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.CommandProcessorGen build/rtl-cp"
tests/cp/run.sh
```

`tests/cp/run.sh` reuses `hw/build/rtl-cp/CommandProcessor.sv` when
`SKIP_RTL=1` is set and the file exists, builds
`build/cp_obj_dir/cp_tb`, and runs the bench. A passing run prints:

```
CP unit test: 0 failure(s), ... cycles, ... mem reqs, 8 launches, 1 raster starts
PASS
```

The bench covers NOP, DISPATCH (3 workgroups), FENCE (twice, including the
DRAW fence with the host sequence), DRAW (2 VS workgroups, raster with
`fragCount=70`, 3 FS workgroups), WRITE_REG and TIMESTAMP. It also submits a
DRAW descriptor with a zero VS grid and checks that the CP faults with
`0x41`, does not launch or start the rasterizer, and does not advance the head.
